//! Entity creation, step 2: the TopologyKeys kernel, generic over the vector size. Each key is
//! the sub-entity's local vertex ids sorted by a sorting network; the payload is the emission
//! index, and padding positions write an all-ones sentinel key. Above vector size 1 the lanes
//! read the cell-fastest copy of the connectivity (`transpose`), at size 1 the cell-major rows.

use crate::native::Plan;
use crate::{GridError, Result};
use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::native_exec::{Access, borrow};
use tetraloma_device::native_simd::{Chunk, SimdArch};
use tetraloma_device::{
    DeviceBuffer, DeviceStrided, KernelKind, SortKeys, VECTOR_PAD, debug_assert_bindings, pad_len,
};
use tetraloma_dims::CellType;

use crate::emission::{EmissionPlan, sub_entity_vertices};
use crate::transpose;

/// The comptime tables of one launch: the cell's vertex count, the local vertex lists of its
/// sub-entities of the emitted type, all of `words` vertices, and the connectivity layout.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct KeyTables {
    pub nv: usize,
    pub entities: Vec<Vec<usize>>,
    pub words: usize,
    /// Whether the kernel reads the cell-fastest copy (required above vector size 1) or the
    /// cell-major rows.
    pub cell_fastest: bool,
}

/// Exchanges `a` and `b` lane by lane where b < a: one comparator of a sorting network.
#[cube]
fn sort2<N: Size>(a: &mut Vector<u32, N>, b: &mut Vector<u32, N>) {
    let lo = min(*a, *b);
    let hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

/// Keys and payloads of every cell vector `v < num_vectors` (Listing B5 loop) of one block:
/// sub-entity i of cell c goes to emission index start + i · padded_cells + c. Lanes of cells
/// c ≥ num_cells write the all-ones sentinel key. Vertex indices are clamped to `last_vertex`
/// lane by lane (an arithmetic `min`), as the head and PermutationInfo kernels clamp them
/// before reading origin ids, so all three treat an index past the local vertices as the last
/// vertex, and no real key reaches the sentinel while `last_vertex` < u32::MAX.
///   vertices  with `t.cell_fastest`, the vertex planes of the cell-fastest copy (word j of
///             cell c at j · padded_cells + c, padding cells copying the last cell); else, only
///             at N = 1, the cell-major rows [cell][nv], read at cell min(c, num_cells − 1)
///   keys      planar words: word w of key e at w · plane + e
///   payload   one emission index per key
#[cube(launch_unchecked)]
#[allow(unused_assignments)] // both comptime branches assign `x`
fn topology_keys_kernel<N: Size>(
    vertices: &[Vector<u32, N>],
    keys: &mut [Vector<u32, N>],
    payload: &mut [Vector<u32, N>],
    num_cells: u32,
    last_vertex: u32,
    padded_cells: u32,
    start: u32,
    plane: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] t: KeyTables,
) {
    let lanes = N::value();
    let nv = t.nv;
    let last = num_cells - 1;
    let all_ones = Vector::<u32, N>::broadcast(u32::MAX);
    let clamp = Vector::<u32, N>::broadcast(last_vertex);
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            // The cell index of each lane.
            let mut cell = Vector::<u32, N>::broadcast(0u32);
            #[unroll]
            for lane in 0..lanes {
                cell.insert(lane, (v * lanes + lane) as u32);
            }
            let real = cell.less_than(&Vector::<u32, N>::broadcast(num_cells));
            #[unroll]
            for i in 0..comptime!(t.entities.len()) {
                let mut w = Array::<Vector<u32, N>>::new(comptime!(t.words));
                #[unroll]
                for j in 0..comptime!(t.words) {
                    let local = comptime!(t.entities[i][j]);
                    let mut x = Vector::<u32, N>::broadcast(0u32);
                    if comptime!(t.cell_fastest) {
                        x = vertices[local * (padded_cells as usize / lanes) + v];
                    } else {
                        x = vertices[min(v as u32, last) as usize * nv + local];
                    }
                    w[j] = min(x, clamp);
                }
                // Sorting networks of 2, 3 and 4 values.
                if comptime!(t.words == 2) {
                    let (mut a, mut b) = (w[0], w[1]);
                    sort2::<N>(&mut a, &mut b);
                    w[0] = a;
                    w[1] = b;
                } else if comptime!(t.words == 3) {
                    let (mut a, mut b, mut c) = (w[0], w[1], w[2]);
                    sort2::<N>(&mut a, &mut b);
                    sort2::<N>(&mut b, &mut c);
                    sort2::<N>(&mut a, &mut b);
                    w[0] = a;
                    w[1] = b;
                    w[2] = c;
                } else {
                    let (mut a, mut b, mut c, mut d) = (w[0], w[1], w[2], w[3]);
                    sort2::<N>(&mut a, &mut b);
                    sort2::<N>(&mut c, &mut d);
                    sort2::<N>(&mut a, &mut c);
                    sort2::<N>(&mut b, &mut d);
                    sort2::<N>(&mut b, &mut c);
                    w[0] = a;
                    w[1] = b;
                    w[2] = c;
                    w[3] = d;
                }
                // Emission vector of sub-entity i: (start + i · padded_cells) / N + v.
                let base = (start as usize + comptime!(i) * padded_cells as usize) / lanes + v;
                #[unroll]
                for j in 0..comptime!(t.words) {
                    keys[j * (plane as usize / lanes) + base] = select_many(real, w[j], all_ones);
                }
                let e =
                    Vector::<u32, N>::broadcast(start + comptime!(i as u32) * padded_cells) + cell;
                payload[base] = e;
            }
        }
    }
}

/// One cell block for the native backend.
struct NativeBlock<'a> {
    /// Cell-major rows of `nv` vertices.
    rows: &'a [u32],
    nv: usize,
    cells: usize,
    /// `cells` with padding: the emission indices of one sub-entity.
    padded: usize,
    last_vertex: u32,
    entities: &'a [Vec<usize>],
}

/// The keys of the emission indices from `first` on, counted from the block's first one: what
/// [`topology_keys_kernel`] writes, read from the rows without a cell-fastest copy.
struct NativeKeys<'a, 'b> {
    block: &'a NativeBlock<'a>,
    first: usize,
    /// Cells per step.
    lanes: usize,
    /// One slice per key word.
    keys: &'a mut [&'b mut [u32]],
}

impl Chunk for NativeKeys<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(mut self, _: A) {
        match self.keys.len() {
            1 => self.words::<1>(),
            2 => self.words::<2>(),
            3 => self.words::<3>(),
            _ => self.words::<4>(),
        }
    }
}

impl NativeKeys<'_, '_> {
    #[inline(always)]
    fn words<const W: usize>(&mut self) {
        match self.lanes {
            1 => self.steps::<W, 1>(),
            2 => self.steps::<W, 2>(),
            4 => self.steps::<W, 4>(),
            8 => self.steps::<W, 8>(),
            _ => self.steps::<W, 16>(),
        }
    }

    #[inline(always)]
    fn steps<const W: usize, const L: usize>(&mut self) {
        let len = self.keys[0].len();
        let padded = self.block.padded;
        let mut at = 0;
        while at < len {
            let (entity, cell) = ((self.first + at) / padded, (self.first + at) % padded);
            // The rest of this sub-entity's cells.
            let end = len.min(at + padded - cell);
            let slots: &[usize; W] = self.block.entities[entity][..W].try_into().unwrap();
            while at + L <= end {
                self.step::<W, L>(slots, at);
                at += L;
            }
            while at < end {
                self.step::<W, 1>(slots, at);
                at += 1;
            }
        }
    }

    #[inline(always)]
    fn step<const W: usize, const L: usize>(&mut self, slots: &[usize; W], at: usize) {
        let b = self.block;
        let cell = (self.first + at) % b.padded;
        let mut key = [[u32::MAX; L]; W];
        for lane in 0..L.min(b.cells.saturating_sub(cell)) {
            let row = &b.rows[(cell + lane) * b.nv..][..b.nv];
            for (word, &slot) in key.iter_mut().zip(slots) {
                word[lane] = row[slot].min(b.last_vertex);
            }
        }
        for end in (1..W).rev() {
            for j in 0..end {
                let (x, y) = (key[j], key[j + 1]);
                key[j] = std::array::from_fn(|lane| x[lane].min(y[lane]));
                key[j + 1] = std::array::from_fn(|lane| x[lane].max(y[lane]));
            }
        }
        for (out, word) in self.keys.iter_mut().zip(key) {
            out[at..at + L].copy_from_slice(&word);
        }
    }
}

/// The keys and payloads of `plan`: one launch per cell block of the plan. `blocks` gives the
/// cell type and vertex rows of every cell block, indexed like the plan's ranges' `block`;
/// vertex indices above `last_vertex` count as `last_vertex`. Above vector size 1 each launch
/// reads a cell-fastest copy of its block's rows, made right before it and dropped after it; the
/// native backend reads the rows themselves.
///
/// # Errors
///
/// Allocation and device errors; `TooLarge` beyond u32 indices.
pub(crate) fn emit_keys(
    client: &Client,
    blocks: &[(CellType, &DeviceStrided<u32>)],
    dim: usize,
    plan: &EmissionPlan,
    last_vertex: u32,
) -> Result<(SortKeys, DeviceBuffer<u32>)> {
    let words = tetraloma_refcell::vertices(plan.entity).len();
    let mut keys = SortKeys::uninit(client, plan.total, words)?;
    let mut payload = DeviceBuffer::<u32>::uninit(client, plan.total)?;
    let plane =
        u32::try_from(tetraloma_device::pad_len(plan.total)?).map_err(|_| GridError::TooLarge)?;
    for range in &plan.ranges {
        if range.cells == 0 {
            continue;
        }
        let (cell, vertices) = blocks[range.block];
        let fit = |x: usize| u32::try_from(x).map_err(|_| GridError::TooLarge);
        let copy_plan = transpose::plan(client, range.cells)?;
        let launch = Plan::new(
            client,
            KernelKind::TopologyKeys,
            range.cells,
            VECTOR_PAD,
            2 * words + 2,
        )?;
        let n = launch.vector_size();
        let entities = sub_entity_vertices(cell, dim, &range.local);
        let nv = tetraloma_refcell::vertices(cell).len();
        debug_assert_eq!(pad_len(range.cells)?, range.padded);
        let launch = match launch {
            Plan::Native(plan) => {
                let [rows, mut dst, mut indices] = borrow([
                    Access::read(&vertices.data)?,
                    Access::write(keys.words_mut())?,
                    Access::write(&mut payload)?,
                ])?;
                let block = NativeBlock {
                    rows: rows.slice::<u32>(),
                    nv,
                    cells: range.cells,
                    padded: range.padded,
                    last_vertex,
                    entities: &entities,
                };
                crate::native::emit_jobs(
                    &plan,
                    dst.slice_mut(),
                    indices.slice_mut(),
                    plane as usize,
                    range.start..range.end(),
                    |start, payload, keys| {
                        for (i, index) in payload.iter_mut().enumerate() {
                            *index = (start + i) as u32;
                        }
                        plan.dispatch_simd(NativeKeys {
                            block: &block,
                            first: start - range.start,
                            lanes: n,
                            keys,
                        });
                    },
                );
                continue;
            }
            Plan::Cube(plan) => plan,
        };
        let cell_fastest = n > 1;
        let copy = if cell_fastest {
            Some(transpose::vertices(
                client,
                &copy_plan,
                vertices,
                range.cells,
            )?)
        } else {
            None
        };
        let input = copy.as_ref().unwrap_or(&vertices.data);
        let tables = KeyTables {
            nv,
            entities,
            words,
            cell_fastest,
        };
        debug_assert_bindings(client, 3);
        // SAFETY: the plan covers pad_len(cells) = padded cells, so the kernel's vectors
        // v < num_vectors index cells below `padded`. Above size 1 it reads the copy at
        // j · padded / n + v, within its nv · padded words (padded is a multiple of
        // VECTOR_PAD, which n divides); at size 1 it reads the rows at c · nv + j with
        // c ≤ cells − 1, within the block's rows. Sub-entity i writes emission vectors
        // (start + i · padded) / n + v < end / n ≤ total / n, and key words at
        // w · plane / n + that index < words · plane / n, within `keys` (words planes of
        // `plane` = pad_len(total) words) and `payload` (pad_len(total) words); start, padded and
        // plane are multiples of VECTOR_PAD, which n divides.
        unsafe {
            topology_keys_kernel::launch_unchecked(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                launch.cube_count,
                launch.cube_dim,
                n,
                input.as_cubecl()?.vector_arg(n),
                keys.words_mut().as_cubecl()?.vector_arg(n),
                payload.as_cubecl()?.vector_arg(n),
                fit(range.cells)?,
                last_vertex,
                fit(range.padded)?,
                fit(range.start)?,
                plane,
                launch.num_vectors,
                launch.items_per_unit,
                tables,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }
    Ok((keys, payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emission::emission_plans;
    use CellType::*;

    /// Host reference: the keys (key-major) and payloads of `plan`.
    fn reference(
        blocks: &[(CellType, Vec<u32>)],
        dim: usize,
        plan: &EmissionPlan,
    ) -> (Vec<u32>, Vec<u32>) {
        let words = tetraloma_refcell::vertices(plan.entity).len();
        let mut keys = vec![u32::MAX; plan.total * words];
        let mut payload = vec![0u32; plan.total];
        for r in &plan.ranges {
            let (cell, rows) = &blocks[r.block];
            let nv = tetraloma_refcell::vertices(*cell).len();
            let lists = sub_entity_vertices(*cell, dim, &r.local);
            for (i, list) in lists.iter().enumerate() {
                for c in 0..r.padded {
                    let e = r.start + i * r.padded + c;
                    payload[e] = e as u32;
                    if c < r.cells {
                        let mut key: Vec<u32> = list.iter().map(|&l| rows[c * nv + l]).collect();
                        key.sort_unstable();
                        keys[e * words..(e + 1) * words].copy_from_slice(&key);
                    }
                }
            }
        }
        (keys, payload)
    }

    fn check(blocks: &[(CellType, Vec<u32>)], dim: usize) {
        let client = tetraloma_testing::test_client();
        let strided: Vec<DeviceStrided<u32>> = blocks
            .iter()
            .map(|(cell, rows)| DeviceStrided {
                data: DeviceBuffer::from_host(&client, rows).unwrap(),
                stride: tetraloma_refcell::vertices(*cell).len() as u32,
            })
            .collect();
        let refs: Vec<(CellType, &DeviceStrided<u32>)> =
            blocks.iter().map(|(c, _)| *c).zip(strided.iter()).collect();
        let counts: Vec<(CellType, usize)> = blocks
            .iter()
            .map(|(c, rows)| (*c, rows.len() / tetraloma_refcell::vertices(*c).len()))
            .collect();
        for plan in emission_plans(&counts, dim).unwrap() {
            let (keys, payload) = emit_keys(&client, &refs, dim, &plan, 999).unwrap();
            let (want_keys, want_payload) = reference(blocks, dim, &plan);
            assert_eq!(keys.to_host().unwrap(), want_keys, "{:?} keys", plan.entity);
            assert_eq!(
                payload.to_host().unwrap(),
                want_payload,
                "{:?} payload",
                plan.entity
            );
        }
    }

    /// `n` cells of `cell` with pseudo-random distinct vertices out of 1000.
    fn rows(cell: CellType, n: usize, seed: u64) -> Vec<u32> {
        let nv = tetraloma_refcell::vertices(cell).len();
        let mut x = seed | 1;
        let mut out = Vec::new();
        for _ in 0..n {
            let mut row: Vec<u32> = Vec::new();
            while row.len() < nv {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = (x % 1000) as u32;
                if !row.contains(&v) {
                    row.push(v);
                }
            }
            out.extend(row);
        }
        out
    }

    #[test]
    fn keys_match_the_host_reference() {
        check(
            &[
                (Triangle, rows(Triangle, 21, 1)),
                (Quadrilateral, rows(Quadrilateral, 16, 2)),
            ],
            1,
        );
        check(
            &[
                (Tetrahedron, rows(Tetrahedron, 5, 3)),
                (Hexahedron, rows(Hexahedron, 17, 4)),
                (Prism, rows(Prism, 0, 5)),
                (Pyramid, rows(Pyramid, 33, 6)),
            ],
            2,
        );
        check(&[(Prism, rows(Prism, 40, 7))], 1);
    }

    /// Both layouts: the cell-major rows at size 1, the cell-fastest copy above.
    #[test]
    fn every_vector_size_gives_the_same_keys() {
        use tetraloma_device::VectorSizeOverride;
        use tetraloma_device::testing::{record_plans, with_vector_size};
        let client = tetraloma_testing::test_client();
        let widest = client
            .properties()
            .io_optimized_vector_sizes(4)
            .next()
            .unwrap_or(1);
        for n in [1, 2, 4, 8, 16]
            .into_iter()
            .filter(|&n| n == 1 || n <= widest)
        {
            let ((), plans) = record_plans(|| {
                with_vector_size(VectorSizeOverride::Fixed(n), || {
                    check(
                        &[
                            (Hexahedron, rows(Hexahedron, 17, 8)),
                            (Pyramid, rows(Pyramid, 15, 9)),
                        ],
                        2,
                    );
                })
            });
            let mut launches = 0;
            for (i, (kind, plan)) in plans.iter().enumerate() {
                if *kind == KernelKind::TopologyKeys {
                    launches += 1;
                    assert_eq!(plan.vector_size, n);
                    // Each launch follows the plan of its cell-fastest copy, which runs at
                    // sizes above 1 only.
                    assert_eq!(plans[i - 1].0, KernelKind::Scalar, "size {n}");
                }
            }
            assert!(launches > 0, "no TopologyKeys plan at size {n}");
        }
    }
}
