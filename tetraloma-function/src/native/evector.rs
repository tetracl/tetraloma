//! The E-vector kernels: gather, accumulation, the DOF transformations of tetrahedral faces and
//! the padding cells.

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::native_simd::{Chunk, NativeReal, SimdArch, SimdVec, tile_steps};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, Real, VECTOR_PAD, with_native_real};
use tetraloma_geometry::QuadChunk;
use tetraloma_topology::Result;

use crate::dof_transform::{TET_NUM_EDGES, TET_NUM_FACES};
use crate::transpose::{SIGN_BIT_SHIFT, SLOT_INDEX_MASK};

/// `x`, negated if `flip` is 1.
#[inline(always)]
fn signed<F: Real>(x: F, flip: u32) -> F {
    if flip == 1 { -x } else { x }
}

/// The dofmap of a block of `num_cells` cells: DOF `k` of cell `c` at `c * stride + k`.
pub(crate) struct Dofs<'a> {
    pub(crate) data: &'a DeviceBuffer<u32>,
    pub(crate) stride: usize,
    /// The sign bits and their words per cell.
    pub(crate) signs: Option<(&'a DeviceBuffer<u32>, usize)>,
    pub(crate) num_cells: usize,
    /// DOFs per cell.
    pub(crate) dim: usize,
}

/// `kernels::function_gather_kernel`: the E-vector chunk `out` of the L-vector `l`, `width`
/// numbers per DOF.
pub(crate) fn gather<F: Real>(
    client: &Client,
    l: &DeviceBuffer<F>,
    dofs: &Dofs<'_>,
    last_dof: usize,
    width: usize,
    out: &QuadChunk<F>,
) -> Result<()> {
    let padded = out.num_cells.next_multiple_of(VECTOR_PAD);
    let plan = NativePlan::elementwise(
        client,
        KernelKind::FunctionGather,
        padded,
        size_of::<F>(),
        VECTOR_PAD,
        2,
    )?;
    let mut target = out.data.share();
    let [l, map, signs, mut e] = borrow([
        Access::read(l)?,
        Access::read(dofs.data)?,
        Access::read(dofs.signs.map_or(dofs.data, |(signs, _)| signs))?,
        Access::write(&mut target)?,
    ])?;
    let (l, map) = (l.slice::<F>(), map.slice::<u32>());
    let signs = dofs.signs.map(|(_, stride)| (signs.slice::<u32>(), stride));
    let rows = dofs.dim * width;
    let e = &mut e.slice_mut::<F>()[..rows * padded];
    let block = plan.block_items(rows, VECTOR_PAD);
    plan.for_each_planes_mut(e, padded, 0..padded, block, |first, rows| {
        let cells = rows[0].len();
        for start in (0..cells).step_by(block) {
            for (k, rows) in rows.chunks_exact_mut(width).enumerate() {
                for i in start..cells.min(start + block) {
                    let c = (out.first_cell + first + i).min(dofs.num_cells - 1);
                    let dof = (map[c * dofs.stride + k] as usize).min(last_dof);
                    let flip = signs.map_or(0, |(signs, stride)| {
                        (signs[c * stride + k / 32] >> (k % 32)) & 1
                    });
                    for (row, &x) in rows.iter_mut().zip(&l[dof * width..][..width]) {
                        row[i] = signed(x, flip);
                    }
                }
            }
        }
    });
    Ok(())
}

/// The transposed dofmap of a block (`TransposedDofMap`).
pub(crate) struct Transposed<'a> {
    pub(crate) offsets: &'a DeviceBuffer<u32>,
    pub(crate) cells: &'a DeviceBuffer<u32>,
    pub(crate) slots: &'a DeviceBuffer<u32>,
}

/// `kernels::function_accumulate_strided_kernel`: adds the chunk `e` to the L-vector `l` of
/// `num_dofs` DOFs with `width` numbers each. A DOF adds its entries in ascending order of
/// (cell, slot), whatever the number of workers.
pub(crate) fn accumulate<F: Real>(
    client: &Client,
    e: &QuadChunk<F>,
    t: &Transposed<'_>,
    l: &DeviceBuffer<F>,
    num_dofs: usize,
    width: usize,
) -> Result<()> {
    let plan = NativePlan::elementwise(
        client,
        KernelKind::FunctionAccumulate,
        num_dofs,
        size_of::<F>(),
        VECTOR_PAD,
        2,
    )?;
    let mut target = l.share();
    let [values, offsets, cells, slots, mut l] = borrow([
        Access::read(&e.data)?,
        Access::read(t.offsets)?,
        Access::read(t.cells)?,
        Access::read(t.slots)?,
        Access::write(&mut target)?,
    ])?;
    let (offsets, values) = (offsets.slice::<u32>(), values.slice::<F>());
    let (cells, slots) = (cells.slice::<u32>(), slots.slice::<u32>());
    let padded = e.num_cells.next_multiple_of(VECTOR_PAD);
    let l = &mut l.slice_mut::<F>()[..num_dofs * width];
    // The DOFs of vertices come first and have many more entries than the others, so the workers
    // share the entries evenly, with one more for each DOF.
    plan.for_each_uneven_row(
        l,
        width,
        |d| offsets[d] as usize + d,
        |d, l| {
            let entries = offsets[d] as usize..offsets[d + 1] as usize;
            let (cells, slots) = (&cells[entries.clone()], &slots[entries]);
            let start = cells.partition_point(|&c| (c as usize) < e.first_cell);
            for (&c, &slot) in cells[start..].iter().zip(&slots[start..]) {
                let cell = c as usize - e.first_cell;
                if cell >= e.num_cells {
                    break;
                }
                let k = (slot & SLOT_INDEX_MASK) as usize;
                for (w, l) in l.iter_mut().enumerate() {
                    *l += signed(
                        values[(k * width + w) * padded + cell],
                        slot >> SIGN_BIT_SHIFT,
                    );
                }
            }
        },
    );
    Ok(())
}

/// `integrate::pad_evector_tail_kernel`: the padding cells of the chunk `e` become copies of its
/// last cell.
pub(crate) fn pad_tail<F: Real>(client: &Client, e: &QuadChunk<F>) -> Result<()> {
    let padded = e.num_cells.next_multiple_of(VECTOR_PAD);
    let plan = NativePlan::scalar(client, e.data.len() / padded)?;
    let mut target = e.data.share();
    let [mut out] = borrow([Access::write(&mut target)?])?;
    let out = &mut out.slice_mut::<F>()[..e.data.len()];
    plan.for_each_row(out, padded, |_, row| {
        let last = row[e.num_cells - 1];
        row[e.num_cells..].fill(last);
    });
    Ok(())
}

/// The dense transformations of a tetrahedron's faces (`dof_transform::DenseTransformCache`).
pub(crate) struct FaceTransforms<'a, F: Real> {
    /// The permutation bits of the block's cells.
    pub(crate) perm_info: &'a DeviceBuffer<u32>,
    /// One matrix per orientation of a face, row-major.
    pub(crate) matrices: &'a DeviceBuffer<F>,
    /// The slots of the DOFs of each face.
    pub(crate) slots: &'a DeviceBuffer<u32>,
    /// DOFs per face.
    pub(crate) k_face: usize,
}

/// `dof_transform::dof_transform_loops_kernel`: transforms the DOFs of every face of the chunk
/// `e` in place. `live` as for `LaunchPlan::elementwise`.
pub(crate) fn transform<F: Real>(
    client: &Client,
    t: &FaceTransforms<'_, F>,
    e: &QuadChunk<F>,
    width: usize,
    live: usize,
) -> Result<()> {
    let padded = e.num_cells.next_multiple_of(VECTOR_PAD);
    let plan = NativePlan::elementwise(
        client,
        KernelKind::DofTransform,
        padded,
        size_of::<F>(),
        VECTOR_PAD,
        live,
    )?;
    let mut target = e.data.share();
    let [perm, matrices, slots, mut out] = borrow([
        Access::read(t.perm_info)?,
        Access::read(t.matrices)?,
        Access::read(t.slots)?,
        Access::write(&mut target)?,
    ])?;
    with_native_real!(F, T => {
        let (perm, slots) = (perm.slice::<u32>(), slots.slice::<u32>());
        let matrices = matrices.slice::<T>();
        let out = &mut out.slice_mut::<T>()[..e.data.len()];
        let block = plan.block_items(out.len() / padded, VECTOR_PAD);
        plan.for_each_planes_mut(out, padded, 0..padded, block, |first, rows| {
            plan.dispatch_simd(Faces::<T> {
                perm,
                matrices,
                slots,
                k_face: t.k_face,
                first: e.first_cell + first,
                last_cell: e.first_cell + e.num_cells - 1,
                width,
                lanes: plan.vector_size(),
                rows,
            });
        });
    });
    Ok(())
}

/// The faces of one worker job, from cell `first` of the cell block on.
struct Faces<'a, 'b, F> {
    perm: &'a [u32],
    matrices: &'a [F],
    slots: &'a [u32],
    k_face: usize,
    first: usize,
    last_cell: usize,
    width: usize,
    /// The plan's vector size: the most cells per step.
    lanes: usize,
    /// Row `slot * width + w`.
    rows: &'a mut [&'b mut [F]],
}

impl<F: NativeReal> Chunk for Faces<'_, '_, F> {
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        // The loops of the lowest degrees are compiled for their number of DOFs.
        match self.k_face {
            2 => self.transform(arch, 2),
            3 => self.transform(arch, 3),
            6 => self.transform(arch, 6),
            k => self.transform(arch, k),
        }
    }
}

impl<F: NativeReal> Faces<'_, '_, F> {
    /// Transforms the faces, `k` DOFs each.
    #[inline(always)]
    fn transform<A: SimdArch>(self, arch: A, k: usize) {
        // One allocation each per worker job, reused by its tiles.
        let mut x = vec![F::V::<A>::splat(arch, F::default()); k];
        // Entry `at` of the matrices of the cells of a tile.
        let mut matrix = vec![[F::default(); VECTOR_PAD]; k * k];
        let lanes = F::V::<A>::LANES.min(self.lanes);
        for start in (0..self.rows[0].len()).step_by(VECTOR_PAD) {
            for face in 0..TET_NUM_FACES {
                let shift = TET_NUM_EDGES + 3 * face as u32;
                for i in 0..VECTOR_PAD {
                    let cell = (self.first + start + i).min(self.last_cell);
                    let base = ((self.perm[cell] >> shift) & 7) as usize * k * k;
                    for (entry, &m) in matrix.iter_mut().zip(&self.matrices[base..][..k * k]) {
                        entry[i] = m;
                    }
                }
                let slots = &self.slots[face * k..][..k];
                for step in tile_steps(VECTOR_PAD, lanes, VECTOR_PAD) {
                    let cells = start + step.start..start + step.end;
                    let entry =
                        |m: &[F; VECTOR_PAD]| F::V::<A>::load_masked(arch, &m[step.clone()]);
                    for w in 0..self.width {
                        for (x, &slot) in x.iter_mut().zip(slots) {
                            let row = &self.rows[slot as usize * self.width + w];
                            *x = F::V::<A>::load_masked(arch, &row[cells.clone()]);
                        }
                        for (m, &slot) in matrix.chunks_exact(k).zip(slots) {
                            let mut sum = entry(&m[0]).mul(x[0]);
                            for (m, x) in m.iter().zip(&x).skip(1) {
                                sum = entry(m).fma(*x, sum);
                            }
                            let row = &mut self.rows[slot as usize * self.width + w];
                            sum.store_masked(&mut row[cells.clone()]);
                        }
                    }
                }
            }
        }
    }
}
