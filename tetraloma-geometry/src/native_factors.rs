//! The factor kernels of the native CPU backend (docs/plans/M25.md, T1; ADR-0092): the `loops`
//! strategy here, sum factorisation in [`crate::sumfact::native`].
//!
//! A worker takes whole tiles of the output and steps through the cells of a tile one register at
//! a time. The kernels sum in the order of the CubeCL kernels ([`crate::layout_loops`],
//! [`crate::sumfact::tensor`]). Contractions with a tabulation use fused `fma`, the closed forms in
//! J separate products and sums, so that terms that cancel exactly still give 0. Every register
//! width performs the same operations per cell, so the results are bitwise equal across widths,
//! tiles, chunks and thread counts.

use std::ops::Range;

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::native_simd::{Chunk, NativeReal, SimdArch, SimdVec, tile_steps};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, Real, VECTOR_PAD, with_native_real};
use tetraloma_topology::Result;

use crate::GeomLayout;
use crate::field::ChunkPair;
use crate::layout::Factor;
use crate::native_pull_back::block_items;
use crate::sumfact::native::{Tensor, block_2d, block_3d, block_prism};

/// The buffers of a factor launch besides the chunk pair, as for `layout::factor_kernel`.
pub(crate) struct Inputs<'a, F: Real> {
    /// The tabulation of `loops`, or the table of `TensorFactors::table`.
    pub(crate) tab: &'a DeviceBuffer<F>,
    /// The origin (`Points`) or the reference normals (`FacetNormals`).
    pub(crate) extra: &'a DeviceBuffer<F>,
    /// The cell flags of the block.
    pub(crate) flags: &'a DeviceBuffer<u32>,
    /// The last cell whose flags are read.
    pub(crate) last_cell: usize,
}

/// Computes the factor `f` on one chunk pair, on `client`'s pool. `prism` is `None` for the
/// `loops` strategy, and otherwise says which form the tensor table has.
pub(crate) fn launch<F: Real>(
    client: &Client,
    r: &ChunkPair<'_, F>,
    inputs: &Inputs<'_, F>,
    l: GeomLayout,
    f: Factor,
    prism: Option<bool>,
    live: usize,
) -> Result<()> {
    let plan = NativePlan::elementwise(
        client,
        KernelKind::GeomFactors,
        r.padded_cells,
        size_of::<F>(),
        l.tile,
        live,
    )?;
    let mut target = r.out.share();
    let [xe, tab, extra, flags, mut out] = borrow([
        Access::read(r.x)?,
        Access::read(inputs.tab)?,
        Access::read(inputs.extra)?,
        Access::read(inputs.flags)?,
        Access::write(&mut target)?,
    ])?;
    with_native_real!(F, T => {
        let tab = &tab.slice::<T>()[..inputs.tab.len()];
        let tensor = prism.map(|prism| Tensor::parse(tab, l.tdim, l.nodes_per_cell, prism));
        let task = Task {
            xe: xe.slice::<T>(),
            x_first: r.x_first_cell,
            x_stride: r.x_stride_cells,
            tab,
            extra: extra.slice::<T>(),
            flags: flags.slice::<u32>(),
            first_cell: r.first_cell,
            last_cell: inputs.last_cell,
            tensor,
            width: plan.vector_size(),
            l,
            f,
        };
        let per_cell = l.num_points * f.len(&l);
        let out = &mut out.slice_mut::<T>()[r.out_first_cell * per_cell..]
            [..r.padded_cells * per_cell];
        match (l.tdim, l.gdim) {
            (1, 1) => task.run::<1, 1>(&plan, out),
            (1, 2) => task.run::<1, 2>(&plan, out),
            (1, 3) => task.run::<1, 3>(&plan, out),
            (2, 2) => task.run::<2, 2>(&plan, out),
            (2, 3) => task.run::<2, 3>(&plan, out),
            (3, 3) => task.run::<3, 3>(&plan, out),
            dims => unreachable!("no cells of dimensions {dims:?}"),
        }
    });
    Ok(())
}

/// One launch, borrowed by its workers. Cells count from the start of the chunk pair.
struct Task<'a, F> {
    xe: &'a [F],
    x_first: usize,
    x_stride: usize,
    tab: &'a [F],
    extra: &'a [F],
    flags: &'a [u32],
    first_cell: usize,
    last_cell: usize,
    tensor: Option<Tensor<'a, F>>,
    /// The plan's vector size: the most cells per step.
    width: usize,
    l: GeomLayout,
    f: Factor,
}

impl<F: NativeReal> Task<'_, F> {
    /// The cells of one worker block. Cells with many values make small blocks, so that a few
    /// thousand cells of high degree still keep every worker busy.
    fn block_cells(&self, plan: &NativePlan) -> usize {
        block_items(plan, self.l.num_points * self.f.len(&self.l), self.l.tile)
    }

    fn run<const TD: usize, const GD: usize>(&self, plan: &NativePlan, out: &mut [F]) {
        let per_cell = self.l.num_points * self.f.len(&self.l);
        let cells = self.block_cells(plan);
        plan.for_each_grain_mut(out, cells * per_cell, |start, out| {
            plan.dispatch_simd(Tiles::<F, TD, GD> {
                task: self,
                first: start / per_cell,
                out,
            });
        });
    }
}

/// The whole tiles of one worker block, from cell `first` on.
struct Tiles<'a, F, const TD: usize, const GD: usize> {
    task: &'a Task<'a, F>,
    first: usize,
    out: &'a mut [F],
}

impl<F: NativeReal, const TD: usize, const GD: usize> Chunk for Tiles<'_, F, TD, GD> {
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let task = self.task;
        let (tile, len) = (task.l.tile, task.f.len(&task.l));
        // One allocation per worker block, reused by its tiles.
        let zero = F::V::<A>::splat(arch, F::default());
        let scratch_len = match &task.tensor {
            Some(tensor) => tensor.scratch_len(GD),
            None => task.l.nodes_per_cell * GD,
        };
        let mut scratch = vec![zero; scratch_len];
        for (t, out) in self
            .out
            .chunks_exact_mut(tile * task.l.num_points * len)
            .enumerate()
        {
            let first = self.first + t * tile;
            for lanes in tile_steps(tile, F::V::<A>::LANES.min(task.width), tile) {
                let cell = first + lanes.start;
                let x = Nodes {
                    xe: task.xe,
                    stride: task.x_stride,
                    first: task.x_first + cell,
                    lanes: lanes.len(),
                };
                let mut signs = [F::default(); VECTOR_PAD];
                if task.f == Factor::Normals {
                    for (i, s) in signs[..lanes.len()].iter_mut().enumerate() {
                        let c = (task.first_cell + cell + i).min(task.last_cell);
                        *s = F::narrow(1.0 - 2.0 * f64::from(task.flags[c] & 1));
                    }
                }
                let mut sink = Sink::<F, A, TD, GD> {
                    arch,
                    out,
                    tile,
                    len,
                    signs: F::V::<A>::load_masked(arch, &signs[..lanes.len()]),
                    lanes,
                    extra: task.extra,
                    f: task.f,
                };
                match &task.tensor {
                    None => loops(&x, &mut scratch, task.l.num_points, task.tab, &mut sink),
                    Some(tensor) => {
                        for block in &tensor.blocks {
                            if tensor.prism {
                                block_prism(&x, tensor, block, &mut scratch, &mut sink);
                            } else if TD == 2 {
                                block_2d(&x, tensor, block, &mut scratch, &mut sink);
                            } else {
                                block_3d(&x, tensor, block, &mut scratch, &mut sink);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The node coordinates of the cells of one step.
pub(crate) struct Nodes<'a, F> {
    xe: &'a [F],
    stride: usize,
    first: usize,
    lanes: usize,
}

impl<F: NativeReal> Nodes<'_, F> {
    /// Row `row` = k · gdim + g: coordinate g of node k.
    #[inline(always)]
    pub(crate) fn load<A: SimdArch>(&self, arch: A, row: usize) -> F::V<A> {
        let at = row * self.stride + self.first;
        F::V::<A>::load_masked(arch, &self.xe[at..at + self.lanes])
    }
}

/// A matrix with TD · GD entries, in the order of its field components: J(g, d) at d · GD + g and
/// K(t, g) at g · TD + t.
pub(crate) type Matrix<V> = [V; 9];

/// `layout_loops::factor_loops_body` for the cells of one step. `nodes` holds one register per
/// node coordinate.
#[inline(always)]
fn loops<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    x: &Nodes<'_, F>,
    nodes: &mut [F::V<A>],
    points: usize,
    tab: &[F],
    sink: &mut Sink<'_, F, A, TD, GD>,
) {
    // The points read each coordinate again: from here, not from rows far apart.
    for (row, node) in nodes.iter_mut().enumerate() {
        *node = x.load(sink.arch, row);
    }
    let nodes = nodes.as_chunks::<GD>().0;
    if sink.f.is_points() {
        // X is the one column of a matrix with a single "direction", φ itself.
        contract::<F, A, TD, GD, 1>(nodes, points, tab, sink);
    } else {
        contract::<F, A, TD, GD, TD>(nodes, points, tab, sink);
    }
}

/// Σ_k x_k ⊗ w_k at every point, for the `D` weights `w_k` of node k. `D` is a constant so that
/// the sums stay in registers.
#[inline(always)]
fn contract<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize, const D: usize>(
    nodes: &[[F::V<A>; GD]],
    points: usize,
    tab: &[F],
    sink: &mut Sink<'_, F, A, TD, GD>,
) {
    let arch = sink.arch;
    let tab = tab.as_chunks::<D>().0;
    let (first, rest) = nodes.split_first().expect("a cell has nodes");
    for (q, row) in tab.chunks_exact(nodes.len()).take(points).enumerate() {
        // Start from the first product, as the CubeCL kernels do: 0 + x would turn −0 into +0.
        let mut sum: [[F::V<A>; GD]; D] = std::array::from_fn(|d| {
            let w = F::V::<A>::splat(arch, row[0][d]);
            std::array::from_fn(|g| first[g].mul(w))
        });
        for (x, w) in rest.iter().zip(&row[1..]) {
            for d in 0..D {
                let w = F::V::<A>::splat(arch, w[d]);
                for g in 0..GD {
                    sum[d][g] = x[g].fma(w, sum[d][g]);
                }
            }
        }
        let mut j: Matrix<F::V<A>> = [sum[0][0]; 9];
        for d in 0..D {
            j[d * GD..][..GD].copy_from_slice(&sum[d]);
        }
        sink.store(q, &j);
    }
}

/// Where the cells of one step leave their values: lanes of one output tile.
pub(crate) struct Sink<'a, F: NativeReal, A: SimdArch, const TD: usize, const GD: usize> {
    pub(crate) arch: A,
    /// The tile, `[q][component][cell]`.
    out: &'a mut [F],
    tile: usize,
    /// Components per point.
    len: usize,
    /// The step's cells within the tile.
    lanes: Range<usize>,
    extra: &'a [F],
    /// ±1 per cell, for `Normals`.
    signs: F::V<A>,
    pub(crate) f: Factor,
}

impl<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize> Sink<'_, F, A, TD, GD> {
    /// The components `values` at point `q`.
    #[inline(always)]
    fn put(&mut self, q: usize, values: &[F::V<A>]) {
        for (c, value) in values.iter().enumerate() {
            let row = (q * self.len + c) * self.tile;
            value.store_masked(&mut self.out[row + self.lanes.start..row + self.lanes.end]);
        }
    }

    /// The factor at point `q`, from J there, or from X relative to the origin (`Points`).
    /// `layout::store_from_jacobian`.
    #[inline(always)]
    pub(crate) fn store(&mut self, q: usize, j: &Matrix<F::V<A>>) {
        let arch = self.arch;
        match self.f {
            Factor::Points => {
                let mut x = *j;
                for (x, &origin) in x[..GD].iter_mut().zip(self.extra) {
                    *x = x.add(F::V::<A>::splat(arch, origin));
                }
                self.put(q, &x[..GD]);
            }
            Factor::Jacobian => self.put(q, &j[..TD * GD]),
            Factor::DetJ => self.put(q, &[detj::<F, A, TD, GD>(j)]),
            Factor::Pinv => self.put(q, &pinv::<F, A, TD, GD>(arch, j)[..TD * GD]),
            Factor::FacetNormals => {
                let k = pinv::<F, A, TD, GD>(arch, j);
                let mut m = [k[0]; 3];
                for (g, m) in m[..GD].iter_mut().enumerate() {
                    *m = k[g * TD].mul(F::V::<A>::splat(arch, self.extra[q * TD]));
                    for t in 1..TD {
                        let n = F::V::<A>::splat(arch, self.extra[q * TD + t]);
                        *m = m.add(k[g * TD + t].mul(n));
                    }
                }
                let norm = norm::<F, A, GD>(&m);
                for m in &mut m[..GD] {
                    *m = m.div(norm);
                }
                self.put(q, &m[..GD]);
            }
            Factor::Normals => {
                let mut n = if GD == 2 {
                    [j[1], j[0].neg(), j[0]]
                } else {
                    [
                        minor(j[1], j[5], j[2], j[4]),
                        minor(j[2], j[3], j[0], j[5]),
                        minor(j[0], j[4], j[1], j[3]),
                    ]
                };
                let norm = norm::<F, A, GD>(&n);
                for n in &mut n[..GD] {
                    *n = self.signs.mul(*n).div(norm);
                }
                self.put(q, &n[..GD]);
            }
        }
    }
}

/// a · b − c · d, each product rounded, so that equal products cancel to 0.
#[inline(always)]
fn minor<F: Copy + Default, V: SimdVec<F>>(a: V, b: V, c: V, d: V) -> V {
    a.mul(b).sub(c.mul(d))
}

/// The length of the first GD entries of `m`.
#[inline(always)]
fn norm<F: NativeReal, A: SimdArch, const GD: usize>(m: &[F::V<A>; 3]) -> F::V<A> {
    let mut sum = m[0].mul(m[0]);
    for x in &m[1..GD] {
        sum = sum.add(x.mul(*x));
    }
    sum.sqrt()
}

/// Columns a and b of J multiplied: `layout::column_dot`.
#[inline(always)]
fn column_dot<F: NativeReal, A: SimdArch, const GD: usize>(
    j: &Matrix<F::V<A>>,
    a: usize,
    b: usize,
) -> F::V<A> {
    let mut sum = j[a * GD].mul(j[b * GD]);
    for g in 1..GD {
        sum = sum.add(j[a * GD + g].mul(j[b * GD + g]));
    }
    sum
}

/// det J of a square J: `layout::square_det`.
#[inline(always)]
fn square_det<F: NativeReal, A: SimdArch, const TD: usize>(j: &Matrix<F::V<A>>) -> F::V<A> {
    match TD {
        1 => j[0],
        2 => minor(j[0], j[3], j[2], j[1]),
        _ => j[0]
            .mul(minor(j[4], j[8], j[7], j[5]))
            .sub(j[3].mul(minor(j[1], j[8], j[7], j[2])))
            .add(j[6].mul(minor(j[1], j[5], j[4], j[2]))),
    }
}

/// det J, or sqrt(det(JᵀJ)) when TD < GD: `layout::detj_of`.
#[inline(always)]
pub(crate) fn detj<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    j: &Matrix<F::V<A>>,
) -> F::V<A> {
    if TD == GD {
        return square_det::<F, A, TD>(j);
    }
    let a = column_dot::<F, A, GD>(j, 0, 0);
    if TD == 1 {
        return a.sqrt();
    }
    let b = column_dot::<F, A, GD>(j, 0, 1);
    let c = column_dot::<F, A, GD>(j, 1, 1);
    minor(a, c, b, b).sqrt()
}

/// K = (JᵀJ)⁻¹Jᵀ: `layout::pinv_of`.
#[inline(always)]
pub(crate) fn pinv<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    arch: A,
    j: &Matrix<F::V<A>>,
) -> Matrix<F::V<A>> {
    let one = F::V::<A>::splat(arch, F::narrow(1.0));
    let mut k = *j;
    if TD == GD {
        let inv = one.div(square_det::<F, A, TD>(j));
        match TD {
            1 => k[0] = inv,
            2 => {
                k[0] = j[3].mul(inv);
                k[2] = j[2].neg().mul(inv);
                k[1] = j[1].neg().mul(inv);
                k[3] = j[0].mul(inv);
            }
            _ => {
                k[0] = minor(j[4], j[8], j[7], j[5]).mul(inv);
                k[3] = minor(j[6], j[5], j[3], j[8]).mul(inv);
                k[6] = minor(j[3], j[7], j[6], j[4]).mul(inv);
                k[1] = minor(j[7], j[2], j[1], j[8]).mul(inv);
                k[4] = minor(j[0], j[8], j[6], j[2]).mul(inv);
                k[7] = minor(j[6], j[1], j[0], j[7]).mul(inv);
                k[2] = minor(j[1], j[5], j[4], j[2]).mul(inv);
                k[5] = minor(j[3], j[2], j[0], j[5]).mul(inv);
                k[8] = minor(j[0], j[4], j[3], j[1]).mul(inv);
            }
        }
    } else if TD == 1 {
        let inv = one.div(column_dot::<F, A, GD>(j, 0, 0));
        for g in 0..GD {
            k[g] = j[g].mul(inv);
        }
    } else {
        let a = column_dot::<F, A, GD>(j, 0, 0);
        let b = column_dot::<F, A, GD>(j, 0, 1);
        let c = column_dot::<F, A, GD>(j, 1, 1);
        let inv = one.div(minor(a, c, b, b));
        let (g00, g01, g11) = (c.mul(inv), b.neg().mul(inv), a.mul(inv));
        for g in 0..GD {
            k[g * TD] = g00.mul(j[g]).add(g01.mul(j[GD + g]));
            k[g * TD + 1] = g01.mul(j[g]).add(g11.mul(j[GD + g]));
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetraloma_device::CpuUnits;
    use tetraloma_device::testing::{with_cpu_block_bytes, with_cpu_units};

    #[test]
    fn a_few_costly_cells_keep_every_worker_busy() {
        // Degree 4 on hexahedra: 125 nodes and points.
        let (cells, tile) = (8000, 16);
        let client = Client::cpu_with_threads(4).unwrap();
        let plan = with_cpu_block_bytes(64 << 10, || {
            with_cpu_units(CpuUnits::All, || {
                NativePlan::elementwise(&client, KernelKind::GeomFactors, cells, 8, tile, 2)
            })
        })
        .unwrap();
        assert_eq!(plan.threads(), 4);
        let task = |f| Task::<f64> {
            xe: &[],
            x_first: 0,
            x_stride: cells,
            tab: &[],
            extra: &[],
            flags: &[],
            first_cell: 0,
            last_cell: cells - 1,
            tensor: None,
            width: plan.vector_size(),
            l: GeomLayout {
                tdim: 3,
                gdim: 3,
                nodes_per_cell: 125,
                num_points: 125,
                tile,
            },
            f,
        };
        for f in [Factor::Points, Factor::Jacobian, Factor::DetJ] {
            let block = task(f).block_cells(&plan);
            assert_eq!(block % tile, 0);
            let jobs = cells.div_ceil(plan.job_size_for(cells, block));
            assert_eq!(jobs, plan.threads(), "{block} cells a block");
        }
    }
}
