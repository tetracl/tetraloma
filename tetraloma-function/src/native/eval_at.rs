//! Evaluation at points of each cell: `eval_at::element_polyset_coeffs_kernel` and
//! `eval_at::eval_at_kernel`, with tetraloma-geometry's native basis evaluator.

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::native_simd::{Chunk, NativeReal, SimdArch, SimdVec, tile_steps};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, Real, with_native_real};
use tetraloma_dims::CellType;
use tetraloma_geometry::native_basis::{Map, Recurrences, expansion};
use tetraloma_topology::Result;

use super::eval::{Factors, Part, Push, Step, component, with_dims};
use super::{block_items, for_each_cell_block};
use crate::eval::{EvalLayout, EvalMode};

/// The arguments of [`coefficients`] besides its buffers.
pub(crate) struct Expand {
    pub(crate) kind: KernelKind,
    pub(crate) tile: usize,
    /// As for `LaunchPlan::elementwise`.
    pub(crate) live: usize,
    /// DOFs per cell.
    pub(crate) dim: usize,
    /// Rows of the element's coefficients: polynomials times reference components.
    pub(crate) rows: usize,
    /// Numbers per DOF.
    pub(crate) width: usize,
    /// The cells of a row of the E-vector.
    pub(crate) stride: usize,
    pub(crate) padded_cells: usize,
}

/// `element_polyset_coeffs_kernel`: the coefficients `a`, `[w][polynomial][component][cell]`, of
/// the cells of the E-vector chunk `e` from its cell `e.1` on, by the element's coefficients `c`.
pub(crate) fn coefficients<F: Real>(
    client: &Client,
    e: Part<'_, F>,
    c: &DeviceBuffer<F>,
    a: &DeviceBuffer<F>,
    o: &Expand,
) -> Result<()> {
    let size = size_of::<F>();
    let plan = NativePlan::elementwise(client, o.kind, o.padded_cells, size, o.tile, o.live)?;
    let mut target = a.share();
    let [x, c, mut out] = borrow([
        Access::read(e.0)?,
        Access::read(c)?,
        Access::write(&mut target)?,
    ])?;
    let rows = o.width * o.rows;
    with_native_real!(F, T => {
        let e = &x.slice::<T>()[e.1..];
        let c = &c.slice::<T>()[..o.rows * o.dim];
        let out = &mut out.slice_mut::<T>()[..rows * o.padded_cells];
        let block = block_items(&plan, rows, o.tile);
        let range = [0, o.padded_cells];
        for_each_cell_block(&plan, out, o.padded_cells, range, block, |first, rows| {
            plan.dispatch_simd(Coefficients::<T> {
                e: &e[first..],
                c,
                o,
                lanes: plan.vector_size(),
                rows,
            });
        });
    });
    Ok(())
}

/// Whole tiles of cells of the coefficients.
struct Coefficients<'a, 'b, F> {
    /// The E-vector from the block's first cell on.
    e: &'a [F],
    c: &'a [F],
    o: &'a Expand,
    /// The plan's vector size: the most cells per step.
    lanes: usize,
    rows: &'a mut [&'b mut [F]],
}

impl<F: NativeReal> Chunk for Coefficients<'_, '_, F> {
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let o = self.o;
        // One allocation per worker block, reused by its steps.
        let mut x = vec![F::V::<A>::splat(arch, F::default()); o.dim];
        for start in (0..self.rows[0].len()).step_by(o.tile) {
            for lanes in tile_steps(o.tile, F::V::<A>::LANES.min(self.lanes), o.tile) {
                let cells = start + lanes.start..start + lanes.end;
                for (w, rows) in self.rows.chunks_exact_mut(o.rows).enumerate() {
                    for (k, x) in x.iter_mut().enumerate() {
                        let row = &self.e[(k * o.width + w) * o.stride..];
                        *x = F::V::<A>::load_masked(arch, &row[cells.clone()]);
                    }
                    for (row, c) in rows.iter_mut().zip(self.c.chunks_exact(o.dim)) {
                        let mut sum = x[0].mul(F::V::<A>::splat(arch, c[0]));
                        for (x, &c) in x.iter().zip(c).skip(1) {
                            sum = x.fma(F::V::<A>::splat(arch, c), sum);
                        }
                        sum.store_masked(&mut row[cells.clone()]);
                    }
                }
            }
        }
    }
}

/// One launch of the point evaluation. Points stand where [`Factors`] has cells.
pub(crate) struct Launch<'a, F: Real> {
    pub(crate) client: &'a Client,
    pub(crate) kind: KernelKind,
    /// As for `LaunchPlan::elementwise`.
    pub(crate) live: usize,
    pub(crate) l: EvalLayout,
    pub(crate) cell: CellType,
    /// The element's embedded superdegree.
    pub(crate) degree: usize,
    pub(crate) poly_dim: usize,
    pub(crate) block_size: usize,
    pub(crate) first_point: usize,
    pub(crate) padded_points: usize,
    /// The point that the padding repeats.
    pub(crate) last_point: usize,
    /// The coefficients at each point, `[w][polynomial][component][point]`.
    pub(crate) a: &'a DeviceBuffer<F>,
    /// Reference coordinates, `[point][d]`.
    pub(crate) points: &'a DeviceBuffer<F>,
    /// J or K, if the operator needs it.
    pub(crate) mat: Option<Part<'a, F>>,
    /// The signed det J, if the operator needs it.
    pub(crate) det: Option<Part<'a, F>>,
    pub(crate) out: Part<'a, F>,
}

impl<F: Real> Launch<'_, F> {
    /// `eval_at_kernel`.
    pub(crate) fn evaluate(&self) -> Result<()> {
        let (l, padded) = (self.l, self.padded_points);
        let size = size_of::<F>();
        let plan =
            NativePlan::elementwise(self.client, self.kind, padded, size, l.tile, self.live)?;
        let mut target = self.out.0.share();
        // The coefficients stand in for an absent factor.
        let [a, points, mat, det, mut out] = borrow([
            Access::read(self.a)?,
            Access::read(self.points)?,
            Access::read(self.mat.map_or(self.a, |(data, _)| data))?,
            Access::read(self.det.map_or(self.a, |(data, _)| data))?,
            Access::write(&mut target)?,
        ])?;
        with_native_real!(F, T => {
            let task = Task::<T> {
                a: a.slice(),
                a_stride: padded,
                points: points.slice(),
                last_point: self.last_point,
                r: Recurrences::new(self.degree),
                cell: self.cell,
                poly_dim: self.poly_dim,
                factors: Factors {
                    mat: self.mat.map(|(_, first)| (mat.slice(), first)),
                    det: self.det.map(|(_, first)| (det.slice(), first)),
                    flags: None,
                    first_cell: self.first_point,
                    last_cell: self.last_point,
                    l,
                    nq: 1,
                },
                push: Push::new(l.mode),
                width: self.block_size * l.parts,
                lanes: plan.vector_size(),
            };
            let comps = task.width * l.mode.op_val_size(l.gdim);
            let out = &mut out.slice_mut::<T>()[self.out.1 * comps..][..padded * comps];
            let block = block_items(&plan, comps, l.tile);
            with_dims!(l, TD, GD, C => {
                plan.for_each_grain_mut(out, block * comps, |start, out| {
                    let (task, first) = (&task, start / comps);
                    if l.ref_vs() == 1 {
                        plan.dispatch_simd(Points::<T, TD, GD, 1, C> { task, first, out });
                    } else {
                        plan.dispatch_simd(Points::<T, TD, GD, TD, C> { task, first, out });
                    }
                });
            });
        });
        Ok(())
    }
}

/// One launch, borrowed by its workers. Points count from the launch's first.
struct Task<'a, F> {
    a: &'a [F],
    a_stride: usize,
    points: &'a [F],
    last_point: usize,
    r: Recurrences<F>,
    cell: CellType,
    poly_dim: usize,
    factors: Factors<'a, F>,
    push: Push,
    /// Numbers per DOF.
    width: usize,
    /// The plan's vector size: the most points per step.
    lanes: usize,
}

/// The whole tiles of one worker block, from point `first` on, with `G` reference components of
/// the basis functions and `C` of the operator.
struct Points<'a, F, const TD: usize, const GD: usize, const G: usize, const C: usize> {
    task: &'a Task<'a, F>,
    first: usize,
    out: &'a mut [F],
}

impl<F: NativeReal, const TD: usize, const GD: usize, const G: usize, const C: usize> Chunk
    for Points<'_, F, TD, GD, G, C>
{
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let t = self.task;
        let l = t.factors.l;
        let vs = l.mode.op_val_size(GD);
        let comps = t.width * vs;
        let zero = F::V::<A>::splat(arch, F::default());
        // One allocation each per worker block, reused by its steps.
        let mut a = vec![zero; t.poly_dim * G];
        let mut scratch = vec![[zero; 4]; t.r.scratch_len(t.cell)];
        for (i, out) in self.out.chunks_exact_mut(l.tile * comps).enumerate() {
            let first = self.first + i * l.tile;
            for lanes in tile_steps(l.tile, F::V::<A>::LANES.min(t.lanes), l.tile) {
                let s = Step {
                    tile: first,
                    lane: lanes.start,
                    len: lanes.len(),
                };
                let mut xi = [zero; 3];
                for (d, xi) in xi[..TD].iter_mut().enumerate() {
                    let mut x = [F::default(); tetraloma_device::VECTOR_PAD];
                    for (i, x) in x[..s.len].iter_mut().enumerate() {
                        let point = t.factors.first_cell + first + s.lane + i;
                        *x = t.points[point.min(t.last_point) * TD + d];
                    }
                    *xi = F::V::<A>::load_masked(arch, &x[..s.len]);
                }
                let m = t.factors.matrix(arch, s, 0);
                let det = t.factors.det(arch, s, 0);
                for w in 0..t.width {
                    for (row, x) in a.iter_mut().enumerate() {
                        let at = (w * t.poly_dim * G + row) * t.a_stride + first + s.lane;
                        *x = F::V::<A>::load_masked(arch, &t.a[at..][..s.len]);
                    }
                    let e = expansion::<F, A, TD, G>(arch, &t.r, t.cell, &xi, &a, &mut scratch);
                    let u = reference::<F, _, TD, C>(l.mode, &e);
                    let u = t.push.forward::<F, _, TD, GD, C>(&u, &m, det);
                    for (g, u) in u[..vs].iter().enumerate() {
                        let row = component(w, l.parts, vs, g) * l.tile + s.lane;
                        u.store_masked(&mut out[row..][..s.len]);
                    }
                }
            }
        }
    }
}

/// The reference components of `mode` from the map `e`, û_r at `[r][0]` and ∂_d û_r at
/// `[r][1 + d]`.
#[inline(always)]
fn reference<F: NativeReal, V: SimdVec<F>, const TD: usize, const C: usize>(
    mode: EvalMode,
    e: &Map<V>,
) -> [V; C] {
    std::array::from_fn(|c| match mode {
        EvalMode::IdentityValue
        | EvalMode::L2PiolaValue
        | EvalMode::CovariantValue
        | EvalMode::ContravariantValue => e[c][0],
        EvalMode::IdentityGrad => e[0][1 + c],
        EvalMode::CovariantCurl2d => e[1][1].sub(e[0][2]),
        EvalMode::CovariantCurl3d => {
            // ∂_i û_j − ∂_j û_i.
            let (i, j) = ((c + 1) % 3, (c + 2) % 3);
            e[j][1 + i].sub(e[i][1 + j])
        }
        EvalMode::ContravariantDiv => (1..TD).fold(e[0][1], |sum, t| sum.add(e[t][1 + t])),
    })
}
