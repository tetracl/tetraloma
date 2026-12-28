//! Evaluation and basis integration on the points of a rule: `eval::function_eval_body` and
//! `integrate::function_integrate_body`.
//!
//! Every operator reduces to the same contraction with weights W(q, k, c) for `C` reference
//! components, formed once per launch from the tabulation, followed (or preceded, for the
//! transpose) by a push-forward at the point.

use std::borrow::Cow;

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::native_simd::{Chunk, NativeReal, SimdArch, SimdVec, tile_steps};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, Real, VECTOR_PAD, with_native_real};
use tetraloma_geometry::{ChunkRange, QuadChunk};
use tetraloma_topology::Result;

use super::{block_items, for_each_cell_block};
use crate::eval::{EvalLayout, EvalMode};

/// `$body` with the constants `$td`, `$gd` and `$c`: the dimensions of the layout `$l` and its
/// reference components per point.
macro_rules! with_dims {
    ($l:expr, $td:ident, $gd:ident, $c:ident => $body:expr) => {
        with_dims!(@ $l, $td, $gd, $c, $body,
            (1, 1, 1), (1, 2, 1), (1, 3, 1), (2, 2, 1), (2, 2, 2), (2, 3, 1), (2, 3, 2),
            (3, 3, 1), (3, 3, 3))
    };
    (@ $l:expr, $td:ident, $gd:ident, $c:ident, $body:expr, $(($t:literal, $g:literal, $n:literal)),*) => {
        match ($l.tdim, $l.gdim, $l.ref_sum_comps()) {
            $(($t, $g, $n) => {
                const $td: usize = $t;
                const $gd: usize = $g;
                const $c: usize = $n;
                $body
            })*
            dims => unreachable!("no evaluation with dimensions {dims:?}"),
        }
    };
}
pub(super) use with_dims;

/// The map between the reference components û and the values u at a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Push {
    /// u = û.
    Identity,
    /// u = û / det J.
    PerDet,
    /// u = Kᵀ û.
    PinvT,
    /// u = J û / det J.
    Piola,
}

impl Push {
    pub(super) fn new(mode: EvalMode) -> Self {
        match mode {
            EvalMode::IdentityValue => Push::Identity,
            EvalMode::L2PiolaValue | EvalMode::CovariantCurl2d | EvalMode::ContravariantDiv => {
                Push::PerDet
            }
            EvalMode::IdentityGrad | EvalMode::CovariantValue => Push::PinvT,
            EvalMode::CovariantCurl3d | EvalMode::ContravariantValue => Push::Piola,
        }
    }

    /// The values u of û, the first `op_val_size` entries. `m` holds K(t, g) at g · TD + t, or
    /// J(g, t) at t · GD + g.
    #[inline(always)]
    pub(super) fn forward<
        F: NativeReal,
        V: SimdVec<F>,
        const TD: usize,
        const GD: usize,
        const C: usize,
    >(
        self,
        u: &[V; C],
        m: &[V; 9],
        det: V,
    ) -> [V; 3] {
        let mut out = [u[0]; 3];
        match self {
            Push::Identity => {}
            Push::PerDet => out[0] = u[0].div(det),
            Push::PinvT | Push::Piola => {
                for (g, out) in out[..GD].iter_mut().enumerate() {
                    let at = |t| {
                        if self == Push::PinvT {
                            g * TD + t
                        } else {
                            t * GD + g
                        }
                    };
                    *out = m[at(0)].mul(u[0]);
                    for (t, u) in u.iter().enumerate().skip(1) {
                        *out = m[at(t)].fma(*u, *out);
                    }
                    if self == Push::Piola {
                        *out = out.div(det);
                    }
                }
            }
        }
        out
    }

    /// |det J| times the transpose of [`Push::forward`]. `det` is |det J| for `Identity` and
    /// `PinvT`, and otherwise any number with the sign of det J.
    #[inline(always)]
    fn transpose<F: NativeReal, V: SimdVec<F>, const TD: usize, const GD: usize, const C: usize>(
        self,
        v: &[V; 3],
        m: &[V; 9],
        det: V,
        zero: V,
    ) -> [V; C] {
        let signed = |x: V| V::select(det.cmp_lt(zero), x.neg(), x);
        let mut out = [v[0]; C];
        match self {
            Push::Identity => out[0] = v[0].mul(det),
            Push::PerDet => out[0] = signed(v[0]),
            Push::PinvT | Push::Piola => {
                for (t, out) in out.iter_mut().enumerate() {
                    let at = |g| {
                        if self == Push::PinvT {
                            g * TD + t
                        } else {
                            t * GD + g
                        }
                    };
                    let mut sum = m[at(0)].mul(v[0]);
                    for (g, v) in v[..GD].iter().enumerate().skip(1) {
                        sum = m[at(g)].fma(*v, sum);
                    }
                    *out = if self == Push::PinvT {
                        det.mul(sum)
                    } else {
                        signed(sum)
                    };
                }
            }
        }
        out
    }
}

/// Where component `g` of number `w` (component and part) of a field stands at a point, with
/// `vs` components per value.
#[inline(always)]
pub(super) fn component(w: usize, parts: usize, vs: usize, g: usize) -> usize {
    w / parts * parts * vs + w % parts + g * parts
}

/// W(q, k, c) at (q · dim + k) · C + c, from the tabulation `[derivative][q][k][component]`.
fn weights<'a, F: NativeReal>(tab: &'a [F], l: &EvalLayout, nq: usize, dim: usize) -> Cow<'a, [F]> {
    let td = l.tdim;
    let block = nq * dim * l.ref_vs();
    // ∂_d φ_{k,t} of entry i = q · dim + k.
    let d = |d: usize, i: usize, t: usize| tab[(1 + d) * block + i * l.ref_vs() + t];
    let entries = 0..nq * dim;
    match l.mode {
        EvalMode::IdentityValue
        | EvalMode::L2PiolaValue
        | EvalMode::CovariantValue
        | EvalMode::ContravariantValue => Cow::Borrowed(&tab[..block]),
        EvalMode::IdentityGrad => entries
            .flat_map(|i| (0..td).map(move |t| d(t, i, 0)))
            .collect(),
        EvalMode::CovariantCurl2d => entries.map(|i| d(0, i, 1) - d(1, i, 0)).collect(),
        EvalMode::CovariantCurl3d => entries
            .flat_map(|i| {
                [
                    d(1, i, 2) - d(2, i, 1),
                    d(2, i, 0) - d(0, i, 2),
                    d(0, i, 1) - d(1, i, 0),
                ]
            })
            .collect(),
        EvalMode::ContravariantDiv => entries
            .map(|i| (1..td).fold(d(0, i, 0), |sum, t| sum + d(t, i, t)))
            .collect(),
    }
}

/// A chunk's buffer and the range's first cell, counted from the chunk's start.
pub(crate) type Part<'a, F> = (&'a DeviceBuffer<F>, usize);

/// The chunk of `chunks` that covers the range `r`, with `slot` its place in the slices of
/// `chunk_pairs_raw`.
pub(crate) fn part<'a, F: Real>(
    chunks: &'a [QuadChunk<F>],
    r: &ChunkRange<'_>,
    slot: usize,
) -> Part<'a, F> {
    let chunk = &chunks[r.chunks()[slot]];
    (&chunk.data, r.first_cell - chunk.first_cell)
}

/// One launch on a range of cells that every chunk covers.
pub(crate) struct Launch<'a, F: Real> {
    pub(crate) client: &'a Client,
    pub(crate) kind: KernelKind,
    /// As for `LaunchPlan::elementwise`.
    pub(crate) live: usize,
    pub(crate) l: EvalLayout,
    /// DOFs per cell.
    pub(crate) dim: usize,
    pub(crate) num_points: usize,
    pub(crate) block_size: usize,
    pub(crate) first_cell: usize,
    pub(crate) padded_cells: usize,
    /// The last cell whose flags are read.
    pub(crate) last_cell: usize,
    pub(crate) e: Part<'a, F>,
    /// The cells of a row of `e`.
    pub(crate) e_stride: usize,
    /// The field at the points.
    pub(crate) values: Part<'a, F>,
    /// The tabulation, for the transpose with the quadrature weights.
    pub(crate) tab: &'a DeviceBuffer<F>,
    /// J or K, if the operator needs it.
    pub(crate) mat: Option<Part<'a, F>>,
    /// det J, if the operator needs it.
    pub(crate) det: Option<Part<'a, F>>,
    /// The cell flags, if they decide the sign of det J.
    pub(crate) flags: Option<&'a DeviceBuffer<u32>>,
}

impl<F: Real> Launch<'_, F> {
    fn plan(&self) -> Result<NativePlan> {
        Ok(NativePlan::elementwise(
            self.client,
            self.kind,
            self.padded_cells,
            size_of::<F>(),
            self.l.tile,
            self.live,
        )?)
    }

    /// Requests for `mat`, `det` and `flags`; the tabulation stands in for an absent one.
    fn factors(&self) -> Result<[Access<'_>; 3]> {
        Ok([
            Access::read(self.mat.map_or(self.tab, |(data, _)| data))?,
            Access::read(self.det.map_or(self.tab, |(data, _)| data))?,
            match self.flags {
                Some(flags) => Access::read(flags)?,
                None => Access::read(self.tab)?,
            },
        ])
    }

    /// Numbers per point and cell of the field.
    fn comps(&self) -> usize {
        self.block_size * self.l.parts * self.l.mode.op_val_size(self.l.gdim)
    }

    /// `eval::function_eval_body`: the values at the points from the E-vector.
    pub(crate) fn evaluate(&self) -> Result<()> {
        let plan = self.plan()?;
        let mut target = self.values.0.share();
        let [mat, det, flags] = self.factors()?;
        let [e, tab, mat, det, flags, mut out] = borrow([
            Access::read(self.e.0)?,
            Access::read(self.tab)?,
            mat,
            det,
            flags,
            Access::write(&mut target)?,
        ])?;
        with_native_real!(F, T => {
            let task = Task::<T> {
                weights: weights(tab.slice(), &self.l, self.num_points, self.dim),
                factors: Factors {
                    mat: self.mat.map(|(_, first)| (mat.slice(), first)),
                    det: self.det.map(|(_, first)| (det.slice(), first)),
                    flags: self.flags.map(|_| flags.slice()),
                    first_cell: self.first_cell,
                    last_cell: self.last_cell,
                    l: self.l,
                    nq: self.num_points,
                },
                push: Push::new(self.l.mode),
                dim: self.dim,
                width: self.block_size * self.l.parts,
                lanes: plan.vector_size(),
            };
            let per_cell = self.num_points * self.comps();
            let out = &mut out.slice_mut::<T>()[self.values.1 * per_cell..]
                [..self.padded_cells * per_cell];
            let cells = block_items(&plan, per_cell, self.l.tile);
            let e = &e.slice::<T>()[self.e.1..];
            with_dims!(self.l, TD, GD, C => {
                plan.for_each_grain_mut(out, cells * per_cell, |start, out| {
                    plan.dispatch_simd(Evaluate::<T, TD, GD, C> {
                        task: &task,
                        e,
                        e_stride: self.e_stride,
                        first: start / per_cell,
                        out,
                    });
                });
            });
        });
        Ok(())
    }

    /// `integrate::function_integrate_body`: the E-vector of the integrals against the basis,
    /// from the values at the points.
    pub(crate) fn integrate(&self) -> Result<()> {
        let plan = self.plan()?;
        let mut target = self.e.0.share();
        let [mat, det, flags] = self.factors()?;
        let [values, tab, mat, det, flags, mut out] = borrow([
            Access::read(self.values.0)?,
            Access::read(self.tab)?,
            mat,
            det,
            flags,
            Access::write(&mut target)?,
        ])?;
        with_native_real!(F, T => {
            let task = Task::<T> {
                weights: weights(tab.slice(), &self.l, self.num_points, self.dim),
                factors: Factors {
                    mat: self.mat.map(|(_, first)| (mat.slice(), first)),
                    det: self.det.map(|(_, first)| (det.slice(), first)),
                    flags: self.flags.map(|_| flags.slice()),
                    first_cell: self.first_cell,
                    last_cell: self.last_cell,
                    l: self.l,
                    nq: self.num_points,
                },
                push: Push::new(self.l.mode),
                dim: self.dim,
                width: self.block_size * self.l.parts,
                lanes: plan.vector_size(),
            };
            let rows = self.dim * task.width;
            let out = &mut out.slice_mut::<T>()[..rows * self.e_stride];
            let values = &values.slice::<T>()[self.values.1 * self.num_points * self.comps()..];
            let range = [self.e.1, self.padded_cells];
            let block = block_items(&plan, rows, self.l.tile);
            with_dims!(self.l, TD, GD, C => {
                for_each_cell_block(&plan, out, self.e_stride, range, block, |cell, rows| {
                    plan.dispatch_simd(Integrate::<T, TD, GD, C> {
                        task: &task,
                        values,
                        first: cell - self.e.1,
                        rows,
                    });
                });
            });
        });
        Ok(())
    }
}

/// One launch, borrowed by its workers. Cells count from the launch's first.
struct Task<'a, F: Clone> {
    /// [`weights`].
    weights: Cow<'a, [F]>,
    factors: Factors<'a, F>,
    push: Push,
    dim: usize,
    /// Numbers per DOF.
    width: usize,
    /// The plan's vector size: the most cells per step.
    lanes: usize,
}

/// The geometry at the points of a launch.
pub(super) struct Factors<'a, F> {
    /// J or K, and det J, `[tile][q][component][cell]`, with the launch's first cell.
    pub(super) mat: Option<(&'a [F], usize)>,
    pub(super) det: Option<(&'a [F], usize)>,
    pub(super) flags: Option<&'a [u32]>,
    pub(super) first_cell: usize,
    pub(super) last_cell: usize,
    pub(super) l: EvalLayout,
    pub(super) nq: usize,
}

/// The cells of one step: `len` of them from `lane` on in the tile that starts at cell `tile`.
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub(super) tile: usize,
    pub(super) lane: usize,
    pub(super) len: usize,
}

impl<F: NativeReal> Factors<'_, F> {
    /// The matrix at point `q`, or zeros.
    #[inline(always)]
    pub(super) fn matrix<A: SimdArch>(&self, arch: A, s: Step, q: usize) -> [F::V<A>; 9] {
        let mut m = [F::V::<A>::splat(arch, F::default()); 9];
        if let Some((data, first)) = self.mat {
            let len = self.l.tdim * self.l.gdim;
            let base = ((first + s.tile) * self.nq + q * self.l.tile) * len + s.lane;
            for (c, m) in m[..len].iter_mut().enumerate() {
                *m = F::V::<A>::load_masked(arch, &data[base + c * self.l.tile..][..s.len]);
            }
        }
        m
    }

    /// det J at point `q`, or one.
    #[inline(always)]
    pub(super) fn det<A: SimdArch>(&self, arch: A, s: Step, q: usize) -> F::V<A> {
        match self.det {
            Some((data, first)) => {
                let base = (first + s.tile) * self.nq + q * self.l.tile + s.lane;
                F::V::<A>::load_masked(arch, &data[base..][..s.len])
            }
            None => F::V::<A>::splat(arch, F::narrow(1.0)),
        }
    }

    /// −1 for the cells whose normal is flipped, 1 for the others.
    #[inline(always)]
    fn sides<A: SimdArch>(&self, arch: A, s: Step) -> F::V<A> {
        let mut sides = [F::narrow(1.0); VECTOR_PAD];
        if let Some(flags) = self.flags {
            for (i, side) in sides[..s.len].iter_mut().enumerate() {
                let cell = (self.first_cell + s.tile + s.lane + i).min(self.last_cell);
                if flags[cell] & 1 == 1 {
                    *side = F::narrow(-1.0);
                }
            }
        }
        F::V::<A>::load_masked(arch, &sides[..s.len])
    }
}

/// The whole tiles of one worker block, from cell `first` on.
struct Evaluate<'a, F: Clone, const TD: usize, const GD: usize, const C: usize> {
    task: &'a Task<'a, F>,
    e: &'a [F],
    e_stride: usize,
    first: usize,
    out: &'a mut [F],
}

impl<F: NativeReal, const TD: usize, const GD: usize, const C: usize> Chunk
    for Evaluate<'_, F, TD, GD, C>
{
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let t = self.task;
        let (l, nq) = (t.factors.l, t.factors.nq);
        let (tile, parts) = (l.tile, l.parts);
        let vs = l.mode.op_val_size(GD);
        let comps = t.width * vs;
        let zero = F::V::<A>::splat(arch, F::default());
        // The coefficients [w][k] of a step's cells. One allocation per worker block.
        let mut x = vec![zero; t.width * t.dim];
        for (i, out) in self.out.chunks_exact_mut(tile * nq * comps).enumerate() {
            let first = self.first + i * tile;
            for lanes in tile_steps(tile, F::V::<A>::LANES.min(t.lanes), tile) {
                let s = Step {
                    tile: first,
                    lane: lanes.start,
                    len: lanes.len(),
                };
                for (w, x) in x.chunks_exact_mut(t.dim).enumerate() {
                    for (k, x) in x.iter_mut().enumerate() {
                        let at = (k * t.width + w) * self.e_stride + first + s.lane;
                        *x = F::V::<A>::load_masked(arch, &self.e[at..][..s.len]);
                    }
                }
                let sides = t.factors.sides(arch, s);
                for q in 0..nq {
                    let m = t.factors.matrix(arch, s, q);
                    let mut det = t.factors.det(arch, s, q);
                    if t.factors.flags.is_some() {
                        det = F::V::<A>::select(sides.cmp_lt(zero), det.neg(), det);
                    }
                    let weights = t.weights[q * t.dim * C..][..t.dim * C].as_chunks::<C>().0;
                    for (w, x) in x.chunks_exact(t.dim).enumerate() {
                        let mut u = [zero; C];
                        for (u, &weight) in u.iter_mut().zip(&weights[0]) {
                            *u = x[0].mul(F::V::<A>::splat(arch, weight));
                        }
                        for (x, weight) in x.iter().zip(weights).skip(1) {
                            for (u, &weight) in u.iter_mut().zip(weight) {
                                *u = x.fma(F::V::<A>::splat(arch, weight), *u);
                            }
                        }
                        let u = t.push.forward::<F, _, TD, GD, C>(&u, &m, det);
                        for (g, u) in u[..vs].iter().enumerate() {
                            let row = (q * comps + component(w, parts, vs, g)) * tile + s.lane;
                            u.store_masked(&mut out[row..][..s.len]);
                        }
                    }
                }
            }
        }
    }
}

/// Whole tiles of cells of an E-vector chunk, from cell `first` of the launch on.
struct Integrate<'a, 'b, F: Clone, const TD: usize, const GD: usize, const C: usize> {
    task: &'a Task<'a, F>,
    values: &'a [F],
    first: usize,
    /// Row `k * width + w`.
    rows: &'a mut [&'b mut [F]],
}

impl<F: NativeReal, const TD: usize, const GD: usize, const C: usize> Chunk
    for Integrate<'_, '_, F, TD, GD, C>
{
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let t = self.task;
        let (l, nq) = (t.factors.l, t.factors.nq);
        let (tile, parts) = (l.tile, l.parts);
        let vs = l.mode.op_val_size(GD);
        let comps = t.width * vs;
        let zero = F::V::<A>::splat(arch, F::default());
        // The integrals [w][k] of a step's cells. One allocation per worker block.
        let mut x = vec![zero; t.width * t.dim];
        for start in (0..self.rows[0].len()).step_by(tile) {
            for lanes in tile_steps(tile, F::V::<A>::LANES.min(t.lanes), tile) {
                let s = Step {
                    tile: self.first + start,
                    lane: lanes.start,
                    len: lanes.len(),
                };
                let sides = t.factors.sides(arch, s);
                for q in 0..nq {
                    let m = t.factors.matrix(arch, s, q);
                    // Without det J only its sign counts: that of the cell's side.
                    let det = match (t.push, t.factors.det) {
                        (Push::Identity | Push::PinvT, _) => t.factors.det(arch, s, q).abs(),
                        (_, Some(_)) if t.factors.flags.is_none() => t.factors.det(arch, s, q),
                        _ => sides,
                    };
                    let weights = t.weights[q * t.dim * C..][..t.dim * C].as_chunks::<C>().0;
                    let base = (s.tile * nq + q * tile) * comps + s.lane;
                    for (w, x) in x.chunks_exact_mut(t.dim).enumerate() {
                        let mut v = [zero; 3];
                        for (g, v) in v[..vs].iter_mut().enumerate() {
                            let at = base + component(w, parts, vs, g) * tile;
                            *v = F::V::<A>::load_masked(arch, &self.values[at..][..s.len]);
                        }
                        let v = t.push.transpose::<F, _, TD, GD, C>(&v, &m, det, zero);
                        for (x, weight) in x.iter_mut().zip(weights) {
                            for (c, (v, &weight)) in v.iter().zip(weight).enumerate() {
                                let weight = F::V::<A>::splat(arch, weight);
                                *x = if q == 0 && c == 0 {
                                    v.mul(weight)
                                } else {
                                    v.fma(weight, *x)
                                };
                            }
                        }
                    }
                }
                for (w, x) in x.chunks_exact(t.dim).enumerate() {
                    for (k, x) in x.iter().enumerate() {
                        let row = &mut self.rows[k * t.width + w];
                        x.store_masked(&mut row[start + s.lane..][..s.len]);
                    }
                }
            }
        }
    }
}
