//! The pull-back and the factors at per-cell points on the native CPU backend
//! (docs/plans/M25.md, T2; ADR-0092): the kernels of [`crate::pull_back`] with the basis
//! evaluator of [`crate::basis_eval::native`].
//!
//! A worker takes whole tiles and steps through a tile one register at a time. The pull-back
//! forms the coordinate map's coefficients of the register's cells in its own scratch, so there
//! is no set-up launch. Every lane runs `max_iterations` Newton steps; converged lanes are frozen
//! by masks (ADR-0039, item 13), so no value of one lane decides what another computes, and the
//! results are bitwise equal across register widths, tiles, chunks and thread counts.

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::native_simd::{Chunk, NativeReal, SimdArch, SimdVec, tile_steps};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, Real, VECTOR_PAD, with_native_real};
use tetraloma_dims::CellType;
use tetraloma_topology::Result;

use crate::basis_eval::native::{Map, Recurrences, expansion};
use crate::native_factors::{Matrix, detj, pinv};
use crate::pull_back::{BOX, centroid};
use crate::sumfact::native_pull_back::{TensorSetUp, tensor_map};
use crate::{GeomLayout, QuadChunk};

/// `$body` with the constants `$td` and `$gd` of the layout `$l`.
macro_rules! with_dims {
    ($l:expr, $td:ident, $gd:ident => $body:expr) => {
        with_dims!(@ $l, $td, $gd, $body, (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
    };
    (@ $l:expr, $td:ident, $gd:ident, $body:expr, $(($t:literal, $g:literal)),*) => {
        match ($l.tdim, $l.gdim) {
            $(($t, $g) => {
                const $td: usize = $t;
                const $gd: usize = $g;
                $body
            })*
            dims => unreachable!("no cells of dimensions {dims:?}"),
        }
    };
}

/// The items (cells or points) of one worker block, whole tiles: about the plan's block of
/// `values` numbers per item, so that costly items are shared out in small blocks.
pub(crate) fn block_items(plan: &NativePlan, values: usize, tile: usize) -> usize {
    (plan.chunk_size() / values)
        .next_multiple_of(tile)
        .max(tile)
}

/// A field or E-vector chunk with the first cell of the launch, counted from the chunk's start.
pub(crate) struct Part<'a, F: Real> {
    data: &'a DeviceBuffer<F>,
    first: usize,
    /// The chunk's cells padded to `VECTOR_PAD`: the row stride of an E-vector.
    stride: usize,
}

impl<'a, F: Real> Part<'a, F> {
    /// `chunk` from the cell `first_cell` of the block on.
    pub(crate) fn new(chunk: &'a QuadChunk<F>, first_cell: usize) -> Self {
        Part {
            data: &chunk.data,
            first: first_cell - chunk.first_cell,
            stride: chunk.num_cells.next_multiple_of(VECTOR_PAD),
        }
    }
}

/// The arguments of [`pull_back`] besides its chunks.
pub(crate) struct Options<'a, F: Real> {
    pub(crate) cell: CellType,
    pub(crate) degree: u32,
    pub(crate) l: GeomLayout,
    /// `EVector::coefficients`, or `EVector::tensor_coefficients` if `tensor`.
    pub(crate) data: &'a DeviceBuffer<F>,
    /// Whether the strategy is `sumfact`.
    pub(crate) tensor: bool,
    pub(crate) max_iterations: u32,
    pub(crate) tolerance: f64,
    /// As for `LaunchPlan::elementwise`.
    pub(crate) live: usize,
}

/// The pull-back of the points `x` of `padded_cells` cells with the E-vector `xe`, on `client`'s
/// pool, into `xi` and `step`.
pub(crate) fn pull_back<F: Real>(
    client: &Client,
    padded_cells: usize,
    [x, xe, xi, step]: [Part<'_, F>; 4],
    o: &Options<'_, F>,
) -> Result<()> {
    let l = o.l;
    let plan = NativePlan::elementwise(
        client,
        KernelKind::PullBack,
        padded_cells,
        size_of::<F>(),
        l.tile,
        o.live,
    )?;
    let (mut xi_target, mut step_target) = (xi.data.share(), step.data.share());
    let [xs, xes, data, mut xis, mut steps] = borrow([
        Access::read(x.data)?,
        Access::read(xe.data)?,
        Access::read(o.data)?,
        Access::write(&mut xi_target)?,
        Access::write(&mut step_target)?,
    ])?;
    let (nq, nodes) = (l.num_points, l.nodes_per_cell);
    with_native_real!(F, T => {
        let data = data.slice::<T>();
        let n = o.degree as usize + 1;
        let (set_up, origin) = if o.tensor {
            let tensor = TensorSetUp::parse(data, o.cell, nodes, n, l.gdim);
            (SetUp::Tensor(tensor), &data[2..])
        } else {
            (SetUp::Dense(&data[..nodes * nodes]), &data[nodes * nodes + 2..])
        };
        let xi = &mut xis.slice_mut::<T>()[xi.first * nq * l.tdim..]
            [..padded_cells * nq * l.tdim];
        let step = &mut steps.slice_mut::<T>()[step.first * nq..][..padded_cells * nq];
        let cells = block_items(&plan, nq * l.tdim, l.tile);
        with_dims!(l, TD, GD => {
            let task = Task::<T, GD> {
                x: &xs.slice::<T>()[x.first * nq * GD..],
                xe: &xes.slice::<T>()[xe.first..],
                xe_stride: xe.stride,
                set_up,
                origin: std::array::from_fn(|g| origin[g]),
                start: std::array::from_fn(|d| {
                    T::narrow(if d < TD { centroid(o.cell, d).into() } else { 0.0 })
                }),
                r: Recurrences::new(o.degree as usize),
                cell: o.cell,
                n,
                l,
                max_iterations: o.max_iterations,
                tolerance: T::narrow(o.tolerance),
                width: plan.vector_size(),
            };
            let mut blocks: Vec<_> = xi
                .chunks_mut(cells * nq * TD)
                .zip(step.chunks_mut(cells * nq))
                .collect();
            plan.for_each_grain_mut(&mut blocks, 1, |b, block| {
                let (xi, step) = &mut block[0];
                plan.dispatch_simd(Tiles::<T, TD, GD> {
                    task: &task,
                    first: b * cells,
                    xi,
                    step,
                });
            });
        });
    });
    Ok(())
}

/// How the coordinate map's coefficients a = C'x are formed.
enum SetUp<'a, F> {
    /// `loops`: C', row-major.
    Dense(&'a [F]),
    /// `sumfact`.
    Tensor(TensorSetUp<'a, F>),
}

/// One launch, borrowed by its workers. Cells count from the launch's first.
struct Task<'a, F, const GD: usize> {
    x: &'a [F],
    xe: &'a [F],
    xe_stride: usize,
    set_up: SetUp<'a, F>,
    origin: [F; GD],
    /// The vertex centroid.
    start: [F; 3],
    r: Recurrences<F>,
    cell: CellType,
    /// Nodes per direction.
    n: usize,
    l: GeomLayout,
    max_iterations: u32,
    tolerance: F,
    /// The plan's vector size: the most cells per step.
    width: usize,
}

/// The whole tiles of one worker block, from cell `first` on.
struct Tiles<'a, F, const TD: usize, const GD: usize> {
    task: &'a Task<'a, F, GD>,
    first: usize,
    xi: &'a mut [F],
    step: &'a mut [F],
}

impl<F: NativeReal, const TD: usize, const GD: usize> Chunk for Tiles<'_, F, TD, GD> {
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let t = self.task;
        let (tile, nq, nodes) = (t.l.tile, t.l.num_points, t.l.nodes_per_cell);
        let zero = F::V::<A>::splat(arch, F::default());
        // One allocation each per worker block, reused by its tiles.
        let mut x = vec![zero; nodes * GD];
        let mut a = x.clone();
        let mut work = vec![zero; 2 * nodes];
        let mut scratch = vec![[zero; 4]; t.r.scratch_len(t.cell)];
        let newton = Newton::<F::V<A>> {
            tolerance: F::V::<A>::splat(arch, t.tolerance),
            largest: F::V::<A>::splat(arch, F::LARGEST),
            low: F::V::<A>::splat(arch, F::narrow(BOX[0].into())),
            high: F::V::<A>::splat(arch, F::narrow(BOX[1].into())),
        };
        let start = t.start.map(|x| F::V::<A>::splat(arch, x));
        let tiles = self.xi.chunks_exact_mut(tile * nq * TD);
        for (i, (xi, step)) in tiles.zip(self.step.chunks_exact_mut(tile * nq)).enumerate() {
            let first = self.first + i * tile;
            for lanes in tile_steps(tile, F::V::<A>::LANES.min(t.width), tile) {
                for (row, x) in x.iter_mut().enumerate() {
                    let at = row * t.xe_stride + first;
                    let cells = at + lanes.start..at + lanes.end;
                    *x = F::V::<A>::load_masked(arch, &t.xe[cells]);
                }
                match &t.set_up {
                    SetUp::Dense(c) => dense::<F, A, GD>(arch, c, &x, &mut a),
                    SetUp::Tensor(s) => s.apply::<A, TD, GD>(arch, &x, &mut a, &mut work),
                }
                drop_tiny::<F, A, GD>(arch, &mut a);
                for q in 0..nq {
                    // The point relative to the origin.
                    let mut y = [zero; 3];
                    for (g, (y, &origin)) in y.iter_mut().zip(&t.origin).enumerate() {
                        let at = (first * nq + q * tile) * GD + g * tile;
                        let x = &t.x[at + lanes.start..at + lanes.end];
                        let origin = F::V::<A>::splat(arch, origin);
                        *y = F::V::<A>::load_masked(arch, x).sub(origin);
                    }
                    let mut s = State::<F, A> {
                        xi: start,
                        last: newton.largest,
                        frozen: zero.cmp_lt(zero),
                    };
                    for _ in 0..t.max_iterations {
                        let e = match &t.set_up {
                            SetUp::Dense(_) => expansion::<F, A, TD, GD>(
                                arch,
                                &t.r,
                                t.cell,
                                &s.xi,
                                &a,
                                &mut scratch,
                            ),
                            SetUp::Tensor(_) => tensor_map::<F, A, TD, GD>(
                                arch,
                                &t.r,
                                t.cell,
                                t.n,
                                &s.xi,
                                &a,
                                &mut scratch,
                            ),
                        };
                        update::<F, A, TD, GD>(arch, &newton, &e, &y, &mut s);
                    }
                    for (d, x) in s.xi[..TD].iter().enumerate() {
                        let row = (q * TD + d) * tile;
                        x.store_masked(&mut xi[row + lanes.start..row + lanes.end]);
                    }
                    let row = q * tile;
                    s.last
                        .store_masked(&mut step[row + lanes.start..row + lanes.end]);
                }
            }
        }
    }
}

/// a(k, g) = Σ_j `c`(k, j) x(j, g), both `[k][g]`.
#[inline(always)]
fn dense<F: NativeReal, A: SimdArch, const GD: usize>(
    arch: A,
    c: &[F],
    x: &[F::V<A>],
    a: &mut [F::V<A>],
) {
    let nodes = x.len() / GD;
    for (row, a) in c.chunks_exact(nodes).zip(a.as_chunks_mut::<GD>().0) {
        let mut sum = [F::V::<A>::splat(arch, F::default()); GD];
        for (&c, x) in row.iter().zip(x.as_chunks::<GD>().0) {
            let c = F::V::<A>::splat(arch, c);
            for (sum, x) in sum.iter_mut().zip(x) {
                *sum = c.fma(*x, *sum);
            }
        }
        *a = sum;
    }
}

/// Sets the coefficients `[k][g]` to 0 that are close to the subnormal numbers and at the same
/// time below ε² of the largest coefficient of their coordinate, far below its rounding error.
/// Where the coordinates cancel in several directions, rounding leaves subnormal numbers, and
/// every point multiplies by them in every iteration. That takes over 100 cycles each on Intel
/// CPUs. The coefficients of a tiny or thin cell are small, but not beside each other, and stay.
#[inline(always)]
fn drop_tiny<F: NativeReal, A: SimdArch, const GD: usize>(arch: A, a: &mut [F::V<A>]) {
    let (tiny, relative) = if size_of::<F>() == size_of::<f32>() {
        (1e-30, f64::from(f32::EPSILON).powi(2))
    } else {
        (1e-300, f64::EPSILON.powi(2))
    };
    let zero = F::V::<A>::splat(arch, F::default());
    let tiny = F::V::<A>::splat(arch, F::narrow(tiny));
    let relative = F::V::<A>::splat(arch, F::narrow(relative));
    let rows = a.as_chunks_mut::<GD>().0;
    let mut limit = [zero; GD];
    for row in &*rows {
        for (limit, a) in limit.iter_mut().zip(row) {
            *limit = limit.max(a.abs());
        }
    }
    for limit in &mut limit {
        *limit = limit.mul(relative).min(tiny);
    }
    for row in rows {
        for (a, limit) in row.iter_mut().zip(limit) {
            *a = F::V::<A>::select(a.abs().cmp_lt(limit), zero, *a);
        }
    }
}

/// The constants of the Newton step.
struct Newton<V> {
    tolerance: V,
    largest: V,
    low: V,
    high: V,
}

/// The iterates of one register: ξ, |Δ|∞ of the last step a lane made, and the converged lanes.
struct State<F: NativeReal, A: SimdArch> {
    xi: [F::V<A>; 3],
    last: F::V<A>,
    frozen: <F::V<A> as SimdVec<F>>::Mask,
}

/// `pull_back::newton_update`: Δ = K(ξ)(y − X(ξ)) from the map `e` at ξ, and |Δ|∞ with a
/// non-finite component counting as the largest value. Lanes that are not frozen move to ξ + Δ,
/// clamped to [`BOX`], record the unclamped |Δ|∞ and freeze once it is at most the tolerance
/// (ADR-0046, ADR-0047).
#[inline(always)]
fn update<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    arch: A,
    c: &Newton<F::V<A>>,
    e: &Map<F::V<A>>,
    y: &[F::V<A>; 3],
    s: &mut State<F, A>,
) {
    let select = F::V::<A>::select;
    let k = pinv::<F, A, TD, GD>(arch, &jacobian::<_, TD, GD>(e));
    let mut r = *y;
    for (r, e) in r[..GD].iter_mut().zip(e) {
        *r = r.sub(e[0]);
    }
    let mut size = c.largest;
    let mut finite = c.largest.cmp_eq(c.largest);
    let mut moved = s.xi;
    for t in 0..TD {
        let mut delta = k[t].mul(r[0]);
        for g in 1..GD {
            delta = k[g * TD + t].fma(r[g], delta);
        }
        let m = delta.abs();
        size = if t == 0 {
            m
        } else {
            select(size.cmp_lt(m), m, size)
        };
        // False for a NaN.
        finite = F::V::<A>::mask_and(arch, finite, m.cmp_le(c.largest));
        let x = moved[t].add(delta);
        let x = select(x.cmp_lt(c.low), c.low, x);
        moved[t] = select(c.high.cmp_lt(x), c.high, x);
    }
    size = select(finite, size, c.largest);
    for (x, moved) in s.xi[..TD].iter_mut().zip(moved) {
        *x = select(s.frozen, *x, moved);
    }
    s.last = select(s.frozen, s.last, size);
    s.frozen = F::V::<A>::mask_or(arch, s.frozen, size.cmp_le(c.tolerance));
}

/// J of the map `e`, in the order of [`Matrix`].
#[inline(always)]
fn jacobian<V: Copy, const TD: usize, const GD: usize>(e: &Map<V>) -> Matrix<V> {
    let mut j = [e[0][0]; 9];
    for d in 0..TD {
        for g in 0..GD {
            j[d * GD + g] = e[g][1 + d];
        }
    }
    j
}

/// `pull_back::pull_back_setup_kernel` for a whole E-vector chunk of `nodes` nodes per cell in
/// dimension `gd`: a(k, g) = Σ_j C'(k, j) x(j, g), rows (k, g) of `padded` cells like the chunk.
pub(crate) fn set_up<F: Real>(
    client: &Client,
    xe: &DeviceBuffer<F>,
    coefficients: &DeviceBuffer<F>,
    a: &DeviceBuffer<F>,
    padded: usize,
    [nodes, gd]: [usize; 2],
    tile: usize,
) -> Result<()> {
    /// A run of entries of `a`, from entry `first` on.
    struct Run<'a, F> {
        x: &'a [F],
        c: &'a [F],
        out: &'a mut [F],
        first: usize,
        padded: usize,
        nodes: usize,
        gd: usize,
        width: usize,
    }
    impl<F: NativeReal> Chunk for Run<'_, F> {
        type Output = ();

        #[inline(always)]
        fn run<A: SimdArch>(self, arch: A) {
            let lanes = F::V::<A>::LANES.min(self.width);
            let (mut at, end) = (self.first, self.first + self.out.len());
            while at < end {
                let (row, cell) = (at / self.padded, at % self.padded);
                let (k, g) = (row / self.gd, row % self.gd);
                let len = lanes.min(self.padded - cell).min(end - at);
                let mut sum = F::V::<A>::splat(arch, F::default());
                let c = &self.c[k * self.nodes..][..self.nodes];
                for (j, &c) in c.iter().enumerate() {
                    let x = &self.x[(j * self.gd + g) * self.padded + cell..][..len];
                    let x = F::V::<A>::load_masked(arch, x);
                    sum = F::V::<A>::splat(arch, c).fma(x, sum);
                }
                sum.store_masked(&mut self.out[at - self.first..][..len]);
                at += len;
            }
        }
    }

    let plan = NativePlan::elementwise(
        client,
        KernelKind::PullBack,
        padded,
        size_of::<F>(),
        tile,
        2 * gd + 2,
    )?;
    let mut target = a.share();
    let [x, c, mut out] = borrow([
        Access::read(xe)?,
        Access::read(coefficients)?,
        Access::write(&mut target)?,
    ])?;
    with_native_real!(F, T => {
        let (x, c) = (x.slice::<T>(), c.slice::<T>());
        let out = &mut out.slice_mut::<T>()[..nodes * gd * padded];
        plan.for_each_grain_mut(out, block_items(&plan, nodes, tile), |first, out| {
            plan.dispatch_simd(Run {
                x,
                c,
                out,
                first,
                padded,
                nodes,
                gd,
                width: plan.vector_size(),
            });
        });
    });
    Ok(())
}

/// The points of a launch over `num` points from point `first` on, padded to `padded` by
/// repeating the last one.
#[derive(Clone, Copy)]
pub(crate) struct PointRange {
    pub(crate) first: usize,
    pub(crate) num: usize,
    pub(crate) padded: usize,
}

impl PointRange {
    /// The point of entry `i`.
    #[inline(always)]
    fn point(&self, i: usize) -> usize {
        self.first + i.min(self.num - 1)
    }
}

/// `pull_back::gather_cell_a_to_points_kernel`: copies row (column, cell) of the chunk `a` of
/// the cells `chunk`, `stride` apart, to every point whose cell the chunk holds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather<F: Real>(
    plan: &NativePlan,
    a: &DeviceBuffer<F>,
    chunk: std::ops::Range<usize>,
    stride: usize,
    cells: &DeviceBuffer<u32>,
    last_cell: usize,
    points: PointRange,
    columns: usize,
    out: &DeviceBuffer<F>,
) -> Result<()> {
    let mut target = out.share();
    let [a, cells, mut out] = borrow([
        Access::read(a)?,
        Access::read(cells)?,
        Access::write(&mut target)?,
    ])?;
    let (a, cells) = (a.slice::<F>(), cells.slice::<u32>());
    let out = &mut out.slice_mut::<F>()[..columns * points.padded];
    plan.for_each_mut(out, |first, block| {
        for (at, v) in (first..).zip(block) {
            let (column, i) = (at / points.padded, at % points.padded);
            let cell = (cells[points.point(i)] as usize).min(last_cell);
            if chunk.contains(&cell) {
                *v = a[column * stride + cell - chunk.start];
            }
        }
    });
    Ok(())
}

/// The buffers of [`factors`] besides its outputs.
pub(crate) struct PointInputs<'a, F: Real> {
    /// The gathered coefficients, `[column][point]` with `points.padded` points per row.
    pub(crate) a: &'a DeviceBuffer<F>,
    /// The reference points, `[point][tdim]`.
    pub(crate) xi: &'a DeviceBuffer<F>,
    pub(crate) cells: &'a DeviceBuffer<u32>,
    /// The cell flags, read for det J of surfaces only.
    pub(crate) flags: &'a DeviceBuffer<u32>,
    pub(crate) last_cell: usize,
    pub(crate) points: PointRange,
}

/// The outputs of [`factors`] for J, its pseudo-inverse K and det J: a chunk and its first point
/// to write, or `None` for a factor that is not wanted.
pub(crate) type FactorChunks<'a, F> = [Option<(&'a DeviceBuffer<F>, usize)>; 3];

/// `pull_back::cell_points_factors_kernel` for all wanted factors at once: they share one basis
/// evaluation per point.
pub(crate) fn factors<F: Real>(
    plan: &NativePlan,
    cell: CellType,
    degree: u32,
    l: GeomLayout,
    inputs: &PointInputs<'_, F>,
    out: FactorChunks<'_, F>,
) -> Result<()> {
    let mut targets = out.map(|o| o.map(|(data, _)| data.share()));
    // An output that is not wanted takes a second read of the coefficients, which is not used.
    let [jac, pinv, det] = targets.each_mut().map(|t| match t {
        Some(t) => Access::write(t),
        None => Access::read(inputs.a),
    });
    let [a, xi, cells, flags, jac, pinv, det] = borrow([
        Access::read(inputs.a)?,
        Access::read(inputs.xi)?,
        Access::read(inputs.cells)?,
        Access::read(inputs.flags)?,
        jac?,
        pinv?,
        det?,
    ])?;
    let mut borrowed = [jac, pinv, det];
    let matrix = l.tdim * l.gdim;
    with_native_real!(F, T => {
        let task = PointTask::<T> {
            a: a.slice::<T>(),
            xi: xi.slice::<T>(),
            cells: cells.slice::<u32>(),
            flags: flags.slice::<u32>(),
            last_cell: inputs.last_cell,
            points: inputs.points,
            r: Recurrences::new(degree as usize),
            cell,
            nodes: tetraloma_refcell::num_lagrange_nodes(cell, degree),
            tile: l.tile,
            width: plan.vector_size(),
        };
        let (padded, sizes) = (inputs.points.padded, [matrix, matrix, 1]);
        let points = block_items(plan, task.nodes * l.gdim, l.tile);
        let mut k = 0;
        let mut blocks = borrowed.each_mut().map(|b| {
            let (first, len) = (out[k].map(|(_, first)| first), sizes[k]);
            k += 1;
            let data = match first {
                Some(first) => &mut b.slice_mut::<T>()[first * len..][..padded * len],
                None => &mut [],
            };
            data.chunks_mut(points * len)
        });
        let mut jobs: Vec<_> = (0..padded)
            .step_by(points)
            .map(|first| (first, blocks.each_mut().map(|b| b.next().unwrap_or_default())))
            .collect();
        with_dims!(l, TD, GD => {
            plan.for_each_grain_mut(&mut jobs, 1, |_, job| {
                let (first, out) = &mut job[0];
                plan.dispatch_simd(PointTiles::<T, TD, GD> {
                    task: &task,
                    first: *first,
                    points: points.min(padded - *first),
                    out: out.each_mut().map(|o| &mut **o),
                });
            })
        });
    });
    Ok(())
}

/// One launch of [`factors`], borrowed by its workers. Points count from the launch's first.
struct PointTask<'a, F> {
    a: &'a [F],
    xi: &'a [F],
    cells: &'a [u32],
    flags: &'a [u32],
    last_cell: usize,
    points: PointRange,
    r: Recurrences<F>,
    cell: CellType,
    nodes: usize,
    tile: usize,
    width: usize,
}

/// The whole tiles of one worker block of `points` points, from point `first` on. An output that
/// is not wanted is empty.
struct PointTiles<'a, F, const TD: usize, const GD: usize> {
    task: &'a PointTask<'a, F>,
    first: usize,
    points: usize,
    out: [&'a mut [F]; 3],
}

impl<F: NativeReal, const TD: usize, const GD: usize> Chunk for PointTiles<'_, F, TD, GD> {
    type Output = ();

    #[inline(always)]
    fn run<A: SimdArch>(self, arch: A) {
        let t = self.task;
        let zero = F::V::<A>::splat(arch, F::default());
        let mut a = vec![zero; t.nodes * GD];
        let mut scratch = vec![[zero; 4]; t.r.scratch_len(t.cell)];
        let [jac, pinvs, dets] = self.out;
        for i in 0..self.points / t.tile {
            let first = self.first + i * t.tile;
            let matrix = i * t.tile * TD * GD;
            for lanes in tile_steps(t.tile, F::V::<A>::LANES.min(t.width), t.tile) {
                let at = first + lanes.start;
                let count = lanes.len();
                let mut xi = [zero; 3];
                for (d, xi) in xi[..TD].iter_mut().enumerate() {
                    let mut lane = [F::default(); VECTOR_PAD];
                    for (i, x) in lane[..count].iter_mut().enumerate() {
                        *x = t.xi[t.points.point(at + i) * TD + d];
                    }
                    *xi = F::V::<A>::load_masked(arch, &lane[..count]);
                }
                for (row, a) in a.iter_mut().enumerate() {
                    let from = &t.a[row * t.points.padded + at..][..count];
                    *a = F::V::<A>::load_masked(arch, from);
                }
                let e = expansion::<F, A, TD, GD>(arch, &t.r, t.cell, &xi, &a, &mut scratch);
                let j = jacobian::<_, TD, GD>(&e);
                let store = |out: &mut [F], values: &[F::V<A>], at: usize| {
                    for (c, v) in values.iter().enumerate() {
                        let row = at + c * t.tile;
                        v.store_masked(&mut out[row + lanes.start..row + lanes.end]);
                    }
                };
                if !jac.is_empty() {
                    store(jac, &j[..TD * GD], matrix);
                }
                if !pinvs.is_empty() {
                    let k = pinv::<F, A, TD, GD>(arch, &j);
                    store(pinvs, &k[..TD * GD], matrix);
                }
                if !dets.is_empty() {
                    let mut det = detj::<F, A, TD, GD>(&j);
                    if (TD, GD) == (2, 3) {
                        let mut signs = [F::default(); VECTOR_PAD];
                        for (i, s) in signs[..count].iter_mut().enumerate() {
                            let c = t.cells[t.points.point(at + i)] as usize;
                            let flag = t.flags[c.min(t.last_cell)] & 1;
                            *s = F::narrow(1.0 - 2.0 * f64::from(flag));
                        }
                        det = F::V::<A>::load_masked(arch, &signs[..count]).mul(det);
                    }
                    store(dets, &[det], i * t.tile);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tetraloma_device::native_simd::SimdTier;

    use super::*;

    /// The coefficients `[k][g]` of two cells, in alternating lanes.
    struct Drop<'a, F>([&'a mut [F]; 2]);

    impl<F: NativeReal> Chunk for Drop<'_, F> {
        type Output = ();

        #[inline(always)]
        fn run<A: SimdArch>(self, arch: A) {
            let mut lanes = vec![F::default(); F::V::<A>::LANES];
            let mut a = Vec::new();
            for k in 0..self.0[0].len() {
                for (i, lane) in lanes.iter_mut().enumerate() {
                    *lane = self.0[i % 2][k];
                }
                a.push(F::V::<A>::load(arch, &lanes));
            }
            drop_tiny::<F, A, 2>(arch, &mut a);
            for (k, a) in a.into_iter().enumerate() {
                a.store(&mut lanes);
                for (i, &lane) in lanes.iter().enumerate() {
                    assert_eq!(lane, lanes[i % 2]);
                    self.0[i % 2][k] = lane;
                }
            }
        }
    }

    /// Each of `cells` is a(k, g) as `[k][g]` and the same after the call.
    fn check<F: NativeReal>(tier: SimdTier, cells: [[[f64; 6]; 2]; 2]) {
        let narrow = |a: [f64; 6]| a.map(F::narrow);
        // With one lane only the first cell runs.
        for [(a, want_a), (b, want_b)] in [
            cells.map(|[a, want]| (narrow(a), narrow(want))),
            [cells[1], cells[0]].map(|[a, want]| (narrow(a), narrow(want))),
        ] {
            let (mut got_a, mut got_b) = (a, b);
            tier.dispatch(Drop([&mut got_a, &mut got_b]));
            assert_eq!(got_a, want_a, "{tier:?}");
            assert!(got_b == want_b || got_b == b, "{tier:?} {got_b:?}");
        }
    }

    /// The coefficients that slowed the pull-back on prisms at p = 8 down were about 10^−44. The
    /// second coordinate spans a tiny length: its coefficients stay.
    #[test]
    fn rounding_errors_become_zero_and_thin_cells_stay() {
        let plan = NativePlan::scalar(&Client::cpu().unwrap(), 1).unwrap();
        let widest = match plan.register_bits() {
            128 => SimdTier::Neon,
            256 => SimdTier::Avx2Fma,
            512 => SimdTier::Avx512,
            _ => SimdTier::Scalar,
        };
        for tier in [SimdTier::Scalar, widest] {
            check::<f32>(
                tier,
                [
                    [
                        [1.0, 1e-31, -9e-31, -2e-36, 1.5e-44, 2e-33],
                        [1.0, 1e-31, 0.0, -2e-36, 0.0, 2e-33],
                    ],
                    // Below the first limit, and above and below the second.
                    [
                        [1e-20, 0.0, 1e-33, 0.0, -1e-35, 0.0],
                        [1e-20, 0.0, 1e-33, 0.0, 0.0, 0.0],
                    ],
                ],
            );
            check::<f64>(
                tier,
                [
                    [
                        [1.0, 1e-301, -9e-301, -2e-306, 5e-324, 2e-303],
                        [1.0, 1e-301, 0.0, -2e-306, 0.0, 2e-303],
                    ],
                    [
                        [1e-270, 0.0, 1e-301, 0.0, -1e-302, 0.0],
                        [1e-270, 0.0, 1e-301, 0.0, 0.0, 0.0],
                    ],
                ],
            );
        }
    }
}
