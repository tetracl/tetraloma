//! Pull-back: reference points of physical points by Newton iteration, generic over the
//! vector size (docs/design.md, "Pull-back"; Listing B4b; ADR-0039, items 13-15).

use cubecl::prelude::*;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::native_exec::NativePlan;
use tetraloma_device::{
    Client, DeviceBuffer, KernelKind, LaunchPlan, Real, VECTOR_PAD, VectorPolicy,
    debug_assert_bindings,
};
use tetraloma_dims::{CellType, Dim, EmbeddedIn, TopoDim};
use tetraloma_topology::{GridError, Result};

use crate::basis_eval::{expansion, expansion_loops, loops_capacity};
use crate::cooperative::pull_back::{pull_back_cooperative_kernel, step_components};
use crate::cooperative::{self, MAX_LEAVES};
use crate::field::{alloc_chunks, chunk_cells, chunk_pairs_raw};
use crate::layout::{detj_of, pinv_of};
use crate::layout_loops::loops_layout;
use crate::native_pull_back::{self, PointRange};
use crate::shared::{self, pull_back_setup_shared_kernel, pull_back_sumfact_setup_shared_kernel};
use crate::strategy::Strategy;
use crate::strategy::{self, StrategyFamily};
use crate::sumfact::pull_back::{
    pull_back_sumfact_kernel, pull_back_sumfact_setup_kernel, sumfact_pull_back_live,
    sumfact_setup_live,
};
use crate::sumfact::tensor::sumfact_layout;
use crate::{
    BlockFields, CellPoints, DeviceGrid, GeomLayout, QuadChunk, QuadField, ScalarShape, VecShape,
};

// Design: "Pull-back"; ADR-0039, item 13.
/// The options of the pull-back: the tolerance at which a point stops changing, and the
/// number of iterations.
///
/// The iteration always runs `max_iterations` steps for every point, so that the result does
/// not depend on how many points a vector instruction handles together. The default is the
/// tolerance of the scalar type and 16 iterations, enough for most curved cells; an affine
/// mesh needs only 2 ([The iteration]).
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// let opts = PullBackOptions::default();
/// assert_eq!((opts.tolerance, opts.max_iterations), (None, 16));
/// // A fixed tolerance and more iterations for strongly curved cells.
/// let opts = PullBackOptions { tolerance: Some(1e-10), max_iterations: 32 };
/// assert_eq!(opts.max_iterations, 32);
/// ```
///
/// [The iteration]: https://tetracl.github.io/tetraloma/concepts/pull-back.html#the-iteration
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PullBackOptions {
    /// A lane freezes once |Δξ|∞ ≤ tolerance; `None` is 10^−13 in f64 and 10^−5 in f32.
    pub tolerance: Option<f64>,
    /// The number of iterations, always run in full: there is no early exit.
    pub max_iterations: u32,
}

impl Default for PullBackOptions {
    fn default() -> Self {
        PullBackOptions {
            tolerance: None,
            max_iterations: 16,
        }
    }
}

// Design: "Pull-back", Listing B4b.
/// The result of `Mesh::pull_back`: the reference points and the size of each point's last
/// step, one field per cell block, tiled like the input points.
///
/// A point has converged when its last step is at most the tolerance; otherwise its reference
/// point is an iterate, not an answer ([Convergence and failure], [Checking the result]).
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// // `mesh`: the unit square in 2 × 2 quadrilaterals, on the test device; the tutorial
/// // "Building a mesh" shows how to make one.
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Quadrilateral, 2, 1).build::<f32, D2, D2>(&client)?;
/// let rule = QuadRule::for_grid(&mesh, 1)?;
/// let pb = mesh.pull_back(&mesh.physical_points(&rule)?, &PullBackOptions::default())?;
/// // The cell centres pull back to the reference centre, converged. The copies to the host
/// // are for inspection.
/// let xi = pb.reference.blocks[0].to_host_cell_major()?;
/// assert!(xi.iter().all(|p| (p[0] - 0.5).abs() < 1e-6 && (p[1] - 0.5).abs() < 1e-6));
/// let steps = pb.last_step.blocks[0].to_host_cell_major()?;
/// assert!(steps.iter().all(|&s| s <= 1e-5));
/// # Ok::<(), GridError>(())
/// ```
///
/// [Convergence and failure]: https://tetracl.github.io/tetraloma/concepts/pull-back.html#convergence-and-failure
/// [Checking the result]: https://tetracl.github.io/tetraloma/tutorials/pull-back.html#checking-the-result
pub struct PullBack<F: Real, TD: TopoDim> {
    /// The reference point ξ per cell and point.
    pub reference: BlockFields<F, VecShape<TD>>,
    /// |Δξ|∞ of the last iteration; above the tolerance where the point has not converged.
    pub last_step: BlockFields<F, ScalarShape>,
}

/// Coordinate `d` of the vertex centroid of `cell`, the start of the iteration.
pub(crate) fn centroid(cell: CellType, d: usize) -> f32 {
    let v = tetraloma_refcell::vertices(cell);
    (v.iter().map(|p| p[d]).sum::<f64>() / v.len() as f64) as f32
}

/// The lower and upper bound of the box [−0.1, 1.1]^TD that confines the iterates: every
/// reference cell lies in [0, 1]^TD (ADR-0046). The margins are 0.1 rounded to f32.
pub(crate) const BOX: [f32; 2] = [-0.1, 1.1];

/// One Newton iteration of the lanes at `p`, from the coordinate map's expansion `e` at `p`
/// (X_g at entry g (1 + TD), ∂X_g/∂ξ_d at g (1 + TD) + 1 + d) and the target `y` (relative to
/// the origin): Δ = K(ξ)(y − X(ξ)), and |Δ|∞ with a non-finite component counting as
/// `F::max_value()`. Lanes not yet frozen move to ξ + Δ clamped to [`BOX`] by two selects
/// (ADR-0046), record |Δ|∞ in `last` and freeze once it is at most `tol`; frozen lanes keep ξ
/// and the step by selects, so no value of a diverging lane reaches them (ADR-0039, item 13).
/// The step is the unclamped one, so a point whose preimage lies outside the box does not
/// converge. Shared by the pull-back kernels of every strategy.
#[cube]
pub(crate) fn newton_update<F: Float, N: Size>(
    p: &mut Array<Vector<F, N>>,
    e: &Array<Vector<F, N>>,
    y: &Array<Vector<F, N>>,
    last: &mut Vector<F, N>,
    frozen: &mut Vector<u32, N>,
    tol: Vector<F, N>,
    #[comptime] l: GeomLayout,
) {
    let td = l.tdim;
    let gd = l.gdim;
    let big = Vector::<F, N>::broadcast(F::max_value());
    let lo = Vector::<F, N>::broadcast(F::new(comptime!(BOX[0])));
    let hi = Vector::<F, N>::broadcast(F::new(comptime!(BOX[1])));
    let no = Vector::<u32, N>::broadcast(0u32);
    let yes = Vector::<u32, N>::broadcast(1u32);
    let mut j = Array::<Vector<F, N>>::new(comptime!(td * gd));
    #[unroll]
    for d in 0..td {
        #[unroll]
        for g in 0..gd {
            j[d * gd + g] = e[g * (td + 1) + 1 + d];
        }
    }
    let k = pinv_of::<F, N>(&j, l);
    let mut r = Array::<Vector<F, N>>::new(comptime!(gd));
    #[unroll]
    for g in 0..gd {
        r[g] = y[g] - e[g * (td + 1)];
    }
    // Δ = K r; |Δ|∞ and the number of non-finite components (comparisons with NaN are false).
    let mut delta = Array::<Vector<F, N>>::new(comptime!(td));
    let mut s = big;
    let mut bad = no;
    #[unroll]
    for t in 0..td {
        let mut acc = k[t] * r[0];
        #[unroll]
        for g in 1..gd {
            acc += k[g * td + t] * r[g];
        }
        delta[t] = acc;
        let m = acc.abs();
        if comptime!(t == 0) {
            s = m;
        } else {
            s = select_many(m.greater_than(&s), m, s);
        }
        bad += select_many(m.less_equal(&big), no, yes);
    }
    s = select_many(bad.equal(&no), s, big);
    let keep = frozen.equal(&yes);
    #[unroll]
    for d in 0..td {
        let mut q = p[d] + delta[d];
        q = select_many(q.less_than(&lo), lo, q);
        q = select_many(q.greater_than(&hi), hi, q);
        p[d] = select_many(keep, p[d], q);
    }
    *last = select_many(keep, *last, s);
    *frozen = select_many(keep, *frozen, select_many(s.less_equal(&tol), yes, no));
}

/// The pull-back of the points of the cell vectors `v < num_vectors` of one chunk range. The
/// lanes are N consecutive cells of one tile (N divides the tile), as in the factor kernels.
///   x             input QuadField chunk, gdim components per point, absolute coordinates
///   xe            E-vector chunk [k][g][cell], cells fastest; row (k, g) starts at
///                 (k·G + g)·xe_stride, relative to the origin
///   coefficients  C' (nodes × nodes), the runtime zero and one, the origin (`EVector::
///                 coefficients`)
///   xi, step      output QuadField chunks: ξ (tdim components) and |Δξ|∞ of the last step
/// Tile offsets count tiles from the start of each chunk; the E-vector offset and stride count
/// vectors. Per cell, the coordinate map's expansion coefficients a(k, g) = Σ_j C'(k, j) x(j, g)
/// are formed once; per point, every lane runs all `max_iterations` steps of [`newton_update`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pull_back_kernel<F: Float, N: Size>(
    x: &[Vector<F, N>],
    xe: &[Vector<F, N>],
    coefficients: &[F],
    xi: &mut [Vector<F, N>],
    step: &mut [Vector<F, N>],
    x_first_tile: u32,
    xe_offset: u32,
    xe_stride: u32,
    xi_first_tile: u32,
    step_first_tile: u32,
    max_iterations: u32,
    tolerance_hi: f32,
    tolerance_lo: f32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] l: GeomLayout,
    #[comptime] cell: CellType,
    #[comptime] degree: usize,
) {
    let td = l.tdim;
    let gd = l.gdim;
    let nb = l.nodes_per_cell;
    let vpt = comptime!(l.tile) / N::value();
    // The runtime zero and one of `basis_eval`.
    let zero = Vector::<F, N>::broadcast(coefficients[nb * nb]);
    let one = Vector::<F, N>::broadcast(coefficients[nb * nb + 1]);
    let tol = Vector::<F, N>::broadcast(F::cast_from(tolerance_hi) + F::cast_from(tolerance_lo));
    let big = Vector::<F, N>::broadcast(F::max_value());
    let no = Vector::<u32, N>::broadcast(0u32);
    let xe_offset = xe_offset as usize;
    let xe_stride = xe_stride as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            // v − (v / vpt) · vpt, not v % vpt (CubeCL folds `x % 1` on the CPU runtime).
            let local_tile = v / vpt;
            let lane = v - local_tile * vpt;
            // The coordinate map's coefficients a(k, g) at k · G + g, starting each sum with
            // j = 0 rather than 0 (`layout::jacobian`).
            let mut a = Array::<Vector<F, N>>::new(comptime!(nb * gd));
            for k in 0..nb {
                #[unroll]
                for g in 0..gd {
                    let mut acc = Vector::<F, N>::broadcast(coefficients[k * nb])
                        * xe[g * xe_stride + xe_offset + v];
                    for j in 1..nb {
                        acc += Vector::<F, N>::broadcast(coefficients[k * nb + j])
                            * xe[(j * gd + g) * xe_stride + xe_offset + v];
                    }
                    a[k * gd + g] = acc;
                }
            }
            for q in 0..l.num_points {
                // The point relative to the origin.
                let xo = ((x_first_tile as usize + local_tile) * l.num_points + q) * gd;
                let mut y = Array::<Vector<F, N>>::new(comptime!(gd));
                #[unroll]
                for g in 0..gd {
                    y[g] = x[(xo + g) * vpt + lane]
                        - Vector::<F, N>::broadcast(coefficients[nb * nb + 2 + g]);
                }
                // The centroid, times the runtime one (no operation on constants alone).
                let mut p = Array::<Vector<F, N>>::new(comptime!(td));
                #[unroll]
                for d in 0..td {
                    p[d] = Vector::<F, N>::broadcast(F::new(comptime!(centroid(cell, d)))) * one;
                }
                let mut last = big;
                let mut frozen = no;
                for _ in 0..max_iterations {
                    let e = expansion::<F, N>(&p, &a, one, zero, cell, degree, gd);
                    newton_update::<F, N>(&mut p, &e, &y, &mut last, &mut frozen, tol, l);
                }
                let xo = ((xi_first_tile as usize + local_tile) * l.num_points + q) * td;
                #[unroll]
                for d in 0..td {
                    xi[(xo + d) * vpt + lane] = p[d];
                }
                let so = (step_first_tile as usize + local_tile) * l.num_points + q;
                step[so * vpt + lane] = last;
            }
        }
    }
}

/// The set-up of the `loops` pull-back (docs/plans/M9h.md, T6b): the coordinate map's expansion
/// coefficients a(k, g) = Σ_j C'(k, j) x(j, g) of the cell vectors `v < num_vectors` of one
/// range, with `nodes` nodes at run time, summed over j in the order of [`pull_back_kernel`].
///   xe            E-vector chunk, as in [`pull_back_kernel`]
///   coefficients  C' (nodes × nodes), then the runtime zero and one and the origin
///   a             `[k][g][cell]`: a(k, g) of the range's cell vector v at (k·G + g)·a_stride + v
/// Three buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pull_back_setup_kernel<F: Float, N: Size>(
    xe: &[Vector<F, N>],
    coefficients: &[F],
    a: &mut [Vector<F, N>],
    xe_offset: u32,
    xe_stride: u32,
    a_stride: u32,
    num_vectors: u32,
    items_per_unit: u32,
    nodes: u32,
    #[comptime] gd: usize,
) {
    pull_back_setup_body::<F, N>(
        xe,
        coefficients,
        a,
        xe_offset,
        xe_stride,
        a_stride,
        num_vectors,
        items_per_unit,
        nodes,
        gd,
    );
}

/// The body of [`pull_back_setup_kernel`], with `coefficients` in global or shared memory
/// (the `shared` strategy, `crate::shared`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pull_back_setup_body<F: Float, N: Size>(
    xe: &[Vector<F, N>],
    coefficients: &[F],
    a: &mut [Vector<F, N>],
    xe_offset: u32,
    xe_stride: u32,
    a_stride: u32,
    num_vectors: u32,
    items_per_unit: u32,
    nodes: u32,
    #[comptime] gd: usize,
) {
    let nb = nodes as usize;
    let xe_offset = xe_offset as usize;
    let xe_stride = xe_stride as usize;
    let a_stride = a_stride as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            for k in 0..nb {
                let mut acc = Array::<Vector<F, N>>::new(comptime!(gd));
                let c = Vector::<F, N>::broadcast(coefficients[k * nb]);
                #[unroll]
                for g in 0..gd {
                    acc[g] = c * xe[g * xe_stride + xe_offset + v];
                }
                for j in 1..nb {
                    let c = Vector::<F, N>::broadcast(coefficients[k * nb + j]);
                    #[unroll]
                    for g in 0..gd {
                        acc[g] += c * xe[(j * gd + g) * xe_stride + xe_offset + v];
                    }
                }
                #[unroll]
                for g in 0..gd {
                    a[(k * gd + g) * a_stride + v] = acc[g];
                }
            }
        }
    }
}

/// The Newton iterations of the `loops` pull-back (docs/plans/M9h.md, T6b): as
/// [`pull_back_kernel`], with the expansion coefficients from [`pull_back_setup_kernel`]
/// (`a`, range-local cell vectors, row stride `a_stride` vectors), the node and point counts
/// and the degree at run time, and the basis evaluator of [`expansion_loops`] (`cap` its
/// capacity, `l` from `loops_layout`). Five buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pull_back_loops_kernel<F: Float, N: Size>(
    x: &[Vector<F, N>],
    a: &[Vector<F, N>],
    coefficients: &[F],
    xi: &mut [Vector<F, N>],
    step: &mut [Vector<F, N>],
    x_first_tile: u32,
    a_stride: u32,
    xi_first_tile: u32,
    step_first_tile: u32,
    max_iterations: u32,
    tolerance_hi: f32,
    tolerance_lo: f32,
    num_vectors: u32,
    items_per_unit: u32,
    nodes: u32,
    num_points: u32,
    degree: u32,
    #[comptime] l: GeomLayout,
    #[comptime] cell: CellType,
    #[comptime] cap: usize,
) {
    let td = l.tdim;
    let gd = l.gdim;
    let nb = nodes as usize;
    let nq = num_points as usize;
    let vpt = comptime!(l.tile) / N::value();
    // The runtime zero and one of `basis_eval`.
    let zero = Vector::<F, N>::broadcast(coefficients[nb * nb]);
    let one = Vector::<F, N>::broadcast(coefficients[nb * nb + 1]);
    let tol = Vector::<F, N>::broadcast(F::cast_from(tolerance_hi) + F::cast_from(tolerance_lo));
    let big = Vector::<F, N>::broadcast(F::max_value());
    let no = Vector::<u32, N>::broadcast(0u32);
    let a_stride = a_stride as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            // v − (v / vpt) · vpt, not v % vpt (CubeCL folds `x % 1` on the CPU runtime).
            let local_tile = v / vpt;
            let lane = v - local_tile * vpt;
            for q in 0..nq {
                // The point relative to the origin.
                let xo = ((x_first_tile as usize + local_tile) * nq + q) * gd;
                let mut y = Array::<Vector<F, N>>::new(comptime!(gd));
                #[unroll]
                for g in 0..gd {
                    y[g] = x[(xo + g) * vpt + lane]
                        - Vector::<F, N>::broadcast(coefficients[nb * nb + 2 + g]);
                }
                // The centroid, times the runtime one (no operation on constants alone).
                let mut p = Array::<Vector<F, N>>::new(comptime!(td));
                #[unroll]
                for d in 0..td {
                    p[d] = Vector::<F, N>::broadcast(F::new(comptime!(centroid(cell, d)))) * one;
                }
                let mut last = big;
                let mut frozen = no;
                for _ in 0..max_iterations {
                    let e = expansion_loops::<F, N>(
                        &p,
                        a,
                        v,
                        a_stride,
                        one,
                        zero,
                        degree as usize,
                        cell,
                        gd,
                        cap,
                    );
                    newton_update::<F, N>(&mut p, &e, &y, &mut last, &mut frozen, tol, l);
                }
                let xo = ((xi_first_tile as usize + local_tile) * nq + q) * td;
                #[unroll]
                for d in 0..td {
                    xi[(xo + d) * vpt + lane] = p[d];
                }
                let so = (step_first_tile as usize + local_tile) * nq + q;
                step[so * vpt + lane] = last;
            }
        }
    }
}

/// The vectors the `loops` step keeps live with arrays of capacity `cap`: the evaluator's sums,
/// 1D values and recurrences, then the Newton step's values.
fn loops_live(cap: usize, td: usize, gd: usize) -> usize {
    gd * (td + 1) + 3 * cap + 18 + 3 * td * gd + 2 * gd + 3 * td + 6
}

/// u32 of `x`, or `TooLarge`.
fn fit(x: usize) -> Result<u32> {
    u32::try_from(x).map_err(|_| GridError::TooLarge)
}

/// A tile-aligned cell range that lies in one chunk of each of the four chunkings.
struct Range {
    /// The global index of the range's first cell.
    first_cell: usize,
    /// The range's cells rounded up to whole tiles.
    padded_cells: usize,
    /// The chunk of each chunking that holds the range.
    chunks: [usize; 4],
}

/// The ranges, in cell order, between consecutive chunk starts of the four chunkings, which
/// all cover the same cells. Every chunk starts on a multiple of `tile` (field chunks on whole
/// tiles, E-vector chunks on multiples of `VECTOR_PAD`), so every range does; a range ends at a
/// chunk start, a multiple of `tile`, or at the last cell, so its padded end lies inside the
/// padded allocation of each of its chunks.
fn ranges<F: Real>(parts: [&[QuadChunk<F>]; 4], tile: usize) -> Vec<Range> {
    let end = parts[0].last().map_or(0, |c| c.first_cell + c.num_cells);
    let mut cuts: Vec<usize> = parts
        .iter()
        .flat_map(|p| p.iter().map(|c| c.first_cell))
        .chain([end])
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut chunks = [0; 4];
    let mut out = Vec::new();
    for w in cuts.windows(2) {
        for (i, part) in parts.iter().enumerate() {
            while part[chunks[i]].first_cell + part[chunks[i]].num_cells <= w[0] {
                chunks[i] += 1;
            }
        }
        out.push(Range {
            first_cell: w[0],
            padded_cells: (w[1] - w[0]).next_multiple_of(tile),
            chunks,
        });
    }
    out
}

// Design: "Pull-back", Listing B4b; ADR-0039, items 13-15; ADR-0046; ADR-0049. The strategies
// (`loops`, `sumfact`, `cooperative`, `shared`) are chosen by the degree policy (ADR-0042).
/// The reference points ξ with X(ξ) = x of the physical points `x` of block `b` of `g`, and
/// the size |Δ|∞ of each point's last step, both tiled like `x`.
///
/// `x` holds absolute coordinates per cell and point, as
/// [`physical_points_block`](crate::physical_points_block) returns them, with one cell per
/// local cell of the block; each point is pulled back through its own cell.
///
/// The iteration starts at the vertex centroid of the reference cell and repeats
/// ξ ← ξ + Δ with Δ = K(ξ) (x − X(ξ)), K the pseudo-inverse of the Jacobian: Newton's method
/// in codimension 0, Gauss–Newton on a curve or surface, where it finds the (locally) closest
/// point of the cell. Each iterate is clamped to the box [−0.1, 1.1]^TD around the reference cell, so a
/// point whose preimage lies outside the box does not converge. A point stops changing once
/// |Δ|∞ ≤ tolerance, but the loop always runs `max_iterations` steps, so the result is the same
/// at every vector size. On pyramids, the basis is evaluated with ξ₂ ≤ 1 − 2⁻¹⁰, away from the
/// apex. [The pull-back] explains the method, and [Pulling back points] shows it in use.
///
/// Where a point has not converged, its last step exceeds the tolerance; a step with a
/// non-finite component, and every step when `max_iterations` is 0, counts as the largest
/// finite value of `F`. Absolute coordinates lose about |origin| · ε of `F` when they are
/// made relative to the origin, as in `physical_points_block`.
///
/// The first call for a block uploads the data that the device needs to evaluate the block's
/// coordinate element, and keeps it with the block's E-vector.
///
/// # Errors
///
/// An input chunk mixing native CPU and CubeCL with the grid gives `BackendMismatch`.
/// A chunk on another CubeCL server gives `GridError::Server` with `ServerError::ForeignHandle`.
///
/// `LengthMismatch` if `x` does not have one cell per local cell of block `b`; the errors of
/// the block's coordinate element; allocation and device errors.
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
/// use tetraloma::{physical_points_block, pull_back_block};
///
/// // `mesh`: the unit square in 2 × 2 squares of two quadratic triangles each, its interior
/// // nodes moved by up to 0.05 so that the cells are curved, on the test device; the tutorial
/// // "Building a mesh" shows how to make a curved mesh.
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 2)
/// #     .perturbed(0.05)
/// #     .build::<f32, D2, D2>(&client)?;
/// let pts = QuadRule::for_grid(&mesh, 2)?;
/// let pts = pts.get(Cell2::Triangle)?;
/// let x = physical_points_block(&mesh, 0, pts)?;
/// let (xi, step) = pull_back_block(&mesh, 0, &x, &PullBackOptions::default())?;
/// // Every Gauss point comes back, and every point has converged. The copies to the host are
/// // for inspection.
/// let want = pts.points();
/// for (i, p) in xi.to_host_cell_major()?.iter().enumerate() {
///     let q = i % pts.len();
///     assert!((f64::from(p[0]) - want[2 * q]).abs() < 1e-5);
///     assert!((f64::from(p[1]) - want[2 * q + 1]).abs() < 1e-5);
/// }
/// assert!(step.to_host_cell_major()?.iter().all(|&s| s <= 1e-5));
/// # Ok::<(), GridError>(())
/// ```
///
/// [The pull-back]: https://tetracl.github.io/tetraloma/concepts/pull-back.html
/// [Pulling back points]: https://tetracl.github.io/tetraloma/tutorials/pull-back.html#points-to-reference-coordinates
#[allow(clippy::type_complexity)] // Listing B4b's signature
pub fn pull_back_block<F, TD, GD, G>(
    g: &G,
    b: usize,
    x: &QuadField<F, VecShape<GD>>,
    opts: &PullBackOptions,
) -> Result<(QuadField<F, VecShape<TD>>, QuadField<F, ScalarShape>)>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    G: DeviceGrid<F = F, TD = TD, GD = GD>,
{
    let client = g.client();
    for chunk in x.chunks() {
        client.check_buffer(&chunk.data)?;
    }
    let num_cells = g.cell_blocks()[b].index_map.num_local();
    if x.num_cells() != num_cells {
        return Err(GridError::LengthMismatch {
            expected: num_cells,
            found: x.num_cells(),
        });
    }
    let gb = g.geometry_block(b);
    client.check_buffer(g.nodes())?;
    client.check_buffer(&gb.dofmap.data)?;
    let (tile, num_points) = (x.tile(), x.num_points());
    if num_cells == 0 || num_points == 0 {
        let xi = QuadField::<F, VecShape<TD>>::uninit(client, num_cells, num_points, tile)?;
        let step = QuadField::<F, ScalarShape>::uninit(client, num_cells, num_points, tile)?;
        return Ok((xi, step));
    }
    let xi = QuadField::<F, VecShape<TD>>::uninit(client, num_cells, num_points, tile)?;
    let step = QuadField::<F, ScalarShape>::uninit(client, num_cells, num_points, tile)?;
    let cell: CellType = gb.element.cell.into();
    let (degree, family, origin) = (gb.element.degree, gb.element.family, g.origin());
    // `shared` stages the set-up's table: the tensor data of `sumfact` on tensor cells, else
    // `loops`' C′.
    let sumfact = strategy::sum_factorises(StrategyFamily::PullBack, cell, degree, true);
    let mut xe_slot: Option<&crate::EVector<F>> = None;
    let s = strategy::choose(
        client,
        StrategyFamily::PullBack,
        cell,
        degree,
        size_of::<F>(),
        true,
        || {
            let xe = g.evector(b)?;
            client.check_buffer(xe.origin())?;
            xe_slot = Some(xe);
            let table = if sumfact {
                xe.tensor_coefficients(cell, degree, family, origin.as_ref())?
            } else {
                xe.coefficients(cell, degree, family, origin.as_ref())?
            };
            Ok(Some(table.len()))
        },
    )?;
    let staged = s == Strategy::Shared;
    let layout = GeomLayout::new::<TD, GD>(&gb.element, num_points, tile);
    let xe = match xe_slot {
        Some(xe) => xe,
        None => {
            let xe = g.evector(b)?;
            client.check_buffer(xe.origin())?;
            xe
        }
    };
    // The tolerance as an f32 pair whose sum in F rounds like the tolerance itself (a float
    // scalar argument of generic F is not a CubeCL launch argument).
    let tolerance = opts
        .tolerance
        .unwrap_or(if size_of::<F>() == 8 { 1e-13 } else { 1e-5 });
    let tolerance_hi = tolerance as f32;
    let tolerance_lo = (tolerance - f64::from(tolerance_hi)) as f32;
    let (td, gd, nb) = (layout.tdim, layout.gdim, layout.nodes_per_cell);
    let ranges = ranges([xe.chunks(), x.chunks(), xi.chunks(), step.chunks()], tile);
    if client.is_native_cpu() {
        let tensor = s == Strategy::SumFactorised;
        let cap = loops_capacity(degree);
        let (data, live) = if tensor {
            let data = xe.tensor_coefficients(cell, degree, family, origin.as_ref())?;
            (data, sumfact_pull_back_live(cell, cap, td, gd))
        } else {
            let data = xe.coefficients(cell, degree, family, origin.as_ref())?;
            (data, loops_live(cap, td, gd))
        };
        let options = native_pull_back::Options {
            cell,
            degree,
            l: layout,
            data,
            tensor,
            max_iterations: opts.max_iterations,
            tolerance,
            live,
        };
        for r in &ranges {
            let [ce, cx, cxi, cs] = r.chunks;
            let chunks = [
                &x.chunks()[cx],
                &xe.chunks()[ce],
                &xi.chunks()[cxi],
                &step.chunks()[cs],
            ];
            let parts = chunks.map(|c| native_pull_back::Part::new(c, r.first_cell));
            native_pull_back::pull_back(client, r.padded_cells, parts, &options)?;
        }
        return Ok((xi, step));
    }
    // The scratch of the strategies with a set-up: the coordinate map's coefficients of the
    // largest range, nodes × gdim per cell (the size of one E-vector chunk range).
    let scratch = || -> Result<DeviceBuffer<F>> {
        let cells = ranges.iter().map(|r| r.padded_cells).max().unwrap_or(0);
        let per_cell = nb.checked_mul(gd).ok_or(GridError::TooLarge)?;
        Ok(DeviceBuffer::<F>::uninit(
            client,
            per_cell.checked_mul(cells).ok_or(GridError::TooLarge)?,
        )?)
    };
    if s == Strategy::SumFactorised || (staged && sumfact) {
        let data = xe.tensor_coefficients(cell, degree, family, origin.as_ref())?;
        // The node count per direction at run time, the arrays' capacity at comptime.
        let n1 = degree as usize + 1;
        let cap = loops_capacity(degree);
        let l = sumfact_layout(layout, cap);
        let a = scratch()?;
        for r in &ranges {
            let [ce, cx, cxi, cs] = r.chunks;
            let (ce, cx) = (&xe.chunks()[ce], &x.chunks()[cx]);
            let (cxi, cs) = (&xi.chunks()[cxi], &step.chunks()[cs]);
            let live = sumfact_setup_live(cell, cap, td);
            let (setup, staged_cap) = if staged {
                shared::plan(
                    client,
                    KernelKind::PullBack,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live,
                    data.len(),
                )?
            } else {
                let plan = LaunchPlan::elementwise(
                    client,
                    KernelKind::PullBack,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live,
                )?;
                (plan, 0)
            };
            let n = setup.vector_size;
            debug_assert_bindings(client, 3);
            if staged {
                // SAFETY: as for the `sumfact` set-up in the other branch; besides, the kernel
                // stages data[i] for i < data.len() into a shared array of staged_cap ≥
                // data.len() entries (`shared::capacity`), the shared memory per cube the plan
                // checked, and reads the staged copy where the `sumfact` set-up reads `data`. The plan has one unit per group, so its
                // vectors are those of `elementwise`.
                unsafe {
                    pull_back_sumfact_setup_shared_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        setup.cube_count,
                        setup.cube_dim,
                        n,
                        ce.data.as_cubecl()?.vector_arg(n),
                        data.as_cubecl()?.arg(),
                        a.as_cubecl()?.vector_arg(n),
                        fit((r.first_cell - ce.first_cell) / n)?,
                        fit(ce.num_cells.next_multiple_of(VECTOR_PAD) / n)?,
                        fit(r.padded_cells / n)?,
                        fit(r.padded_cells / n)?,
                        setup.items_per_unit,
                        fit(n1)?,
                        fit(data.len())?,
                        l,
                        cell,
                        staged_cap,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            } else {
                // SAFETY: as for `loops`' set-up below: the kernel handles vectors
                // v < padded_cells / n, reads E-vector vectors (k·G + g)·stride/n + offset/n + v
                // < K·G·stride/n for the nodes k < K of the permutation, `data` below its length
                // (`pull_back_data`: 2 + G + n², the permutation of K entries, on prisms nt²), and
                // writes `a` at (k·G + g)·padded_cells/n + v < K·G·padded_cells/n for k < K (n^TD
                // coefficients on quadrilaterals and hexahedra, nt·n on prisms, both K), within the
                // scratch of K·G·scratch_cells elements.
                unsafe {
                    pull_back_sumfact_setup_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        setup.cube_count,
                        setup.cube_dim,
                        n,
                        ce.data.as_cubecl()?.vector_arg(n),
                        data.as_cubecl()?.arg(),
                        a.as_cubecl()?.vector_arg(n),
                        fit((r.first_cell - ce.first_cell) / n)?,
                        fit(ce.num_cells.next_multiple_of(VECTOR_PAD) / n)?,
                        fit(r.padded_cells / n)?,
                        fit(r.padded_cells / n)?,
                        setup.items_per_unit,
                        fit(n1)?,
                        l,
                        cell,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            let plan = LaunchPlan::elementwise(
                client,
                KernelKind::PullBack,
                r.padded_cells,
                size_of::<F>(),
                tile,
                sumfact_pull_back_live(cell, cap, td, gd),
            )?;
            let n = plan.vector_size;
            debug_assert_bindings(client, 5);
            // SAFETY: as for `loops` below: the kernel reads `a` at (k·G + g)·padded_cells/n + v
            // for k < K, inside the scratch the set-up kernel wrote (stream order), `data` at
            // its first 2 + G entries, and `x`, `xi` and `step` as `direct` does, with
            // num_points at run time.
            unsafe {
                pull_back_sumfact_kernel::launch_unchecked::<F>(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count,
                    plan.cube_dim,
                    n,
                    cx.data.as_cubecl()?.vector_arg(n),
                    a.as_cubecl()?.vector_arg(n),
                    data.as_cubecl()?.arg(),
                    cxi.data.as_cubecl()?.vector_arg(n),
                    cs.data.as_cubecl()?.vector_arg(n),
                    fit((r.first_cell - cx.first_cell) / tile)?,
                    fit(r.padded_cells / n)?,
                    fit((r.first_cell - cxi.first_cell) / tile)?,
                    fit((r.first_cell - cs.first_cell) / tile)?,
                    opts.max_iterations,
                    tolerance_hi,
                    tolerance_lo,
                    fit(r.padded_cells / n)?,
                    plan.items_per_unit,
                    fit(num_points)?,
                    fit(n1)?,
                    l,
                    cell,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
        return Ok((xi, step));
    }
    let coefficients = xe.coefficients(cell, degree, family, origin.as_ref())?;
    let cooperate = s == Strategy::Cooperative;
    if s == Strategy::Loops || staged || cooperate {
        let cap = loops_capacity(degree);
        let live = loops_live(cap, td, gd);
        // `cooperative` adds the deepest tree of one unit per group, the step's sum and the
        // tree's control words.
        let comps = step_components(&layout);
        let tree_live = (MAX_LEAVES.ilog2() as usize + 2) * comps + 6;
        let a = scratch()?;
        for r in ranges {
            let [ce, cx, cxi, cs] = r.chunks;
            let (ce, cx) = (&xe.chunks()[ce], &x.chunks()[cx]);
            let (cxi, cs) = (&xi.chunks()[cxi], &step.chunks()[cs]);
            let (setup, staged_cap) = if staged {
                shared::plan(
                    client,
                    KernelKind::PullBack,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    2 * gd + 2,
                    coefficients.len(),
                )?
            } else {
                let plan = LaunchPlan::elementwise(
                    client,
                    KernelKind::PullBack,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    2 * gd + 2,
                )?;
                (plan, 0)
            };
            let n = setup.vector_size;
            debug_assert_bindings(client, 3);
            if staged {
                // SAFETY: as for the `loops` set-up in the other branch; besides, the kernel
                // stages coefficients[i] for i < coefficients.len() into a shared array of
                // staged_cap ≥ coefficients.len() entries (`shared::capacity`), the shared
                // memory per cube the plan checked, and reads the staged copy where the `loops`
                // set-up reads `coefficients`. The plan has one unit per group, so its vectors
                // are those of `elementwise`.
                unsafe {
                    pull_back_setup_shared_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        setup.cube_count,
                        setup.cube_dim,
                        n,
                        ce.data.as_cubecl()?.vector_arg(n),
                        coefficients.as_cubecl()?.arg(),
                        a.as_cubecl()?.vector_arg(n),
                        fit((r.first_cell - ce.first_cell) / n)?,
                        fit(ce.num_cells.next_multiple_of(VECTOR_PAD) / n)?,
                        fit(r.padded_cells / n)?,
                        fit(r.padded_cells / n)?,
                        setup.items_per_unit,
                        fit(nb)?,
                        fit(coefficients.len())?,
                        gd,
                        staged_cap,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            } else {
                // SAFETY: n divides the tile, which divides r.padded_cells, VECTOR_PAD, every
                // chunk's first cell and the E-vector stride. The kernel handles vectors
                // v < padded_cells / n; it reads E-vector vectors (k·G + g)·stride/n + offset/n + v
                // < K·G·stride/n (offset + padded_cells ≤ stride), `coefficients` below K², and
                // writes `a` at (k·G + g)·padded_cells/n + v < K·G·padded_cells/n, within the
                // scratch of K·G·scratch_cells elements (padded_cells ≤ scratch_cells).
                unsafe {
                    pull_back_setup_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        setup.cube_count,
                        setup.cube_dim,
                        n,
                        ce.data.as_cubecl()?.vector_arg(n),
                        coefficients.as_cubecl()?.arg(),
                        a.as_cubecl()?.vector_arg(n),
                        fit((r.first_cell - ce.first_cell) / n)?,
                        fit(ce.num_cells.next_multiple_of(VECTOR_PAD) / n)?,
                        fit(r.padded_cells / n)?,
                        fit(r.padded_cells / n)?,
                        setup.items_per_unit,
                        fit(nb)?,
                        gd,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            if cooperate {
                let (plan, group) = cooperative::plan(
                    client,
                    KernelKind::PullBack,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live + tree_live,
                    nb,
                    comps,
                )?;
                let n = plan.vector_size;
                debug_assert_bindings(client, 5);
                // SAFETY: as for `loops` below: each group slot takes the vectors (c · slots +
                // s) · items_per_unit + i of the plan, which cover padded_cells / n; its units
                // read `x` and `a` at the entries `loops` reads for vector min(v, num_vectors −
                // 1) (a unit reads `a` only for its basis functions k < K), and only unit 0
                // writes `xi` and `step`, at the entries of `loops` for v < num_vectors. The
                // shared array has slots · units · round vectors, the bytes `per_group` checked
                // (none with one unit per group), indexed by UNIT_POS · round + c and, in the
                // tree, by (UNIT_POS + t) · round + c for the units u + t of the same group.
                unsafe {
                    pull_back_cooperative_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        cx.data.as_cubecl()?.vector_arg(n),
                        a.as_cubecl()?.vector_arg(n),
                        coefficients.as_cubecl()?.arg(),
                        cxi.data.as_cubecl()?.vector_arg(n),
                        cs.data.as_cubecl()?.vector_arg(n),
                        fit((r.first_cell - cx.first_cell) / tile)?,
                        fit(r.padded_cells / n)?,
                        fit((r.first_cell - cxi.first_cell) / tile)?,
                        fit((r.first_cell - cs.first_cell) / tile)?,
                        opts.max_iterations,
                        tolerance_hi,
                        tolerance_lo,
                        fit(r.padded_cells / n)?,
                        plan.items_per_unit,
                        fit(nb)?,
                        fit(num_points)?,
                        degree,
                        loops_layout(layout),
                        cell,
                        cap,
                        group,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
                continue;
            }
            let plan = LaunchPlan::elementwise(
                client,
                KernelKind::PullBack,
                r.padded_cells,
                size_of::<F>(),
                tile,
                live,
            )?;
            let n = plan.vector_size;
            debug_assert_bindings(client, 5);
            // SAFETY: as for `direct` below, with `a` in place of the E-vector: the kernel
            // reads `a` at (k·G + g)·padded_cells/n + v < K·G·padded_cells/n for k < K, inside
            // the scratch the set-up kernel wrote (stream order), `coefficients` below
            // K² + 2 + G, and `x`, `xi` and `step` as `direct` does.
            unsafe {
                pull_back_loops_kernel::launch_unchecked::<F>(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count,
                    plan.cube_dim,
                    n,
                    cx.data.as_cubecl()?.vector_arg(n),
                    a.as_cubecl()?.vector_arg(n),
                    coefficients.as_cubecl()?.arg(),
                    cxi.data.as_cubecl()?.vector_arg(n),
                    cs.data.as_cubecl()?.vector_arg(n),
                    fit((r.first_cell - cx.first_cell) / tile)?,
                    fit(r.padded_cells / n)?,
                    fit((r.first_cell - cxi.first_cell) / tile)?,
                    fit((r.first_cell - cs.first_cell) / tile)?,
                    opts.max_iterations,
                    tolerance_hi,
                    tolerance_lo,
                    fit(r.padded_cells / n)?,
                    plan.items_per_unit,
                    fit(nb)?,
                    fit(num_points)?,
                    degree,
                    loops_layout(layout),
                    cell,
                    cap,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
        return Ok((xi, step));
    }
    debug_assert!(
        s == Strategy::Direct,
        "`choose` returns only the strategies that run"
    );
    let live = nb * gd + 3 * td * gd + 2 * gd + 3 * td + 6;
    for r in ranges {
        let [ce, cx, cxi, cs] = r.chunks;
        let (ce, cx) = (&xe.chunks()[ce], &x.chunks()[cx]);
        let (cxi, cs) = (&xi.chunks()[cxi], &step.chunks()[cs]);
        let plan = LaunchPlan::elementwise(
            client,
            KernelKind::PullBack,
            r.padded_cells,
            size_of::<F>(),
            tile,
            live,
        )?;
        let n = plan.vector_size;
        debug_assert_bindings(client, 5);
        // SAFETY: n divides the tile, which divides r.padded_cells, VECTOR_PAD, every chunk's
        // first cell and the E-vector stride, so the vector offsets below are exact. Every
        // range starts in its four chunks and its padded end lies inside each chunk's padded
        // allocation (`ranges`). The kernel handles vectors v < padded_cells / n, and for each:
        // - it reads E-vector vectors (k·G + g)·stride/n + offset/n + v < K·G·stride/n
        //   (offset + padded_cells ≤ stride, the chunk's cell count padded to VECTOR_PAD);
        // - it reads `coefficients` below K² + 2 + G, the length of the cached buffer;
        // - it reads `x` and writes `xi` and `step` in tile first_tile + v/(tile/n), inside the
        //   padded cells of each field chunk, at vector offsets below
        //   padded_cells · num_points · LEN / n past the range's first tile.
        unsafe {
            pull_back_kernel::launch_unchecked::<F>(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                plan.cube_count,
                plan.cube_dim,
                n,
                cx.data.as_cubecl()?.vector_arg(n),
                ce.data.as_cubecl()?.vector_arg(n),
                coefficients.as_cubecl()?.arg(),
                cxi.data.as_cubecl()?.vector_arg(n),
                cs.data.as_cubecl()?.vector_arg(n),
                fit((r.first_cell - cx.first_cell) / tile)?,
                fit((r.first_cell - ce.first_cell) / n)?,
                fit(ce.num_cells.next_multiple_of(VECTOR_PAD) / n)?,
                fit((r.first_cell - cxi.first_cell) / tile)?,
                fit((r.first_cell - cs.first_cell) / tile)?,
                opts.max_iterations,
                tolerance_hi,
                tolerance_lo,
                fit(r.padded_cells / n)?,
                plan.items_per_unit,
                layout,
                cell,
                degree as usize,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }
    Ok((xi, step))
}

// Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
/// Per-point geometric factors returned by [`cell_points_factors`].
///
/// Each requested factor holds tiled [`QuadChunk`]s covering `points.len()` items (`1` point per
/// item, tiled by `tile` and chunked to `max_page_size`).
///
/// Not part of the stable API.
#[doc(hidden)]
pub struct CellPointsFactors<F: Real> {
    /// Tile width shared by every returned factor chunk slice.
    pub tile: usize,
    /// Column-major Jacobians `J` (`TD * GD` components per point), when requested.
    pub jac: Option<Vec<QuadChunk<F>>>,
    /// Column-major pseudo-inverses `K` (`TD * GD` components per point), when requested.
    pub pinv: Option<Vec<QuadChunk<F>>>,
    /// Determinants `det J` (codimension 0), unsigned pseudo-determinants `sqrt(det(JᵀJ))` on
    /// curves (`TD = 1, GD > 1`), or signed codimension-1 surface `det_s J` (`TD = 2, GD = 3`),
    /// when requested.
    pub det_s: Option<Vec<QuadChunk<F>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CellPointFactor {
    Jacobian,
    Pinv,
    DetS,
}

/// Gathers cell-indexed expansion coefficients `a_cell` (`[col][local_cell]`, stride `ch_padded`)
/// for cells in `[ch_first, ch_end)` into point-indexed `a_pts` (`[col][local_point]`, stride
/// `sub_padded`) for point sub-range `sub_first..sub_first + sub_num`.
///
/// Pure copy (zero float arithmetic, bitwise invariant across vector sizes); C27-safe (uniform
/// column loop, clamped reads, guarded store only). Three buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gather_cell_a_to_points_kernel<F: Float>(
    a_cell: &[F],
    cells: &[u32],
    a_pts: &mut [F],
    sub_first: u32,
    sub_last: u32,
    sub_padded: u32,
    ch_first: u32,
    ch_end: u32,
    ch_padded: u32,
    last_cell: u32,
    num_cols: u32,
    items_per_unit: u32,
) {
    let sub_pad_u = sub_padded as usize;
    let ch_pad_u = ch_padded as usize;
    let cols_u = num_cols as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let lp_raw = first + it;
        let active = lp_raw < sub_pad_u;
        let lp_safe = select(active, lp_raw as u32, 0u32);
        let p_global = min(sub_first + lp_safe, sub_last) as usize;
        let c = min(cells[p_global], last_cell);
        let in_chunk = active && (c >= ch_first) && (c < ch_end);
        let c_local = select(in_chunk, c - ch_first, 0u32) as usize;
        let lp_u = lp_safe as usize;
        for col in 0..cols_u {
            let val = a_cell[col * ch_pad_u + c_local];
            if in_chunk {
                a_pts[col * sub_pad_u + lp_u] = val;
            }
        }
    }
}

// Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
/// Gathers cell-indexed column-major polyset coefficients (`[col][cell_in_chunk]`, chunk stride
/// `ch_padded`) across `a_chunks` into point-indexed `a_pts` (`[col][local_point]`, stride
/// `sub_padded`) for point sub-range `sub_first..sub_first + sub_num`.
///
/// Plans under [`KernelKind::Scalar`] and binds three buffers (`a_cell`, `cells`, `a_pts`).
///
/// Not part of the stable API; exposed for workspace crates (`tetraloma-function`).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gather_cell_a_to_points<F: Real>(
    client: &Client,
    a_chunks: &[(usize, usize, usize, DeviceBuffer<F>)],
    cells: &DeviceBuffer<u32>,
    a_pts: &DeviceBuffer<F>,
    sub_first: usize,
    sub_num: usize,
    sub_padded: usize,
    num_cells: usize,
    num_cols: usize,
) -> Result<()> {
    client.check_buffer(cells)?;
    client.check_buffer(a_pts)?;
    for (_, _, _, data) in a_chunks {
        client.check_buffer(data)?;
    }
    if sub_num == 0 || num_cells == 0 || num_cols == 0 {
        return Ok(());
    }
    let sub_end = sub_first.checked_add(sub_num).ok_or(GridError::TooLarge)?;
    if sub_end > cells.len() {
        return Err(GridError::LengthMismatch {
            expected: sub_end,
            found: cells.len(),
        });
    }
    let min_a_pts = num_cols
        .checked_mul(sub_padded)
        .ok_or(GridError::TooLarge)?;
    if a_pts.len() < min_a_pts {
        return Err(GridError::LengthMismatch {
            expected: min_a_pts,
            found: a_pts.len(),
        });
    }
    let sub_first_u32 = fit(sub_first)?;
    let sub_last_u32 = fit(sub_end - 1)?;
    let sub_padded_u32 = fit(sub_padded)?;
    let last_cell = fit(num_cells - 1)?;
    let num_cols_u32 = fit(num_cols)?;

    for (ch_first, ch_num, ch_padded, a_ch) in a_chunks {
        if *ch_num == 0 {
            continue;
        }
        fit(ch_first.checked_add(*ch_num).ok_or(GridError::TooLarge)?)?;
        fit(*ch_padded)?;
        let min_a_ch = num_cols
            .checked_mul(*ch_padded)
            .ok_or(GridError::TooLarge)?;
        if *ch_num > *ch_padded || a_ch.len() < min_a_ch {
            return Err(GridError::LengthMismatch {
                expected: min_a_ch,
                found: a_ch.len(),
            });
        }
    }

    // Scalar copy kernel: plans under `KernelKind::Scalar` (design §8).
    let (kind, size) = (KernelKind::Scalar, size_of::<F>());
    if client.is_native_cpu() {
        let plan = NativePlan::elementwise(client, kind, sub_padded, size, 1, 2)?;
        let points = PointRange {
            first: sub_first,
            num: sub_num,
            padded: sub_padded,
        };
        let last = num_cells - 1;
        for &(first, num, stride, ref a) in a_chunks {
            if num == 0 {
                continue;
            }
            let held = first..first + num;
            native_pull_back::gather(&plan, a, held, stride, cells, last, points, num_cols, a_pts)?;
        }
        return Ok(());
    }
    let gather_plan = LaunchPlan::elementwise(client, kind, sub_padded, size, 1, 2)?;
    for (ch_first, ch_num, ch_padded, a_ch) in a_chunks {
        if *ch_num == 0 {
            continue;
        }
        let ch_end = ch_first.checked_add(*ch_num).ok_or(GridError::TooLarge)?;
        debug_assert_bindings(client, 3);
        // SAFETY: `gather_plan` is a scalar launch covering `sub_padded` items. `a_ch` holds at
        // least `num_cols * ch_padded` scalars (`c_local < ch_num <= ch_padded`), `cells` holds at
        // least `sub_first + sub_num` indices (`p_global <= sub_last < cells.len()`), and `a_pts`
        // holds at least `num_cols * sub_padded` scalars (`lp_u < sub_padded`). Stores are guarded
        // by `in_chunk`.
        unsafe {
            gather_cell_a_to_points_kernel::launch_unchecked::<F>(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                gather_plan.cube_count.clone(),
                gather_plan.cube_dim,
                a_ch.as_cubecl()?.arg(),
                cells.as_cubecl()?.arg(),
                a_pts.as_cubecl()?.arg(),
                sub_first_u32,
                sub_last_u32,
                sub_padded_u32,
                fit(*ch_first)?,
                fit(ch_end)?,
                fit(*ch_padded)?,
                last_cell,
                num_cols_u32,
                gather_plan.items_per_unit,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }
    Ok(())
}

/// Evaluates `J`, `K`, or signed `det_s J` at per-cell reference points using
/// [`expansion_loops`] over `N` consecutive points.
///
/// Five buffers: `a_pts`, `cells`, `points`, `flags`, `out`. C16-safe (runtime `zero_arg`/
/// `one_arg` scalars, lane-0 broadcast loads) and C27-safe (clamped inactive lanes, uniform
/// inner loops, guarded stores only).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cell_points_factors_kernel<F: Float, N: Size>(
    a_pts: &[Vector<F, N>],
    cells: &[u32],
    points: &[F],
    flags: &[u32],
    out: &mut [Vector<F, N>],
    sub_first: u32,
    sub_last: u32,
    last_cell: u32,
    a_stride: u32,
    out_first_tile: u32,
    degree: u32,
    num_vectors: u32,
    items_per_unit: u32,
    zero_arg: f32,
    one_arg: f32,
    #[comptime] l: GeomLayout,
    #[comptime] cell: CellType,
    #[comptime] cap: usize,
    #[comptime] factor: CellPointFactor,
) {
    let td = comptime!(l.tdim);
    let gd = comptime!(l.gdim);
    let vpt = comptime!(l.tile) / N::value();
    let lanes = N::value();
    let zero = Vector::<F, N>::broadcast(F::cast_from(zero_arg));
    let one = Vector::<F, N>::broadcast(F::cast_from(one_arg));
    let a_str = a_stride as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v_raw = first + it;
        let active = v_raw < num_vectors as usize;
        let v = select(active, v_raw as u32, 0u32) as usize;
        // `v - (v / vpt) * vpt` avoids CubeCL's `x % 1` folding bug (C3).
        let local_tile = v / vpt;
        let lane = v - local_tile * vpt;
        let out_tile = out_first_tile as usize + local_tile;

        let mut xi = Array::<Vector<F, N>>::new(comptime!(td));
        #[unroll]
        for d in 0..td {
            let p0 = min(sub_first + (v * lanes) as u32, sub_last) as usize;
            let mut coord = Vector::<F, N>::broadcast(points[p0 * td + d]);
            #[unroll]
            for ln in 1..lanes {
                let pi = min(sub_first + (v * lanes + ln) as u32, sub_last) as usize;
                coord.insert(ln, points[pi * td + d]);
            }
            xi[d] = coord;
        }

        let e = expansion_loops::<F, N>(
            &xi,
            a_pts,
            v,
            a_str,
            one,
            zero,
            degree as usize,
            cell,
            gd,
            cap,
        );
        let mut j = Array::<Vector<F, N>>::new(comptime!(td * gd));
        #[unroll]
        for d in 0..td {
            #[unroll]
            for g in 0..gd {
                j[d * gd + g] = e[g * (td + 1) + 1 + d];
            }
        }

        match comptime!(factor) {
            CellPointFactor::Jacobian => {
                let base = out_tile * comptime!(td * gd);
                #[unroll]
                for c in 0..comptime!(td * gd) {
                    if active {
                        out[(base + c) * vpt + lane] = j[c];
                    }
                }
            }
            CellPointFactor::Pinv => {
                let k = pinv_of::<F, N>(&j, l);
                let base = out_tile * comptime!(td * gd);
                #[unroll]
                for c in 0..comptime!(td * gd) {
                    if active {
                        out[(base + c) * vpt + lane] = k[c];
                    }
                }
            }
            CellPointFactor::DetS => {
                let raw = detj_of::<F, N>(&j, l);
                let det = if comptime!(td == 2 && gd == 3) {
                    let mut flip = Vector::<u32, N>::broadcast(0u32);
                    #[unroll]
                    for ln in 0..lanes {
                        let pi = min(sub_first + (v * lanes + ln) as u32, sub_last) as usize;
                        let ci = min(cells[pi], last_cell) as usize;
                        flip.insert(ln, flags[ci] & 1u32);
                    }
                    select_many(flip.equal(&Vector::<u32, N>::broadcast(1u32)), -raw, raw)
                } else {
                    raw
                };
                if active {
                    out[out_tile * vpt + lane] = det;
                }
            }
        }
    }
}

// Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
/// Computes per-point geometric factors (`J`, `K`, and/or codimension-1 signed `det_s J`) at
/// [`CellPoints`] on the device using [`pull_back_setup_body`] and [`expansion_loops`] without
/// downloading `CellPoints`.
///
/// On codimension-1 surfaces (`TD = 2, GD = 3`), `det_s` applies `s_c = -1` when bit `0` of
/// `CellBlock::flags[c]` is set and `+1` otherwise.
///
/// Not part of the stable API.
#[doc(hidden)]
pub fn cell_points_factors<F, TD, GD, G>(
    g: &G,
    points: &CellPoints<F, TD>,
    needs_jac: bool,
    needs_pinv: bool,
    needs_det_s: bool,
) -> Result<CellPointsFactors<F>>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    G: DeviceGrid<F = F, TD = TD, GD = GD>,
{
    let b = points.block();
    let cell_blocks = g.cell_blocks();
    if b >= cell_blocks.len() {
        return Err(GridError::SpaceMismatch(
            "CellPoints block index out of range",
        ));
    }
    let client = g.client();
    client.check_buffer(points.cells())?;
    client.check_buffer(points.points())?;
    let tile = VectorPolicy::for_client(client).quad_tile(size_of::<F>());
    let num_points = points.len();
    let cb = &cell_blocks[b];
    let num_cells = cb.index_map.num_local();
    if num_points > 0 && num_cells == 0 {
        return Err(GridError::SpaceMismatch(
            "CellPoints references an empty cell block",
        ));
    }
    let (td, gd) = (TD::N, GD::N);
    let surface_signed = needs_det_s && td == 2 && gd == 3;
    if surface_signed {
        if cb.flags.len() < num_cells {
            return Err(GridError::SpaceMismatch(
                "missing or short cell flags for codimension-1 surface factors",
            ));
        }
        client.check_buffer(&cb.flags)?;
    }
    let gb = g.geometry_block(b);
    client.check_buffer(g.nodes())?;
    client.check_buffer(&gb.dofmap.data)?;
    if num_points == 0 || (!needs_jac && !needs_pinv && !needs_det_s) {
        return Ok(CellPointsFactors {
            tile,
            jac: needs_jac.then(Vec::new),
            pinv: needs_pinv.then(Vec::new),
            det_s: needs_det_s.then(Vec::new),
        });
    }

    let expected_coords = num_points.checked_mul(td).ok_or(GridError::TooLarge)?;
    if points.points().len() != expected_coords {
        return Err(GridError::LengthMismatch {
            expected: expected_coords,
            found: points.points().len(),
        });
    }
    fit(num_points)?;
    fit(expected_coords)?;
    let last_cell = fit(num_cells - 1)?;

    let cell: CellType = gb.element.cell.into();
    let (degree, family, origin) = (gb.element.degree, gb.element.family, g.origin());
    let nb = tetraloma_refcell::num_lagrange_nodes(cell, degree);
    let nb_u32 = fit(nb)?;
    let per_cell_a = nb.checked_mul(gd).ok_or(GridError::TooLarge)?;

    let xe = g.evector(b)?;
    client.check_buffer(xe.origin())?;
    let coefficients = xe.coefficients(cell, degree, family, origin.as_ref())?;

    // Step 1: compute cell-indexed geometry polyset expansion coefficients `geom_a` per E-vector
    // chunk using `pull_back_setup_kernel` (`pull_back_setup_body`, 3 buffers).
    let mut geom_a_chunks = Vec::with_capacity(xe.chunks().len());
    for xe_ch in xe.chunks() {
        if xe_ch.num_cells == 0 {
            continue;
        }
        let ch_padded = xe_ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        let ch_len = per_cell_a
            .checked_mul(ch_padded)
            .ok_or(GridError::TooLarge)?;
        fit(ch_len)?;
        let geom_a_ch = DeviceBuffer::<F>::uninit(client, ch_len)?;
        if client.is_native_cpu() {
            let (x, sizes) = (&xe_ch.data, [nb, gd]);
            native_pull_back::set_up(client, x, coefficients, &geom_a_ch, ch_padded, sizes, tile)?;
            geom_a_chunks.push((xe_ch.first_cell, xe_ch.num_cells, ch_padded, geom_a_ch));
            continue;
        }
        let setup = LaunchPlan::elementwise(
            client,
            KernelKind::PullBack,
            ch_padded,
            size_of::<F>(),
            tile,
            2 * gd + 2,
        )?;
        let n = setup.vector_size;
        debug_assert_bindings(client, 3);
        // SAFETY: `n` divides `tile`, which divides `VECTOR_PAD` and `ch_padded`. `xe_ch.data` and
        // `geom_a_ch` both hold `nb * gd * ch_padded` scalars (`nb * gd * (ch_padded / n)`
        // vectors), `coefficients` holds `nb * nb + 2 + gd` scalars (`k * nb + j < nb * nb`), and
        // `pull_back_setup_kernel` writes only `v < ch_padded / n`.
        unsafe {
            pull_back_setup_kernel::launch_unchecked::<F>(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                setup.cube_count,
                setup.cube_dim,
                n,
                xe_ch.data.as_cubecl()?.vector_arg(n),
                coefficients.as_cubecl()?.arg(),
                geom_a_ch.as_cubecl()?.vector_arg(n),
                0u32,
                fit(ch_padded / n)?,
                fit(ch_padded / n)?,
                fit(ch_padded / n)?,
                setup.items_per_unit,
                nb_u32,
                gd,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
        geom_a_chunks.push((xe_ch.first_cell, xe_ch.num_cells, ch_padded, geom_a_ch));
    }

    // Allocate requested per-point output chunk slices (`num_points` single-point tiled items).
    let jac = if needs_jac {
        let per_pt = td * gd;
        let per_ch = chunk_cells::<F>(client, per_pt, tile)?;
        Some(alloc_chunks::<F>(client, num_points, per_pt, tile, per_ch)?)
    } else {
        None
    };
    let pinv = if needs_pinv {
        let per_pt = td * gd;
        let per_ch = chunk_cells::<F>(client, per_pt, tile)?;
        Some(alloc_chunks::<F>(client, num_points, per_pt, tile, per_ch)?)
    } else {
        None
    };
    let det_s = if needs_det_s {
        let per_ch = chunk_cells::<F>(client, 1, tile)?;
        Some(alloc_chunks::<F>(client, num_points, 1, tile, per_ch)?)
    } else {
        None
    };

    let mut slices: [&[QuadChunk<F>]; 3] = [&[], &[], &[]];
    let mut n_slices = 0usize;
    let jac_idx = jac.as_deref().map(|s| {
        let i = n_slices;
        slices[i] = s;
        n_slices += 1;
        i
    });
    let pinv_idx = pinv.as_deref().map(|s| {
        let i = n_slices;
        slices[i] = s;
        n_slices += 1;
        i
    });
    let det_idx = det_s.as_deref().map(|s| {
        let i = n_slices;
        slices[i] = s;
        n_slices += 1;
        i
    });
    let ranges = chunk_pairs_raw(&slices[..n_slices], tile, None);

    let pts_per_a = chunk_cells::<F>(client, per_cell_a, tile)?;
    let max_sub_padded = ranges
        .iter()
        .map(|r| r.num_cells.min(pts_per_a).next_multiple_of(tile))
        .max()
        .unwrap_or(0);
    let a_pts_len = per_cell_a
        .checked_mul(max_sub_padded)
        .ok_or(GridError::TooLarge)?;
    fit(a_pts_len)?;
    let a_pts = DeviceBuffer::<F>::uninit(client, a_pts_len)?;

    // Reuse read-only `points.cells()` (non-empty `DeviceBuffer<u32>` of length `num_points >= 1`)
    // when `!surface_signed` instead of allocating a 1-element dummy buffer per call.
    let flags_buf = if surface_signed {
        &cb.flags
    } else {
        points.cells()
    };

    let cap = loops_capacity(degree);
    let layout = loops_layout(GeomLayout::new::<TD, GD>(&gb.element, 1, tile));
    let live = gd * (td + 1) + 3 * cap + 18 + 3 * td * gd;

    for r in &ranges {
        let mut off = 0usize;
        while off < r.num_cells {
            let sub_first = r.first_cell + off;
            let sub_num = (r.num_cells - off).min(pts_per_a);
            let sub_padded = sub_num
                .checked_next_multiple_of(tile)
                .ok_or(GridError::TooLarge)?;
            let sub_first_u32 = fit(sub_first)?;
            let sub_last_u32 = fit(sub_first + sub_num - 1)?;

            // Gather cell expansion coefficients into point-aligned `a_pts` (3 buffers).
            gather_cell_a_to_points(
                client,
                &geom_a_chunks,
                points.cells(),
                &a_pts,
                sub_first,
                sub_num,
                sub_padded,
                num_cells,
                per_cell_a,
            )?;

            let chunks = r.chunks();
            if client.is_native_cpu() {
                let (kind, size) = (KernelKind::PullBack, size_of::<F>());
                let plan = NativePlan::elementwise(client, kind, sub_padded, size, tile, live)?;
                let inputs = native_pull_back::PointInputs {
                    a: &a_pts,
                    xi: points.points(),
                    cells: points.cells(),
                    flags: flags_buf,
                    last_cell: last_cell as usize,
                    points: PointRange {
                        first: sub_first,
                        num: sub_num,
                        padded: sub_padded,
                    },
                };
                let chunk = |out: &'_ Option<Vec<QuadChunk<F>>>, idx: Option<usize>| {
                    let out = &out.as_ref()?[chunks[idx?]];
                    Some((out.data.share(), sub_first - out.first_cell))
                };
                let out = [
                    chunk(&jac, jac_idx),
                    chunk(&pinv, pinv_idx),
                    chunk(&det_s, det_idx),
                ];
                let out = out
                    .each_ref()
                    .map(|o| o.as_ref().map(|(data, first)| (data, *first)));
                native_pull_back::factors(&plan, cell, degree, layout, &inputs, out)?;
                off += sub_num;
                continue;
            }

            // Plans under `KernelKind::PullBack` because this kernel shares the pull-back's
            // `pull_back_setup_body` + `expansion_loops` device basis evaluator over points.
            let eval_plan = LaunchPlan::elementwise(
                client,
                KernelKind::PullBack,
                sub_padded,
                size_of::<F>(),
                tile,
                live,
            )?;
            let n = eval_plan.vector_size;
            let a_stride = fit(sub_padded / n)?;
            let num_vectors = fit(sub_padded / n)?;

            let launch_factor = |out_ch: &QuadChunk<F>, factor: CellPointFactor| -> Result<()> {
                let out_first_tile = fit((sub_first - out_ch.first_cell) / tile)?;
                debug_assert_bindings(client, 5);
                // SAFETY: `n` divides `tile`, which divides `sub_padded` and every chunk boundary.
                // `a_pts` holds `per_cell_a * sub_padded` scalars (`per_cell_a * a_stride`
                // vectors, `v < a_stride`); `points.points()` holds `num_points * td` scalars
                // (`pi <= sub_last < num_points`); `points.cells()` holds `num_points` entries and
                // `flags_buf` holds at least `num_cells` entries when `surface_signed` (`ci <=
                // last_cell`, unread otherwise); `out_ch.data` holds `out_ch.num_cells
                // .next_multiple_of(tile) * comps` scalars covering
                // `out_first_tile..out_first_tile + sub_padded / tile`. Inactive lanes clamp `v`
                // to `0` and guard only stores by `active`.
                unsafe {
                    cell_points_factors_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        eval_plan.cube_count.clone(),
                        eval_plan.cube_dim,
                        n,
                        a_pts.as_cubecl()?.vector_arg(n),
                        points.cells().as_cubecl()?.arg(),
                        points.points().as_cubecl()?.arg(),
                        flags_buf.as_cubecl()?.arg(),
                        out_ch.data.as_cubecl()?.vector_arg(n),
                        sub_first_u32,
                        sub_last_u32,
                        last_cell,
                        a_stride,
                        out_first_tile,
                        degree,
                        num_vectors,
                        eval_plan.items_per_unit,
                        0.0f32,
                        1.0f32,
                        layout,
                        cell,
                        cap,
                        factor,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
                Ok(())
            };

            if let (Some(jc), Some(idx)) = (jac.as_ref(), jac_idx) {
                launch_factor(&jc[chunks[idx]], CellPointFactor::Jacobian)?;
            }
            if let (Some(pc), Some(idx)) = (pinv.as_ref(), pinv_idx) {
                launch_factor(&pc[chunks[idx]], CellPointFactor::Pinv)?;
            }
            if let (Some(dc), Some(idx)) = (det_s.as_ref(), det_idx) {
                launch_factor(&dc[chunks[idx]], CellPointFactor::DetS)?;
            }

            off += sub_num;
        }
    }

    Ok(CellPointsFactors {
        tile,
        jac,
        pinv,
        det_s,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use tetraloma::Mesh;
    use tetraloma_device::Client;
    use tetraloma_device::testing::{
        record_plans, with_properties, with_quad_tile, with_vector_size,
    };
    use tetraloma_device::{
        DeviceBuffer, DeviceStrided, KernelKind, Real, VectorSizeOverride, device_properties,
    };
    use tetraloma_dims::{Cell2, Cell3, D1, D2, D3, Dim, EmbeddedIn, TopoDim};
    use tetraloma_parallel::{CommDyn, IndexMap, Serial};
    use tetraloma_testing::{
        bitwise_device, cube_box, interval_box, mixed_box, mixed_surface, reference, sphere,
        square_box, supports, test_client,
    };
    use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock, GridError, Result};

    use super::{CellPointsFactors, cell_points_factors};
    use crate::{
        CellPoints, CoordinateElement, DeviceGrid, EVector, Geometry, GeometryBlock, QuadChunk,
        QuadRule, detj_block, jacobians_block, pseudo_inverse_block,
    };

    /// Adapter exposing a `tetraloma::Mesh` as `crate::DeviceGrid` for `--lib` unit tests.
    struct MeshAdapter<'a, F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim> {
        mesh: &'a Mesh<F, TD, GD>,
        client: Client,
        geometry: Geometry<F, TD, GD>,
    }

    impl<'a, F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim> MeshAdapter<'a, F, TD, GD> {
        fn new(mesh: &'a Mesh<F, TD, GD>) -> Self {
            let client = tetraloma::DeviceGrid::client(mesh);
            let n_blocks = tetraloma::DeviceGrid::cell_blocks(mesh).len();
            let mut gblocks = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let gb = tetraloma::DeviceGrid::geometry_block(mesh, b);
                let element = CoordinateElement::<TD> {
                    cell: gb.element.cell,
                    degree: gb.element.degree,
                    family: gb.element.family,
                };
                let data =
                    DeviceBuffer::from_host(client, &gb.dofmap.data.to_host().unwrap()).unwrap();
                gblocks.push(GeometryBlock {
                    element,
                    dofmap: DeviceStrided {
                        data,
                        stride: gb.dofmap.stride,
                    },
                });
            }
            let nodes = DeviceBuffer::from_host(
                client,
                &tetraloma::DeviceGrid::nodes(mesh).to_host().unwrap(),
            )
            .unwrap();
            let geometry = Geometry::new(
                gblocks,
                nodes,
                tetraloma::DeviceGrid::node_index_map(mesh).clone(),
                tetraloma::DeviceGrid::origin(mesh),
            )
            .unwrap();
            Self {
                mesh,
                client: client.clone(),
                geometry,
            }
        }
    }

    impl<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim> DeviceGrid for MeshAdapter<'_, F, TD, GD> {
        type F = F;
        type TD = TD;
        type GD = GD;

        fn client(&self) -> &Client {
            &self.client
        }
        fn comm(&self) -> &dyn CommDyn {
            &Serial
        }
        fn cell_blocks(&self) -> &[CellBlock<TD>] {
            tetraloma::DeviceGrid::cell_blocks(self.mesh)
        }
        fn vertex_index_map(&self) -> &IndexMap {
            tetraloma::DeviceGrid::vertex_index_map(self.mesh)
        }
        fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
            tetraloma::DeviceGrid::vertex_origin_ids(self.mesh)
        }
        fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
            tetraloma::DeviceGrid::entity_blocks(self.mesh, d)
        }
        fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
            tetraloma::DeviceGrid::connectivity(self.mesh, key)
        }
        fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
            tetraloma::DeviceGrid::permutation_info(self.mesh, b)
        }
        fn geometry_block(&self, b: usize) -> &GeometryBlock<TD> {
            &self.geometry.blocks()[b]
        }
        fn nodes(&self) -> &DeviceBuffer<F> {
            self.geometry.nodes()
        }
        fn node_index_map(&self) -> &IndexMap {
            self.geometry.node_index_map()
        }
        fn origin(&self) -> GD::Array<f64> {
            self.geometry.origin()
        }
        fn evector(&self, b: usize) -> Result<&EVector<F>> {
            self.geometry.evector(b)
        }
    }

    #[test]
    fn equispaced_nodes_rejects_foreign_grid_before_copying() {
        let client = tetraloma_testing::test_client();
        let mesh: Mesh<f32, D1, D1> = interval_box(1, 1).build(&client).unwrap();
        let mut grid = MeshAdapter::new(&mesh);
        grid.client = tetraloma_device::testing::foreign_client();
        let err = crate::equispaced_nodes(&grid).err();
        if client.is_native_cpu() {
            assert!(matches!(err, Some(GridError::BackendMismatch)));
        } else {
            assert!(matches!(
                err,
                Some(GridError::Server(
                    tetraloma_device::ServerError::ForeignHandle { .. }
                ))
            ));
        }
    }

    fn unpack_chunks<F: Real>(
        chunks: &[QuadChunk<F>],
        num_items: usize,
        comps: usize,
        tile: usize,
    ) -> Vec<F> {
        let mut out = Vec::with_capacity(num_items * comps);
        for ch in chunks {
            let host = ch.data.to_host().unwrap();
            for c in 0..ch.num_cells {
                let t = c / tile;
                let lane = c % tile;
                for k in 0..comps {
                    out.push(host[(t * comps + k) * tile + lane]);
                }
            }
        }
        assert_eq!(out.len(), num_items * comps);
        out
    }

    fn bits<F: Real>(xs: &[F]) -> Vec<u64> {
        xs.iter().map(|&x| x.widen().to_bits()).collect()
    }

    fn assert_close(label: &str, got: &[f64], want: &[f64], tol: f64) {
        let err = reference::rel_err(got, want);
        assert!(err <= tol, "{label}: rel err {err:.3e} > tol {tol:.3e}");
    }

    /// `gather_cell_a_to_points` skips a chunk without cells, whatever its padding, and rejects a
    /// chunk whose cells overflow before anything runs, on the native CPU backend and on CubeCL.
    #[test]
    fn gather_skips_empty_chunks() {
        use tetraloma_device::testing::record_backend_launches;

        for client in [Client::cpu().unwrap(), test_client()] {
            let cells = DeviceBuffer::from_host(&client, &[1u32, 0]).unwrap();
            let a = DeviceBuffer::from_host(&client, &[3.0f32, 4.0]).unwrap();
            let out = DeviceBuffer::<f32>::zeros(&client, 2).unwrap();
            let gather = |chunks: &[(usize, usize, usize, DeviceBuffer<f32>)]| {
                super::gather_cell_a_to_points(&client, chunks, &cells, &out, 0, 2, 2, 2, 1)
            };
            let none = DeviceBuffer::uninit(&client, 0).unwrap();
            let empty = || (2, 0, usize::MAX, none.share());
            let (res, counts) = record_backend_launches(|| gather(&[empty()]));
            assert!(res.is_ok(), "{res:?}");
            assert_eq!((counts.native, counts.cubecl), (0, 0));
            let (res, counts) =
                record_backend_launches(|| gather(&[empty(), (0, 2, 2, a.share())]));
            assert!(res.is_ok(), "{res:?}");
            assert_eq!(counts.native + counts.cubecl, 1);
            assert_eq!(out.to_host().unwrap(), [4.0, 3.0]);
            for first in [usize::MAX, u32::MAX as usize] {
                let (res, counts) = record_backend_launches(|| {
                    gather(&[(0, 2, 2, a.share()), (first, 2, 2, a.share())])
                });
                assert!(matches!(res, Err(GridError::TooLarge)), "{res:?}");
                assert_eq!((counts.native, counts.cubecl), (0, 0));
            }
        }
    }

    /// Sets the cell flags that give det J its sign.
    fn orient<F: Real>(mesh: &mut Mesh<F, D2, D3>, rule: tetraloma::OrientationRule) {
        mesh.create_entities(1).unwrap();
        mesh.orient(rule).unwrap();
    }

    fn offered_vector_sizes<F: Real>(client: &Client) -> Vec<usize> {
        let max_n = device_properties(client)
            .hardware
            .load_width
            .div_ceil(8 * size_of::<F>() as u32)
            .clamp(1, 16) as usize;
        let mut sizes = Vec::new();
        let mut n = 1usize;
        while n <= max_n {
            sizes.push(n);
            n *= 2;
        }
        sizes
    }

    fn check_mesh_factors<F, TD, GD>(mesh: &Mesh<F, TD, GD>, label: &str)
    where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let grid = MeshAdapter::new(mesh);
        let client = grid.client();
        let rule = QuadRule::for_grid(&grid, 2).unwrap();
        let bw = bitwise_device();

        for (b, cb) in grid.cell_blocks().iter().enumerate() {
            let nc = cb.index_map.num_local();
            let ps = rule.get(cb.cell).unwrap();
            let nq = ps.len();
            let pts = ps.points();
            let tol_j = reference::tolerance::<F>(reference::jacobian_scale(mesh, b, pts).unwrap());
            let tol_k = reference::tolerance::<F>(reference::pinv_scale(mesh, b, pts).unwrap());

            // Pack points in scrambled cell order (reverse cells) to exercise non-sequential `cells`.
            let mut cells = Vec::with_capacity(nc * nq);
            let mut coords = Vec::with_capacity(nc * pts.len());
            for c in (0..nc).rev() {
                cells.extend(std::iter::repeat_n(c as u32, nq));
                coords.extend(pts.iter().copied().map(F::narrow));
            }
            let cp = CellPoints::<F, TD>::new(
                client,
                b,
                DeviceBuffer::from_host(client, &cells).unwrap(),
                DeviceBuffer::from_host(client, &coords).unwrap(),
            )
            .unwrap();

            let f_all: CellPointsFactors<F> =
                cell_points_factors(&grid, &cp, true, true, true).unwrap();
            let jac_got: Vec<f64> = unpack_chunks(
                f_all.jac.as_ref().unwrap(),
                cp.len(),
                TD::N * GD::N,
                f_all.tile,
            )
            .into_iter()
            .map(F::widen)
            .collect();
            let pinv_got: Vec<f64> = unpack_chunks(
                f_all.pinv.as_ref().unwrap(),
                cp.len(),
                TD::N * GD::N,
                f_all.tile,
            )
            .into_iter()
            .map(F::widen)
            .collect();
            let det_got: Vec<f64> =
                unpack_chunks(f_all.det_s.as_ref().unwrap(), cp.len(), 1, f_all.tile)
                    .into_iter()
                    .map(F::widen)
                    .collect();

            let jac_field = jacobians_block(&grid, b, ps).unwrap();
            let pinv_field = pseudo_inverse_block(&grid, b, ps).unwrap();
            let det_q = detj_block(&grid, b, ps)
                .unwrap()
                .to_host_cell_major()
                .unwrap();
            let unpack_quad = |chunks: &[QuadChunk<F>], tile: usize, comps: usize| -> Vec<F> {
                let mut out = Vec::with_capacity(nc * nq * comps);
                for ch in chunks {
                    let host = ch.data.to_host().unwrap();
                    for c in 0..ch.num_cells {
                        let t = c / tile;
                        let lane = c % tile;
                        for q in 0..nq {
                            for k in 0..comps {
                                out.push(host[((t * nq + q) * comps + k) * tile + lane]);
                            }
                        }
                    }
                }
                out
            };
            let mat_comps = TD::N * GD::N;
            let jac_q = unpack_quad(jac_field.chunks(), jac_field.tile(), mat_comps);
            let pinv_q = unpack_quad(pinv_field.chunks(), pinv_field.tile(), mat_comps);
            let flags = cb.flags.to_host().unwrap();

            let mut jac_want = Vec::with_capacity(jac_got.len());
            let mut pinv_want = Vec::with_capacity(pinv_got.len());
            let mut det_want = Vec::with_capacity(det_got.len());
            for c in (0..nc).rev() {
                let sign = if TD::N == 2 && GD::N == 3 && (flags[c] & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                for q in 0..nq {
                    let idx = c * nq + q;
                    for k in 0..mat_comps {
                        jac_want.push(jac_q[idx * mat_comps + k].widen());
                        pinv_want.push(pinv_q[idx * mat_comps + k].widen());
                    }
                    det_want.push(sign * det_q[idx].widen());
                }
            }
            assert_close(&format!("{label} b={b} J"), &jac_got, &jac_want, tol_j);
            assert_close(&format!("{label} b={b} K"), &pinv_got, &pinv_want, tol_k);
            assert_close(&format!("{label} b={b} det_s"), &det_got, &det_want, tol_j);

            // Vector-size invariance: Scalar vs Widest bitwise on CPU, within §16 tolerances on GPU.
            let sc = with_vector_size(VectorSizeOverride::Scalar, || {
                cell_points_factors(&grid, &cp, true, true, true).unwrap()
            });
            let wi = with_vector_size(VectorSizeOverride::Widest, || {
                cell_points_factors(&grid, &cp, true, true, true).unwrap()
            });
            let sc_j = unpack_chunks(sc.jac.as_ref().unwrap(), cp.len(), TD::N * GD::N, sc.tile);
            let wi_j = unpack_chunks(wi.jac.as_ref().unwrap(), cp.len(), TD::N * GD::N, wi.tile);
            let sc_k = unpack_chunks(sc.pinv.as_ref().unwrap(), cp.len(), TD::N * GD::N, sc.tile);
            let wi_k = unpack_chunks(wi.pinv.as_ref().unwrap(), cp.len(), TD::N * GD::N, wi.tile);
            let sc_d = unpack_chunks(sc.det_s.as_ref().unwrap(), cp.len(), 1, sc.tile);
            let wi_d = unpack_chunks(wi.det_s.as_ref().unwrap(), cp.len(), 1, wi.tile);
            if bw {
                assert_eq!(bits(&sc_j), bits(&wi_j), "{label} b={b} J vec invariance");
                assert_eq!(bits(&sc_k), bits(&wi_k), "{label} b={b} K vec invariance");
                assert_eq!(
                    bits(&sc_d),
                    bits(&wi_d),
                    "{label} b={b} det_s vec invariance"
                );
            } else {
                let widen = |xs: &[F]| -> Vec<f64> { xs.iter().map(|&v| v.widen()).collect() };
                assert_close(
                    &format!("{label} b={b} J vec invariance"),
                    &widen(&sc_j),
                    &widen(&wi_j),
                    tol_j,
                );
                assert_close(
                    &format!("{label} b={b} K vec invariance"),
                    &widen(&sc_k),
                    &widen(&wi_k),
                    tol_k,
                );
                assert_close(
                    &format!("{label} b={b} det_s vec invariance"),
                    &widen(&sc_d),
                    &widen(&wi_d),
                    tol_j,
                );
            }
        }
    }

    fn run_cell_points_factors<F: Real>(client: &Client) {
        // 1D in 1D and 1D in 3D curved helix.
        let m1 = interval_box(4, 2).build::<F, D1, D1>(client).unwrap();
        check_mesh_factors(&m1, "interval D1->D1");
        let helix = interval_box(4, 2)
            .mapped(3, |x| {
                let t = 2.0 * PI * x[0];
                vec![t.cos(), t.sin(), 0.5 * x[0]]
            })
            .build::<F, D1, D3>(client)
            .unwrap();
        check_mesh_factors(&helix, "helix D1->D3");

        // 2D curved quads and triangles.
        let q2 = square_box(Cell2::Quadrilateral, 2, 2)
            .perturbed(0.04)
            .build::<F, D2, D2>(client)
            .unwrap();
        check_mesh_factors(&q2, "quad p2 D2->D2");

        // 2D in 3D oriented surface with flipped cells (exercises signed det_s J).
        let mut surf = mixed_surface(0, 2)
            .with_flipped_cells(9, 0.5)
            .build::<F, D2, D3>(client)
            .unwrap();
        orient(
            &mut surf,
            tetraloma::OrientationRule::AwayFrom([0.5, 0.5, -2.0]),
        );
        check_mesh_factors(&surf, "oriented mixed_surface D2->D3");
        let mut sph = sphere(1, 2)
            .with_flipped_cells(5, 0.5)
            .build::<F, D2, D3>(client)
            .unwrap();
        orient(&mut sph, tetraloma::OrientationRule::Outward);
        check_mesh_factors(&sph, "oriented sphere D2->D3");

        // 3D curved tets, hexes, prisms and pyramids (mixed_box).
        let tet = cube_box(Cell3::Tetrahedron, 1, 3)
            .perturbed(0.03)
            .build::<F, D3, D3>(client)
            .unwrap();
        check_mesh_factors(&tet, "tet p3 D3->D3");
        let hex = cube_box(Cell3::Hexahedron, 1, 2)
            .perturbed(0.03)
            .build::<F, D3, D3>(client)
            .unwrap();
        check_mesh_factors(&hex, "hex p2 D3->D3");
        let prism = cube_box(Cell3::Prism, 1, 2)
            .perturbed(0.02)
            .build::<F, D3, D3>(client)
            .unwrap();
        check_mesh_factors(&prism, "prism p2 D3->D3");
        let mix3 = mixed_box(1, 2)
            .perturbed(0.02)
            .build::<F, D3, D3>(client)
            .unwrap();
        check_mesh_factors(&mix3, "mixed_box p2 D3->D3 (pyramids + tets)");

        // Empty CellPoints and out-of-range block.
        let grid_q2 = MeshAdapter::new(&q2);
        let empty = CellPoints::<F, D2>::new(
            client,
            0,
            DeviceBuffer::from_host(client, &[]).unwrap(),
            DeviceBuffer::from_host(client, &[]).unwrap(),
        )
        .unwrap();
        let ef = cell_points_factors(&grid_q2, &empty, true, false, true).unwrap();
        assert!(ef.jac.as_ref().unwrap().is_empty());
        assert!(ef.pinv.is_none());
        assert!(ef.det_s.as_ref().unwrap().is_empty());

        let oob = CellPoints::<F, D2>::new(
            client,
            5,
            DeviceBuffer::from_host(client, &[0u32]).unwrap(),
            DeviceBuffer::from_host(client, &[F::narrow(0.2), F::narrow(0.3)]).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            cell_points_factors(&grid_q2, &oob, true, false, false),
            Err(GridError::SpaceMismatch(_))
        ));

        // Multi-chunk test: lower max_page_size so both `xe` and output factors span multiple chunks.
        let big = square_box(Cell2::Triangle, 6, 2)
            .perturbed(0.02)
            .build::<F, D2, D2>(client)
            .unwrap();
        let mut props = client.properties().clone();
        // 6*6*2 = 72 p2 triangles (6 nodes * 2 dims = 12 scalars/cell, 4 Gauss pts => 288 points,
        // 576 coord scalars, 1152 J/K scalars): 768 scalars fits coords (576) while forcing >= 2
        // xe chunks (864 > 768) and >= 2 output J/K chunks (1152 > 768).
        props.memory.max_page_size = (768 * size_of::<F>()) as u64;
        with_properties(props, || {
            let g_big = MeshAdapter::new(&big);
            assert!(
                g_big.evector(0).unwrap().chunks().len() >= 2,
                "expected multi-chunk evector"
            );
            let rule_big = QuadRule::for_grid(&g_big, 2).unwrap();
            let ps_big = rule_big.get(Cell2::Triangle).unwrap();
            let nc_big = g_big.cell_blocks()[0].index_map.num_local();
            let mut cells = Vec::with_capacity(nc_big * ps_big.len());
            let mut coords = Vec::with_capacity(nc_big * ps_big.points().len());
            for c in (0..nc_big).rev() {
                cells.extend(std::iter::repeat_n(c as u32, ps_big.len()));
                coords.extend(ps_big.points().iter().copied().map(F::narrow));
            }
            let cp_big = CellPoints::<F, D2>::new(
                client,
                0,
                DeviceBuffer::from_host(client, &cells).unwrap(),
                DeviceBuffer::from_host(client, &coords).unwrap(),
            )
            .unwrap();
            let f_big = cell_points_factors(&g_big, &cp_big, true, false, false).unwrap();
            assert!(
                f_big.jac.as_ref().unwrap().len() >= 2,
                "expected multi-chunk factor output"
            );
            check_mesh_factors(&big, "multi-chunk tri p2 D2->D2");
        });
    }

    /// Every subset of J, K and det J has the values of all three together: the native backend
    /// writes the wanted ones from one basis evaluation (M26.T2).
    #[test]
    fn cell_points_factors_of_every_subset_agree() {
        fn check<F: Real, TD: TopoDim + EmbeddedIn<D3>>(mesh: &Mesh<F, TD, D3>) {
            let grid = MeshAdapter::new(mesh);
            let cells = grid.cell_blocks()[0].index_map.num_local();
            let points = make_cp::<F, TD>(grid.client(), cells, 37);
            let values = |chunks: &Option<Vec<QuadChunk<F>>>| -> Option<Vec<F>> {
                let chunks = chunks.as_ref()?.iter();
                Some(chunks.flat_map(|c| c.data.to_host().unwrap()).collect())
            };
            let all = cell_points_factors(&grid, &points, true, true, true).unwrap();
            for wanted in 0..8 {
                let [j, k, d] = [1, 2, 4].map(|bit| wanted & bit != 0);
                let some = cell_points_factors(&grid, &points, j, k, d).unwrap();
                for (wanted, some, all) in [
                    (j, &some.jac, &all.jac),
                    (k, &some.pinv, &all.pinv),
                    (d, &some.det_s, &all.det_s),
                ] {
                    assert_eq!(values(some), values(all).filter(|_| wanted));
                }
            }
        }
        fn run<F: Real>(client: &Client) {
            let solid = cube_box(Cell3::Tetrahedron, 2, 2).perturbed(0.02);
            check::<F, D3>(&solid.build(client).unwrap());
            let surface = sphere(1, 2).with_flipped_cells(5, 0.5);
            check::<F, D2>(&surface.build(client).unwrap());
        }
        let client = test_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    /// Named unit test for `tetraloma_geometry::cell_points_factors` (M15.T5).
    #[test]
    fn cell_points_factors_match_quad_rule() {
        let client = test_client();
        run_cell_points_factors::<f32>(&client);
        if supports::<f64>(&client) {
            run_cell_points_factors::<f64>(&client);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_factors_invariance_case<F, TD, GD>(
        grid: &MeshAdapter<'_, F, TD, GD>,
        cp: &CellPoints<F, TD>,
        sizes: &[usize],
        tile: usize,
        min_out_chunks: usize,
        min_pullback_launches: usize,
        tol_j: f64,
        tol_k: f64,
        label: &str,
    ) where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let bw = bitwise_device();
        let mat_comps = TD::N * GD::N;
        let widen = |xs: &[F]| -> Vec<f64> { xs.iter().map(|&v| v.widen()).collect() };
        let mut ref_out: Option<(Vec<F>, Vec<F>, Vec<F>)> = None;

        for &n in sizes {
            let (f, plans) = record_plans(|| {
                with_quad_tile(tile, || {
                    with_vector_size(VectorSizeOverride::Fixed(n), || {
                        cell_points_factors(grid, cp, true, true, true).unwrap()
                    })
                })
            });
            if !cp.is_empty() {
                assert!(
                    plans.iter().any(|(k, _)| *k == KernelKind::Scalar),
                    "{label}: expected gather kernel under KernelKind::Scalar"
                );
                let pb_launches = plans
                    .iter()
                    .filter(|(k, p)| *k == KernelKind::PullBack && p.vector_size == n)
                    .count();
                assert!(
                    pb_launches >= min_pullback_launches,
                    "{label}: expected >= {min_pullback_launches} PullBack launches at N={n}, got {pb_launches}"
                );
                assert!(
                    f.jac.as_ref().unwrap().len() >= min_out_chunks
                        && f.pinv.as_ref().unwrap().len() >= min_out_chunks,
                    "{label}: expected >= {min_out_chunks} output factor chunks, got jac={} pinv={}",
                    f.jac.as_ref().unwrap().len(),
                    f.pinv.as_ref().unwrap().len()
                );
            }
            let j = unpack_chunks(f.jac.as_ref().unwrap(), cp.len(), mat_comps, f.tile);
            let k = unpack_chunks(f.pinv.as_ref().unwrap(), cp.len(), mat_comps, f.tile);
            let d = unpack_chunks(f.det_s.as_ref().unwrap(), cp.len(), 1, f.tile);
            if let Some((ref rj, ref rk, ref rd)) = ref_out {
                if bw {
                    assert_eq!(bits(&j), bits(rj), "{label} J N={n}");
                    assert_eq!(bits(&k), bits(rk), "{label} K N={n}");
                    assert_eq!(bits(&d), bits(rd), "{label} det_s N={n}");
                } else {
                    assert_close(&format!("{label} J N={n}"), &widen(&j), &widen(rj), tol_j);
                    assert_close(&format!("{label} K N={n}"), &widen(&k), &widen(rk), tol_k);
                    assert_close(
                        &format!("{label} det_s N={n}"),
                        &widen(&d),
                        &widen(rd),
                        tol_j,
                    );
                }
            } else {
                ref_out = Some((j, k, d));
            }
        }
    }

    fn check_factors_tile_1_vs_16<F, TD, GD>(
        grid: &MeshAdapter<'_, F, TD, GD>,
        cp: &CellPoints<F, TD>,
        widest: usize,
        tol_j: f64,
        tol_k: f64,
        label: &str,
    ) where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let bw = bitwise_device();
        let mat_comps = TD::N * GD::N;
        let widen = |xs: &[F]| -> Vec<f64> { xs.iter().map(|&v| v.widen()).collect() };
        let f_t1 = with_quad_tile(1, || {
            with_vector_size(VectorSizeOverride::Scalar, || {
                cell_points_factors(grid, cp, true, true, true).unwrap()
            })
        });
        let f_t16 = with_quad_tile(16, || {
            with_vector_size(VectorSizeOverride::Fixed(widest), || {
                cell_points_factors(grid, cp, true, true, true).unwrap()
            })
        });
        assert_eq!((f_t1.tile, f_t16.tile), (1, 16));
        let (j1, j16) = (
            unpack_chunks(f_t1.jac.as_ref().unwrap(), cp.len(), mat_comps, 1),
            unpack_chunks(f_t16.jac.as_ref().unwrap(), cp.len(), mat_comps, 16),
        );
        let (k1, k16) = (
            unpack_chunks(f_t1.pinv.as_ref().unwrap(), cp.len(), mat_comps, 1),
            unpack_chunks(f_t16.pinv.as_ref().unwrap(), cp.len(), mat_comps, 16),
        );
        let (d1, d16) = (
            unpack_chunks(f_t1.det_s.as_ref().unwrap(), cp.len(), 1, 1),
            unpack_chunks(f_t16.det_s.as_ref().unwrap(), cp.len(), 1, 16),
        );
        if bw {
            assert_eq!(bits(&j1), bits(&j16), "{label} tile 1 vs 16 J");
            assert_eq!(bits(&k1), bits(&k16), "{label} tile 1 vs 16 K");
            assert_eq!(bits(&d1), bits(&d16), "{label} tile 1 vs 16 det_s");
        } else {
            assert_close(
                &format!("{label} tile 1 vs 16 J"),
                &widen(&j1),
                &widen(&j16),
                tol_j,
            );
            assert_close(
                &format!("{label} tile 1 vs 16 K"),
                &widen(&k1),
                &widen(&k16),
                tol_k,
            );
            assert_close(
                &format!("{label} tile 1 vs 16 det_s"),
                &widen(&d1),
                &widen(&d16),
                tol_j,
            );
        }
    }

    fn make_cp<F: Real, TD: TopoDim>(
        client: &Client,
        num_cells: usize,
        len: usize,
    ) -> CellPoints<F, TD> {
        let cells: Vec<u32> = (0..len).map(|i| ((i * 7 + 3) % num_cells) as u32).collect();
        let coords: Vec<F> = (0..len)
            .flat_map(|i| {
                (0..TD::N).map(move |d| {
                    let v =
                        0.05 + (((i * (13 + 4 * d) + 5 * d) % 83) as f64) / (95.0 * TD::N as f64);
                    F::narrow(v)
                })
            })
            .collect();
        CellPoints::new(
            client,
            0,
            DeviceBuffer::from_host(client, &cells).unwrap(),
            DeviceBuffer::from_host(client, &coords).unwrap(),
        )
        .unwrap()
    }

    fn run_factors_vector_size_and_tile_invariance<F: Real>(client: &Client) {
        let sizes = offered_vector_sizes::<F>(client);
        let widest = *sizes.last().unwrap();
        let tile = 16usize;

        // 1) Lengths 0, 1, 15, 16, 17 on curved quad p = 2 and flipped oriented 3D sphere, across
        //    all offered sizes up to 16 at tile width 16, plus tile width 1 vs 16 (section 16).
        let q2 = square_box(Cell2::Quadrilateral, 2, 2)
            .perturbed(0.03)
            .build::<F, D2, D2>(client)
            .unwrap();
        let gq2 = MeshAdapter::new(&q2);
        let rule2 = QuadRule::for_grid(&gq2, 2).unwrap();
        let pts2 = rule2.get(Cell2::Quadrilateral).unwrap().points();
        let tol_j2 = reference::tolerance::<F>(reference::jacobian_scale(&q2, 0, pts2).unwrap());
        let tol_k2 = reference::tolerance::<F>(reference::pinv_scale(&q2, 0, pts2).unwrap());
        let nc_q2 = gq2.cell_blocks()[0].index_map.num_local();
        for &len in &[0usize, 1, 15, 16, 17] {
            let cp = make_cp::<F, D2>(client, nc_q2, len);
            check_factors_invariance_case(
                &gq2,
                &cp,
                &sizes,
                tile,
                1,
                1,
                tol_j2,
                tol_k2,
                &format!("quad p2 len={len}"),
            );
        }
        let cp17_q2 = make_cp::<F, D2>(client, nc_q2, 17);
        check_factors_tile_1_vs_16(&gq2, &cp17_q2, widest, tol_j2, tol_k2, "quad p2");

        // Oriented 3D surface with flipped cells (exercises the signed `det_s` flag branch).
        let mut sph = sphere(1, 2)
            .with_flipped_cells(5, 0.5)
            .build::<F, D2, D3>(client)
            .unwrap();
        orient(&mut sph, tetraloma::OrientationRule::Outward);
        let gsph = MeshAdapter::new(&sph);
        let rule_s = QuadRule::for_grid(&gsph, 2).unwrap();
        let pts_s = rule_s.get(Cell2::Triangle).unwrap().points();
        let tol_js = reference::tolerance::<F>(reference::jacobian_scale(&sph, 0, pts_s).unwrap());
        let tol_ks = reference::tolerance::<F>(reference::pinv_scale(&sph, 0, pts_s).unwrap());
        let nc_sph = gsph.cell_blocks()[0].index_map.num_local();
        for &len in &[0usize, 1, 15, 16, 17] {
            let cp = make_cp::<F, D2>(client, nc_sph, len);
            check_factors_invariance_case(
                &gsph,
                &cp,
                &sizes,
                tile,
                1,
                1,
                tol_js,
                tol_ks,
                &format!("sphere p2 len={len}"),
            );
        }
        let cp17_sph = make_cp::<F, D2>(client, nc_sph, 17);
        check_factors_tile_1_vs_16(&gsph, &cp17_sph, widest, tol_js, tol_ks, "sphere p2");

        // 2) Section 16 large length: 10^6 + 3 points on p = 1 triangles across all offered sizes.
        let tri1 = square_box(Cell2::Triangle, 4, 1)
            .build::<F, D2, D2>(client)
            .unwrap();
        let gtri1 = MeshAdapter::new(&tri1);
        let cp_1m = make_cp::<F, D2>(
            client,
            gtri1.cell_blocks()[0].index_map.num_local(),
            1_000_003,
        );
        let tol_1 = reference::tolerance::<F>(1.0);
        check_factors_invariance_case(
            &gtri1,
            &cp_1m,
            &sizes,
            tile,
            1,
            1,
            tol_1,
            tol_1,
            "tri p1 1e6+3",
        );

        // 3) Section 16 p = 3 length: 16k + 3 points on curved p = 3 tetrahedra with lowered
        //    max_page_size forcing >= 3 output factor chunks (J and K) and >= 3 `PullBack`
        //    launches across all offered sizes (multi-chunk geometry E-vectors are separately
        //    covered in `cell_points_factors_match_quad_rule`).
        let tet3 = cube_box(Cell3::Tetrahedron, 1, 3)
            .perturbed(0.02)
            .build::<F, D3, D3>(client)
            .unwrap();
        let gtet3 = MeshAdapter::new(&tet3);
        let rule3 = QuadRule::for_grid(&gtet3, 2).unwrap();
        let pts3 = rule3.get(Cell3::Tetrahedron).unwrap().points();
        let tol_j3 = reference::tolerance::<F>(reference::jacobian_scale(&tet3, 0, pts3).unwrap());
        let tol_k3 = reference::tolerance::<F>(reference::pinv_scale(&tet3, 0, pts3).unwrap());
        let cp_16k = make_cp::<F, D3>(
            client,
            gtet3.cell_blocks()[0].index_map.num_local(),
            16 * 1024 + 3,
        );
        let mut props = client.properties().clone();
        // `16k + 3` points * 9 scalars = 147,483 scalars for J/K; a 50k-scalar page splits J and K
        // into 3 chunks (5552 + 5552 + 5283) and `a_pts` (60 scalars/point) into 20 sub-ranges.
        props.memory.max_page_size = (50_000 * size_of::<F>()) as u64;
        with_properties(props, || {
            check_factors_invariance_case(
                &gtet3,
                &cp_16k,
                &sizes,
                tile,
                3,
                3,
                tol_j3,
                tol_k3,
                "tet p3 16k+3",
            );
        });
    }

    /// Section 8 & 16 vector-size and tile-width invariance for `cell_points_factors`.
    #[test]
    fn cell_points_factors_vector_size_and_tile_invariance() {
        let client = test_client();
        run_factors_vector_size_and_tile_invariance::<f32>(&client);
        if supports::<f64>(&client) {
            run_factors_vector_size_and_tile_invariance::<f64>(&client);
        }
    }

    #[test]
    fn cell_points_factors_validates_custom_grid_surface_flags_before_dispatch() {
        use tetraloma::{GhostMode, MeshBuilder, NodeFamily};
        use tetraloma_device::ServerError;
        use tetraloma_device::testing::record_backend_launches;
        use tetraloma_testing::mismatched_clients;

        struct SurfaceFlagGrid<'a> {
            inner: MeshAdapter<'a, f32, D2, D3>,
            cell_blocks: Vec<CellBlock<D2>>,
        }

        impl<'a> SurfaceFlagGrid<'a> {
            fn new(mesh: &'a Mesh<f32, D2, D3>, flags: DeviceBuffer<u32>) -> Self {
                let inner = MeshAdapter::new(mesh);
                let cb = &inner.cell_blocks()[0];
                let cell_blocks = vec![CellBlock::new(
                    cb.cell,
                    cb.index_map.clone(),
                    DeviceStrided {
                        data: cb.vertices.data.share(),
                        stride: cb.vertices.stride,
                    },
                    cb.origin_ids.share(),
                    flags,
                )];
                Self { inner, cell_blocks }
            }
        }

        impl DeviceGrid for SurfaceFlagGrid<'_> {
            type F = f32;
            type TD = D2;
            type GD = D3;
            fn client(&self) -> &Client {
                self.inner.client()
            }
            fn comm(&self) -> &dyn CommDyn {
                self.inner.comm()
            }
            fn cell_blocks(&self) -> &[CellBlock<D2>] {
                &self.cell_blocks
            }
            fn geometry_block(&self, b: usize) -> &GeometryBlock<D2> {
                self.inner.geometry_block(b)
            }
            fn nodes(&self) -> &DeviceBuffer<f32> {
                self.inner.nodes()
            }
            fn origin(&self) -> [f64; 3] {
                self.inner.origin()
            }
            fn evector(&self, b: usize) -> Result<&EVector<f32>> {
                self.inner.evector(b)
            }
            fn node_index_map(&self) -> &IndexMap {
                self.inner.node_index_map()
            }
            fn vertex_index_map(&self) -> &IndexMap {
                self.inner.vertex_index_map()
            }
            fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
                self.inner.vertex_origin_ids()
            }
            fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
                self.inner.entity_blocks(d)
            }
            fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
                self.inner.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                self.inner.permutation_info(b)
            }
        }

        let build_surface = |client: &Client, empty: bool| -> Mesh<f32, D2, D3> {
            let elem = tetraloma::CoordinateElement {
                cell: Cell2::Triangle,
                degree: 1,
                family: NodeFamily::Equispaced,
            };
            let coords: &[f64] = if empty {
                &[]
            } else {
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            };
            let dofs: &[u32] = if empty { &[] } else { &[0, 1, 2] };
            MeshBuilder::new(client)
                .nodes(coords, None)
                .cell_block(elem, dofs, None)
                .ghosts(GhostMode::None)
                .build()
                .unwrap()
        };

        let make_cp = |client: &Client, n_pts: usize| -> CellPoints<f32, D2> {
            let cells = DeviceBuffer::from_host(client, &vec![0u32; n_pts]).unwrap();
            let pts = DeviceBuffer::from_host(client, &vec![0.25f32; n_pts * 2]).unwrap();
            CellPoints::<f32, D2>::new(client, 0, cells, pts).unwrap()
        };

        let native = Client::cpu_with_threads(1).unwrap();
        let native_other = Client::cpu_with_threads(2).unwrap();

        use crate::{PointSet, normals_block};

        for (client, other, is_foreign) in mismatched_clients() {
            let (client, other) = (&client, &other);
            for (empty_cells, n_pts) in [(true, 0usize), (false, 0usize), (false, 1usize)] {
                let mesh = build_surface(client, empty_cells);
                let n_cells = usize::from(!empty_cells);
                let bad_flags = DeviceBuffer::<u32>::zeros(other, n_cells).unwrap();
                let grid = SurfaceFlagGrid::new(&mesh, bad_flags);
                let cp = make_cp(client, n_pts);
                let pts = if n_pts == 0 {
                    PointSet::<f32, D2>::new(client, Cell2::Triangle, vec![], vec![]).unwrap()
                } else {
                    PointSet::<f32, D2>::new(client, Cell2::Triangle, vec![0.25, 0.25], vec![0.5])
                        .unwrap()
                };
                for (name, (res, counts)) in [
                    (
                        "cell_points_factors",
                        record_backend_launches(|| {
                            cell_points_factors(&grid, &cp, false, false, true).err()
                        }),
                    ),
                    (
                        "jacobians_block",
                        record_backend_launches(|| jacobians_block(&grid, 0, &pts).err()),
                    ),
                    (
                        "normals_block",
                        record_backend_launches(|| normals_block(&grid, 0, &pts).err()),
                    ),
                    (
                        "measure_block",
                        record_backend_launches(|| crate::measure_block(&grid, 0, &pts).err()),
                    ),
                ] {
                    if is_foreign {
                        assert!(
                            matches!(
                                res,
                                Some(GridError::Server(ServerError::ForeignHandle { .. }))
                            ),
                            "{name} empty_cells={empty_cells} n_pts={n_pts}: {res:?}"
                        );
                    } else {
                        assert!(
                            matches!(res, Some(GridError::BackendMismatch)),
                            "{name} empty_cells={empty_cells} n_pts={n_pts}: {res:?}"
                        );
                    }
                    assert_eq!((counts.native, counts.cubecl), (0, 0));
                }
            }
        }

        // Shape error (short flags) stays SpaceMismatch with zero launches.
        let selected = test_client();
        let mesh = build_surface(&selected, false);
        let short_flags = DeviceBuffer::<u32>::zeros(&selected, 0).unwrap();
        let short_grid = SurfaceFlagGrid::new(&mesh, short_flags);
        let cp_one = make_cp(&selected, 1);
        let (res, counts) = record_backend_launches(|| {
            cell_points_factors(&short_grid, &cp_one, false, false, true).err()
        });
        assert!(matches!(res, Some(GridError::SpaceMismatch(_))), "{res:?}");
        assert_eq!((counts.native, counts.cubecl), (0, 0));

        // Compatible distinct native clients: empty launches nothing, populated runs.
        let mesh_native = build_surface(&native, false);
        let compat_flags = DeviceBuffer::<u32>::zeros(&native_other, 1).unwrap();
        let compat_grid = SurfaceFlagGrid::new(&mesh_native, compat_flags);
        let cp_empty = make_cp(&native, 0);
        let pts_empty = PointSet::<f32, D2>::new(&native, Cell2::Triangle, vec![], vec![]).unwrap();
        let pts_one =
            PointSet::<f32, D2>::new(&native, Cell2::Triangle, vec![0.25, 0.25], vec![0.5])
                .unwrap();
        let (res_empty, counts) = record_backend_launches(|| {
            cell_points_factors(&compat_grid, &cp_empty, false, false, true)
        });
        assert!(res_empty.is_ok());
        assert_eq!((counts.native, counts.cubecl), (0, 0));
        let (norm_empty, counts) =
            record_backend_launches(|| normals_block(&compat_grid, 0, &pts_empty));
        assert!(norm_empty.is_ok());
        assert_eq!((counts.native, counts.cubecl), (0, 0));

        let empty_native = build_surface(&native, true);
        let compat_empty_grid = SurfaceFlagGrid::new(
            &empty_native,
            DeviceBuffer::<u32>::zeros(&native_other, 0).unwrap(),
        );
        let (norm_empty_cells, counts) =
            record_backend_launches(|| normals_block(&compat_empty_grid, 0, &pts_one));
        assert!(norm_empty_cells.is_ok());
        assert_eq!((counts.native, counts.cubecl), (0, 0));

        let cp_pop = make_cp(&native, 1);
        // `cell_points_factors` runs, on the grid's client, with flags of another native client.
        let (det, counts) = record_backend_launches(|| {
            cell_points_factors(&compat_grid, &cp_pop, false, false, true).unwrap()
        });
        assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");
        assert_eq!(det.det_s.unwrap()[0].data.to_host().unwrap()[0], 1.0);
        // So does `normals_block`.
        let (normals, counts) =
            record_backend_launches(|| normals_block(&compat_grid, 0, &pts_one).unwrap());
        assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");
        assert_eq!(normals.to_host_cell_major().unwrap(), [[0.0, 0.0, 1.0]]);

        // Mixed-backend and foreign-server Geometry (unbuilt E-vector) and overridden E-vector
        // are rejected before any kernel launch across `launch_factor`, `pull_back_block` and
        // `cell_points_factors`.
        let make_geom = |client: &Client, empty: bool| -> Geometry<f32, D2, D3> {
            let elem = CoordinateElement {
                cell: Cell2::Triangle,
                degree: 1,
                family: NodeFamily::Equispaced,
            };
            let coords: &[f32] = if empty {
                &[]
            } else {
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            };
            let dofs: &[u32] = if empty { &[] } else { &[0, 1, 2] };
            let n_nodes = if empty { 0 } else { 3 };
            Geometry::new(
                vec![GeometryBlock {
                    element: elem,
                    dofmap: DeviceStrided {
                        data: DeviceBuffer::from_host(client, dofs).unwrap(),
                        stride: 3,
                    },
                }],
                DeviceBuffer::from_host(client, coords).unwrap(),
                IndexMap::new(&Serial, n_nodes).unwrap(),
                [0.0, 0.0, 0.0],
            )
            .unwrap()
        };

        struct DofmapOnlyGrid<'a> {
            inner: MeshAdapter<'a, f32, D2, D3>,
            geom_block: GeometryBlock<D2>,
        }
        impl DeviceGrid for DofmapOnlyGrid<'_> {
            type F = f32;
            type TD = D2;
            type GD = D3;
            fn client(&self) -> &Client {
                self.inner.client()
            }
            fn comm(&self) -> &dyn CommDyn {
                self.inner.comm()
            }
            fn cell_blocks(&self) -> &[CellBlock<D2>] {
                self.inner.cell_blocks()
            }
            fn geometry_block(&self, b: usize) -> &GeometryBlock<D2> {
                assert_eq!(b, 0);
                &self.geom_block
            }
            fn nodes(&self) -> &DeviceBuffer<f32> {
                self.inner.nodes()
            }
            fn origin(&self) -> [f64; 3] {
                self.inner.origin()
            }
            fn evector(&self, b: usize) -> Result<&EVector<f32>> {
                self.inner.evector(b)
            }
            fn node_index_map(&self) -> &IndexMap {
                self.inner.node_index_map()
            }
            fn vertex_index_map(&self) -> &IndexMap {
                self.inner.vertex_index_map()
            }
            fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
                self.inner.vertex_origin_ids()
            }
            fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
                self.inner.entity_blocks(d)
            }
            fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
                self.inner.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                self.inner.permutation_info(b)
            }
        }

        for (grid_client, geom_client, is_foreign) in mismatched_clients() {
            let (grid_client, geom_client) = (&grid_client, &geom_client);
            for empty_cells in [true, false] {
                let host_mesh = build_surface(grid_client, empty_cells);
                let mut adapter = MeshAdapter::new(&host_mesh);
                adapter.geometry = make_geom(geom_client, empty_cells);
                let n_cells = usize::from(!empty_cells);
                let pts = PointSet::<f32, D2>::new(
                    grid_client,
                    Cell2::Triangle,
                    vec![0.25, 0.25],
                    vec![0.5],
                )
                .unwrap();
                let pts_empty =
                    PointSet::<f32, D2>::new(grid_client, Cell2::Triangle, vec![], vec![]).unwrap();
                let x = crate::QuadField::<f32, crate::VecShape<D3>>::uninit(
                    grid_client,
                    n_cells,
                    1,
                    tetraloma_device::VectorPolicy::for_client(grid_client)
                        .quad_tile(size_of::<f32>()),
                )
                .unwrap();
                let cp = make_cp(grid_client, n_cells);

                let dofmap_inner = MeshAdapter::new(&host_mesh);
                let dofmap_element = dofmap_inner.geometry_block(0).element;
                let dofmap_only = DofmapOnlyGrid {
                    inner: dofmap_inner,
                    geom_block: GeometryBlock {
                        element: dofmap_element,
                        dofmap: DeviceStrided {
                            data: DeviceBuffer::from_host(
                                geom_client,
                                if empty_cells { &[] } else { &[0u32, 1, 2] },
                            )
                            .unwrap(),
                            stride: 3,
                        },
                    },
                };

                for (name, (res, counts)) in [
                    (
                        "nodes+dofmap jacobians_block",
                        record_backend_launches(|| jacobians_block(&adapter, 0, &pts).err()),
                    ),
                    (
                        "nodes+dofmap pull_back_block",
                        record_backend_launches(|| {
                            crate::pull_back_block(
                                &adapter,
                                0,
                                &x,
                                &crate::PullBackOptions::default(),
                            )
                            .err()
                        }),
                    ),
                    (
                        "nodes+dofmap cell_points_factors",
                        record_backend_launches(|| {
                            cell_points_factors(&adapter, &cp, true, false, false).err()
                        }),
                    ),
                    (
                        "nodes+dofmap measure_block",
                        record_backend_launches(|| crate::measure_block(&adapter, 0, &pts).err()),
                    ),
                    (
                        "nodes+dofmap measure_block empty_pts",
                        record_backend_launches(|| {
                            crate::measure_block(&adapter, 0, &pts_empty).err()
                        }),
                    ),
                    (
                        "dofmap_only jacobians_block",
                        record_backend_launches(|| jacobians_block(&dofmap_only, 0, &pts).err()),
                    ),
                    (
                        "dofmap_only pull_back_block",
                        record_backend_launches(|| {
                            crate::pull_back_block(
                                &dofmap_only,
                                0,
                                &x,
                                &crate::PullBackOptions::default(),
                            )
                            .err()
                        }),
                    ),
                    (
                        "dofmap_only cell_points_factors",
                        record_backend_launches(|| {
                            cell_points_factors(&dofmap_only, &cp, true, false, false).err()
                        }),
                    ),
                    (
                        "dofmap_only measure_block",
                        record_backend_launches(|| {
                            crate::measure_block(&dofmap_only, 0, &pts).err()
                        }),
                    ),
                    (
                        "dofmap_only measure_block empty_pts",
                        record_backend_launches(|| {
                            crate::measure_block(&dofmap_only, 0, &pts_empty).err()
                        }),
                    ),
                ] {
                    if is_foreign {
                        assert!(
                            matches!(
                                res,
                                Some(GridError::Server(ServerError::ForeignHandle { .. }))
                            ),
                            "unbuilt evector {name} empty={empty_cells}: {res:?}"
                        );
                    } else {
                        assert!(
                            matches!(res, Some(GridError::BackendMismatch)),
                            "unbuilt evector {name} empty={empty_cells}: {res:?}"
                        );
                    }
                    assert_eq!((counts.native, counts.cubecl), (0, 0));
                }
            }
        }

        // Custom grid with valid nodes/dofmap/flags on `foreign` whose `evector(0)` returns a
        // pre-built `EVector` from `cube` (distinct CubeCL server): each entry point calls
        // `evector(0)` at most once and rejects with `ForeignHandle` before dispatch.
        struct ForeignEVectorGrid<'a> {
            client: Client,
            cell_blocks: Vec<CellBlock<D2>>,
            local_geom: Geometry<f32, D2, D3>,
            other_geom: Geometry<f32, D2, D3>,
            mesh: &'a Mesh<f32, D2, D3>,
            evector_reads: std::cell::Cell<usize>,
        }
        impl DeviceGrid for ForeignEVectorGrid<'_> {
            type F = f32;
            type TD = D2;
            type GD = D3;
            fn client(&self) -> &Client {
                &self.client
            }
            fn comm(&self) -> &dyn CommDyn {
                &Serial
            }
            fn cell_blocks(&self) -> &[CellBlock<D2>] {
                &self.cell_blocks
            }
            fn geometry_block(&self, b: usize) -> &GeometryBlock<D2> {
                &self.local_geom.blocks()[b]
            }
            fn nodes(&self) -> &DeviceBuffer<f32> {
                self.local_geom.nodes()
            }
            fn origin(&self) -> [f64; 3] {
                self.local_geom.origin()
            }
            fn evector(&self, b: usize) -> Result<&EVector<f32>> {
                self.evector_reads.set(self.evector_reads.get() + 1);
                self.other_geom.evector(b)
            }
            fn node_index_map(&self) -> &IndexMap {
                self.local_geom.node_index_map()
            }
            fn vertex_index_map(&self) -> &IndexMap {
                tetraloma::DeviceGrid::vertex_index_map(self.mesh)
            }
            fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
                tetraloma::DeviceGrid::vertex_origin_ids(self.mesh)
            }
            fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
                tetraloma::DeviceGrid::entity_blocks(self.mesh, d)
            }
            fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
                tetraloma::DeviceGrid::connectivity(self.mesh, key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                tetraloma::DeviceGrid::permutation_info(self.mesh, b)
            }
        }
        // A grid on a server that runs nothing, with the E-vector of a grid on the test device.
        let foreign = tetraloma_device::testing::foreign_client();
        let adapter = MeshAdapter::new(&mesh);
        let _ = adapter.geometry.evector(0).unwrap();
        let cb = &adapter.cell_blocks()[0];
        let ev_grid = ForeignEVectorGrid {
            client: foreign.clone(),
            cell_blocks: vec![CellBlock::new(
                cb.cell,
                cb.index_map.clone(),
                DeviceStrided {
                    data: DeviceBuffer::<u32>::zeros(&foreign, 3).unwrap(),
                    stride: 3,
                },
                DeviceBuffer::<u32>::zeros(&foreign, 2).unwrap(),
                DeviceBuffer::<u32>::zeros(&foreign, 1).unwrap(),
            )],
            local_geom: make_geom(&foreign, false),
            other_geom: adapter.geometry,
            mesh: &mesh,
            evector_reads: std::cell::Cell::new(0),
        };
        let props = if selected.is_native_cpu() {
            tetraloma_testing::gpu_properties()
        } else {
            selected.properties().clone()
        };
        with_properties(props, || {
            let pts_for =
                PointSet::<f32, D2>::new(&foreign, Cell2::Triangle, vec![0.25, 0.25], vec![0.5])
                    .unwrap();
            let x_for = crate::QuadField::<f32, crate::VecShape<D3>>::uninit(
                &foreign,
                1,
                1,
                tetraloma_device::VectorPolicy::for_client(&foreign).quad_tile(size_of::<f32>()),
            )
            .unwrap();
            let cp_for = make_cp(&foreign, 1);
            for (name, (res, counts)) in [
                (
                    "jacobians_block",
                    record_backend_launches(|| jacobians_block(&ev_grid, 0, &pts_for).err()),
                ),
                (
                    "pull_back_block",
                    record_backend_launches(|| {
                        crate::pull_back_block(
                            &ev_grid,
                            0,
                            &x_for,
                            &crate::PullBackOptions::default(),
                        )
                        .err()
                    }),
                ),
                (
                    "cell_points_factors",
                    record_backend_launches(|| {
                        cell_points_factors(&ev_grid, &cp_for, true, false, false).err()
                    }),
                ),
            ] {
                let refused = if selected.is_native_cpu() {
                    matches!(res, Some(GridError::BackendMismatch))
                } else {
                    matches!(
                        res,
                        Some(GridError::Server(ServerError::ForeignHandle { .. }))
                    )
                };
                assert!(refused, "foreign evector {name}: {res:?}");
                assert_eq!((counts.native, counts.cubecl), (0, 0));
            }
            assert_eq!(ev_grid.evector_reads.get(), 3);
        });
    }
}
