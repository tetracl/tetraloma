//! `measure_block` (Listing B11).

use cubecl::prelude::*;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::{DeviceBuffer, KernelKind, LaunchPlan, Real, debug_assert_bindings};
use tetraloma_dims::{Dim, EmbeddedIn, TopoDim};
use tetraloma_topology::{GridError, Result};

use crate::layout::{Factor, launch_factor};
use crate::{DeviceGrid, PointSet, QuadChunk, QuadField, ScalarShape};

/// Per-cell sums Σ_q det J(q) · w_q, starting with q = 0, of the cells `c < num_cells` of one
/// tiled det J chunk (one component per point); cell c of the chunk is written to
/// `out[first + c]`. Scalar: one cell per item.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cell_sums_kernel<F: Float>(
    detj: &[F],
    weights: &[F],
    out: &mut [F],
    first: u32,
    num_cells: u32,
    items_per_unit: u32,
    #[comptime] num_points: usize,
    #[comptime] tile: usize,
) {
    let begin = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let c = begin + it;
        if c < num_cells as usize {
            let t = c / tile;
            let lane = c - t * tile;
            let base = t * num_points * tile + lane;
            let mut acc = detj[base] * weights[0];
            for q in 1..num_points {
                acc += detj[base + q * tile] * weights[q];
            }
            out[first as usize + c] = acc;
        }
    }
}

/// Values summed by one unit in each pass of [`sum`].
const BLOCK: usize = 64;

/// `out[i] = Σ_{j < BLOCK} x[i · BLOCK + j]` over the entries below `len`, starting with
/// j = 0: one pass of a fixed-order blocked sum. Scalar: one output per item.
#[cube(launch_unchecked)]
#[allow(clippy::needless_range_loop)] // kernel code indexes device slices
fn block_sum_kernel<F: Float>(
    x: &[F],
    out: &mut [F],
    len: u32,
    num_out: u32,
    items_per_unit: u32,
    #[comptime] block: usize,
) {
    let begin = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = begin + it;
        if i < num_out as usize {
            let start = i * block;
            let end = min(start + block, len as usize);
            let mut acc = x[start];
            for j in start + 1..end {
                acc += x[j];
            }
            out[i] = acc;
        }
    }
}

/// [`cell_sums_kernel`] on `out`'s native CPU client.
fn native_cell_sums<F: Real>(
    chunk: &QuadChunk<F>,
    weights: &DeviceBuffer<F>,
    out: &mut DeviceBuffer<F>,
    cells: usize,
    tile: usize,
) -> Result<()> {
    let points = weights.len();
    let plan = NativePlan::elementwise(
        out.client(),
        KernelKind::Scalar,
        cells,
        size_of::<F>(),
        1,
        1,
    )?;
    let [detj, weights, mut out] = borrow([
        Access::read(&chunk.data)?,
        Access::read(weights)?,
        Access::write(out)?,
    ])?;
    let (detj, weights) = (detj.slice::<F>(), &weights.slice::<F>()[..points]);
    let out = &mut out.slice_mut::<F>()[chunk.first_cell..][..cells];
    plan.for_each_mut(out, |start, sums| {
        for (i, sum) in sums.iter_mut().enumerate() {
            let c = start + i;
            let base = (c / tile * points) * tile + c % tile;
            let mut acc = detj[base] * weights[0];
            for (q, &w) in weights.iter().enumerate().skip(1) {
                acc += detj[base + q * tile] * w;
            }
            *sum = acc;
        }
    });
    Ok(())
}

/// [`block_sum_kernel`] on `out`'s native CPU client. The blocks are fixed, so the sum does not
/// depend on how the workers share them.
fn native_block_sums<F: Real>(x: &DeviceBuffer<F>, out: &mut DeviceBuffer<F>) -> Result<()> {
    let num_out = out.len();
    let plan = NativePlan::elementwise(
        out.client(),
        KernelKind::Scalar,
        num_out,
        size_of::<F>(),
        1,
        1,
    )?;
    let len = x.len();
    let [x, mut out] = borrow([Access::read(x)?, Access::write(out)?])?;
    let x = &x.slice::<F>()[..len];
    plan.for_each_mut(&mut out.slice_mut::<F>()[..num_out], |start, sums| {
        for (sum, block) in sums.iter_mut().zip(x[start * BLOCK..].chunks(BLOCK)) {
            let mut acc = block[0];
            for &v in &block[1..] {
                acc += v;
            }
            *sum = acc;
        }
    });
    Ok(())
}

/// The sum of the non-empty `x` by passes of fixed-order blocked sums, read back once.
/// Deterministic: no atomics and no order that depends on the launch shape.
fn sum<F: Real>(mut x: DeviceBuffer<F>) -> Result<f64> {
    let client = x.client().clone();
    while x.len() > 1 {
        let num_out = x.len().div_ceil(BLOCK);
        let mut out = DeviceBuffer::<F>::uninit(&client, num_out)?;
        if client.is_native_cpu() {
            native_block_sums(&x, &mut out)?;
            x = out;
            continue;
        }
        let plan =
            LaunchPlan::elementwise(&client, KernelKind::Scalar, num_out, size_of::<F>(), 1, 1)?;
        debug_assert_bindings(&client, 2);
        // SAFETY: outputs i < num_out read x[i · BLOCK .. min((i + 1) · BLOCK, len)], within
        // its len entries, and write out[i] < num_out, its length.
        unsafe {
            block_sum_kernel::launch_unchecked::<F>(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                plan.cube_count,
                plan.cube_dim,
                x.as_cubecl()?.arg(),
                out.as_cubecl()?.arg(),
                fit(x.len())?,
                fit(num_out)?,
                plan.items_per_unit,
                BLOCK,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
        x = out;
    }
    // The per-block read that finishes measure in f64 (design "Conventions").
    Ok(x.to_host()?[0].widen())
}

/// u32 of `x`, or `TooLarge`.
fn fit(x: usize) -> Result<u32> {
    u32::try_from(x).map_err(|_| GridError::TooLarge)
}

// Design: "Geometric factors", Listing B11; design "Conventions" (the per-block read).
/// The measure (length, area or volume) of the owned cells of block `b` of `g`, Σ_c Σ_q
/// det J(ξ_q) w_q, with the pseudo-determinant on a curve or surface.
///
/// Each cell sums over its points on the device, a fixed-order sum without atomics adds the
/// cells on the device, and one read brings the block's total to the host, where it is
/// converted to f64. The result is the same on every run. It covers this rank only: to
/// measure a mesh, sum the blocks and then over the ranks, as `Mesh::measure` does
/// ([Measure], [Measures]).
///
/// # Errors
///
/// `LengthMismatch` if `pts` is non-empty and has no weights; allocation and device errors.
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
/// use tetraloma::measure_block;
///
/// // `mesh`: the unit square in 2 × 2 quadrilaterals, on the test device; the tutorial
/// // "Building a mesh" shows how to make one.
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Quadrilateral, 2, 1).build::<f32, D2, D2>(&client)?;
/// let rule = QuadRule::for_grid(&mesh, 2)?;
/// let area = measure_block(&mesh, 0, rule.get(Cell2::Quadrilateral)?)?;
/// assert!((area - 1.0).abs() < 1e-5);
/// # Ok::<(), GridError>(())
/// ```
///
/// [Measure]: https://tetracl.github.io/tetraloma/concepts/geometric-factors.html#measure
/// [Measures]: https://tetracl.github.io/tetraloma/tutorials/geometric-data.html#measures
pub fn measure_block<F, TD, GD, G>(g: &G, b: usize, pts: &PointSet<F, TD>) -> Result<f64>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    G: DeviceGrid<F = F, TD = TD, GD = GD>,
{
    if !pts.is_empty() && pts.weights().is_empty() {
        return Err(GridError::LengthMismatch {
            expected: pts.len(),
            found: 0,
        });
    }
    let client = g.client();
    client.check_buffer(pts.weights_device())?;
    let cb = &g.cell_blocks()[b];
    client.check_buffer(&cb.flags)?;
    let gb = g.geometry_block(b);
    client.check_buffer(g.nodes())?;
    client.check_buffer(&gb.dofmap.data)?;
    let owned = cb.index_map.num_owned();
    if owned == 0 || pts.is_empty() {
        return Ok(0.0);
    }
    let detj: QuadField<F, ScalarShape> = launch_factor(g, b, pts, Factor::DetJ, None)?;
    let mut sums = DeviceBuffer::<F>::uninit(client, owned)?;
    let tile = detj.tile();
    for chunk in detj.chunks() {
        // Owned cells come first in the block, so a chunk holds owned cells up to `owned`.
        let cells = chunk.num_cells.min(owned.saturating_sub(chunk.first_cell));
        if cells == 0 {
            continue;
        }
        if client.is_native_cpu() {
            native_cell_sums(chunk, pts.weights_device(), &mut sums, cells, tile)?;
            continue;
        }
        let plan =
            LaunchPlan::elementwise(client, KernelKind::Scalar, cells, size_of::<F>(), 1, 1)?;
        debug_assert_bindings(client, 3);
        // SAFETY: cells c < cells read det J at tile·num_points·tile + q·tile + lane, within the
        // chunk's padded cells · num_points values; the weights below num_points; and write
        // sums[first_cell + c] < owned, the length of `sums`.
        unsafe {
            cell_sums_kernel::launch_unchecked::<F>(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                plan.cube_count,
                plan.cube_dim,
                chunk.data.as_cubecl()?.arg(),
                pts.weights_device().as_cubecl()?.arg(),
                sums.as_cubecl()?.arg(),
                fit(chunk.first_cell)?,
                fit(cells)?,
                plan.items_per_unit,
                pts.len(),
                tile,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }
    sum(sums)
}
