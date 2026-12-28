// Design: section 8 (Native host SIMD CPU backend), sections 28 and 29; ADR-0092.
//! The kernels of this crate on the native CPU backend.
//!
//! The callers check their arguments and buffers before they come here, choose the ranges of cells
//! and record the strategy, as they do for the CubeCL kernels.
//!
//! A worker takes whole tiles of cells and steps through a tile one register at a time.
//! Contractions start from their first product and go on with fused `fma`, in the order of the
//! CubeCL kernels. Every register width performs the same operations per cell, so the results are
//! bitwise equal across widths, tiles, chunks and thread counts.

pub(crate) mod dofs;
pub(crate) mod eval;
pub(crate) mod eval_at;
pub(crate) mod evector;

use tetraloma_device::native_exec::NativePlan;

/// The items of one block, whole tiles: about the plan's block of `values` numbers per item, so
/// that costly items are shared out in small blocks.
fn block_items(plan: &NativePlan, values: usize, tile: usize) -> usize {
    (plan.chunk_size() / values.max(1))
        .next_multiple_of(tile)
        .max(tile)
}

/// The items of one worker job of a launch over `len` items: whole blocks of [`block_items`]. A
/// launch has at most as many jobs as threads, so a kernel allocates its scratch once per job.
fn job_items(plan: &NativePlan, len: usize, values: usize, tile: usize) -> usize {
    plan.job_size_for(len, block_items(plan, values, tile))
}

/// Runs `f(cell, rows)` once per worker job on the E-vector chunk `out`, whose rows hold `stride`
/// cells: `rows[r]` holds the job's cells of row `r`, `cell` the first of them. A job is whole
/// tiles. Only the cells `first..first + cells` are visited.
fn for_each_cell_job<T: Send>(
    plan: &NativePlan,
    out: &mut [T],
    stride: usize,
    [first, cells]: [usize; 2],
    tile: usize,
    f: impl Fn(usize, &mut [&mut [T]]) + Sync,
) {
    let rows = out.len() / stride;
    if rows == 0 || cells == 0 {
        return;
    }
    let job = job_items(plan, cells, rows, tile);
    let mut parts: Vec<_> = out
        .chunks_exact_mut(stride)
        .map(|row| row[first..first + cells].chunks_mut(job))
        .collect();
    let jobs = cells.div_ceil(job);
    let mut slices = Vec::with_capacity(jobs * rows);
    for _ in 0..jobs {
        slices.extend(parts.iter_mut().filter_map(Iterator::next));
    }
    plan.for_each_grain_mut(&mut slices, rows, |at, rows_of_job| {
        f(first + at / rows * job, rows_of_job);
    });
}
