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

/// The items of one worker job of a launch over `len` items: whole [`NativePlan::block_items`]. A
/// launch has at most as many jobs as threads, so a kernel allocates its scratch once per job.
fn job_items(plan: &NativePlan, len: usize, values: usize, tile: usize) -> usize {
    plan.job_size_for(len, plan.block_items(values, tile))
}
