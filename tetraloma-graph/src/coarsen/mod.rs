// Design: "Multilevel partitioning on devices", Matching & Scheme; ADR-0090.
//! Deterministic single-device graph coarsening kernels and helpers.

#[allow(dead_code)] // Wired into `coarsen_level` and `coarsen_hierarchy` in M20.T5b.
pub(crate) mod matching;

/// Sentinel value in `partner` and `proposal` buffers indicating an unmatched vertex.
pub(crate) const UNMATCHED: u32 = u32::MAX;

/// Coarsest-level vertex target `n_c = max(64 * nparts, 1024)` (section 34).
#[allow(dead_code)] // Also used by `coarsen_hierarchy` in M20.T5b.
#[inline]
pub(crate) fn coarsen_target(nparts: usize) -> usize {
    nparts.saturating_mul(64).max(1024)
}

/// Pair-weight cap `W_c = ceil(3 * W / (2 * n_c))` with `n_c = max(64 * nparts, 1024)` (section 34).
#[allow(dead_code)] // Used by `testing::pair_weight_cap` (feature-gated) and M20.T5b.
#[inline]
pub(crate) fn pair_weight_cap(total_weight: u64, nparts: usize) -> u32 {
    let n_c = (nparts as u128).saturating_mul(64).max(1024);
    let cap = (u128::from(total_weight) * 3).div_ceil(n_c * 2);
    u32::try_from(cap).unwrap_or(u32::MAX)
}
