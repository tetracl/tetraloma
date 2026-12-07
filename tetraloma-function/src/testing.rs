// Design: section 18 ("Cargo features"), section 29 ("Degree policy"); ADR-0071, ADR-0087.
//! Test hooks of the function degree policy. Only with the Cargo feature `testing`, which is off
//! by default and not part of the stable API; `tetraloma-testing` turns it on for every workspace
//! test.

pub use crate::policy::FunctionStrategyFamily;
pub use tetraloma_geometry::policy::{Strategy, StrategyOverride};

/// Runs `f` with the strategy of `family` overridden by `s` for launches inside `f` on this
/// thread.
///
/// Not part of the stable API.
pub fn with_strategy<R>(
    _family: FunctionStrategyFamily,
    _s: StrategyOverride,
    _f: impl FnOnce() -> R,
) -> R {
    unimplemented!("pending M15.T1a")
}

/// Runs `f` and returns, with its result, the `(family, strategy)` of every function-kernel
/// launch inside `f` on this thread, in order.
///
/// Not part of the stable API.
pub fn record_strategies<R>(
    _f: impl FnOnce() -> R,
) -> (R, Vec<(FunctionStrategyFamily, Strategy)>) {
    unimplemented!("pending M15.T1a")
}
