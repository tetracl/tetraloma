// Design: section 18 ("Cargo features"); ADR-0087.
//! Benchmark hooks for `tetraloma-bench`. Only with the Cargo feature `bench`, which is off by
//! default and not part of the stable API; `tetraloma-bench` turns it on.
//!
//! Populated with direct timing entry points for `FunctionGather`, `DofTransform`, `FunctionEval`,
//! `FunctionEvalComplex` and `FunctionAccumulate` when benchmarks land.
