//! The integration tests of tetraloma-device, one module per file (Cargo.toml, [[test]]).

mod bridge;
mod buffer_limits;
mod common;
mod determinism;
mod field_scalar;
tetraloma_testing_base::gpu_tests! { mod group_tree; }
mod launch_plan;
mod native_hooks;
mod pack;
mod policy;
mod primitives_large;
mod primitives_prop;
mod simd;
mod vector_invariance;
