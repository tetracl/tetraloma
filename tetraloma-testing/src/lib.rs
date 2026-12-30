// Design: "Cargo features", "Dependency rules"; ADR-0059, ADR-0060, ADR-0074.
//! Test support for tetraloma: the test device chosen by `TETRALOMA_TEST_DEVICE`, test meshes,
//! tolerance helpers, a threaded communicator, the Python oracles and the rank-count guard of the
//! MPI runs ([`check_world_size`]).
//!
//! This crate lives in the repository and is not published. It re-exports `tetraloma-testing-base`
//! (and `tetraloma-comm-testing`) alongside the mesh generators and oracles for tests above the
//! foundation. A program of your own opens its device through `tetraloma::Device` and builds its
//! meshes with the mesh builder or a file reader, as the [user book] shows from [A first program]
//! on. The API examples name the test mesh each hidden line makes, so you can follow them without
//! this crate.
//!
//! The variable `TETRALOMA_TEST_DEVICE` (for example `cpu`, `metal-native`, `vulkan` or `cuda`)
//! picks the device of the tests; [Compute devices] describes the same choice for programs. The crate's
//! features forward `tetraloma-testing-base`'s and CubeCL's runtime features; besides
//! `tetraloma-testing-base` and this crate, only tetraloma-bench and tetraloma-examples enable
//! them. tetraloma-device's feature `gpu-aware-cuda` is empty and reserved.
//!
//! [user book]: https://tetracl.github.io/tetraloma/
//! [A first program]: https://tetracl.github.io/tetraloma/getting-started/first-program.html
//! [Compute devices]: https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time

pub mod facet_rule;
pub mod function_eval;
pub mod function_space;
pub mod io_parallel;
mod meshes;
pub mod native_m24_mpi;
pub mod native_m25_mpi;
pub mod native_m26_mpi;
pub mod oracle;
pub mod parallel;
pub mod partition;
pub mod reference;

pub use facet_rule::with_permuted_vertices;
pub use meshes::{
    BoxMeshKind, HostBlock, HostChunk, HostChunkBlock, HostMesh, HostTags, ball, book, box_counts,
    circle, cube_box, hemisphere, hex_prism_pyramid_box, interval_box, mixed_box, mixed_surface,
    mobius_strip, sphere, square_box, triangle_strip, y_junction,
};
pub use tetraloma_testing_base::{
    EXPECT_RANKS_VAR, ISOLATED_TEST_CHILD_VAR, IsolatedRunError, TEST_DEVICE_VAR, TOL_F32, TOL_F64,
    ThreadComm, bitwise_device, check_world_size, check_world_size_against, comm_checks,
    cpu_client, cubecl_test_device, each_scalar, gpu_properties, gpu_tests, mismatched_clients,
    primitive_checks, run_isolated_thread_ranks, run_thread_ranks, scatter_checks, selected_gpu,
    supports, taint_buffer, test_client, test_client_at, try_run_isolated_case,
};
gpu_tests! {
    pub use tetraloma_testing_base::cubecl_reference_client;
}
