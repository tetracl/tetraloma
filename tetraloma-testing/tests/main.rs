//! The integration tests of tetraloma-testing, one module per file (Cargo.toml, [[test]]).

mod backend;
tetraloma_testing::gpu_tests! {
    mod elementwise_add;
}
mod reference;
