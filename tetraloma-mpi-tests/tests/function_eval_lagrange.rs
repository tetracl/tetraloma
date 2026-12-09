//! M15 acceptance A4: Lagrange value continuity across interior facets on randomly permuted
//! meshes (p = 1..=6, pyramids and `mixed_box` p = 1..=3) on 1–4 ranks under MPICH and Open MPI
//! (docs/plans/M15.md, A4).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_eval_lagrange", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_eval::check_lagrange_continuity(comm, &client);
    })
}
