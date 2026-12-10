//! M15 acceptance A5: N1curl tangential continuity across interior facets on randomly permuted
//! meshes (p = 1..=6; tetrahedra p = 1..=5 exercising dense transformations at p = 2..=5) on 1–4
//! ranks under MPICH and Open MPI (docs/plans/M15.md, A5).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_eval_n1curl", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_eval::check_n1curl_continuity(comm, &client);
    })
}
