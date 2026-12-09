//! M15 acceptance A6: Raviart–Thomas normal continuity on 2D/3D meshes and oriented in-plane
//! conormal continuity on randomly permuted 3D surface meshes (p = 1..=6) on 1–4 ranks under
//! MPICH and Open MPI (docs/plans/M15.md, A6).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_eval_rt", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_eval::check_rt_continuity(comm, &client);
    })
}
