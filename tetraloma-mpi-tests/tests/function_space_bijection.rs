//! M14 acceptance A2: global DOF numbers form a bijection onto `[0, N)` on 1–4 ranks under
//! MPICH and Open MPI (docs/plans/M14.md, A2).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_space_bijection", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_space::check_bijection(comm, &client);
    })
}
