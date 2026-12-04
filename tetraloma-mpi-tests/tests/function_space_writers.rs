//! M14 acceptance A9: every owned DOF has exactly one writer slot on its owning rank, on 1–4
//! ranks (docs/plans/M14.md, A9).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_space_writers", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_space::check_writers(comm, &client);
    })
}
