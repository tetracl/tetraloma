//! M14 acceptance A4: every ghost DOF's global number equals its owner's on 1–4 ranks
//! (docs/plans/M14.md, A4).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_space_ghosts", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_space::check_ghosts(comm, &client);
    })
}
