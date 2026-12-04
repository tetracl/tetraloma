//! M14 acceptance A13: the halo exchange of a complex function equals the exchanges of its real
//! and imaginary parts bitwise on 1–4 ranks (docs/plans/M14.md, A13).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_complex_halo", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_space::check_complex_halo(comm, &client);
    })
}
