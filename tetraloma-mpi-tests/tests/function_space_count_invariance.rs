//! M14 acceptance A3: `FunctionSpace::num_global_dofs()` equals the 1-rank `Serial` reference on
//! 1, 2, 3 and 4 ranks (docs/plans/M14.md, A3).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("function_space_count_invariance", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::function_space::check_count_invariance(comm, &client);
    })
}
