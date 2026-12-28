//! M26 acceptance, A1 (docs/plans/M26.md): function spaces, the halo exchange, evaluation and
//! integration on the native CPU backend, whatever `TETRALOMA_TEST_DEVICE` says, without a CubeCL
//! launch on any rank. A run on one rank also covers 1–4 `ThreadComm` ranks.

use std::process::ExitCode;

use tetraloma_testing::{native_m26_mpi::check_functions, run_thread_ranks};

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("native_m26_mpi", |comm| {
        check_functions(comm);
        if tetraloma::CommDyn::size(comm) == 1 {
            for ranks in 1..=4 {
                run_thread_ranks(ranks, |threads| check_functions(&threads));
            }
        }
    })
}
