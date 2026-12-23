//! M25 acceptance, A3 (docs/plans/M25.md): `Mesh::orient` and the four submeshes on the native CPU
//! backend, whatever `TETRALOMA_TEST_DEVICE` says, without a CubeCL launch on any rank. A run on
//! one rank also covers 1–4 `ThreadComm` ranks.

use std::process::ExitCode;

use tetraloma_testing::{native_m25_mpi::check_orient_and_submeshes, run_thread_ranks};

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("native_m25_mpi", |comm| {
        check_orient_and_submeshes(comm);
        if tetraloma::CommDyn::size(comm) == 1 {
            for ranks in 1..=4 {
                run_thread_ranks(ranks, |threads| check_orient_and_submeshes(&threads));
            }
        }
    })
}
