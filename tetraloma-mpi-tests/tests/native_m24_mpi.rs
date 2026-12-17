//! M24 A6. A caught worker panic must leave MPI usable on the rank thread.

use std::{process::ExitCode, thread};

use mpi::Threading;
use tetraloma::CommDyn;
use tetraloma_mpi_tests::{provided_threading, rank_thread_id};
use tetraloma_testing::native_m24_mpi;

fn main() -> ExitCode {
    let initial = thread::current().id();
    tetraloma_mpi_tests::run("native_m24_mpi", |comm| {
        assert_eq!(rank_thread_id(), initial);
        assert_eq!(provided_threading(), mpi::environment::threading_support());
        if provided_threading() < Threading::Funneled {
            native_m24_mpi::check_single_worker();
        }

        // The launcher runs this as a separate job. Peers wait at a second
        // barrier and can only be released by the rank-thread abort path.
        if std::env::args().nth(1).as_deref() == Some("--uncaught-worker-panic") {
            assert_eq!(comm.size(), 2);
            let peer = 1 - comm.rank();
            // Exercise the unwind of a live halo communicator while its
            // peer is still using the parent communicator.
            let _halo = tetraloma::Neighbourhood::new(comm, vec![peer], vec![peer]).unwrap();
            comm.barrier();
            if comm.rank() == 0 {
                native_m24_mpi::panic_on_worker();
            } else {
                comm.barrier();
            }
            return;
        }

        native_m24_mpi::check_all(comm);
        let client = tetraloma::Client::cpu().unwrap();
        for empty in [false, true] {
            native_m24_mpi::check_orientation_rejection::<f32>(comm, &client, empty);
            native_m24_mpi::check_orientation_rejection::<f64>(comm, &client, empty);
        }
        assert_eq!(thread::current().id(), initial);
    })
}
