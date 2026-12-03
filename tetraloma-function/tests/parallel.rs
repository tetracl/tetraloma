//! M14 multi-rank acceptance test mirrors on `ThreadComm` (1–4 ranks) for A2–A4, A9 and A13.
//!
//! The matching `harness = false` MPI targets live in `tetraloma-mpi-tests` (registered in
//! M14.T4b and M14.T6) and call the same check functions in `tetraloma_testing::function_space`.

use cubecl::prelude::Client;
use tetraloma_testing::{ThreadComm, function_space, test_client};

const RANKS: [usize; 4] = [1, 2, 3, 4];

fn run_ranks(check: impl Fn(&ThreadComm, &Client) + Sync) {
    for n in RANKS {
        ThreadComm::run(n, |comm| {
            let client = test_client();
            check(&comm, &client);
        });
    }
}

/// M14 A2: global DOF numbers form a bijection onto `[0, N)` on 1–4 ranks.
#[test]
#[ignore = "pending M14.T4b"]
fn bijection() {
    run_ranks(function_space::check_bijection);
}

/// M14 A3: `N` is the same on 1, 2, 3 and 4 ranks.
#[test]
#[ignore = "pending M14.T4b"]
fn count_invariance() {
    run_ranks(function_space::check_count_invariance);
}

/// M14 A4: every ghost DOF's global number equals its owner's on 1–4 ranks.
#[test]
#[ignore = "pending M14.T4b"]
fn ghosts() {
    run_ranks(function_space::check_ghosts);
}

/// M14 A9: every owned DOF has exactly one writer slot on its owning rank, on 1–4 ranks.
#[test]
#[ignore = "pending M14.T4b"]
fn writers() {
    run_ranks(function_space::check_writers);
}

/// M14 A13: the halo exchange of a complex function equals the exchanges of its real and
/// imaginary parts bitwise.
#[test]
#[ignore = "pending M14.T6"]
fn complex_halo() {
    run_ranks(function_space::check_complex_halo);
}
