//! M15 multi-rank facet-continuity acceptance test mirrors on `ThreadComm` (1–4 ranks) for A4–A6.
//!
//! The matching `harness = false` MPI targets (`function_eval_lagrange`, `function_eval_n1curl`
//! and `function_eval_rt`) live in `tetraloma-mpi-tests` (registered in M15.T3) and call the same
//! check functions in `tetraloma_testing::function_eval`.

use cubecl::prelude::Client;
use tetraloma_testing::{ThreadComm, function_eval, test_client};

const RANKS: [usize; 4] = [1, 2, 3, 4];

fn run_ranks(check: impl Fn(&ThreadComm, &Client) + Sync) {
    for n in RANKS {
        ThreadComm::run(n, |comm| {
            let client = test_client();
            check(&comm, &client);
        });
    }
}

/// M15 A4: Lagrange value continuity across interior facets on randomly permuted meshes (1–4 ranks).
#[test]
#[ignore = "pending M15.T3"]
fn lagrange_continuity() {
    run_ranks(function_eval::check_lagrange_continuity);
}

/// M15 A5: N1curl tangential continuity across interior facets on randomly permuted meshes,
/// including tetrahedral dense transformations at p = 2–5 (1–4 ranks).
#[test]
#[ignore = "pending M15.T3"]
fn n1curl_continuity() {
    run_ranks(function_eval::check_n1curl_continuity);
}

/// M15 A6: RT normal continuity on 2D/3D meshes and oriented in-plane conormal continuity on
/// randomly permuted 3D surface meshes (1–4 ranks).
#[test]
#[ignore = "pending M15.T3"]
fn rt_continuity() {
    run_ranks(function_eval::check_rt_continuity);
}
