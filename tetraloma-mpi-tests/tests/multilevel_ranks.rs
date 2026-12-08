//! M19 A8 acceptance: `Multilevel` assigns every global vertex of a deterministic 10,000-vertex
//! random weighted graph (8 parts, seed 0) the exact same part on 1–4 ranks under MPICH and
//! Open MPI (and 2, 4, 8, 16 ranks on two Kathleen nodes at the gate) as on a single rank.

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("multilevel_ranks", |comm| {
        tetraloma_testing::partition::multilevel_rank_invariance_check(comm);
    })
}
