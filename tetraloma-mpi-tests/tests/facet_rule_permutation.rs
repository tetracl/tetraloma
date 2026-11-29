//! M13 acceptance A6: interior-facet point matching with `FacetQuadRule::new` and
//! `rule_permutation` on meshes with randomly permuted vertex orderings (docs/plans/M13.md, A6).

use std::process::ExitCode;

fn main() -> ExitCode {
    tetraloma_mpi_tests::run("facet_rule_permutation", |comm| {
        let client = tetraloma_testing::test_client();
        tetraloma_testing::facet_rule::check(comm, &client);
    })
}
