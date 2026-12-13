// Design: "Workspace layout", dependency rule 7; "Multilevel partitioning on devices", Listing G2;
// ADR-0086, ADR-0090.
//! Hidden test hooks for `tetraloma-graph` (feature `testing`).
//!
//! This module is not part of the stable API and is exempt from semantic versioning.

use tetraloma_partition::Graph;

pub use crate::coarsen::CoarseLevel;
use crate::{DeviceGraph, GraphError, Result};

/// A host read-back of a [`DeviceGraph`] together with each row's global vertex id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostGraph {
    /// Global vertex id of each row.
    pub global_ids: Vec<u32>,
    /// Single-process CSR graph read from the device.
    pub graph: Graph,
}

/// Reads a single-process [`DeviceGraph`] back to the host.
///
/// The returned `graph.adjncy` holds local row indices `0..n` (matching [`Graph::validate`]);
/// each entry `v`'s global vertex id is `global_ids[v as usize]`. Rejects any graph whose
/// [`IndexMap`](tetraloma_parallel::IndexMap) has ghosts or does not own all global vertices.
pub fn to_host_graph(g: &DeviceGraph) -> Result<HostGraph> {
    let im = g.index_map();
    if im.num_ghosts() != 0 {
        return Err(GraphError::LengthMismatch {
            expected: im.num_owned(),
            found: im.num_local(),
        });
    }
    if im.size_global() != im.num_owned() as i64 {
        return Err(GraphError::LengthMismatch {
            expected: im.num_owned(),
            found: usize::try_from(im.size_global()).unwrap_or(usize::MAX),
        });
    }
    let xadj = g.offsets().to_host()?;
    let edges = g.edges().to_host()?;
    let vwgt = g.vwgt().to_host()?;
    let global_ids = g.global_ids().to_host()?;
    let (pairs, rem) = edges.as_chunks::<2>();
    debug_assert!(rem.is_empty());
    let mut adjncy = Vec::with_capacity(pairs.len());
    let mut adjwgt = Vec::with_capacity(pairs.len());
    for &[v, w] in pairs {
        adjncy.push(v);
        adjwgt.push(w);
    }
    Ok(HostGraph {
        global_ids,
        graph: Graph {
            xadj,
            adjncy,
            vwgt: Some(vwgt),
            adjwgt: Some(adjwgt),
        },
    })
}

/// Pair-weight cap `W_c` for total vertex weight `total_weight` and `nparts` parts.
pub fn pair_weight_cap(total_weight: u64, nparts: usize) -> u32 {
    crate::coarsen::pair_weight_cap(total_weight, nparts)
}

/// Coarsens `g` by one level for `nparts` parts using `seed` and level index `level`.
pub fn coarsen_level(g: &DeviceGraph, nparts: usize, seed: u32, level: u32) -> Result<CoarseLevel> {
    crate::coarsen::coarsen_level(g, nparts, seed, level)
}

/// Coarsens `g` to a full multilevel hierarchy for `nparts` parts using `seed`.
pub fn coarsen_hierarchy(g: &DeviceGraph, nparts: usize, seed: u32) -> Result<Vec<CoarseLevel>> {
    crate::coarsen::coarsen_hierarchy(g, nparts, seed)
}

#[cfg(test)]
mod tests {
    use tetraloma_partition::Graph;
    use tetraloma_testing_base::test_client;

    use crate::DeviceGraph;
    use crate::testing::{
        HostGraph, coarsen_hierarchy, coarsen_level, pair_weight_cap, to_host_graph,
    };

    #[test]
    fn pair_weight_cap_matches_section_34_formula() {
        // n_c = max(64 * nparts, 1024), W_c = ceil(3 * W / (2 * n_c)).
        assert_eq!(pair_weight_cap(0, 1), 0);
        assert_eq!(pair_weight_cap(0, 64), 0);
        // For nparts <= 16, n_c = 1024 -> 2 * n_c = 2048.
        assert_eq!(pair_weight_cap(1, 1), 1);
        assert_eq!(pair_weight_cap(682, 8), 1); // 3 * 682 = 2046 <= 2048
        assert_eq!(pair_weight_cap(683, 8), 2); // 3 * 683 = 2049 > 2048
        assert_eq!(pair_weight_cap(2048, 16), 3);
        // For nparts = 17, n_c = 1088 -> 2 * n_c = 2176.
        assert_eq!(pair_weight_cap(725, 17), 1); // 3 * 725 = 2175 <= 2176
        assert_eq!(pair_weight_cap(726, 17), 2); // 3 * 726 = 2178 > 2176
        // Max nparts = 4096 -> n_c = 262_144, 2 * n_c = 524_288.
        assert_eq!(pair_weight_cap(i32::MAX as u64, 4096), 12_288);
        assert_eq!(pair_weight_cap(i32::MAX as u64, 8), 3_145_728);
        // Very large total_weight saturates cleanly to u32::MAX without overflow.
        assert_eq!(pair_weight_cap(u64::MAX, 1), u32::MAX);
    }

    #[test]
    fn to_host_graph_round_trips_device_graph() {
        let client = test_client();

        // Weighted simple graph with non-sorted row order.
        let weighted = Graph {
            xadj: vec![0, 2, 4, 6],
            adjncy: vec![2, 1, 2, 0, 1, 0],
            vwgt: Some(vec![4, 7, 9]),
            adjwgt: Some(vec![5, 3, 8, 3, 8, 5]),
        };
        let dg = DeviceGraph::from_graph(&client, &weighted).unwrap();
        let host = to_host_graph(&dg).unwrap();
        assert_eq!(
            host,
            HostGraph {
                global_ids: vec![0, 1, 2],
                graph: weighted,
            }
        );

        // Unweighted simple graph expands to explicit unit weights.
        let unweighted = Graph {
            xadj: vec![0, 1, 2],
            adjncy: vec![1, 0],
            vwgt: None,
            adjwgt: None,
        };
        let dg_u = DeviceGraph::from_graph(&client, &unweighted).unwrap();
        let host_u = to_host_graph(&dg_u).unwrap();
        assert_eq!(host_u.global_ids, vec![0, 1]);
        assert_eq!(host_u.graph.xadj, vec![0, 1, 2]);
        assert_eq!(host_u.graph.adjncy, vec![1, 0]);
        assert_eq!(host_u.graph.vwgt, Some(vec![1, 1]));
        assert_eq!(host_u.graph.adjwgt, Some(vec![1, 1]));
    }

    #[test]
    fn coarsen_level_and_hierarchy_match_invariants() {
        let client = test_client();
        let g = crate::coarsen::tests::weighted_grid(48, 48);
        let dg = DeviceGraph::from_graph(&client, &g).unwrap();

        let l0 = coarsen_level(&dg, 8, 5, 0).unwrap();
        let levels = coarsen_hierarchy(&dg, 8, 5).unwrap();
        assert!(levels.len() >= 2);
        assert_eq!(l0.pair_weight_cap, pair_weight_cap(dg.total_weight(), 8));
        assert_eq!(
            to_host_graph(&l0.graph).unwrap(),
            to_host_graph(&levels[0].graph).unwrap()
        );
        assert_eq!(
            l0.fine_to_coarse.to_host().unwrap(),
            levels[0].fine_to_coarse.to_host().unwrap()
        );

        let mut rng = crate::quality::tests::Rng(0x5b01);
        let (mut prev, mut prev_max_w) = (&dg, 7_u32);
        for (i, lvl) in levels.iter().enumerate() {
            (_, prev_max_w) =
                crate::coarsen::tests::assert_level_invariants(prev, prev_max_w, lvl, &mut rng);
            let n_c = lvl.graph.index_map().num_owned();
            assert!(if i + 1 < levels.len() {
                n_c > 1024
            } else {
                n_c <= 1024
            });
            prev = &lvl.graph;
        }
    }
}
