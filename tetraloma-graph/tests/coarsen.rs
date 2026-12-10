//! Acceptance tests A8 and A11 of M20 (`tetraloma-graph` standalone, free of mesh crates).

use tetraloma_device::testing::record_plans;
use tetraloma_device::{DeviceBuffer, KernelKind};
use tetraloma_graph::DeviceGraph;
use tetraloma_graph::testing::{coarsen_hierarchy, coarsen_level};
use tetraloma_partition::Graph;
use tetraloma_testing_base::test_client;

fn star_graph(leaves: usize) -> Graph {
    let mut xadj = Vec::with_capacity(leaves + 2);
    let mut adjncy = Vec::with_capacity(2 * leaves);
    xadj.push(0_u32);
    adjncy.extend(1..=leaves as u32);
    xadj.push(leaves as u32);
    for i in 0..leaves as u32 {
        adjncy.push(0);
        xadj.push(leaves as u32 + i + 1);
    }
    Graph {
        xadj,
        adjncy,
        vwgt: None,
        adjwgt: None,
    }
}

fn grid_2d(nx: usize, ny: usize) -> Graph {
    let mut xadj = Vec::with_capacity(nx * ny + 1);
    let mut adjncy = Vec::with_capacity(4 * nx * ny);
    xadj.push(0_u32);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let nbrs = [
                (y > 0).then(|| u - nx),
                (x > 0).then(|| u - 1),
                (x + 1 < nx).then(|| u + 1),
                (y + 1 < ny).then(|| u + nx),
            ];
            adjncy.extend(nbrs.into_iter().flatten().map(|v| v as u32));
            xadj.push(adjncy.len() as u32);
        }
    }
    Graph {
        xadj,
        adjncy,
        vwgt: None,
        adjwgt: None,
    }
}

/// M20 A8: star graph with 10^5 leaves and 8 parts reduces to at most 0.55x vertices at level 1.
#[test]
#[ignore = "pending M20.T5b"]
fn star_100k_level1_reduction() {
    let client = test_client();
    let dg = DeviceGraph::from_graph(&client, &star_graph(100_000)).unwrap();
    let level1 = coarsen_level(&dg, 8, 0, 0).unwrap();
    let (n0, n1) = (
        dg.index_map().num_owned(),
        level1.graph.index_map().num_owned(),
    );
    assert_eq!(n0, 100_001);
    assert!(n1 * 100 <= n0 * 55, "star level-1 count {n1} > 0.55 * {n0}");
}

/// M20 A11: every launch plan recorded by `tetraloma-graph` is `KernelKind::Scalar` or a
/// section 7 primitive.
#[test]
#[ignore = "pending M20.T5b"]
fn recorded_launch_plans_are_scalar_or_primitives() {
    let client = test_client();
    let grid = grid_2d(64, 64);
    // 2048 leaves -> W = 2049, n_c = 1024, W_c = ceil(3 * 2049 / 2048) = 4 >= 2 so two-hop pairs.
    let star = star_graph(2048);
    let parts_host: Vec<u32> = (0..grid.num_vertices() as u32).map(|v| v % 4).collect();
    let parts = DeviceBuffer::from_host(&client, &parts_host).unwrap();

    let (star_two_hop_ok, plans) = record_plans(|| {
        let dg_grid = DeviceGraph::from_graph(&client, &grid).unwrap();
        let _ = dg_grid.quality(&parts, 4).unwrap();
        let _ = coarsen_level(&dg_grid, 8, 0, 0).unwrap();
        let _ = coarsen_hierarchy(&dg_grid, 2, 0).unwrap();
        let dg_star = DeviceGraph::from_graph(&client, &star).unwrap();
        let star_l1 = coarsen_level(&dg_star, 8, 0, 0).unwrap();
        // Heavy-edge alone leaves 2048 of 2049 vertices; two-hop reduces to 1025 (<= 0.55x).
        star_l1.graph.index_map().num_owned() * 100 <= dg_star.index_map().num_owned() * 55
    });

    assert!(
        star_two_hop_ok,
        "two-hop matching on star did not reduce vertices to <= 0.55x"
    );

    assert!(plans.iter().any(|(k, _)| *k == KernelKind::Scalar));
    for (kind, _) in &plans {
        assert!(
            matches!(
                kind,
                KernelKind::Scalar
                    | KernelKind::Fill
                    | KernelKind::Copy
                    | KernelKind::Reduce
                    | KernelKind::ScanTile
                    | KernelKind::SortDigits
                    | KernelKind::Gather
                    | KernelKind::Pack
            ),
            "unexpected KernelKind recorded by tetraloma-graph: {kind:?}"
        );
    }
}
