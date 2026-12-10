//! Acceptance tests A3–A7, A9 and A10 of M20 on M7's graphs, 10^6-vertex grids and 10^5 random
//! graphs.

use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::OnceLock;

use tetraloma::DistGraph;
use tetraloma_device::{DeviceBuffer, gather};
use tetraloma_graph::DeviceGraph;
use tetraloma_graph::testing::{HostGraph, coarsen_hierarchy, pair_weight_cap, to_host_graph};
use tetraloma_partition::Graph;
use tetraloma_testing::partition::{m7_dual_graphs, random_symmetric_dist_graph, sha256_hex};
use tetraloma_testing::test_client;

fn dist_to_host_graph(g: &DistGraph) -> Graph {
    assert_eq!(g.vtxdist.len(), 2, "dist_to_host_graph requires 1 rank");
    assert_eq!(g.vtxdist[0], 0, "vtxdist[0] must be 0");
    assert_eq!(g.vtxdist[1] as usize + 1, g.xadj.len(), "vtxdist mismatch");
    let to_u32 = |s: &[i64]| -> Vec<u32> { s.iter().map(|&v| u32::try_from(v).unwrap()).collect() };
    Graph {
        xadj: to_u32(&g.xadj),
        adjncy: to_u32(&g.adjncy),
        vwgt: g.vwgt.as_deref().map(to_u32),
        adjwgt: None,
    }
}

fn grid_5pt_graph(nx: usize, ny: usize, vwgt: Option<Vec<u32>>) -> Graph {
    grid_7pt_graph(nx, ny, 1, vwgt)
}

fn grid_7pt_graph(nx: usize, ny: usize, nz: usize, vwgt: Option<Vec<u32>>) -> Graph {
    let plane = nx.checked_mul(ny).expect("grid plane overflow");
    let n = plane.checked_mul(nz).expect("grid vertex count overflow");
    if let Some(w) = &vwgt {
        assert_eq!(w.len(), n, "vwgt length must match nx * ny * nz");
    }
    let mut xadj = Vec::with_capacity(n + 1);
    let mut adjncy = Vec::with_capacity(n * if nz == 1 { 4 } else { 6 });
    xadj.push(0_u32);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * plane + y * nx + x;
                let nbrs = [
                    (z > 0).then(|| u - plane),
                    (y > 0).then(|| u - nx),
                    (x > 0).then(|| u - 1),
                    (x + 1 < nx).then(|| u + 1),
                    (y + 1 < ny).then(|| u + nx),
                    (z + 1 < nz).then(|| u + plane),
                ];
                for v in nbrs.into_iter().flatten() {
                    adjncy.push(u32::try_from(v).expect("grid vertex id fits u32"));
                }
                xadj.push(u32::try_from(adjncy.len()).expect("grid edge count fits u32"));
            }
        }
    }
    Graph {
        xadj,
        adjncy,
        vwgt,
        adjwgt: None,
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn weights_1_16(n: usize, mut seed: u64) -> Vec<u32> {
    (0..n)
        .map(|_| (splitmix64(&mut seed) % 16) as u32 + 1)
        .collect()
}

struct LevelAudit {
    level: usize,
    total_vwgt: u64,
    max_vwgt: u32,
    max_allowed_vwgt: u32,
    validate_err: Option<String>,
    has_duplicate_edges: bool,
    cut_mismatches: Vec<(usize, u64, u64, u64)>,
}

struct GraphAudit {
    name: &'static str,
    check_a7: bool,
    level0_total_vwgt: u64,
    level_vertices: Vec<usize>,
    levels: Vec<LevelAudit>,
}

struct AuditSuite {
    graphs: Vec<GraphAudit>,
    mixed_l1_fixture: String,
}

fn weight_stats(g: &Graph) -> (u64, u32) {
    let n = g.num_vertices();
    match &g.vwgt {
        Some(ws) => (
            ws.iter().map(|&w| u64::from(w)).sum(),
            ws.iter().copied().max().unwrap_or(0),
        ),
        None => (n as u64, u32::from(n > 0)),
    }
}

fn has_duplicate_neighbours(g: &Graph) -> bool {
    let mut row = Vec::new();
    g.xadj.windows(2).any(|w| {
        row.clear();
        row.extend_from_slice(&g.adjncy[w[0] as usize..w[1] as usize]);
        row.sort_unstable();
        row.windows(2).any(|p| p[0] == p[1])
    })
}

fn format_a10_fixture(host: &HostGraph) -> String {
    let g = &host.graph;
    let (n, m) = (g.num_vertices(), g.adjncy.len());
    let total_vwgt = weight_stats(g).0;
    let total_adjwgt: u64 = g
        .adjwgt
        .as_ref()
        .map_or(m as u64, |ws| ws.iter().map(|&w| u64::from(w)).sum());
    let degs = g.xadj.windows(2).map(|w| (w[1] - w[0]) as usize);
    let (min_deg, max_deg) = if n == 0 {
        (0, 0)
    } else {
        (degs.clone().min().unwrap_or(0), degs.max().unwrap_or(0))
    };

    let mut bytes = Vec::with_capacity(40 + 4 * (host.global_ids.len() + g.xadj.len() + 2 * m + n));
    let mut push_u32s = |len: usize, vals: &mut dyn Iterator<Item = u32>| {
        bytes.extend_from_slice(&(len as u64).to_le_bytes());
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    };
    push_u32s(host.global_ids.len(), &mut host.global_ids.iter().copied());
    push_u32s(g.xadj.len(), &mut g.xadj.iter().copied());
    push_u32s(
        m,
        &mut g.adjncy.iter().map(|&v| host.global_ids[v as usize]),
    );
    push_u32s(
        n,
        &mut (0..n).map(|u| g.vwgt.as_ref().map_or(1, |ws| ws[u])),
    );
    push_u32s(
        m,
        &mut (0..m).map(|e| g.adjwgt.as_ref().map_or(1, |ws| ws[e])),
    );
    let digest = sha256_hex(&bytes);

    let mut out = format!(
        "# M20 A10 level-1 coarse graph fixture\n\
         # graph: hex/prism/pyramid n=41 (weighted)\n\
         # params: nparts=8 seed=0 level=1\n\
         # Regenerate: TETRALOMA_UPDATE_FIXTURES=1 cargo test -p tetraloma --test integration graph_coarsen::mixed_level1_matches_committed_fixture\n\
         num_vertices = {n}\nnum_edges = {m}\ntotal_vwgt = {total_vwgt}\ntotal_adjwgt = {total_adjwgt}\n\
         min_degree = {min_deg}\nmax_degree = {max_deg}\nsha256 = {digest}\n"
    );
    for (label, range) in [
        ("first_4_rows", 0..n.min(4)),
        ("last_4_rows", n.saturating_sub(4)..n),
    ] {
        let _ = writeln!(out, "{label}:");
        for u in range {
            let vw = g.vwgt.as_ref().map_or(1, |w| w[u]);
            let _ = write!(out, "  u={u} gid={} vwgt={vw} edges=[", host.global_ids[u]);
            for (j, idx) in (g.xadj[u] as usize..g.xadj[u + 1] as usize).enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                let ew = g.adjwgt.as_ref().map_or(1, |w| w[idx]);
                let _ = write!(out, "({},{ew})", host.global_ids[g.adjncy[idx] as usize]);
            }
            out.push_str("]\n");
        }
    }
    out
}

fn build_spec(idx: usize) -> (&'static str, bool, Graph) {
    let m7 = m7_dual_graphs();
    let drop_w = |g: Graph| Graph { vwgt: None, ..g };
    match idx {
        0 => (
            "m7_tet_unweighted",
            true,
            drop_w(dist_to_host_graph(&m7[0].1)),
        ),
        1 => ("m7_tet_weighted", true, dist_to_host_graph(&m7[0].1)),
        2 => (
            "m7_mixed_unweighted",
            true,
            drop_w(dist_to_host_graph(&m7[1].1)),
        ),
        3 => ("m7_mixed_weighted", true, dist_to_host_graph(&m7[1].1)),
        4 => (
            "grid_5pt_1024_unweighted",
            true,
            grid_5pt_graph(1024, 1024, None),
        ),
        5 => (
            "grid_5pt_1024_weighted",
            true,
            grid_5pt_graph(1024, 1024, Some(weights_1_16(1024 * 1024, 0x2005))),
        ),
        6 => (
            "grid_7pt_100_unweighted",
            true,
            grid_7pt_graph(100, 100, 100, None),
        ),
        7 => (
            "grid_7pt_100_weighted",
            true,
            grid_7pt_graph(100, 100, 100, Some(weights_1_16(1_000_000, 0x2007))),
        ),
        8 => (
            "random_100k_unweighted",
            false,
            dist_to_host_graph(&random_symmetric_dist_graph(100_000, 6, 0x200a, None)),
        ),
        9 => (
            "random_100k_weighted",
            false,
            Graph {
                vwgt: Some(weights_1_16(100_000, 0x200b)),
                ..dist_to_host_graph(&random_symmetric_dist_graph(100_000, 6, 0x200a, None))
            },
        ),
        _ => unreachable!(),
    }
}

fn audit_suite() -> &'static AuditSuite {
    static SUITE: OnceLock<Result<AuditSuite, String>> = OnceLock::new();
    let res = SUITE.get_or_init(|| {
        catch_unwind(AssertUnwindSafe(build_audit_suite)).map_err(|payload| {
            payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "audit_suite panicked".to_owned())
        })
    });
    match res {
        Ok(suite) => suite,
        Err(msg) => panic!("{msg}"),
    }
}

fn build_audit_suite() -> AuditSuite {
    let client = test_client();
    let mut graphs = Vec::with_capacity(10);
    let mut mixed_l1_fixture = String::new();

    for graph_idx in 0..10 {
        let (name, check_a7, g0) = build_spec(graph_idx);
        let (level0_total_vwgt, mut prev_max_vwgt) = weight_stats(&g0);
        let mut level_vertices = vec![g0.num_vertices()];
        let dg0 = DeviceGraph::from_graph(&client, &g0).unwrap();
        drop(g0);
        let coarse_levels = coarsen_hierarchy(&dg0, 8, 0).unwrap();
        let mut prev_graph: &DeviceGraph = &dg0;
        let mut levels = Vec::with_capacity(coarse_levels.len());
        let mut rng = 0x4d32_3000_u64 ^ ((graph_idx as u64 + 1) * 0x9e37_79b9);

        for (idx, coarse) in coarse_levels.iter().enumerate() {
            let level = idx + 1;
            let host = to_host_graph(&coarse.graph).unwrap();
            let coarse_n = host.graph.num_vertices();
            level_vertices.push(coarse_n);
            let (total_vwgt, max_vwgt) = weight_stats(&host.graph);
            // For nparts = 8, n_c = max(64 * 8, 1024) = 1024.
            let expected_wc = (3 * level0_total_vwgt).div_ceil(2 * 1024) as u32;
            let hook_wc = pair_weight_cap(level0_total_vwgt, 8);
            assert_eq!(hook_wc, expected_wc, "pair_weight_cap disagrees with §34");
            let max_allowed_vwgt = expected_wc.max(prev_max_vwgt);
            if name == "m7_mixed_weighted" && level == 1 {
                mixed_l1_fixture = format_a10_fixture(&host);
            }
            let validate_err = host.graph.validate().err().map(|e| e.to_string());
            let mut cut_mismatches = Vec::new();
            for trial in 0..16 {
                let k = 2 + (trial % 15);
                let cp_host: Vec<u32> = (0..coarse_n)
                    .map(|_| (splitmix64(&mut rng) % k as u64) as u32)
                    .collect();
                let cp = DeviceBuffer::from_host(&client, &cp_host).unwrap();
                let proj = gather(&cp, &coarse.fine_to_coarse).unwrap();
                let (cq, fq) = (
                    coarse.graph.quality(&cp, k).unwrap(),
                    prev_graph.quality(&proj, k).unwrap(),
                );
                let host_cut = if validate_err.is_none() {
                    host.graph.edge_cut(&cp_host).unwrap()
                } else {
                    cq.edge_cut
                };
                if cq.edge_cut != fq.edge_cut || cq.edge_cut != host_cut {
                    cut_mismatches.push((trial, cq.edge_cut, fq.edge_cut, host_cut));
                }
            }
            levels.push(LevelAudit {
                level,
                total_vwgt,
                max_vwgt,
                max_allowed_vwgt,
                validate_err,
                has_duplicate_edges: has_duplicate_neighbours(&host.graph),
                cut_mismatches,
            });
            prev_graph = &coarse.graph;
            prev_max_vwgt = max_vwgt;
        }
        graphs.push(GraphAudit {
            name,
            check_a7,
            level0_total_vwgt,
            level_vertices,
            levels,
        });
    }
    AuditSuite {
        graphs,
        mixed_l1_fixture,
    }
}

#[test]
fn host_grid_builders_and_dist_conversion() {
    let g2 = grid_5pt_graph(4, 3, Some((1..=12).collect()));
    g2.validate().unwrap();
    assert_eq!(
        (g2.num_vertices(), g2.adjncy.len()),
        (12, 2 * (3 * 3 + 4 * 2))
    );
    let g3 = grid_7pt_graph(3, 4, 2, None);
    g3.validate().unwrap();
    assert_eq!(
        (g3.num_vertices(), g3.adjncy.len()),
        (24, 2 * (2 * 4 * 2 + 3 * 3 * 2 + 3 * 4))
    );
    let dist = random_symmetric_dist_graph(16, 4, 123, Some((1..=16).collect()));
    let host = dist_to_host_graph(&dist);
    host.validate().unwrap();
    assert_eq!(
        (host.num_vertices(), host.vwgt),
        (16, Some((1..=16).collect()))
    );
}

/// M20 A3: every coarsening level conserves total vertex weight.
#[test]
#[ignore = "pending M20.T6"]
fn coarsening_conserves_total_vertex_weight() {
    for g in &audit_suite().graphs {
        assert!(!g.levels.is_empty(), "{}: no coarse levels", g.name);
        for l in &g.levels {
            assert_eq!(l.total_vwgt, g.level0_total_vwgt, "{} L{}", g.name, l.level);
        }
    }
}

/// M20 A4: edge cut of 16 random partitions of each coarse graph matches its fine projection.
#[test]
#[ignore = "pending M20.T6"]
fn coarsening_conserves_random_partition_edge_cuts() {
    for g in &audit_suite().graphs {
        assert!(!g.levels.is_empty(), "{}: no coarse levels", g.name);
        for l in &g.levels {
            assert!(
                l.cut_mismatches.is_empty(),
                "{} L{}: {:?}",
                g.name,
                l.level,
                l.cut_mismatches
            );
        }
    }
}

/// M20 A5: every coarse graph is symmetric, loopless and has no duplicate entry.
#[test]
#[ignore = "pending M20.T6"]
fn coarse_graphs_are_symmetric_simple_and_loopless() {
    for g in &audit_suite().graphs {
        assert!(!g.levels.is_empty(), "{}: no coarse levels", g.name);
        for l in &g.levels {
            assert!(
                l.validate_err.is_none(),
                "{} L{}: {:?}",
                g.name,
                l.level,
                l.validate_err
            );
            assert!(
                !l.has_duplicate_edges,
                "{} L{}: duplicate neighbours",
                g.name, l.level
            );
        }
    }
}

/// M20 A6: no coarse vertex exceeds `max(W_c, prev_max_vwgt)`.
#[test]
#[ignore = "pending M20.T6"]
fn coarse_vertex_weights_respect_cap() {
    for g in &audit_suite().graphs {
        assert!(!g.levels.is_empty(), "{}: no coarse levels", g.name);
        for l in &g.levels {
            assert!(
                l.max_vwgt <= l.max_allowed_vwgt,
                "{} L{}: {} > {}",
                g.name,
                l.level,
                l.max_vwgt,
                l.max_allowed_vwgt
            );
        }
    }
}

/// M20 A7: M7's two graphs and the two grids reduce vertices by >= 35% on each of levels 1..=5.
#[test]
#[ignore = "pending M20.T6"]
fn first_five_levels_reduce_vertices_by_at_least_35_percent() {
    for g in audit_suite().graphs.iter().filter(|g| g.check_a7) {
        assert!(
            g.level_vertices.len() >= 6,
            "{}: fewer than 5 coarse levels",
            g.name
        );
        for k in 0..5 {
            let (prev, next) = (g.level_vertices[k], g.level_vertices[k + 1]);
            assert!(
                next * 100 <= prev * 65,
                "{} L{k}->L{}: {next} > 0.65*{prev}",
                g.name,
                k + 1
            );
        }
    }
}

/// M20 A9: M7's tetrahedral graph for 2, 8 and 64 parts stops at the first level <= n_c.
#[test]
#[ignore = "pending M20.T6"]
fn coarsest_level_stops_at_target_for_2_8_64_parts() {
    let check = |nparts: usize, verts: &[usize]| {
        let target = (64 * nparts).max(1024);
        assert!(verts.len() >= 2, "nparts={nparts}: no coarse levels");
        assert!(
            verts[..verts.len() - 1].iter().all(|&n| n > target),
            "nparts={nparts}: {verts:?}"
        );
        assert!(
            *verts.last().unwrap() <= target,
            "nparts={nparts}: {verts:?}"
        );
    };
    let cached_8 = audit_suite()
        .graphs
        .iter()
        .find(|g| g.name == "m7_tet_weighted")
        .unwrap();
    check(8, &cached_8.level_vertices);
    let client = test_client();
    let tet = dist_to_host_graph(&m7_dual_graphs()[0].1);
    let n0 = tet.num_vertices();
    let dg0 = DeviceGraph::from_graph(&client, &tet).unwrap();
    drop(tet);
    for nparts in [2_usize, 64] {
        let levels = coarsen_hierarchy(&dg0, nparts, 0).unwrap();
        let verts: Vec<usize> = std::iter::once(n0)
            .chain(levels.iter().map(|l| l.graph.index_map().num_owned()))
            .collect();
        drop(levels);
        check(nparts, &verts);
    }
}

/// M20 A10: level 1 of M7's mixed graph (8 parts, seed 0) matches the committed fixture.
#[test]
#[ignore = "pending M20.T6"]
fn mixed_level1_matches_committed_fixture() {
    let actual = &audit_suite().mixed_l1_fixture;
    assert!(!actual.is_empty(), "mixed level-1 fixture not recorded");
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/m20_mixed_l1_8parts_seed0.txt");
    if std::env::var_os("TETRALOMA_UPDATE_FIXTURES").is_some_and(|v| v == "1") {
        std::fs::create_dir_all(fixture.parent().unwrap()).unwrap();
        std::fs::write(&fixture, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&fixture)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture.display()));
    assert_eq!(actual, &expected, "M20 A10 fixture mismatch");
}
