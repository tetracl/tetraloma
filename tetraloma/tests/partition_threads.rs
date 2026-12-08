//! `Block` on `ThreadComm` with 1–7 ranks (docs/plans/M6.md, T8): balanced parts for any
//! distribution of the vertices, fewer vertices than ranks included, and agreed errors.
//!
//! M7 (docs/plans/M7.md): the vertex weights of the pipeline's dual graph (`weights`), the
//! rank-0 partitioners `Metis` and `Scotch` on 1–4 ranks (features `metis`, `scotch`), and the
//! distributed partitioners' error without an MPI communicator (features `ptscotch`,
//! `parmetis`).

use tetraloma::{
    Block, Comm, CommDyn, CommExt, D1, D2, D3, DistGraph, PartitionError, Partitioner,
};
use tetraloma_testing::partition::host_dual_graph;
use tetraloma_testing::{HostMesh, ThreadComm};

/// A graph without edges with `counts[r]` vertices on rank r.
fn graph(rank: usize, counts: &[i64]) -> DistGraph {
    let vtxdist: Vec<i64> = std::iter::once(0)
        .chain(counts.iter().scan(0, |at, &c| {
            *at += c;
            Some(*at)
        }))
        .collect();
    DistGraph {
        vtxdist,
        xadj: vec![0; counts[rank] as usize + 1],
        adjncy: vec![],
        vwgt: None,
    }
}

#[test]
fn parts_are_balanced_within_one() {
    for p in 1..=7_usize {
        // Fewer vertices than ranks, everything on one rank, and uneven chunks.
        let layouts: Vec<Vec<i64>> = vec![
            (0..p as i64)
                .map(|r| i64::from(r == 0) * (p as i64 - 1))
                .collect(),
            (0..p as i64)
                .map(|r| if r == p as i64 - 1 { 50 } else { 0 })
                .collect(),
            (0..p as i64).map(|r| 3 * r + 1).collect(),
            (0..p as i64).map(|r| (r * 7) % 5).collect(),
        ];
        for counts in &layouts {
            ThreadComm::run(p, |comm| {
                let r = comm.rank();
                let g = graph(r, counts);
                let dest = Block.partition(&comm, &g, p).unwrap();
                let total = *g.vtxdist.last().unwrap();
                let first = g.vtxdist[r];
                for (k, &d) in dest.iter().enumerate() {
                    let i = first + k as i64;
                    assert_eq!(i64::from(d), i * p as i64 / total);
                }
                let sizes: Vec<i64> = (0..p)
                    .map(|part| {
                        comm.sum(dest.iter().filter(|&&d| d as usize == part).count() as i64)
                    })
                    .collect();
                assert_eq!(sizes.iter().sum::<i64>(), total);
                let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
                assert!(hi - lo <= 1, "p = {p}, counts {counts:?}: sizes {sizes:?}");
            });
        }
    }
}

#[test]
fn errors_are_agreed() {
    ThreadComm::run(3, |comm| {
        let mut g = graph(comm.rank(), &[2, 2, 2]);
        if comm.rank() == 1 {
            g.xadj.pop();
        }
        match Block.partition(&comm, &g, 3) {
            Err(PartitionError::LengthMismatch {
                expected: 3,
                found: 2,
            }) if comm.rank() == 1 => {}
            Err(PartitionError::RemoteFailure { rank: 1 }) if comm.rank() != 1 => {}
            other => panic!("rank {}: {other:?}", comm.rank()),
        }
    });
}

/// The pipeline's dual graph of the even chunks of `h` (stages 1–2).
fn pipeline_graph<C: Comm>(comm: C, h: &HostMesh) -> DistGraph {
    let client = tetraloma_testing::test_client();
    let chunk = h.chunk(comm.rank(), comm.size());
    let tdim = tetraloma_refcell::tdim(h.blocks[0].cell);
    let graph = match (tdim, h.gdim) {
        (1, 1) => chunk
            .builder::<f32, D1, D1>(&client)
            .and_then(|b| b.dual_graph_on(comm)),
        (2, 2) => chunk
            .builder::<f32, D2, D2>(&client)
            .and_then(|b| b.dual_graph_on(comm)),
        (2, 3) => chunk
            .builder::<f32, D2, D3>(&client)
            .and_then(|b| b.dual_graph_on(comm)),
        (3, 3) => chunk
            .builder::<f32, D3, D3>(&client)
            .and_then(|b| b.dual_graph_on(comm)),
        dims => panic!("no mesh of (tdim, gdim) = {dims:?}"),
    };
    graph.expect("dual graph")
}

/// The pipeline's graph carries the Lagrange node count of every cell as its weight
/// (ADR-0029, item 2) and otherwise equals the serial facet graph, on 1–4 ranks, for every mesh
/// family at p = 1 and 2.
#[test]
fn weights() {
    use tetraloma_testing::parallel::FAMILIES;

    let mut hosts: Vec<(String, HostMesh)> = Vec::new();
    for p in 1..=2 {
        for family in FAMILIES {
            hosts.push((format!("{family:?} p={p}"), family.host(p)));
        }
        hosts.push((
            format!("hex/prism/pyramid p={p}"),
            tetraloma_testing::hex_prism_pyramid_box(3, p),
        ));
    }
    for (name, h) in &hosts {
        let want = host_dual_graph(h);
        for size in 1..=4 {
            ThreadComm::run(size, |comm| {
                let r = comm.rank();
                let g = pipeline_graph(comm, h);
                assert_eq!(g.vtxdist, chunk_vtxdist(h.num_cells(), size), "{name}");
                let (begin, end) = (g.vtxdist[r] as usize, g.vtxdist[r + 1] as usize);
                let w = g.vwgt.as_ref().expect("weights");
                assert_eq!(
                    w[..],
                    want.vwgt.as_ref().unwrap()[begin..end],
                    "{name}, rank {r} of {size}"
                );
                for (i, u) in (begin..end).enumerate() {
                    let got = &g.adjncy[g.xadj[i] as usize..g.xadj[i + 1] as usize];
                    let exp = &want.adjncy[want.xadj[u] as usize..want.xadj[u + 1] as usize];
                    assert_eq!(got, exp, "{name}, rank {r} of {size}, vertex {u}");
                }
            });
        }
    }
}

/// `dual_graph_on` returns the graph that `build_on` gives the partitioner, on 2–4 ranks.
#[test]
fn dual_graph_on_equals_the_partitioner_input() {
    use std::sync::{Arc, Mutex};

    /// `Block`, keeping the graph it receives.
    struct Recording(Arc<Mutex<Option<DistGraph>>>);
    impl Partitioner for Recording {
        fn name(&self) -> &str {
            "recording"
        }
        fn partition(
            &self,
            comm: &dyn CommDyn,
            g: &DistGraph,
            nparts: usize,
        ) -> Result<Vec<i32>, PartitionError> {
            *self.0.lock().unwrap() = Some(g.clone());
            Block.partition(comm, g, nparts)
        }
    }

    let hosts = [
        ("mixed", tetraloma_testing::mixed_box(2, 1)),
        (
            "hex/prism/pyramid p=2",
            tetraloma_testing::hex_prism_pyramid_box(2, 2),
        ),
    ];
    for (name, h) in &hosts {
        for size in 2..=4 {
            ThreadComm::run(size, |comm| {
                let client = tetraloma_testing::test_client();
                let seen = Arc::new(Mutex::new(None));
                let chunk = h.chunk(comm.rank(), size);
                chunk
                    .builder::<f32, D3, D3>(&client)
                    .unwrap()
                    .partitioner(Recording(seen.clone()))
                    .build_on(comm.clone())
                    .expect("mesh");
                let want = pipeline_graph(comm, h);
                assert_eq!(
                    seen.lock().unwrap().as_ref(),
                    Some(&want),
                    "{name} on {size} ranks"
                );
            });
        }
    }
}

/// `vtxdist` of `n` cells in even chunks over `size` ranks (`HostMesh::chunk`).
fn chunk_vtxdist(n: usize, size: usize) -> Vec<i64> {
    (0..=size).map(|r| (r * n / size) as i64).collect()
}

/// Rank `rank`'s share of the one-rank graph `g` when rank r holds `counts[r]` vertices.
#[cfg(any(
    feature = "metis",
    feature = "scotch",
    feature = "ptscotch",
    feature = "parmetis"
))]
fn split(g: &DistGraph, counts: &[usize], rank: usize) -> DistGraph {
    let mut vtxdist = vec![0_i64];
    for &c in counts {
        vtxdist.push(vtxdist.last().unwrap() + c as i64);
    }
    let (begin, end) = (vtxdist[rank] as usize, vtxdist[rank + 1] as usize);
    let (lo, hi) = (g.xadj[begin], g.xadj[end]);
    DistGraph {
        vtxdist,
        xadj: g.xadj[begin..=end].iter().map(|x| x - lo).collect(),
        adjncy: g.adjncy[lo as usize..hi as usize].to_vec(),
        vwgt: g.vwgt.as_ref().map(|w| w[begin..end].to_vec()),
    }
}

/// The rank-0 partitioners on ThreadComm: destinations in range, weighted imbalance ≤ 5%, the
/// cut within twice the slab bound (ADR-0029, item 11; ADR-0030), and the same seed giving the
/// same parts with another seed's call in between, for even, uneven and empty-rank layouts on
/// 1–4 ranks.
#[cfg(any(feature = "metis", feature = "scotch"))]
mod rank0 {
    use super::*;
    use tetraloma_testing::partition::{
        BoxKind, PartitionMesh, edge_cut, slab_cut_bound, weighted_imbalance,
    };

    /// The vertex counts per rank: even, uneven, and everything on the last rank.
    fn layouts(n: usize, size: usize) -> Vec<Vec<usize>> {
        let even = (0..size)
            .map(|r| (r + 1) * n / size - r * n / size)
            .collect();
        let total: usize = (1..=size).map(|r| 3 * r - 2).sum();
        let mut uneven: Vec<usize> = (0..size).map(|r| (3 * r + 1) * n / total).collect();
        uneven[0] += n - uneven.iter().sum::<usize>();
        let last = (0..size)
            .map(|r| if r + 1 == size { n } else { 0 })
            .collect();
        vec![even, uneven, last]
    }

    pub(super) fn check<P: Partitioner + Sync>(
        name: &str,
        make: impl Fn(u32) -> P + Sync,
        mesh: PartitionMesh,
        p: u32,
    ) {
        let h = mesh.host(p);
        let g = host_dual_graph(&h);
        let n = h.num_cells();
        for size in 1..=4 {
            for counts in layouts(n, size) {
                let at = format!(
                    "{name} on {} p={p}, {size} ranks, counts {counts:?}",
                    mesh.name
                );
                ThreadComm::run(size, |comm| {
                    let r = comm.rank();
                    let local = split(&g, &counts, r);
                    let dest = make(7).partition(&comm, &local, size).expect(&at);
                    assert_eq!(dest.len(), counts[r], "{at}");
                    assert!(dest.iter().all(|&d| (0..size as i32).contains(&d)), "{at}");
                    let imbalance = weighted_imbalance(&comm, &local, &dest, size).unwrap();
                    assert!(imbalance <= 0.05, "{at}: weighted imbalance {imbalance}");
                    let cut = edge_cut(&comm, &local, &dest).unwrap();
                    let bound = slab_cut_bound(&mesh, size);
                    assert!(
                        cut <= 2 * bound,
                        "{at}: cut {cut} above twice the slab bound {bound}"
                    );
                    let other = make(8).partition(&comm, &local, size).expect(&at);
                    assert_eq!(other.len(), counts[r], "{at}");
                    let again = make(7).partition(&comm, &local, size).expect(&at);
                    assert_eq!(again, dest, "{at}: seed 7 twice gives different parts");
                });
            }
        }
    }

    pub(super) const TETS: PartitionMesh = PartitionMesh {
        name: "tetrahedra n=12",
        kind: BoxKind::Tetrahedra,
        n: 12,
    };
    pub(super) const MIXED: PartitionMesh = PartitionMesh {
        name: "hex/prism/pyramid n=12",
        kind: BoxKind::HexPrismPyramid,
        n: 12,
    };
}

#[cfg(feature = "metis")]
#[test]
fn metis_on_tetrahedra() {
    rank0::check(
        "metis",
        |s| tetraloma::Metis::default().seed(s),
        rank0::TETS,
        1,
    );
}

#[cfg(feature = "metis")]
#[test]
fn metis_on_hex_prism_pyramid() {
    rank0::check(
        "metis",
        |s| tetraloma::Metis::default().seed(s),
        rank0::MIXED,
        2,
    );
}

#[cfg(feature = "scotch")]
#[test]
fn scotch_on_tetrahedra() {
    rank0::check(
        "scotch",
        |s| tetraloma::Scotch::default().seed(s),
        rank0::TETS,
        1,
    );
}

#[cfg(feature = "scotch")]
#[test]
fn scotch_on_hex_prism_pyramid() {
    rank0::check(
        "scotch",
        |s| tetraloma::Scotch::default().seed(s),
        rank0::MIXED,
        2,
    );
}

/// Without an MPI handle on more than one rank, the distributed partitioners fail on every
/// rank (ADR-0029, item 6).
#[cfg(any(feature = "ptscotch", feature = "parmetis"))]
#[test]
fn distributed_partitioners_need_mpi() {
    let partitioners: Vec<(&str, Box<dyn Partitioner + Sync>)> = vec![
        #[cfg(feature = "ptscotch")]
        ("ptscotch", Box::new(tetraloma::PtScotch::default())),
        #[cfg(feature = "parmetis")]
        ("parmetis", Box::new(tetraloma::ParMetis::default())),
    ];
    let h = tetraloma_testing::cube_box(tetraloma::Cell3::Hexahedron, 2, 1);
    let g = host_dual_graph(&h);
    for (name, partitioner) in &partitioners {
        let out = ThreadComm::run(2, |comm| {
            partitioner.partition(&comm, &split(&g, &[4, 4], comm.rank()), 2)
        });
        for r in out {
            assert!(
                matches!(r, Err(PartitionError::NeedsMpiCommunicator(n)) if n == *name),
                "{name}: {r:?}"
            );
        }
    }
}

/// Cached M7 dual graphs and seed-0 `Multilevel` partitions shared by M19 acceptance tests
/// A1, A2 and A5.
struct M7MultilevelEntry {
    name: &'static str,
    graph: DistGraph,
    seed0_parts: [Vec<i32>; 3],
}

const M7_NPARTS: [usize; 3] = [4, 8, 64];

fn m7_multilevel_cache() -> &'static [M7MultilevelEntry; 2] {
    static CACHE: std::sync::OnceLock<[M7MultilevelEntry; 2]> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        tetraloma_testing::partition::acceptance_meshes().map(|mesh| {
            let graph = host_dual_graph(&mesh.host(1));
            let n = graph.xadj.len() - 1;
            let seed0_parts = M7_NPARTS.map(|nparts| {
                let parts = tetraloma::Multilevel::default()
                    .seed(0)
                    .partition(&tetraloma::Serial, &graph, nparts)
                    .unwrap_or_else(|e| {
                        panic!("Multilevel seed 0 on {} ({nparts} parts): {e}", mesh.name)
                    });
                assert_eq!(parts.len(), n, "{} ({nparts} parts): part count", mesh.name);
                assert!(
                    parts.iter().all(|&p| (0..nparts as i32).contains(&p)),
                    "{} ({nparts} parts): part out of 0..{nparts}",
                    mesh.name
                );
                parts
            });
            M7MultilevelEntry {
                name: mesh.name,
                graph,
                seed0_parts,
            }
        })
    })
}

/// M19 A1: weighted imbalance <= 5% on M7's two graphs at 4, 8 and 64 parts.
#[test]
fn multilevel_imbalance_on_m7_graphs() {
    for entry in m7_multilevel_cache() {
        for (nparts, parts) in M7_NPARTS.into_iter().zip(&entry.seed0_parts) {
            let imb = tetraloma_testing::partition::weighted_imbalance(
                &tetraloma::Serial,
                &entry.graph,
                parts,
                nparts,
            )
            .unwrap();
            assert!(
                imb <= 0.05,
                "{} ({nparts} parts): weighted imbalance {imb:.6} > 0.05",
                entry.name
            );
        }
    }
}

/// M19 A2: edge cut <= 1.25 * Scotch (seed 0) on M7's two graphs at 4, 8 and 64 parts.
#[cfg(feature = "scotch")]
#[test]
fn multilevel_edge_cut_within_1_25_of_scotch() {
    use tetraloma_testing::partition::edge_cut;

    for entry in m7_multilevel_cache() {
        for (nparts, ml_parts) in M7_NPARTS.into_iter().zip(&entry.seed0_parts) {
            let scotch_parts = tetraloma::Scotch::default()
                .seed(0)
                .partition(&tetraloma::Serial, &entry.graph, nparts)
                .unwrap();
            let cut_ml = edge_cut(&tetraloma::Serial, &entry.graph, ml_parts).unwrap();
            let cut_sc = edge_cut(&tetraloma::Serial, &entry.graph, &scotch_parts).unwrap();
            let ratio = cut_ml as f64 / cut_sc as f64;
            eprintln!(
                "M19 A2 {} ({nparts} parts): multilevel={cut_ml}, scotch={cut_sc}, ratio={ratio:.4}",
                entry.name
            );
            assert!(
                i128::from(cut_ml) * 100 <= 125 * i128::from(cut_sc),
                "{} ({nparts} parts): multilevel cut {cut_ml} > 1.25 * scotch cut {cut_sc} ({ratio:.4}x)",
                entry.name
            );
        }
    }
}

/// M19 A3: random 100,000-vertex `DistGraph` instances with unscaled `i64` weight sum > 2^31 - 1
/// achieve weighted imbalance <= 5% at 8 parts.
#[test]
fn multilevel_large_weight_dist_graphs_within_5_percent() {
    for (label, g) in tetraloma_testing::partition::large_weight_dist_graphs() {
        let parts = tetraloma::Multilevel::default()
            .seed(0)
            .partition(&tetraloma::Serial, &g, 8)
            .unwrap();
        let (max_w, total_w) =
            tetraloma_testing::partition::unscaled_weighted_imbalance_u128(&g, &parts, 8);
        assert!(
            total_w > i32::MAX as u128,
            "{label}: total weight <= 2^31 - 1"
        );
        assert!(
            max_w * 8 * 100 <= 105 * total_w,
            "{label}: weighted imbalance {:.6} > 0.05",
            max_w as f64 * 8.0 / total_w as f64 - 1.0
        );
    }
}

/// M19 A4: 64 disconnected 16 x 16 grids at 8 parts achieve imbalance <= 5% via both
/// `partition_graph` and `Partitioner::partition`.
#[test]
fn multilevel_disconnected_grids_within_5_percent() {
    let dist = tetraloma_testing::partition::disconnected_grids_64x16x16();
    let host = tetraloma_partition::Graph {
        xadj: dist.xadj.iter().map(|&x| x as u32).collect(),
        adjncy: dist.adjncy.iter().map(|&x| x as u32).collect(),
        vwgt: None,
        adjwgt: None,
    };
    let ml = tetraloma::Multilevel::default().seed(0);
    let parts_graph = ml.partition_graph(&host, 8).unwrap();
    let parts_graph_i32: Vec<i32> = parts_graph.iter().map(|&p| p as i32).collect();
    let (max_g, total_g) =
        tetraloma_testing::partition::unscaled_weighted_imbalance_u128(&dist, &parts_graph_i32, 8);
    assert!(
        max_g * 8 * 100 <= 105 * total_g,
        "partition_graph imbalance {:.6} > 0.05",
        max_g as f64 * 8.0 / total_g as f64 - 1.0
    );

    let parts_dist = ml.partition(&tetraloma::Serial, &dist, 8).unwrap();
    let (max_d, total_d) =
        tetraloma_testing::partition::unscaled_weighted_imbalance_u128(&dist, &parts_dist, 8);
    assert!(
        max_d * 8 * 100 <= 105 * total_d,
        "Partitioner::partition imbalance {:.6} > 0.05",
        max_d as f64 * 8.0 / total_d as f64 - 1.0
    );
}

/// M19 A5: `Multilevel` returns bitwise identical partitions across two seed-0 runs with an
/// intervening seed-1 call, on M7's graphs, A3's large-weight graphs and A4's disconnected grids.
#[test]
fn multilevel_seed_reproducibility() {
    let s0 = tetraloma::Multilevel::default().seed(0);
    let s1 = tetraloma::Multilevel::default().seed(1);
    for entry in m7_multilevel_cache() {
        for (nparts, first) in M7_NPARTS.into_iter().zip(&entry.seed0_parts) {
            let other = s1
                .partition(&tetraloma::Serial, &entry.graph, nparts)
                .unwrap();
            assert_eq!(other.len(), first.len());
            let again = s0
                .partition(&tetraloma::Serial, &entry.graph, nparts)
                .unwrap();
            assert_eq!(
                &again, first,
                "{} ({nparts} parts) seed 0 differs",
                entry.name
            );
        }
    }
    for (label, g) in tetraloma_testing::partition::large_weight_dist_graphs() {
        let n = g.xadj.len() - 1;
        let first = s0.partition(&tetraloma::Serial, &g, 8).unwrap();
        assert_eq!(first.len(), n, "{label} seed 0 len");
        let other = s1.partition(&tetraloma::Serial, &g, 8).unwrap();
        assert_eq!(other.len(), n, "{label} seed 1 len");
        let again = s0.partition(&tetraloma::Serial, &g, 8).unwrap();
        assert_eq!(again, first, "{label} seed 0 differs");
    }
    let grids = tetraloma_testing::partition::disconnected_grids_64x16x16();
    let n = grids.xadj.len() - 1;
    let first = s0.partition(&tetraloma::Serial, &grids, 8).unwrap();
    assert_eq!(first.len(), n, "disconnected grids seed 0 len");
    let other = s1.partition(&tetraloma::Serial, &grids, 8).unwrap();
    assert_eq!(other.len(), n, "disconnected grids seed 1 len");
    let again = s0.partition(&tetraloma::Serial, &grids, 8).unwrap();
    assert_eq!(again, first, "disconnected grids seed 0 differs");
}

/// M19 A7: rank invariance of `Multilevel` on 1–4 ranks of `ThreadComm`.
#[test]
fn multilevel_thread_comm_rank_invariance() {
    for nranks in 1..=4 {
        ThreadComm::run(nranks, |comm| {
            tetraloma_testing::partition::multilevel_rank_invariance_check(&comm);
        });
    }
}

/// M19 T4: `MeshBuilder::build_on` with `Multilevel` on 1–4 ranks of `ThreadComm` reproduces the
/// serial mesh's global entity counts (cells, vertices, edges, faces) and volume.
#[test]
fn multilevel_build_on_matches_serial_entity_counts() {
    use tetraloma::DeviceGrid;

    fn counts<C: Comm>(mesh: &tetraloma::VolumeMesh<f32, C>) -> [i64; 4] {
        [
            mesh.cell_blocks()
                .iter()
                .map(|b| b.index_map.size_global())
                .sum(),
            mesh.vertex_index_map().size_global(),
            mesh.entity_blocks(1)
                .unwrap()
                .iter()
                .map(|b| b.index_map.size_global())
                .sum(),
            mesh.entity_blocks(2)
                .unwrap()
                .iter()
                .map(|b| b.index_map.size_global())
                .sum(),
        ]
    }

    let h = tetraloma_testing::hex_prism_pyramid_box(3, 1);
    let serial_client = tetraloma_testing::test_client();
    let mut serial_mesh = h.build::<f32, D3, D3>(&serial_client).unwrap();
    serial_mesh.create_entities(1).unwrap();
    serial_mesh.create_entities(2).unwrap();
    let serial_counts = counts(&serial_mesh);
    let serial_measure = serial_mesh.measure(2).unwrap();

    for nranks in 1..=4 {
        ThreadComm::run(nranks, |comm| {
            let rank = comm.rank();
            let client = tetraloma_testing::test_client();
            let chunk = h.chunk(rank, comm.size());
            let mut mesh = chunk
                .builder::<f32, D3, D3>(&client)
                .unwrap()
                .partitioner(tetraloma::Multilevel::default().seed(0))
                .ghosts(tetraloma::GhostMode::SharedFacet)
                .build_on(comm)
                .unwrap();
            mesh.create_entities(1).unwrap();
            mesh.create_entities(2).unwrap();

            assert_eq!(
                counts(&mesh),
                serial_counts,
                "entity counts on {nranks} ranks"
            );
            if nranks >= 2 {
                let owned_cells: usize = mesh
                    .cell_blocks()
                    .iter()
                    .map(|b| b.index_map.num_owned())
                    .sum();
                assert!(owned_cells > 0, "rank {rank} owns no cells");
            }
            let measure = mesh.measure(2).unwrap();
            assert!(
                (measure - serial_measure).abs() < 1e-5,
                "measure on {nranks} ranks: {measure} vs {serial_measure}"
            );
        });
    }
}
