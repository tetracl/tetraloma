//! M19 acceptance tests on `tetraloma-partition`: A6 (committed 32x32x32 7-point grid fixture),
//! A9 (section 33 error contract), and A10 (`nparts = 1` returns all zeros).

use std::path::PathBuf;

use tetraloma_comm::{CommDyn, Serial};
use tetraloma_comm_testing::ThreadComm;
use tetraloma_partition::{DistGraph, Graph, Multilevel, PartitionError, Partitioner};

fn graph(xadj: &[u32], adjncy: &[u32]) -> Graph {
    Graph {
        xadj: xadj.to_vec(),
        adjncy: adjncy.to_vec(),
        vwgt: None,
        adjwgt: None,
    }
}

/// 7-point 3D grid `Graph` of 32 x 32 x 32 = 32,768 vertices, vertex index
/// `x + 32 * (y + 32 * z)`, neighbours in ascending vertex-index order, unit weights.
fn grid32_graph() -> Graph {
    const N: u32 = 32;
    let mut xadj = Vec::with_capacity((N * N * N) as usize + 1);
    let mut adjncy = Vec::with_capacity((N * N * N) as usize * 6);
    xadj.push(0);
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let u = x + N * (y + N * z);
                for (cond, nb) in [
                    (z > 0, u.wrapping_sub(N * N)),
                    (y > 0, u.wrapping_sub(N)),
                    (x > 0, u.wrapping_sub(1)),
                    (x + 1 < N, u + 1),
                    (y + 1 < N, u + N),
                    (z + 1 < N, u + N * N),
                ] {
                    if cond {
                        adjncy.push(nb);
                    }
                }
                xadj.push(adjncy.len() as u32);
            }
        }
    }
    Graph {
        xadj,
        adjncy,
        vwgt: None,
        adjwgt: None,
    }
}

fn to_dist(g: &Graph) -> DistGraph {
    DistGraph {
        vtxdist: vec![0, g.xadj.len().saturating_sub(1) as i64],
        xadj: g.xadj.iter().map(|&x| i64::from(x)).collect(),
        adjncy: g.adjncy.iter().map(|&x| i64::from(x)).collect(),
        vwgt: g
            .vwgt
            .as_ref()
            .map(|w| w.iter().map(|&x| i64::from(x)).collect()),
    }
}

fn split_dist(g: &DistGraph, rank: usize, nranks: usize) -> DistGraph {
    let n = g.xadj.len() - 1;
    let vtxdist: Vec<i64> = (0..=nranks).map(|r| (r * n / nranks) as i64).collect();
    let (begin, end) = (vtxdist[rank] as usize, vtxdist[rank + 1] as usize);
    let (lo, hi) = (g.xadj[begin], g.xadj[end]);
    DistGraph {
        vtxdist,
        xadj: g.xadj[begin..=end].iter().map(|&x| x - lo).collect(),
        adjncy: g.adjncy[lo as usize..hi as usize].to_vec(),
        vwgt: g.vwgt.as_ref().map(|w| w[begin..end].to_vec()),
    }
}

/// A6: 32 x 32 x 32 7-point grid into 8 parts with seed 0 matches the committed fixture.
#[test]
fn grid32_matches_committed_fixture() {
    let g = grid32_graph();
    let parts = Multilevel::default()
        .seed(0)
        .partition_graph(&g, 8)
        .unwrap();
    assert_eq!(parts.len(), 32_768);
    assert!(parts.iter().all(|&p| p < 8));

    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/grid32_8parts_seed0.txt");
    if std::env::var_os("TETRALOMA_UPDATE_FIXTURES").is_some_and(|v| v == "1") {
        let cut = g.edge_cut(&parts).unwrap();
        let max_w = g
            .part_weights(&parts, 8)
            .unwrap()
            .into_iter()
            .max()
            .unwrap_or(0);
        let imb = max_w as f64 * 8.0 / 32_768.0 - 1.0;
        let hash = parts
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
        let mut out = format!(
            "# 7-point 3D grid 32x32x32 (32768 vertices, unit weights), nparts=8, seed=0\n\
             # Regenerate: TETRALOMA_UPDATE_FIXTURES=1 cargo test -p tetraloma-partition --test multilevel grid32_matches_committed_fixture\n\
             # edge_cut={cut} imbalance={imb:.6} fnv1a={hash:016x}\n"
        );
        for chunk in parts.chunks(64) {
            out.extend(chunk.iter().map(|&p| char::from(b'0' + p as u8)));
            out.push('\n');
        }
        std::fs::create_dir_all(fixture.parent().unwrap()).unwrap();
        std::fs::write(&fixture, out).unwrap();
        return;
    }

    let text = std::fs::read_to_string(&fixture)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture.display()));
    let expected: Vec<u32> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .flat_map(|l| {
            l.bytes().map(|b| {
                assert!((b'0'..=b'7').contains(&b), "invalid digit in fixture");
                u32::from(b - b'0')
            })
        })
        .collect();
    assert_eq!(expected.len(), 32_768, "fixture length mismatch");
    assert_eq!(
        parts, expected,
        "grid32 partition differs from committed fixture"
    );
}

/// A9: invalid graphs return the section 33 errors from `Multilevel` (`name: "multilevel"`) and
/// `Graph::validate` (`name: "graph"`), including at `nparts == 1`.
#[test]
fn invalid_graphs_return_section_33_errors() {
    let ml = Multilevel::default();
    let check_all = |label: &str, g: &Graph, ok: &dyn Fn(&PartitionError, &'static str) -> bool| {
        let dg = to_dist(g);
        for np in [2, 1] {
            let e = ml.partition_graph(g, np).unwrap_err();
            assert!(ok(&e, "multilevel"), "{label} partition_graph({np}): {e:?}");
            let e = ml.partition(&Serial, &dg, np).unwrap_err();
            assert!(ok(&e, "multilevel"), "{label} partition({np}): {e:?}");
        }
        assert!(ok(&g.validate().unwrap_err(), "graph"), "{label} validate");
    };
    let check_g = |label: &str, g: &Graph, ok: &dyn Fn(&PartitionError, &'static str) -> bool| {
        for np in [2, 1] {
            let e = ml.partition_graph(g, np).unwrap_err();
            assert!(ok(&e, "multilevel"), "{label} partition_graph({np}): {e:?}");
        }
        assert!(ok(&g.validate().unwrap_err(), "graph"), "{label} validate");
    };

    check_all(
        "self-loop",
        &graph(&[0, 1, 1], &[0]),
        &|e, n| matches!(e, PartitionError::PartitionerFailed { name, code: -2 } if *name == n),
    );
    for (lbl, g) in [
        ("missing reverse edge", graph(&[0, 1, 1], &[1])),
        (
            "asymmetric parallel multiplicity",
            graph(&[0, 2, 3], &[1, 1, 0]),
        ),
    ] {
        check_all(
            lbl,
            &g,
            &|e, n| matches!(e, PartitionError::PartitionerFailed { name, code: -3 } if *name == n),
        );
    }
    check_all(
        "neighbour out of range",
        &graph(&[0, 1, 1], &[2]),
        &|e, _| matches!(e, PartitionError::IndexOutOfRange { index: 2, len: 2 }),
    );
    let wrong_vwgt = Graph {
        vwgt: Some(vec![1]),
        ..graph(&[0, 1, 2], &[1, 0])
    };
    for (lbl, g) in [
        ("empty xadj", graph(&[], &[])),
        ("non-zero xadj[0]", graph(&[1, 1], &[0])),
        ("decreasing xadj", graph(&[0, 2, 1], &[1])),
        ("xadj[n] != adjncy.len()", graph(&[0, 1, 2], &[1])),
        ("wrong vwgt len", wrong_vwgt),
    ] {
        check_all(lbl, &g, &|e, _| {
            matches!(e, PartitionError::LengthMismatch { .. })
        });
    }

    let base = graph(&[0, 1, 2], &[1, 0]);
    check_g(
        "unequal reverse edge weight",
        &Graph {
            adjwgt: Some(vec![1, 2]),
            ..base.clone()
        },
        &|e, n| matches!(e, PartitionError::PartitionerFailed { name, code: -3 } if *name == n),
    );
    check_g(
        "wrong adjwgt len",
        &Graph {
            adjwgt: Some(vec![1]),
            ..base.clone()
        },
        &|e, _| matches!(e, PartitionError::LengthMismatch { .. }),
    );
    check_g(
        "zero adjwgt entry",
        &Graph {
            adjwgt: Some(vec![0, 0]),
            ..base.clone()
        },
        &|e, _| matches!(e, PartitionError::TooLarge),
    );

    let base_dist = to_dist(&base);
    assert!(matches!(
        ml.partition_graph(&base, 0),
        Err(PartitionError::LengthMismatch {
            expected: 1,
            found: 0
        })
    ));
    assert!(matches!(
        ml.partition(&Serial, &base_dist, 0),
        Err(PartitionError::LengthMismatch {
            expected: 1,
            found: 0
        })
    ));
    let neg_vwgt = DistGraph {
        vwgt: Some(vec![-1, 1]),
        ..base_dist
    };
    for np in [2, 1] {
        assert!(matches!(
            ml.partition(&Serial, &neg_vwgt, np),
            Err(PartitionError::TooLarge)
        ));
    }
}

/// A10: `nparts = 1` returns all zeros on empty, connected, disconnected, weighted and unweighted
/// graphs, via `partition_graph`, `Partitioner::partition(&Serial, ..)` and 1–4 `ThreadComm` ranks.
#[test]
fn single_part_returns_all_zeros() {
    let ml = Multilevel::default().seed(0);
    let graphs = [
        ("empty", graph(&[0], &[])),
        (
            "connected unweighted",
            graph(&[0, 1, 3, 5, 7, 9, 10], &[1, 0, 2, 1, 3, 2, 4, 3, 5, 4]),
        ),
        (
            "connected weighted",
            Graph {
                vwgt: Some(vec![2, 5, 1, 9]),
                adjwgt: Some(vec![3, 3, 7, 7, 2, 2]),
                ..graph(&[0, 1, 3, 5, 6], &[1, 0, 2, 1, 3, 2])
            },
        ),
        (
            "disconnected unweighted",
            graph(
                &[0, 2, 4, 6, 8, 10, 12, 12, 12],
                &[1, 2, 0, 2, 0, 1, 4, 5, 3, 5, 3, 4],
            ),
        ),
        (
            "disconnected weighted",
            Graph {
                vwgt: Some(vec![10, 20, 30, 40, 50]),
                ..graph(&[0, 1, 2, 3, 4, 4], &[1, 0, 3, 2])
            },
        ),
    ];

    for (label, g) in &graphs {
        let n = g.xadj.len() - 1;
        assert_eq!(ml.partition_graph(g, 1).unwrap(), vec![0_u32; n], "{label}");
        let dg = to_dist(g);
        assert_eq!(
            ml.partition(&Serial, &dg, 1).unwrap(),
            vec![0_i32; n],
            "{label}"
        );
        for nranks in 1..=4 {
            ThreadComm::run(nranks, |comm| {
                let local = split_dist(&dg, comm.rank(), comm.size());
                let parts = ml.partition(&comm, &local, 1).unwrap();
                assert_eq!(
                    parts,
                    vec![0_i32; local.xadj.len() - 1],
                    "{label}, {nranks} ranks"
                );
            });
        }
    }
}

/// Standalone host-only `ThreadComm` test of `Multilevel` on a distributed ring graph across
/// 1–4 ranks (without CubeCL or any mesh crate, matching `block_threads.rs`), checking rank
/// invariance against `&Serial` and collective error agreement across ranks.
#[test]
fn multilevel_partitions_ring_and_agrees_on_errors_across_thread_ranks() {
    let ring = |total: usize| {
        let mut xadj = vec![0_u32];
        let mut adjncy = Vec::with_capacity(2 * total);
        for v in 0..total {
            let prev = ((v + total - 1) % total) as u32;
            let next = ((v + 1) % total) as u32;
            adjncy.push(prev.min(next));
            adjncy.push(prev.max(next));
            xadj.push(adjncy.len() as u32);
        }
        to_dist(&graph(&xadj, &adjncy))
    };

    let ml = Multilevel::default().seed(0);
    for total in [16_usize, 25] {
        let serial_g = ring(total);
        for nparts in 1..=4 {
            let expected = ml.partition(&Serial, &serial_g, nparts).unwrap();
            assert!(expected.iter().all(|&p| (0..nparts as i32).contains(&p)));
            let mut counts = vec![0_usize; nparts];
            for &p in &expected {
                counts[p as usize] += 1;
            }
            let max_c = *counts.iter().max().unwrap();
            assert!(
                max_c * nparts * 100 <= 115 * total,
                "total={total}, nparts={nparts}: imbalanced counts {counts:?}"
            );
            for nranks in 1..=4 {
                let per_rank = ThreadComm::run(nranks, |comm| {
                    let local = split_dist(&serial_g, comm.rank(), comm.size());
                    let parts = ml.partition(&comm, &local, nparts).unwrap();
                    let begin = local.vtxdist[comm.rank()] as usize;
                    let end = local.vtxdist[comm.rank() + 1] as usize;
                    assert_eq!(parts.len(), end - begin);
                    parts
                });
                let gathered: Vec<i32> = per_rank.into_iter().flatten().collect();
                assert_eq!(
                    gathered, expected,
                    "total={total}, nparts={nparts}, nranks={nranks}"
                );
            }
        }
    }

    let serial_g = ring(12);
    for nranks in 2..=4 {
        ThreadComm::run(nranks, |comm| {
            let mut local = split_dist(&serial_g, comm.rank(), comm.size());
            if comm.rank() == 1 {
                local.xadj.pop();
            }
            let err = ml.partition(&comm, &local, nranks).unwrap_err();
            if comm.rank() == 1 {
                assert!(
                    matches!(err, PartitionError::LengthMismatch { .. }),
                    "rank 1: unexpected {err:?}"
                );
            } else {
                assert!(
                    matches!(err, PartitionError::RemoteFailure { rank: 1 }),
                    "rank {}: unexpected {err:?}",
                    comm.rank()
                );
            }
        });
    }
}
