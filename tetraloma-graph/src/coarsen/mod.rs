// Design: "Multilevel partitioning on devices", Scheme, Matching, Two-hop matching & Contraction;
// ADR-0090.
//! Deterministic single-device graph coarsening kernels and hierarchy driver.

// Coarsening driver is called via `testing` (feature-gated) in M20 and `DeviceMultilevel` in M21.
#![cfg_attr(not(any(test, feature = "testing")), allow(dead_code))]

pub(crate) mod contract;
#[allow(dead_code)] // `rounds` and `mix_edge_hash` are tested directly.
pub(crate) mod matching;
pub(crate) mod two_hop;

use tetraloma_device::native_exec::{NativePlan, par_chunks_mut};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, LaunchPlan};

use crate::validate::{validate_nparts, validate_single_device};
use crate::{DeviceGraph, Result};

// Resolve once per launch shape, even when a loop reuses the plan.
enum Plan {
    Native(NativePlan),
    Cube(LaunchPlan),
}

impl Plan {
    fn scalar(client: &Client, len: usize) -> Result<Self> {
        Ok(if client.is_native_cpu() {
            Self::Native(NativePlan::elementwise(
                client,
                KernelKind::Scalar,
                len,
                4,
                1,
                1,
            )?)
        } else {
            Self::Cube(LaunchPlan::elementwise(
                client,
                KernelKind::Scalar,
                len,
                4,
                1,
                1,
            )?)
        })
    }
}

// Split every output stream at the same logical boundaries. Only the small
// list of jobs (at most one per worker) is allocated, never a copy of a stream.
fn for_each_output<const N: usize>(
    client: &Client,
    plan: &NativePlan,
    outputs: [&mut [u32]; N],
    f: impl Fn(usize, &mut [&mut [u32]; N]) + Sync,
) {
    let len = outputs[0].len();
    debug_assert!(outputs.iter().all(|o| o.len() == len));
    if len == 0 {
        return;
    }
    let grain = plan.chunk_size();
    let size = len
        .div_ceil(grain)
        .div_ceil(plan.threads())
        .saturating_mul(grain);
    let mut chunks = outputs.map(|out| out.chunks_mut(size));
    let mut jobs: Vec<_> = (0..len)
        .step_by(size)
        .map(|start| (start, chunks.each_mut().map(|c| c.next().unwrap())))
        .collect();
    par_chunks_mut(client, &mut jobs, 1, |job| {
        let (start, streams) = &mut job[0];
        f(*start, streams);
    });
}

// Both two-hop matching and contraction emit two planar keys and one
// payload. Invert the exclusive scan once per job, then walk just its inputs.
fn compact(
    client: &Client,
    plan: &NativePlan,
    scan: &[u32],
    words: &mut [u32],
    payload: &mut [u32],
    emit: impl FnMut(usize) -> [u32; 3] + Copy + Sync,
) {
    let n = payload.len();
    // Each of the two key planes is padded separately, so their combined
    // allocation has no extra tail beyond the second plane.
    debug_assert_eq!(words.len(), 2 * tetraloma_device::pad_len(n).unwrap());
    let (hi, lo) = words.split_at_mut(words.len() / 2);
    for_each_output(
        client,
        plan,
        [&mut hi[..n], &mut lo[..n], payload],
        |start, [a, b, p]| {
            // Each job has its own cursor when emitting CSR edges.
            let mut emit = emit;
            let mut i = scan.partition_point(|&x| (x as usize) < start);
            for j in 0..p.len() {
                while scan[i] == scan[i + 1] {
                    i += 1;
                }
                [a[j], b[j], p[j]] = emit(i);
                i += 1;
            }
        },
    );
}

/// Sentinel value in `partner` and `proposal` buffers indicating an unmatched vertex.
pub(crate) const UNMATCHED: u32 = u32::MAX;

/// Maximum number of coarse levels produced by [`coarsen_hierarchy`] (at most 48 levels `0..=47`).
pub(crate) const MAX_COARSE_LEVELS: usize = 47;

/// Minimum coarse-vertex target `n_c = max(64 * nparts, 1024)` (section 34).
pub(crate) const MIN_COARSE_VERTICES: usize = 1024;

/// Target coarse vertices per part in `n_c = max(64 * nparts, 1024)` (section 34).
pub(crate) const COARSE_VERTICES_PER_PART: usize = 64;

/// One coarsening level produced on the device.
pub struct CoarseLevel {
    /// The coarsened graph on the device.
    pub graph: DeviceGraph,
    /// Map from each fine owned vertex to its coarse vertex index.
    pub fine_to_coarse: DeviceBuffer<u32>,
    /// Pair-weight cap applied while matching this level.
    pub pair_weight_cap: u32,
}

/// Target coarse-vertex count `n_c = max(64 * nparts, 1024)` (section 34).
#[inline]
pub(crate) fn target_coarse_vertices(nparts: usize) -> usize {
    nparts
        .saturating_mul(COARSE_VERTICES_PER_PART)
        .max(MIN_COARSE_VERTICES)
}

/// Pair-weight cap `W_c = ceil(3 * W / (2 * n_c))` with `n_c = max(64 * nparts, 1024)` (section 34).
#[inline]
pub(crate) fn pair_weight_cap(total_weight: u64, nparts: usize) -> u32 {
    let n_c = (nparts as u128)
        .saturating_mul(COARSE_VERTICES_PER_PART as u128)
        .max(MIN_COARSE_VERTICES as u128);
    let cap = (u128::from(total_weight) * 3).div_ceil(n_c * 2);
    u32::try_from(cap).unwrap_or(u32::MAX)
}

/// Coarsens `g` by one level for `nparts` parts using `seed` and 0-based level index `level`.
pub(crate) fn coarsen_level(
    g: &DeviceGraph,
    nparts: usize,
    seed: u32,
    level: u32,
) -> Result<CoarseLevel> {
    validate_nparts(nparts)?;
    validate_single_device(g)?;
    let w_cap = pair_weight_cap(g.total_weight(), nparts);
    let matched = matching::heavy_edge_match(g, w_cap, seed, level)?;
    let (partner, _) = two_hop::two_hop_match(g, matched, w_cap)?;
    let contracted = contract::contract(g, &partner)?;
    Ok(CoarseLevel {
        graph: contracted.graph,
        fine_to_coarse: contracted.fine_to_coarse,
        pair_weight_cap: w_cap,
    })
}

/// Coarsens `g` into a multilevel hierarchy of at most [`MAX_COARSE_LEVELS`] (47) coarse levels
/// for `nparts` parts using `seed`, stopping at `n_c = max(64 * nparts, 1024)` or when a candidate
/// coarse level above `n_c` removes fewer than 10% of the vertices of the level before.
pub(crate) fn coarsen_hierarchy(
    g: &DeviceGraph,
    nparts: usize,
    seed: u32,
) -> Result<Vec<CoarseLevel>> {
    coarsen_hierarchy_to_target(g, nparts, seed, target_coarse_vertices(nparts))
}

fn coarsen_hierarchy_to_target(
    g: &DeviceGraph,
    nparts: usize,
    seed: u32,
    target_n_c: usize,
) -> Result<Vec<CoarseLevel>> {
    validate_nparts(nparts)?;
    validate_single_device(g)?;
    let w_cap = pair_weight_cap(g.total_weight(), nparts);
    let mut levels: Vec<CoarseLevel> = Vec::new();

    while levels.len() < MAX_COARSE_LEVELS {
        let cur = levels.last().map_or(g, |l| &l.graph);
        let n_fine = cur.index_map().num_owned();
        if n_fine <= target_n_c {
            break;
        }
        let level_idx = levels.len() as u32;
        let matched = matching::heavy_edge_match(cur, w_cap, seed, level_idx)?;
        let (partner, _) = two_hop::two_hop_match(cur, matched, w_cap)?;
        let leaders = contract::number_leaders(cur.client(), &partner)?;
        let n_coarse = leaders.n_coarse();

        // Discard stalled candidate levels without contracting edges (section 34, ADR-0090).
        if n_coarse > target_n_c && (n_coarse as u64) * 10 > (n_fine as u64) * 9 {
            break;
        }
        let contracted = contract::contract_with_leaders(cur, leaders)?;
        levels.push(CoarseLevel {
            graph: contracted.graph,
            fine_to_coarse: contracted.fine_to_coarse,
            pair_weight_cap: w_cap,
        });
        if n_coarse <= target_n_c {
            break;
        }
    }
    Ok(levels)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::rc::Rc;

    use proptest::prelude::*;
    use tetraloma_device::testing::{record_plans, with_vector_size};
    use tetraloma_device::{DeviceBuffer, KernelKind, VectorSizeOverride, gather};
    use tetraloma_parallel::{CommDyn, IndexMap};
    use tetraloma_partition::Graph;
    use tetraloma_testing_base::{ThreadComm, test_client};

    use super::*;
    use crate::GraphError;
    use crate::quality::tests::{Rng, undirected};
    use crate::testing::{HostGraph, to_host_graph};
    use crate::validate::MAX_PARTS;

    #[test]
    fn empty_native_outputs_do_not_dispatch() {
        let client = Client::cpu().unwrap();
        let Plan::Native(plan) = Plan::scalar(&client, 1).unwrap() else {
            unreachable!()
        };
        let (_, counts) = tetraloma_device::testing::record_backend_launches(|| {
            for_each_output(&client, &plan, [&mut [], &mut []], |_, _| {
                panic!("empty job")
            });
        });
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }

    pub(crate) fn weighted_grid(nx: u32, ny: u32) -> Graph {
        let n = (nx * ny) as usize;
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                if x + 1 < nx {
                    edges.push((u, u + 1, 1 + (u % 7)));
                }
                if y + 1 < ny {
                    edges.push((u, u + nx, 1 + ((u * 3) % 7)));
                }
            }
        }
        let vwgt = (0..n as u32).map(|u| 1 + (u % 7)).collect();
        undirected(n, &edges, Some(vwgt), true)
    }

    fn random_graph(
        n: usize,
        edge_budget: usize,
        weight_mode: u8,
        weighted_e: bool,
        topo: u8,
        rng: &mut Rng,
    ) -> Graph {
        let mut edges = Vec::new();
        let w_e = |r: &mut Rng| 1 + u32::from(weighted_e) * r.below(16) as u32;
        if n >= 2 {
            match topo % 3 {
                0 => (0..edge_budget).for_each(|_| {
                    let (u, v) = (rng.below(n as u64) as u32, rng.below(n as u64) as u32);
                    if u != v {
                        edges.push((u, v, w_e(rng)));
                    }
                }),
                1 => {
                    let hubs = (1 + rng.below(4) as usize).min(n - 1);
                    edges.extend(
                        (hubs..n).map(|u| (rng.below(hubs as u64) as u32, u as u32, w_e(rng))),
                    );
                }
                _ => {
                    let mut u = 0_usize;
                    while u < n {
                        let sz = (1 + rng.below(6) as usize).min(n - u);
                        for a in u..u + sz {
                            edges.extend((a + 1..u + sz).map(|b| (a as u32, b as u32, w_e(rng))));
                        }
                        u += sz;
                    }
                }
            }
        }
        let vwgt = match weight_mode % 4 {
            0 => None,
            1 => Some((0..n).map(|_| rng.below(20) as u32).collect()),
            m => {
                let (span, anchor) = if m == 2 { (32, 40_000) } else { (80, 20_000) };
                let mut w: Vec<u32> = (0..n).map(|_| 1 + rng.below(span) as u32).collect();
                if let Some(first) = w.first_mut() {
                    *first = anchor;
                }
                Some(w)
            }
        };
        undirected(n, &edges, vwgt, weighted_e)
    }

    pub(crate) fn assert_level_invariants(
        fine: &DeviceGraph,
        fine_max_vwgt: u32,
        coarse: &CoarseLevel,
        rng: &mut Rng,
    ) -> (HostGraph, u32) {
        let host = to_host_graph(&coarse.graph).unwrap();
        let (n_fine, n_coarse) = (fine.index_map().num_owned(), host.graph.num_vertices());
        assert_eq!(host.global_ids, (0..n_coarse as u32).collect::<Vec<_>>());
        host.graph.validate().unwrap();
        let mut row = Vec::new();
        for w in host.graph.xadj.windows(2) {
            row.clear();
            row.extend_from_slice(&host.graph.adjncy[w[0] as usize..w[1] as usize]);
            row.sort_unstable();
            assert!(!row.windows(2).any(|p| p[0] == p[1]));
        }

        let vw = host.graph.vwgt.as_ref().unwrap();
        assert_eq!(
            vw.iter().map(|&x| u64::from(x)).sum::<u64>(),
            fine.total_weight()
        );
        let max_w = vw.iter().copied().max().unwrap_or(0);
        assert!(max_w <= coarse.pair_weight_cap.max(fine_max_vwgt));

        let f2c = coarse.fine_to_coarse.to_host().unwrap();
        assert_eq!(f2c.len(), n_fine);
        assert!(f2c.iter().all(|&c| (c as usize) < n_coarse));

        for k in [2_usize, 5, 8] {
            let cp_host: Vec<u32> = (0..n_coarse).map(|_| rng.below(k as u64) as u32).collect();
            let cp = DeviceBuffer::from_host(fine.client(), &cp_host).unwrap();
            let fp = gather(&cp, &coarse.fine_to_coarse).unwrap();
            assert_eq!(
                coarse.graph.quality(&cp, k).unwrap(),
                fine.quality(&fp, k).unwrap()
            );
        }
        (host, max_w)
    }

    fn disjoint_edges(pairs: usize, isolated: usize) -> Graph {
        let edges: Vec<_> = (0..pairs as u32).map(|i| (2 * i, 2 * i + 1, 1)).collect();
        undirected(2 * pairs + isolated, &edges, None, false)
    }

    fn build_47_level_monotonic_paths() -> Graph {
        let group_verts = |k: usize, count: usize, step: usize| {
            if step <= k + 4 {
                count
                    * (0..step).fold(
                        16 + 8 * k,
                        |l, _| {
                            if l >= 16 { l - 8 } else { l.div_ceil(2) }
                        },
                    )
            } else {
                (0..step - (k + 4)).fold(count, |v, _| (v * 7).div_ceil(10).max(1))
            }
        };
        // Group `k` chains `counts[k]` strictly-increasing paths of length `16 + 8*k` at vertex 0
        // with weight-1 backbone edges so finished paths collapse instead of stalling later levels.
        // Uses the literal 47 from design §34 / ADR-0090 independently of `MAX_COARSE_LEVELS`.
        const SPEC_CAP: usize = 47;
        let mut counts = [0_usize; SPEC_CAP + 1];
        counts[SPEC_CAP] = 2;
        for _ in 0..16 {
            let mut changed = false;
            for k in (0..=SPEC_CAP).rev() {
                let sum_at = |cs: &[usize], s| -> usize {
                    cs.iter()
                        .enumerate()
                        .map(|(gk, &c)| if c == 0 { 0 } else { group_verts(gk, c, s) })
                        .sum()
                };
                while 10 * sum_at(&counts, k + 1) > 9 * sum_at(&counts, k) {
                    counts[k] += 1;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let n: usize = counts
            .iter()
            .enumerate()
            .map(|(k, &c)| c * (16 + 8 * k))
            .sum();
        let (mut edges, mut base) = (Vec::with_capacity(n), 0_u32);
        for (k, &c) in counts.iter().enumerate() {
            let l = (16 + 8 * k) as u32;
            for j in 0..c {
                if j > 0 {
                    edges.push((base - l, base, 1));
                }
                edges.extend((0..l - 1).map(|i| (base + i, base + i + 1, i + 2)));
                base += l;
            }
        }
        undirected(n, &edges, Some(vec![0; n]), true)
    }

    #[test]
    fn stopping_rules_and_limits() {
        let client = test_client();
        let upload = |g: &Graph| DeviceGraph::from_graph(&client, g).unwrap();
        let hierarchy_n = |g: &Graph, np| -> Vec<usize> {
            coarsen_hierarchy(&upload(g), np, 0)
                .unwrap()
                .iter()
                .map(|l| l.graph.index_map().num_owned())
                .collect()
        };
        let empty = upload(&undirected(0, &[], None, false));
        assert!(matches!(
            coarsen_level(&empty, 0, 0, 0),
            Err(GraphError::LengthMismatch {
                expected: 1,
                found: 0
            })
        ));
        assert!(matches!(
            coarsen_hierarchy(&empty, 0, 0),
            Err(GraphError::LengthMismatch {
                expected: 1,
                found: 0
            })
        ));
        assert!(matches!(
            coarsen_level(&empty, MAX_PARTS + 1, 0, 0),
            Err(GraphError::TooLarge)
        ));
        assert!(matches!(
            coarsen_hierarchy(&empty, MAX_PARTS + 1, 0),
            Err(GraphError::TooLarge)
        ));
        assert!(coarsen_hierarchy(&empty, 8, 0).unwrap().is_empty());

        // n <= n_c stops immediately without coarsening.
        assert!(hierarchy_n(&disjoint_edges(512, 0), 8).is_empty());
        assert!(hierarchy_n(&disjoint_edges(600, 0), 20).is_empty());

        // Stalled cliques (25 * 45 = 1125, vwgt = 10 -> W_c = 17 < 20): discarded before contraction.
        let mut clique_edges = Vec::new();
        for c in 0..25_u32 {
            let b = c * 45;
            for x in 0..45_u32 {
                clique_edges.extend((x + 1..45_u32).map(|y| (b + x, b + y, 1)));
            }
        }
        let cliques = upload(&undirected(
            25 * 45,
            &clique_edges,
            Some(vec![10; 25 * 45]),
            false,
        ));
        let (stalled_levels, plans) = record_plans(|| coarsen_hierarchy(&cliques, 8, 0).unwrap());
        assert!(stalled_levels.is_empty());
        assert!(!plans.iter().any(|(k, _)| *k == KernelKind::Gather));

        // Exact 10% boundary (1200 -> 1080 keeps; 1200 -> 1081 stalls) and reaching n_c (<10% keeps).
        assert_eq!(hierarchy_n(&disjoint_edges(120, 960), 8), vec![1080]);
        assert!(hierarchy_n(&disjoint_edges(119, 962), 8).is_empty());
        assert_eq!(hierarchy_n(&disjoint_edges(10, 1010), 8), vec![1020]);

        // 47-level cap (design §34): stops at literal 47 even when level 48 would reduce >= 10%.
        let cap_levels =
            coarsen_hierarchy_to_target(&upload(&build_47_level_monotonic_paths()), 8, 0, 1)
                .unwrap();
        assert_eq!(cap_levels.len(), 47);
        let last = &cap_levels[46].graph;
        let n_last = last.index_map().num_owned();
        assert!(n_last > 1);
        let one_more = coarsen_level(last, 8, 0, 47).unwrap();
        assert!(one_more.graph.index_map().num_owned() * 10 <= n_last * 9);

        // Nonzero `level` forwarding: on 0-1-2 with seed=2, h selects (1,2) at L0 and (0,1) at L1.
        let path3 = upload(&undirected(
            3,
            &[(0, 1, 1), (1, 2, 1)],
            Some(vec![0; 3]),
            false,
        ));
        let path3_f2c = |lvl| {
            coarsen_level(&path3, 8, 2, lvl)
                .unwrap()
                .fine_to_coarse
                .to_host()
                .unwrap()
        };
        assert_eq!((path3_f2c(0), path3_f2c(1)), (vec![0, 1, 1], vec![0, 0, 1]));
    }

    #[test]
    fn single_device_guards_reject_multi_rank_comm_even_when_one_rank_owns_all() {
        let client = test_client();
        let results = ThreadComm::run(2, |comm| {
            let rank = comm.rank();
            let owned = if rank == 0 { 3 } else { 0 };
            let im = IndexMap::new(&comm, owned).unwrap();
            let (offsets, edges, vwgt, gids, total_w, num_edges) = if rank == 0 {
                (
                    DeviceBuffer::from_host(&client, &[0_u32, 1, 2, 2]).unwrap(),
                    DeviceBuffer::from_host(&client, &[1_u32, 1, 0, 1]).unwrap(),
                    DeviceBuffer::from_host(&client, &[1_u32, 1, 1]).unwrap(),
                    DeviceBuffer::from_host(&client, &[0_u32, 1, 2]).unwrap(),
                    3_u64,
                    2_usize,
                )
            } else {
                (
                    DeviceBuffer::zeros(&client, 1).unwrap(),
                    DeviceBuffer::uninit(&client, 0).unwrap(),
                    DeviceBuffer::uninit(&client, 0).unwrap(),
                    DeviceBuffer::uninit(&client, 0).unwrap(),
                    0_u64,
                    0_usize,
                )
            };
            let dg = DeviceGraph::from_parts(
                client.clone(),
                Rc::new(comm),
                im,
                offsets,
                edges,
                vwgt,
                gids,
                total_w,
                num_edges,
            );
            let partner = DeviceBuffer::from_host(&client, &vec![UNMATCHED; owned]).unwrap();
            let matching_for_th =
                matching::HeavyEdgeMatching::from_host_for_test(&client, &vec![UNMATCHED; owned])
                    .unwrap();
            (
                to_host_graph(&dg).err(),
                coarsen_hierarchy(&dg, 2, 0).err(),
                coarsen_level(&dg, 2, 0, 0).err(),
                matching::heavy_edge_match(&dg, 10, 0, 0).err(),
                two_hop::two_hop_match(&dg, matching_for_th, 10).err(),
                contract::contract(&dg, &partner).err(),
            )
        });
        for (rank, (host_err, hier_err, lvl_err, hem_err, th_err, con_err)) in
            results.into_iter().enumerate()
        {
            for (label, err) in [
                ("to_host_graph", host_err),
                ("coarsen_hierarchy", hier_err),
                ("coarsen_level", lvl_err),
                ("heavy_edge_match", hem_err),
                ("two_hop_match", th_err),
                ("contract", con_err),
            ] {
                assert!(
                    matches!(
                        err,
                        Some(GraphError::LengthMismatch {
                            expected: 1,
                            found: 2
                        })
                    ),
                    "rank {rank} {label}: expected LengthMismatch(1, 2), got {err:?}"
                );
            }
        }
    }

    fn snap_level(l: &CoarseLevel) -> (HostGraph, Vec<u32>, u32) {
        (
            to_host_graph(&l.graph).unwrap(),
            l.fine_to_coarse.to_host().unwrap(),
            l.pair_weight_cap,
        )
    }

    #[test]
    fn vector_size_scalar_vs_widest_and_determinism() {
        let client = test_client();
        // 40x40 grid (1600) + 800-leaf star (801) = 2401 vertices exercising heavy-edge and two-hop.
        let mut grid = weighted_grid(40, 40);
        let (hub, m0) = (grid.num_vertices() as u32, grid.adjncy.len() as u32);
        let vwgt = grid.vwgt.as_mut().unwrap();
        let adjwgt = grid.adjwgt.as_mut().unwrap();
        vwgt.extend((0..=800_u32).map(|i| 1 + (i % 4)));
        for i in 1..=800_u32 {
            grid.adjncy.push(hub + i);
            adjwgt.push(1 + (i % 5));
        }
        grid.xadj.push(m0 + 800);
        for i in 1..=800_u32 {
            grid.adjncy.push(hub);
            adjwgt.push(1 + (i % 5));
            grid.xadj.push(m0 + 800 + i);
        }
        let dg = DeviceGraph::from_graph(&client, &grid).unwrap();

        let snap = |lvls: &[CoarseLevel]| -> Vec<_> { lvls.iter().map(snap_level).collect() };
        let scalar = with_vector_size(VectorSizeOverride::Scalar, || {
            snap(&coarsen_hierarchy(&dg, 8, 7).unwrap())
        });
        let widest = with_vector_size(VectorSizeOverride::Widest, || {
            snap(&coarsen_hierarchy(&dg, 8, 7).unwrap())
        });
        assert!(scalar.len() >= 2);
        assert_eq!(scalar, widest);
        assert_eq!(scalar, snap(&coarsen_hierarchy(&dg, 8, 7).unwrap()));
        let l0 = coarsen_level(&dg, 8, 7, 0).unwrap();
        let l1 = coarsen_level(&l0.graph, 8, 7, 1).unwrap();
        assert_eq!(snap(&[l0, l1]), scalar[..2]);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn coarsen_level_and_hierarchy_preserve_invariants(
            n in 0_usize..=128,
            degree in 0_usize..=6,
            weight_mode in 0_u8..4,
            weighted_e in any::<bool>(),
            topo in 0_u8..3,
            nparts in prop_oneof![1_usize..=16, 17_usize..=64, Just(MAX_PARTS)],
            target_n_c in 1_usize..=48,
            seed in any::<u32>(),
            level in 0_u32..=47,
            graph_seed in any::<u64>(),
        ) {
            let client = test_client();
            let mut rng = Rng(graph_seed);
            let g = random_graph(n, degree * n / 2, weight_mode, weighted_e, topo, &mut rng);
            let prev_max = g.vwgt.as_ref().map_or(u32::from(n > 0), |w| w.iter().copied().max().unwrap_or(0));
            let dg = DeviceGraph::from_graph(&client, &g).unwrap();

            let run = |ov| with_vector_size(ov, || coarsen_level(&dg, nparts, seed, level).unwrap());
            let c_scalar = run(VectorSizeOverride::Scalar);
            assert_eq!(c_scalar.pair_weight_cap, pair_weight_cap(dg.total_weight(), nparts));
            let (h_scalar, _) = assert_level_invariants(&dg, prev_max, &c_scalar, &mut rng);
            let expected = (h_scalar, c_scalar.fine_to_coarse.to_host().unwrap(), c_scalar.pair_weight_cap);
            assert_eq!(snap_level(&run(VectorSizeOverride::Widest)), expected);
            assert_eq!(snap_level(&run(VectorSizeOverride::Widest)), expected);

            let levels = coarsen_hierarchy_to_target(&dg, nparts, seed, target_n_c).unwrap();
            assert!(levels.len() <= 47);
            if n <= target_n_c {
                assert!(levels.is_empty());
            }
            let (mut prev, mut max_w) = (&dg, prev_max);
            for (i, lvl) in levels.iter().enumerate() {
                let n_fine = prev.index_map().num_owned();
                let n_coarse = lvl.graph.index_map().num_owned();
                assert!(n_fine > target_n_c);
                if n_coarse > target_n_c {
                    assert!(n_coarse * 10 <= n_fine * 9);
                }
                if i + 1 < levels.len() {
                    assert!(n_coarse > target_n_c);
                }
                (_, max_w) = assert_level_invariants(prev, max_w, lvl, &mut rng);
                prev = &lvl.graph;
            }
            let n_last = prev.index_map().num_owned();
            if n_last > target_n_c && levels.len() < 47 {
                let next = coarsen_level(prev, nparts, seed, levels.len() as u32).unwrap();
                let n_next = next.graph.index_map().num_owned();
                assert!(n_next > target_n_c && n_next * 10 > n_last * 9);
            }
        }
    }
}
