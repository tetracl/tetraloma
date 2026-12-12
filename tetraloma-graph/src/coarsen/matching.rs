// Design: "Multilevel partitioning on devices", Matching; ADR-0090.
//! Deterministic 8-round heavy-edge matching kernels.

use cubecl::prelude::*;
use tetraloma_device::{
    DeviceBuffer, KernelKind, LaunchPlan, ReduceOp, debug_assert_bindings, fill, reduce,
};

use super::UNMATCHED;
use crate::{DeviceGraph, GraphError, Result};

/// Maximum number of heavy-edge matching rounds per coarsening level (section 34).
pub(crate) const MAX_MATCHING_ROUNDS: u32 = 8;

/// Result of single-device heavy-edge matching.
pub(crate) struct HeavyEdgeMatching {
    /// Local partner index for each vertex, or [`UNMATCHED`] (`u32::MAX`).
    pub(crate) partner: DeviceBuffer<u32>,
    /// Number of owned vertices matched across the executed rounds.
    pub(crate) matched: usize,
    /// Number of heavy-edge rounds executed (`0..=MAX_MATCHING_ROUNDS`).
    pub(crate) rounds: u32,
}

#[inline]
fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Pure 32-bit `lowbias32` edge hash `h(u_min, u_max, seed, level, round)` of section 34
/// (ADR-0090), identical on host and device.
#[inline]
pub(crate) fn mix_edge_hash(u_min: u32, u_max: u32, seed: u32, level: u32, round: u32) -> u32 {
    let mut s = lowbias32(u_min ^ 0x9e37_79b9);
    s = lowbias32(s ^ u_max);
    s = lowbias32(s ^ seed);
    s = lowbias32(s ^ level);
    lowbias32(s ^ round)
}

#[cube]
fn lowbias32_device(mut x: u32) -> u32 {
    x ^= x >> 16u32;
    x *= 0x7feb_352du32;
    x ^= x >> 15u32;
    x *= 0x846c_a68bu32;
    x ^= x >> 16u32;
    x
}

#[cube]
fn mix_edge_hash_device(u_min: u32, u_max: u32, seed: u32, level: u32, round: u32) -> u32 {
    let mut s = lowbias32_device(u_min ^ 0x9e37_79b9u32);
    s = lowbias32_device(s ^ u_max);
    s = lowbias32_device(s ^ seed);
    s = lowbias32_device(s ^ level);
    lowbias32_device(s ^ round)
}

/// Selects for each unmatched owned vertex `u` the unmatched neighbour `v` with
/// `vwgt[u] + vwgt[v] <= w_cap` maximising `(edge_weight, h, min(gid_u, gid_v), max(gid_u, gid_v))`,
/// writing `proposal[u] = v` or [`UNMATCHED`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn propose_kernel(
    offsets: &[u32],
    edges: &[u32],
    vwgt: &[u32],
    partner: &[u32],
    global_ids: &[u32],
    proposal: &mut [u32],
    num_owned: u32,
    last_edge: u32,
    last_local: u32,
    items_per_unit: u32,
    w_cap: u32,
    seed: u32,
    level: u32,
    round: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes and predicated loop-exit passes (Mesa lavapipe 25.2.8
        // AVX-512 JIT) to in-bounds indices (`num_owned > 0`, `num_edges > 0`).
        let u_safe = if active { u } else { 0usize };
        let wu = vwgt[u_safe];
        let gid_u = global_ids[u_safe];
        let eligible = active && partner[u_safe] == UNMATCHED && wu <= w_cap;
        let rem_cap = if wu <= w_cap { w_cap - wu } else { 0u32 };

        let mut e = if eligible { offsets[u_safe] } else { 0u32 };
        let end = if eligible { offsets[u_safe + 1] } else { 0u32 };
        let mut best_v = 0xffff_ffffu32;
        let mut best_w = 0u32;
        let mut best_h = 0u32;
        let mut best_min = 0u32;
        let mut best_max = 0u32;

        while e < end {
            let in_row = e < end;
            let idx = (min(e, last_edge) as usize) * 2;
            let v = edges[idx];
            let w = edges[idx + 1];
            let v_safe = min(v, last_local) as usize;
            let pv = partner[v_safe];
            let wv = vwgt[v_safe];
            let gid_v = global_ids[v_safe];

            if in_row && pv == UNMATCHED && wv <= rem_cap {
                let u_min = min(gid_u, gid_v);
                let u_max = max(gid_u, gid_v);
                let h = mix_edge_hash_device(u_min, u_max, seed, level, round);
                let better = best_v == UNMATCHED
                    || w > best_w
                    || (w == best_w
                        && (h > best_h
                            || (h == best_h
                                && (u_min > best_min || (u_min == best_min && u_max > best_max)))));
                if better {
                    best_v = v;
                    best_w = w;
                    best_h = h;
                    best_min = u_min;
                    best_max = u_max;
                }
            }
            e += 1u32;
        }
        if active {
            proposal[u] = best_v;
        }
    }
}

/// Commits mutual proposals: if `u` is unmatched, `v = proposal[u] != UNMATCHED`, and
/// `proposal[v] == u`, sets `partner[u] = v` and `matched_flag[u] = 1` (otherwise `0`).
#[cube(launch_unchecked)]
fn commit_matches_kernel(
    proposal: &[u32],
    partner: &mut [u32],
    matched_flag: &mut [u32],
    num_owned: u32,
    last_local: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes to in-bounds indices (`num_owned > 0`).
        let u_safe = if active { u } else { 0usize };
        let v = proposal[u_safe];
        let has_prop = active && partner[u_safe] == UNMATCHED && v != UNMATCHED;
        let v_safe = if has_prop {
            min(v, last_local) as usize
        } else {
            0usize
        };
        let mutual = has_prop && proposal[v_safe] == u as u32;
        if active {
            if mutual {
                partner[u] = v;
                matched_flag[u] = 1u32;
            } else {
                matched_flag[u] = 0u32;
            }
        }
    }
}

/// Runs up to [`MAX_MATCHING_ROUNDS`] rounds of deterministic heavy-edge matching on `graph`,
/// stopping early when a round forms 0 pairs (or fewer than 2 unmatched vertices remain).
pub(crate) fn heavy_edge_match(
    graph: &DeviceGraph,
    w_cap: u32,
    seed: u32,
    level: u32,
) -> Result<HeavyEdgeMatching> {
    heavy_edge_match_with_gids(graph, graph.global_ids(), w_cap, seed, level)
}

fn heavy_edge_match_with_gids(
    graph: &DeviceGraph,
    global_ids: &DeviceBuffer<u32>,
    w_cap: u32,
    seed: u32,
    level: u32,
) -> Result<HeavyEdgeMatching> {
    let client = graph.client();
    let (num_owned, num_local) = (graph.index_map().num_owned(), graph.index_map().num_local());
    if num_local != num_owned {
        return Err(GraphError::LengthMismatch {
            expected: num_owned,
            found: num_local,
        });
    }
    if global_ids.len() != num_owned {
        return Err(GraphError::LengthMismatch {
            expected: num_owned,
            found: global_ids.len(),
        });
    }
    if num_owned == 0 {
        let partner = DeviceBuffer::<u32>::uninit(client, 0)?;
        return Ok(HeavyEdgeMatching {
            partner,
            matched: 0,
            rounds: 0,
        });
    }

    let mut partner = DeviceBuffer::<u32>::uninit(client, num_owned)?;
    fill(&mut partner, UNMATCHED)?;
    let num_edges = graph.num_edges();
    if num_edges == 0 || num_owned < 2 {
        return Ok(HeavyEdgeMatching {
            partner,
            matched: 0,
            rounds: 0,
        });
    }

    let n = u32::try_from(num_owned).map_err(|_| GraphError::TooLarge)?;
    let _ = num_edges
        .checked_mul(2)
        .and_then(|w| u32::try_from(w).ok())
        .ok_or(GraphError::TooLarge)?;
    let last_edge = u32::try_from(num_edges - 1).map_err(|_| GraphError::TooLarge)?;
    let last_local = u32::try_from(num_owned - 1).map_err(|_| GraphError::TooLarge)?;

    let plan = LaunchPlan::elementwise(client, KernelKind::Scalar, num_owned, 4, 1, 1)?;
    let proposal = DeviceBuffer::<u32>::uninit(client, num_owned)?;
    let matched_flag = DeviceBuffer::<u32>::uninit(client, num_owned)?;
    let (mut matched, mut rounds) = (0_usize, 0_u32);

    for round in 0..MAX_MATCHING_ROUNDS {
        debug_assert_bindings(client, 6);
        // SAFETY: `offsets` has `num_owned + 1` entries (`u_safe < num_owned`); `edges` has
        // `2 * num_edges` entries (`min(e, last_edge) * 2 + 1 < edges.len()`); `vwgt`, `partner`,
        // `global_ids` and `proposal` each have `num_owned` entries (`u_safe`, `v_safe < num_owned`,
        // `proposal` written only at `u < num_owned`).
        unsafe {
            propose_kernel::launch_unchecked(
                client,
                plan.cube_count.clone(),
                plan.cube_dim,
                graph.offsets().arg(),
                graph.edges().arg(),
                graph.vwgt().arg(),
                partner.arg(),
                global_ids.arg(),
                proposal.arg(),
                n,
                last_edge,
                last_local,
                plan.items_per_unit,
                w_cap,
                seed,
                level,
                round,
            );
        }
        debug_assert_bindings(client, 3);
        // SAFETY: `proposal`, `partner` and `matched_flag` each have `num_owned` entries; reads
        // clamp to `< num_owned` and writes occur only at `u < num_owned`, one writer per vertex.
        unsafe {
            commit_matches_kernel::launch_unchecked(
                client,
                plan.cube_count.clone(),
                plan.cube_dim,
                proposal.arg(),
                partner.arg(),
                matched_flag.arg(),
                n,
                last_local,
                plan.items_per_unit,
            );
        }
        rounds += 1;
        let newly_matched = reduce(&matched_flag, ReduceOp::Sum)?.to_host()?[0] as usize;
        debug_assert_eq!(newly_matched % 2, 0);
        matched += newly_matched;
        if newly_matched == 0 || num_owned - matched < 2 {
            break;
        }
    }
    Ok(HeavyEdgeMatching {
        partner,
        matched,
        rounds,
    })
}

#[cfg(test)]
mod tests {
    use cubecl::prelude::*;
    use proptest::prelude::*;
    use tetraloma_device::testing::{record_plans, with_vector_size};
    use tetraloma_device::{
        DeviceBuffer, KernelKind, LaunchPlan, VectorSizeOverride, debug_assert_bindings,
    };
    use tetraloma_partition::Graph;
    use tetraloma_testing_base::test_client;

    use super::{
        MAX_MATCHING_ROUNDS, heavy_edge_match, heavy_edge_match_with_gids, mix_edge_hash,
        mix_edge_hash_device,
    };
    use crate::DeviceGraph;
    use crate::coarsen::{UNMATCHED, pair_weight_cap};
    use crate::testing::to_host_graph;

    #[cube(launch_unchecked)]
    fn mix_edge_hash_test_kernel(inputs: &[u32], out: &mut [u32], count: u32, items_per_unit: u32) {
        let first = ABSOLUTE_POS * items_per_unit as usize;
        for i in 0..items_per_unit as usize {
            let idx = first + i;
            let active = idx < count as usize;
            let b = (if active { idx } else { 0usize }) * 5;
            let h = mix_edge_hash_device(
                inputs[b],
                inputs[b + 1],
                inputs[b + 2],
                inputs[b + 3],
                inputs[b + 4],
            );
            if active {
                out[idx] = h;
            }
        }
    }

    fn splitmix(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn undirected(n: usize, edges: &[(u32, u32, u32)], vwgt: Option<Vec<u32>>, ew: bool) -> Graph {
        let mut adj = vec![Vec::new(); n];
        for &(u, v, w) in edges {
            adj[u as usize].push((v, w));
            adj[v as usize].push((u, w));
        }
        let (mut xadj, mut adjncy) = (vec![0_u32], Vec::with_capacity(2 * edges.len()));
        let mut adjwgt = ew.then(|| Vec::with_capacity(2 * edges.len()));
        for row in adj {
            for (v, w) in row {
                adjncy.push(v);
                if let Some(a) = &mut adjwgt {
                    a.push(w);
                }
            }
            xadj.push(adjncy.len() as u32);
        }
        Graph {
            xadj,
            adjncy,
            vwgt,
            adjwgt,
        }
    }

    fn random_graph(n: usize, m: usize, wv: bool, we: bool, rng: &mut u64) -> Graph {
        let edges: Vec<_> = if n >= 2 {
            (0..m)
                .map(|_| {
                    let u = (splitmix(rng) % n as u64) as u32;
                    let r = (splitmix(rng) % (n as u64 - 1)) as u32;
                    let w = if we {
                        (splitmix(rng) % 500) as u32 + 1
                    } else {
                        1
                    };
                    (u, if r >= u { r + 1 } else { r }, w)
                })
                .collect()
        } else {
            Vec::new()
        };
        let vw = wv.then(|| (0..n).map(|_| (splitmix(rng) % 200) as u32).collect());
        undirected(n, &edges, vw, we)
    }

    /// Exact host reference of section 34's 8-round heavy-edge matching rule.
    fn host_match(g: &Graph, gids: &[u32], w_cap: u32, seed: u32, level: u32) -> (Vec<u32>, u32) {
        let n = g.num_vertices();
        let vwgt = g.vwgt.clone().unwrap_or_else(|| vec![1; n]);
        let mut partner = vec![UNMATCHED; n];
        if n < 2 || g.adjncy.is_empty() {
            return (partner, 0);
        }
        let (mut prop, mut matched, mut rounds) = (vec![UNMATCHED; n], 0_usize, 0_u32);
        for round in 0..MAX_MATCHING_ROUNDS {
            prop.fill(UNMATCHED);
            for u in 0..n {
                if partner[u] != UNMATCHED || vwgt[u] > w_cap {
                    continue;
                }
                let mut best: Option<((u32, u32, u32, u32), u32)> = None;
                for idx in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                    let v = g.adjncy[idx] as usize;
                    let w = g.adjwgt.as_ref().map_or(1, |a| a[idx]);
                    if partner[v] != UNMATCHED
                        || u64::from(vwgt[u]) + u64::from(vwgt[v]) > u64::from(w_cap)
                    {
                        continue;
                    }
                    let (lo, hi) = (gids[u].min(gids[v]), gids[u].max(gids[v]));
                    let key = (w, mix_edge_hash(lo, hi, seed, level, round), lo, hi);
                    if best.is_none_or(|(bk, _)| key > bk) {
                        best = Some((key, v as u32));
                    }
                }
                if let Some((_, v)) = best {
                    prop[u] = v;
                }
            }
            let mut formed = 0_usize;
            for u in 0..n {
                let v = prop[u];
                if partner[u] == UNMATCHED && v != UNMATCHED && prop[v as usize] == u as u32 {
                    partner[u] = v;
                    formed += 1;
                }
            }
            rounds += 1;
            matched += formed;
            if formed == 0 || n - matched < 2 {
                break;
            }
        }
        (partner, rounds)
    }

    fn check(dg: &DeviceGraph, w_cap: u32, seed: u32, level: u32) -> (Vec<u32>, usize, u32) {
        let host = to_host_graph(dg).unwrap();
        let dev = heavy_edge_match(dg, w_cap, seed, level).unwrap();
        let partner = dev.partner.to_host().unwrap();
        let (want, want_rounds) = host_match(&host.graph, &host.global_ids, w_cap, seed, level);
        assert_eq!((&partner, dev.rounds), (&want, want_rounds));
        let vwgt = host.graph.vwgt.as_ref().unwrap();
        let mut count = 0_usize;
        for (u, &p) in partner.iter().enumerate() {
            if p != UNMATCHED {
                let v = p as usize;
                assert!(v < partner.len() && v != u && partner[v] == u as u32);
                assert!(u64::from(vwgt[u]) + u64::from(vwgt[v]) <= u64::from(w_cap));
                count += 1;
            }
        }
        assert_eq!(count, dev.matched);
        (partner, dev.matched, dev.rounds)
    }

    #[test]
    fn mix_edge_hash_host_equals_device_across_boundaries() {
        let client = test_client();
        let mut rng = 0x2003_cafe_u64;
        let mut cases: Vec<[u32; 5]> = vec![
            [0; 5],
            [0, 1, 0, 0, 0],
            [0, u32::MAX, 0, 0, 0],
            [u32::MAX; 5],
            [0x9e37_79b9, 0, 0, 0, 0],
            [0x7fff_ffff, 0x8000_0000, 1, 47, 7],
            [0xdead_beef, 0xcafe_babe, 0x1234_5678, 12, 3],
            [1, 2, 0, 0, 1],
            [1, 2, 0, 1, 0],
            [1, 2, 1, 0, 0],
        ];
        cases.extend((0..256).map(|_| std::array::from_fn(|_| splitmix(&mut rng) as u32)));
        let flat: Vec<u32> = cases.iter().flatten().copied().collect();
        let inputs = DeviceBuffer::from_host(&client, &flat).unwrap();
        let out = DeviceBuffer::<u32>::uninit(&client, cases.len()).unwrap();
        let plan =
            LaunchPlan::elementwise(&client, KernelKind::Scalar, cases.len(), 4, 1, 1).unwrap();
        debug_assert_bindings(&client, 2);
        // SAFETY: `inputs` has `5 * cases.len()` entries and `out` has `cases.len()` entries.
        unsafe {
            mix_edge_hash_test_kernel::launch_unchecked(
                &client,
                plan.cube_count,
                plan.cube_dim,
                inputs.arg(),
                out.arg(),
                cases.len() as u32,
                plan.items_per_unit,
            );
        }
        let dev = out.to_host().unwrap();
        for (i, &[a, b, s, l, r]) in cases.iter().enumerate() {
            assert_eq!(dev[i], mix_edge_hash(a, b, s, l, r), "case {i}");
        }
    }

    #[test]
    fn heavy_edge_match_edge_cases_early_stop_and_plans() {
        let client = test_client();
        let upload = |g: &Graph| DeviceGraph::from_graph(&client, g).unwrap();

        // Empty graph launches zero kernels; isolated vertices run 0 rounds.
        let dg_empty = upload(&undirected(0, &[], None, false));
        let (r0, p0) = record_plans(|| heavy_edge_match(&dg_empty, 10, 0, 0).unwrap());
        assert_eq!(
            (r0.partner.len(), r0.matched, r0.rounds, p0.is_empty()),
            (0, 0, 0, true)
        );

        let iso = check(
            &upload(&undirected(5, &[], Some(vec![2; 5]), false)),
            10,
            0,
            0,
        );
        assert_eq!(iso, (vec![UNMATCHED; 5], 0, 0));

        // Vertices heavier than W_c stop after round 0 (rounds == 1).
        let heavy = undirected(
            4,
            &[(0, 1, 10), (1, 2, 20), (2, 3, 30)],
            Some(vec![6, 5, 7, 8]),
            true,
        );
        assert_eq!(check(&upload(&heavy), 10, 7, 0), (vec![UNMATCHED; 4], 0, 1));

        // 5-vertex star: hub matches 1 leaf in round 0; round 1 forms 0 pairs -> stops at 2.
        let star = undirected(5, &[(0, 1, 5), (0, 2, 9), (0, 3, 3), (0, 4, 9)], None, true);
        let (_, m_star, r_star) = check(&upload(&star), 10, 42, 1);
        assert_eq!((m_star, r_star), (2, 2));

        // Increasing-weight 20-vertex path: matches 1 pair per round, hitting the 8-round cap.
        let path_e: Vec<_> = (0_u32..19).map(|u| (u, u + 1, u + 1)).collect();
        let (_, m_path, r_path) = check(&upload(&undirected(20, &path_e, None, true)), 10, 0, 0);
        assert_eq!((m_path, r_path), (16, MAX_MATCHING_ROUNDS));

        // Permuting local vertex numbering with the same global_ids preserves matched pairs.
        let e = [
            (0, 1, 4),
            (1, 2, 4),
            (2, 3, 4),
            (3, 4, 4),
            (4, 5, 4),
            (0, 3, 4),
        ];
        let (vw, perm) = ([3_u32, 2, 5, 1, 4, 2], [3_usize, 5, 0, 4, 1, 2]);
        let mut inv = [0_u32; 6];
        for (i, &g) in perm.iter().enumerate() {
            inv[g] = i as u32;
        }
        let pe: Vec<_> = e
            .iter()
            .map(|&(u, v, w)| (inv[u as usize], inv[v as usize], w))
            .collect();
        let pvw: Vec<_> = perm.iter().map(|&g| vw[g]).collect();
        let gids = DeviceBuffer::from_host(&client, &perm.map(|g| g as u32)).unwrap();
        let m_base = heavy_edge_match(
            &upload(&undirected(6, &e, Some(vw.to_vec()), true)),
            7,
            99,
            2,
        )
        .unwrap()
        .partner
        .to_host()
        .unwrap();
        let dg_perm = upload(&undirected(6, &pe, Some(pvw), true));
        let m_perm = heavy_edge_match_with_gids(&dg_perm, &gids, 7, 99, 2)
            .unwrap()
            .partner
            .to_host()
            .unwrap();
        for (u, &gid_u) in perm.iter().enumerate() {
            let p_gid = if m_perm[u] == UNMATCHED {
                UNMATCHED
            } else {
                perm[m_perm[u] as usize] as u32
            };
            assert_eq!(p_gid, m_base[gid_u]);
        }

        // Multi-cube (n = 513), vector-size invariance and LaunchPlan kind check.
        let mut rng = 0xbeef_1234_u64;
        let dg = upload(&random_graph(513, 1500, true, true, &mut rng));
        let w_cap = pair_weight_cap(dg.total_weight(), 2).max(150);
        let ((p_sc, _, r_sc), plans) = record_plans(|| {
            with_vector_size(VectorSizeOverride::Scalar, || check(&dg, w_cap, 13, 3))
        });
        let m_wi = with_vector_size(VectorSizeOverride::Widest, || {
            heavy_edge_match(&dg, w_cap, 13, 3).unwrap()
        });
        assert_eq!((p_sc, r_sc), (m_wi.partner.to_host().unwrap(), m_wi.rounds));
        assert!(plans.iter().any(|(k, _)| *k == KernelKind::Scalar));
        assert!(plans.iter().all(|(k, _)| matches!(
            k,
            KernelKind::Scalar | KernelKind::Fill | KernelKind::Reduce
        )));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn heavy_edge_match_equals_host_reference(
            n in 0_usize..=128,
            degree in 0_usize..=8,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            cap_scale in 0_u32..=500,
            seed in any::<u32>(),
            level in 0_u32..=47,
            mut graph_seed in any::<u64>(),
        ) {
            let client = test_client();
            let g = random_graph(n, degree * n / 2, weighted_v, weighted_e, &mut graph_seed);
            let _ = check(&DeviceGraph::from_graph(&client, &g).unwrap(), cap_scale, seed, level);
        }
    }
}
