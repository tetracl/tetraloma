// Design: "Multilevel partitioning on the host", section 33; ADR-0086.
//! Heavy-edge matching coarsening and `O(n + m)` parallel-edge contraction.

use super::rng::SplitMix64;
use crate::Graph;

/// Coarsening stops once the graph has at most this many vertices.
pub(super) const MIN_COARSE_VERTICES: usize = 64;

/// Sentinel for an unmatched fine vertex or an empty dense-scratch slot.
/// Valid vertex indices and CSR positions are `<= i32::MAX < u32::MAX`.
const UNMATCHED: u32 = u32::MAX;

/// Result of one coarsening step: the contracted coarse graph and the map from each fine vertex
/// to its coarse vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CoarseLevel {
    pub(super) graph: Graph,
    pub(super) fine_to_coarse: Vec<u32>,
}

/// Output of one heavy-edge matching pass prior to edge contraction.
struct Matching {
    fine_to_coarse: Vec<u32>,
    pairs: Vec<(u32, u32)>,
    coarse_vwgt: Vec<u32>,
}

#[inline]
fn vertex_weight(g: &Graph, u: usize) -> u32 {
    g.vwgt.as_ref().map_or(1, |vw| vw[u])
}

#[inline]
fn edge_weight(g: &Graph, idx: usize) -> u32 {
    g.adjwgt.as_ref().map_or(1, |ew| ew[idx])
}

/// Total vertex weight of `g` (`n` when `vwgt` is `None`).
pub(super) fn total_vertex_weight(g: &Graph) -> u64 {
    match &g.vwgt {
        Some(vw) => vw.iter().map(|&w| u64::from(w)).sum(),
        None => g.num_vertices() as u64,
    }
}

/// Pair-weight cap `⌈3 · W_s / 128⌉` for a subgraph of total weight `total_w`.
pub(super) fn max_pair_weight(total_w: u64) -> u64 {
    ((3 * u128::from(total_w)).div_ceil(128)) as u64
}

/// Returns `true` when fewer than 10% of the fine vertices were removed
/// (`n_coarse * 10 > n_fine * 9`).
pub(super) fn coarsening_stalled(n_fine: usize, n_coarse: usize) -> bool {
    u128::from(n_coarse as u64) * 10 > u128::from(n_fine as u64) * 9
}

/// Heavy-edge matching in seeded Fisher–Yates order.
///
/// Each unmatched vertex `u` matches the unmatched neighbour `v` on its heaviest incident edge
/// entry (ties to the lowest vertex index `v`) with `w[u] + w[v] <= max_pair_weight(total_w)`.
/// When an input graph contains parallel edges, edge weights are compared per adjacency entry;
/// coarse levels have no parallel edges because [`contract`] merges them. Coarse vertices are
/// numbered in the seeded visit order.
fn heavy_edge_matching(g: &Graph, total_w: u64, rng: &mut SplitMix64) -> Matching {
    let n = g.num_vertices();
    debug_assert!(n <= i32::MAX as usize && g.adjncy.len() <= i32::MAX as usize);
    debug_assert_eq!(total_vertex_weight(g), total_w);
    let cap = max_pair_weight(total_w);
    let mut order: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut order);

    let mut fine_to_coarse = vec![UNMATCHED; n];
    let mut pairs = Vec::with_capacity(n);
    let mut coarse_vwgt = Vec::with_capacity(n);

    for &u in &order {
        let u_idx = u as usize;
        if fine_to_coarse[u_idx] != UNMATCHED {
            continue;
        }
        let wu = vertex_weight(g, u_idx);
        let (start, end) = (g.xadj[u_idx] as usize, g.xadj[u_idx + 1] as usize);

        let (mut best_v, mut best_w) = (UNMATCHED, 0_u32);
        for (off, &v) in g.adjncy[start..end].iter().enumerate() {
            let v_idx = v as usize;
            if v == u || fine_to_coarse[v_idx] != UNMATCHED {
                continue;
            }
            if u64::from(wu) + u64::from(vertex_weight(g, v_idx)) > cap {
                continue;
            }
            let ew = edge_weight(g, start + off);
            debug_assert!(ew > 0, "edge weights must be positive");
            if ew > best_w || (ew == best_w && v < best_v) {
                (best_w, best_v) = (ew, v);
            }
        }

        let c = pairs.len() as u32;
        fine_to_coarse[u_idx] = c;
        if best_v != UNMATCHED {
            let v_idx = best_v as usize;
            fine_to_coarse[v_idx] = c;
            pairs.push((u, best_v));
            coarse_vwgt.push(wu + vertex_weight(g, v_idx));
        } else {
            pairs.push((u, UNMATCHED));
            coarse_vwgt.push(wu);
        }
    }
    coarse_vwgt.shrink_to_fit();

    Matching {
        fine_to_coarse,
        pairs,
        coarse_vwgt,
    }
}

/// `O(n + m)` edge contraction using a dense marker/position scratch array.
///
/// Drops self-loops and merges parallel edges between coarse vertices by summing their weights.
fn contract(g: &Graph, matching: Matching) -> CoarseLevel {
    let Matching {
        fine_to_coarse,
        pairs,
        coarse_vwgt,
    } = matching;
    let n_coarse = pairs.len();
    let mut xadj = Vec::with_capacity(n_coarse + 1);
    xadj.push(0);
    let mut adjncy = Vec::with_capacity(g.adjncy.len());
    let mut adjwgt = Vec::with_capacity(g.adjncy.len());
    let mut slot = vec![UNMATCHED; n_coarse];

    for (c, &(u, v)) in pairs.iter().enumerate() {
        let (c_u32, row_start) = (c as u32, adjncy.len());
        for fine_u in [u, v] {
            if fine_u == UNMATCHED {
                break;
            }
            let f_idx = fine_u as usize;
            let (start, end) = (g.xadj[f_idx] as usize, g.xadj[f_idx + 1] as usize);
            for (off, &fine_nb) in g.adjncy[start..end].iter().enumerate() {
                let c_nb = fine_to_coarse[fine_nb as usize];
                if c_nb == c_u32 {
                    continue;
                }
                let ew = edge_weight(g, start + off);
                let pos = slot[c_nb as usize];
                if pos == UNMATCHED {
                    slot[c_nb as usize] = adjncy.len() as u32;
                    adjncy.push(c_nb);
                    adjwgt.push(ew);
                } else {
                    adjwgt[pos as usize] += ew;
                }
            }
        }
        for &c_nb in &adjncy[row_start..] {
            slot[c_nb as usize] = UNMATCHED;
        }
        xadj.push(adjncy.len() as u32);
    }
    adjncy.shrink_to_fit();
    adjwgt.shrink_to_fit();

    CoarseLevel {
        graph: Graph {
            xadj,
            adjncy,
            vwgt: Some(coarse_vwgt),
            adjwgt: Some(adjwgt),
        },
        fine_to_coarse,
    }
}

/// Performs one heavy-edge matching and `O(n + m)` contraction step unconditionally (without
/// applying the stopping rule).
#[cfg(test)]
pub(super) fn match_and_contract(g: &Graph, total_w: u64, rng: &mut SplitMix64) -> CoarseLevel {
    contract(g, heavy_edge_matching(g, total_w, rng))
}

/// Performs one coarsening step, returning `None` when `g.num_vertices() <= 64` or matching
/// removes fewer than 10% of the vertices (discarding the stalled matching without contracting).
pub(super) fn coarsen_step(g: &Graph, total_w: u64, rng: &mut SplitMix64) -> Option<CoarseLevel> {
    debug_assert_eq!(total_vertex_weight(g), total_w);
    let n = g.num_vertices();
    if n <= MIN_COARSE_VERTICES {
        return None;
    }
    let matching = heavy_edge_matching(g, total_w, rng);
    if coarsening_stalled(n, matching.pairs.len()) {
        return None;
    }
    Some(contract(g, matching))
}

/// Coarsens `g` repeatedly until at most 64 vertices remain or a level removes fewer than 10% of
/// the vertices. Returns the sequence of coarse levels (empty if `g` is already coarsest).
pub(super) fn coarsen_hierarchy(g: &Graph, total_w: u64, rng: &mut SplitMix64) -> Vec<CoarseLevel> {
    let mut levels = Vec::new();
    loop {
        let current = levels.last().map_or(g, |l: &CoarseLevel| &l.graph);
        match coarsen_step(current, total_w, rng) {
            Some(level) => levels.push(level),
            None => break,
        }
    }
    levels
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn graph(xadj: &[u32], adjncy: &[u32], vwgt: Option<&[u32]>, adjwgt: Option<&[u32]>) -> Graph {
        Graph {
            xadj: xadj.to_vec(),
            adjncy: adjncy.to_vec(),
            vwgt: vwgt.map(<[u32]>::to_vec),
            adjwgt: adjwgt.map(<[u32]>::to_vec),
        }
    }

    fn seed_starting_with(n: u32, first: u32) -> u32 {
        (0_u32..512)
            .find(|&s| {
                let mut order: Vec<u32> = (0..n).collect();
                SplitMix64::new(s).shuffle(&mut order);
                order[0] == first
            })
            .expect("seed starting with target vertex")
    }

    fn random_graph(
        n: usize,
        degree: usize,
        weighted_v: bool,
        weighted_e: bool,
        rng: &mut SplitMix64,
    ) -> Graph {
        let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        if n >= 2 {
            for _ in 0..degree * n / 2 {
                let u = rng.below(n) as u32;
                let raw_v = rng.below(n - 1) as u32;
                let v = if raw_v >= u { raw_v + 1 } else { raw_v };
                let w = if weighted_e {
                    rng.below(17) as u32 + 1
                } else {
                    1
                };
                rows[u as usize].push((v, w));
                rows[v as usize].push((u, w));
            }
        }
        let (mut xadj, mut adjncy) = (vec![0], Vec::new());
        let mut adjwgt = weighted_e.then(Vec::new);
        for mut row in rows {
            rng.shuffle(&mut row);
            for (v, w) in row {
                adjncy.push(v);
                if let Some(ew) = &mut adjwgt {
                    ew.push(w);
                }
            }
            xadj.push(adjncy.len() as u32);
        }
        let vwgt = weighted_v.then(|| (0..n).map(|_| rng.below(100) as u32).collect());
        Graph {
            xadj,
            adjncy,
            vwgt,
            adjwgt,
        }
    }

    fn path_graph(n: usize) -> Graph {
        let (mut xadj, mut adjncy) = (vec![0], Vec::with_capacity(n.saturating_sub(1) * 2));
        for u in 0..n as u32 {
            if u > 0 {
                adjncy.push(u - 1);
            }
            if (u as usize) + 1 < n {
                adjncy.push(u + 1);
            }
            xadj.push(adjncy.len() as u32);
        }
        graph(&xadj, &adjncy, None, None)
    }

    fn check_level_invariants(fine: &Graph, lvl: &CoarseLevel, total_w: u64, rng: &mut SplitMix64) {
        let (n_fine, n_coarse) = (fine.num_vertices(), lvl.graph.num_vertices());
        assert_eq!(lvl.fine_to_coarse.len(), n_fine);
        assert!(n_coarse <= n_fine);
        lvl.graph.validate().expect("coarse graph valid");
        let mut row = Vec::new();
        for w in lvl.graph.xadj.windows(2) {
            row.clear();
            row.extend_from_slice(&lvl.graph.adjncy[w[0] as usize..w[1] as usize]);
            row.sort_unstable();
            assert!(!row.windows(2).any(|p| p[0] == p[1]), "duplicate neighbour");
        }
        let (mut members, mut expected_w, mut max_fine_w) = (
            vec![Vec::<u32>::new(); n_coarse],
            vec![0_u64; n_coarse],
            0_u64,
        );
        for (u, &c) in lvl.fine_to_coarse.iter().enumerate() {
            let wu = u64::from(vertex_weight(fine, u));
            members[c as usize].push(u as u32);
            expected_w[c as usize] += wu;
            max_fine_w = max_fine_w.max(wu);
        }
        let cap = max_pair_weight(total_w);
        let coarse_vw = lvl.graph.vwgt.as_ref().expect("coarse vwgt");
        for c in 0..n_coarse {
            assert!(matches!(members[c].len(), 1 | 2));
            assert_eq!(u64::from(coarse_vw[c]), expected_w[c]);
            assert!(members[c].len() == 1 || u64::from(coarse_vw[c]) <= cap);
            assert!(u64::from(coarse_vw[c]) <= cap.max(max_fine_w));
            // Matched pairs must be adjacent in `fine`; no two adjacent singletons may fit cap.
            if members[c].len() == 2 {
                let (u, v) = (members[c][0] as usize, members[c][1]);
                let adj = &fine.adjncy[fine.xadj[u] as usize..fine.xadj[u + 1] as usize];
                assert!(adj.contains(&v), "matched pair ({u}, {v}) is not an edge");
            } else {
                let u = members[c][0] as usize;
                let wu = u64::from(vertex_weight(fine, u));
                for &v in &fine.adjncy[fine.xadj[u] as usize..fine.xadj[u + 1] as usize] {
                    let cv = lvl.fine_to_coarse[v as usize] as usize;
                    if members[cv].len() == 1 {
                        assert!(
                            wu + u64::from(vertex_weight(fine, v as usize)) > cap,
                            "adjacent singletons ({u}, {v}) fit under cap {cap}"
                        );
                    }
                }
            }
        }
        assert_eq!(total_vertex_weight(&lvl.graph), total_w);
        for _ in 0..4 {
            let cp: Vec<u32> = (0..n_coarse).map(|_| rng.below(2) as u32).collect();
            let fp: Vec<u32> = lvl.fine_to_coarse.iter().map(|&c| cp[c as usize]).collect();
            assert_eq!(
                fine.edge_cut(&fp).unwrap(),
                lvl.graph.edge_cut(&cp).unwrap()
            );
            assert_eq!(
                fine.part_weights(&fp, 2).unwrap(),
                lvl.graph.part_weights(&cp, 2).unwrap()
            );
        }
    }

    #[test]
    fn heavy_edge_preference_tie_break_and_weight_cap() {
        // 0 connects to 1 (w=5), 2 (w=9), 3 (w=9) in descending row order; 4 is isolated (w=100)
        // so cap = ceil(3 * 104 / 128) = 3. Visiting 0 first must pick 2 (9 > 5, tie 2 < 3).
        let g = graph(
            &[0, 3, 4, 5, 6, 6],
            &[3, 2, 1, 0, 0, 0],
            Some(&[1, 1, 1, 1, 100]),
            Some(&[9, 9, 5, 5, 9, 9]),
        );
        let total_w = total_vertex_weight(&g);
        assert_eq!((total_w, max_pair_weight(total_w)), (104, 3));
        assert_eq!(max_pair_weight(i32::MAX as u64), 50_331_648);
        let level = match_and_contract(&g, total_w, &mut SplitMix64::new(seed_starting_with(5, 0)));
        assert_eq!(level.fine_to_coarse[0], level.fine_to_coarse[2]);
        assert_ne!(level.fine_to_coarse[0], level.fine_to_coarse[1]);
        assert_ne!(level.fine_to_coarse[0], level.fine_to_coarse[3]);
        // Golden coarse numbering for seed 0 pins visit order + tie-break across platforms.
        assert_eq!(
            match_and_contract(&g, total_w, &mut SplitMix64::new(0)).fine_to_coarse,
            [0, 2, 0, 1, 3]
        );
        check_level_invariants(&g, &level, total_w, &mut SplitMix64::new(9));

        // Total weight = 1280 => cap = 30. 0 (w=10) skips heavier edge to 2 (w=21, sum=31 > 30)
        // and matches 1 (w=20, sum=30 <= 30).
        let capped = graph(
            &[0, 2, 3, 4, 4],
            &[2, 1, 0, 0],
            Some(&[10, 20, 21, 1229]),
            Some(&[100, 1, 1, 100]),
        );
        let cap_level = match_and_contract(&capped, 1280, &mut SplitMix64::new(0));
        assert_eq!(cap_level.fine_to_coarse[0], cap_level.fine_to_coarse[1]);
        assert_ne!(cap_level.fine_to_coarse[0], cap_level.fine_to_coarse[2]);
        check_level_invariants(&capped, &cap_level, 1280, &mut SplitMix64::new(1));

        // All-zero vertex weights: cap = 0, pairs with 0 + 0 <= 0 still match.
        let zero = graph(&[0, 1, 2], &[1, 0], Some(&[0, 0]), None);
        let z_level = match_and_contract(&zero, 0, &mut SplitMix64::new(0));
        assert_eq!(z_level.graph.num_vertices(), 1);
        assert_eq!(z_level.graph.vwgt.as_deref(), Some(&[0][..]));
        check_level_invariants(&zero, &z_level, 0, &mut SplitMix64::new(2));
    }

    #[test]
    fn parallel_edge_contraction_and_empty_graph() {
        let empty = graph(&[0], &[], None, None);
        let e_level = match_and_contract(&empty, 0, &mut SplitMix64::new(0));
        assert_eq!(e_level.graph.num_vertices(), 0);
        e_level.graph.validate().unwrap();

        // Triangle 0-1-2 with parallel {0,1} (4, 5), {0,2} (2), {1,2} (3); isolated 3 (w=100).
        let g = graph(
            &[0, 3, 6, 8, 8],
            &[1, 1, 2, 0, 0, 2, 0, 1],
            Some(&[1, 1, 1, 100]),
            Some(&[4, 5, 2, 5, 4, 3, 2, 3]),
        );
        let total_w = total_vertex_weight(&g);

        // Visiting 0 first: 0-1 match, dropping both {0,1} edges and merging {0,2}+{1,2} => 5.
        let l01 = match_and_contract(&g, total_w, &mut SplitMix64::new(seed_starting_with(4, 0)));
        assert_eq!(l01.fine_to_coarse[0], l01.fine_to_coarse[1]);
        assert_eq!(l01.graph.adjwgt.as_deref(), Some(&[5, 5][..]));
        check_level_invariants(&g, &l01, total_w, &mut SplitMix64::new(3));

        // Visiting 2 first: 2-1 match, dropping {1,2} and merging parallel {0,1}+{0,2} => 11.
        let l12 = match_and_contract(&g, total_w, &mut SplitMix64::new(seed_starting_with(4, 2)));
        assert_eq!(l12.fine_to_coarse[1], l12.fine_to_coarse[2]);
        assert_eq!(l12.graph.adjwgt.as_deref(), Some(&[11, 11][..]));
        check_level_invariants(&g, &l12, total_w, &mut SplitMix64::new(4));
    }

    #[test]
    fn stopping_rule_and_hierarchy_determinism() {
        assert!(!coarsening_stalled(100, 90));
        assert!(coarsening_stalled(100, 91));
        assert!(coarsening_stalled(100, 100));

        // n <= 64 stops immediately without advancing the RNG.
        for n in [0, 1, 32, MIN_COARSE_VERTICES] {
            let g = path_graph(n);
            let mut rng = SplitMix64::new(5);
            let before = rng.clone();
            assert!(coarsen_step(&g, total_vertex_weight(&g), &mut rng).is_none());
            assert_eq!(rng, before);
            assert!(coarsen_hierarchy(&g, total_vertex_weight(&g), &mut rng).is_empty());
        }

        // n = 65 path coarsens once to <= 64 vertices; 400-path is multi-level and deterministic.
        let p65 = path_graph(65);
        let l65 = coarsen_hierarchy(&p65, 65, &mut SplitMix64::new(0));
        assert_eq!(l65.len(), 1);
        assert!(l65[0].graph.num_vertices() <= MIN_COARSE_VERTICES);
        check_level_invariants(&p65, &l65[0], 65, &mut SplitMix64::new(1));

        let p400 = path_graph(400);
        let a = coarsen_hierarchy(&p400, 400, &mut SplitMix64::new(42));
        let b = coarsen_hierarchy(&p400, 400, &mut SplitMix64::new(42));
        assert!(a.len() >= 2 && a == b);

        // Star on 100 vertices (only 1 pair => 99 vertices, 1% < 10%) stalls immediately.
        let star_xadj: Vec<u32> = std::iter::once(0).chain(99..=198).collect();
        let star_adjncy: Vec<u32> = (1..100).chain(std::iter::repeat_n(0, 99)).collect();
        let star = graph(&star_xadj, &star_adjncy, None, None);
        assert!(coarsen_hierarchy(&star, 100, &mut SplitMix64::new(0)).is_empty());

        // Clique K_80 with uniform weight 100: cap = ceil(24000 / 128) = 188 < 200 => 0 pairs.
        let (mut k_xadj, mut k_adjncy) = (vec![0_u32], Vec::with_capacity(80 * 79));
        for u in 0..80_u32 {
            k_adjncy.extend((0..80_u32).filter(|&v| v != u));
            k_xadj.push(k_adjncy.len() as u32);
        }
        let clique = graph(&k_xadj, &k_adjncy, Some(&[100; 80]), None);
        assert!(coarsen_hierarchy(&clique, 8000, &mut SplitMix64::new(0)).is_empty());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn coarsening_preserves_invariants_and_determinism(
            n in prop_oneof![3 => 0_usize..=64, 5 => 65_usize..=256, 2 => 257_usize..=512],
            degree in 0_usize..8,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            graph_seed in any::<u32>(),
            coarsen_seed in any::<u32>(),
        ) {
            let mut gen_rng = SplitMix64::new(graph_seed);
            let g = random_graph(n, degree, weighted_v, weighted_e, &mut gen_rng);
            prop_assert!(g.validate().is_ok());
            let total_w = total_vertex_weight(&g);

            // Unconditional single step covers n <= 64 as well as larger graphs.
            let step = match_and_contract(&g, total_w, &mut SplitMix64::new(coarsen_seed));
            check_level_invariants(&g, &step, total_w, &mut gen_rng);

            // Full hierarchy invariants, step-by-step replay, stopping rule and determinism.
            let levels = coarsen_hierarchy(&g, total_w, &mut SplitMix64::new(coarsen_seed));
            prop_assert_eq!(
                &levels,
                &coarsen_hierarchy(&g, total_w, &mut SplitMix64::new(coarsen_seed))
            );
            let mut replay_rng = SplitMix64::new(coarsen_seed);
            let mut cur = &g;
            for lvl in &levels {
                prop_assert!(cur.num_vertices() > MIN_COARSE_VERTICES);
                let replayed = coarsen_step(cur, total_w, &mut replay_rng).expect("step succeeds");
                prop_assert_eq!(&replayed, lvl);
                prop_assert!(!coarsening_stalled(cur.num_vertices(), lvl.graph.num_vertices()));
                check_level_invariants(cur, lvl, total_w, &mut gen_rng);
                cur = &lvl.graph;
            }
            prop_assert!(coarsen_step(cur, total_w, &mut replay_rng).is_none());
        }
    }
}
