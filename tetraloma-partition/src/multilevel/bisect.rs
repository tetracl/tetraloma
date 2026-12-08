// Design: "Multilevel partitioning on the host", section 33; ADR-0086.
//! Greedy graph growing initial bisection and single-bisection multilevel driver.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::coarsen::{coarsen_hierarchy, total_vertex_weight};
use super::refine::{BalanceBounds, BisectionScore, refine_bisection};
use super::rng::SplitMix64;
use super::{edge_weight, vertex_weight};
use crate::Graph;

/// Number of seeded greedy graph growing trials on the coarsest graph.
pub(super) const GGG_TRIALS: usize = 8;

/// Selects `min(n, GGG_TRIALS)` distinct start vertices in `0..n`: all vertices `0..n` when
/// `n <= GGG_TRIALS`, else Floyd's `O(1)` uniform subset without replacement from `rng`.
fn select_starts(n: usize, rng: &mut SplitMix64) -> ([usize; GGG_TRIALS], usize) {
    let mut starts = [0_usize; GGG_TRIALS];
    let count = n.min(GGG_TRIALS);
    if n <= GGG_TRIALS {
        for (i, slot) in starts[..count].iter_mut().enumerate() {
            *slot = i;
        }
    } else {
        for i in 0..GGG_TRIALS {
            let upper = n - GGG_TRIALS + i;
            let cand = rng.below(upper + 1);
            starts[i] = if starts[..i].contains(&cand) {
                upper
            } else {
                cand
            };
        }
    }
    (starts, count)
}

/// Weighted degree of every vertex in `g`.
fn weighted_degrees(g: &Graph) -> Vec<i64> {
    g.xadj
        .windows(2)
        .map(|w| {
            (w[0] as usize..w[1] as usize)
                .map(|idx| i64::from(edge_weight(g, idx)))
                .sum()
        })
        .collect()
}

/// Runs one greedy graph growing trial from `start`, growing side 0 until its weight reaches
/// `target_0` (falling back to the lowest-index unassigned vertex when the frontier is empty).
pub(super) fn greedy_graph_growing(
    g: &Graph,
    deg: &[i64],
    start: usize,
    target_0: u64,
    side: &mut [u8],
    ext_to_0: &mut [i64],
    frontier: &mut BinaryHeap<(i64, Reverse<u32>)>,
) {
    let n = g.num_vertices();
    debug_assert!(start < n && side.len() == n && ext_to_0.len() == n && deg.len() == n);
    side.fill(1);
    ext_to_0.fill(0);
    frontier.clear();

    let mut w0 = 0_u64;
    let add_to_side_0 = |u: usize,
                         side: &mut [u8],
                         ext_to_0: &mut [i64],
                         frontier: &mut BinaryHeap<(i64, Reverse<u32>)>,
                         w0: &mut u64| {
        side[u] = 0;
        *w0 += u64::from(vertex_weight(g, u));
        let (start_e, end_e) = (g.xadj[u] as usize, g.xadj[u + 1] as usize);
        for (off, &v) in g.adjncy[start_e..end_e].iter().enumerate() {
            let v_idx = v as usize;
            if side[v_idx] == 1 {
                ext_to_0[v_idx] += i64::from(edge_weight(g, start_e + off));
                frontier.push((2 * ext_to_0[v_idx] - deg[v_idx], Reverse(v)));
            }
        }
    };

    add_to_side_0(start, side, ext_to_0, frontier, &mut w0);
    let mut next_unassigned = 0_usize;
    while w0 < target_0 {
        let mut chosen = None;
        while let Some((gain, Reverse(v))) = frontier.pop() {
            let v_idx = v as usize;
            if side[v_idx] == 1 && gain == 2 * ext_to_0[v_idx] - deg[v_idx] {
                chosen = Some(v_idx);
                break;
            }
        }
        let u = chosen.unwrap_or_else(|| {
            while side[next_unassigned] != 1 {
                next_unassigned += 1;
            }
            let u = next_unassigned;
            next_unassigned += 1;
            u
        });
        add_to_side_0(u, side, ext_to_0, frontier, &mut w0);
    }
}

/// Runs up to 8 seeded GGG + boundary FM trials on the coarsest graph `g`, returning the trial
/// with the smallest `BisectionScore`.
pub(super) fn initial_bisect(g: &Graph, bounds: BalanceBounds, rng: &mut SplitMix64) -> Vec<u8> {
    let n = g.num_vertices();
    if n == 0 {
        return Vec::new();
    }
    let deg = weighted_degrees(g);
    let (starts, num_trials) = select_starts(n, rng);

    let (mut best_side, mut trial_side) = (vec![1_u8; n], vec![1_u8; n]);
    let mut best_score = BisectionScore {
        excess: u64::MAX,
        cut: u64::MAX,
    };
    let (mut ext_to_0, mut frontier) = (vec![0_i64; n], BinaryHeap::new());

    for &start in &starts[..num_trials] {
        greedy_graph_growing(
            g,
            &deg,
            start,
            bounds.target_0,
            &mut trial_side,
            &mut ext_to_0,
            &mut frontier,
        );
        let stats = refine_bisection(g, &mut trial_side, bounds);
        if stats.score < best_score {
            best_score = stats.score;
            std::mem::swap(&mut best_side, &mut trial_side);
        }
    }
    best_side
}

/// Single-bisection multilevel driver: heavy-edge coarsening, 8-trial GGG + FM initial bisection
/// on the coarsest graph, and projection + boundary FM refinement on every level.
pub(super) fn bisect_graph(g: &Graph, k: usize, depth: u32, rng: &mut SplitMix64) -> Vec<u8> {
    if g.num_vertices() == 0 {
        return Vec::new();
    }
    let total_w = total_vertex_weight(g);
    let bounds = BalanceBounds::new(total_w, k, depth);
    let levels = coarsen_hierarchy(g, total_w, rng);
    let coarsest = levels.last().map_or(g, |lvl| &lvl.graph);
    let mut side = initial_bisect(coarsest, bounds, rng);

    for idx in (0..levels.len()).rev() {
        let fine = if idx == 0 { g } else { &levels[idx - 1].graph };
        let mut fine_side: Vec<u8> = levels[idx]
            .fine_to_coarse
            .iter()
            .map(|&c| side[c as usize])
            .collect();
        refine_bisection(fine, &mut fine_side, bounds);
        side = fine_side;
    }
    side
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::multilevel::random_test_graph;

    fn grid_2d(nx: usize, ny: usize) -> Graph {
        let (mut xadj, mut adjncy) = (vec![0_u32], Vec::with_capacity(nx * ny * 4));
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                if y > 0 {
                    adjncy.push((u - nx) as u32);
                }
                if x > 0 {
                    adjncy.push((u - 1) as u32);
                }
                if x + 1 < nx {
                    adjncy.push((u + 1) as u32);
                }
                if y + 1 < ny {
                    adjncy.push((u + nx) as u32);
                }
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

    fn disconnected_grids(count: usize, nx: usize, ny: usize) -> Graph {
        let one = grid_2d(nx, ny);
        let per = one.num_vertices();
        let (mut xadj, mut adjncy) = (vec![0_u32], Vec::with_capacity(one.adjncy.len() * count));
        for c in 0..count {
            let off = (c * per) as u32;
            for w in one.xadj.windows(2) {
                adjncy.extend(
                    one.adjncy[w[0] as usize..w[1] as usize]
                        .iter()
                        .map(|&v| v + off),
                );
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

    #[test]
    fn ggg_start_selection_tie_break_and_disconnected_fallback() {
        let (s5, c5) = select_starts(5, &mut SplitMix64::new(0));
        assert_eq!((c5, &s5[..c5]), (5, &[0, 1, 2, 3, 4][..]));
        let (s64, c64) = select_starts(64, &mut SplitMix64::new(0));
        assert_eq!(c64, GGG_TRIALS);
        let mut sorted = s64;
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|w| w[0] < w[1]));
        // Golden start order for seed 0 pins Floyd sampling across platforms.
        assert_eq!(s64, [16, 32, 14, 4, 7, 24, 50, 60]);

        // Star around 0 (neighbours 1, 2, 3 equal gain +1): picks 0, then lowest-index 1, then 2.
        let star = Graph {
            xadj: vec![0, 3, 4, 5, 6],
            adjncy: vec![3, 2, 1, 0, 0, 0],
            vwgt: None,
            adjwgt: None,
        };
        let (mut side, mut ext, mut heap) = (vec![1; 4], vec![0; 4], BinaryHeap::new());
        greedy_graph_growing(
            &star,
            &weighted_degrees(&star),
            0,
            3,
            &mut side,
            &mut ext,
            &mut heap,
        );
        assert_eq!(side, [0, 0, 0, 1]);

        // 4 disconnected 4x4 grids: starting at 32 fills component 2, then falls back to 0..16.
        let disc = disconnected_grids(4, 4, 4);
        let (mut d_side, mut d_ext) = (vec![1; 64], vec![0; 64]);
        greedy_graph_growing(
            &disc,
            &weighted_degrees(&disc),
            32,
            32,
            &mut d_side,
            &mut d_ext,
            &mut heap,
        );
        let d_parts: Vec<u32> = d_side.iter().map(|&s| u32::from(s)).collect();
        assert_eq!(
            (
                disc.edge_cut(&d_parts).unwrap(),
                disc.part_weights(&d_parts, 2).unwrap()
            ),
            (0, vec![32, 32])
        );
        assert!(d_side[0..16].iter().all(|&s| s == 0) && d_side[32..48].iter().all(|&s| s == 0));
    }

    #[test]
    fn bisect_edge_cases_quality_and_determinism() {
        let empty = Graph {
            xadj: vec![0],
            adjncy: vec![],
            vwgt: None,
            adjwgt: None,
        };
        assert!(bisect_graph(&empty, 2, 1, &mut SplitMix64::new(0)).is_empty());

        let one = Graph {
            xadj: vec![0, 0],
            adjncy: vec![],
            vwgt: Some(vec![7]),
            adjwgt: None,
        };
        assert_eq!(bisect_graph(&one, 3, 2, &mut SplitMix64::new(0)), [0]);

        let two = Graph {
            xadj: vec![0, 1, 2],
            adjncy: vec![1, 0],
            vwgt: Some(vec![100, 100]),
            adjwgt: None,
        };
        let two_p: Vec<u32> = bisect_graph(&two, 2, 1, &mut SplitMix64::new(0))
            .into_iter()
            .map(u32::from)
            .collect();
        assert_eq!(two.part_weights(&two_p, 2).unwrap(), [100, 100]);

        let mut zero = grid_2d(6, 6);
        zero.vwgt = Some(vec![0; 36]);
        let zp: Vec<u32> = bisect_graph(&zero, 2, 1, &mut SplitMix64::new(0))
            .into_iter()
            .map(u32::from)
            .collect();
        assert_eq!(
            (
                zero.edge_cut(&zp).unwrap(),
                zero.part_weights(&zp, 2).unwrap()
            ),
            (0, vec![0, 0])
        );

        // Single heavy vertex (w=1000) in a 21-vertex path of weight-1 neighbours.
        let mut heavy = grid_2d(21, 1);
        let mut vwgt = vec![1_u32; 21];
        vwgt[10] = 1000;
        heavy.vwgt = Some(vwgt);
        let hp: Vec<u32> = bisect_graph(&heavy, 2, 1, &mut SplitMix64::new(0))
            .into_iter()
            .map(u32::from)
            .collect();
        let h_pw = heavy.part_weights(&hp, 2).unwrap();
        let h_bounds = BalanceBounds::new(1020, 2, 1);
        assert_eq!(
            h_bounds.excess([h_pw[0], h_pw[1]]),
            1000 - h_bounds.max_weight[0]
        );

        // Multilevel bisection on 16x16 grid (256 > 64) and 8 disconnected 8x8 grids (512 > 64).
        let g16 = grid_2d(16, 16);
        let a = bisect_graph(&g16, 2, 1, &mut SplitMix64::new(0));
        assert_eq!(a, bisect_graph(&g16, 2, 1, &mut SplitMix64::new(0)));
        let ap: Vec<u32> = a.iter().map(|&s| u32::from(s)).collect();
        let a_pw = g16.part_weights(&ap, 2).unwrap();
        assert!(BalanceBounds::new(256, 2, 1).is_balanced([a_pw[0], a_pw[1]]));
        assert!(g16.edge_cut(&ap).unwrap() <= 18);

        let disc8 = disconnected_grids(8, 8, 8);
        let dp: Vec<u32> = bisect_graph(&disc8, 4, 2, &mut SplitMix64::new(7))
            .into_iter()
            .map(u32::from)
            .collect();
        let d_pw = disc8.part_weights(&dp, 2).unwrap();
        assert!(BalanceBounds::new(512, 4, 2).is_balanced([d_pw[0], d_pw[1]]));
        assert_eq!(disc8.edge_cut(&dp).unwrap(), 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn bisect_graph_is_valid_deterministic_and_balanced_on_connected_unit_graphs(
            n in prop_oneof![3 => 0_usize..=32, 5 => 33_usize..=160, 2 => 161_usize..=320],
            degree in 0_usize..8,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            connected in any::<bool>(),
            k in 2_usize..=16,
            extra_depth in 0_u32..4,
            graph_seed in any::<u32>(),
            bisect_seed in any::<u32>(),
        ) {
            let mut grng = SplitMix64::new(graph_seed);
            let g = random_test_graph(n, degree, weighted_v, weighted_e, connected, &mut grng);
            prop_assert!(g.validate().is_ok());
            let depth = BalanceBounds::depth_for_nparts(k) + extra_depth;

            let (mut rng_a, mut rng_b) = (SplitMix64::new(bisect_seed), SplitMix64::new(bisect_seed));
            let a = bisect_graph(&g, k, depth, &mut rng_a);
            let b = bisect_graph(&g, k, depth, &mut rng_b);
            prop_assert_eq!((&a, &rng_a), (&b, &rng_b));
            prop_assert!(a.len() == n && a.iter().all(|&s| s <= 1));

            if connected && !weighted_v && n >= 2 {
                let parts: Vec<u32> = a.iter().map(|&s| u32::from(s)).collect();
                let pw = g.part_weights(&parts, 2).unwrap();
                let bounds = BalanceBounds::new(total_vertex_weight(&g), k, depth);
                prop_assert!(bounds.is_balanced([pw[0], pw[1]]));
            }
        }
    }
}
