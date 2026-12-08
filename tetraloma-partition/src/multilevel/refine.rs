// Design: "Multilevel partitioning on the host", section 33; ADR-0086.
//! Exact `u128` 3% balance bounds and strictly boundary Fiduccia–Mattheyses refinement.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::{edge_weight, vertex_weight};
use crate::Graph;

/// Maximum FM passes per refinement call.
pub(super) const MAX_FM_PASSES: usize = 8;

/// A pass stops after this many consecutive moves without a new best state.
pub(super) const MAX_NON_IMPROVING_MOVES: usize = 100;

/// Exact integer balance bounds and side-0 target weight for one bisection step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BalanceBounds {
    pub(super) max_weight: [u64; 2],
    pub(super) target_0: u64,
}

impl BalanceBounds {
    /// Top-level recursion depth `d = ceil(log2(nparts))` for `nparts >= 2`.
    pub(super) fn depth_for_nparts(nparts: usize) -> u32 {
        assert!(nparts >= 2, "depth_for_nparts requires nparts >= 2");
        (nparts - 1).ilog2() + 1
    }

    /// Computes exact `u128` 3% balance bounds for splitting subgraph weight `total_w` across
    /// `k >= 2` parts in ratio `ceil(k/2) : floor(k/2)` at top-level depth `1 <= depth <= 64`.
    pub(super) fn new(total_w: u64, k: usize, depth: u32) -> Self {
        assert!(
            (2..=i32::MAX as usize).contains(&k) && (1..=64).contains(&depth),
            "BalanceBounds requires 2 <= k <= i32::MAX and 1 <= depth <= 64"
        );
        let (k0, k1) = (u128::from(k.div_ceil(2) as u64), u128::from((k / 2) as u64));
        let (k_u128, d_100, w) = (
            u128::from(k as u64),
            100 * u128::from(depth),
            u128::from(total_w),
        );
        let (denom, factor) = (k_u128 * d_100, d_100 + 3);
        let bound_0 = (w * k0 * factor).div_ceil(denom) as u64;
        let bound_1 = (w * k1 * factor).div_ceil(denom) as u64;
        let target_0 = (w * k0).div_ceil(k_u128) as u64;
        debug_assert!(u128::from(bound_0) + u128::from(bound_1) >= w);
        Self {
            max_weight: [bound_0, bound_1],
            target_0,
        }
    }

    /// Total weight exceeding `max_weight` across both sides (at most one side can exceed).
    pub(super) fn excess(self, weights: [u64; 2]) -> u64 {
        weights[0].saturating_sub(self.max_weight[0])
            + weights[1].saturating_sub(self.max_weight[1])
    }

    /// Returns `true` when both sides are within `max_weight`.
    pub(super) fn is_balanced(self, weights: [u64; 2]) -> bool {
        weights[0] <= self.max_weight[0] && weights[1] <= self.max_weight[1]
    }

    /// Returns `true` when moving from `current` to `next` leaves both sides within bounds or
    /// strictly reduces the excess above the bound.
    pub(super) fn is_admissible(self, current: [u64; 2], next: [u64; 2]) -> bool {
        self.is_balanced(next) || self.excess(next) < self.excess(current)
    }

    /// Inclusive vertex-weight range `(min_w, max_w)` of admissible moves out of `side`.
    fn allowed_weight_range(
        self,
        weights: [u64; 2],
        side: usize,
        min_graph_w: u64,
    ) -> Option<(u64, u64)> {
        let other = 1 - side;
        let cur_excess = self.excess(weights);
        let (min_w, max_w) = if cur_excess == 0 {
            (0, self.max_weight[other] - weights[other])
        } else if weights[side] <= self.max_weight[side] {
            return None;
        } else {
            (
                1,
                (self.max_weight[other] - weights[other]).saturating_add(cur_excess - 1),
            )
        };
        (min_w <= max_w && min_graph_w <= max_w).then_some((min_w, max_w))
    }
}

/// Lexicographic bisection quality: feasible states (`excess == 0`) always beat infeasible ones;
/// ties break by smaller edge cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct BisectionScore {
    pub(super) excess: u64,
    pub(super) cut: u64,
}

/// Summary returned by [`refine_bisection`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RefineStats {
    pub(super) score: BisectionScore,
    pub(super) weights: [u64; 2],
    /// Number of improving FM passes completed (`0..=MAX_FM_PASSES`).
    pub(super) passes: usize,
    /// Number of moves explored in the last executed pass.
    pub(super) last_pass_moves: usize,
}

/// Boundary vertices temporarily skipped on one side because their weight was inadmissible.
struct DeferredSide {
    verts: Vec<u32>,
    min_heavy_w: u64,
    has_zero: bool,
}

impl DeferredSide {
    const EMPTY: Self = Self {
        verts: Vec::new(),
        min_heavy_w: u64::MAX,
        has_zero: false,
    };

    fn clear(&mut self, in_deferred: &mut [bool]) {
        for &u in &self.verts {
            in_deferred[u as usize] = false;
        }
        self.verts.clear();
        self.min_heavy_w = u64::MAX;
        self.has_zero = false;
    }

    fn push(&mut self, u: u32, wu: u64, max_w: u64, in_deferred: &mut [bool]) {
        if !in_deferred[u as usize] {
            in_deferred[u as usize] = true;
            self.verts.push(u);
            if wu > max_w {
                self.min_heavy_w = self.min_heavy_w.min(wu);
            } else {
                self.has_zero = true;
            }
        }
    }
}

/// Scratch buffers and incremental cut/degree state reused across FM passes.
struct FmState<'a> {
    g: &'a Graph,
    side: &'a mut [u8],
    ed: Vec<i64>,
    id: Vec<i64>,
    weights: [u64; 2],
    cut: u64,
    boundary: Vec<u32>,
    in_boundary: Vec<bool>,
    locked: Vec<bool>,
    in_deferred: Vec<bool>,
    heaps: [BinaryHeap<(i64, Reverse<u32>)>; 2],
    deferred: [DeferredSide; 2],
}

impl<'a> FmState<'a> {
    fn new(g: &'a Graph, side: &'a mut [u8], weights: [u64; 2]) -> Self {
        let n = g.num_vertices();
        let (mut ed, mut id) = (vec![0_i64; n], vec![0_i64; n]);
        let (mut boundary, mut in_boundary) = (Vec::new(), vec![false; n]);
        let mut doubled_cut = 0_u64;
        for (u, row) in g.xadj.windows(2).enumerate() {
            let (su, start, end) = (side[u], row[0] as usize, row[1] as usize);
            let (mut ext, mut int) = (0_i64, 0_i64);
            for (off, &v) in g.adjncy[start..end].iter().enumerate() {
                let ew = i64::from(edge_weight(g, start + off));
                if side[v as usize] != su {
                    ext += ew;
                } else {
                    int += ew;
                }
            }
            (ed[u], id[u]) = (ext, int);
            doubled_cut += ext as u64;
            if ext > 0 {
                in_boundary[u] = true;
                boundary.push(u as u32);
            }
        }
        debug_assert_eq!(doubled_cut % 2, 0);
        Self {
            g,
            side,
            ed,
            id,
            weights,
            cut: doubled_cut / 2,
            boundary,
            in_boundary,
            locked: vec![false; n],
            in_deferred: vec![false; n],
            heaps: [BinaryHeap::new(), BinaryHeap::new()],
            deferred: [DeferredSide::EMPTY, DeferredSide::EMPTY],
        }
    }

    fn flush_deferred(&mut self, s: usize, min_w: u64, max_w: u64) {
        let def = &mut self.deferred[s];
        if def.verts.is_empty() || (max_w < def.min_heavy_w && !(min_w == 0 && def.has_zero)) {
            return;
        }
        let s_u8 = s as u8;
        let (g, side, locked, ed, id) = (self.g, &*self.side, &self.locked, &self.ed, &self.id);
        let (in_deferred, heap) = (&mut self.in_deferred, &mut self.heaps[s]);
        (def.min_heavy_w, def.has_zero) = (u64::MAX, false);
        def.verts.retain(|&u| {
            let idx = u as usize;
            if locked[idx] || side[idx] != s_u8 || ed[idx] == 0 {
                in_deferred[idx] = false;
                return false;
            }
            let wu = u64::from(vertex_weight(g, idx));
            if wu >= min_w && wu <= max_w {
                in_deferred[idx] = false;
                heap.push((ed[idx] - id[idx], Reverse(u)));
                false
            } else {
                if wu > max_w {
                    def.min_heavy_w = def.min_heavy_w.min(wu);
                } else {
                    def.has_zero = true;
                }
                true
            }
        });
    }

    /// Pops the highest-gain (lowest-index tie-broken) admissible unlocked boundary vertex on `s`.
    fn pop_best_admissible(&mut self, s: usize, range: Option<(u64, u64)>) -> Option<(i64, u32)> {
        let (min_w, max_w) = range?;
        self.flush_deferred(s, min_w, max_w);
        let s_u8 = s as u8;
        while let Some((gain, Reverse(u))) = self.heaps[s].pop() {
            let idx = u as usize;
            if self.locked[idx]
                || self.side[idx] != s_u8
                || self.ed[idx] == 0
                || gain != self.ed[idx] - self.id[idx]
            {
                continue;
            }
            let wu = u64::from(vertex_weight(self.g, idx));
            if wu >= min_w && wu <= max_w {
                return Some((gain, u));
            }
            self.deferred[s].push(u, wu, max_w, &mut self.in_deferred);
        }
        None
    }

    /// Moves `u` to the opposite side, updating `side`, `weights`, `cut`, `ed`, `id`, `boundary`,
    /// and (when `push_neighbors` is `true`) pushing unlocked boundary neighbours onto their heap.
    fn apply_move(&mut self, u: usize, push_neighbors: bool) {
        let (from, to) = (self.side[u], 1 - self.side[u]);
        let wu = u64::from(vertex_weight(self.g, u));
        self.side[u] = to;
        self.weights[from as usize] -= wu;
        self.weights[to as usize] += wu;
        let gain = self.ed[u] - self.id[u];
        self.cut = self
            .cut
            .checked_add_signed(-gain)
            .expect("edge cut stays non-negative");
        std::mem::swap(&mut self.ed[u], &mut self.id[u]);

        let (start, end) = (self.g.xadj[u] as usize, self.g.xadj[u + 1] as usize);
        for (off, &v) in self.g.adjncy[start..end].iter().enumerate() {
            let v_idx = v as usize;
            let ew = i64::from(edge_weight(self.g, start + off));
            if self.side[v_idx] == from {
                self.ed[v_idx] += ew;
                self.id[v_idx] -= ew;
            } else {
                self.ed[v_idx] -= ew;
                self.id[v_idx] += ew;
            }
            if self.ed[v_idx] > 0 {
                if !self.in_boundary[v_idx] {
                    self.in_boundary[v_idx] = true;
                    self.boundary.push(v);
                }
                if push_neighbors && !self.locked[v_idx] && !self.in_deferred[v_idx] {
                    let gv = self.ed[v_idx] - self.id[v_idx];
                    self.heaps[self.side[v_idx] as usize].push((gv, Reverse(v)));
                }
            }
        }
    }
}

/// Refines a 2-way partition `side` (`0` or `1` per vertex) in place using strictly boundary
/// Fiduccia–Mattheyses refinement (up to 8 passes, 100-move non-improving early exit with
/// rollback to the best state).
pub(super) fn refine_bisection(g: &Graph, side: &mut [u8], bounds: BalanceBounds) -> RefineStats {
    let n = g.num_vertices();
    debug_assert_eq!(side.len(), n);
    debug_assert!(side.iter().all(|&s| s <= 1));

    let (mut weights, mut min_graph_w) = ([0_u64; 2], u64::MAX);
    for (u, &s) in side.iter().enumerate() {
        let wu = u64::from(vertex_weight(g, u));
        weights[s as usize] += wu;
        min_graph_w = min_graph_w.min(wu);
    }
    debug_assert!(
        u128::from(bounds.max_weight[0]) + u128::from(bounds.max_weight[1])
            >= u128::from(weights[0]) + u128::from(weights[1])
    );
    if n <= 1 || g.adjncy.is_empty() {
        return RefineStats {
            score: BisectionScore {
                excess: bounds.excess(weights),
                cut: 0,
            },
            weights,
            passes: 0,
            last_pass_moves: 0,
        };
    }

    let mut st = FmState::new(g, side, weights);
    let mut moves = Vec::new();
    let (mut passes, mut last_pass_moves) = (0_usize, 0_usize);

    for _ in 0..MAX_FM_PASSES {
        st.heaps[0].clear();
        st.heaps[1].clear();
        let (ed, in_boundary) = (&st.ed, &mut st.in_boundary);
        st.boundary.retain(|&u| {
            let keep = ed[u as usize] > 0;
            if !keep {
                in_boundary[u as usize] = false;
            }
            keep
        });
        if st.boundary.is_empty() {
            last_pass_moves = 0;
            break;
        }
        for &u in &st.boundary {
            let idx = u as usize;
            st.heaps[st.side[idx] as usize].push((st.ed[idx] - st.id[idx], Reverse(u)));
        }

        let mut best_score = BisectionScore {
            excess: bounds.excess(st.weights),
            cut: st.cut,
        };
        let (mut best_moves, mut since_best) = (0_usize, 0_usize);
        moves.clear();

        loop {
            let r0 = bounds.allowed_weight_range(st.weights, 0, min_graph_w);
            let r1 = bounds.allowed_weight_range(st.weights, 1, min_graph_w);
            let chosen = match (st.pop_best_admissible(0, r0), st.pop_best_admissible(1, r1)) {
                (Some((g0, u0)), Some((g1, u1))) => {
                    if (g0, Reverse(u0)) > (g1, Reverse(u1)) {
                        st.heaps[1].push((g1, Reverse(u1)));
                        u0
                    } else {
                        st.heaps[0].push((g0, Reverse(u0)));
                        u1
                    }
                }
                (Some((_, u)), None) | (None, Some((_, u))) => u,
                (None, None) => break,
            };

            let prev_weights = st.weights;
            st.locked[chosen as usize] = true;
            st.apply_move(chosen as usize, true);
            debug_assert!(bounds.is_admissible(prev_weights, st.weights));
            moves.push(chosen);

            let score = BisectionScore {
                excess: bounds.excess(st.weights),
                cut: st.cut,
            };
            if score < best_score {
                (best_score, best_moves, since_best) = (score, moves.len(), 0);
            } else {
                since_best += 1;
                if since_best >= MAX_NON_IMPROVING_MOVES {
                    break;
                }
            }
        }

        last_pass_moves = moves.len();
        for &u in moves[best_moves..].iter().rev() {
            st.apply_move(u as usize, false);
        }
        debug_assert_eq!(
            BisectionScore {
                excess: bounds.excess(st.weights),
                cut: st.cut,
            },
            best_score
        );

        for &u in &moves {
            st.locked[u as usize] = false;
        }
        st.deferred[0].clear(&mut st.in_deferred);
        st.deferred[1].clear(&mut st.in_deferred);

        if best_moves == 0 {
            break;
        }
        passes += 1;
    }

    RefineStats {
        score: BisectionScore {
            excess: bounds.excess(st.weights),
            cut: st.cut,
        },
        weights: st.weights,
        passes,
        last_pass_moves,
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::multilevel::coarsen::total_vertex_weight;
    use crate::multilevel::random_test_graph;
    use crate::multilevel::rng::SplitMix64;

    fn make_graph(
        xadj: &[u32],
        adjncy: &[u32],
        vwgt: Option<&[u32]>,
        adjwgt: Option<&[u32]>,
    ) -> Graph {
        Graph {
            xadj: xadj.to_vec(),
            adjncy: adjncy.to_vec(),
            vwgt: vwgt.map(<[u32]>::to_vec),
            adjwgt: adjwgt.map(<[u32]>::to_vec),
        }
    }

    fn exact_score(g: &Graph, side: &[u8], bounds: BalanceBounds) -> (BisectionScore, [u64; 2]) {
        let parts: Vec<u32> = side.iter().map(|&s| u32::from(s)).collect();
        let pw = g.part_weights(&parts, 2).expect("valid part_weights");
        let weights = [pw[0], pw[1]];
        (
            BisectionScore {
                excess: bounds.excess(weights),
                cut: g.edge_cut(&parts).expect("valid edge_cut"),
            },
            weights,
        )
    }

    #[test]
    fn balance_bounds_exact_u128_and_admissibility() {
        for (nparts, d) in [
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (8, 3),
            (64, 6),
            (i32::MAX as usize, 31),
        ] {
            assert_eq!(BalanceBounds::depth_for_nparts(nparts), d);
        }

        let b2 = BalanceBounds::new(100, 2, 1);
        assert_eq!((b2.max_weight, b2.target_0), ([52, 52], 50));
        assert!(b2.is_balanced([52, 48]) && !b2.is_balanced([53, 47]));
        assert_eq!(b2.excess([53, 47]), 1);
        assert!(b2.is_admissible([50, 50], [52, 48]) && !b2.is_admissible([50, 50], [53, 47]));
        assert!(b2.is_admissible([60, 40], [55, 45]) && !b2.is_admissible([60, 40], [60, 40]));

        // Asymmetric k = 3 (2:1), W_s = 100, d = 2 => [68, 34], exact target ceil(200/3) = 67.
        let b3 = BalanceBounds::new(100, 3, 2);
        assert_eq!((b3.max_weight, b3.target_0), ([68, 34], 67));
        assert!(b3.is_admissible([50, 50], [75, 25]) && !b3.is_admissible([50, 50], [85, 15]));
        assert_eq!(BalanceBounds::new(0, 2, 1).max_weight, [0, 0]);
        assert_eq!(
            (
                BalanceBounds::new(1, 2, 1).max_weight,
                BalanceBounds::new(1, 2, 1).target_0
            ),
            ([1, 1], 1)
        );

        // Large u64 W_s and k whose numerators overflow u64: pin exact u128 div_ceil values.
        let max_k = i32::MAX as usize;
        let b_max = BalanceBounds::new(max_k as u64, max_k, BalanceBounds::depth_for_nparts(max_k));
        assert_eq!(b_max.max_weight, [1_074_780_929, 1_074_780_928]);
        assert_eq!(b_max.target_0, 1_073_741_824);

        let b_e18 = BalanceBounds::new(1_000_000_000_000_000_001, 3, 2);
        assert_eq!(
            b_e18.max_weight,
            [676_666_666_666_666_668, 338_333_333_333_333_334]
        );
        assert_eq!(b_e18.target_0, 666_666_666_666_666_668);

        let big_w = u64::MAX / 2;
        let b_big = BalanceBounds::new(big_w, max_k, BalanceBounds::depth_for_nparts(max_k));
        assert!(
            u128::from(b_big.max_weight[0]) + u128::from(b_big.max_weight[1]) >= u128::from(big_w)
        );
        assert!(b_big.target_0 <= b_big.max_weight[0]);
        assert!(big_w - b_big.target_0 <= b_big.max_weight[1]);
    }

    #[test]
    fn fm_improves_cut_reduces_excess_and_is_strictly_boundary() {
        // Two triangles {0,1,2} and {3,4,5} joined by bridge (2,3); bad cut 5 -> optimal 1.
        let g = make_graph(
            &[0, 2, 4, 7, 10, 12, 14],
            &[1, 2, 0, 2, 0, 1, 3, 2, 4, 5, 3, 5, 3, 4],
            None,
            None,
        );
        let bounds = BalanceBounds::new(6, 2, 1);
        let mut side = vec![0, 1, 0, 1, 0, 1];
        let stats = refine_bisection(&g, &mut side, bounds);
        assert_eq!(stats.score, BisectionScore { excess: 0, cut: 1 });
        assert_eq!(exact_score(&g, &side, bounds).0, stats.score);

        // Infeasible weighted path (w=100 each, bound=309): [0,0,0,0,0,1] -> [0,0,0,1,1,1].
        let path = make_graph(
            &[0, 1, 3, 5, 7, 9, 10],
            &[1, 0, 2, 1, 3, 2, 4, 3, 5, 4],
            Some(&[100; 6]),
            None,
        );
        let mut p_side = vec![0, 0, 0, 0, 0, 1];
        let p_stats = refine_bisection(&path, &mut p_side, BalanceBounds::new(600, 2, 1));
        assert_eq!(p_stats.score, BisectionScore { excess: 0, cut: 1 });
        assert_eq!(p_side, [0, 0, 0, 1, 1, 1]);

        // Strictly boundary (non-empty edges): triangle {0,1,2} (w=10 each, interior ed==0 on
        // side 0) + bridge {3,4} (w=100, 30 across sides 0/1), bounds=[83,83], weights=[130,30]
        // (excess 47). Only boundary vertex on side 0 is 3 (w=100 > allowed max 99); strict
        // boundary FM must leave interior vertices {0,1,2} untouched and keep excess 47.
        let strict = make_graph(
            &[0, 2, 4, 6, 7, 8],
            &[1, 2, 0, 2, 0, 1, 4, 3],
            Some(&[10, 10, 10, 100, 30]),
            None,
        );
        let mut s_side = vec![0, 0, 0, 0, 1];
        let s_stats = refine_bisection(&strict, &mut s_side, BalanceBounds::new(160, 2, 1));
        assert_eq!(
            (s_side, s_stats.passes, s_stats.score.excess),
            (vec![0, 0, 0, 0, 1], 0, 47)
        );
    }

    #[test]
    fn fm_deferred_heavy_and_zero_weight_vertices() {
        // Vertex 0 has highest gain (+9) but weight 50 (> slack 3), so FM defers 0 and moves 1.
        let g = make_graph(
            &[0, 2, 4, 6, 8],
            &[2, 3, 2, 3, 0, 1, 0, 1],
            Some(&[50, 1, 50, 1]),
            Some(&[10, 1, 2, 1, 10, 2, 1, 1]),
        );
        let bounds = BalanceBounds::new(102, 2, 1);
        let mut side = vec![0, 0, 1, 0];
        let before = exact_score(&g, &side, bounds).0;
        let stats = refine_bisection(&g, &mut side, bounds);
        assert_eq!(stats.score, exact_score(&g, &side, bounds).0);
        assert!(stats.score < before && side[1] == 1 && bounds.is_balanced(stats.weights));

        // Same-pass re-admission of a deferred heavy vertex: vwgt [5,2,95,98], bounds [103,103],
        // initial [0,1,0,1] (weights [100,100], slack [3,3], cut 20). Move 1 defers 0 (w=5>3) and
        // moves 1 (w=2<=3) to side 0 (slack becomes [1,5]); flush_deferred re-admits 0 in the same
        // pass (no edge 0-1), reaching [1,0,0,1] with cut 2 in a single pass (passes == 1).
        let flush_g = make_graph(
            &[0, 2, 4, 6, 8],
            &[2, 3, 2, 3, 0, 1, 0, 1],
            Some(&[5, 2, 95, 98]),
            Some(&[1, 10, 10, 1, 1, 10, 10, 1]),
        );
        let mut f_side = vec![0, 1, 0, 1];
        let f_stats = refine_bisection(&flush_g, &mut f_side, BalanceBounds::new(200, 2, 1));
        assert_eq!(
            (f_side, f_stats.passes, f_stats.score.cut),
            (vec![1, 0, 0, 1], 1, 2)
        );

        // Zero-weight vertex 0 on overweight side waits until vertex 2 restores balance, then moves.
        let z = make_graph(
            &[0, 1, 3, 5, 6],
            &[1, 0, 2, 1, 3, 2],
            Some(&[0, 40, 10, 50]),
            Some(&[10, 10, 1, 1, 1, 1]),
        );
        let mut z_side = vec![0, 1, 0, 0];
        let z_stats = refine_bisection(&z, &mut z_side, BalanceBounds::new(100, 2, 1));
        assert_eq!(z_stats.score, BisectionScore { excess: 0, cut: 1 });
        assert_eq!(z_side, [1, 1, 1, 0]);
    }

    #[test]
    fn fm_stops_after_100_non_improving_moves_and_rolls_back() {
        // Two K_60 cliques joined by 60 matching edges (u, u + 60): every subset of 1..=100
        // balanced moves raises cut above 60, exercising the 100-move cap and best-state rollback.
        let (half, n) = (60_usize, 120_usize);
        let (mut xadj, mut adjncy) = (vec![0_u32], Vec::with_capacity(n * half));
        for u in 0..n as u32 {
            let base = if (u as usize) < half { 0 } else { half as u32 };
            adjncy.extend((base..base + half as u32).filter(|&v| v != u));
            adjncy.push(if (u as usize) < half {
                u + half as u32
            } else {
                u - half as u32
            });
            xadj.push(adjncy.len() as u32);
        }
        let g = make_graph(&xadj, &adjncy, None, None);
        let optimal: Vec<u8> = (0..n).map(|u| u8::from(u >= half)).collect();
        let bounds = BalanceBounds::new(n as u64, 2, 1);

        let mut side = optimal.clone();
        let stats = refine_bisection(&g, &mut side, bounds);
        assert_eq!(side, optimal);
        assert_eq!(
            (stats.passes, stats.last_pass_moves, stats.score.cut),
            (0, MAX_NON_IMPROVING_MOVES, 60)
        );

        let mut displaced = optimal.clone();
        displaced[0] = 1;
        let d_stats = refine_bisection(&g, &mut displaced, bounds);
        assert_eq!(displaced, optimal);
        assert_eq!(
            (d_stats.passes, d_stats.last_pass_moves, d_stats.score),
            (1, MAX_NON_IMPROVING_MOVES, stats.score)
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn fm_never_worsens_score_and_matches_exact_metrics(
            n in prop_oneof![3 => 0_usize..=16, 5 => 17_usize..=128, 2 => 129_usize..=256],
            degree in 0_usize..8,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            k in 2_usize..=16,
            extra_depth in 0_u32..4,
            graph_seed in any::<u32>(),
            part_seed in any::<u32>(),
        ) {
            let mut grng = SplitMix64::new(graph_seed);
            let g = random_test_graph(n, degree, weighted_v, weighted_e, false, &mut grng);
            prop_assert!(g.validate().is_ok());
            let bounds = BalanceBounds::new(
                total_vertex_weight(&g),
                k,
                BalanceBounds::depth_for_nparts(k) + extra_depth,
            );
            let mut prng = SplitMix64::new(part_seed);
            let mut side: Vec<u8> = (0..n).map(|_| prng.below(2) as u8).collect();
            let before = exact_score(&g, &side, bounds).0;

            let stats = refine_bisection(&g, &mut side, bounds);
            let (after, exact_w) = exact_score(&g, &side, bounds);
            prop_assert_eq!((stats.score, stats.weights), (after, exact_w));
            prop_assert!(stats.passes <= MAX_FM_PASSES && after <= before);
            if before.excess == 0 {
                prop_assert!(after.excess == 0 && after.cut <= before.cut);
            } else {
                prop_assert!(after.excess <= before.excess);
            }
        }
    }
}
