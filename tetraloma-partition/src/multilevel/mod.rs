// Design: "Multilevel partitioning on the host", section 33, Listing G1; ADR-0086.
//! Built-in host multilevel recursive bisection partitioner (`Multilevel`).

mod bisect;
mod coarsen;
mod refine;
mod rng;

use tetraloma_comm::CommDyn;

use crate::graph::{check_nparts, validate_unscaled_weights};
use crate::rank0::{gather_checked, scatter_parts};
use crate::{DistGraph, Graph, Partitioner, Result};

#[inline]
fn vertex_weight(g: &Graph, u: usize) -> u32 {
    g.vwgt.as_ref().map_or(1, |vw| vw[u])
}

#[inline]
fn edge_weight(g: &Graph, idx: usize) -> u32 {
    g.adjwgt.as_ref().map_or(1, |ew| ew[idx])
}

// Design: "Multilevel partitioning on the host", section 33, Listing G1; ADR-0086.
/// Built-in multilevel recursive bisection partitioner on the host, needing no external library.
///
/// `Multilevel` partitions a graph sequentially using heavy-edge coarsening, greedy graph growing,
/// and boundary Fiduccia–Mattheyses refinement with a 3% balance target and exact integer
/// arithmetic. A single `SplitMix64` generator seeded with [`seed`](Multilevel::seed) (default `0`)
/// drives every phase, so the same graph, part count and seed give the same partition on every
/// platform, without global state or locks.
///
/// Through [`Partitioner::partition`], `Multilevel` returns all zeros immediately after validation
/// for `nparts == 1`, and for `nparts > 1` gathers the distributed graph on rank 0, scales
/// non-negative `i64` vertex weights by their greatest common divisor (leaving all-zero weights
/// unchanged, and if the total still exceeds `i32::MAX`, dividing by the smallest power of two
/// that brings the total to at most `i32::MAX` after rounding each weight up), partitions on rank
/// 0 and scatters the destinations back, suiting meshes of up to about 10⁷ cells. For standalone
/// single-process graphs, [`partition_graph`](Multilevel::partition_graph) partitions a [`Graph`]
/// directly without a communicator and uses its `u32` vertex weights as supplied, without rescaling.
/// See [Distributed meshes] and [Cargo features].
///
/// # Errors
///
/// [`Partitioner::partition`] checks the distributed graph on every rank before gathering:
///
/// - [`PartitionError::LengthMismatch`](crate::PartitionError::LengthMismatch) for `nparts == 0`
///   (`expected: 1, found: 0`), for inconsistent arrays, or for a `vtxdist` that disagrees with
///   the ranks' vertex counts;
/// - [`PartitionError::IndexOutOfRange`](crate::PartitionError::IndexOutOfRange) for a neighbour
///   outside `0..num_vertices`;
/// - [`PartitionError::PartitionerFailed`](crate::PartitionError::PartitionerFailed)
///   (`name: "multilevel"`) with `code: -2` for a self-loop, and `code: -3` for a missing reverse
///   edge or mismatched parallel-edge multiplicity;
/// - [`PartitionError::TooLarge`](crate::PartitionError::TooLarge) for a negative `i64` vertex
///   weight, or for `nparts`, vertex count, or edge count exceeding `i32::MAX`;
/// - [`PartitionError::MessageTooLarge`](crate::PartitionError::MessageTooLarge) if the
///   reverse-edge check or the rank-0 gather would send a rank more than `i32::MAX` values.
///
/// Errors are agreed over the ranks: ranks without a local error return
/// [`PartitionError::RemoteFailure`](crate::PartitionError::RemoteFailure) with the lowest failing
/// rank.
///
/// # Example
///
/// ```
/// use tetraloma_comm::Serial;
/// use tetraloma_partition::{DistGraph, Multilevel, PartitionError, Partitioner};
///
/// // Path 0 - 1 - 2 - 3 with weights 1, 1, 1, 3.
/// let g = DistGraph {
///     vtxdist: vec![0, 4],
///     xadj: vec![0, 1, 3, 5, 6],
///     adjncy: vec![1, 0, 2, 1, 3, 2],
///     vwgt: Some(vec![1, 1, 1, 3]),
/// };
/// let parts = Multilevel::default().seed(0).partition(&Serial, &g, 2)?;
/// assert_eq!(parts.len(), 4);
/// assert!(parts.iter().all(|&p| p == 0 || p == 1));
/// assert_ne!(parts[0], parts[3]);
/// # Ok::<(), PartitionError>(())
/// ```
///
/// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
/// [Cargo features]: https://tetracl.github.io/tetraloma/features.html#partitioners
#[derive(Clone, Copy, Debug, Default)]
pub struct Multilevel {
    seed: u32,
}

impl Multilevel {
    /// Returns a copy of this partitioner with random seed `seed` (the default is `0`).
    ///
    /// The same graph, part count and seed always produce the same partition across platforms.
    /// See [Distributed meshes].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_partition::{Graph, Multilevel, PartitionError};
    ///
    /// // Ring of six vertices.
    /// let g = Graph {
    ///     xadj: vec![0, 2, 4, 6, 8, 10, 12],
    ///     adjncy: vec![1, 5, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0],
    ///     vwgt: None,
    ///     adjwgt: None,
    /// };
    /// let a = Multilevel::default().seed(42).partition_graph(&g, 3)?;
    /// let b = Multilevel::default().seed(42).partition_graph(&g, 3)?;
    /// assert_eq!(a, b);
    /// assert!(a.iter().all(|&p| p < 3));
    /// # Ok::<(), PartitionError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    pub fn seed(self, seed: u32) -> Self {
        Multilevel { seed }
    }

    /// Assigns every vertex of the single-process graph `g` a part in `0..nparts`. Not collective.
    ///
    /// Uses `g`'s `u32` vertex weights as supplied without rescaling, whereas
    /// [`Partitioner::partition`] (for `nparts > 1`) divides non-zero `DistGraph` vertex weights
    /// by their greatest common divisor (leaving all-zero weights unchanged) and, if their total
    /// still exceeds `i32::MAX`, by the smallest power of two that brings the total to at most
    /// `i32::MAX` after rounding each weight up. Because the coarsening pair-weight cap and
    /// balance bounds use integer ceilings, passing the same weights through `partition_graph` and
    /// [`Partitioner::partition`] (or rescaling weights by a constant factor) can yield different
    /// partitions on equivalent unscaled inputs.
    ///
    /// For `nparts == 1`, every vertex receives part `0` after `g` is validated. Parts may stay
    /// empty when `nparts` exceeds `g.num_vertices()`. See [Distributed meshes].
    ///
    /// # Errors
    ///
    /// - [`PartitionError::LengthMismatch`](crate::PartitionError::LengthMismatch) if
    ///   `nparts == 0` (`expected: 1, found: 0`), or if `g` has empty `xadj`, non-zero `xadj[0]`,
    ///   decreasing `xadj`, `xadj[n] != adjncy.len()`, or mismatched `vwgt` / `adjwgt` length.
    /// - [`PartitionError::TooLarge`](crate::PartitionError::TooLarge) if `nparts`, vertex count,
    ///   `adjncy.len()`, total vertex weight or total edge weight exceeds `i32::MAX`, or any
    ///   `adjwgt` entry is `0`.
    /// - [`PartitionError::IndexOutOfRange`](crate::PartitionError::IndexOutOfRange) if any
    ///   neighbour is `>= g.num_vertices()`.
    /// - [`PartitionError::PartitionerFailed`](crate::PartitionError::PartitionerFailed)
    ///   (`name: "multilevel"`) with `code: -2` for a self-loop, or `code: -3` for a missing
    ///   reverse edge, mismatched parallel-edge multiplicity or unequal reverse edge weight.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_partition::{Graph, Multilevel, PartitionError};
    ///
    /// // Two triangles {0, 1, 2} and {3, 4, 5} joined by bridge (2, 3).
    /// let g = Graph {
    ///     xadj: vec![0, 2, 4, 7, 10, 12, 14],
    ///     adjncy: vec![1, 2, 0, 2, 0, 1, 3, 2, 4, 5, 3, 5, 3, 4],
    ///     vwgt: None,
    ///     adjwgt: None,
    /// };
    /// let parts = Multilevel::default().partition_graph(&g, 2)?;
    /// assert_eq!(parts.len(), 6);
    /// assert_eq!(g.edge_cut(&parts)?, 1);
    /// # Ok::<(), PartitionError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    pub fn partition_graph(&self, g: &Graph, nparts: usize) -> Result<Vec<u32>> {
        check_nparts(nparts)?;
        g.validate_with_name("multilevel")?;
        Ok(self.partition_valid(g, nparts))
    }

    /// Recursive bisection on an already-validated `Graph` with `1 <= nparts <= i32::MAX`.
    fn partition_valid(&self, g: &Graph, nparts: usize) -> Vec<u32> {
        let n = g.num_vertices();
        let mut parts = vec![0_u32; n];
        if n == 0 || nparts == 1 {
            return parts;
        }
        let depth = refine::BalanceBounds::depth_for_nparts(nparts);
        let mut rng = rng::SplitMix64::new(self.seed);
        let global_ids: Vec<u32> = (0..n as u32).collect();
        recurse_bisect(g, &global_ids, 0, nparts, depth, &mut rng, &mut parts);
        parts
    }
}

/// Splits `g` (whose vertices map to `global_ids`) across `k` parts starting at `part_offset`,
/// writing final part numbers into `parts`.
fn recurse_bisect(
    g: &Graph,
    global_ids: &[u32],
    part_offset: u32,
    k: usize,
    depth: u32,
    rng: &mut rng::SplitMix64,
    parts: &mut [u32],
) {
    let n = g.num_vertices();
    if n == 0 {
        return;
    }
    if k == 1 || n == 1 {
        for &gid in global_ids {
            parts[gid as usize] = part_offset;
        }
        return;
    }

    let side = bisect::bisect_graph(g, k, depth, rng);
    let k0 = k.div_ceil(2);
    let k1 = k / 2;
    let right_offset = part_offset + k0 as u32;

    if k0 == 1 {
        for (&gid, &s) in global_ids.iter().zip(&side) {
            if s == 0 {
                parts[gid as usize] = part_offset;
            }
        }
    }
    if k1 == 1 {
        for (&gid, &s) in global_ids.iter().zip(&side) {
            if s == 1 {
                parts[gid as usize] = right_offset;
            }
        }
    }
    if k0 == 1 && k1 == 1 {
        return;
    }

    let [sub0, sub1] = induce_subgraphs(g, global_ids, &side, [k0 > 1, k1 > 1]);
    if let Some((g0, ids0)) = sub0 {
        recurse_bisect(&g0, &ids0, part_offset, k0, depth, rng, parts);
    }
    if let Some((g1, ids1)) = sub1 {
        recurse_bisect(&g1, &ids1, right_offset, k1, depth, rng, parts);
    }
}

/// Builds induced subgraphs for sides requested in `build` in one `O(n + m)` pass, preserving
/// parent vertex order and optional vertex/edge weights.
fn induce_subgraphs(
    g: &Graph,
    global_ids: &[u32],
    side: &[u8],
    build: [bool; 2],
) -> [Option<(Graph, Vec<u32>)>; 2] {
    let n = g.num_vertices();
    let mut local_id = vec![0_u32; n];
    let mut sub_gids = [Vec::new(), Vec::new()];
    let mut sub_vwgt = [
        g.vwgt.is_some().then(Vec::new),
        g.vwgt.is_some().then(Vec::new),
    ];

    for (u, &s_u8) in side.iter().enumerate() {
        let s = s_u8 as usize;
        if !build[s] {
            continue;
        }
        local_id[u] = sub_gids[s].len() as u32;
        sub_gids[s].push(global_ids[u]);
        if let (Some(src), Some(dst)) = (&g.vwgt, &mut sub_vwgt[s]) {
            dst.push(src[u]);
        }
    }

    let mut sub_xadj = [vec![0_u32], vec![0_u32]];
    let mut sub_adjncy = [Vec::new(), Vec::new()];
    let mut sub_adjwgt = [
        g.adjwgt.is_some().then(Vec::new),
        g.adjwgt.is_some().then(Vec::new),
    ];

    for (u, row) in g.xadj.windows(2).enumerate() {
        let s = side[u] as usize;
        if !build[s] {
            continue;
        }
        let (start, end) = (row[0] as usize, row[1] as usize);
        for (off, &v) in g.adjncy[start..end].iter().enumerate() {
            let v_idx = v as usize;
            if side[v_idx] as usize == s {
                sub_adjncy[s].push(local_id[v_idx]);
                if let (Some(src), Some(dst)) = (&g.adjwgt, &mut sub_adjwgt[s]) {
                    dst.push(src[start + off]);
                }
            }
        }
        sub_xadj[s].push(sub_adjncy[s].len() as u32);
    }

    let [gids0, gids1] = sub_gids;
    let [xadj0, xadj1] = sub_xadj;
    let [adj0, adj1] = sub_adjncy;
    let [vw0, vw1] = sub_vwgt;
    let [ew0, ew1] = sub_adjwgt;

    let make = |want: bool, xadj, adjncy, vwgt, adjwgt, gids| {
        want.then_some((
            Graph {
                xadj,
                adjncy,
                vwgt,
                adjwgt,
            },
            gids,
        ))
    };
    [
        make(build[0], xadj0, adj0, vw0, ew0, gids0),
        make(build[1], xadj1, adj1, vw1, ew1, gids1),
    ]
}

impl Partitioner for Multilevel {
    fn name(&self) -> &str {
        "multilevel"
    }

    fn partition(&self, comm: &dyn CommDyn, g: &DistGraph, nparts: usize) -> Result<Vec<i32>> {
        let checked = validate_unscaled_weights(comm, g, nparts, "multilevel")?;
        if nparts == 1 {
            return Ok(vec![0_i32; g.xadj.len() - 1]);
        }
        let gathered = gather_checked(comm, g, &checked)?;
        let parts = gathered.map(|host_g| Ok(self.partition_valid(&host_g, nparts)));
        scatter_parts(comm, &g.vtxdist, parts)
    }
}

#[cfg(test)]
fn random_test_graph(
    n: usize,
    degree: usize,
    weighted_v: bool,
    weighted_e: bool,
    connected: bool,
    rng: &mut rng::SplitMix64,
) -> Graph {
    let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
    if n >= 2 {
        let mut push_edge = |u: u32, v: u32, r: &mut rng::SplitMix64| {
            let w = if weighted_e {
                r.below(17) as u32 + 1
            } else {
                1
            };
            rows[u as usize].push((v, w));
            rows[v as usize].push((u, w));
        };
        if connected {
            for u in 0..(n - 1) as u32 {
                push_edge(u, u + 1, rng);
            }
        }
        for _ in 0..degree * n / 2 {
            let u = rng.below(n) as u32;
            let raw_v = rng.below(n - 1) as u32;
            let v = if raw_v >= u { raw_v + 1 } else { raw_v };
            push_edge(u, v, rng);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PartitionError;

    #[test]
    fn recursive_bisection_handles_odd_nparts_more_parts_than_vertices_and_empty() {
        let ml = Multilevel::default().seed(0);
        let empty = Graph {
            xadj: vec![0],
            adjncy: vec![],
            vwgt: None,
            adjwgt: None,
        };
        assert!(ml.partition_graph(&empty, 5).unwrap().is_empty());

        // Fewer vertices than parts: parts stay in 0..nparts and empty parts are allowed.
        let path3 = Graph {
            xadj: vec![0, 1, 3, 4],
            adjncy: vec![1, 0, 2, 1],
            vwgt: None,
            adjwgt: None,
        };
        let p7 = ml.partition_graph(&path3, 7).unwrap();
        assert_eq!(p7.len(), 3);
        assert!(p7.iter().all(|&p| p < 7));

        // Odd and non-power-of-two part counts on a 120-vertex weighted random graph.
        let mut rng = rng::SplitMix64::new(99);
        let g = random_test_graph(120, 6, true, true, true, &mut rng);
        g.validate().unwrap();
        for nparts in [2, 3, 5, 7, 8] {
            let a = ml.partition_graph(&g, nparts).unwrap();
            let b = ml.partition_graph(&g, nparts).unwrap();
            assert_eq!(a, b);
            assert_eq!(a.len(), 120);
            assert!(a.iter().all(|&p| (p as usize) < nparts));
            let pw = g.part_weights(&a, nparts).unwrap();
            let total: u64 = pw.iter().sum();
            let max_w = *pw.iter().max().unwrap();
            assert!(
                u128::from(max_w) * u128::from(nparts as u64) * 100 <= 105 * u128::from(total),
                "nparts={nparts}: weights {pw:?}"
            );
        }

        // nparts > i32::MAX returns TooLarge.
        assert!(matches!(
            ml.partition_graph(&path3, i32::MAX as usize + 1),
            Err(PartitionError::TooLarge)
        ));
    }

    #[test]
    fn induce_subgraphs_preserves_order_and_edge_weights() {
        let mut rng = rng::SplitMix64::new(77);
        let g = random_test_graph(40, 5, true, true, true, &mut rng);
        g.validate().unwrap();
        let gids: Vec<u32> = (100..140).collect();
        let side: Vec<u8> = (0..40).map(|_| rng.below(2) as u8).collect();
        let [sub0, sub1] = induce_subgraphs(&g, &gids, &side, [true, true]);
        let (g0, ids0) = sub0.expect("side 0 built");
        let (g1, ids1) = sub1.expect("side 1 built");

        for (s, (sub, ids)) in [(0_u8, (&g0, &ids0)), (1_u8, (&g1, &ids1))] {
            sub.validate().unwrap();
            let kept: Vec<usize> = (0..40).filter(|&u| side[u] == s).collect();
            let want_ids: Vec<u32> = kept.iter().map(|&u| gids[u]).collect();
            assert_eq!(ids, &want_ids);
            let src_vw = g.vwgt.as_ref().unwrap();
            let want_vw: Vec<u32> = kept.iter().map(|&u| src_vw[u]).collect();
            assert_eq!(sub.vwgt.as_deref(), Some(want_vw.as_slice()));
            let mut pos = [u32::MAX; 40];
            for (local, &u) in kept.iter().enumerate() {
                pos[u] = local as u32;
            }
            let src_ew = g.adjwgt.as_ref().unwrap();
            let sub_ew = sub.adjwgt.as_ref().unwrap();
            for (local, &u) in kept.iter().enumerate() {
                let (lo, hi) = (g.xadj[u] as usize, g.xadj[u + 1] as usize);
                let want_row: Vec<(u32, u32)> = (lo..hi)
                    .filter(|&i| side[g.adjncy[i] as usize] == s)
                    .map(|i| (pos[g.adjncy[i] as usize], src_ew[i]))
                    .collect();
                let (slo, shi) = (sub.xadj[local] as usize, sub.xadj[local + 1] as usize);
                let got_row: Vec<(u32, u32)> =
                    (slo..shi).map(|i| (sub.adjncy[i], sub_ew[i])).collect();
                assert_eq!(got_row, want_row);
            }
        }

        // Requesting only one side skips the other.
        let [only0, none1] = induce_subgraphs(&g, &gids, &side, [true, false]);
        assert_eq!(only0, Some((g0, ids0)));
        assert!(none1.is_none());
        let [none0, only1] = induce_subgraphs(&g, &gids, &side, [false, true]);
        assert!(none0.is_none());
        assert_eq!(only1, Some((g1, ids1)));
    }
}
