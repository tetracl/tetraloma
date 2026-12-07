// Design: "Multilevel partitioning on the host", Listing G1; ADR-0086.
//! Single-process compressed sparse row graph (`Graph`) and its validation and metric methods.

use crate::{PartitionError, Result};

// Design: "Multilevel partitioning on the host", Listing G1; ADR-0086.
/// A graph on one process in compressed sparse row (CSR) form: symmetric and without self-loops.
///
/// The neighbours of vertex `u` (`0 <= u < n`, where `n = xadj.len().saturating_sub(1)`) sit in
/// `adjncy[xadj[u] as usize..xadj[u + 1] as usize]`. Every undirected edge `{u, v}` appears in
/// both rows with the same multiplicity and, when `adjwgt` is `Some`, the same multiset of
/// positive weights. Parallel edges are allowed; self-loops are not.
///
/// Use [`validate`](Graph::validate) to check these invariants and the size limits,
/// [`edge_cut`](Graph::edge_cut) to measure the cut weight of a partition, and
/// [`part_weights`](Graph::part_weights) to sum vertex weights per part. See [Distributed meshes]
/// for how graphs relate to mesh partitioners.
///
/// # Example
///
/// ```
/// use tetraloma_partition::{Graph, PartitionError};
///
/// // Path 0 - 1 - 2 with unit vertex weights and edge weights 4 and 7.
/// let g = Graph {
///     xadj: vec![0, 1, 3, 4],
///     adjncy: vec![1, 0, 2, 1],
///     vwgt: None,
///     adjwgt: Some(vec![4, 4, 7, 7]),
/// };
/// g.validate()?;
/// assert_eq!(g.num_vertices(), 3);
/// assert_eq!(g.edge_cut(&[0, 0, 1])?, 7);
/// assert_eq!(g.part_weights(&[0, 0, 1], 2)?, [2, 1]);
/// # Ok::<(), PartitionError>(())
/// ```
///
/// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    /// Row offsets: `n + 1` non-decreasing entries starting at `0` and ending at `adjncy.len()`.
    pub xadj: Vec<u32>,
    /// Neighbours, as vertex indices below `n`.
    pub adjncy: Vec<u32>,
    /// Vertex weights, one per vertex; `None` for unit weights.
    pub vwgt: Option<Vec<u32>>,
    /// Edge weights, at least `1` and equal in both directions of an edge; `None` for unit weights.
    pub adjwgt: Option<Vec<u32>>,
}

impl Graph {
    /// Number of vertices in the graph, `xadj.len().saturating_sub(1)`.
    ///
    /// Returns `0` for an empty graph (`xadj = [0]`) as well as an uninitialised `Graph` with an
    /// empty `xadj`. See [Distributed meshes].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_partition::Graph;
    ///
    /// let g = Graph { xadj: vec![0, 1, 2], adjncy: vec![1, 0], vwgt: None, adjwgt: None };
    /// assert_eq!(g.num_vertices(), 2);
    /// assert_eq!(Graph::default().num_vertices(), 0);
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    pub fn num_vertices(&self) -> usize {
        self.xadj.len().saturating_sub(1)
    }

    /// Checks lengths, index ranges, self-loops, symmetry, reverse edge weights and size limits
    /// on one process.
    ///
    /// A valid graph has `xadj.len() >= 1`, `xadj[0] == 0`, non-decreasing `xadj` ending at
    /// `adjncy.len()`, at most `i32::MAX` vertices and `adjncy` entries, `vwgt` (if present) of
    /// length `n` with total weight at most `i32::MAX`, `adjwgt` (if present) of length
    /// `adjncy.len()` with every entry at least `1` and total weight at most `i32::MAX`, every
    /// neighbour in `0..n`, no self-loops, and exact undirected symmetry (including parallel-edge
    /// multiplicities and reverse edge weights). See [Distributed meshes].
    ///
    /// # Errors
    ///
    /// - [`PartitionError::LengthMismatch`] for empty `xadj`, non-zero `xadj[0]`, decreasing
    ///   `xadj`, `xadj[n] != adjncy.len()`, or mismatched `vwgt` or `adjwgt` length.
    /// - [`PartitionError::TooLarge`] if `n`, `adjncy.len()`, total vertex weight or total edge
    ///   weight exceeds `i32::MAX`, or if any `adjwgt` entry is `0`.
    /// - [`PartitionError::IndexOutOfRange`] if any neighbour is `>= n`.
    /// - [`PartitionError::PartitionerFailed`] with `name: "graph"` and `code: -2` for a
    ///   self-loop, or `code: -3` for a missing reverse edge, mismatched parallel-edge
    ///   multiplicity, or unequal reverse edge weight.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_partition::{Graph, PartitionError};
    ///
    /// let ok = Graph { xadj: vec![0, 1, 2], adjncy: vec![1, 0], vwgt: None, adjwgt: None };
    /// ok.validate()?;
    ///
    /// let self_loop = Graph { xadj: vec![0, 1], adjncy: vec![0], vwgt: None, adjwgt: None };
    /// assert!(matches!(
    ///     self_loop.validate(),
    ///     Err(PartitionError::PartitionerFailed { name: "graph", code: -2 })
    /// ));
    /// # Ok::<(), PartitionError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    pub fn validate(&self) -> Result<()> {
        self.validate_with_name("graph")
    }

    /// Validates `self`, attributing self-loop (`-2`) and symmetry (`-3`) errors to `name`.
    pub(crate) fn validate_with_name(&self, name: &'static str) -> Result<()> {
        let mismatch = |expected, found| Err(PartitionError::LengthMismatch { expected, found });
        if self.xadj.is_empty() {
            return mismatch(1, 0);
        }
        let n = self.xadj.len() - 1;
        if i32::try_from(n).is_err() {
            return Err(PartitionError::TooLarge);
        }
        if self.xadj[0] != 0 {
            return mismatch(0, self.xadj[0] as usize);
        }
        if let Some(w) = self.xadj.windows(2).find(|w| w[1] < w[0]) {
            return mismatch(w[0] as usize, w[1] as usize);
        }
        if self.xadj[n] as usize != self.adjncy.len() {
            return mismatch(self.adjncy.len(), self.xadj[n] as usize);
        }
        if i32::try_from(self.adjncy.len()).is_err() {
            return Err(PartitionError::TooLarge);
        }
        if let Some(vwgt) = &self.vwgt {
            if vwgt.len() != n {
                return mismatch(n, vwgt.len());
            }
            // n <= i32::MAX and each w <= u32::MAX, so the u64 sum cannot overflow.
            let total_w: u64 = vwgt.iter().map(|&w| u64::from(w)).sum();
            if total_w > i32::MAX as u64 {
                return Err(PartitionError::TooLarge);
            }
        }
        if let Some(adjwgt) = &self.adjwgt {
            if adjwgt.len() != self.adjncy.len() {
                return mismatch(self.adjncy.len(), adjwgt.len());
            }
            let mut total_ew: u64 = 0;
            for &w in adjwgt {
                if w == 0 {
                    return Err(PartitionError::TooLarge);
                }
                total_ew += u64::from(w);
            }
            if total_ew > i32::MAX as u64 {
                return Err(PartitionError::TooLarge);
            }
        }

        // Range, self-loop and backward-edge bucket counts in O(n + m).
        let n_u32 = n as u32;
        let mut bwd_counts = vec![0_u32; n];
        let (mut fwd_total, mut bwd_total) = (0_usize, 0_usize);
        for (u, row) in self.xadj.windows(2).enumerate() {
            let u_u32 = u as u32;
            for &v in &self.adjncy[row[0] as usize..row[1] as usize] {
                if v >= n_u32 {
                    return Err(PartitionError::IndexOutOfRange {
                        index: v as usize,
                        len: n,
                    });
                }
                if v == u_u32 {
                    return Err(PartitionError::PartitionerFailed { name, code: -2 });
                }
                if u_u32 < v {
                    fwd_total += 1;
                } else {
                    bwd_counts[v as usize] += 1;
                    bwd_total += 1;
                }
            }
        }
        if fwd_total != bwd_total {
            return Err(PartitionError::PartitionerFailed { name, code: -3 });
        }
        if fwd_total == 0 {
            return Ok(());
        }
        match &self.adjwgt {
            Some(ew) => check_symmetry(
                &self.xadj,
                &self.adjncy,
                &bwd_counts,
                bwd_total,
                true,
                name,
                |end, idx| (end, ew[idx]),
            ),
            None => check_symmetry(
                &self.xadj,
                &self.adjncy,
                &bwd_counts,
                bwd_total,
                false,
                name,
                |end, _| end,
            ),
        }
    }

    /// Total weight of the edges whose ends lie in different parts, each undirected edge counted
    /// once.
    ///
    /// Calls [`validate`](Graph::validate) first so that every undirected edge appears symmetrically
    /// with equal weight in both directions. See [Distributed meshes] and the [Glossary] entry for
    /// *Edge cut*.
    ///
    /// # Errors
    ///
    /// Any error from [`validate`](Graph::validate), or [`PartitionError::LengthMismatch`] if
    /// `parts.len() != self.num_vertices()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_partition::{Graph, PartitionError};
    ///
    /// // Triangle 0 - 1 - 2 - 0 with unit edge weights; separating vertex 0 cuts two edges.
    /// let g = Graph {
    ///     xadj: vec![0, 2, 4, 6],
    ///     adjncy: vec![1, 2, 0, 2, 0, 1],
    ///     vwgt: None,
    ///     adjwgt: None,
    /// };
    /// assert_eq!(g.edge_cut(&[0, 1, 1])?, 2);
    /// # Ok::<(), PartitionError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    /// [Glossary]: https://tetracl.github.io/tetraloma/glossary.html
    pub fn edge_cut(&self, parts: &[u32]) -> Result<u64> {
        self.validate()?;
        let n = self.num_vertices();
        if parts.len() != n {
            return Err(PartitionError::LengthMismatch {
                expected: n,
                found: parts.len(),
            });
        }
        let mut doubled: u64 = 0;
        for (u, row) in self.xadj.windows(2).enumerate() {
            let pu = parts[u];
            let (start, end) = (row[0] as usize, row[1] as usize);
            for (offset, &v) in self.adjncy[start..end].iter().enumerate() {
                if pu != parts[v as usize] {
                    doubled += self
                        .adjwgt
                        .as_ref()
                        .map_or(1_u64, |ew| u64::from(ew[start + offset]));
                }
            }
        }
        debug_assert_eq!(doubled % 2, 0);
        Ok(doubled / 2)
    }

    /// The summed vertex weight of each of `nparts` parts.
    ///
    /// Uses unit weight `1` per vertex when `vwgt` is `None`. Does not inspect `adjncy` or
    /// `adjwgt`. See [Distributed meshes] and the [Glossary] entry for *Imbalance*.
    ///
    /// # Errors
    ///
    /// - [`PartitionError::LengthMismatch`] if `xadj` is empty, `vwgt` (when `Some`) does not have
    ///   length `n`, `parts.len() != n`, or `nparts == 0` (`expected: 1, found: 0`).
    /// - [`PartitionError::TooLarge`] if `nparts` exceeds `i32::MAX` or a part sum overflows `u64`.
    /// - [`PartitionError::IndexOutOfRange`] if any entry of `parts` is `>= nparts`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_partition::{Graph, PartitionError};
    ///
    /// let g = Graph {
    ///     xadj: vec![0, 1, 2, 2],
    ///     adjncy: vec![1, 0],
    ///     vwgt: Some(vec![3, 5, 2]),
    ///     adjwgt: None,
    /// };
    /// assert_eq!(g.part_weights(&[0, 1, 0], 3)?, [5, 5, 0]);
    /// # Ok::<(), PartitionError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    /// [Glossary]: https://tetracl.github.io/tetraloma/glossary.html
    pub fn part_weights(&self, parts: &[u32], nparts: usize) -> Result<Vec<u64>> {
        let mismatch = |expected, found| Err(PartitionError::LengthMismatch { expected, found });
        if self.xadj.is_empty() {
            return mismatch(1, 0);
        }
        let n = self.xadj.len() - 1;
        if let Some(vwgt) = &self.vwgt
            && vwgt.len() != n
        {
            return mismatch(n, vwgt.len());
        }
        if parts.len() != n {
            return mismatch(n, parts.len());
        }
        if nparts == 0 {
            return mismatch(1, 0);
        }
        if i32::try_from(nparts).is_err() {
            return Err(PartitionError::TooLarge);
        }
        let mut weights = vec![0_u64; nparts];
        for (i, &p) in parts.iter().enumerate() {
            let idx = p as usize;
            if idx >= nparts {
                return Err(PartitionError::IndexOutOfRange {
                    index: idx,
                    len: nparts,
                });
            }
            let w = self.vwgt.as_ref().map_or(1_u64, |vw| u64::from(vw[i]));
            weights[idx] = weights[idx]
                .checked_add(w)
                .ok_or(PartitionError::TooLarge)?;
        }
        Ok(weights)
    }
}

/// Multiset symmetry and equal reverse edge weight check in `O(n + m log d)`: buckets backward
/// edges `(v < u)` by their smaller end `v`, then compares each bucket against row `a`'s forward
/// edges `(v > a)`. When `sort_bwd` is `false` (unweighted), each backward bucket is already
/// sorted because `u` visits `0..n` in ascending order.
fn check_symmetry<T: Copy + Default + Ord>(
    xadj: &[u32],
    adjncy: &[u32],
    bwd_counts: &[u32],
    bwd_total: usize,
    sort_bwd: bool,
    name: &'static str,
    mut entry: impl FnMut(u32, usize) -> T,
) -> Result<()> {
    let n = bwd_counts.len();
    let mut bwd_offsets = Vec::with_capacity(n + 1);
    let mut acc: usize = 0;
    bwd_offsets.push(0);
    for &c in bwd_counts {
        acc += c as usize;
        bwd_offsets.push(acc);
    }
    debug_assert_eq!(acc, bwd_total);

    let mut next = bwd_offsets[..n].to_vec();
    let mut bwd_buf = vec![T::default(); bwd_total];
    for (u, row) in xadj.windows(2).enumerate() {
        let u_u32 = u as u32;
        let (start, end) = (row[0] as usize, row[1] as usize);
        for (offset, &v) in adjncy[start..end].iter().enumerate() {
            if v < u_u32 {
                let slot = &mut next[v as usize];
                bwd_buf[*slot] = entry(u_u32, start + offset);
                *slot += 1;
            }
        }
    }

    let mut fwd_buf = Vec::new();
    for (a, row) in xadj.windows(2).enumerate() {
        let a_u32 = a as u32;
        fwd_buf.clear();
        let (start, end) = (row[0] as usize, row[1] as usize);
        for (offset, &v) in adjncy[start..end].iter().enumerate() {
            if v > a_u32 {
                fwd_buf.push(entry(v, start + offset));
            }
        }
        let bwd = &mut bwd_buf[bwd_offsets[a]..bwd_offsets[a + 1]];
        if fwd_buf.len() != bwd.len() {
            return Err(PartitionError::PartitionerFailed { name, code: -3 });
        }
        fwd_buf.sort_unstable();
        if sort_bwd {
            bwd.sort_unstable();
        }
        if fwd_buf.as_slice() != bwd {
            return Err(PartitionError::PartitionerFailed { name, code: -3 });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::tests::Rng;
    use proptest::prelude::*;

    fn g_raw(xadj: &[u32], adjncy: &[u32]) -> Graph {
        g_w(xadj, adjncy, None, None)
    }

    fn g_w(xadj: &[u32], adjncy: &[u32], vwgt: Option<&[u32]>, adjwgt: Option<&[u32]>) -> Graph {
        Graph {
            xadj: xadj.to_vec(),
            adjncy: adjncy.to_vec(),
            vwgt: vwgt.map(<[u32]>::to_vec),
            adjwgt: adjwgt.map(<[u32]>::to_vec),
        }
    }

    fn random_edges(n: usize, deg: usize, weighted_e: bool, rng: &mut Rng) -> Vec<(u32, u32, u32)> {
        let mut edges = Vec::new();
        if n >= 2 {
            for _ in 0..deg * n / 2 {
                let u = rng.below(n as u64) as u32;
                let raw_v = rng.below(n as u64 - 1) as u32;
                let v = if raw_v >= u { raw_v + 1 } else { raw_v };
                let w = if weighted_e {
                    rng.below(17) as u32 + 1
                } else {
                    1
                };
                edges.push((u, v, w));
            }
        }
        edges
    }

    fn from_undirected(
        n: usize,
        edges: &[(u32, u32, u32)],
        vwgt: Option<Vec<u32>>,
        weighted_e: bool,
        rng: &mut Rng,
    ) -> Graph {
        let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        for &(u, v, w) in edges {
            rows[u as usize].push((v, w));
            rows[v as usize].push((u, w));
        }
        for row in &mut rows {
            for i in (1..row.len()).rev() {
                row.swap(i, rng.below(i as u64 + 1) as usize);
            }
        }
        let mut xadj = Vec::with_capacity(n + 1);
        let mut adjncy = Vec::with_capacity(edges.len() * 2);
        let mut adjwgt = weighted_e.then(|| Vec::with_capacity(edges.len() * 2));
        xadj.push(0);
        for row in rows {
            for (v, w) in row {
                adjncy.push(v);
                if let Some(ew) = &mut adjwgt {
                    ew.push(w);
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

    #[test]
    fn num_vertices_and_valid_graphs() {
        assert_eq!(g_raw(&[], &[]).num_vertices(), 0);
        assert_eq!(g_raw(&[0], &[]).num_vertices(), 0);
        assert_eq!(g_raw(&[0, 1, 2, 2], &[1, 0]).num_vertices(), 3);

        let half = (i32::MAX as u32) / 2;
        let cases = [
            g_raw(&[0], &[]),
            g_w(&[0], &[], Some(&[]), Some(&[])),
            g_w(&[0; 5], &[], Some(&[0; 4]), None),
            g_w(
                &[0, 1, 3, 5, 6],
                &[1, 0, 2, 1, 3, 2],
                Some(&[3, 0, 5, 1]),
                Some(&[2, 2, 7, 7, 1, 1]),
            ),
            g_raw(&[0, 2, 4], &[1, 1, 0, 0]),
            g_w(&[0, 2, 4], &[1, 1, 0, 0], None, Some(&[3, 5, 5, 3])),
            g_w(
                &[0, 1, 2],
                &[1, 0],
                Some(&[i32::MAX as u32, 0]),
                Some(&[half, half]),
            ),
        ];
        for g in &cases {
            assert!(g.validate().is_ok());
            assert!(g.validate_with_name("multilevel").is_ok());
        }
    }

    #[test]
    fn invalid_graphs_return_expected_errors() {
        let half_over = (i32::MAX as u32) / 2 + 1;
        assert!(matches!(
            g_raw(&[], &[]).validate(),
            Err(PartitionError::LengthMismatch {
                expected: 1,
                found: 0
            })
        ));
        for g in [
            g_raw(&[1, 1], &[0]),
            g_raw(&[0, 2, 1], &[1]),
            g_raw(&[0, 1, 2], &[1]),
            g_w(&[0, 1, 2], &[1, 0], Some(&[1]), None),
            g_w(&[0, 1, 2], &[1, 0], None, Some(&[1])),
        ] {
            assert!(matches!(
                g.validate(),
                Err(PartitionError::LengthMismatch { .. })
            ));
        }
        for g in [
            g_w(&[0, 1, 2], &[1, 0], Some(&[i32::MAX as u32, 1]), None),
            g_w(&[0, 1, 2], &[1, 0], Some(&[u32::MAX, 0]), None),
            g_w(&[0, 1, 2], &[1, 0], None, Some(&[0, 0])),
            g_w(&[0, 1, 2], &[1, 0], None, Some(&[1, 0])),
            g_w(&[0, 1, 2], &[1, 0], None, Some(&[half_over, half_over])),
        ] {
            assert!(matches!(g.validate(), Err(PartitionError::TooLarge)));
        }
        assert!(matches!(
            g_raw(&[0, 1, 1], &[2]).validate(),
            Err(PartitionError::IndexOutOfRange { index: 2, len: 2 })
        ));

        let check_code = |g: &Graph, want: i32| {
            assert!(matches!(
                g.validate(),
                Err(PartitionError::PartitionerFailed { name: "graph", code }) if code == want
            ));
            assert!(matches!(
                g.validate_with_name("multilevel"),
                Err(PartitionError::PartitionerFailed { name: "multilevel", code }) if code == want
            ));
        };
        check_code(&g_raw(&[0, 1, 1], &[0]), -2);
        for g in [
            g_raw(&[0, 1, 1], &[1]),
            g_raw(&[0, 2, 3, 4, 6], &[1, 1, 0, 3, 2, 2]),
            g_raw(&[0, 1, 2, 2], &[2, 0]),
            g_raw(&[0, 2, 3], &[1, 1, 0]),
            g_w(&[0, 1, 2], &[1, 0], None, Some(&[2, 3])),
            g_w(&[0, 2, 4], &[1, 1, 0, 0], None, Some(&[2, 5, 2, 2])),
        ] {
            check_code(&g, -3);
        }
    }

    #[test]
    fn edge_cut_and_part_weights_exactness_and_errors() {
        assert_eq!(g_raw(&[0], &[]).edge_cut(&[]).unwrap(), 0);
        assert_eq!(g_raw(&[0], &[]).part_weights(&[], 3).unwrap(), [0, 0, 0]);

        let g = g_w(
            &[0, 1, 4, 7, 8],
            &[1, 0, 2, 2, 1, 1, 3, 2],
            Some(&[3, 0, 5, 2]),
            Some(&[10, 10, 3, 5, 5, 3, 7, 7]),
        );
        assert_eq!(g.edge_cut(&[0, 0, 0, 0]).unwrap(), 0);
        assert_eq!(g.edge_cut(&[0, 0, 1, 1]).unwrap(), 8);
        assert_eq!(g.edge_cut(&[10, 42, 10, 42]).unwrap(), 25);
        assert_eq!(g.part_weights(&[0, 2, 0, 2], 4).unwrap(), [8, 0, 2, 0]);

        let unw = g_raw(&g.xadj, &g.adjncy);
        assert_eq!(unw.edge_cut(&[0, 0, 1, 1]).unwrap(), 2);
        assert_eq!(unw.part_weights(&[1, 1, 0, 1], 2).unwrap(), [1, 3]);
        // u64 accumulation handles sums exceeding u32::MAX.
        let big = g_w(&[0, 0, 0], &[], Some(&[u32::MAX, u32::MAX]), None);
        assert_eq!(
            big.part_weights(&[0, 0], 1).unwrap(),
            [2 * u64::from(u32::MAX)]
        );

        let is_lm = |e: PartitionError, exp, fnd| matches!(e, PartitionError::LengthMismatch { expected, found } if expected == exp && found == fnd);
        assert!(is_lm(unw.edge_cut(&[0, 1]).unwrap_err(), 4, 2));
        assert!(matches!(
            g_raw(&[0, 1, 1], &[1]).edge_cut(&[0, 1]),
            Err(PartitionError::PartitionerFailed {
                name: "graph",
                code: -3
            })
        ));
        assert!(is_lm(
            g_raw(&[], &[]).part_weights(&[], 1).unwrap_err(),
            1,
            0
        ));
        assert!(is_lm(
            g_w(&unw.xadj, &unw.adjncy, Some(&[1]), None)
                .part_weights(&[0; 4], 1)
                .unwrap_err(),
            4,
            1
        ));
        assert!(is_lm(unw.part_weights(&[0, 1], 2).unwrap_err(), 4, 2));
        assert!(is_lm(unw.part_weights(&[0; 4], 0).unwrap_err(), 1, 0));
        assert!(matches!(
            g_raw(&[0], &[]).part_weights(&[], i32::MAX as usize + 1),
            Err(PartitionError::TooLarge)
        ));
        assert!(matches!(
            unw.part_weights(&[0, 2, 0, 0], 2),
            Err(PartitionError::IndexOutOfRange { index: 2, len: 2 })
        ));
    }

    fn size_up_to_10k() -> impl Strategy<Value = usize> {
        prop_oneof![8 => 0_usize..64, 3 => 0_usize..1_000, 1 => 0_usize..=10_000]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn random_graphs_validate_metrics_and_perturbations(
            n in size_up_to_10k(),
            degree in 0_usize..8,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            nparts in 1_usize..=16,
            seed in any::<u64>(),
            kind in 0_u8..6,
        ) {
            let mut rng = Rng(seed);
            let edges = random_edges(n, degree, weighted_e, &mut rng);
            let vwgt = weighted_v.then(|| (0..n).map(|_| rng.below(100) as u32).collect::<Vec<_>>());
            let mut g = from_undirected(n, &edges, vwgt.clone(), weighted_e, &mut rng);

            prop_assert_eq!(g.num_vertices(), n);
            prop_assert!(g.validate().is_ok());

            let parts: Vec<u32> = (0..n).map(|_| rng.below(nparts as u64) as u32).collect();
            let want_cut: u64 = edges
                .iter()
                .filter(|&&(u, v, _)| parts[u as usize] != parts[v as usize])
                .map(|&(_, _, w)| u64::from(w))
                .sum();
            prop_assert_eq!(g.edge_cut(&parts).unwrap(), want_cut);

            let mut want_pw = vec![0_u64; nparts];
            for (i, &p) in parts.iter().enumerate() {
                want_pw[p as usize] += vwgt.as_ref().map_or(1, |vw| u64::from(vw[i]));
            }
            prop_assert_eq!(g.part_weights(&parts, nparts).unwrap(), want_pw);

            if n < 2 || (kind >= 3 && g.adjncy.is_empty()) {
                return Ok(());
            }
            let u = rng.below(n as u64) as usize;
            let at = g.xadj[u + 1] as usize;
            let push_edge = |g: &mut Graph, target: u32, w: u32| {
                g.adjncy.insert(at, target);
                if let Some(ew) = &mut g.adjwgt {
                    ew.insert(at, w);
                }
                for x in &mut g.xadj[u + 1..] {
                    *x += 1;
                }
            };

            let bad = n as u32 + rng.below(5) as u32;
            match kind {
                0 => push_edge(&mut g, bad, 1),
                1 => push_edge(&mut g, u as u32, 1),
                2 => {
                    let raw_v = rng.below(n as u64 - 1) as u32;
                    push_edge(&mut g, if raw_v >= u as u32 { raw_v + 1 } else { raw_v }, 1);
                }
                3 | 4 => {
                    let idx = rng.below(g.adjncy.len() as u64) as usize;
                    let mut ew = g.adjwgt.unwrap_or_else(|| vec![1; g.adjncy.len()]);
                    ew[idx] = if kind == 3 { ew[idx] + 1 } else { 0 };
                    g.adjwgt = Some(ew);
                }
                _ => {
                    g.adjncy.pop();
                }
            }
            let e = g.validate();
            let ok = match kind {
                0 => matches!(e, Err(PartitionError::IndexOutOfRange { index, len }) if index == bad as usize && len == n),
                1 => matches!(e, Err(PartitionError::PartitionerFailed { name: "graph", code: -2 })),
                2 | 3 => matches!(e, Err(PartitionError::PartitionerFailed { name: "graph", code: -3 })),
                4 => matches!(e, Err(PartitionError::TooLarge)),
                _ => matches!(e, Err(PartitionError::LengthMismatch { .. })),
            };
            prop_assert!(ok, "kind {kind} produced unexpected result {e:?}");
        }
    }
}
