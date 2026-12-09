//! The rank-0 path of `Multilevel`, `Metis` and `Scotch` (ADR-0029, item 7; ADR-0086): the graph
//! gathered on rank 0 by `all_to_all_v` with counts to rank 0 only, the destinations scattered
//! back the same way, checked narrowing to an index type, and Listing G1's hidden hooks
//! [`gather_graph`] and [`scatter_parts`].

#[cfg(any(
    feature = "metis",
    feature = "scotch",
    feature = "ptscotch",
    feature = "parmetis"
))]
use std::sync::Mutex;

use tetraloma_comm::{CommDyn, CommExt, agree};

use crate::graph::{
    Checked, DistGraph, fits_message, local_weights, scale_weights, validate_unscaled_weights,
};
use crate::{Graph, PartitionError, Result};

/// Held around every library call that uses process-global random state (GKlib's, Scotch's),
/// so that seeding and partitioning are not interleaved when test threads or `ThreadComm` ranks
/// partition concurrently (ADR-0029, item 8).
#[cfg(any(
    feature = "metis",
    feature = "scotch",
    feature = "ptscotch",
    feature = "parmetis"
))]
pub(crate) static RANDOM_STATE: Mutex<()> = Mutex::new(());

/// The whole graph in CSR form, on rank 0.
#[cfg_attr(not(any(feature = "metis", feature = "scotch")), allow(dead_code))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Csr {
    /// Row offsets; N + 1 entries.
    pub xadj: Vec<i64>,
    /// Global neighbour ids.
    pub adjncy: Vec<i64>,
    /// Vertex weights (unit weights on ranks with `vwgt: None`); `None` if no rank has weights.
    pub vwgt: Option<Vec<i64>>,
}

/// Counts that send `len` values to rank 0 only.
fn to_root(comm: &dyn CommDyn, len: usize) -> Vec<usize> {
    let mut counts = vec![0; comm.size()];
    counts[0] = len;
    counts
}

/// The graph `g`, which passed [`validate`](crate::graph::validate) as `checked`, gathered on
/// rank 0: `Some` there, `None` on the other ranks. Collective; the result is agreed.
///
/// # Errors
///
/// `MessageTooLarge` on every rank if N or the edge count exceeds `i32::MAX` (rank 0 would
/// receive more than one MPI message holds; every rank knows the totals, so no rank enters the
/// exchange); the errors of `CommExt::all_to_all_v`. Ranks without a local error return
/// `RemoteFailure`.
#[cfg_attr(not(any(feature = "metis", feature = "scotch")), allow(dead_code))]
pub(crate) fn gather_to_root(
    comm: &dyn CommDyn,
    g: &DistGraph,
    checked: &Checked,
) -> Result<Option<Csr>> {
    fits_message(checked.num_vertices)?;
    fits_message(checked.num_edges)?;
    let degrees: Vec<i64> = g.xadj.windows(2).map(|w| w[1] - w[0]).collect();
    // Every exchange runs on every rank; the errors are combined afterwards.
    let degrees = comm.all_to_all_v(&degrees, &to_root(comm, degrees.len()));
    let adjncy = comm.all_to_all_v(&g.adjncy, &to_root(comm, g.adjncy.len()));
    let vwgt =
        local_weights(g, checked.weighted).map(|w| comm.all_to_all_v(&w, &to_root(comm, w.len())));
    let local = (|| {
        let (degrees, _) = degrees?;
        let (adjncy, _) = adjncy?;
        let vwgt = vwgt.transpose()?.map(|(w, _)| w);
        if comm.rank() != 0 {
            return Ok(None);
        }
        let mut xadj = Vec::with_capacity(degrees.len() + 1);
        xadj.push(0_i64);
        for d in degrees {
            xadj.push(xadj[xadj.len() - 1] + d);
        }
        Ok(Some(Csr { xadj, adjncy, vwgt }))
    })();
    agree(comm, local)
}

/// The destinations of rank 0 (`parts`: one per global vertex, or the error of the library
/// call; `None` on the other ranks) sent back to the owning ranks by `vtxdist`; returns this
/// rank's destinations. Collective; the result is agreed.
///
/// # Errors
///
/// The error in `parts` on rank 0; `LengthMismatch` on rank 0 if `parts` is `None` there or
/// does not have `vtxdist[nranks]` entries; the errors of `CommExt::all_to_all_v`. Ranks without
/// a local error return `RemoteFailure`.
pub(crate) fn scatter_parts_i32(
    comm: &dyn CommDyn,
    vtxdist: &[i64],
    parts: Option<Result<Vec<i32>>>,
) -> Result<Vec<i32>> {
    let p = comm.size();
    let total = vtxdist[p];
    let root = if comm.rank() == 0 {
        match parts {
            Some(Ok(parts)) if parts.len() as i64 == total => Ok(parts),
            Some(Ok(parts)) => Err(PartitionError::LengthMismatch {
                expected: total as usize,
                found: parts.len(),
            }),
            Some(Err(e)) => Err(e),
            None => Err(PartitionError::LengthMismatch {
                expected: total as usize,
                found: 0,
            }),
        }
    } else {
        Ok(Vec::new())
    };
    // A failing rank 0 sends nothing; the other ranks then receive nothing.
    let (send, counts) = match &root {
        Ok(parts) if comm.rank() == 0 => (
            parts.as_slice(),
            vtxdist.windows(2).map(|w| (w[1] - w[0]) as usize).collect(),
        ),
        _ => (&[][..], vec![0; p]),
    };
    let received = comm
        .all_to_all_v(send, &counts)
        .map_err(PartitionError::from);
    agree(comm, root.and(received).map(|(mine, _)| mine))
}

/// `values` narrowed to the library's index type `T`; `TooLarge` if a value does not fit.
/// Not collective.
pub(crate) fn narrow<T: TryFrom<i64>>(values: &[i64]) -> Result<Vec<T>> {
    values
        .iter()
        .map(|&v| T::try_from(v).map_err(|_| PartitionError::TooLarge))
        .collect()
}

/// Gathers the already-validated graph `g` (`checked` from [`validate_unscaled_weights`]) on
/// rank 0 by narrowing local degrees and `adjncy` to `u32` before `all_to_all_v` (keeping `vwgt`
/// as `i64` for global [`scale_weights`]), and returns `Some(Graph)` on rank 0 and `None`
/// elsewhere. Collective; the result is agreed.
///
/// # Errors
///
/// `MessageTooLarge` on every rank if N or the edge count exceeds `i32::MAX` (every rank knows
/// the totals, so no rank enters the exchange); `TooLarge` if a local degree or `adjncy` entry
/// does not fit in `u32` or the gathered offsets overflow `u32`; the errors of
/// `CommExt::all_to_all_v`. Ranks without a local error return `RemoteFailure`.
pub(crate) fn gather_checked(
    comm: &dyn CommDyn,
    g: &DistGraph,
    checked: &Checked,
) -> Result<Option<Graph>> {
    fits_message(checked.num_vertices)?;
    fits_message(checked.num_edges)?;
    // Every exchange runs on every rank; a rank with a local narrowing error sends nothing, and
    // the errors are combined afterwards. Each narrowed send buffer is dropped before the next
    // allocation so rank 0 does not hold send buffers alongside later received buffers.
    let (degrees, degrees_ok) = {
        let send: Result<Vec<u32>> = g
            .xadj
            .windows(2)
            .map(|w| {
                w[1].checked_sub(w[0])
                    .and_then(|d| u32::try_from(d).ok())
                    .ok_or(PartitionError::TooLarge)
            })
            .collect();
        let slice = send.as_deref().unwrap_or(&[]);
        (
            comm.all_to_all_v(slice, &to_root(comm, slice.len())),
            send.map(|_| ()),
        )
    };
    let (adjncy, adjncy_ok) = {
        let send: Result<Vec<u32>> = narrow(&g.adjncy);
        let slice = send.as_deref().unwrap_or(&[]);
        (
            comm.all_to_all_v(slice, &to_root(comm, slice.len())),
            send.map(|_| ()),
        )
    };
    let vwgt =
        local_weights(g, checked.weighted).map(|w| comm.all_to_all_v(&w, &to_root(comm, w.len())));
    let local = (|| {
        degrees_ok?;
        adjncy_ok?;
        let (degrees, _) = degrees?;
        let (adjncy, _) = adjncy?;
        let vwgt = vwgt.transpose()?.map(|(w, _)| w);
        if comm.rank() != 0 {
            return Ok(None);
        }
        let mut xadj = Vec::with_capacity(degrees.len() + 1);
        xadj.push(0_u32);
        let mut acc = 0_u32;
        for d in degrees {
            acc = acc.checked_add(d).ok_or(PartitionError::TooLarge)?;
            xadj.push(acc);
        }
        let vwgt = vwgt.as_deref().map(scale_weights);
        Ok(Some(Graph {
            xadj,
            adjncy,
            vwgt,
            adjwgt: None,
        }))
    })();
    agree(comm, local)
}

// Design: section 33, Listing G1; dependency rule 7. Not part of the stable API.
/// Validates `g` under `name`, gathers it on rank 0 with scaled weights, and returns `Some` on
/// rank 0 and `None` elsewhere. Collective; the result is agreed. Not part of the stable API.
#[doc(hidden)]
pub fn gather_graph(
    comm: &dyn CommDyn,
    g: &DistGraph,
    nparts: usize,
    name: &'static str,
) -> Result<Option<Graph>> {
    let checked = validate_unscaled_weights(comm, g, nparts, name)?;
    gather_checked(comm, g, &checked)
}

// Design: section 33, Listing G1; dependency rule 7. Not part of the stable API.
/// Rank 0's parts, one per global vertex, sent to the owning ranks according to `vtxdist` (which
/// must come from a validated graph: `comm.size() + 1` non-decreasing entries from `0`, identical
/// on every rank). Only rank 0's `parts` argument is read; non-zero ranks' `parts` are ignored.
/// Collective; the result is agreed. Not part of the stable API.
#[doc(hidden)]
pub fn scatter_parts(
    comm: &dyn CommDyn,
    vtxdist: &[i64],
    parts: Option<Result<Vec<u32>>>,
) -> Result<Vec<i32>> {
    let parts = if comm.rank() == 0 {
        parts.map(|res| {
            res.and_then(|v| {
                v.into_iter()
                    .map(|p| i32::try_from(p).map_err(|_| PartitionError::TooLarge))
                    .collect()
            })
        })
    } else {
        None
    };
    scatter_parts_i32(comm, vtxdist, parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::tests::{from_rows, random_graph, rows_of, size, split};
    use crate::graph::{owner, scale_weights, validate};
    use proptest::prelude::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use tetraloma_comm::{DType, Neighbourhood, ReduceOp, Serial};
    use tetraloma_comm_testing::ThreadComm;

    struct RecordingComm {
        inner: Rc<dyn CommDyn>,
        exchanges: RefCell<Vec<(&'static str, usize, usize)>>,
    }

    impl RecordingComm {
        fn new(comm: &dyn CommDyn) -> Self {
            Self {
                inner: comm.duplicate(),
                exchanges: RefCell::new(Vec::new()),
            }
        }

        fn exchanges(&self) -> Vec<(&'static str, usize, usize)> {
            self.exchanges.borrow().clone()
        }

        fn payload_exchanges(&self) -> Vec<(&'static str, usize, usize)> {
            self.exchanges
                .borrow()
                .iter()
                .copied()
                .filter(|(dt, _, _)| *dt != "u64")
                .collect()
        }
    }

    fn dtype_tag(dtype: DType) -> &'static str {
        match dtype {
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U32 => "u32",
            DType::U64 => "u64",
            DType::F32 => "f32",
            DType::F64 => "f64",
        }
    }

    impl CommDyn for RecordingComm {
        fn rank(&self) -> usize {
            self.inner.rank()
        }
        fn size(&self) -> usize {
            self.inner.size()
        }
        fn barrier(&self) {
            self.inner.barrier();
        }
        fn all_reduce_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
            self.inner.all_reduce_bytes(buf, dtype, op);
        }
        fn exscan_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
            self.inner.exscan_bytes(buf, dtype, op);
        }
        fn all_to_all_v_bytes(
            &self,
            send: &[u8],
            send_counts: &[usize],
            recv: &mut [u8],
            recv_counts: &[usize],
            dtype: DType,
        ) -> tetraloma_comm::Result<()> {
            self.exchanges
                .borrow_mut()
                .push((dtype_tag(dtype), send.len(), recv.len()));
            self.inner
                .all_to_all_v_bytes(send, send_counts, recv, recv_counts, dtype)
        }
        fn neighbour_all_to_all_v_bytes(
            &self,
            nb: &Neighbourhood,
            send: &[u8],
            send_counts: &[usize],
            recv: &mut [u8],
            recv_counts: &[usize],
            dtype: DType,
        ) -> tetraloma_comm::Result<()> {
            self.inner
                .neighbour_all_to_all_v_bytes(nb, send, send_counts, recv, recv_counts, dtype)
        }
        fn duplicate(&self) -> Rc<dyn CommDyn> {
            self.inner.duplicate()
        }
    }

    fn round_trip(g: &DistGraph) -> Vec<i32> {
        let checked = validate(&Serial, g, 2, "test", i64::from(i32::MAX)).unwrap();
        let csr = gather_to_root(&Serial, g, &checked).unwrap().unwrap();
        assert_eq!(csr.xadj, g.xadj);
        assert_eq!(csr.adjncy, g.adjncy);
        assert_eq!(csr.vwgt, g.vwgt);
        // Destinations: the vertex id mod 2.
        let parts = (0..csr.xadj.len() as i32 - 1).map(|v| v % 2).collect();
        scatter_parts_i32(&Serial, &g.vtxdist, Some(Ok(parts))).unwrap()
    }

    #[test]
    fn gather_and_scatter_round_trip_on_one_rank() {
        let g = random_graph(7, 3, true, 1);
        assert_eq!(round_trip(&g), [0, 1, 0, 1, 0, 1, 0]);
        let unweighted = random_graph(5, 2, false, 2);
        assert_eq!(round_trip(&unweighted), [0, 1, 0, 1, 0]);
    }

    #[test]
    fn empty_graph_round_trips() {
        let g = DistGraph {
            vtxdist: vec![0, 0],
            xadj: vec![0],
            adjncy: vec![],
            vwgt: None,
        };
        assert!(round_trip(&g).is_empty());
    }

    #[test]
    fn scatter_reports_rank_zero_errors() {
        let vtxdist = [0, 3];
        assert!(matches!(
            scatter_parts_i32(&Serial, &vtxdist, Some(Ok(vec![0, 1]))).unwrap_err(),
            PartitionError::LengthMismatch {
                expected: 3,
                found: 2
            }
        ));
        assert!(matches!(
            scatter_parts_i32(&Serial, &vtxdist, None).unwrap_err(),
            PartitionError::LengthMismatch { .. }
        ));
        let failed = Err(PartitionError::PartitionerFailed {
            name: "test",
            code: 7,
        });
        assert!(matches!(
            scatter_parts_i32(&Serial, &vtxdist, Some(failed)).unwrap_err(),
            PartitionError::PartitionerFailed { code: 7, .. }
        ));
    }

    #[test]
    fn gather_refuses_more_than_one_message_holds() {
        let g = random_graph(2, 1, false, 3);
        let checked = Checked {
            num_edges: 1 << 31,
            ..validate(&Serial, &g, 1, "test", i64::MAX).unwrap()
        };
        assert!(matches!(
            gather_to_root(&Serial, &g, &checked).unwrap_err(),
            PartitionError::MessageTooLarge { count } if count == 1 << 31
        ));
    }

    #[test]
    fn narrowing_checks_every_value() {
        assert_eq!(
            narrow::<i32>(&[0, -5, i64::from(i32::MAX)]).unwrap(),
            [0, -5, i32::MAX]
        );
        assert!(matches!(
            narrow::<i32>(&[1, i64::from(i32::MAX) + 1]).unwrap_err(),
            PartitionError::TooLarge
        ));
        assert!(matches!(
            narrow::<i32>(&[i64::from(i32::MIN) - 1]).unwrap_err(),
            PartitionError::TooLarge
        ));
        assert_eq!(
            narrow::<i64>(&[i64::MIN, i64::MAX]).unwrap(),
            [i64::MIN, i64::MAX]
        );
        assert!(narrow::<i32>(&[]).unwrap().is_empty());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn narrowing_round_trips_iff_in_range(
            values in proptest::collection::vec(
                prop_oneof![
                    4 => i64::from(i32::MIN)..=i64::from(i32::MAX),
                    1 => any::<i64>(),
                ],
                0..64,
            ),
        ) {
            let fits = values.iter().all(|&v| i32::try_from(v).is_ok());
            match narrow::<i32>(&values) {
                Ok(n) => {
                    prop_assert!(fits);
                    prop_assert_eq!(n.into_iter().map(i64::from).collect::<Vec<_>>(), values);
                }
                Err(e) => {
                    prop_assert!(!fits);
                    prop_assert!(matches!(e, PartitionError::TooLarge));
                }
            }
        }

        #[test]
        fn random_graphs_round_trip(
            n in size(),
            degree in 0_usize..8,
            weighted in any::<bool>(),
            seed in any::<u64>(),
        ) {
            let g = random_graph(n, degree, weighted, seed);
            let parts = round_trip(&g);
            prop_assert_eq!(parts.len(), n);
            prop_assert!(parts.iter().enumerate().all(|(v, &d)| d == v as i32 % 2));
        }

        #[test]
        fn gather_graph_and_scatter_parts_round_trip_and_perturb_across_ranks(
            n in 0_usize..160,
            degree in 0_usize..6,
            seed in any::<u64>(),
            nranks in 1_usize..=4,
            cuts in proptest::collection::vec(0_usize..=160, 0..3),
            weight_mode in 0_u8..4,
            kind in 0_u8..5,
        ) {
            let mut g = random_graph(n, degree, weight_mode != 0, seed);
            if weight_mode == 2
                && let Some(w) = &mut g.vwgt
            {
                // Odd offset on vertex 0 prevents GCD from eliminating 10^15, so the
                // power-of-two shift runs across ranks whenever n >= 2.
                for (i, x) in w.iter_mut().enumerate() {
                    *x = (*x + 1) * 1_000_000_000_000_000 + i64::from(i == 0);
                }
            }
            let mut cuts: Vec<i64> = cuts.into_iter().take(nranks - 1).map(|c| c.min(n) as i64).collect();
            cuts.resize(nranks - 1, n as i64);
            cuts.sort_unstable();
            let vtxdist: Vec<i64> = [0].into_iter().chain(cuts).chain([n as i64]).collect();
            let mut locals = split(&g, &vtxdist);
            if weight_mode == 3 && nranks > 1 {
                for (r, local) in locals.iter_mut().enumerate() {
                    if r % 2 == 1 { local.vwgt = None; }
                }
            }
            let expected_vwgt = locals.iter().any(|l| l.vwgt.is_some()).then(|| {
                let raw: Vec<i64> = locals.iter().flat_map(|l| match &l.vwgt {
                    Some(w) => w.clone(),
                    None => vec![1; l.xadj.len() - 1],
                }).collect();
                scale_weights(&raw)
            });
            let per_rank = ThreadComm::run(nranks, |comm| {
                let local = &locals[comm.rank()];
                let gathered = gather_graph(&comm, local, nranks, "multilevel").unwrap();
                let parts_u32 = if comm.rank() == 0 {
                    let host = gathered.expect("rank 0 receives Some(Graph)");
                    host.validate().expect("gathered Graph must validate");
                    assert_eq!((host.num_vertices(), &host.vwgt, &host.adjwgt), (n, &expected_vwgt, &None));
                    Some(Ok((0..n as u32).map(|v| v % nranks as u32).collect()))
                } else {
                    assert!(gathered.is_none());
                    None
                };
                scatter_parts(&comm, &local.vtxdist, parts_u32).unwrap()
            });
            let flattened: Vec<i32> = per_rank.into_iter().flatten().collect();
            let want: Vec<i32> = (0..n as i32).map(|v| v % nranks as i32).collect();
            prop_assert_eq!(flattened, want);

            // Perturb and verify multi-rank `gather_graph` agrees with single-process `Graph::validate`.
            if n < 3 { return Ok(()); }
            let mut rows = rows_of(&g);
            let mut vwgt = g.vwgt.clone();
            let (u, v, w) = ((seed % n as u64) as usize, ((seed + 1) % n as u64) as usize, ((seed + 2) % n as u64) as usize);
            let fault_ranks: Vec<usize> = match kind {
                0 => {
                    let target = rows[u].first().copied().unwrap_or(v as i64);
                    rows[u].push(target);
                    vec![owner(&vtxdist, u as i64), owner(&vtxdist, target)]
                }
                1 => {
                    // Directed 3-cycle preserves every vertex's in_deg == out_deg while breaking multiset symmetry.
                    rows[u].push(v as i64);
                    rows[v].push(w as i64);
                    rows[w].push(u as i64);
                    vec![owner(&vtxdist, u as i64), owner(&vtxdist, v as i64), owner(&vtxdist, w as i64)]
                }
                2 => { rows[u].push(u as i64); vec![owner(&vtxdist, u as i64)] }
                3 => { rows[u].push(n as i64); vec![owner(&vtxdist, u as i64)] }
                _ => {
                    let mut weights = vwgt.unwrap_or_else(|| vec![1; n]);
                    weights[u] = -1;
                    vwgt = Some(weights);
                    vec![owner(&vtxdist, u as i64)]
                }
            };
            let min_fault = *fault_ranks.iter().min().unwrap();
            let bad = from_rows(&rows, vwgt);
            let bad_locals = split(&bad, &vtxdist);
            let matches_err = |e: &PartitionError, expected_name: &str| match kind {
                0 | 1 => matches!(e, PartitionError::PartitionerFailed { name, code: -3 } if *name == expected_name),
                2 => matches!(e, PartitionError::PartitionerFailed { name, code: -2 } if *name == expected_name),
                3 => matches!(e, PartitionError::IndexOutOfRange { index, len } if *index == n && *len == n),
                _ => matches!(e, PartitionError::TooLarge),
            };
            if kind < 4 {
                let host_bad = Graph {
                    xadj: bad.xadj.iter().map(|&x| x as u32).collect(),
                    adjncy: bad.adjncy.iter().map(|&x| x as u32).collect(),
                    vwgt: None,
                    adjwgt: None,
                };
                prop_assert!(matches_err(&host_bad.validate().unwrap_err(), "graph"));
            }
            ThreadComm::run(nranks, |comm| {
                let err = gather_graph(&comm, &bad_locals[comm.rank()], nranks, "multilevel").unwrap_err();
                if fault_ranks.contains(&comm.rank()) {
                    assert!(matches_err(&err, "multilevel"), "kind={kind} rank={} got {err:?}", comm.rank());
                } else {
                    assert!(matches!(err, PartitionError::RemoteFailure { rank } if rank == min_fault));
                }
            });
        }
    }

    // Named dependency-rule-7 unit test for `tetraloma_partition::gather_graph`.
    #[test]
    fn gather_graph_validates_scales_and_gathers_to_rank_zero() {
        let mut g = random_graph(8, 3, true, 17);
        g.vwgt = Some(vec![
            i64::MAX,
            i64::MAX - 1,
            0,
            i64::MAX - 2,
            10,
            20,
            30,
            40,
        ]);
        let want_xadj: Vec<u32> = g.xadj.iter().map(|&x| x as u32).collect();
        let want_adj: Vec<u32> = g.adjncy.iter().map(|&x| x as u32).collect();
        let want_w = scale_weights(g.vwgt.as_deref().unwrap());
        for vtxdist in [
            vec![0, 8],
            vec![0, 4, 8],
            vec![0, 0, 3, 3, 8],
            vec![0, 0, 0, 8],
        ] {
            let locals = split(&g, &vtxdist);
            ThreadComm::run(vtxdist.len() - 1, |comm| {
                let got = gather_graph(&comm, &locals[comm.rank()], 4, "multilevel").unwrap();
                if comm.rank() == 0 {
                    let host = got.expect("rank 0 receives Some(Graph)");
                    host.validate().unwrap();
                    assert_eq!((&host.xadj, &host.adjncy), (&want_xadj, &want_adj));
                    assert_eq!(
                        (host.vwgt.as_deref(), host.adjwgt),
                        (Some(&want_w[..]), None)
                    );
                } else {
                    assert!(got.is_none());
                }
            });
        }

        // Mixed `vwgt: Some` on rank 0 (large common factor) and `None` on rank 1 (unit weights).
        let mut mixed = split(&random_graph(4, 2, false, 99), &[0, 2, 4]);
        mixed[0].vwgt = Some(vec![100_000_000_000, 200_000_000_000]);
        mixed[1].vwgt = None;
        let want_mixed = scale_weights(&[100_000_000_000, 200_000_000_000, 1, 1]);
        ThreadComm::run(2, |comm| {
            let got = gather_graph(&comm, &mixed[comm.rank()], 2, "multilevel").unwrap();
            assert_eq!(
                got.map(|h| {
                    h.validate().unwrap();
                    h.vwgt
                }),
                (comm.rank() == 0).then_some(Some(want_mixed.clone()))
            );
        });

        // Empty graph across multiple ranks.
        let empty = DistGraph {
            vtxdist: vec![0, 0, 0, 0],
            xadj: vec![0],
            adjncy: vec![],
            vwgt: None,
        };
        ThreadComm::run(3, |comm| {
            let got = gather_graph(&comm, &empty, 1, "multilevel").unwrap();
            assert_eq!(
                got.map(|h| {
                    h.validate().unwrap();
                    (h.num_vertices(), h.vwgt)
                }),
                (comm.rank() == 0).then_some((0, None))
            );
        });

        // Parallel-edge multiplicity asymmetry rejected with code -3, including rank-local
        // asymmetry on rank 1 only (rank 0 receives RemoteFailure { rank: 1 }).
        let asym = DistGraph {
            vtxdist: vec![0, 3],
            xadj: vec![0, 0, 2, 3],
            adjncy: vec![2, 2, 1],
            vwgt: None,
        };
        assert!(matches!(
            gather_graph(&Serial, &asym, 2, "custom"),
            Err(PartitionError::PartitionerFailed {
                name: "custom",
                code: -3
            })
        ));
        let asym_parts = split(&asym, &[0, 1, 3]);
        ThreadComm::run(2, |comm| {
            let err = gather_graph(&comm, &asym_parts[comm.rank()], 2, "custom").unwrap_err();
            if comm.rank() == 1 {
                assert!(matches!(
                    err,
                    PartitionError::PartitionerFailed {
                        name: "custom",
                        code: -3
                    }
                ));
            } else {
                assert!(matches!(err, PartitionError::RemoteFailure { rank: 1 }));
            }
        });

        // Error on a non-zero rank only (negative weight on rank 2) is agreed across ranks.
        let mut bad_w = split(&random_graph(6, 2, true, 5), &[0, 2, 4, 6]);
        bad_w[2].vwgt = Some(vec![1, -5]);
        ThreadComm::run(3, |comm| {
            let err = gather_graph(&comm, &bad_w[comm.rank()], 2, "multilevel").unwrap_err();
            assert!(if comm.rank() == 2 {
                matches!(err, PartitionError::TooLarge)
            } else {
                matches!(err, PartitionError::RemoteFailure { rank: 2 })
            });
        });
    }

    // Named dependency-rule-7 unit test for `tetraloma_partition::scatter_parts`.
    #[test]
    fn scatter_parts_narrows_and_scatters_from_rank_zero() {
        let vtxdist = [0_i64, 0, 2, 2, 5];
        let global_parts = vec![0_u32, 3, i32::MAX as u32, 1, 2];
        let per_rank = ThreadComm::run(4, |comm| {
            let input = (comm.rank() == 0).then(|| Ok(global_parts.clone()));
            scatter_parts(&comm, &vtxdist, input).unwrap()
        });
        assert_eq!(
            per_rank,
            vec![vec![], vec![0, 3], vec![], vec![i32::MAX, 1, 2]]
        );

        // Rank-0 errors (u32 > i32::MAX, wrong length, None, Some(Err)) agree across ranks.
        let check_root_err = |nranks,
                              vtxdist: &[i64],
                              root: Option<Result<Vec<u32>>>,
                              ok: fn(&PartitionError) -> bool| {
            ThreadComm::run(nranks, |comm| {
                let input = if comm.rank() == 0 { root.clone() } else { None };
                let err = scatter_parts(&comm, vtxdist, input).unwrap_err();
                assert!(if comm.rank() == 0 {
                    ok(&err)
                } else {
                    matches!(err, PartitionError::RemoteFailure { rank: 0 })
                });
            });
        };
        check_root_err(
            3,
            &[0, 1, 2, 3],
            Some(Ok(vec![0, i32::MAX as u32 + 1, 2])),
            |e| matches!(e, PartitionError::TooLarge),
        );
        check_root_err(2, &[0, 1, 3], Some(Ok(vec![0])), |e| {
            matches!(
                e,
                PartitionError::LengthMismatch {
                    expected: 3,
                    found: 1
                }
            )
        });
        check_root_err(2, &[0, 1, 3], None, |e| {
            matches!(
                e,
                PartitionError::LengthMismatch {
                    expected: 3,
                    found: 0
                }
            )
        });
        check_root_err(
            2,
            &[0, 1, 3],
            Some(Err(PartitionError::PartitionerFailed {
                name: "multilevel",
                code: -2,
            })),
            |e| {
                matches!(
                    e,
                    PartitionError::PartitionerFailed {
                        name: "multilevel",
                        code: -2
                    }
                )
            },
        );
    }

    #[test]
    fn gather_checked_exchanges_degrees_and_adjncy_as_u32_and_vwgt_as_i64() {
        let mut g = random_graph(10, 3, true, 42);
        g.vwgt = Some(vec![i64::MAX, i64::MAX - 1, 0, 10, 20, 30, 40, 50, 60, 70]);
        let vtxdist = [0_i64, 0, 4, 10];
        let locals = split(&g, &vtxdist);
        let total_n = g.xadj.len() - 1;
        let total_m = g.adjncy.len();

        // Weighted multi-rank gather: degrees (u32), adjncy (u32), vwgt (i64).
        ThreadComm::run(3, |comm| {
            let local = &locals[comm.rank()];
            let checked = validate_unscaled_weights(&comm, local, 4, "multilevel").unwrap();
            let rec = RecordingComm::new(&comm);
            let got = gather_checked(&rec, local, &checked).unwrap();
            let local_n = local.xadj.len() - 1;
            let local_m = local.adjncy.len();
            let (recv_n, recv_m) = if comm.rank() == 0 {
                (total_n, total_m)
            } else {
                (0, 0)
            };
            assert_eq!(
                rec.payload_exchanges(),
                vec![
                    ("u32", local_n * 4, recv_n * 4),
                    ("u32", local_m * 4, recv_m * 4),
                    ("i64", local_n * 8, recv_n * 8),
                ]
            );
            if comm.rank() == 0 {
                let host = got.expect("rank 0 receives Some(Graph)");
                host.validate().unwrap();
                assert_eq!(
                    host.xadj,
                    g.xadj.iter().map(|&x| x as u32).collect::<Vec<_>>()
                );
                assert_eq!(
                    host.adjncy,
                    g.adjncy.iter().map(|&x| x as u32).collect::<Vec<_>>()
                );
                assert_eq!(
                    host.vwgt.as_deref(),
                    Some(scale_weights(g.vwgt.as_deref().unwrap()).as_slice())
                );
            } else {
                assert!(got.is_none());
            }
        });

        // Unweighted multi-rank gather: only degrees (u32) and adjncy (u32), no vwgt exchange.
        let unw = DistGraph { vwgt: None, ..g };
        let unw_locals = split(&unw, &vtxdist);
        ThreadComm::run(3, |comm| {
            let local = &unw_locals[comm.rank()];
            let checked = validate_unscaled_weights(&comm, local, 2, "multilevel").unwrap();
            let rec = RecordingComm::new(&comm);
            let got = gather_checked(&rec, local, &checked).unwrap();
            let local_n = local.xadj.len() - 1;
            let local_m = local.adjncy.len();
            let (recv_n, recv_m) = if comm.rank() == 0 {
                (total_n, total_m)
            } else {
                (0, 0)
            };
            assert_eq!(
                rec.payload_exchanges(),
                vec![
                    ("u32", local_n * 4, recv_n * 4),
                    ("u32", local_m * 4, recv_m * 4),
                ]
            );
            assert_eq!(got.map(|h| h.vwgt), (comm.rank() == 0).then_some(None));
        });
    }

    #[test]
    fn gather_checked_rejects_oversized_counts_and_narrowing_overflows() {
        let g = random_graph(4, 2, false, 7);
        let valid = validate_unscaled_weights(&Serial, &g, 2, "multilevel").unwrap();

        // MessageTooLarge before any exchange when num_vertices or num_edges exceeds i32::MAX.
        for bad_checked in [
            Checked {
                num_vertices: 1 << 31,
                ..valid
            },
            Checked {
                num_edges: 1 << 31,
                ..valid
            },
        ] {
            let rec = RecordingComm::new(&Serial);
            assert!(matches!(
                gather_checked(&rec, &g, &bad_checked).unwrap_err(),
                PartitionError::MessageTooLarge { count } if count == 1 << 31
            ));
            assert!(rec.exchanges().is_empty());
        }

        // Local narrowing failure on rank 0 or a non-zero rank agrees without deadlocking.
        for bad_rank in [0_usize, 1] {
            let mut bad_adj = split(&g, &[0, 2, 4]);
            bad_adj[bad_rank].adjncy.push(i64::from(u32::MAX) + 1);
            ThreadComm::run(2, |comm| {
                let err = gather_checked(&comm, &bad_adj[comm.rank()], &valid).unwrap_err();
                assert!(if comm.rank() == bad_rank {
                    matches!(err, PartitionError::TooLarge)
                } else {
                    matches!(err, PartitionError::RemoteFailure { rank } if rank == bad_rank)
                });
            });
        }

        let mut bad_deg = split(&g, &[0, 2, 4]);
        bad_deg[1].xadj = vec![0, 5, 2]; // negative degree
        ThreadComm::run(2, |comm| {
            let err = gather_checked(&comm, &bad_deg[comm.rank()], &valid).unwrap_err();
            assert!(if comm.rank() == 1 {
                matches!(err, PartitionError::TooLarge)
            } else {
                matches!(err, PartitionError::RemoteFailure { rank: 1 })
            });
        });

        // Rank-0 prefix-sum overflow agrees as TooLarge on rank 0 and RemoteFailure on rank 1.
        let huge_deg = DistGraph {
            vtxdist: vec![0, 1, 2],
            xadj: vec![0, 1_i64 << 31],
            adjncy: vec![],
            vwgt: None,
        };
        let fake = Checked {
            begin: 0,
            end: 1,
            num_vertices: 2,
            num_edges: 0,
            weighted: false,
        };
        ThreadComm::run(2, |comm| {
            let err = gather_checked(&comm, &huge_deg, &fake).unwrap_err();
            assert!(if comm.rank() == 0 {
                matches!(err, PartitionError::TooLarge)
            } else {
                matches!(err, PartitionError::RemoteFailure { rank: 0 })
            });
        });
    }
}
