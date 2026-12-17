// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
//! `DeviceGraph` and `Quality`.

use std::borrow::Cow;
use std::rc::Rc;

use tetraloma_device::{Client, DeviceBuffer};
use tetraloma_parallel::{CommDyn, IndexMap, Serial};
use tetraloma_partition::Graph;

use crate::{GraphError, Result};

// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
/// Edge cut, each edge counted once, and the weight of every part, in scaled weights.
///
/// See [Distributed meshes] and [Glossary].
///
/// # Example
///
/// ```
/// use tetraloma_graph::Quality;
///
/// let quality = Quality { edge_cut: 4, part_weights: vec![10, 12] };
/// assert_eq!(quality.edge_cut, 4);
/// assert_eq!(quality.part_weights, [10, 12]);
/// ```
///
/// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
/// [Glossary]: https://tetracl.github.io/tetraloma/glossary.html
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quality {
    /// Total weight of edges whose endpoints lie in different parts, each undirected edge counted
    /// once.
    pub edge_cut: u64,
    /// Total vertex weight of each part `0..nparts`.
    pub part_weights: Vec<u64>,
}

// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
/// One rank's rows of a symmetric, weighted graph on a compute device.
///
/// Local vertices are ordered owned first, then ghosts, matching [`index_map`](Self::index_map).
/// Each row stores `(neighbour, weight)` pairs interleaved in device memory, with positive `u32`
/// edge weights and non-negative `u32` vertex weights. Parallel edges in a host [`Graph`] are
/// merged on upload so the stored graph is simple. See [Distributed meshes] and [Host–device
/// transfers].
///
/// # Example
///
/// ```
/// use tetraloma_graph::{DeviceGraph, GraphError};
/// use tetraloma_partition::Graph;
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// // Path 0 - 1 - 2 with edge weights 4 and 7.
/// let g = Graph {
///     xadj: vec![0, 1, 3, 4],
///     adjncy: vec![1, 0, 2, 1],
///     vwgt: None,
///     adjwgt: Some(vec![4, 4, 7, 7]),
/// };
/// let dg = DeviceGraph::from_graph(&client, &g)?;
/// assert_eq!(dg.index_map().owned_range(), (0, 3));
/// # Ok::<(), GraphError>(())
/// ```
///
/// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
/// [Host–device transfers]: https://tetracl.github.io/tetraloma/devices.html#hostdevice-transfers
pub struct DeviceGraph {
    client: Client,
    comm: Rc<dyn CommDyn>,
    index_map: IndexMap,
    offsets: DeviceBuffer<u32>,
    edges: DeviceBuffer<u32>,
    vwgt: DeviceBuffer<u32>,
    global_ids: DeviceBuffer<u32>,
    total_weight: u64,
    num_edges: usize,
}

impl DeviceGraph {
    // Design: "Multilevel partitioning on devices", Layout; ADR-0090.
    /// Uploads a single-process [`Graph`] to `client`. Not collective.
    ///
    /// Validates `g` with [`Graph::validate`], merges any parallel edges within each row by
    /// summing their weights (leaving simple graphs in their input row order), and uploads the
    /// row offsets, interleaved `(neighbour, weight)` pairs, vertex weights (unit `1` when
    /// `g.vwgt` is `None`) and global vertex ids `0..n` to `client`. See [Distributed meshes] and
    /// [Host–device transfers].
    ///
    /// # Errors
    ///
    /// - Any validation error returned by [`Graph::validate`] (converted from
    ///   [`PartitionError`](tetraloma_partition::PartitionError)).
    /// - [`GraphError::AllocationTooLarge`] if any uploaded buffer exceeds the device's
    ///   `max_page_size`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_graph::{DeviceGraph, GraphError};
    /// use tetraloma_partition::Graph;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let g = Graph {
    ///     xadj: vec![0, 1, 2],
    ///     adjncy: vec![1, 0],
    ///     vwgt: Some(vec![3, 5]),
    ///     adjwgt: Some(vec![2, 2]),
    /// };
    /// let dg = DeviceGraph::from_graph(&client, &g)?;
    /// assert_eq!(dg.index_map().num_owned(), 2);
    /// # Ok::<(), GraphError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    /// [Host–device transfers]: https://tetracl.github.io/tetraloma/devices.html#hostdevice-transfers
    pub fn from_graph(client: &Client, g: &Graph) -> Result<DeviceGraph> {
        g.validate()?;
        let n = g.num_vertices();
        let mut offsets_host = Vec::with_capacity(n + 1);
        offsets_host.push(0_u32);
        let max_edge_words = g.adjncy.len().checked_mul(2).ok_or(GraphError::TooLarge)?;
        let mut edges_host = Vec::with_capacity(max_edge_words);
        let mut slot = vec![u32::MAX; n];

        for u in 0..n {
            let row_start_in = g.xadj[u] as usize;
            let row_end_in = g.xadj[u + 1] as usize;
            let row_start_out = edges_host.len();
            for idx in row_start_in..row_end_in {
                let v = g.adjncy[idx];
                let w = g.adjwgt.as_ref().map_or(1_u32, |ew| ew[idx]);
                let existing = slot[v as usize];
                if existing == u32::MAX {
                    let pair_idx = (edges_host.len() / 2) as u32;
                    slot[v as usize] = pair_idx;
                    edges_host.push(v);
                    edges_host.push(w);
                } else {
                    edges_host[2 * existing as usize + 1] += w;
                }
            }
            let mut wdeg: u64 = 0;
            for &[v, w] in edges_host[row_start_out..].as_chunks::<2>().0 {
                slot[v as usize] = u32::MAX;
                wdeg += u64::from(w);
            }
            debug_assert!(wdeg <= i32::MAX as u64);
            offsets_host.push((edges_host.len() / 2) as u32);
        }

        let (vwgt_host, total_weight): (Cow<'_, [u32]>, u64) = match &g.vwgt {
            Some(w) => (Cow::Borrowed(w), w.iter().map(|&x| u64::from(x)).sum()),
            None => (Cow::Owned(vec![1_u32; n]), n as u64),
        };
        let global_ids_host: Vec<u32> = (0..n as u32).collect();
        let num_edges = edges_host.len() / 2;

        let offsets = DeviceBuffer::from_host(client, &offsets_host)?;
        let edges = DeviceBuffer::from_host(client, &edges_host)?;
        let vwgt = DeviceBuffer::from_host(client, &vwgt_host)?;
        let global_ids = DeviceBuffer::from_host(client, &global_ids_host)?;
        let index_map = IndexMap::new(&Serial, n)?;
        let comm: Rc<dyn CommDyn> = Rc::new(Serial);

        Ok(DeviceGraph {
            client: client.clone(),
            comm,
            index_map,
            offsets,
            edges,
            vwgt,
            global_ids,
            total_weight,
            num_edges,
        })
    }

    /// Vertex index map of this graph, describing its owned vertices and any ghosts.
    ///
    /// See [Index maps](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_graph::{DeviceGraph, GraphError};
    /// use tetraloma_partition::Graph;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let g = Graph { xadj: vec![0, 1, 2], adjncy: vec![1, 0], vwgt: None, adjwgt: None };
    /// let dg = DeviceGraph::from_graph(&client, &g)?;
    /// assert_eq!((dg.index_map().num_owned(), dg.index_map().num_ghosts()), (2, 0));
    /// # Ok::<(), GraphError>(())
    /// ```
    pub fn index_map(&self) -> &IndexMap {
        &self.index_map
    }

    // Design: "Multilevel partitioning on devices", Quality & Limits; ADR-0086, ADR-0090.
    /// Edge cut and part weights of `parts` (one part id in `0..nparts` per local vertex), summed
    /// over the ranks. Collective.
    ///
    /// Computes the cut weight across owned rows on the device (counting each undirected cut edge
    /// once) and sums each part's owned vertex weights. Use native buffers for a native graph
    /// or the graph's CubeCL server for both. This call reads back the range-check maximum, per-cube cut
    /// partials and per-part weights; empty graphs return zero edge cut and `vec![0; nparts]`
    /// without launching device kernels. See [Distributed meshes], [Host–device transfers] and
    /// [Glossary].
    ///
    /// # Errors
    ///
    /// - [`GraphError::LengthMismatch`] if `parts.len() != self.index_map().num_local()`, or if
    ///   `nparts == 0` (`expected: 1, found: 0`).
    /// - [`GraphError::TooLarge`] if `nparts > 4096` or a launch size exceeds device limits.
    /// - [`GraphError::IndexOutOfRange`] if any entry of `parts` is `>= nparts`.
    /// - [`GraphError::BackendMismatch`] if the graph and `parts` mix native and CubeCL storage,
    ///   or [`GraphError::Server`] with `ServerError::ForeignHandle` for different CubeCL servers.
    ///   This check also applies to empty graphs.
    /// - [`GraphError::AllocationTooLarge`], [`GraphError::Server`] or
    ///   [`GraphError::RemoteFailure`] on device or collective failure.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_graph::{DeviceGraph, GraphError, Quality};
    /// use tetraloma_partition::Graph;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// // Path 0 - 1 - 2 with vertex weights [3, 5, 2] and edge weights 4 and 7.
    /// let g = Graph {
    ///     xadj: vec![0, 1, 3, 4],
    ///     adjncy: vec![1, 0, 2, 1],
    ///     vwgt: Some(vec![3, 5, 2]),
    ///     adjwgt: Some(vec![4, 4, 7, 7]),
    /// };
    /// let dg = DeviceGraph::from_graph(&client, &g)?;
    /// let parts = DeviceBuffer::from_host(&client, &[0_u32, 1, 1])?;
    /// assert_eq!(
    ///     dg.quality(&parts, 2)?,
    ///     Quality { edge_cut: 4, part_weights: vec![3, 7] }
    /// );
    /// # Ok::<(), GraphError>(())
    /// ```
    ///
    /// [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
    /// [Host–device transfers]: https://tetracl.github.io/tetraloma/devices.html#hostdevice-transfers
    /// [Glossary]: https://tetracl.github.io/tetraloma/glossary.html
    pub fn quality(&self, parts: &DeviceBuffer<u32>, nparts: usize) -> Result<Quality> {
        crate::quality::quality(self, parts, nparts)
    }
}

#[allow(dead_code)] // Read by `testing` (feature-gated) and by coarsening in later tasks.
impl DeviceGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        client: Client,
        comm: Rc<dyn CommDyn>,
        index_map: IndexMap,
        offsets: DeviceBuffer<u32>,
        edges: DeviceBuffer<u32>,
        vwgt: DeviceBuffer<u32>,
        global_ids: DeviceBuffer<u32>,
        total_weight: u64,
        num_edges: usize,
    ) -> Self {
        debug_assert_eq!(offsets.len(), index_map.num_owned() + 1);
        debug_assert_eq!(edges.len(), num_edges * 2);
        debug_assert_eq!(vwgt.len(), index_map.num_local());
        debug_assert_eq!(global_ids.len(), index_map.num_local());
        DeviceGraph {
            client,
            comm,
            index_map,
            offsets,
            edges,
            vwgt,
            global_ids,
            total_weight,
            num_edges,
        }
    }

    pub(crate) fn client(&self) -> &Client {
        &self.client
    }

    pub(crate) fn comm(&self) -> &dyn CommDyn {
        self.comm.as_ref()
    }

    pub(crate) fn comm_rc(&self) -> Rc<dyn CommDyn> {
        Rc::clone(&self.comm)
    }

    pub(crate) fn offsets(&self) -> &DeviceBuffer<u32> {
        &self.offsets
    }

    pub(crate) fn edges(&self) -> &DeviceBuffer<u32> {
        &self.edges
    }

    pub(crate) fn vwgt(&self) -> &DeviceBuffer<u32> {
        &self.vwgt
    }

    pub(crate) fn global_ids(&self) -> &DeviceBuffer<u32> {
        &self.global_ids
    }

    pub(crate) fn num_edges(&self) -> usize {
        self.num_edges
    }

    pub(crate) fn total_weight(&self) -> u64 {
        self.total_weight
    }
}

#[cfg(test)]
mod tests {
    use tetraloma_device::testing::with_properties;
    use tetraloma_partition::Graph;
    use tetraloma_testing_base::test_client;

    use crate::testing::to_host_graph;
    use crate::{DeviceGraph, GraphError};

    fn g(xadj: &[u32], adjncy: &[u32], vwgt: Option<&[u32]>, adjwgt: Option<&[u32]>) -> Graph {
        Graph {
            xadj: xadj.to_vec(),
            adjncy: adjncy.to_vec(),
            vwgt: vwgt.map(<[u32]>::to_vec),
            adjwgt: adjwgt.map(<[u32]>::to_vec),
        }
    }

    #[test]
    fn from_graph_empty_and_isolated() {
        let client = test_client();

        let dg_empty = DeviceGraph::from_graph(&client, &g(&[0], &[], None, None)).unwrap();
        let im = dg_empty.index_map();
        assert_eq!(
            (
                im.num_owned(),
                im.num_ghosts(),
                im.size_global(),
                im.owned_range(),
                dg_empty.total_weight,
                dg_empty.num_edges,
            ),
            (0, 0, 0, (0, 0), 0, 0)
        );
        let h_empty = to_host_graph(&dg_empty).unwrap();
        assert!(h_empty.global_ids.is_empty());
        assert_eq!(h_empty.graph, g(&[0], &[], Some(&[]), Some(&[])));

        let iso_w = g(&[0; 5], &[], Some(&[3, 0, 5, 2]), None);
        let dg_iso = DeviceGraph::from_graph(&client, &iso_w).unwrap();
        assert_eq!(
            (
                dg_iso.index_map().owned_range(),
                dg_iso.index_map().num_ghosts(),
                dg_iso.total_weight,
                dg_iso.num_edges,
            ),
            ((0, 4), 0, 10, 0)
        );
        let h_iso = to_host_graph(&dg_iso).unwrap();
        assert_eq!(h_iso.global_ids, [0, 1, 2, 3]);
        assert_eq!(h_iso.graph, g(&[0; 5], &[], Some(&[3, 0, 5, 2]), Some(&[])));

        let dg_iso_u = DeviceGraph::from_graph(&client, &g(&[0, 0, 0], &[], None, None)).unwrap();
        assert_eq!(
            to_host_graph(&dg_iso_u).unwrap().graph.vwgt,
            Some(vec![1, 1])
        );
    }

    #[test]
    fn from_graph_simple_preserves_order_weighted_and_unweighted() {
        let client = test_client();
        let xadj = [0, 3, 5, 7, 8];
        let adjncy = [3, 1, 2, 2, 0, 0, 1, 0];
        let weighted = g(
            &xadj,
            &adjncy,
            Some(&[10, 20, 30, 40]),
            Some(&[7, 2, 5, 11, 2, 5, 11, 7]),
        );
        let dg = DeviceGraph::from_graph(&client, &weighted).unwrap();
        assert_eq!(dg.index_map().owned_range(), (0, 4));
        let host = to_host_graph(&dg).unwrap();
        assert_eq!((host.global_ids, host.graph), (vec![0, 1, 2, 3], weighted));

        let unweighted = g(&xadj, &adjncy, None, None);
        let host_u =
            to_host_graph(&DeviceGraph::from_graph(&client, &unweighted).unwrap()).unwrap();
        assert_eq!(
            host_u.graph,
            g(&xadj, &adjncy, Some(&[1; 4]), Some(&[1; 8]))
        );
    }

    #[test]
    fn from_graph_merges_parallel_edges() {
        let client = test_client();
        // {0, 2} weights {3, 4, 2} -> 9; {0, 1} -> 5; {1, 2} weights {6, 1} -> 7.
        let multi = g(
            &[0, 4, 7, 12],
            &[2, 1, 2, 2, 2, 0, 2, 0, 1, 0, 1, 0],
            Some(&[2, 3, 5]),
            Some(&[3, 5, 4, 2, 6, 5, 1, 2, 1, 4, 6, 3]),
        );
        let dg = DeviceGraph::from_graph(&client, &multi).unwrap();
        // Pin raw device layout directly: pair-unit offsets and interleaved [neighbour, weight].
        assert_eq!((dg.total_weight, dg.num_edges), (10, 6));
        assert_eq!(dg.offsets().to_host().unwrap(), [0, 2, 4, 6]);
        assert_eq!(
            dg.edges().to_host().unwrap(),
            [2, 9, 1, 5, 2, 7, 0, 5, 0, 9, 1, 7]
        );
        assert_eq!(dg.vwgt().to_host().unwrap(), [2, 3, 5]);
        assert_eq!(dg.global_ids().to_host().unwrap(), [0, 1, 2]);
        let host = to_host_graph(&dg).unwrap();
        host.graph.validate().unwrap();
        assert_eq!(host.global_ids, [0, 1, 2]);
        assert_eq!(
            host.graph,
            g(
                &[0, 2, 4, 6],
                &[2, 1, 2, 0, 0, 1],
                Some(&[2, 3, 5]),
                Some(&[9, 5, 7, 5, 9, 7])
            )
        );

        let multi_u = g(&[0, 3, 6], &[1, 1, 1, 0, 0, 0], None, None);
        let dg_u = DeviceGraph::from_graph(&client, &multi_u).unwrap();
        assert_eq!((dg_u.total_weight, dg_u.num_edges), (2, 2));
        assert_eq!(dg_u.edges().to_host().unwrap(), [1, 3, 0, 3]);
        let host_u = to_host_graph(&dg_u).unwrap();
        host_u.graph.validate().unwrap();
        assert_eq!(
            host_u.graph,
            g(&[0, 1, 2], &[1, 0], Some(&[1, 1]), Some(&[3, 3]))
        );
    }

    #[test]
    fn from_graph_rejects_invalid_graphs() {
        #[derive(Debug)]
        enum Want {
            Len(usize, usize),
            TooLarge,
            Range(usize, usize),
            Failed(i32),
        }
        let client = test_client();
        let half = (i32::MAX as u32 / 2) + 1;
        let cases = [
            (Graph::default(), Want::Len(1, 0)),
            (g(&[1, 1], &[], None, None), Want::Len(0, 1)),
            (g(&[0, 2, 1], &[1], None, None), Want::Len(2, 1)),
            (g(&[0, 1, 2], &[1], None, None), Want::Len(1, 2)),
            (g(&[0, 1, 2], &[1, 0], Some(&[1]), None), Want::Len(2, 1)),
            (g(&[0, 1, 2], &[1, 0], None, Some(&[1])), Want::Len(2, 1)),
            (
                g(&[0, 0, 0], &[], Some(&[i32::MAX as u32, 1]), None),
                Want::TooLarge,
            ),
            (g(&[0, 1, 2], &[1, 0], None, Some(&[0, 0])), Want::TooLarge),
            (
                g(&[0, 1, 2], &[1, 0], None, Some(&[half, half])),
                Want::TooLarge,
            ),
            (g(&[0, 1, 2], &[2, 0], None, None), Want::Range(2, 2)),
            (g(&[0, 1], &[0], None, None), Want::Failed(-2)),
            (g(&[0, 1, 1], &[1], None, None), Want::Failed(-3)),
            (g(&[0, 2, 3], &[1, 1, 0], None, None), Want::Failed(-3)),
            (
                g(&[0, 1, 2], &[1, 0], None, Some(&[3, 4])),
                Want::Failed(-3),
            ),
        ];
        for (idx, (bad, want)) in cases.into_iter().enumerate() {
            let err = DeviceGraph::from_graph(&client, &bad)
                .err()
                .unwrap_or_else(|| panic!("case {idx} unexpectedly succeeded"));
            let ok = match want {
                Want::Len(e, f) => {
                    matches!(err, GraphError::LengthMismatch { expected, found } if (expected, found) == (e, f))
                }
                Want::TooLarge => matches!(err, GraphError::TooLarge),
                Want::Range(i, l) => {
                    matches!(err, GraphError::IndexOutOfRange { index, len } if (index, len) == (i, l))
                }
                Want::Failed(c) => {
                    matches!(err, GraphError::PartitionerFailed { name: "graph", code } if code == c)
                }
            };
            assert!(ok, "case {idx}: expected {want:?}, got {err:?}");
        }
    }

    #[test]
    fn from_graph_respects_max_page_size() {
        let client = test_client();
        let small = g(&[0, 1, 2], &[1, 0], None, None);
        // 20 isolated vertices -> offsets has 21 u32s -> padded to 32 u32s = 128 B > 64 B.
        let many_vertices = g(&[0; 21], &[], None, None);
        // K_5: vertex buffers fit 64 B, interleaved edges = 40 u32s -> padded 48 u32s = 192 B.
        let (mut xadj, mut adjncy) = (vec![0_u32], Vec::new());
        for u in 0..5_u32 {
            adjncy.extend((0..5_u32).filter(|&v| v != u));
            xadj.push(adjncy.len() as u32);
        }
        let k5 = g(&xadj, &adjncy, None, None);

        let mut props = client.properties().clone();
        props.memory.max_page_size = 64;
        with_properties(props, || {
            assert!(DeviceGraph::from_graph(&client, &small).is_ok());
            assert!(matches!(
                DeviceGraph::from_graph(&client, &many_vertices),
                Err(GraphError::AllocationTooLarge {
                    bytes: 128,
                    max: 64
                })
            ));
            assert!(matches!(
                DeviceGraph::from_graph(&client, &k5),
                Err(GraphError::AllocationTooLarge {
                    bytes: 192,
                    max: 64
                })
            ));
        });
    }
}
