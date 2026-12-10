// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
//! `DeviceGraph` and `Quality`.

use tetraloma_device::{Client, DeviceBuffer};
use tetraloma_parallel::IndexMap;
use tetraloma_partition::Graph;

use crate::Result;

/// Edge cut, each edge counted once, and the weight of every part, in scaled weights.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quality {
    /// Total weight of edges whose endpoints lie in different parts, each undirected edge counted
    /// once.
    pub edge_cut: u64,
    /// Total vertex weight of each part `0..nparts`.
    pub part_weights: Vec<u64>,
}

/// One rank's rows of a graph on a compute device.
#[doc(hidden)]
pub struct DeviceGraph {
    _private: (),
}

impl DeviceGraph {
    /// Uploads a single-process graph to `client`.
    #[doc(hidden)]
    pub fn from_graph(_client: &Client, _g: &Graph) -> Result<DeviceGraph> {
        unimplemented!("pending M20.T1b")
    }

    /// Vertex index map of this graph.
    #[doc(hidden)]
    pub fn index_map(&self) -> &IndexMap {
        unimplemented!("pending M20.T1b")
    }

    /// Edge cut and part weights of `parts` (one part per local vertex), summed over the ranks.
    #[doc(hidden)]
    pub fn quality(&self, _parts: &DeviceBuffer<u32>, _nparts: usize) -> Result<Quality> {
        unimplemented!("pending M20.T2")
    }
}
