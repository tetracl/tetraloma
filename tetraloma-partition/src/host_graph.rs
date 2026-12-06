//! Host CSR graph representation (`Graph`) and validation/metric methods.

use crate::Result;

// Design: section 33, Listing G1. Unhidden and implemented in M19.T1.
/// A graph on one process in CSR form: symmetric and without self-loops.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    /// Row offsets: n + 1 entries, starting at 0.
    pub xadj: Vec<u32>,
    /// Neighbours, as vertex indices below n.
    pub adjncy: Vec<u32>,
    /// Vertex weights; `None` for unit weights.
    pub vwgt: Option<Vec<u32>>,
    /// Edge weights, at least 1 and equal in both directions of an edge; `None` for unit weights.
    pub adjwgt: Option<Vec<u32>>,
}

impl Graph {
    /// Number of vertices in the graph.
    pub fn num_vertices(&self) -> usize {
        unimplemented!("pending M19.T1")
    }

    /// Validates lengths, ranges, self-loops, symmetry and totals on one process.
    pub fn validate(&self) -> Result<()> {
        unimplemented!("pending M19.T1")
    }

    /// Total weight of the edges whose ends lie in different parts, each edge counted once.
    pub fn edge_cut(&self, _parts: &[u32]) -> Result<u64> {
        unimplemented!("pending M19.T1")
    }

    /// The summed weight of each of `nparts` parts.
    pub fn part_weights(&self, _parts: &[u32], _nparts: usize) -> Result<Vec<u64>> {
        unimplemented!("pending M19.T1")
    }
}
