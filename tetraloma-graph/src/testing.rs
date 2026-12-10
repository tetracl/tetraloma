// Design: "Workspace layout", dependency rule 7; "Multilevel partitioning on devices", Listing G2;
// ADR-0086, ADR-0090.
//! Hidden test hooks for `tetraloma-graph` (feature `testing`).
//!
//! This module is not part of the stable API and is exempt from semantic versioning.

use tetraloma_device::DeviceBuffer;
use tetraloma_partition::Graph;

use crate::{DeviceGraph, Result};

/// A host read-back of a [`DeviceGraph`] together with each row's global vertex id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostGraph {
    /// Global vertex id of each row.
    pub global_ids: Vec<u32>,
    /// Single-process CSR graph read from the device.
    pub graph: Graph,
}

/// One coarsening level produced on the device.
pub struct CoarseLevel {
    /// The coarsened graph on the device.
    pub graph: DeviceGraph,
    /// Map from each fine owned vertex to its coarse vertex index.
    pub fine_to_coarse: DeviceBuffer<u32>,
    /// Pair-weight cap applied while matching this level.
    pub pair_weight_cap: u32,
}

/// Reads a single-process [`DeviceGraph`] back to the host.
pub fn to_host_graph(_g: &DeviceGraph) -> Result<HostGraph> {
    unimplemented!("pending M20.T1b")
}

/// Pair-weight cap `W_c` for total vertex weight `total_weight` and `nparts` parts.
pub fn pair_weight_cap(_total_weight: u64, _nparts: usize) -> u32 {
    unimplemented!("pending M20.T3")
}

/// Coarsens `g` by one level for `nparts` parts using `seed` and level index `level`.
pub fn coarsen_level(
    _g: &DeviceGraph,
    _nparts: usize,
    _seed: u32,
    _level: u32,
) -> Result<CoarseLevel> {
    unimplemented!("pending M20.T5b")
}

/// Coarsens `g` to a full multilevel hierarchy for `nparts` parts using `seed`.
pub fn coarsen_hierarchy(_g: &DeviceGraph, _nparts: usize, _seed: u32) -> Result<Vec<CoarseLevel>> {
    unimplemented!("pending M20.T5b")
}
