//! Built-in host multilevel recursive bisection partitioner (`Multilevel`).

// Used by bisect/refine in M19.T3b and Multilevel in M19.T4.
#[cfg_attr(not(test), allow(dead_code))]
mod coarsen;
#[cfg_attr(not(test), allow(dead_code))]
mod rng;

use tetraloma_comm::CommDyn;

use crate::{DistGraph, Graph, Partitioner, Result};

// Design: section 33, Listing G1. Unhidden and implemented in M19.T4.
/// Multilevel recursive bisection on the host.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Multilevel {
    seed: u32,
}

impl Multilevel {
    /// Sets the random seed; the default is 0.
    pub fn seed(self, seed: u32) -> Self {
        let _ = self.seed;
        Multilevel { seed }
    }

    /// The part, in `0..nparts`, of every vertex of a graph on this process. Not collective.
    pub fn partition_graph(&self, _g: &Graph, _nparts: usize) -> Result<Vec<u32>> {
        let _ = self.seed;
        unimplemented!("pending M19.T4")
    }
}

impl Partitioner for Multilevel {
    fn name(&self) -> &str {
        "multilevel"
    }

    fn partition(&self, _comm: &dyn CommDyn, _g: &DistGraph, _nparts: usize) -> Result<Vec<i32>> {
        unimplemented!("pending M19.T4")
    }
}
