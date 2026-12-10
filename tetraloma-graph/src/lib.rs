// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
//! Graphs and multilevel k-way partitioning on compute devices.

mod device_graph;
mod error;

#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod testing;

#[doc(hidden)]
pub use device_graph::{DeviceGraph, Quality};
#[doc(hidden)]
pub use error::{GraphError, Result};
