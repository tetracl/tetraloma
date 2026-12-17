// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
//! Graphs on compute devices for multilevel k-way partitioning.
//!
//! `tetraloma-graph` holds symmetric, weighted graphs in device memory. Build a graph
//! and measure partition quality with the native CPU backend (`tetraloma_device::Client::cpu()?`)
//! or wrap a CubeCL CPU or GPU client with `tetraloma_device::Client::from_cubecl`.
//! Both paths use the same graph representation.
//!
//! - [`DeviceGraph`] stores a rank's rows of a compressed sparse row graph on a compute device,
//!   together with its [`IndexMap`](tetraloma_parallel::IndexMap).
//!   [`DeviceGraph::from_graph`] validates a host [`Graph`](tetraloma_partition::Graph), merges
//!   any parallel edges by summing their weights, and uploads the graph to the device.
//! - [`Quality`] reports a partition's edge cut and per-part vertex weights, computed on the
//!   device by [`DeviceGraph::quality`].
//! - [`GraphError`] and [`Result`] report validation, device, communication and partitioner
//!   errors; the facade crate `tetraloma` re-exports [`GraphError`] at its root.
//!
//! See [Distributed meshes] for graph partitioning in tetraloma and [Host–device transfers] for
//! how data moves between host and device memory.
//!
//! # Example
//!
//! ```
//! use tetraloma_graph::{DeviceGraph, GraphError};
//! use tetraloma_partition::Graph;
//!
//! // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
//! # let client = tetraloma_testing_base::test_client();
//! // Triangle 0 - 1 - 2 - 0 with unit vertex and edge weights.
//! let g = Graph {
//!     xadj: vec![0, 2, 4, 6],
//!     adjncy: vec![1, 2, 0, 2, 0, 1],
//!     vwgt: None,
//!     adjwgt: None,
//! };
//! let device_graph = DeviceGraph::from_graph(&client, &g)?;
//! assert_eq!(device_graph.index_map().num_owned(), 3);
//! # Ok::<(), GraphError>(())
//! ```
//!
//! [Distributed meshes]: https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners
//! [Host–device transfers]: https://tetracl.github.io/tetraloma/devices.html#hostdevice-transfers

mod coarsen;
mod device_graph;
mod error;
mod quality;
mod validate;

#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod testing;

pub use device_graph::{DeviceGraph, Quality};
pub use error::{GraphError, Result};
