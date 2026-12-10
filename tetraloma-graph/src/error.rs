// Design: "Multilevel partitioning on devices", Listing G2; "Conventions", Foundation errors;
// ADR-0086, ADR-0090.
//! `GraphError` and `Result` of `tetraloma-graph`.

use tetraloma_device::ServerError;

/// The result type of `tetraloma-graph`: `Ok(T)` or a [`GraphError`].
#[doc(hidden)]
pub type Result<T, E = GraphError> = core::result::Result<T, E>;

/// Errors of device-resident graphs and device multilevel partitioning.
#[doc(hidden)]
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum GraphError {
    /// A size or index does not fit the type that must hold it.
    TooLarge,
    /// One allocation of `bytes` bytes exceeds the device's `max_page_size`.
    AllocationTooLarge {
        /// The size of the requested allocation in bytes.
        bytes: usize,
        /// The device's `max_page_size` in bytes.
        max: u64,
    },
    /// The device does not support the scalar type.
    UnsupportedPrecision {
        /// The name of the scalar type, as `"f64"`.
        scalar: &'static str,
        /// The name of the device.
        device: &'static str,
    },
    /// Two lengths that must agree differ.
    LengthMismatch {
        /// The required length.
        expected: usize,
        /// The length given.
        found: usize,
    },
    /// The compute server reported an error.
    Server(ServerError),
    /// An index is not below the length it indexes.
    IndexOutOfRange {
        /// The offending index.
        index: usize,
        /// The length it must be below.
        len: usize,
    },
    /// An MPI count or displacement of `count` elements exceeds `i32::MAX`.
    MessageTooLarge {
        /// The count or displacement, in elements.
        count: usize,
    },
    /// A collective operation failed on another rank; `rank` is the lowest failing rank.
    RemoteFailure {
        /// The lowest rank on which the operation failed.
        rank: usize,
    },
    /// A partitioner failed with the given status code.
    PartitionerFailed {
        /// The partitioner's name.
        name: &'static str,
        /// The partitioner's status code.
        code: i32,
    },
    /// A distributed partitioner was asked for more than one part without an MPI communicator.
    NeedsMpiCommunicator(&'static str),
}
