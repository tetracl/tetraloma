// Design: "Multilevel partitioning on devices", Listing G2; "Conventions", Foundation errors;
// ADR-0086, ADR-0090.
//! `GraphError` and `Result` of `tetraloma-graph`.

use core::fmt;

use tetraloma_device::{DeviceError, ServerError};
use tetraloma_parallel::{CommError, ParallelError};
use tetraloma_partition::PartitionError;

/// The result type of `tetraloma-graph`: `Ok(T)` or a [`GraphError`].
///
/// Every fallible device-graph operation returns it, and a [`GraphError`] converts into
/// `Box<dyn std::error::Error>`. See [Distributed
/// meshes](https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners).
///
/// # Example
///
/// ```
/// use tetraloma_graph::{GraphError, Result};
///
/// fn check_parts(nparts: usize) -> Result<usize> {
///     if nparts > 0 {
///         Ok(nparts)
///     } else {
///         Err(GraphError::LengthMismatch { expected: 1, found: 0 })
///     }
/// }
/// assert_eq!(check_parts(2).unwrap(), 2);
/// assert!(matches!(
///     check_parts(0),
///     Err(GraphError::LengthMismatch { expected: 1, found: 0 })
/// ));
/// ```
pub type Result<T, E = GraphError> = core::result::Result<T, E>;

// Design: "Multilevel partitioning on devices", Listing G2; ADR-0086, ADR-0090.
/// Errors of device-resident graphs and device multilevel partitioning.
///
/// Each variant names one kind of failure, and its `Display` text says what went wrong. The enum
/// is `#[non_exhaustive]`, so a `match` on it needs a `_` arm. Collective operations agree on
/// their errors: the rank that failed returns its own error, and the other ranks return
/// [`RemoteFailure`](GraphError::RemoteFailure). See [Distributed
/// meshes](https://tetracl.github.io/tetraloma/tutorials/distributed.html#partitioners).
///
/// # Example
///
/// ```
/// use tetraloma_graph::GraphError;
///
/// let err = GraphError::TooLarge;
/// assert_eq!(err.to_string(), "a size or index does not fit its type");
/// ```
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
    /// Buffers from different execution backends were used together.
    BackendMismatch,
    /// The named operation is unavailable on the selected backend.
    UnsupportedBackend(&'static str),
    /// Another handle to the buffer's storage exists, so it cannot be lent for writing.
    ConflictingAccess,
    /// Tetrabridge refused the operation, for the reason given.
    Bridge(String),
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

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::TooLarge => f.write_str("a size or index does not fit its type"),
            GraphError::AllocationTooLarge { bytes, max } => write!(
                f,
                "an allocation of {bytes} bytes exceeds the device's max_page_size of {max} bytes"
            ),
            GraphError::UnsupportedPrecision { scalar, device } => {
                write!(f, "{device} does not support {scalar}")
            }
            GraphError::LengthMismatch { expected, found } => {
                write!(f, "length mismatch: expected {expected}, found {found}")
            }
            GraphError::BackendMismatch => f.write_str("buffers belong to different backends"),
            GraphError::UnsupportedBackend(op) => write!(f, "backend does not support {op}"),
            GraphError::ConflictingAccess => {
                f.write_str("another handle to the buffer exists, so it cannot be lent for writing")
            }
            GraphError::Bridge(reason) => write!(f, "Tetrabridge refused the operation: {reason}"),
            GraphError::Server(error) => write!(f, "compute server error: {error}"),
            GraphError::IndexOutOfRange { index, len } => {
                write!(f, "index {index} is out of range for length {len}")
            }
            GraphError::MessageTooLarge { count } => write!(
                f,
                "a message count or displacement of {count} elements exceeds i32::MAX"
            ),
            GraphError::RemoteFailure { rank } => {
                write!(f, "the operation failed on rank {rank}")
            }
            GraphError::PartitionerFailed { name, code } => {
                write!(f, "the {name} partitioner failed with status {code}")
            }
            GraphError::NeedsMpiCommunicator(name) => write!(
                f,
                "the {name} partitioner needs an MPI communicator for more than one part"
            ),
        }
    }
}

impl std::error::Error for GraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GraphError::Server(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ServerError> for GraphError {
    fn from(error: ServerError) -> Self {
        GraphError::Server(error)
    }
}

// Design: "Multilevel partitioning on devices", Listing G2; "Conventions", Foundation errors;
// ADR-0086, ADR-0090.
impl From<CommError> for GraphError {
    fn from(error: CommError) -> Self {
        match error {
            CommError::TooLarge => GraphError::TooLarge,
            CommError::LengthMismatch { expected, found } => {
                GraphError::LengthMismatch { expected, found }
            }
            CommError::IndexOutOfRange { index, len } => GraphError::IndexOutOfRange { index, len },
            CommError::MessageTooLarge { count } => GraphError::MessageTooLarge { count },
            CommError::RemoteFailure { rank } => GraphError::RemoteFailure { rank },
            // Required by `#[non_exhaustive]` across crates; adding a variant breaks
            // `tetraloma_comm::error::tests::comm_error_variant_list_is_exhaustive` in
            // `tetraloma-comm`'s test build (it does not break this library build).
            _ => unreachable!("non-exhaustive CommError variant"),
        }
    }
}

// Design: "Multilevel partitioning on devices", Listing G2; "Conventions", Foundation errors;
// ADR-0086, ADR-0090.
impl From<DeviceError> for GraphError {
    fn from(error: DeviceError) -> Self {
        match error {
            DeviceError::TooLarge => GraphError::TooLarge,
            DeviceError::AllocationTooLarge { bytes, max } => {
                GraphError::AllocationTooLarge { bytes, max }
            }
            DeviceError::UnsupportedPrecision { scalar, device } => {
                GraphError::UnsupportedPrecision { scalar, device }
            }
            DeviceError::LengthMismatch { expected, found } => {
                GraphError::LengthMismatch { expected, found }
            }
            DeviceError::Server(error) => GraphError::Server(error),
            DeviceError::BackendMismatch => GraphError::BackendMismatch,
            DeviceError::UnsupportedBackend(op) => GraphError::UnsupportedBackend(op),
            DeviceError::ConflictingAccess => GraphError::ConflictingAccess,
            DeviceError::Bridge(reason) => GraphError::Bridge(reason),
            // Required by `#[non_exhaustive]` across crates; adding a variant breaks
            // `tetraloma_device::device_error::tests::device_error_variant_list_is_exhaustive` in
            // `tetraloma-device`'s test build (it does not break this library build).
            _ => unreachable!("non-exhaustive DeviceError variant"),
        }
    }
}

// Design: "Multilevel partitioning on devices", Listing G2; "Conventions", Foundation errors;
// ADR-0086, ADR-0090.
impl From<ParallelError> for GraphError {
    fn from(error: ParallelError) -> Self {
        match error {
            ParallelError::TooLarge => GraphError::TooLarge,
            ParallelError::AllocationTooLarge { bytes, max } => {
                GraphError::AllocationTooLarge { bytes, max }
            }
            ParallelError::UnsupportedPrecision { scalar, device } => {
                GraphError::UnsupportedPrecision { scalar, device }
            }
            ParallelError::LengthMismatch { expected, found } => {
                GraphError::LengthMismatch { expected, found }
            }
            ParallelError::Server(error) => GraphError::Server(error),
            ParallelError::BackendMismatch => GraphError::BackendMismatch,
            ParallelError::UnsupportedBackend(op) => GraphError::UnsupportedBackend(op),
            ParallelError::ConflictingAccess => GraphError::ConflictingAccess,
            ParallelError::Bridge(reason) => GraphError::Bridge(reason),
            ParallelError::IndexOutOfRange { index, len } => {
                GraphError::IndexOutOfRange { index, len }
            }
            ParallelError::MessageTooLarge { count } => GraphError::MessageTooLarge { count },
            ParallelError::RemoteFailure { rank } => GraphError::RemoteFailure { rank },
            // Required by `#[non_exhaustive]` across crates; adding a variant breaks
            // `tetraloma_parallel::error::tests::parallel_error_variant_list_is_exhaustive` in
            // `tetraloma-parallel`'s test build (it does not break this library build).
            _ => unreachable!("non-exhaustive ParallelError variant"),
        }
    }
}

// Design: "Multilevel partitioning on devices", Listing G2; "Conventions", Foundation errors;
// ADR-0086, ADR-0090.
impl From<PartitionError> for GraphError {
    fn from(error: PartitionError) -> Self {
        match error {
            PartitionError::PartitionerFailed { name, code } => {
                GraphError::PartitionerFailed { name, code }
            }
            PartitionError::NeedsMpiCommunicator(name) => GraphError::NeedsMpiCommunicator(name),
            PartitionError::TooLarge => GraphError::TooLarge,
            PartitionError::LengthMismatch { expected, found } => {
                GraphError::LengthMismatch { expected, found }
            }
            PartitionError::IndexOutOfRange { index, len } => {
                GraphError::IndexOutOfRange { index, len }
            }
            PartitionError::MessageTooLarge { count } => GraphError::MessageTooLarge { count },
            PartitionError::RemoteFailure { rank } => GraphError::RemoteFailure { rank },
            // Required by `#[non_exhaustive]` across crates; adding a variant breaks
            // `tetraloma_partition::error::tests::partition_error_variant_list_is_exhaustive` in
            // `tetraloma-partition`'s test build (it does not break this library build).
            _ => unreachable!("non-exhaustive PartitionError variant"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GraphError;
    use cubecl::server::Collective;
    use tetraloma_device::{DeviceError, ServerError};
    use tetraloma_parallel::{CommError, ParallelError};
    use tetraloma_partition::PartitionError;

    // Design section 22 ("Foundation errors"): exhaustive match without a wildcard arm. Adding a
    // variant to `GraphError` breaks this test and points to `DeviceMultilevel`'s
    // `GraphError -> PartitionError` conversion in `tetraloma-graph` (M21).
    fn variant_index(error: &GraphError) -> usize {
        match error {
            GraphError::TooLarge => 0,
            GraphError::AllocationTooLarge { .. } => 1,
            GraphError::UnsupportedPrecision { .. } => 2,
            GraphError::LengthMismatch { .. } => 3,
            GraphError::Server(_) => 4,
            GraphError::IndexOutOfRange { .. } => 5,
            GraphError::MessageTooLarge { .. } => 6,
            GraphError::RemoteFailure { .. } => 7,
            GraphError::PartitionerFailed { .. } => 8,
            GraphError::NeedsMpiCommunicator(_) => 9,
            GraphError::BackendMismatch => 10,
            GraphError::UnsupportedBackend(_) => 11,
            GraphError::ConflictingAccess => 12,
            GraphError::Bridge(_) => 13,
        }
    }

    #[test]
    fn graph_error_variant_list_is_exhaustive() {
        let variants = [
            GraphError::TooLarge,
            GraphError::AllocationTooLarge { bytes: 1, max: 0 },
            GraphError::UnsupportedPrecision {
                scalar: "f64",
                device: "metal",
            },
            GraphError::LengthMismatch {
                expected: 1,
                found: 0,
            },
            GraphError::Server(ServerError::TornDown),
            GraphError::IndexOutOfRange { index: 1, len: 1 },
            GraphError::MessageTooLarge { count: 1 },
            GraphError::RemoteFailure { rank: 0 },
            GraphError::PartitionerFailed {
                name: "device-multilevel",
                code: -1,
            },
            GraphError::NeedsMpiCommunicator("ptscotch"),
            GraphError::BackendMismatch,
            GraphError::UnsupportedBackend("test"),
            GraphError::ConflictingAccess,
            GraphError::Bridge(String::new()),
        ];
        for (expected, err) in variants.iter().enumerate() {
            assert_eq!(variant_index(err), expected);
        }
    }

    #[test]
    fn graph_error_display_error_and_from_server() {
        let cases = [
            (
                GraphError::BackendMismatch,
                "buffers belong to different backends",
            ),
            (
                GraphError::UnsupportedBackend("copy"),
                "backend does not support copy",
            ),
            (
                GraphError::ConflictingAccess,
                "another handle to the buffer exists, so it cannot be lent for writing",
            ),
            (
                GraphError::Bridge("wrong thread".to_owned()),
                "Tetrabridge refused the operation: wrong thread",
            ),
            (
                GraphError::TooLarge,
                "a size or index does not fit its type",
            ),
            (
                GraphError::AllocationTooLarge {
                    bytes: 2048,
                    max: 1024,
                },
                "an allocation of 2048 bytes exceeds the device's max_page_size of 1024 bytes",
            ),
            (
                GraphError::UnsupportedPrecision {
                    scalar: "f64",
                    device: "metal",
                },
                "metal does not support f64",
            ),
            (
                GraphError::LengthMismatch {
                    expected: 4,
                    found: 2,
                },
                "length mismatch: expected 4, found 2",
            ),
            (
                GraphError::IndexOutOfRange { index: 5, len: 3 },
                "index 5 is out of range for length 3",
            ),
            (
                GraphError::MessageTooLarge { count: 1 << 31 },
                "a message count or displacement of 2147483648 elements exceeds i32::MAX",
            ),
            (
                GraphError::RemoteFailure { rank: 3 },
                "the operation failed on rank 3",
            ),
            (
                GraphError::PartitionerFailed {
                    name: "device-multilevel",
                    code: -4,
                },
                "the device-multilevel partitioner failed with status -4",
            ),
            (
                GraphError::NeedsMpiCommunicator("ptscotch"),
                "the ptscotch partitioner needs an MPI communicator for more than one part",
            ),
        ];
        for (err, want) in cases {
            assert_eq!(err.to_string(), want);
            let dyn_err: &dyn std::error::Error = &err;
            assert!(dyn_err.source().is_none());
        }

        let server = ServerError::no_device_transport(Collective::AllReduce);
        let server_display = server.to_string();
        let expected_display = format!("compute server error: {server_display}");
        let err = GraphError::from(server);
        assert!(matches!(
            err,
            GraphError::Server(ServerError::NoDeviceTransport {
                operation: Collective::AllReduce,
                ..
            })
        ));
        assert_eq!(err.to_string(), expected_display);
        let dyn_err: &dyn std::error::Error = &err;
        assert_eq!(
            dyn_err.source().expect("Server source").to_string(),
            server_display
        );
    }

    #[test]
    fn comm_device_parallel_and_partition_errors_convert_to_matching_graph_error() {
        let comm_cases = [
            CommError::TooLarge,
            CommError::LengthMismatch {
                expected: 11,
                found: 12,
            },
            CommError::IndexOutOfRange { index: 13, len: 14 },
            CommError::MessageTooLarge { count: 15 },
            CommError::RemoteFailure { rank: 16 },
        ];
        for e in comm_cases {
            let g = GraphError::from(e.clone());
            assert_eq!(g.to_string(), e.to_string());
            let dyn_err: &dyn std::error::Error = &g;
            assert!(dyn_err.source().is_none());
        }
        assert!(matches!(
            GraphError::from(CommError::TooLarge),
            GraphError::TooLarge
        ));
        assert!(matches!(
            GraphError::from(CommError::LengthMismatch {
                expected: 11,
                found: 12,
            }),
            GraphError::LengthMismatch {
                expected: 11,
                found: 12,
            }
        ));
        assert!(matches!(
            GraphError::from(CommError::IndexOutOfRange { index: 13, len: 14 }),
            GraphError::IndexOutOfRange { index: 13, len: 14 }
        ));
        assert!(matches!(
            GraphError::from(CommError::MessageTooLarge { count: 15 }),
            GraphError::MessageTooLarge { count: 15 }
        ));
        assert!(matches!(
            GraphError::from(CommError::RemoteFailure { rank: 16 }),
            GraphError::RemoteFailure { rank: 16 }
        ));

        let device_cases = [
            DeviceError::TooLarge,
            DeviceError::AllocationTooLarge { bytes: 21, max: 22 },
            DeviceError::UnsupportedPrecision {
                scalar: "f64",
                device: "device-a",
            },
            DeviceError::LengthMismatch {
                expected: 23,
                found: 24,
            },
            DeviceError::Server(ServerError::TornDown),
        ];
        for e in device_cases {
            let g = GraphError::from(e.clone());
            assert_eq!(g.to_string(), e.to_string());
            let dyn_e: &dyn std::error::Error = &e;
            let dyn_g: &dyn std::error::Error = &g;
            assert_eq!(
                dyn_g.source().map(ToString::to_string),
                dyn_e.source().map(ToString::to_string)
            );
        }
        assert!(matches!(
            GraphError::from(DeviceError::TooLarge),
            GraphError::TooLarge
        ));
        assert!(matches!(
            GraphError::from(DeviceError::AllocationTooLarge { bytes: 21, max: 22 }),
            GraphError::AllocationTooLarge { bytes: 21, max: 22 }
        ));
        assert!(matches!(
            GraphError::from(DeviceError::UnsupportedPrecision {
                scalar: "f64",
                device: "device-a",
            }),
            GraphError::UnsupportedPrecision {
                scalar: "f64",
                device: "device-a",
            }
        ));
        assert!(matches!(
            GraphError::from(DeviceError::LengthMismatch {
                expected: 23,
                found: 24,
            }),
            GraphError::LengthMismatch {
                expected: 23,
                found: 24,
            }
        ));
        assert!(matches!(
            GraphError::from(DeviceError::Server(ServerError::TornDown)),
            GraphError::Server(ServerError::TornDown)
        ));

        let parallel_cases = [
            ParallelError::TooLarge,
            ParallelError::AllocationTooLarge { bytes: 31, max: 32 },
            ParallelError::UnsupportedPrecision {
                scalar: "f64",
                device: "device-b",
            },
            ParallelError::LengthMismatch {
                expected: 33,
                found: 34,
            },
            ParallelError::Server(ServerError::TornDown),
            ParallelError::IndexOutOfRange { index: 35, len: 36 },
            ParallelError::MessageTooLarge { count: 37 },
            ParallelError::RemoteFailure { rank: 38 },
        ];
        for e in parallel_cases {
            let g = GraphError::from(e.clone());
            assert_eq!(g.to_string(), e.to_string());
            let dyn_e: &dyn std::error::Error = &e;
            let dyn_g: &dyn std::error::Error = &g;
            assert_eq!(
                dyn_g.source().map(ToString::to_string),
                dyn_e.source().map(ToString::to_string)
            );
        }
        assert!(matches!(
            GraphError::from(ParallelError::TooLarge),
            GraphError::TooLarge
        ));
        assert!(matches!(
            GraphError::from(ParallelError::AllocationTooLarge { bytes: 31, max: 32 }),
            GraphError::AllocationTooLarge { bytes: 31, max: 32 }
        ));
        assert!(matches!(
            GraphError::from(ParallelError::UnsupportedPrecision {
                scalar: "f64",
                device: "device-b",
            }),
            GraphError::UnsupportedPrecision {
                scalar: "f64",
                device: "device-b",
            }
        ));
        assert!(matches!(
            GraphError::from(ParallelError::LengthMismatch {
                expected: 33,
                found: 34,
            }),
            GraphError::LengthMismatch {
                expected: 33,
                found: 34,
            }
        ));
        assert!(matches!(
            GraphError::from(ParallelError::Server(ServerError::TornDown)),
            GraphError::Server(ServerError::TornDown)
        ));
        assert!(matches!(
            GraphError::from(ParallelError::IndexOutOfRange { index: 35, len: 36 }),
            GraphError::IndexOutOfRange { index: 35, len: 36 }
        ));
        assert!(matches!(
            GraphError::from(ParallelError::MessageTooLarge { count: 37 }),
            GraphError::MessageTooLarge { count: 37 }
        ));
        assert!(matches!(
            GraphError::from(ParallelError::RemoteFailure { rank: 38 }),
            GraphError::RemoteFailure { rank: 38 }
        ));

        let partition_cases = [
            PartitionError::PartitionerFailed {
                name: "parmetis",
                code: -1,
            },
            PartitionError::NeedsMpiCommunicator("ptscotch"),
            PartitionError::TooLarge,
            PartitionError::LengthMismatch {
                expected: 41,
                found: 42,
            },
            PartitionError::IndexOutOfRange { index: 43, len: 44 },
            PartitionError::MessageTooLarge { count: 45 },
            PartitionError::RemoteFailure { rank: 46 },
        ];
        for e in partition_cases {
            let g = GraphError::from(e.clone());
            assert_eq!(g.to_string(), e.to_string());
            let dyn_err: &dyn std::error::Error = &g;
            assert!(dyn_err.source().is_none());
        }
        assert!(matches!(
            GraphError::from(PartitionError::PartitionerFailed {
                name: "parmetis",
                code: -1,
            }),
            GraphError::PartitionerFailed {
                name: "parmetis",
                code: -1,
            }
        ));
        assert!(matches!(
            GraphError::from(PartitionError::NeedsMpiCommunicator("ptscotch")),
            GraphError::NeedsMpiCommunicator("ptscotch")
        ));
        assert!(matches!(
            GraphError::from(PartitionError::TooLarge),
            GraphError::TooLarge
        ));
        assert!(matches!(
            GraphError::from(PartitionError::LengthMismatch {
                expected: 41,
                found: 42,
            }),
            GraphError::LengthMismatch {
                expected: 41,
                found: 42,
            }
        ));
        assert!(matches!(
            GraphError::from(PartitionError::IndexOutOfRange { index: 43, len: 44 }),
            GraphError::IndexOutOfRange { index: 43, len: 44 }
        ));
        assert!(matches!(
            GraphError::from(PartitionError::MessageTooLarge { count: 45 }),
            GraphError::MessageTooLarge { count: 45 }
        ));
        assert!(matches!(
            GraphError::from(PartitionError::RemoteFailure { rank: 46 }),
            GraphError::RemoteFailure { rank: 46 }
        ));
    }

    #[test]
    fn preserves_backend_errors() {
        assert!(matches!(
            GraphError::from(DeviceError::BackendMismatch),
            GraphError::BackendMismatch
        ));
        assert!(matches!(
            GraphError::from(DeviceError::UnsupportedBackend("copy")),
            GraphError::UnsupportedBackend("copy")
        ));
        assert!(matches!(
            GraphError::from(ParallelError::BackendMismatch),
            GraphError::BackendMismatch
        ));
        assert!(matches!(
            GraphError::from(ParallelError::UnsupportedBackend("copy")),
            GraphError::UnsupportedBackend("copy")
        ));
    }

    /// M27: the two bridge errors pass through unchanged.
    #[test]
    fn preserves_bridge_errors_of_the_device_layer() {
        assert!(matches!(
            GraphError::from(DeviceError::ConflictingAccess),
            GraphError::ConflictingAccess
        ));
        assert!(matches!(
            GraphError::from(DeviceError::Bridge("why".to_owned())),
            GraphError::Bridge(reason) if reason == "why"
        ));
    }

    /// M27: the two bridge errors pass through unchanged.
    #[test]
    fn preserves_bridge_errors_of_the_parallel_layer() {
        assert!(matches!(
            GraphError::from(ParallelError::ConflictingAccess),
            GraphError::ConflictingAccess
        ));
        assert!(matches!(
            GraphError::from(ParallelError::Bridge("why".to_owned())),
            GraphError::Bridge(reason) if reason == "why"
        ));
    }
}
