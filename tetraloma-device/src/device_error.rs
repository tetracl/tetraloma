// Design: "Device model and backends", Listing S1; ADR-0074.
//! `DeviceError` and `Result` of `tetraloma-device`.

use core::fmt;

use cubecl::server::ServerError;

// Design: "Device model and backends", Listing S1; ADR-0074.
/// The result type of `tetraloma-device`: `Ok(T)` or a [`DeviceError`].
///
/// Every fallible device-layer operation returns it, and a [`DeviceError`] converts into
/// `Box<dyn std::error::Error>` as well as `tetraloma`'s `GridError`. See [Device
/// problems](https://tetracl.github.io/tetraloma/troubleshooting.html#device-problems).
///
/// # Example
///
/// ```
/// use tetraloma_device::{DeviceError, Result};
///
/// fn check_even(n: usize) -> Result<usize> {
///     if n % 2 == 0 {
///         Ok(n / 2)
///     } else {
///         Err(DeviceError::LengthMismatch { expected: n + 1, found: n })
///     }
/// }
/// assert_eq!(check_even(4).unwrap(), 2);
/// assert!(matches!(
///     check_even(3),
///     Err(DeviceError::LengthMismatch { expected: 4, found: 3 })
/// ));
/// ```
pub type Result<T, E = DeviceError> = core::result::Result<T, E>;

// Design: "Device model and backends", Listing S1; ADR-0074.
/// Errors of the device layer.
///
/// Each variant names one kind of failure, and its `Display` text says what went wrong. The enum
/// is `#[non_exhaustive]`, so a `match` on it needs a `_` arm. Every `DeviceError` converts into
/// `tetraloma`'s `GridError` through `From`, so `?` passes it through functions returning
/// `tetraloma::Result`. See [Device
/// problems](https://tetracl.github.io/tetraloma/troubleshooting.html#device-problems).
///
/// # Example
///
/// ```
/// use tetraloma_device::DeviceError;
///
/// let e = DeviceError::AllocationTooLarge { bytes: 2048, max: 1024 };
/// assert_eq!(
///     e.to_string(),
///     "an allocation of 2048 bytes exceeds the device's max_page_size of 1024 bytes"
/// );
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum DeviceError {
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
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceError::TooLarge => f.write_str("a size or index does not fit its type"),
            DeviceError::AllocationTooLarge { bytes, max } => write!(
                f,
                "an allocation of {bytes} bytes exceeds the device's max_page_size of {max} bytes"
            ),
            DeviceError::UnsupportedPrecision { scalar, device } => {
                write!(f, "{device} does not support {scalar}")
            }
            DeviceError::LengthMismatch { expected, found } => {
                write!(f, "length mismatch: expected {expected}, found {found}")
            }
            DeviceError::BackendMismatch => f.write_str("buffers belong to different backends"),
            DeviceError::UnsupportedBackend(op) => write!(f, "backend does not support {op}"),
            DeviceError::ConflictingAccess => {
                f.write_str("another handle to the buffer exists, so it cannot be lent for writing")
            }
            DeviceError::Bridge(reason) => write!(f, "Tetrabridge refused the operation: {reason}"),
            DeviceError::Server(error) => write!(f, "compute server error: {error}"),
        }
    }
}

impl std::error::Error for DeviceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DeviceError::Server(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ServerError> for DeviceError {
    fn from(error: ServerError) -> Self {
        DeviceError::Server(error)
    }
}

#[cfg(test)]
mod tests {
    use super::DeviceError;
    use cubecl::server::{Collective, ServerError};

    // M18 A4: exhaustive match without a wildcard arm. Adding a variant to `DeviceError`
    // breaks this test and points to `From<DeviceError> for GridError` (in `tetraloma-topology`),
    // `From<DeviceError> for ParallelError` (in `tetraloma-parallel`), `From<DeviceError> for
    // GraphError` (in `tetraloma-graph`), and to
    // `tetraloma::pipeline::dual_graph::tests::foundation_errors_convert_to_their_grid_error_variants`.
    fn variant_index(error: &DeviceError) -> usize {
        match error {
            DeviceError::TooLarge => 0,
            DeviceError::AllocationTooLarge { .. } => 1,
            DeviceError::UnsupportedPrecision { .. } => 2,
            DeviceError::LengthMismatch { .. } => 3,
            DeviceError::Server(_) => 4,
            DeviceError::BackendMismatch => 5,
            DeviceError::UnsupportedBackend(_) => 6,
            DeviceError::ConflictingAccess => 7,
            DeviceError::Bridge(_) => 8,
        }
    }

    #[test]
    fn device_error_variant_list_is_exhaustive() {
        assert_eq!(variant_index(&DeviceError::BackendMismatch), 5);
        assert_eq!(variant_index(&DeviceError::UnsupportedBackend("test")), 6);
        assert_eq!(variant_index(&DeviceError::ConflictingAccess), 7);
        assert_eq!(variant_index(&DeviceError::Bridge(String::new())), 8);
        assert_eq!(variant_index(&DeviceError::TooLarge), 0);
        // Exercises the public `ServerError` re-export used by `tetraloma-parallel`.
        let err = DeviceError::Server(crate::ServerError::TornDown);
        assert_eq!(variant_index(&err), 4);
    }

    #[test]
    fn device_error_display_error_and_from_server() {
        let cases = [
            (
                DeviceError::BackendMismatch,
                "buffers belong to different backends",
            ),
            (
                DeviceError::UnsupportedBackend("copy"),
                "backend does not support copy",
            ),
            (
                DeviceError::ConflictingAccess,
                "another handle to the buffer exists, so it cannot be lent for writing",
            ),
            (
                DeviceError::Bridge("wrong thread".to_owned()),
                "Tetrabridge refused the operation: wrong thread",
            ),
            (
                DeviceError::TooLarge,
                "a size or index does not fit its type",
            ),
            (
                DeviceError::AllocationTooLarge {
                    bytes: 2048,
                    max: 1024,
                },
                "an allocation of 2048 bytes exceeds the device's max_page_size of 1024 bytes",
            ),
            (
                DeviceError::UnsupportedPrecision {
                    scalar: "f64",
                    device: "metal",
                },
                "metal does not support f64",
            ),
            (
                DeviceError::LengthMismatch {
                    expected: 4,
                    found: 2,
                },
                "length mismatch: expected 4, found 2",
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
        let err = DeviceError::from(server);
        assert!(matches!(
            err,
            DeviceError::Server(ServerError::NoDeviceTransport {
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
}
