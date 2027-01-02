// Design: "Dependency rules" 3 (the only tetraloma crate that uses CubeCL runtime types);
// Listings S1, S1b, S2, B5; ADR-0074.
//! Device buffers, device limits, launch plans and parallel primitives: the device layer of
//! tetraloma.
//!
//! - [`DeviceBuffer`] is a typed array in device memory, with the explicit copies to and from
//!   the host; [`DeviceStrided`] and [`DeviceCsr`] hold the rows of a connectivity.
//! - [`Real`] is the scalar type of a mesh, `f32` or `f64`, [`FieldScalar`] names the real and
//!   complex coefficient scalars (`f32`, `f64`, `Complex<f32>` and `Complex<f64>`), and
//!   [`check_precision`] tells whether a device supports a real scalar.
//! - [`LaunchPlan`] chooses the launch shape of tetraloma's kernels from the device's limits and
//!   the built-in [`VectorPolicy`].
//! - [`primitives`] holds the deterministic device algorithms tetraloma is built on: fill,
//!   copy, gather and scatter, pack and unpack, reductions, prefix sums, a radix sort and
//!   run-length encoding.
//! - [`DeviceError`] and [`Result`] report errors of the device layer.
//!
//! The facade crate `tetraloma` re-exports what a program needs from here. The chapter
//! [Compute devices](https://tetracl.github.io/tetraloma/devices.html) explains how to open a
//! device, which precisions it supports and when data moves between host and device.

#[cfg(feature = "tetrabridge")]
mod bridge;
mod buffer;
mod client;
mod cores;
mod device_error;
mod native;
mod plan;
mod policy;
mod precision;
pub mod primitives;
mod simd;

#[cfg(feature = "testing")]
pub mod testing;
#[cfg(not(feature = "testing"))]
mod testing;

pub use buffer::{CubeclBufferView, DeviceBuffer, DeviceCsr, DeviceStrided, VECTOR_PAD, pad_len};
pub use client::{AllocationId, Client, Device};
// ADR-0026, item 12: re-exported for tetraloma-parallel, which has no cubecl dependency.
/// CubeCL's trait for types that device buffers can hold. The chapter [Compute
/// devices](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time)
/// shows how to get a client.
pub use cubecl::prelude::CubeElement;
// ADR-0076: re-exported for tetraloma-parallel's `ParallelError`, which has no cubecl dependency.
/// CubeCL's compute-server error type, re-exported for callers that inspect server errors without
/// depending on `cubecl` directly. See [Errors from the compute
/// server](https://tetracl.github.io/tetraloma/troubleshooting.html#errors-from-the-compute-server).
pub use cubecl::server::ServerError;
pub use device_error::{DeviceError, Result};
pub use plan::{LaunchPlan, debug_assert_bindings};
pub use policy::{CpuUnits, DeviceClass, KernelKind, VectorPolicy, VectorSizeOverride};
pub use precision::{FieldScalar, Real, check_precision};
pub use primitives::*;
pub use testing::device_properties;

/// Test entry points for comparing Scalar and runtime-selected SIMD. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub use simd::simd_test;

// Dependency rule 7; docs/plans/M25.md, T1.
/// Internal SIMD vectors for host kernels, run by `native_exec::NativePlan::dispatch_simd`. Not
/// part of the stable API.
#[doc(hidden)]
pub mod native_simd {
    pub use crate::simd::{Chunk, NativeReal, SimdArch, SimdTier, SimdVec, Single, tile_steps};
}

/// Internal host dispatch and borrowing. Not part of the stable API.
#[doc(hidden)]
pub use native::exec as native_exec;
