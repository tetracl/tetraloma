// Design: "Workspace layout", "Testing and validation", "Cargo features"; ADR-0059, ADR-0060,
// ADR-0074, ADR-0075.
//! Device and parallel test support below the mesh: the test device chosen by
//! [`TEST_DEVICE_VAR`] ([`test_client`], [`test_client_at`], [`supports`], [`bitwise_device`]),
//! precision tolerances ([`TOL_F32`], [`TOL_F64`]), communicator and `IndexMap` checks
//! ([`comm_checks`]), random ghost layouts ([`ghost_layout`], [`ghost_layout_sized`]), the shared
//! primitive and scatter checks ([`primitive_checks`], [`scatter_checks`]), and re-exports of
//! `tetraloma-comm-testing` ([`ThreadComm`], [`check_world_size`], [`check_world_size_against`],
//! [`EXPECT_RANKS_VAR`]).
//!
//! This crate lives in the repository and is not published. It is for the developers of tetraloma
//! to test the foundation crates (`tetraloma-device`, `tetraloma-parallel` and
//! `tetraloma-foundation-tests`) without depending on a mesh crate. Application programs wrap
//! a `cubecl::Device` in `tetraloma::Device`, as [Compute devices] in the [user book] explains.
//!
//! [user book]: https://tetracl.github.io/tetraloma/
//! [Compute devices]: https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time

pub mod comm_checks;
pub mod isolated;
pub mod primitive_checks;
pub mod scatter_checks;

pub use comm_checks::{ghost_layout, ghost_layout_sized};
pub use isolated::{
    ISOLATED_TEST_CHILD_VAR, IsolatedRunError, run_isolated_thread_ranks, try_run_isolated_case,
};
pub use tetraloma_comm_testing::{
    EXPECT_RANKS_VAR, ThreadComm, check_world_size, check_world_size_against,
};

use cubecl::Device;
use cubecl::device::{DeviceUnavailable, MetalDevice, WgpuDeviceKind};
use cubecl::prelude::*;
use cubecl::server::{IoError, ServerError};
use tetraloma_device::Client;
use tetraloma_device::{DeviceBuffer, KernelKind, LaunchPlan, debug_assert_bindings};

/// Run device tests on separate communicator threads. Each rank gets at
/// most its share of the available CPU workers, even for an explicit pool.
/// The cap is scoped to the rank callback and has no effect on CubeCL.
///
/// ```
/// let ranks = tetraloma_testing_base::run_thread_ranks(2, |_| 1);
/// assert_eq!(ranks, [1, 1]);
/// ```
pub fn run_thread_ranks<R: Send>(n: usize, f: impl Fn(ThreadComm) -> R + Sync) -> Vec<R> {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    ThreadComm::run(n, |comm| {
        tetraloma_device::testing::with_native_thread_cap((available / n).max(1), || f(comm))
    })
}

/// The environment variable that names the test device.
pub const TEST_DEVICE_VAR: &str = "TETRALOMA_TEST_DEVICE";

/// The client of the device named by the `TETRALOMA_TEST_DEVICE` environment variable.
///
/// | `TETRALOMA_TEST_DEVICE` | Device | Feature of tetraloma-testing-base |
/// | --- | --- | --- |
/// | unset, empty, `cpu` or `cubecl-cpu` | `Device::cpu()` | `cpu` (default) |
/// | `native-cpu` | `Client::cpu()` | built in |
/// | `cuda` | `Device::cuda(0)` | `cuda` |
/// | `hip` | `Device::rocm(0)` | `hip` |
/// | `vulkan` | `Device::vulkan(WgpuDeviceKind::DefaultDevice)` | `vulkan` |
/// | `metal` | `Device::metal_msl(WgpuDeviceKind::DefaultDevice)` | `metal` |
/// | `metal-native` | `Device::metal(MetalDevice::DefaultDevice)` | `metal-native` |
/// | `wgpu` | `Device::wgpu(WgpuDeviceKind::DefaultDevice)` | `wgpu` |
///
/// `tetraloma-testing` forwards the same runtime features for workspace and mesh-crate runs.
///
/// # Panics
///
/// If the value names no device above, if this build does not link the runtime (the message
/// names the feature to turn on), or if the machine has no such device. Every message contains
/// `DeviceUnavailable`.
///
/// # Example
///
/// ```
/// let client = tetraloma_testing_base::test_client();
/// let properties = client.properties();
/// assert!(properties.hardware.max_bindings >= 6);
/// ```
pub fn test_client() -> Client {
    test_client_at(0)
}

/// Select the CubeCL backend for reference, raw kernel and deferred-error
/// tests. Use the CPU runtime when the selected backend is native.
pub fn cubecl_reference_client() -> Client {
    let backend = match selected_backend() {
        TestBackend::NativeCpu => TestBackend::CubeclCpu,
        backend => backend,
    };
    Client::from_cubecl(backend.open_cubecl(0).client())
}

/// The CubeCL device selected by [`test_client`], for testing device conversions.
///
/// # Panics
///
/// As [`test_client`] when unavailable, and for `native-cpu` which has no CubeCL device.
///
/// # Example
///
/// ```
/// # if tetraloma_testing_base::test_client().is_native_cpu() {
/// #     assert!(std::panic::catch_unwind(tetraloma_testing_base::cubecl_test_device).is_err());
/// # } else {
/// let raw = tetraloma_testing_base::cubecl_test_device();
/// let client = tetraloma_device::Device::from(raw).client().unwrap();
/// assert!(client.same_backend_domain(&tetraloma_testing_base::test_client()));
/// # }
/// ```
pub fn cubecl_test_device() -> Device {
    selected_backend().open_cubecl(0)
}

fn selected_backend() -> TestBackend {
    let value = std::env::var(TEST_DEVICE_VAR).ok();
    TestBackend::parse(value.as_deref()).unwrap_or_else(|message| panic!("{message}"))
}

/// The client of GPU `index` of the backend `TETRALOMA_TEST_DEVICE` names, for a rank that opens
/// the GPU of [`tetraloma_parallel::local_gpu_index`] (ADR-0060 item 1): `Device::cuda(index)`
/// and `Device::rocm(index)` on CUDA and HIP; the other backends ignore `index` and open the
/// device of [`test_client`].
///
/// # Panics
///
/// As [`test_client`], and if the machine has no GPU `index`.
///
/// # Example
///
/// ```
/// let client = tetraloma_testing_base::test_client_at(0);
/// assert!(client.properties().hardware.max_bindings >= 6);
/// ```
pub fn test_client_at(index: usize) -> Client {
    match selected_backend() {
        TestBackend::NativeCpu => Client::cpu()
            .unwrap_or_else(|e| panic!("{TEST_DEVICE_VAR}=native-cpu: DeviceUnavailable: {e}")),
        backend => Client::from_cubecl(backend.open_cubecl(index).client()),
    }
}

/// The client of the CPU runtime, whatever `TETRALOMA_TEST_DEVICE` says: the f64 side of f32-vs-f64
/// comparisons on devices without f64 (docs/plans/M3.md, question 15).
///
/// # Example
///
/// ```
/// let client = tetraloma_testing_base::cpu_client();
/// assert!(tetraloma_testing_base::supports::<f64>(&client));
/// ```
#[cfg(feature = "cpu")]
pub fn cpu_client() -> Client {
    cubecl_cpu_client()
}

/// Explicit CubeCL CPU reference, independent of the selected test backend.
///
/// ```
/// let reference = tetraloma_testing_base::cubecl_cpu_client();
/// assert_eq!(reference.name(), "cpu");
/// assert!(reference.as_cubecl().is_some());
/// ```
#[cfg(feature = "cpu")]
pub fn cubecl_cpu_client() -> Client {
    Client::from_cubecl(TestBackend::CubeclCpu.open_cubecl(0).client())
}

/// Relative tolerance of f32 results (docs/design.md, "Testing and validation").
pub const TOL_F32: f64 = 1e-5;

/// Relative tolerance of f64 results (docs/design.md, "Testing and validation").
pub const TOL_F64: f64 = 1e-12;

/// Whether results on the test device are compared bitwise: true on the CPU runtime, where
/// every lane computes exactly what the scalar kernel computes and nothing is contracted.
///
/// # Example
///
/// ```
/// // Unset TETRALOMA_TEST_DEVICE is the CPU runtime.
/// if std::env::var("TETRALOMA_TEST_DEVICE").unwrap_or_default().is_empty() {
///     assert!(tetraloma_testing_base::bitwise_device());
/// }
/// ```
pub fn bitwise_device() -> bool {
    let value = std::env::var(TEST_DEVICE_VAR).ok();
    matches!(
        TestBackend::parse(value.as_deref()),
        Ok(TestBackend::CubeclCpu | TestBackend::NativeCpu)
    )
}

/// Whether the device supports `T` in any way (`DeviceProperties::supports_type`).
///
/// # Example
///
/// ```
/// let client = tetraloma_testing_base::test_client();
/// assert!(tetraloma_testing_base::supports::<f32>(&client));
/// ```
pub fn supports<T: CubeElement>(client: &Client) -> bool {
    client.properties().supports_type(T::cube_type())
}

#[cube(launch_unchecked)]
fn propagate_taint_kernel(src: &[u32], dst: &mut [u32], items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    if first == 0 {
        dst[0] = src[0];
    }
}

/// Extracts CubeCL's `failure` ID when `err` reports a single `IoError::BufferTooBig` root.
fn buffer_too_big_failure_id(err: &ServerError) -> Option<u64> {
    match err {
        ServerError::Unwritten { failure, root, .. }
            if matches!(root.as_ref(), ServerError::Io(IoError::BufferTooBig { .. })) =>
        {
            Some(*failure)
        }
        ServerError::Several { errors, .. } if errors.len() == 1 => {
            buffer_too_big_failure_id(&errors[0])
        }
        _ => None,
    }
}

/// Attaches a deferred CubeCL buffer failure (`IoError::BufferTooBig`) to `buf` without panicking
/// or poisoning the device, for tests of buffer-attached error propagation.
///
/// The helper reserves an intentionally oversized handle (`max_page_size + 64` bytes, which
/// CubeCL's arena rejects immediately without allocating memory) and launches a 1-word copy from
/// it into `buf`; CubeCL's `ExecuteScope` skips execution and propagates the deferred failure onto
/// `buf`.
///
/// # Panics
///
/// If `size_of::<T>()` is smaller than 4 bytes or if CubeCL does not propagate the exact
/// `IoError::BufferTooBig` failure ID from the unallocated source handle onto `buf`.
///
/// # Example
///
/// ```
/// use tetraloma_device::DeviceBuffer;
///
/// let client = tetraloma_testing_base::cubecl_reference_client();
/// let mut buf = DeviceBuffer::<f32>::zeros(&client, 4).unwrap();
/// tetraloma_testing_base::taint_buffer(&mut buf);
/// assert!(buf.to_host().is_err());
/// ```
pub fn taint_buffer<T: CubeElement>(buf: &mut DeviceBuffer<T>) {
    assert!(
        size_of::<T>() >= size_of::<u32>(),
        "taint_buffer requires elements of at least 4 bytes"
    );
    let client = buf.client();
    let max_page =
        usize::try_from(client.properties().memory.max_page_size).unwrap_or(usize::MAX - 64);
    let bad_bytes = max_page.saturating_add(64);
    let raw = client.as_cubecl().expect("taint requires CubeCL");
    let view = buf.as_cubecl().unwrap();
    let bad = raw.empty(bad_bytes);
    let src_err = raw
        .check([&bad])
        .expect_err("expected oversized Client::empty to carry a deferred failure");
    let src_id = buffer_too_big_failure_id(&src_err).unwrap_or_else(|| {
        panic!("expected BufferTooBig root on oversized empty({bad_bytes}), got: {src_err}")
    });
    let plan = LaunchPlan::elementwise(client, KernelKind::Scalar, 1, size_of::<u32>(), 1, 1)
        .expect("1-word scalar LaunchPlan must succeed");
    debug_assert_bindings(client, 2);
    // SAFETY: `bad` carries an unallocated `IoError::BufferTooBig` failure so CubeCL's
    // `ExecuteScope::launching` skips the kernel without touching memory and propagates the error
    // onto `buf`; `buf` also holds at least `VECTOR_PAD` elements (>= 16 `u32` words), and `plan`
    // comes from `LaunchPlan::elementwise` for 1 `u32` item (`items_per_unit >= 1`).
    unsafe {
        propagate_taint_kernel::launch_unchecked(
            raw,
            plan.cube_count,
            plan.cube_dim,
            BufferArg::from_raw_parts(bad, 1),
            BufferArg::from_raw_parts(view.handle().clone(), 1),
            plan.items_per_unit,
        );
        tetraloma_device::native_exec::record_cubecl_launch();
    }
    let dst_err = raw
        .check([view.handle()])
        .expect_err("expected propagate_taint_kernel to attach deferred failure to target buffer");
    let dst_id = buffer_too_big_failure_id(&dst_err).unwrap_or_else(|| {
        panic!("expected BufferTooBig root on tainted target buffer, got: {dst_err}")
    });
    assert_eq!(
        dst_id, src_id,
        "target buffer must carry the same BufferTooBig failure ID as the unallocated source"
    );
}

/// A backend `TETRALOMA_TEST_DEVICE` can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TestBackend {
    CubeclCpu,
    NativeCpu,
    Cuda,
    Hip,
    Vulkan,
    Metal,
    MetalNative,
    Wgpu,
}

impl TestBackend {
    const ALL: [TestBackend; 8] = [
        TestBackend::CubeclCpu,
        TestBackend::NativeCpu,
        TestBackend::Cuda,
        TestBackend::Hip,
        TestBackend::Vulkan,
        TestBackend::Metal,
        TestBackend::MetalNative,
        TestBackend::Wgpu,
    ];

    /// The value of `TETRALOMA_TEST_DEVICE`.
    fn name(self) -> &'static str {
        match self {
            TestBackend::CubeclCpu => "cubecl-cpu",
            TestBackend::NativeCpu => "native-cpu",
            TestBackend::Cuda => "cuda",
            TestBackend::Hip => "hip",
            TestBackend::Vulkan => "vulkan",
            TestBackend::Metal => "metal",
            TestBackend::MetalNative => "metal-native",
            TestBackend::Wgpu => "wgpu",
        }
    }

    /// The backend `value` names; unset or empty is the CPU runtime.
    fn parse(value: Option<&str>) -> Result<TestBackend, String> {
        let value = value.unwrap_or("");
        if matches!(value, "" | "cpu") {
            return Ok(TestBackend::CubeclCpu);
        }
        TestBackend::ALL
            .into_iter()
            .find(|backend| backend.name() == value)
            .ok_or_else(|| {
                let names: Vec<_> = TestBackend::ALL.iter().map(|b| b.name()).collect();
                format!(
                    "{TEST_DEVICE_VAR}={value}: DeviceUnavailable: unknown device, expected one of cpu, {}",
                    names.join(", ")
                )
            })
    }

    fn open_cubecl(self, index: usize) -> Device {
        self.device_at(index)
            .unwrap_or_else(|error| panic!("{}", self.unavailable(error)))
    }

    /// The first device of this backend.
    fn device(self) -> Result<Device, DeviceUnavailable> {
        match self {
            TestBackend::CubeclCpu => Device::cpu(),
            TestBackend::NativeCpu => {
                panic!("{TEST_DEVICE_VAR}=native-cpu: DeviceUnavailable: no CubeCL device")
            }
            TestBackend::Cuda => Device::cuda(0),
            TestBackend::Hip => Device::rocm(0),
            TestBackend::Vulkan => Device::vulkan(WgpuDeviceKind::DefaultDevice),
            TestBackend::Metal => Device::metal_msl(WgpuDeviceKind::DefaultDevice),
            TestBackend::MetalNative => Device::metal(MetalDevice::DefaultDevice),
            TestBackend::Wgpu => Device::wgpu(WgpuDeviceKind::DefaultDevice),
        }
    }

    /// GPU `index` of CUDA and HIP; the first device of the other backends.
    fn device_at(self, index: usize) -> Result<Device, DeviceUnavailable> {
        match self {
            TestBackend::Cuda => Device::cuda(index),
            TestBackend::Hip => Device::rocm(index),
            _ => self.device(),
        }
    }

    /// The panic message when the device cannot be opened.
    fn unavailable(self, error: DeviceUnavailable) -> String {
        let name = self.name();
        let feature = if self == Self::CubeclCpu { "cpu" } else { name };
        match error {
            DeviceUnavailable::NotLinked(_) => format!(
                "{TEST_DEVICE_VAR}={name} needs --features tetraloma-testing-base/{feature} \
                 (or tetraloma-testing/{feature}, which forwards to it) \
                 (DeviceUnavailable: {error})"
            ),
            DeviceUnavailable::NoSuchDevice { .. } => {
                format!("{TEST_DEVICE_VAR}={name}: DeviceUnavailable: {error}")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::device::RuntimeId;

    #[test]
    fn unset_and_empty_are_the_cpu_runtime() {
        assert_eq!(TestBackend::parse(None), Ok(TestBackend::CubeclCpu));
        for name in ["", "cpu", "cubecl-cpu"] {
            assert_eq!(TestBackend::parse(Some(name)), Ok(TestBackend::CubeclCpu));
        }
        assert_eq!(
            TestBackend::parse(Some("native-cpu")),
            Ok(TestBackend::NativeCpu)
        );
    }

    #[test]
    fn every_name_parses_to_its_backend() {
        for backend in TestBackend::ALL {
            assert_eq!(TestBackend::parse(Some(backend.name())), Ok(backend));
        }
        assert_eq!(
            TestBackend::parse(Some("metal-native")),
            Ok(TestBackend::MetalNative)
        );
    }

    #[test]
    fn unknown_names_are_device_unavailable() {
        for value in ["gpu", "CUDA", " cpu", "rocm", "metal_native"] {
            let message = TestBackend::parse(Some(value)).expect_err(value);
            assert!(message.contains("DeviceUnavailable"), "{message}");
            assert!(
                message.starts_with(&format!("TETRALOMA_TEST_DEVICE={value}:")),
                "{message}"
            );
            assert!(message.contains("metal-native"), "{message}");
        }
    }

    #[test]
    fn not_linked_names_the_feature() {
        let message = TestBackend::Cuda.unavailable(DeviceUnavailable::NotLinked(RuntimeId::Cuda));
        assert!(
            message.starts_with(
                "TETRALOMA_TEST_DEVICE=cuda needs --features tetraloma-testing-base/cuda"
            ),
            "{message}"
        );
        assert!(message.contains("tetraloma-testing/cuda"), "{message}");
        assert!(message.contains("DeviceUnavailable"), "{message}");
    }

    #[test]
    fn no_such_device_is_device_unavailable() {
        let error = DeviceUnavailable::NoSuchDevice {
            runtime: RuntimeId::Wgpu,
            available: 0,
        };
        let message = TestBackend::Vulkan.unavailable(error);
        assert!(
            message.starts_with("TETRALOMA_TEST_DEVICE=vulkan: DeviceUnavailable:"),
            "{message}"
        );
    }

    #[test]
    #[cfg(not(feature = "hip"))]
    fn unlinked_runtimes_are_not_linked() {
        assert!(matches!(
            TestBackend::Hip.device(),
            Err(DeviceUnavailable::NotLinked(_))
        ));
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn the_cpu_device_opens() {
        assert!(TestBackend::CubeclCpu.device().is_ok());
    }

    #[test]
    fn native_rank_budget_is_scoped_to_the_callback() {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let c = Client::cpu_with_threads(available).unwrap();
        let units = || {
            tetraloma_device::device_properties(&c)
                .hardware
                .max_units_per_cube as usize
        };
        let ranks = run_thread_ranks(3, |_| units());
        assert_eq!(ranks, [(available / 3).max(1); 3]);
        assert_eq!(ThreadComm::run(3, |_| units()), [available; 3]);
    }

    #[test]
    fn taint_buffer_marks_target_without_poisoning_device() {
        let client = cubecl_reference_client();
        let mut bad = DeviceBuffer::<f32>::zeros(&client, 4).unwrap();
        taint_buffer(&mut bad);
        assert!(bad.to_host().is_err());
        let good = DeviceBuffer::from_host(&client, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(good.to_host().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }
}
