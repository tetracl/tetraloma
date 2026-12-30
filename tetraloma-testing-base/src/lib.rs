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

/// Keeps its items in a build with a GPU runtime feature of this crate, and drops them otherwise.
///
/// It holds the tests that need a GPU: GPU strategies, cooperating units, deferred buffer errors
/// and kernels of the test's own. A CPU build does not compile them, so none passes there without
/// running. The features are this crate's, whatever crate the tests are in. In a build with a GPU
/// feature, `TETRALOMA_TEST_DEVICE` must name that GPU.
///
/// rustfmt does not look inside the macro. Longer tests go into a file of their own:
/// `gpu_tests! { mod strategies; }`.
///
/// ```
/// tetraloma_testing_base::gpu_tests! {
///     fn gpu() -> tetraloma_device::Client {
///         tetraloma_testing_base::cubecl_reference_client()
///     }
/// }
/// ```
#[cfg(any(
    feature = "cuda",
    feature = "hip",
    feature = "vulkan",
    feature = "metal",
    feature = "metal-native",
    feature = "wgpu"
))]
#[macro_export]
macro_rules! gpu_tests {
    ($($items:tt)*) => { $($items)* };
}

/// Keeps its items in a build with a GPU runtime feature of this crate, and drops them otherwise.
/// This build has none.
#[cfg(not(any(
    feature = "cuda",
    feature = "hip",
    feature = "vulkan",
    feature = "metal",
    feature = "metal-native",
    feature = "wgpu"
)))]
#[macro_export]
macro_rules! gpu_tests {
    ($($items:tt)*) => {};
}

/// The environment variable that names the test device.
pub const TEST_DEVICE_VAR: &str = "TETRALOMA_TEST_DEVICE";

/// The client of the device named by the `TETRALOMA_TEST_DEVICE` environment variable.
///
/// | `TETRALOMA_TEST_DEVICE` | Device | Feature of tetraloma-testing-base |
/// | --- | --- | --- |
/// | unset, empty, `cpu` or `native-cpu` | `Client::cpu()` | built in |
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

gpu_tests! {
    /// The GPU that [`TEST_DEVICE_VAR`] names, for tests that need CubeCL: GPU strategies, raw kernels
    /// and deferred errors. It exists only in builds with a GPU runtime feature, as the items of
    /// [`gpu_tests!`] do.
    ///
    /// # Panics
    ///
    /// As [`test_client`], and if the variable names the CPU.
    pub fn cubecl_reference_client() -> Client {
        Client::from_cubecl(cubecl_test_device().client())
    }
}

/// The CubeCL device selected by [`test_client`], for testing device conversions.
///
/// # Panics
///
/// As [`test_client`] when unavailable, and for the CPU, which has no CubeCL device.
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
            .unwrap_or_else(|e| panic!("{TEST_DEVICE_VAR}=cpu: DeviceUnavailable: {e}")),
        backend => Client::from_cubecl(backend.open_cubecl(index).client()),
    }
}

/// The device `TETRALOMA_TEST_DEVICE` names, if it is a GPU: for tests that run on the native CPU
/// backend in every build and on a GPU too where there is one.
///
/// # Panics
///
/// As [`test_client`].
///
/// # Example
///
/// ```
/// let gpu = tetraloma_testing_base::selected_gpu();
/// assert_eq!(gpu.is_none(), tetraloma_testing_base::test_client().is_native_cpu());
/// ```
pub fn selected_gpu() -> Option<Client> {
    let client = test_client();
    (!client.is_native_cpu()).then_some(client)
}

/// Pairs of clients whose buffers do not mix, for tests of the errors: the client to build on,
/// which runs kernels, the other one, and whether both are CubeCL servers. Two servers give
/// `ServerError::ForeignHandle`, and the native CPU backend and a server `BackendMismatch`.
///
/// A CPU build has the native backend against
/// [`foreign_client`](tetraloma_device::testing::foreign_client), which runs nothing. With a GPU
/// selected, there are also both directions between it and the native backend, and the GPU against
/// that other server.
///
/// ```
/// for (client, other, servers) in tetraloma_testing_base::mismatched_clients() {
///     assert!(!client.same_backend_domain(&other));
///     assert_eq!(servers, !client.is_native_cpu() && !other.is_native_cpu());
/// }
/// ```
pub fn mismatched_clients() -> Vec<(Client, Client, bool)> {
    let foreign = tetraloma_device::testing::foreign_client();
    let native = cpu_client();
    let mut pairs = vec![(native.clone(), foreign.clone(), false)];
    if let Some(gpu) = selected_gpu() {
        pairs.extend([
            (native.clone(), gpu.clone(), false),
            (gpu.clone(), native, false),
            (gpu, foreign, true),
        ]);
    }
    pairs
}

/// The properties of a made-up GPU with 256 units per cube, 32 KiB of shared memory and the
/// scalar types of the CPU: under
/// [`with_properties`](tetraloma_device::testing::with_properties), a client that runs nothing
/// plans as a GPU does.
///
/// ```
/// use tetraloma_device::{DeviceClass, testing};
///
/// let client = testing::foreign_client();
/// testing::with_properties(tetraloma_testing_base::gpu_properties(), || {
///     assert_eq!(DeviceClass::for_client(&client), DeviceClass::Gpu);
/// });
/// ```
pub fn gpu_properties() -> cubecl::ir::DeviceProperties {
    let mut props = cpu_client().properties().clone();
    let hw = &mut props.hardware;
    hw.num_cpu_cores = None;
    hw.vector_register_count = None;
    hw.max_units_per_cube = 256;
    hw.max_cube_dim = (256, 256, 256);
    hw.max_cube_count = (65_535, 65_535, 65_535);
    hw.max_shared_memory_size = 32 << 10;
    props
}

/// The client of the native CPU backend, whatever `TETRALOMA_TEST_DEVICE` says: the f64 side of
/// f32-vs-f64 comparisons on devices without f64 (docs/plans/M3.md, question 15).
///
/// # Example
///
/// ```
/// let client = tetraloma_testing_base::cpu_client();
/// assert!(client.is_native_cpu());
/// assert!(tetraloma_testing_base::supports::<f64>(&client));
/// ```
pub fn cpu_client() -> Client {
    Client::cpu().unwrap_or_else(|e| panic!("the native CPU backend does not open: {e}"))
}

/// Relative tolerance of f32 results (docs/design.md, "Testing and validation").
pub const TOL_F32: f64 = 1e-5;

/// Relative tolerance of f64 results (docs/design.md, "Testing and validation").
pub const TOL_F64: f64 = 1e-12;

/// Whether results on the test device are compared bitwise: true on the CPU backend, where
/// every lane computes exactly what the scalar kernel computes.
///
/// # Example
///
/// ```
/// // Unset TETRALOMA_TEST_DEVICE is the CPU backend.
/// if std::env::var("TETRALOMA_TEST_DEVICE").unwrap_or_default().is_empty() {
///     assert!(tetraloma_testing_base::bitwise_device());
/// }
/// ```
pub fn bitwise_device() -> bool {
    let value = std::env::var(TEST_DEVICE_VAR).ok();
    TestBackend::parse(value.as_deref()) == Ok(TestBackend::NativeCpu)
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
/// If `buf` is not on a GPU, if `size_of::<T>()` is smaller than 4 bytes, or if CubeCL does not propagate the exact
/// `IoError::BufferTooBig` failure ID from the unallocated source handle onto `buf`.
///
/// # Example
///
/// ```
/// use tetraloma_device::DeviceBuffer;
///
/// let client = tetraloma_testing_base::test_client();
/// if !client.is_native_cpu() {
///     let mut buf = DeviceBuffer::<f32>::zeros(&client, 4).unwrap();
///     tetraloma_testing_base::taint_buffer(&mut buf);
///     assert!(buf.to_host().is_err());
/// }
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
    NativeCpu,
    Cuda,
    Hip,
    Vulkan,
    Metal,
    MetalNative,
    Wgpu,
}

impl TestBackend {
    const ALL: [TestBackend; 7] = [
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
            TestBackend::NativeCpu => "native-cpu",
            TestBackend::Cuda => "cuda",
            TestBackend::Hip => "hip",
            TestBackend::Vulkan => "vulkan",
            TestBackend::Metal => "metal",
            TestBackend::MetalNative => "metal-native",
            TestBackend::Wgpu => "wgpu",
        }
    }

    /// The backend `value` names; unset, empty or `cpu` is the native CPU backend.
    fn parse(value: Option<&str>) -> Result<TestBackend, String> {
        let value = value.unwrap_or("");
        if matches!(value, "" | "cpu") {
            return Ok(TestBackend::NativeCpu);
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
            TestBackend::NativeCpu => panic!(
                "{TEST_DEVICE_VAR} names the CPU: DeviceUnavailable: no CubeCL device; name a GPU"
            ),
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
        match error {
            DeviceUnavailable::NotLinked(_) => format!(
                "{TEST_DEVICE_VAR}={name} needs --features tetraloma-testing-base/{name} \
                 (or tetraloma-testing/{name}, which forwards to it) \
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
    fn unset_empty_and_cpu_are_the_native_backend() {
        assert_eq!(TestBackend::parse(None), Ok(TestBackend::NativeCpu));
        for name in ["", "cpu", "native-cpu"] {
            assert_eq!(TestBackend::parse(Some(name)), Ok(TestBackend::NativeCpu));
        }
    }

    #[test]
    fn gpu_tests_are_compiled_only_with_a_gpu_feature() {
        let gpu_feature = cfg!(feature = "cuda")
            || cfg!(feature = "hip")
            || cfg!(feature = "vulkan")
            || cfg!(feature = "metal")
            || cfg!(feature = "metal-native")
            || cfg!(feature = "wgpu");
        // The macro's constant, where it exists, hides the one of the glob import.
        mod kept_or_not {
            pub mod none {
                #[allow(dead_code)]
                pub const COMPILED: bool = false;
            }
            super::super::gpu_tests! {
                pub const COMPILED: bool = true;
            }
            #[allow(unused_imports)]
            pub use none::*;
        }
        assert_eq!(kept_or_not::COMPILED, gpu_feature);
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
        for value in ["gpu", "CUDA", " cpu", "rocm", "metal_native", "cubecl-cpu"] {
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
    fn the_cpu_client_is_native() {
        assert!(cpu_client().is_native_cpu());
        assert_eq!(
            bitwise_device(),
            test_client().is_native_cpu(),
            "bitwise comparisons are for the CPU backend"
        );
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

    gpu_tests! {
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
}
