//! Test hooks (ADR-0009). Only with the Cargo feature `testing`, which is off by default and not
//! part of the stable API; tetraloma-testing-base and tetraloma-testing turn it on for every
//! workspace test.
//!
//! The overrides are scoped and thread-local, because tetraloma runs one host thread per mesh.
//! Precedence: the scoped per-kind override, then the scoped override, then the environment
//! variable (`TETRALOMA_VECTOR_SIZE`, `TETRALOMA_QUAD_TILE`), then vector-policy.toml (ADR-0015).
//! The CPU units and the performance-core count have scoped overrides only (ADR-0017).
//!
//! Without the feature this module is private and holds only the accessors the rest of the
//! crate reads its properties through.

use std::sync::Arc;

use crate::Client;
use cubecl::ir::DeviceProperties;

#[cfg(feature = "testing")]
use std::cell::RefCell;

use crate::{CpuUnits, KernelKind, LaunchPlan, VectorSizeOverride};

#[cfg(feature = "testing")]
thread_local! {
    static PROPERTIES: RefCell<Option<Arc<DeviceProperties>>> = const { RefCell::new(None) };
    static VECTOR_SIZE: RefCell<Option<VectorSizeOverride>> = const { RefCell::new(None) };
    static QUAD_TILE: RefCell<Option<usize>> = const { RefCell::new(None) };
    /// The per-kind overrides in scope, innermost last.
    static KIND_VECTOR_SIZE: RefCell<Option<Vec<(KernelKind, VectorSizeOverride)>>> =
        const { RefCell::new(None) };
    static CPU_BLOCK: RefCell<Option<usize>> = const { RefCell::new(None) };
    static CPU_UNITS: RefCell<Option<CpuUnits>> = const { RefCell::new(None) };
    /// `Some(cores)` replaces the detected performance-core count.
    static PERFORMANCE_CORES: RefCell<Option<Option<u32>>> = const { RefCell::new(None) };
    static NATIVE_CAP: RefCell<Option<usize>> = const { RefCell::new(None) };
    static LAUNCHES: RefCell<Option<BackendLaunchCounts>> = const { RefCell::new(None) };
    static PLANS: RefCell<Option<Vec<(KernelKind, LaunchPlan)>>> = const { RefCell::new(None) };
}

// ADR-0012: kernel launchers in every crate read device limits through it, so the limits that
// `testing::with_properties` injects reach them.
/// The properties of `client`'s device that tetraloma's kernels use: its limits (bindings, cube
/// sizes, shared memory, the largest allocation) and the types it supports.
///
/// They are the client's own properties, `client.properties()`. tetraloma's own tests may replace
/// them for a scope to imitate a device with smaller limits; a program sees the device's real ones.
/// Read them to choose a launch shape for a kernel of your own, or to check for f64 before you
/// build a mesh ([f64 support](https://tetracl.github.io/tetraloma/devices.html#f64-support)).
///
/// # Example
///
/// ```
/// use tetraloma_device::device_properties;
///
/// // A client from `tetraloma_device::Device::cpu().client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let props = device_properties(&client);
/// assert_eq!(props.memory.max_page_size, client.properties().memory.max_page_size);
/// ```
pub fn device_properties(client: &Client) -> Arc<DeviceProperties> {
    properties(client)
}

/// The properties tetraloma-device reads for `client`: the injected ones inside
/// [`with_properties`], else the client's own.
pub(crate) fn properties(client: &Client) -> Arc<DeviceProperties> {
    #[cfg(feature = "testing")]
    if let Some(props) = PROPERTIES.with_borrow(Clone::clone) {
        return props;
    }
    if let Some(raw) = client.as_cubecl() {
        return raw.properties_shared();
    }
    let ctx = client.native().unwrap();
    let mut props = ctx.properties.clone();
    let limit = ctx.pool.current_num_threads().min(native_thread_cap()) as u32;
    if props.hardware.max_units_per_cube > limit || props.hardware.num_cpu_cores > Some(limit) {
        let hw = &mut Arc::make_mut(&mut props).hardware;
        hw.max_units_per_cube = hw.max_units_per_cube.min(limit);
        hw.max_cube_dim.0 = hw.max_cube_dim.0.min(limit);
        hw.num_cpu_cores = hw.num_cpu_cores.map(|n| n.min(limit));
    }
    props
}

/// The scoped vector-size override of [`with_vector_size`], if any.
pub(crate) fn vector_override() -> Option<VectorSizeOverride> {
    #[cfg(feature = "testing")]
    return VECTOR_SIZE.with(|v| *v.borrow());
    #[cfg(not(feature = "testing"))]
    None
}

/// The innermost scoped override of [`with_kind_vector_size`] for `kind`, if any.
pub(crate) fn kind_vector_override(kind: KernelKind) -> Option<VectorSizeOverride> {
    #[cfg(feature = "testing")]
    return KIND_VECTOR_SIZE.with(|v| {
        v.borrow().as_ref().and_then(|stack| {
            stack
                .iter()
                .rev()
                .find(|(k, _)| *k == kind)
                .map(|(_, v)| *v)
        })
    });
    #[cfg(not(feature = "testing"))]
    {
        let _ = kind;
        None
    }
}

/// The scoped CPU block override of [`with_cpu_block_bytes`], if any.
pub(crate) fn cpu_block_override() -> Option<usize> {
    #[cfg(feature = "testing")]
    return CPU_BLOCK.with(|b| *b.borrow());
    #[cfg(not(feature = "testing"))]
    None
}

/// The scoped CPU units override of [`with_cpu_units`], if any.
pub(crate) fn cpu_units_override() -> Option<CpuUnits> {
    #[cfg(feature = "testing")]
    return CPU_UNITS.with(|u| *u.borrow());
    #[cfg(not(feature = "testing"))]
    None
}

/// The performance-core count plans use: the scoped one of [`with_performance_cores`], else the
/// detected one (macOS), else `None`.
pub(crate) fn performance_cores() -> Option<u32> {
    #[cfg(feature = "testing")]
    if let Some(cores) = PERFORMANCE_CORES.with(|c| *c.borrow()) {
        return cores;
    }
    crate::cores::performance_cores()
}

/// The scoped tile-width override of [`with_quad_tile`], if any.
pub(crate) fn quad_tile_override() -> Option<usize> {
    #[cfg(feature = "testing")]
    return QUAD_TILE.with(|t| *t.borrow());
    #[cfg(not(feature = "testing"))]
    None
}

/// Records `plan` when [`record_plans`] is active on this thread.
pub(crate) fn record(kind: KernelKind, plan: &LaunchPlan) {
    #[cfg(feature = "testing")]
    PLANS.with(|p| {
        if let Some(plans) = p.borrow_mut().as_mut() {
            plans.push((kind, plan.clone()));
        }
    });
    #[cfg(not(feature = "testing"))]
    let _ = (kind, plan);
}

/// Sets a thread-local override for the duration of `f` and restores the previous value
/// afterwards, also when `f` panics.
#[cfg(feature = "testing")]
fn scoped<T: 'static, R>(
    key: &'static std::thread::LocalKey<RefCell<Option<T>>>,
    value: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore<T: 'static> {
        key: &'static std::thread::LocalKey<RefCell<Option<T>>>,
        previous: Option<T>,
    }
    impl<T: 'static> Drop for Restore<T> {
        fn drop(&mut self) {
            let previous = self.previous.take();
            self.key.with(|cell| *cell.borrow_mut() = previous);
        }
    }
    let previous = key.with(|cell| cell.borrow_mut().replace(value));
    let _restore = Restore { key, previous };
    f()
}

/// Replaces the properties tetraloma-device reads (limits, device class, vector sizes) for buffers
/// and plans made inside `f`; tests clone `client.properties()` and modify it. Nested calls
/// restore the outer properties when they return.
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::with_properties;
/// use tetraloma_device::{DeviceBuffer, DeviceError};
///
/// let client = tetraloma_testing_base::test_client();
/// let mut props = client.properties().clone();
/// props.memory.max_page_size = 1024;
/// with_properties(props, || {
///     assert!(DeviceBuffer::<u32>::uninit(&client, 256).is_ok());
///     assert!(matches!(
///         DeviceBuffer::<u32>::uninit(&client, 257),
///         Err(DeviceError::AllocationTooLarge { bytes: 1088, max: 1024 })
///     ));
/// });
/// ```
#[cfg(feature = "testing")]
pub fn with_properties<R>(props: DeviceProperties, f: impl FnOnce() -> R) -> R {
    scoped(&PROPERTIES, Arc::new(props), f)
}

/// Forces the vector size of plans made inside `f`. It takes precedence over
/// `TETRALOMA_VECTOR_SIZE`; `Fixed(n)` and `Widest` stay clamped by the kernel's `max_vector`
/// and the device's `hardware.max_vector_size` (ADR-0011).
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::with_vector_size;
/// use tetraloma_device::{KernelKind, LaunchPlan, VectorSizeOverride};
///
/// let client = tetraloma_testing_base::test_client();
/// let plan = with_vector_size(VectorSizeOverride::Fixed(2), || {
///     LaunchPlan::elementwise(&client, KernelKind::Copy, 100, 4, 16, 1)
/// })
/// .unwrap();
/// assert_eq!(plan.vector_size, 2);
/// ```
#[cfg(feature = "testing")]
pub fn with_vector_size<R>(v: VectorSizeOverride, f: impl FnOnce() -> R) -> R {
    if let VectorSizeOverride::Fixed(n) = v {
        assert!(
            crate::policy::is_vector_size(n),
            "with_vector_size: Fixed({n}) is not a power of two dividing VECTOR_PAD"
        );
    }
    scoped(&VECTOR_SIZE, v, f)
}

/// Forces `VectorPolicy::quad_tile` inside `f`. It takes precedence over `TETRALOMA_QUAD_TILE`.
///
/// # Example
///
/// ```
/// use tetraloma_device::VectorPolicy;
/// use tetraloma_device::testing::with_quad_tile;
///
/// let client = tetraloma_testing_base::test_client();
/// assert_eq!(with_quad_tile(4, || VectorPolicy::for_client(&client).quad_tile(8)), 4);
/// ```
#[cfg(feature = "testing")]
pub fn with_quad_tile<R>(tile: usize, f: impl FnOnce() -> R) -> R {
    assert!(
        crate::policy::is_vector_size(tile),
        "with_quad_tile: {tile} is not 1, 2, 4, 8 or 16"
    );
    scoped(&QUAD_TILE, tile, f)
}

/// Vector size of one family; takes precedence over [`with_vector_size`], the environment and
/// the policy for that kind. Other kinds are unaffected (ADR-0015). Nested calls for other
/// kinds add to it; the innermost call for a kind wins. `Fixed(n)` and `Widest` stay clamped
/// as in [`with_vector_size`].
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::{with_kind_vector_size, with_vector_size};
/// use tetraloma_device::{KernelKind, LaunchPlan, VectorSizeOverride};
///
/// let client = tetraloma_testing_base::test_client();
/// let plan = |kind| LaunchPlan::elementwise(&client, kind, 100, 4, 16, 1).unwrap().vector_size;
/// let (sort, scan) = with_vector_size(VectorSizeOverride::Fixed(2), || {
///     with_kind_vector_size(KernelKind::SortDigits, VectorSizeOverride::Scalar, || {
///         (plan(KernelKind::SortDigits), plan(KernelKind::ScanTile))
///     })
/// });
/// assert_eq!(sort, 1);
/// assert_eq!(scan, 2.min(client.properties().hardware.max_vector_size));
/// ```
#[cfg(feature = "testing")]
pub fn with_kind_vector_size<R>(
    kind: KernelKind,
    v: VectorSizeOverride,
    f: impl FnOnce() -> R,
) -> R {
    if let VectorSizeOverride::Fixed(n) = v {
        assert!(
            crate::policy::is_vector_size(n),
            "with_kind_vector_size: Fixed({n}) is not a power of two dividing VECTOR_PAD"
        );
    }
    let mut stack = KIND_VECTOR_SIZE.with(|s| s.borrow().clone().unwrap_or_default());
    stack.push((kind, v));
    scoped(&KIND_VECTOR_SIZE, stack, f)
}

/// CPU block target, a power of two from 4 to 64 KiB, for plans made inside `f` (ADR-0015). It
/// replaces `VectorPolicy::cpu_block_bytes` for every kind on CPU devices and has no effect on
/// GPUs; plans still round blocks to whole 128-byte lines.
///
/// # Panics
///
/// If `bytes` is not a power of two from 4 KiB to 64 KiB.
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::with_cpu_block_bytes;
/// use tetraloma_device::{DeviceClass, KernelKind, VectorPolicy};
///
/// let client = tetraloma_testing_base::test_client();
/// let block = with_cpu_block_bytes(64 << 10, || {
///     VectorPolicy::for_client(&client).cpu_block_bytes(KernelKind::Gather, 8)
/// });
/// if DeviceClass::for_client(&client) != DeviceClass::Gpu {
///     assert_eq!(block, Some(64 << 10));
/// }
/// ```
#[cfg(feature = "testing")]
pub fn with_cpu_block_bytes<R>(bytes: usize, f: impl FnOnce() -> R) -> R {
    assert!(
        crate::policy::is_cpu_block_bytes(bytes),
        "with_cpu_block_bytes: {bytes} is not a power of two from 4 KiB to 64 KiB"
    );
    scoped(&CPU_BLOCK, bytes, f)
}

/// CPU units for plans made inside `f`, in place of `VectorPolicy::cpu_units` for every kind
/// on CPU devices (ADR-0017); no effect on GPUs. `Performance` still uses the
/// performance-core count only where it is smaller than `max_units_per_cube`.
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::{with_cpu_units, with_performance_cores};
/// use tetraloma_device::{CpuUnits, DeviceClass, KernelKind, LaunchPlan};
///
/// let client = tetraloma_testing_base::test_client();
/// let all = LaunchPlan::elementwise(&client, KernelKind::Reduce, 1 << 20, 4, 16, 1).unwrap();
/// let plan = with_performance_cores(Some(1), || {
///     with_cpu_units(CpuUnits::Performance, || {
///         LaunchPlan::elementwise(&client, KernelKind::Reduce, 1 << 20, 4, 16, 1)
///     })
/// })
/// .unwrap();
/// if DeviceClass::for_client(&client) != DeviceClass::Gpu {
///     assert_eq!(plan.cube_dim.num_elems(), 1.min(all.cube_dim.num_elems()));
/// }
/// ```
#[cfg(feature = "testing")]
pub fn with_cpu_units<R>(units: CpuUnits, f: impl FnOnce() -> R) -> R {
    scoped(&CPU_UNITS, units, f)
}

/// Replaces the detected performance-core count inside `f`; `None` means the CPU has no
/// separate performance cores, so `CpuUnits::Performance` keeps all hardware threads.
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::{with_cpu_units, with_performance_cores};
/// use tetraloma_device::{CpuUnits, KernelKind, LaunchPlan};
///
/// let client = tetraloma_testing_base::test_client();
/// let units = |cores| {
///     with_performance_cores(cores, || {
///         with_cpu_units(CpuUnits::Performance, || {
///             LaunchPlan::elementwise(&client, KernelKind::Fill, 1000, 4, 16, 1)
///         })
///     })
///     .unwrap()
///     .cube_dim
///     .num_elems()
/// };
/// let all = with_cpu_units(CpuUnits::All, || {
///     LaunchPlan::elementwise(&client, KernelKind::Fill, 1000, 4, 16, 1)
/// })
/// .unwrap();
/// assert_eq!(units(None), all.cube_dim.num_elems());
/// ```
#[cfg(feature = "testing")]
pub fn with_performance_cores<R>(cores: Option<u32>, f: impl FnOnce() -> R) -> R {
    scoped(&PERFORMANCE_CORES, cores, f)
}

/// The plans made inside `f` by `LaunchPlan::elementwise` and `LaunchPlan::per_group`, in
/// order, so a test can assert the vector size (and the units per group) it ran at. An
/// enclosing `record_plans` sees them too.
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::record_plans;
/// use tetraloma_device::{KernelKind, LaunchPlan};
///
/// let client = tetraloma_testing_base::test_client();
/// let (_, plans) = record_plans(|| LaunchPlan::elementwise(&client, KernelKind::Reduce, 64, 4, 16, 2));
/// assert_eq!(plans.len(), 1);
/// assert_eq!(plans[0].0, KernelKind::Reduce);
/// ```
#[cfg(feature = "testing")]
pub fn record_plans<R>(f: impl FnOnce() -> R) -> (R, Vec<(KernelKind, LaunchPlan)>) {
    struct Restore {
        previous: Option<Vec<(KernelKind, LaunchPlan)>>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            let mut previous = self.previous.take();
            PLANS.with(|p| {
                let mut p = p.borrow_mut();
                // On a panic inside `f` the inner plans are still passed on to the outer scope.
                if let (Some(outer), Some(inner)) = (previous.as_mut(), p.take()) {
                    outer.extend(inner);
                }
                *p = previous;
            });
        }
    }
    let previous = PLANS.with(|p| p.borrow_mut().replace(Vec::new()));
    let restore = Restore { previous };
    let result = f();
    let plans = PLANS.with(|p| p.borrow().clone().unwrap_or_default());
    drop(restore);
    (result, plans)
}

#[cfg(feature = "testing")]
mod foreign_server {
    use std::sync::{Arc, Mutex};

    use cubecl::bytes::Bytes;
    use cubecl::dry_run::LaunchMode;
    use cubecl::future::DynFut;
    use cubecl::ir::features::Features;
    use cubecl::ir::{
        DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties,
        TargetProperties, VectorSize,
    };
    use cubecl::logging::ServerLogger;
    use cubecl::prelude::*;
    use cubecl::profile::{ProfileDuration, TimingMethod};
    use cubecl::server::{
        BufferBinding, CopyDescriptor, Handle, IoError, KernelArguments, MemoryLayout,
        MemoryLayoutDescriptor, MemoryLayoutPolicy, ProfileError, ProfilingToken, Server,
        ServerCommunication, ServerError, ServerStorage, ServerUtilities,
    };
    use cubecl::{CubeKernel, MemoryAllocationMode, StreamMemoryReport};
    use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
    use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
    use cubecl_runtime::memory_management::ManagedMemoryHandle;
    use cubecl_runtime::storage::{ComputeStorage, ManagedResource, StorageHandle, StorageId};

    /// The name of each test server, at the index of its device.
    static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

    /// The streams on which every `sync` of a test server fails.
    pub(super) static FAILED: Mutex<Vec<StreamId>> = Mutex::new(Vec::new());

    struct ForeignStorage;

    impl ComputeStorage for ForeignStorage {
        type Resource = ();
        fn alignment(&self) -> usize {
            64
        }
        fn get(&mut self, _: &StorageHandle) -> Result<(), IoError> {
            unimplemented!("ForeignTestServer does not map storage")
        }
        fn alloc(&mut self, _: u64) -> Result<StorageHandle, IoError> {
            unimplemented!("ForeignTestServer does not allocate storage")
        }
        fn dealloc(&mut self, _: StorageId) {}
        fn flush(&mut self) {}
        fn bytes_allocated(&self) -> u64 {
            0
        }
    }

    struct ForeignLayoutPolicy;

    impl MemoryLayoutPolicy for ForeignLayoutPolicy {
        fn apply(
            &self,
            service: ServiceId,
            stream_id: StreamId,
            descriptors: &[MemoryLayoutDescriptor],
        ) -> (Handle, Vec<MemoryLayout>) {
            let total: u64 = descriptors
                .iter()
                .map(|d| (d.shape.num_elements() * d.elem_size) as u64)
                .sum();
            let base = Handle::new(service, stream_id, total);
            let mut offset = 0_u64;
            let mut layouts = Vec::with_capacity(descriptors.len());
            for d in descriptors {
                let bytes = (d.shape.num_elements() * d.elem_size) as u64;
                let end = offset + bytes;
                let h = base.clone().offset_start(offset).offset_end(total - end);
                offset = end;
                let mut strides = vec![1_usize; d.shape.len()];
                for i in (1..d.shape.len()).rev() {
                    strides[i - 1] = strides[i] * d.shape[i];
                }
                layouts.push(MemoryLayout::new(h, strides));
            }
            (base, layouts)
        }
    }

    #[derive(Debug)]
    struct ForeignTestServer {
        utilities: Arc<ServerUtilities>,
        /// A real server keeps a handle of every allocation, which `Handle::can_mut` counts.
        memory: Vec<ManagedMemoryHandle>,
    }

    impl DeviceService for ForeignTestServer {
        fn init(device_id: DeviceId) -> Self {
            let name = NAMES.lock().unwrap()[usize::from(device_id.index_id)];
            let mem = MemoryDeviceProperties::new(1 << 30, 64).with_max_memory(1 << 30);
            let hw = HardwareProperties {
                load_width: 32,
                plane_size_min: 1,
                plane_size_max: 1,
                max_bindings: 64,
                max_shared_memory_size: 16 * 1024,
                max_cube_count: (65535, 65535, 65535),
                num_cpu_cores: Some(1),
                last_level_cache_size: None,
                max_units_per_cube: 64,
                max_cube_dim: (64, 64, 64),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                max_vector_size: VectorSize::MAX,
                vector_register_count: Some(16),
                cube_mma_reserved_shared_memory: 0,
            };
            let props = DeviceProperties::new(
                Features::default(),
                mem,
                hw,
                TimingMethod::Device,
                DeviceIdentity {
                    name: name.to_owned(),
                    fingerprint: name.to_owned(),
                    physical: None,
                },
            );
            let (utilities, _captures) = ServerUtilities::init(
                ServiceId::of::<Self>(device_id),
                name,
                props,
                TargetProperties {
                    mma: Default::default(),
                },
                Arc::new(ServerLogger::default()),
                ForeignLayoutPolicy,
            );
            Self {
                utilities: Arc::new(utilities),
                memory: Vec::new(),
            }
        }

        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::clone(&self.utilities) as ServerUtilitiesHandle
        }
    }

    impl ServerCommunication for ForeignTestServer {}

    impl Server for ForeignTestServer {
        fn initialize_memory(
            &mut self,
            memory: ManagedMemoryHandle,
            _: u64,
            _: StreamId,
        ) -> Result<(), ServerError> {
            self.memory.retain(|memory| !memory.is_free());
            self.memory.push(memory);
            Ok(())
        }
        fn logger(&self) -> Arc<ServerLogger> {
            Arc::clone(&self.utilities.logger)
        }
        fn utilities(&self) -> Arc<ServerUtilities> {
            Arc::clone(&self.utilities)
        }
        fn read(
            &mut self,
            _: Vec<CopyDescriptor>,
            _: StreamId,
        ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
            unimplemented!("ForeignTestServer does not read memory")
        }
        fn write(&mut self, _: Vec<(CopyDescriptor, Bytes)>, _: StreamId) {}
        fn sync(
            &mut self,
            _: Vec<BufferBinding>,
            stream: StreamId,
        ) -> DynFut<Result<(), ServerError>> {
            let failed = FAILED.lock().unwrap().contains(&stream);
            let result = match failed {
                true => Err(ServerError::Generic {
                    reason: "test failure".into(),
                    backtrace: BackTrace::capture(),
                }),
                false => Ok(()),
            };
            Box::pin(core::future::ready(result))
        }
        fn check(&mut self, _: Vec<BufferBinding>, _: StreamId) -> Result<(), ServerError> {
            Ok(())
        }
        unsafe fn launch(
            &mut self,
            _: Box<dyn CubeKernel>,
            _: CubeCount,
            _: KernelArguments,
            _: StreamId,
            _: LaunchMode,
        ) {
            unimplemented!("ForeignTestServer does not execute kernels")
        }
        fn flush(&mut self, _: StreamId) -> Result<(), ServerError> {
            Ok(())
        }
        fn memory_report(&mut self, _: StreamId) -> Option<StreamMemoryReport> {
            None
        }
        fn memory_cleanup(&mut self, _: StreamId) -> Result<(), ServerError> {
            Ok(())
        }
        fn start_profile(&mut self, _: StreamId) -> Result<ProfilingToken, ServerError> {
            unimplemented!("ForeignTestServer does not profile")
        }
        fn end_profile(
            &mut self,
            _: StreamId,
            _: ProfilingToken,
        ) -> Result<ProfileDuration, ProfileError> {
            unimplemented!("ForeignTestServer does not profile")
        }
        fn allocation_mode(&mut self, _: MemoryAllocationMode, _: StreamId) {}
    }

    impl ServerStorage for ForeignTestServer {
        type Storage = ForeignStorage;
        fn get_resource(
            &mut self,
            _: BufferBinding,
            _: StreamId,
        ) -> Result<ManagedResource<()>, ServerError> {
            unimplemented!("ForeignTestServer has no storage resource")
        }
    }

    pub(super) fn client(name: &'static str) -> Client {
        let index = {
            let mut names = NAMES.lock().unwrap();
            names.iter().position(|n| *n == name).unwrap_or_else(|| {
                names.push(name);
                names.len() - 1
            })
        };
        let index = u16::try_from(index).expect("too many test servers");
        Client::load::<ForeignTestServer>(DeviceId::new(0x7e7a, index))
    }
}

/// Returns a client for an isolated dummy compute server whose service id and device properties
/// are distinct from every real runtime, for mixed-device error tests (ADR-0095).
///
/// Only available with the non-stable `testing` feature. Supports buffer creation
/// (`DeviceBuffer::from_host` / `uninit`) so callers can pass foreign handles to another client
/// and verify `ServerError::ForeignHandle` rejection without launching kernels or depending on a
/// runtime feature.
///
/// # Example
///
/// ```
/// use tetraloma_device::testing::foreign_client;
///
/// let real = tetraloma_testing_base::test_client();
/// let other = foreign_client();
/// assert!(!real.same_backend_domain(&other));
/// ```
#[cfg(feature = "testing")]
pub fn foreign_client() -> Client {
    foreign_client_named("foreign-test")
}

/// As [`foreign_client`], with `name` as the runtime's name, for checks that go by the name. Each
/// name is a device of its own. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub fn foreign_client_named(name: &'static str) -> Client {
    Client::from_cubecl(foreign_server::client(name))
}

/// Runs `f` while every `sync` of a [`foreign_client`] on the current stream fails, as after a device
/// fault. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub fn with_failing_foreign_syncs<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(cubecl_environment::stream::StreamId);
    impl Drop for Reset {
        fn drop(&mut self) {
            foreign_server::FAILED
                .lock()
                .unwrap()
                .retain(|stream| *stream != self.0);
        }
    }
    let reset = Reset(cubecl_environment::stream::StreamId::current());
    foreign_server::FAILED.lock().unwrap().push(reset.0);
    f()
}

/// Actual kernel dispatches on the calling thread, independent of plans. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BackendLaunchCounts {
    pub native: usize,
    pub cubecl: usize,
}

/// Runs a closure and returns its result and dispatch counts. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub fn record_backend_launches<R>(f: impl FnOnce() -> R) -> (R, BackendLaunchCounts) {
    // Nested recorders observe deltas in the same counters, even across unwind.
    if let Some(start) = LAUNCHES.with_borrow(|c| *c) {
        let result = f();
        let end = LAUNCHES.with_borrow(|c| c.unwrap());
        return (
            result,
            BackendLaunchCounts {
                native: end.native - start.native,
                cubecl: end.cubecl - start.cubecl,
            },
        );
    }
    scoped(&LAUNCHES, BackendLaunchCounts::default(), || {
        (f(), LAUNCHES.with_borrow(|c| c.unwrap()))
    })
}

#[inline]
pub(crate) fn dispatched(native: bool) {
    #[cfg(feature = "testing")]
    LAUNCHES.with_borrow_mut(|c| {
        if let Some(counts) = c {
            if native {
                counts.native += 1;
            } else {
                counts.cubecl += 1;
            }
        }
    });
    #[cfg(not(feature = "testing"))]
    let _ = native;
}

pub(crate) fn native_thread_cap() -> usize {
    #[cfg(feature = "testing")]
    return NATIVE_CAP.with_borrow(|cap| cap.unwrap_or(usize::MAX));
    #[cfg(not(feature = "testing"))]
    usize::MAX
}

/// Limit numerical parallelism on this rank thread. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub fn with_native_thread_cap<R>(max_threads: usize, f: impl FnOnce() -> R) -> R {
    assert!(max_threads > 0);
    scoped(&NATIVE_CAP, native_thread_cap().min(max_threads), f)
}

/// Whether a worker has no caller-side overrides or plan recorder. Not stable API.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub fn overrides_are_clear() -> bool {
    PROPERTIES.with_borrow(Option::is_none)
        && VECTOR_SIZE.with_borrow(Option::is_none)
        && KIND_VECTOR_SIZE.with_borrow(Option::is_none)
        && QUAD_TILE.with_borrow(Option::is_none)
        && CPU_BLOCK.with_borrow(Option::is_none)
        && CPU_UNITS.with_borrow(Option::is_none)
        && PERFORMANCE_CORES.with_borrow(Option::is_none)
        && NATIVE_CAP.with_borrow(Option::is_none)
        && LAUNCHES.with_borrow(Option::is_none)
        && PLANS.with_borrow(Option::is_none)
}

#[cfg(all(test, feature = "testing"))]
#[test]
fn overrides_are_clear_tracks_every_scope() {
    let props = tetraloma_testing_base::test_client().properties().clone();
    let active = || assert!(!overrides_are_clear());
    assert!(overrides_are_clear());
    with_properties(props, active);
    with_vector_size(VectorSizeOverride::Scalar, active);
    with_kind_vector_size(KernelKind::Copy, VectorSizeOverride::Scalar, active);
    with_quad_tile(8, active);
    with_cpu_block_bytes(4096, active);
    with_cpu_units(CpuUnits::Performance, active);
    with_performance_cores(Some(1), active);
    record_plans(active);
    with_native_thread_cap(1, active);
    record_backend_launches(active);
    assert!(overrides_are_clear());
}

#[cfg(all(test, feature = "testing"))]
mod tests {
    use super::*;
    use crate::{DeviceBuffer, copy, fill, native_exec::*};
    tetraloma_testing_base::gpu_tests! { use crate::histogram; }

    /// Plans, empty launches and rejected ones do not count, and an inner scope's launches count in
    /// the outer one too.
    #[test]
    fn record_backend_launches_counts_actual_dispatches_only() {
        let native = Client::cpu_with_threads(2).unwrap();
        let foreign = foreign_client();
        let mut empty = DeviceBuffer::<u32>::uninit(&native, 0).unwrap();
        let mut other = DeviceBuffer::<u32>::uninit(&foreign, 0).unwrap();
        let (_, counts) = record_backend_launches(|| {
            NativePlan::elementwise(&native, KernelKind::Copy, 8, 4, 16, 1).unwrap();
            LaunchPlan::elementwise(&foreign, KernelKind::Fill, 8, 4, 16, 1).unwrap();
            fill(&mut empty, 1).unwrap();
            copy(&empty.share(), &mut empty).unwrap();
            assert!(matches!(
                copy(&empty, &mut other),
                Err(crate::DeviceError::BackendMismatch)
            ));
            assert!(matches!(
                copy(&other, &mut empty),
                Err(crate::DeviceError::BackendMismatch)
            ));
        });
        assert_eq!((counts.native, counts.cubecl), (0, 0));
        let (_, counts) = record_backend_launches(|| {
            let mut b = DeviceBuffer::<f64>::zeros(&native, 17).unwrap();
            fill(&mut b, 3.).unwrap();
            let (_, inner) = record_backend_launches(|| copy(&b.share(), &mut b).unwrap());
            assert_eq!((inner.native, inner.cubecl), (1, 0));
            assert_eq!(b.deep_clone().unwrap().to_host().unwrap(), [3.; 17]);
        });
        // Zeros, fill, aliased copy and deep clone.
        assert_eq!((counts.native, counts.cubecl), (4, 0));
    }

    tetraloma_testing_base::gpu_tests! {
        /// Three launches of the same two-bin plan and the zeros of the bins.
        #[test]
        fn record_backend_launches_counts_every_launch_of_a_gpu_plan() {
            let gpu = crate::client::gpu_test_client();
            let values = DeviceBuffer::from_host(&gpu, &[0u32, 2, 4]).unwrap();
            let mut props = gpu.properties().clone();
            props.hardware.max_shared_memory_size = 8;
            let (bins, counts) =
                record_backend_launches(|| with_properties(props, || histogram(&values, 5)));
            assert_eq!(bins.unwrap().to_host().unwrap(), [1, 0, 1, 0, 1]);
            assert_eq!((counts.native, counts.cubecl), (0, 4));
        }
    }

    #[test]
    fn foreign_client_named_reports_its_name() {
        let [cuda, metal, again] = ["cuda", "metal", "cuda"].map(foreign_client_named);
        assert_eq!((cuda.name(), metal.name()), ("cuda", "metal"));
        assert_eq!(foreign_client().name(), "foreign-test");
        assert!(cuda.same_backend_domain(&again));
        assert!(!cuda.same_backend_domain(&metal));
        assert!(!cuda.same_backend_domain(&foreign_client()));
    }

    #[test]
    fn with_failing_foreign_syncs_fails_the_current_stream_only() {
        let sync = || {
            let client = foreign_client();
            cubecl::future::block_on(client.as_cubecl().unwrap().sync())
        };
        assert!(sync().is_ok());
        with_failing_foreign_syncs(|| {
            assert!(sync().unwrap_err().to_string().contains("test failure"));
            assert!(std::thread::spawn(sync).join().unwrap().is_ok());
        });
        assert!(sync().is_ok());
        let unwound =
            std::panic::catch_unwind(|| with_failing_foreign_syncs(|| panic!("expected")));
        assert!(unwound.is_err() && sync().is_ok());
    }

    #[test]
    fn with_native_thread_cap_bounds_parallel_chunks() {
        use std::{sync::Mutex, thread};
        let client = Client::cpu_with_threads(4).unwrap();
        let ids = Mutex::new(std::collections::HashSet::new());
        let mut data = vec![0u32; 4097];
        with_native_thread_cap(1, || {
            with_native_thread_cap(3, || {
                assert_eq!(properties(&client).hardware.num_cpu_cores, Some(1));
                let plan = NativePlan::elementwise(&client, KernelKind::Copy, data.len(), 4, 16, 1)
                    .unwrap();
                assert_eq!(plan.threads(), 1);
                par_chunks_mut(&client, &mut data, 3, |chunk| {
                    ids.lock().unwrap().insert(thread::current().id());
                    assert!(overrides_are_clear());
                    chunk.fill(5);
                });
            })
        });
        assert_eq!(properties(&client).hardware.num_cpu_cores, Some(4));
        let ids = ids.into_inner().unwrap();
        assert_eq!(ids.len(), 1);
        assert!(!ids.contains(&thread::current().id()));
        assert_eq!(data, vec![5; 4097]);
        assert!(overrides_are_clear());
    }
}
