use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use cubecl::{MemoryScope, future::block_on, ir::DeviceProperties, prelude::Client as CubeClient};

use crate::native::pool::NativeCpuContext;
use crate::{CubeElement, DeviceBuffer, DeviceError, Result};

/// Identifies one live allocation across [buffer views](https://tetracl.github.io/tetraloma/devices.html#hostdevice-transfers).
/// Sharing preserves this identity. Copying into new storage creates a fresh one.
///
/// # Example
///
/// ```
/// # let client = tetraloma_testing_base::test_client();
/// let a = tetraloma_device::DeviceBuffer::from_host(&client, &[1u32]).unwrap();
/// let id: tetraloma_device::AllocationId = a.allocation_id();
/// assert_eq!(id, a.share().allocation_id());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationId(u64);

impl AllocationId {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(
            NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |i| i.checked_add(1))
                .expect("allocation IDs exhausted"),
        )
    }
}

/// A [compute device](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time)
/// chosen at run time. Select the built-in CPU or wrap a CubeCL device.
///
/// # Example
///
/// ```
/// let device = tetraloma_device::Device::cpu();
/// let client = device.client().unwrap();
/// assert!(client.is_native_cpu());
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Device {
    /// The built-in CPU with the shared process pool.
    Cpu,
    /// The built-in CPU with the specified number of workers.
    CpuWithThreads(usize),
    /// A device opened by a linked CubeCL runtime.
    CubeCl(cubecl::Device),
}

impl From<cubecl::Device> for Device {
    fn from(device: cubecl::Device) -> Self {
        Self::CubeCl(device)
    }
}

impl Device {
    /// Selects a [CubeCL device](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time).
    ///
    /// # Example
    ///
    /// ```
    /// // `cuda` fails where the program has no CUDA runtime or the machine no such GPU.
    /// if let Ok(gpu) = cubecl::Device::cuda(0) {
    ///     let client = tetraloma_device::Device::from_cubecl(gpu).client().unwrap();
    ///     assert!(client.as_cubecl().is_some());
    /// }
    /// ```
    pub fn from_cubecl(device: cubecl::Device) -> Self {
        device.into()
    }

    /// Opens a [client](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time)
    /// for submitting work to this device.
    ///
    /// # Errors
    ///
    /// For native devices, opening the pool can fail as described by
    /// [`Client::cpu`] and [`Client::cpu_with_threads`].
    ///
    /// # Example
    ///
    /// ```
    /// let device = tetraloma_device::Device::cpu();
    /// assert_eq!(device.client().unwrap().name(), "native-cpu");
    /// ```
    pub fn client(&self) -> Result<Client> {
        match self {
            Self::CubeCl(device) => Ok(Client::from_cubecl(device.client())),
            Self::Cpu => Client::cpu(),
            Self::CpuWithThreads(n) => Client::cpu_with_threads(*n),
        }
    }

    /// Selects the [native CPU](https://tetracl.github.io/tetraloma/devices.html#the-cpu-runtime)
    /// with the shared process pool. The pool uses `TETRALOMA_CPU_THREADS` or the available parallelism.
    /// [`Self::client`] validates the setting when opening the device.
    ///
    /// # Example
    ///
    /// ```
    /// let client = tetraloma_device::Device::cpu().client().unwrap();
    /// assert!(client.is_native_cpu());
    /// ```
    pub fn cpu() -> Self {
        Self::Cpu
    }

    /// Selects the [native CPU](https://tetracl.github.io/tetraloma/devices.html#the-cpu-runtime)
    /// with a dedicated worker pool. The worker count must be positive and overrides `TETRALOMA_CPU_THREADS`.
    /// [`Self::client`] validates the setting when opening the device.
    ///
    /// # Example
    ///
    /// ```
    /// let client = tetraloma_device::Device::cpu_with_threads(2).client().unwrap();
    /// assert!(client.is_native_cpu());
    /// ```
    pub fn cpu_with_threads(threads: usize) -> Self {
        Self::CpuWithThreads(threads)
    }
}

enum Backend {
    CubeCl {
        client: CubeClient,
        /// The context of a client made by [`Client::from_bridge`], which covers its stream.
        #[cfg(feature = "tetrabridge")]
        bridge: Option<tetrabridge::Context>,
    },
    NativeCpu(NativeCpuContext),
}

/// A shared connection to one [compute device](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time).
/// Cloning a client keeps the same backend and allocation domain.
///
/// # Example
///
/// ```
/// let client = tetraloma_device::Device::cpu().client().unwrap();
/// assert_eq!(client.clone().name(), client.name());
/// ```
#[derive(Clone)]
pub struct Client(Arc<Backend>);

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

impl Client {
    /// Opens the [native CPU](https://tetracl.github.io/tetraloma/devices.html#the-cpu-runtime)
    /// with the shared process pool. The pool uses `TETRALOMA_CPU_THREADS` or the available parallelism.
    ///
    /// # Errors
    ///
    /// A zero thread count gives [`DeviceError::LengthMismatch`]. A malformed or
    /// excessive `TETRALOMA_CPU_THREADS` value or a failure to create the pool
    /// gives [`DeviceError::UnsupportedBackend`].
    ///
    /// # Example
    ///
    /// ```
    /// let client = tetraloma_device::Client::cpu().unwrap();
    /// assert!(client.is_native_cpu());
    /// ```
    pub fn cpu() -> Result<Self> {
        Ok(Self(Arc::new(Backend::NativeCpu(NativeCpuContext::new(
            None,
        )?))))
    }

    /// Opens the [native CPU](https://tetracl.github.io/tetraloma/devices.html#the-cpu-runtime)
    /// with a dedicated worker pool. The worker count must be positive and overrides `TETRALOMA_CPU_THREADS`.
    ///
    /// # Errors
    ///
    /// Zero gives [`DeviceError::LengthMismatch`]. A count above the pool's
    /// maximum gives [`DeviceError::TooLarge`]. A failure to create the worker
    /// threads gives [`DeviceError::UnsupportedBackend`].
    ///
    /// # Example
    ///
    /// ```
    /// let client = tetraloma_device::Client::cpu_with_threads(2).unwrap();
    /// assert!(client.is_native_cpu());
    /// ```
    pub fn cpu_with_threads(threads: usize) -> Result<Self> {
        Ok(Self(Arc::new(Backend::NativeCpu(NativeCpuContext::new(
            Some(threads),
        )?))))
    }

    /// Wraps an existing [CubeCL connection](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time).
    ///
    /// # Example
    ///
    /// ```
    /// // The connection of a GPU, from `cubecl::Device::cuda(0)?.client()`.
    /// # let raw = tetraloma_device::testing::foreign_client().as_cubecl().unwrap().clone();
    /// let client = tetraloma_device::Client::from_cubecl(raw.clone());
    /// assert_eq!(client.name(), raw.name());
    /// ```
    pub fn from_cubecl(client: CubeClient) -> Self {
        Self(Arc::new(Backend::CubeCl {
            client,
            #[cfg(feature = "tetrabridge")]
            bridge: None,
        }))
    }

    /// Wraps `client`, which must be fixed to the stream that `context` covers.
    #[cfg(feature = "tetrabridge")]
    pub(crate) fn with_bridge(client: CubeClient, context: tetrabridge::Context) -> Self {
        Self(Arc::new(Backend::CubeCl {
            client,
            bridge: Some(context),
        }))
    }

    /// The context of a client made by [`Client::from_bridge`].
    #[cfg(feature = "tetrabridge")]
    pub(crate) fn bridge(&self) -> Option<&tetrabridge::Context> {
        match &*self.0 {
            Backend::CubeCl { bridge, .. } => bridge.as_ref(),
            Backend::NativeCpu(_) => None,
        }
    }

    /// Borrows the underlying client for [custom kernels](https://tetracl.github.io/tetraloma/tutorials/kernels.html#the-launch).
    /// Returns `None` for backends outside CubeCL.
    ///
    /// # Example
    ///
    /// ```
    /// // The client of a GPU, from `tetraloma_device::Device::from(cubecl::Device::cuda(0)?).client()?`.
    /// # let client = tetraloma_device::testing::foreign_client();
    /// assert_eq!(client.as_cubecl().unwrap().name(), client.name());
    /// ```
    pub fn as_cubecl(&self) -> Option<&CubeClient> {
        match &*self.0 {
            Backend::CubeCl { client, .. } => Some(client),
            Backend::NativeCpu(_) => None,
        }
    }

    pub(crate) fn native(&self) -> Result<&NativeCpuContext> {
        match &*self.0 {
            Backend::NativeCpu(ctx) => Ok(ctx),
            Backend::CubeCl { .. } => Err(DeviceError::BackendMismatch),
        }
    }

    pub(crate) fn cubecl(&self) -> Result<&CubeClient> {
        self.as_cubecl()
            .ok_or(DeviceError::UnsupportedBackend("CubeCL"))
    }

    /// Whether work runs directly on the host, on tetraloma's own
    /// [CPU backend](https://tetracl.github.io/tetraloma/devices.html#the-cpu-runtime).
    ///
    /// # Example
    ///
    /// ```
    /// let client = tetraloma_device::Client::cpu().unwrap();
    /// assert!(client.is_native_cpu());
    /// ```
    pub fn is_native_cpu(&self) -> bool {
        matches!(*self.0, Backend::NativeCpu(_))
    }

    /// The name of the [runtime](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time).
    ///
    /// # Example
    ///
    /// ```
    /// # let client = tetraloma_testing_base::test_client();
    /// assert!(!client.name().is_empty());
    /// ```
    pub fn name(&self) -> &'static str {
        match &*self.0 {
            Backend::CubeCl { client, .. } => client.name(),
            Backend::NativeCpu(_) => "native-cpu",
        }
    }

    /// The [device's capabilities](https://tetracl.github.io/tetraloma/devices.html#choosing-a-device-at-run-time)
    /// and memory limits.
    ///
    /// # Example
    ///
    /// ```
    /// # let client = tetraloma_testing_base::test_client();
    /// assert!(client.properties().memory.max_page_size > 0);
    /// ```
    pub fn properties(&self) -> &DeviceProperties {
        match &*self.0 {
            Backend::CubeCl { client, .. } => client.properties(),
            Backend::NativeCpu(ctx) => &ctx.properties,
        }
    }

    /// Waits for queued [device work](https://tetracl.github.io/tetraloma/devices.html#hostdevice-transfers)
    /// and reports any synchronisation failure.
    ///
    /// # Example
    ///
    /// ```
    /// # let client = tetraloma_testing_base::test_client();
    /// client.sync().unwrap();
    /// ```
    pub fn sync(&self) -> Result<()> {
        if let Some(c) = self.as_cubecl() {
            block_on(c.sync())?;
        }
        Ok(())
    }

    /// Internal compatibility check before dispatch. Not stable API.
    #[doc(hidden)]
    pub fn check_buffer<T: CubeElement>(&self, buf: &DeviceBuffer<T>) -> Result<()> {
        if !self.same_backend_domain(buf.client()) {
            if self.is_native_cpu() != buf.client().is_native_cpu() {
                return Err(DeviceError::BackendMismatch);
            }
            self.cubecl()?.check([buf.as_cubecl()?.handle()])?;
        }
        Ok(())
    }

    /// Waits for work and checks deferred buffer errors. Not stable API.
    #[doc(hidden)]
    pub fn sync_buffer<T: CubeElement>(&self, buf: &DeviceBuffer<T>) -> Result<()> {
        self.check_buffer(buf)?;
        if let Some(c) = self.as_cubecl() {
            block_on(c.sync_buffers([buf.as_cubecl()?.handle()]))?;
        }
        Ok(())
    }

    /// Releases unused pages on a best-effort basis, and the blocks that a native client keeps for
    /// reuse. Not stable API.
    #[doc(hidden)]
    pub fn memory_cleanup(&self) {
        match &*self.0 {
            Backend::CubeCl { client, .. } => {
                let _ = client.memory_cleanup();
            }
            Backend::NativeCpu(c) => c.memory.cleanup(),
        }
    }

    /// In-use and reserved pool bytes for diagnostics. Not stable API.
    /// Native counts cover this client and its clones. Separately opened
    /// clients can access the same buffers but account for their own allocations.
    #[doc(hidden)]
    pub fn memory_usage_bytes(&self) -> (usize, usize) {
        let Backend::CubeCl { client: raw, .. } = &*self.0 else {
            return self.native().unwrap().memory.usage();
        };
        let usage = raw.memory_report(MemoryScope::Device).usage();
        (usage.bytes_in_use as usize, usage.bytes_reserved as usize)
    }

    /// Tests storage compatibility independently of policy overrides. Not stable API.
    #[doc(hidden)]
    pub fn same_backend_domain(&self, other: &Self) -> bool {
        match (self.as_cubecl(), other.as_cubecl()) {
            (Some(a), Some(b)) => {
                std::ptr::eq(a.properties(), b.properties()) && a.service_id() == b.service_id()
            }
            (None, None) => true,
            _ => false,
        }
    }

    /// Hash key for caches that retain a client. Not stable API.
    #[doc(hidden)]
    pub fn domain_key(&self) -> usize {
        self.as_cubecl()
            .map_or(0, |c| std::ptr::from_ref(c.properties()) as usize)
    }
}

// The unit-test crate and the copy linked into testing-base have distinct Client types.
#[cfg(test)]
pub(crate) fn test_client() -> Client {
    match tetraloma_testing_base::test_client().as_cubecl() {
        Some(raw) => Client::from_cubecl(raw.clone()),
        None => Client::cpu().unwrap(),
    }
}

#[cfg(test)]
tetraloma_testing_base::gpu_tests! {
    /// The selected GPU as this crate's `Client`.
    pub(crate) fn gpu_test_client() -> Client {
        let gpu = tetraloma_testing_base::cubecl_reference_client();
        Client::from_cubecl(gpu.as_cubecl().unwrap().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ServerError, testing::foreign_client};

    /// Buffers of `other`, a CubeCL server that is not `client`'s, are refused, empty ones too.
    #[test]
    fn check_buffer_enforces_backend_and_server_identity() {
        let client = test_client();
        let other = foreign_client();
        let empty = DeviceBuffer::<u32>::uninit(&other, 0).unwrap();
        other.check_buffer(&empty).unwrap();
        let native = Client::cpu().unwrap();
        assert!(matches!(
            native.check_buffer(&empty),
            Err(DeviceError::BackendMismatch)
        ));
        assert!(matches!(
            native.sync_buffer(&empty),
            Err(DeviceError::BackendMismatch)
        ));
        let mut dst = DeviceBuffer::<u32>::uninit(&client, 0).unwrap();
        for err in [
            crate::copy(&empty, &mut dst).unwrap_err(),
            client.check_buffer(&empty).unwrap_err(),
            client.sync_buffer(&empty).unwrap_err(),
        ] {
            if client.is_native_cpu() {
                assert!(matches!(err, DeviceError::BackendMismatch), "{err}");
            } else {
                let foreign = matches!(err, DeviceError::Server(ServerError::ForeignHandle { .. }));
                assert!(foreign, "{err}");
            }
        }
    }

    #[test]
    fn same_backend_domain_matches_rules() {
        let foreign = foreign_client();
        let alias = Client::from_cubecl(foreign.as_cubecl().unwrap().clone());
        assert!(foreign.same_backend_domain(&alias));
        assert_eq!(foreign.domain_key(), alias.domain_key());
        assert!(!test_client().same_backend_domain(&foreign));
        let native = Client::cpu().unwrap();
        assert!(!native.same_backend_domain(&foreign));
        assert!(native.same_backend_domain(&Client::cpu_with_threads(2).unwrap()));
    }

    #[test]
    fn sync_buffer_drains_work() {
        let client = test_client();
        let b = DeviceBuffer::<u32>::zeros(&client, 1).unwrap();
        client.sync_buffer(&b).unwrap();
        assert_eq!(b.to_host().unwrap(), [0]);
    }

    #[test]
    fn memory_usage_and_cleanup_track_allocations() {
        let native = Client::cpu().unwrap();
        let b = DeviceBuffer::from_host(&native, &[1u32; 16]).unwrap();
        assert_eq!(native.memory_usage_bytes(), (64, 64));
        drop(b);
        native.memory_cleanup();
        assert_eq!(native.memory_usage_bytes(), (0, 0));
    }

    tetraloma_testing_base::gpu_tests! {
        #[test]
        fn gpu_memory_usage_and_cleanup_track_allocations() {
            let client = gpu_test_client();
            let b = DeviceBuffer::from_host(&client, &[1u32; 16]).unwrap();
            client.sync().unwrap();
            let (used, reserved) = client.memory_usage_bytes();
            assert!(used >= b.footprint_bytes());
            assert!(reserved >= used);
            assert_eq!(b.to_host().unwrap(), [1; 16]);
            drop(b);
            client.memory_cleanup();
        }
    }
}
