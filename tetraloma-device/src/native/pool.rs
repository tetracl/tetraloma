//! Native clients share the default worker pool; explicit clients own a pool.
//!
//! Pool size follows `Client::cpu_with_threads(n)` > `TETRALOMA_CPU_THREADS` >
//! `std::thread::available_parallelism()` (clamped by `rayon::max_num_threads()`).
//! Per-dispatch concurrency limits such as `CpuUnits::Performance` and
//! `testing::with_native_thread_cap` are applied when resolving each `NativePlan`
//! in `native::exec`, leaving the underlying pool size unchanged.
use std::{
    ffi::OsStr,
    sync::{Arc, OnceLock},
};

use cubecl::{
    ir::{
        DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties,
        features::{Features, TypeUsage},
    },
    profile::TimingMethod,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::{
    CubeElement, DeviceError, Result,
    native::buffer::NativeMemory,
    simd::{SimdTier, active_tier},
};

pub(crate) struct NativeCpuContext {
    pub pool: Arc<ThreadPool>,
    pub properties: Arc<DeviceProperties>,
    pub memory: Arc<NativeMemory>,
}

fn thread_count(explicit: Option<usize>, env: Option<&OsStr>) -> Result<usize> {
    const INVALID: DeviceError = DeviceError::UnsupportedBackend(
        "invalid TETRALOMA_CPU_THREADS: expected a positive integer",
    );
    let n = match (explicit, env) {
        (Some(n), _) => n,
        (None, Some(s)) => s.to_str().and_then(|s| s.parse().ok()).ok_or(INVALID)?,
        (None, None) => std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(rayon::max_num_threads()),
    };
    if n == 0 {
        return Err(DeviceError::LengthMismatch {
            expected: 1,
            found: 0,
        });
    }
    // Rayon would silently clamp an oversized explicit request.
    if n > rayon::max_num_threads() {
        return Err(if explicit.is_some() {
            DeviceError::TooLarge
        } else {
            INVALID
        });
    }
    Ok(n)
}

fn build(n: usize) -> Result<Arc<ThreadPool>> {
    ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .map(Arc::new)
        .map_err(|_| DeviceError::UnsupportedBackend("native CPU thread pool unavailable"))
}

impl NativeCpuContext {
    pub fn new(explicit: Option<usize>) -> Result<Self> {
        static DEFAULT: OnceLock<Arc<ThreadPool>> = OnceLock::new();
        static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let pool = if let Some(n) = explicit {
            build(thread_count(Some(n), None)?)?
        } else if let Some(pool) = DEFAULT.get() {
            pool.clone()
        } else {
            // Serialize first use without caching transient thread creation errors.
            let _guard = INIT.lock().unwrap();
            if let Some(pool) = DEFAULT.get() {
                pool.clone()
            } else {
                let count =
                    thread_count(None, std::env::var_os("TETRALOMA_CPU_THREADS").as_deref())?;
                let pool = build(count)?;
                DEFAULT.get_or_init(|| pool).clone()
            }
        };
        let properties = Arc::new(properties(pool.current_num_threads() as u32));
        Ok(Self {
            pool,
            properties,
            memory: Arc::default(),
        })
    }
}

fn properties(threads: u32) -> DeviceProperties {
    let tier = active_tier();
    let hw = HardwareProperties {
        load_width: tier.register_bits() as u32,
        vector_register_count: match tier {
            SimdTier::Scalar => None,
            SimdTier::Avx2Fma => Some(16),
            SimdTier::Neon | SimdTier::Avx512 => Some(32),
        },
        plane_size_min: 1,
        plane_size_max: 1,
        max_bindings: 6,
        max_shared_memory_size: 64 * 1024,
        max_cube_count: (u32::MAX, 1, 1),
        num_cpu_cores: Some(threads),
        last_level_cache_size: None,
        max_units_per_cube: threads,
        max_cube_dim: (threads, 1, 1),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        max_vector_size: tier.lanes::<f32>(),
        cube_mma_reserved_shared_memory: 0,
    };
    let mut props = DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new((isize::MAX as u64) & !63, 64),
        hw,
        TimingMethod::Device,
        DeviceIdentity {
            name: "native-cpu".into(),
            fingerprint: format!("native-cpu-{tier:?}"),
            physical: None,
        },
    );
    for ty in [
        f32::cube_type(),
        f64::cube_type(),
        i32::cube_type(),
        u32::cube_type(),
        i64::cube_type(),
        u64::cube_type(),
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    props
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Client, Device, DeviceClass, check_precision};

    #[test]
    fn thread_count_precedence_and_errors() {
        let env = |s: &str| thread_count(None, Some(OsStr::new(s)));
        assert_eq!(thread_count(Some(3), Some(OsStr::new("bad"))).unwrap(), 3);
        assert_eq!(env("2").unwrap(), 2);
        let excess = rayon::max_num_threads() + 1;
        assert!(matches!(
            thread_count(Some(excess), None),
            Err(DeviceError::TooLarge)
        ));
        assert!(matches!(
            env(&excess.to_string()),
            Err(DeviceError::UnsupportedBackend(_))
        ));
        for s in ["", "-3", "1.5", "nan", "999999999999999999999"] {
            assert!(
                matches!(env(s), Err(DeviceError::UnsupportedBackend(s)) if s.starts_with("invalid TETRALOMA_CPU_THREADS:"))
            );
        }
        for err in [
            env("0").unwrap_err(),
            Device::cpu_with_threads(0).client().unwrap_err(),
        ] {
            assert!(matches!(
                err,
                DeviceError::LengthMismatch {
                    expected: 1,
                    found: 0
                }
            ));
        }
    }

    #[test]
    fn default_pool_is_shared_and_explicit_pool_is_bounded() {
        let a = Client::cpu().unwrap();
        let b = Device::cpu().client().unwrap();
        let pool = |c: &Client| c.native().unwrap().pool.clone();
        assert!(Arc::ptr_eq(&pool(&a), &pool(&b)));
        let c = Device::cpu_with_threads(2).client().unwrap();
        assert!(!Arc::ptr_eq(&pool(&c), &pool(&a)));
        assert_eq!(pool(&c).current_num_threads(), 2);
        assert_eq!(c.properties().hardware.num_cpu_cores, Some(2));
        assert_eq!(DeviceClass::for_client(&c), DeviceClass::Cpu);
        check_precision::<f32>(&c).unwrap();
        check_precision::<f64>(&c).unwrap();
        assert!(c.properties().supports_type(u64::cube_type()));
        assert!(c.properties().supports_type(i64::cube_type()));
        c.sync().unwrap();
    }
}
