//! `KernelKind`, `DeviceClass`, `VectorSizeOverride`, `VectorPolicy` and `CpuUnits`
//! (Listing S2).

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::Client;
use cubecl::ir::DeviceProperties;

use crate::{VECTOR_PAD, testing};

/// The kernel families of tetraloma that the [`VectorPolicy`] gives their own vector size and
/// CPU settings.
///
/// A [`LaunchPlan`](crate::LaunchPlan) takes the family of the kernel it plans, so kernels with
/// different memory access patterns can use different vector widths. [Compute
/// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings) describes the
/// settings that override the policy.
///
/// # Example
///
/// ```
/// use tetraloma_device::{KernelKind, VectorPolicy};
///
/// // A client from `tetraloma_device::Device::cpu().client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let n = VectorPolicy::for_client(&client).vector_size(KernelKind::Fill, 4);
/// assert!(n.is_power_of_two());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelKind {
    /// The `fill` primitive: one value into every element of a buffer.
    Fill,
    /// The `copy` primitive: a buffer into another of the same length.
    Copy,
    /// The `reduce` primitive: each level writes one fixed-order partial per cube until one value
    /// is left.
    Reduce,
    /// The tile phase of the scan.
    ScanTile,
    /// The digit counts of the radix sort.
    SortDigits,
    /// `gather`.
    Gather,
    /// Pack and unpack, the device side of the halo exchange.
    Pack,
    /// The sub-entity keys of entity creation.
    TopologyKeys,
    /// The per-cell orientation words of the permutation info.
    PermutationInfo,
    /// The E-vector of a geometry block: its node coordinates, cell by cell.
    EVector,
    /// The geometry factors at quadrature points.
    GeomFactors,
    /// The Newton iteration of the pull-back.
    PullBack,
    // ADR-0071, ADR-0085.
    /// Gather of a function's coefficients into per-cell arrays, with orientation signs applied.
    FunctionGather,
    /// Dense sub-entity basis transformations on per-cell coefficient arrays.
    DofTransform,
    /// Evaluation of real grid functions and their transpose against basis functions.
    FunctionEval,
    /// Evaluation of complex grid functions and their transpose against basis functions.
    FunctionEvalComplex,
    /// Fixed-order sum of per-cell contributions back into a function's coefficients.
    FunctionAccumulate,
    /// Interpolation of a function onto a space's degrees of freedom.
    Interpolate,
    /// Kernels that are not vectorised: always vector size 1.
    Scalar,
}

impl KernelKind {
    /// The benchmarked kernel families that both classes of `vector-policy.toml` must list
    /// (ADR-0085).
    pub(crate) const BENCHMARKED: [KernelKind; 13] = [
        KernelKind::Fill,
        KernelKind::Copy,
        KernelKind::Reduce,
        KernelKind::ScanTile,
        KernelKind::SortDigits,
        KernelKind::Gather,
        KernelKind::Pack,
        KernelKind::TopologyKeys,
        KernelKind::PermutationInfo,
        KernelKind::EVector,
        KernelKind::GeomFactors,
        KernelKind::PullBack,
        KernelKind::Scalar,
    ];

    /// The function-space families that `[Cpu]` must list as well (ADR-0106).
    const CPU_FUNCTIONS: [KernelKind; 5] = [
        KernelKind::FunctionGather,
        KernelKind::DofTransform,
        KernelKind::FunctionEval,
        KernelKind::FunctionEvalComplex,
        KernelKind::FunctionAccumulate,
    ];

    pub(crate) const ALL: [KernelKind; 19] = [
        KernelKind::Fill,
        KernelKind::Copy,
        KernelKind::Reduce,
        KernelKind::ScanTile,
        KernelKind::SortDigits,
        KernelKind::Gather,
        KernelKind::Pack,
        KernelKind::TopologyKeys,
        KernelKind::PermutationInfo,
        KernelKind::EVector,
        KernelKind::GeomFactors,
        KernelKind::PullBack,
        KernelKind::FunctionGather,
        KernelKind::DofTransform,
        KernelKind::FunctionEval,
        KernelKind::FunctionEvalComplex,
        KernelKind::FunctionAccumulate,
        KernelKind::Interpolate,
        KernelKind::Scalar,
    ];

    /// Whether the tables of `class` in `vector-policy.toml` must have a row for `self` (ADR-0085,
    /// ADR-0106).
    fn is_required(self, class: DeviceClass) -> bool {
        Self::BENCHMARKED.contains(&self) || (class.is_cpu() && Self::CPU_FUNCTIONS.contains(&self))
    }

    /// The key of the family in vector-policy.toml.
    fn name(self) -> &'static str {
        match self {
            KernelKind::Fill => "Fill",
            KernelKind::Copy => "Copy",
            KernelKind::Reduce => "Reduce",
            KernelKind::ScanTile => "ScanTile",
            KernelKind::SortDigits => "SortDigits",
            KernelKind::Gather => "Gather",
            KernelKind::Pack => "Pack",
            KernelKind::TopologyKeys => "TopologyKeys",
            KernelKind::PermutationInfo => "PermutationInfo",
            KernelKind::EVector => "EVector",
            KernelKind::GeomFactors => "GeomFactors",
            KernelKind::PullBack => "PullBack",
            KernelKind::FunctionGather => "FunctionGather",
            KernelKind::DofTransform => "DofTransform",
            KernelKind::FunctionEval => "FunctionEval",
            KernelKind::FunctionEvalComplex => "FunctionEvalComplex",
            KernelKind::FunctionAccumulate => "FunctionAccumulate",
            KernelKind::Interpolate => "Interpolate",
            KernelKind::Scalar => "Scalar",
        }
    }
}

// ADR-0058: one generic set per class and scalar size, not one per platform.
/// The two kinds of device the [`VectorPolicy`] distinguishes: CPUs and GPUs.
///
/// The policy holds one set of settings per class and scalar size (4 and 8 bytes), measured to be
/// good on every CPU and GPU tested ([Compute
/// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
///
/// # Example
///
/// ```
/// use tetraloma_device::DeviceClass;
///
/// // A client from `tetraloma_device::Device::cpu().client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let class = DeviceClass::for_client(&client);
/// assert_eq!(class == DeviceClass::Cpu, client.properties().hardware.num_cpu_cores.is_some());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceClass {
    /// A CPU: the device reports `hardware.num_cpu_cores`.
    Cpu,
    /// Every other device.
    Gpu,
}

impl DeviceClass {
    const ALL: [DeviceClass; 2] = [DeviceClass::Cpu, DeviceClass::Gpu];

    // ADR-0058: `load_width` does not tell a CPU from wgpu, which also reports 128 bits.
    /// The class of `client`'s device: `Cpu` if the device reports a CPU core count
    /// (`hardware.num_cpu_cores`), as the native CPU backend does, and `Gpu` for every other device
    /// ([Compute devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceClass;
    ///
    /// // A client from `tetraloma_device::Device::cpu().client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let class = DeviceClass::for_client(&client);
    /// let reports_cores = client.properties().hardware.num_cpu_cores.is_some();
    /// assert_eq!(class == DeviceClass::Cpu, reports_cores);
    /// ```
    pub fn for_client(client: &Client) -> DeviceClass {
        DeviceClass::from_properties(&testing::properties(client))
    }

    pub(crate) fn from_properties(props: &DeviceProperties) -> DeviceClass {
        match props.hardware.num_cpu_cores {
            Some(_) => DeviceClass::Cpu,
            None => DeviceClass::Gpu,
        }
    }

    pub(crate) fn is_cpu(self) -> bool {
        self == DeviceClass::Cpu
    }

    fn name(self) -> &'static str {
        match self {
            DeviceClass::Cpu => "Cpu",
            DeviceClass::Gpu => "Gpu",
        }
    }

    fn index(self) -> usize {
        match self {
            DeviceClass::Cpu => 0,
            DeviceClass::Gpu => 1,
        }
    }
}

// ADR-0017.
/// The CPU threads a launch on the CPU uses: one per hardware thread, or one per
/// performance core.
///
/// On CPUs with performance and efficiency cores (Apple silicon), some kernels run faster on the
/// performance cores alone; the [`VectorPolicy`] says which ([Compute
/// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)). Where the CPU
/// does not report its performance cores, `Performance` uses every hardware thread.
///
/// # Example
///
/// ```
/// use tetraloma_device::{CpuUnits, DeviceClass, KernelKind, VectorPolicy};
///
/// // A client from `tetraloma_device::Device::cpu().client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let units = VectorPolicy::for_client(&client).cpu_units(KernelKind::Reduce, 4);
/// assert_eq!(units.is_none(), DeviceClass::for_client(&client) == DeviceClass::Gpu);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuUnits {
    /// One unit per hardware thread.
    All,
    /// One unit per performance core.
    Performance,
}

impl CpuUnits {
    /// The value in vector-policy.toml: `all` or `performance`.
    fn named(name: &str) -> Option<CpuUnits> {
        match name {
            "all" => Some(CpuUnits::All),
            "performance" => Some(CpuUnits::Performance),
            _ => None,
        }
    }
}

/// The environment variable that overrides the vector size of every plan.
pub(crate) const VECTOR_SIZE_VAR: &str = "TETRALOMA_VECTOR_SIZE";
/// The environment variable that overrides the QuadField tile width.
pub(crate) const QUAD_TILE_VAR: &str = "TETRALOMA_QUAD_TILE";

/// A choice of vector size that replaces the [`VectorPolicy`]'s: the values of the environment
/// variable `TETRALOMA_VECTOR_SIZE` (`scalar`, `policy`, `widest` or a power of two `n` from 1 to
/// 16; [Compute devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
///
/// `Widest` is the widest vector size the device reads efficiently for the scalar size.
/// `Fixed(n)` and `Widest` ignore the register budget but are still capped by what the data
/// layout and the device allow; `Policy` applies the full rule of
/// [`LaunchPlan::elementwise`](crate::LaunchPlan::elementwise). tetraloma's tests also set it for
/// a scope, as the example does.
///
/// # Example
///
/// ```
/// use tetraloma_device::{KernelKind, LaunchPlan, VectorSizeOverride};
/// use tetraloma_device::testing::with_vector_size;
///
/// // A client from `tetraloma_device::Device::cpu().client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let plan = with_vector_size(VectorSizeOverride::Scalar, || {
///     LaunchPlan::elementwise(&client, KernelKind::Fill, 1000, 4, 16, 1)
/// })
/// .unwrap();
/// assert_eq!(plan.vector_size, 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorSizeOverride {
    /// Vector size 1.
    Scalar,
    /// The vector policy's size, under the full rule.
    Policy,
    /// The first of the device's `io_optimized_vector_sizes` for the scalar size.
    Widest,
    /// This vector size, a power of two from 1 to `VECTOR_PAD`.
    Fixed(usize),
}

impl VectorSizeOverride {
    /// Parses a value of `TETRALOMA_VECTOR_SIZE`: `scalar`, `policy`, `widest`, or a power of two
    /// from 1 to `VECTOR_PAD`.
    pub(crate) fn parse(value: &str) -> Result<VectorSizeOverride, String> {
        match value {
            "scalar" => Ok(VectorSizeOverride::Scalar),
            "policy" => Ok(VectorSizeOverride::Policy),
            "widest" => Ok(VectorSizeOverride::Widest),
            n => match n.parse::<usize>() {
                Ok(n) if is_vector_size(n) => Ok(VectorSizeOverride::Fixed(n)),
                _ => Err(format!(
                    "{VECTOR_SIZE_VAR}={value}: expected scalar, policy, widest or a power of two \
                     from 1 to {VECTOR_PAD}"
                )),
            },
        }
    }

    /// The scoped override of `kind`, else the scoped override, else `TETRALOMA_VECTOR_SIZE` (read
    /// once per process), else `Policy`.
    pub(crate) fn current(kind: KernelKind) -> VectorSizeOverride {
        static ENV: OnceLock<Option<VectorSizeOverride>> = OnceLock::new();
        testing::kind_vector_override(kind)
            .or_else(testing::vector_override)
            .or(*ENV.get_or_init(|| {
                read_env(VECTOR_SIZE_VAR)
                    .map(|v| VectorSizeOverride::parse(&v).unwrap_or_else(|e| panic!("{e}")))
            }))
            .unwrap_or(VectorSizeOverride::Policy)
    }
}

/// Parses a value of `TETRALOMA_QUAD_TILE`: 1, 2, 4, 8 or 16.
pub(crate) fn parse_quad_tile(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if is_vector_size(n) => Ok(n),
        _ => Err(format!(
            "{QUAD_TILE_VAR}={value}: expected 1, 2, 4, 8 or 16"
        )),
    }
}

/// The bytes of one CPU block unit in vector-policy.toml.
const CPU_BLOCK_UNIT: usize = 4 << 10;
/// The CPU block of kinds and scalar sizes the policy does not list: 16 KiB.
const DEFAULT_CPU_BLOCK_BYTES: usize = 16 << 10;

/// A CPU block size: a power of two from 4 KiB to 64 KiB.
pub(crate) fn is_cpu_block_bytes(bytes: usize) -> bool {
    bytes.is_power_of_two() && (CPU_BLOCK_UNIT..=16 * CPU_BLOCK_UNIT).contains(&bytes)
}

/// A power of two that divides `VECTOR_PAD`.
pub(crate) fn is_vector_size(n: usize) -> bool {
    n.is_power_of_two() && VECTOR_PAD.is_multiple_of(n)
}

/// The value of `var`, or `None` when it is unset or empty.
fn read_env(var: &str) -> Option<String> {
    std::env::var(var).ok().filter(|v| !v.is_empty())
}

// ADR-0015, ADR-0017; the benchmarks behind the values: docs/perf/vectorization.md.
/// The built-in performance settings of tetraloma's kernels: vector sizes, the tile width of
/// fields at quadrature points, and the block size and threads of CPU launches.
///
/// The values for benchmarked families were chosen from benchmarks per [`KernelKind`],
/// [`DeviceClass`] and scalar size, and are compiled into the library from the file
/// `vector-policy.toml` of tetraloma-device; unbenchmarked families use the default settings until
/// measured. The environment variables `TETRALOMA_VECTOR_SIZE` and `TETRALOMA_QUAD_TILE` override
/// them ([Compute devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
///
/// # Example
///
/// ```
/// use tetraloma_device::VectorPolicy;
///
/// // A client from `tetraloma_device::Device::cpu().client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// assert!([1, 2, 4, 8, 16].contains(&VectorPolicy::for_client(&client).quad_tile(4)));
/// ```
#[derive(Debug)]
pub struct VectorPolicy {
    vector_sizes: HashMap<(KernelKind, usize), usize>,
    /// Tile width per scalar size.
    quad_tiles: HashMap<usize, usize>,
    /// CPU block in bytes per kind and scalar size; `None` on `Gpu`.
    cpu_blocks: Option<HashMap<(KernelKind, usize), usize>>,
    /// CPU units per kind and scalar size; `None` on `Gpu`.
    cpu_units: Option<HashMap<(KernelKind, usize), CpuUnits>>,
}

/// The policy file, compiled in.
const POLICY_TOML: &str = include_str!("../vector-policy.toml");

impl VectorPolicy {
    /// The policy of `client`'s [`DeviceClass`], read once per class and process ([Compute
    /// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::{KernelKind, VectorPolicy};
    ///
    /// // A client from `tetraloma_device::Device::cpu().client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let policy = VectorPolicy::for_client(&client);
    /// // Kernels that are not vectorised run at vector size 1.
    /// assert_eq!(policy.vector_size(KernelKind::Scalar, 4), 1);
    /// ```
    pub fn for_client(client: &Client) -> &'static VectorPolicy {
        VectorPolicy::for_class(DeviceClass::for_client(client))
    }

    pub(crate) fn for_class(class: DeviceClass) -> &'static VectorPolicy {
        static POLICIES: [OnceLock<VectorPolicy>; 2] = [OnceLock::new(), OnceLock::new()];
        POLICIES[class.index()].get_or_init(|| {
            VectorPolicy::parse(POLICY_TOML, class)
                .unwrap_or_else(|e| panic!("tetraloma-device/vector-policy.toml: {e}"))
        })
    }

    // From the M3s benchmarks, docs/perf/vectorization.md.
    /// The preferred vector size of the kernel family `kind` for scalars of `elem_bytes` bytes; 1
    /// for kinds and scalar sizes the policy does not list: [`Interpolate`](KernelKind::Interpolate),
    /// and on GPUs every function-space family, until they are measured. A
    /// [`LaunchPlan`](crate::LaunchPlan) may choose a smaller one ([Compute
    /// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::{KernelKind, VECTOR_PAD, VectorPolicy};
    ///
    /// // A client from `tetraloma_device::Device::cpu().client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let n = VectorPolicy::for_client(&client).vector_size(KernelKind::Fill, 4);
    /// assert!(n.is_power_of_two() && VECTOR_PAD % n == 0);
    /// ```
    pub fn vector_size(&self, kind: KernelKind, elem_bytes: usize) -> usize {
        self.vector_sizes
            .get(&(kind, elem_bytes))
            .copied()
            .unwrap_or(1)
    }

    /// The tile width of fields at quadrature points (and of E-vectors) for scalars of `elem_bytes`
    /// bytes: how many cells are interleaved, 1, 2, 4, 8 or 16. The environment variable
    /// `TETRALOMA_QUAD_TILE` overrides the policy for every scalar size; 16 for scalar sizes the
    /// policy does not list ([Compute
    /// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::VectorPolicy;
    ///
    /// // A client from `tetraloma_device::Device::cpu().client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let tile = VectorPolicy::for_client(&client).quad_tile(size_of::<f32>());
    /// assert!([1, 2, 4, 8, 16].contains(&tile));
    /// ```
    pub fn quad_tile(&self, elem_bytes: usize) -> usize {
        static ENV: OnceLock<Option<usize>> = OnceLock::new();
        testing::quad_tile_override()
            .or(*ENV.get_or_init(|| {
                read_env(QUAD_TILE_VAR)
                    .map(|v| parse_quad_tile(&v).unwrap_or_else(|e| panic!("{e}")))
            }))
            .unwrap_or_else(|| self.quad_tiles.get(&elem_bytes).copied().unwrap_or(16))
    }

    /// The bytes of the block each CPU thread processes at a time, for the kernel family `kind` and
    /// scalars of `elem_bytes` bytes: a power of two from 4 to 64 KiB, 16 KiB for kinds and sizes
    /// the policy does not list; `None` on a GPU ([Compute
    /// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::{DeviceClass, KernelKind, VectorPolicy};
    ///
    /// // A client from `tetraloma_device::Device::cpu().client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let block = VectorPolicy::for_client(&client).cpu_block_bytes(KernelKind::Fill, 4);
    /// match DeviceClass::for_client(&client) {
    ///     DeviceClass::Gpu => assert_eq!(block, None),
    ///     _ => assert!(block.is_some_and(|b| b.is_power_of_two() && (4096..=65536).contains(&b))),
    /// }
    /// ```
    pub fn cpu_block_bytes(&self, kind: KernelKind, elem_bytes: usize) -> Option<usize> {
        let blocks = self.cpu_blocks.as_ref()?;
        Some(testing::cpu_block_override().unwrap_or_else(|| {
            blocks
                .get(&(kind, elem_bytes))
                .copied()
                .unwrap_or(DEFAULT_CPU_BLOCK_BYTES)
        }))
    }

    // ADR-0017.
    /// The CPU threads a launch of the kernel family `kind` uses for scalars of `elem_bytes` bytes:
    /// all hardware threads or the performance cores; `All` for kinds and sizes the policy does not
    /// list, `None` on a GPU ([Compute
    /// devices](https://tetracl.github.io/tetraloma/devices.html#performance-settings)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::{CpuUnits, DeviceClass, KernelKind, VectorPolicy};
    ///
    /// // A client from `tetraloma_device::Device::cpu().client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let units = VectorPolicy::for_client(&client).cpu_units(KernelKind::GeomFactors, 8);
    /// match DeviceClass::for_client(&client) {
    ///     DeviceClass::Gpu => assert_eq!(units, None),
    ///     _ => assert!(matches!(units, Some(CpuUnits::All | CpuUnits::Performance))),
    /// }
    /// ```
    pub fn cpu_units(&self, kind: KernelKind, elem_bytes: usize) -> Option<CpuUnits> {
        let units = self.cpu_units.as_ref()?;
        Some(testing::cpu_units_override().unwrap_or_else(|| {
            units
                .get(&(kind, elem_bytes))
                .copied()
                .unwrap_or(CpuUnits::All)
        }))
    }

    /// The policy of `class` in the TOML text `text`, which holds exactly the tables `[Cpu]` and
    /// `[Gpu]` (ADR-0058).
    fn parse(text: &str, class: DeviceClass) -> Result<VectorPolicy, String> {
        let table: toml::Table = text.parse().map_err(|e| format!("{e}"))?;
        if let Some(other) = table
            .keys()
            .find(|k| !DeviceClass::ALL.iter().any(|c| c.name() == k.as_str()))
        {
            return Err(format!("[{other}] is not a device class (Cpu or Gpu)"));
        }
        let c = class.name();
        let section = table
            .get(c)
            .and_then(|v| v.as_table())
            .ok_or_else(|| format!("no table [{c}]"))?;
        let quad_tile = section
            .get("quad_tile")
            .and_then(|v| v.as_table())
            .ok_or_else(|| format!("[{c}] has no table quad_tile"))?;
        let quad_tiles = parse_sizes(
            quad_tile,
            &format!("[{c}] quad_tile"),
            integer(|t| is_vector_size(t).then_some(t).ok_or("not 1, 2, 4, 8 or 16")),
        )?;
        let sizes = section
            .get("vector_size")
            .and_then(|v| v.as_table())
            .ok_or_else(|| format!("no table [{c}.vector_size]"))?;
        reject_unknown_kinds(sizes, &format!("[{c}.vector_size]"))?;
        let mut vector_sizes = HashMap::new();
        for kind in KernelKind::ALL {
            let what = format!("[{c}.vector_size] {}", kind.name());
            let row = parse_kind_row(
                sizes,
                kind,
                kind.is_required(class),
                &what,
                integer(|n| {
                    if !is_vector_size(n) {
                        Err("not a power of two dividing VECTOR_PAD")
                    } else if kind == KernelKind::Scalar && n != 1 {
                        Err("Scalar kernels run at vector size 1")
                    } else {
                        Ok(n)
                    }
                }),
            )?;
            vector_sizes.extend(row.into_iter().map(|(bytes, n)| ((kind, bytes), n)));
        }
        let cpu_blocks = parse_cpu_table(
            section,
            class,
            "cpu_block",
            integer(|units| {
                units
                    .checked_mul(CPU_BLOCK_UNIT)
                    .filter(|&b| is_cpu_block_bytes(b))
                    .ok_or("not a power of two from 1 to 16 (units of 4 KiB)")
            }),
        )?;
        let cpu_units = parse_cpu_table(section, class, "cpu_units", |v| {
            v.as_str()
                .and_then(CpuUnits::named)
                .ok_or_else(|| format!("{v} is not \"all\" or \"performance\""))
        })?;
        Ok(VectorPolicy {
            vector_sizes,
            quad_tiles,
            cpu_blocks,
            cpu_units,
        })
    }
}

/// Values by (kind, scalar size).
type PerKind<T> = HashMap<(KernelKind, usize), T>;

/// The per-kind table `[<class>.<key>]`, which CPU classes must have and `Gpu` must not; `None`
/// on `Gpu`.
fn parse_cpu_table<T>(
    section: &toml::Table,
    class: DeviceClass,
    key: &str,
    check: impl Fn(&toml::Value) -> Result<T, String>,
) -> Result<Option<PerKind<T>>, String> {
    let c = class.name();
    match (class.is_cpu(), section.get(key)) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err(format!("[{c}.{key}] on a GPU class")),
        (true, None) => Err(format!("no table [{c}.{key}]")),
        (true, Some(table)) => {
            let table = table
                .as_table()
                .ok_or_else(|| format!("[{c}.{key}] is not a table"))?;
            reject_unknown_kinds(table, &format!("[{c}.{key}]"))?;
            let mut out = HashMap::new();
            for kind in KernelKind::ALL {
                let what = format!("[{c}.{key}] {}", kind.name());
                let row = parse_kind_row(table, kind, kind.is_required(class), &what, &check)?;
                out.extend(row.into_iter().map(|(bytes, v)| ((kind, bytes), v)));
            }
            Ok(Some(out))
        }
    }
}

/// A check of non-negative integer entries through `check`.
fn integer(
    check: impl Fn(usize) -> Result<usize, &'static str>,
) -> impl Fn(&toml::Value) -> Result<usize, String> {
    move |v| {
        let n = v
            .as_integer()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("not a non-negative integer")?;
        check(n).map_err(|e| format!("{n} is {e}"))
    }
}

/// Rejects any key in `table` that is not a known [`KernelKind`] name so a misspelled optional
/// function-kind row cannot be silently dropped.
fn reject_unknown_kinds(table: &toml::Table, section: &str) -> Result<(), String> {
    if let Some(other) = table
        .keys()
        .find(|k| !KernelKind::ALL.iter().any(|kind| kind.name() == k.as_str()))
    {
        return Err(format!("{section}: unknown kernel kind {other}"));
    }
    Ok(())
}

/// The row of `kind` in the per-kind table `table`, by scalar size, through `check`.
/// A kind that is not `required` returns an empty map when absent.
fn parse_kind_row<T>(
    table: &toml::Table,
    kind: KernelKind,
    required: bool,
    what: &str,
    check: impl Fn(&toml::Value) -> Result<T, String>,
) -> Result<HashMap<usize, T>, String> {
    match table.get(kind.name()) {
        Some(v) => {
            let row = v.as_table().ok_or_else(|| format!("{what}: not a table"))?;
            parse_sizes(row, what, check)
        }
        None if !required => Ok(HashMap::new()),
        None => Err(format!("{what}: missing")),
    }
}

/// A table `{ <scalar size> = <value> }`, each value through `check`.
fn parse_sizes<T>(
    table: &toml::Table,
    what: &str,
    check: impl Fn(&toml::Value) -> Result<T, String>,
) -> Result<HashMap<usize, T>, String> {
    let mut out = HashMap::new();
    for (bytes, v) in table {
        let what = || format!("{what} {bytes}");
        let bytes: usize = bytes
            .parse()
            .map_err(|_| format!("{}: not a scalar size", what()))?;
        let v = check(v).map_err(|e| format!("{}: {e}", what()))?;
        out.insert(bytes, v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// M3s acceptance (bullet 4), for the two classes of ADR-0058: every benchmarked kind and
    /// class has `vector_size` and per-size `quad_tile` entries, and every CPU class `cpu_block`
    /// and `cpu_units` entries; every numeric value is a power of two from 1 to 16, every
    /// `cpu_units` value is `all` or `performance` (ADR-0017), and `Scalar` runs at vector size 1.
    /// The function-space kinds that a class need not list are covered by
    /// `unlisted_function_kinds_default_and_plan` (ADR-0085): all six in `[Gpu]`, and
    /// `Interpolate` in `[Cpu]` (ADR-0106).
    #[test]
    fn policy_covers_every_kind_and_class() {
        let table: toml::Table = POLICY_TOML.parse().unwrap();
        // The value of `key` in `table`: a power of two from 1 to 16.
        let entry = |table: &toml::Table, key: &str, what: &str| -> usize {
            let v = table
                .get(key)
                .and_then(|v| v.as_integer())
                .unwrap_or_else(|| panic!("{what}: no integer entry {key}"));
            assert!(
                (1..=16).contains(&v) && (v as usize).is_power_of_two(),
                "{what} {key} = {v} is not a power of two from 1 to 16"
            );
            v as usize
        };
        let sub = |table: &toml::Table, key: &str, what: &str| -> toml::Table {
            table
                .get(key)
                .and_then(|v| v.as_table())
                .unwrap_or_else(|| panic!("{what}: no table {key}"))
                .clone()
        };
        for class in DeviceClass::ALL {
            let section = sub(&table, class.name(), "vector-policy.toml");
            let quad_tile = sub(&section, "quad_tile", class.name());
            let sizes = sub(&section, "vector_size", class.name());
            let blocks = section.get("cpu_block").and_then(|v| v.as_table());
            let units = section.get("cpu_units").and_then(|v| v.as_table());
            for (key, table) in [("cpu_block", blocks), ("cpu_units", units)] {
                assert_eq!(
                    table.is_some(),
                    class.is_cpu(),
                    "[{}.{key}] exists exactly on CPU classes",
                    class.name()
                );
            }
            let policy = VectorPolicy::parse(POLICY_TOML, class).unwrap();
            for bytes in ["4", "8"] {
                entry(&quad_tile, bytes, &format!("[{}] quad_tile", class.name()));
            }
            for kind in KernelKind::ALL.into_iter().filter(|k| k.is_required(class)) {
                let what = format!("[{}.vector_size] {}", class.name(), kind.name());
                let row = sub(&sizes, kind.name(), &what);
                for bytes in [4usize, 8] {
                    let n = entry(&row, &bytes.to_string(), &what);
                    assert_eq!(policy.vector_size(kind, bytes), n, "{what} {bytes}");
                    if kind == KernelKind::Scalar {
                        assert_eq!(n, 1, "{what} {bytes}");
                    }
                }
                if let Some(blocks) = blocks {
                    let what = format!("[{}.cpu_block] {}", class.name(), kind.name());
                    let row = sub(blocks, kind.name(), &what);
                    for bytes in [4usize, 8] {
                        let units = entry(&row, &bytes.to_string(), &what);
                        assert_eq!(
                            policy.cpu_block_bytes(kind, bytes),
                            Some(units << 12),
                            "{what} {bytes}"
                        );
                    }
                } else {
                    assert_eq!(policy.cpu_block_bytes(kind, 4), None, "{class:?}");
                }
                if let Some(units) = units {
                    let what = format!("[{}.cpu_units] {}", class.name(), kind.name());
                    let row = sub(units, kind.name(), &what);
                    for bytes in [4usize, 8] {
                        let v = row
                            .get(&bytes.to_string())
                            .and_then(|v| v.as_str())
                            .unwrap_or_else(|| panic!("{what}: no string entry {bytes}"));
                        let want = match v {
                            "all" => CpuUnits::All,
                            "performance" => CpuUnits::Performance,
                            _ => panic!("{what} {bytes} = {v:?} is not all or performance"),
                        };
                        assert_eq!(policy.cpu_units(kind, bytes), Some(want), "{what} {bytes}");
                    }
                } else {
                    assert_eq!(policy.cpu_units(kind, 4), None, "{class:?}");
                }
            }
        }
    }

    /// A policy file with every entry at its default (vector size 1, tile 16, 16 KiB blocks, all
    /// threads), in the layout of vector-policy.toml, for tests that edit entries by text.
    fn uniform_toml() -> String {
        fn table(out: &mut String, class: DeviceClass, name: &str, value: &str) {
            out.push_str(&format!("[{}.{name}]\n", class.name()));
            for kind in KernelKind::ALL.into_iter().filter(|k| k.is_required(class)) {
                out.push_str(&format!(
                    "{} = {{ 4 = {value}, 8 = {value} }}\n",
                    kind.name()
                ));
            }
        }
        let mut out = String::new();
        for class in DeviceClass::ALL {
            out.push_str(&format!(
                "[{}]\nquad_tile = {{ 4 = 16, 8 = 16 }}\n",
                class.name()
            ));
            table(&mut out, class, "vector_size", "1");
            if class.is_cpu() {
                table(&mut out, class, "cpu_block", "4");
                table(&mut out, class, "cpu_units", "\"all\"");
            }
        }
        out
    }

    #[test]
    fn invalid_policy_entries_are_rejected() {
        let base = uniform_toml();
        for class in DeviceClass::ALL {
            assert!(VectorPolicy::parse(&base, class).is_ok(), "{class:?}");
        }
        let bad_size = base.replacen("Fill = { 4 = 1", "Fill = { 4 = 3", 1);
        assert!(VectorPolicy::parse(&bad_size, DeviceClass::Cpu).is_err());
        let bad_tile = base.replacen("quad_tile = { 4 = 16", "quad_tile = { 4 = 32", 1);
        assert!(VectorPolicy::parse(&bad_tile, DeviceClass::Cpu).is_err());
        let scalar_tile = base.replacen("quad_tile = { 4 = 16", "quad_tile = 16", 1);
        assert!(VectorPolicy::parse(&scalar_tile, DeviceClass::Cpu).is_err());
        for units in ["0", "2", "3", "32"] {
            let bad_block = base.replacen("Fill = { 4 = 4", &format!("Fill = {{ 4 = {units}"), 1);
            let accepted = VectorPolicy::parse(&bad_block, DeviceClass::Cpu).is_ok();
            assert_eq!(accepted, units == "2", "cpu_block {units}");
        }
        let no_blocks = base.replacen("[Cpu.cpu_block]", "[Cpu.other]", 1);
        assert!(VectorPolicy::parse(&no_blocks, DeviceClass::Cpu).is_err());
        let gpu_blocks = format!("{base}[Gpu.cpu_block]\nFill = {{ 4 = 4, 8 = 4 }}\n");
        assert!(VectorPolicy::parse(&gpu_blocks, DeviceClass::Gpu).is_err());
        // `[Gpu.vector_size]` is the last table of the file, and needs the benchmarked kinds.
        let (head, tail) = base.split_at(base.find("[Gpu.vector_size]").unwrap());
        for kind in KernelKind::BENCHMARKED {
            let row = format!("{} = {{ 4 = 1, 8 = 1 }}\n", kind.name());
            assert_eq!(tail.matches(&row).count(), 1, "{kind:?}");
            let without = format!("{head}{}", tail.replace(&row, ""));
            let e = VectorPolicy::parse(&without, DeviceClass::Gpu).unwrap_err();
            assert!(e.ends_with(&format!("{}: missing", kind.name())), "{e}");
        }
        // Every row that `[Cpu]` must have, in each of its tables; `Interpolate` is optional.
        for kind in KernelKind::ALL {
            let row = format!("\n{} = {{", kind.name());
            let cpu = base.find("[Gpu]").unwrap();
            let rows: Vec<usize> = base[..cpu].match_indices(&row).map(|(at, _)| at).collect();
            let required = kind != KernelKind::Interpolate;
            assert_eq!(rows.len(), if required { 3 } else { 0 }, "{kind:?}");
            for at in rows {
                let end = at + 1 + base[at + 1..].find('\n').unwrap();
                let without = format!("{}{}", &base[..at], &base[end..]);
                let e = VectorPolicy::parse(&without, DeviceClass::Cpu).unwrap_err();
                assert!(e.ends_with(&format!("{}: missing", kind.name())), "{e}");
                assert!(VectorPolicy::parse(&without, DeviceClass::Gpu).is_ok());
            }
        }
        let vector_scalar = base.replacen("Scalar = { 4 = 1", "Scalar = { 4 = 2", 1);
        assert!(VectorPolicy::parse(&vector_scalar, DeviceClass::Cpu).is_err());
        for (value, ok) in [
            ("\"performance\"", true),
            ("\"all\"", true),
            ("\"All\"", false),
            ("\"efficiency\"", false),
            ("1", false),
        ] {
            let units = base.replacen(
                "Reduce = { 4 = \"all\"",
                &format!("Reduce = {{ 4 = {value}"),
                1,
            );
            let parsed = VectorPolicy::parse(&units, DeviceClass::Cpu);
            assert_eq!(parsed.is_ok(), ok, "cpu_units {value}");
            if value == "\"performance\"" {
                let policy = parsed.unwrap();
                assert_eq!(
                    policy.cpu_units(KernelKind::Reduce, 4),
                    Some(CpuUnits::Performance)
                );
                assert_eq!(policy.cpu_units(KernelKind::Reduce, 8), Some(CpuUnits::All));
            }
        }
        let no_units = base.replacen("[Cpu.cpu_units]", "[Cpu.other]", 1);
        assert!(VectorPolicy::parse(&no_units, DeviceClass::Cpu).is_err());
        let gpu_units = format!("{base}[Gpu.cpu_units]\nFill = {{ 4 = \"all\", 8 = \"all\" }}\n");
        assert!(VectorPolicy::parse(&gpu_units, DeviceClass::Gpu).is_err());
        // Exactly the two classes (ADR-0058): an old per-SIMD-width table is rejected.
        let old_class = format!("{base}[CpuSimd512]\nquad_tile = {{ 4 = 16, 8 = 16 }}\n");
        for class in DeviceClass::ALL {
            let e = VectorPolicy::parse(&old_class, class).unwrap_err();
            assert!(e.contains("[CpuSimd512] is not a device class"), "{e}");
        }
    }

    #[test]
    fn override_parsing() {
        assert_eq!(
            VectorSizeOverride::parse("scalar"),
            Ok(VectorSizeOverride::Scalar)
        );
        assert_eq!(
            VectorSizeOverride::parse("policy"),
            Ok(VectorSizeOverride::Policy)
        );
        assert_eq!(
            VectorSizeOverride::parse("widest"),
            Ok(VectorSizeOverride::Widest)
        );
        for n in [1, 2, 4, 8, 16] {
            assert_eq!(
                VectorSizeOverride::parse(&n.to_string()),
                Ok(VectorSizeOverride::Fixed(n))
            );
        }
        for bad in ["", "0", "3", "32", "-1", "Widest", " 4", "four"] {
            let e = VectorSizeOverride::parse(bad).unwrap_err();
            assert!(e.starts_with("TETRALOMA_VECTOR_SIZE="), "{e}");
        }
        assert_eq!(parse_quad_tile("8"), Ok(8));
        for bad in ["0", "12", "32", "x"] {
            assert!(
                parse_quad_tile(bad)
                    .unwrap_err()
                    .starts_with("TETRALOMA_QUAD_TILE=")
            );
        }
    }

    #[test]
    fn device_class_from_properties() {
        let mut props = crate::client::test_client().properties().clone();
        for width in [64, 128, 256, 512] {
            props.hardware.load_width = width;
            props.hardware.num_cpu_cores = None;
            assert_eq!(DeviceClass::from_properties(&props), DeviceClass::Gpu);
            props.hardware.num_cpu_cores = Some(8);
            assert_eq!(DeviceClass::from_properties(&props), DeviceClass::Cpu);
        }
    }

    /// The six function-space kernel kinds (ADR-0071, ADR-0085) are optional in `[Gpu]`, and
    /// `Interpolate` in `[Cpu]` (ADR-0106). Without an entry they default to vector size 1, 16 KiB
    /// CPU block and `CpuUnits::All`; they work with `LaunchPlan` and `with_kind_vector_size`, and
    /// are validated when present in TOML.
    #[test]
    fn unlisted_function_kinds_default_and_plan() {
        let function_kinds = [
            KernelKind::FunctionGather,
            KernelKind::DofTransform,
            KernelKind::FunctionEval,
            KernelKind::FunctionEvalComplex,
            KernelKind::FunctionAccumulate,
            KernelKind::Interpolate,
        ];
        // `ALL` is the disjoint union of `BENCHMARKED` and the six function kinds.
        let all_set: std::collections::HashSet<KernelKind> = KernelKind::ALL.into_iter().collect();
        let bench_set: std::collections::HashSet<KernelKind> =
            KernelKind::BENCHMARKED.into_iter().collect();
        let fn_set: std::collections::HashSet<KernelKind> = function_kinds.into_iter().collect();
        assert_eq!(all_set.len(), KernelKind::ALL.len());
        assert_eq!(bench_set.len(), KernelKind::BENCHMARKED.len());
        assert_eq!(fn_set.len(), function_kinds.len());
        assert!(bench_set.is_disjoint(&fn_set));
        assert_eq!(all_set.len(), bench_set.len() + fn_set.len());
        assert!(bench_set.is_subset(&all_set) && fn_set.is_subset(&all_set));
        // Exhaustive match (no wildcard) ensures every enum variant is listed in `ALL`.
        for kind in KernelKind::ALL {
            match kind {
                KernelKind::Fill
                | KernelKind::Copy
                | KernelKind::Reduce
                | KernelKind::ScanTile
                | KernelKind::SortDigits
                | KernelKind::Gather
                | KernelKind::Pack
                | KernelKind::TopologyKeys
                | KernelKind::PermutationInfo
                | KernelKind::EVector
                | KernelKind::GeomFactors
                | KernelKind::PullBack
                | KernelKind::FunctionGather
                | KernelKind::DofTransform
                | KernelKind::FunctionEval
                | KernelKind::FunctionEvalComplex
                | KernelKind::FunctionAccumulate
                | KernelKind::Interpolate
                | KernelKind::Scalar => assert!(all_set.contains(&kind)),
            }
        }

        // Without entries.
        for class in DeviceClass::ALL {
            let policy = VectorPolicy::parse(&uniform_toml(), class).unwrap();
            for kind in function_kinds.into_iter().filter(|k| !k.is_required(class)) {
                for bytes in [4usize, 8] {
                    assert_eq!(
                        policy.vector_size(kind, bytes),
                        1,
                        "{class:?} {kind:?} {bytes}"
                    );
                    if class.is_cpu() {
                        assert_eq!(
                            policy.cpu_block_bytes(kind, bytes),
                            Some(16 << 10),
                            "{class:?} {kind:?} {bytes}"
                        );
                        assert_eq!(
                            policy.cpu_units(kind, bytes),
                            Some(CpuUnits::All),
                            "{class:?} {kind:?} {bytes}"
                        );
                    } else {
                        assert_eq!(policy.cpu_block_bytes(kind, bytes), None, "{kind:?}");
                        assert_eq!(policy.cpu_units(kind, bytes), None, "{kind:?}");
                    }
                }
            }
        }

        // LaunchPlan and with_kind_vector_size work for every function kind.
        // Inject max_vector_size >= 2 so the override check is never vacuous on a scalar-only device.
        let client = crate::client::test_client();
        let mut props = client.properties().clone();
        props.hardware.max_vector_size = props.hardware.max_vector_size.max(2);
        let policy = VectorPolicy::for_client(&client);
        testing::with_properties(props, || {
            let plan_of = |kind| {
                testing::with_vector_size(VectorSizeOverride::Policy, || {
                    crate::LaunchPlan::elementwise(&client, kind, 100, 4, VECTOR_PAD, 2).unwrap()
                })
            };
            for kind in function_kinds {
                let (plan, recorded) = testing::record_plans(|| {
                    testing::with_vector_size(VectorSizeOverride::Policy, || {
                        crate::LaunchPlan::elementwise(&client, kind, 100, 4, VECTOR_PAD, 2)
                    })
                });
                let plan = plan.unwrap();
                let entry = policy.vector_size(kind, 4);
                assert!((1..=entry).contains(&plan.vector_size), "{kind:?}");
                assert_eq!(recorded.len(), 1);
                assert_eq!(recorded[0].0, kind);

                let overridden = testing::with_vector_size(VectorSizeOverride::Policy, || {
                    testing::with_kind_vector_size(kind, VectorSizeOverride::Fixed(2), || {
                        crate::LaunchPlan::elementwise(&client, kind, 100, 4, VECTOR_PAD, 2)
                    })
                })
                .unwrap();
                assert_eq!(overridden.vector_size, 2, "{kind:?}");

                // Overriding one function kind does not affect another.
                let other = if kind == KernelKind::FunctionGather {
                    KernelKind::FunctionAccumulate
                } else {
                    KernelKind::FunctionGather
                };
                let unaffected = testing::with_vector_size(VectorSizeOverride::Policy, || {
                    testing::with_kind_vector_size(kind, VectorSizeOverride::Fixed(2), || {
                        crate::LaunchPlan::elementwise(&client, other, 100, 4, VECTOR_PAD, 2)
                    })
                })
                .unwrap();
                let want = plan_of(other).vector_size;
                assert_eq!(unaffected.vector_size, want, "{kind:?} vs {other:?}");
            }
        });

        // Optional entries in TOML are parsed when valid and rejected when malformed.
        let base = uniform_toml();
        let with_opt = base
            .replacen(
                "[Cpu.vector_size]\n",
                "[Cpu.vector_size]\nInterpolate = { 4 = 4, 8 = 2 }\n",
                1,
            )
            .replacen(
                "[Cpu.cpu_block]\n",
                "[Cpu.cpu_block]\nInterpolate = { 4 = 8, 8 = 2 }\n",
                1,
            )
            .replacen(
                "[Cpu.cpu_units]\n",
                "[Cpu.cpu_units]\nInterpolate = { 4 = \"performance\", 8 = \"all\" }\n",
                1,
            );
        let parsed = VectorPolicy::parse(&with_opt, DeviceClass::Cpu).unwrap();
        assert_eq!(parsed.vector_size(KernelKind::Interpolate, 4), 4);
        assert_eq!(parsed.vector_size(KernelKind::Interpolate, 8), 2);
        assert_eq!(
            parsed.cpu_block_bytes(KernelKind::Interpolate, 4),
            Some(32 << 10)
        );
        assert_eq!(
            parsed.cpu_block_bytes(KernelKind::Interpolate, 8),
            Some(8 << 10)
        );
        assert_eq!(
            parsed.cpu_units(KernelKind::Interpolate, 4),
            Some(CpuUnits::Performance)
        );
        assert_eq!(
            parsed.cpu_units(KernelKind::Interpolate, 8),
            Some(CpuUnits::All)
        );

        let bad_opt = base.replacen(
            "[Cpu.vector_size]\n",
            "[Cpu.vector_size]\nInterpolate = { 4 = 3, 8 = 1 }\n",
            1,
        );
        assert!(VectorPolicy::parse(&bad_opt, DeviceClass::Cpu).is_err());

        // On a GPU a function kind is optional; the others still default.
        let gpu_row = |row: &str| {
            let header = "[Gpu.vector_size]\n";
            VectorPolicy::parse(
                &base.replacen(header, &format!("{header}FunctionGather = {row}\n"), 1),
                DeviceClass::Gpu,
            )
        };
        let parsed = gpu_row("{ 4 = 4, 8 = 2 }").unwrap();
        assert_eq!(parsed.vector_size(KernelKind::FunctionGather, 4), 4);
        assert_eq!(parsed.vector_size(KernelKind::FunctionGather, 8), 2);
        assert_eq!(parsed.vector_size(KernelKind::FunctionAccumulate, 4), 1);
        for bad in ["{ 4 = 3, 8 = 1 }", "4"] {
            assert!(gpu_row(bad).is_err(), "{bad}");
        }

        // Non-table optional row, bad optional cpu_block and cpu_units, and misspelled optional
        // kind keys in every per-kind table are rejected rather than silently ignored.
        let non_table = base.replacen(
            "[Cpu.vector_size]\n",
            "[Cpu.vector_size]\nInterpolate = 4\n",
            1,
        );
        assert!(
            VectorPolicy::parse(&non_table, DeviceClass::Cpu)
                .unwrap_err()
                .contains("Interpolate: not a table")
        );
        let bad_block = base.replacen(
            "[Cpu.cpu_block]\n",
            "[Cpu.cpu_block]\nInterpolate = { 4 = 3, 8 = 4 }\n",
            1,
        );
        assert!(VectorPolicy::parse(&bad_block, DeviceClass::Cpu).is_err());
        let bad_units = base.replacen(
            "[Cpu.cpu_units]\n",
            "[Cpu.cpu_units]\nInterpolate = { 4 = \"efficiency\", 8 = \"all\" }\n",
            1,
        );
        assert!(VectorPolicy::parse(&bad_units, DeviceClass::Cpu).is_err());
        for (header, row) in [
            ("[Cpu.vector_size]\n", "FunctionGater = { 4 = 4, 8 = 2 }\n"),
            ("[Cpu.cpu_block]\n", "FunctionGater = { 4 = 4, 8 = 4 }\n"),
            (
                "[Cpu.cpu_units]\n",
                "FunctionGater = { 4 = \"all\", 8 = \"all\" }\n",
            ),
        ] {
            let typo = base.replacen(header, &format!("{header}{row}"), 1);
            let err = VectorPolicy::parse(&typo, DeviceClass::Cpu).unwrap_err();
            assert!(
                err.contains("unknown kernel kind FunctionGater"),
                "{header}: {err}"
            );
        }
    }
}
