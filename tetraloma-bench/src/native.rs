//! The `[Cpu]` policies of the native CPU backend and their report sections (docs/design.md,
//! section 8, "Benchmarks", Native CPU backend; ADR-0106), from the records
//! `docs/perf/data/m26-cpu-*.json` of `scripts/bench/m26-cpu.sh`:
//!
//! - the vector size, block and units of the 18 kinds and the tile of each scalar size, by
//!   M10c's generic rule and the tile rule of ADR-0106 item 3;
//! - `loops` or `sumfact` per degree on tensor cells, by the same rule;
//! - the comparison with CubeCL CPU at its own policies, which has no vote.
//!
//! `[Gpu]` of each policy file is copied as text.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;
use tetraloma_device::{CpuUnits, DeviceClass, KernelKind};

use crate::candidates::{
    NATIVE_TILES, VectorConfig, native_grid, native_kinds, native_tiles, vector_baseline,
};
use crate::decide::{BLOCK_UNIT, DEFAULT_BLOCK_BYTES};
use crate::decide_generic::{BOUND, GenericRule, RuleOutcome, WITHIN, generic_rule, geomean};
use crate::decide_generic::{describe, format_r};
use crate::protocol::degree_rule_sizes;
use crate::record::{
    CubeDimMode, DegreeRecord, FUNCTION_KINDS, FunctionRecord, PerfLevel, Scalar, SweepRecord,
    read_records,
};
use crate::report::process_noise;

/// The platforms of the Cpu class, the local Mac being the M3 Max.
pub const TARGETS: [&str; 3] = ["m3max", "locust", "kathleen"];
/// The items of the vector rule.
pub const SIZES: [usize; 2] = [1_000_000, 10_000_000];
/// The points of a degree record: 10^6, or 10^5 for facet normals on intervals in f32 at p = 8
/// (ADR-0063).
fn points(family: &str, cell: &str, degree: u32, scalar: Scalar) -> usize {
    let [_, largest] = degree_rule_sizes(family, cell, scalar.bytes(), degree);
    largest.min(1_000_000)
}
const REALS: [(usize, Scalar); 2] = [(4, Scalar::F32), (8, Scalar::F64)];
const SLACK: f64 = 1e-12;

/// The markers of the generated M26 section in both reports.
pub const BEGIN_MARKER: &str = "<!-- BEGIN GENERATED M26; do not edit -->";
/// The end of the generated M26 section.
pub const END_MARKER: &str = "<!-- END GENERATED M26 -->";

const CELLS: [&str; 7] = [
    "Interval",
    "Triangle",
    "Quadrilateral",
    "Tetrahedron",
    "Hexahedron",
    "Prism",
    "Pyramid",
];
const FAMILIES: [&str; 6] = [
    "EVector",
    "Points",
    "Jacobian",
    "Normals",
    "FacetNormals",
    "PullBack",
];

/// `name` of `dir`, which must have records.
fn load<T>(
    dir: &Path,
    name: &str,
    parse: impl Fn(&Value) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let records = read_records(&dir.join(name), parse)?;
    if records.is_empty() {
        return Err(format!("{name}: no records"));
    }
    Ok(records)
}

fn load_targets<T>(
    dir: &Path,
    stem: &str,
    parse: impl Fn(&Value) -> Result<T, String> + Copy,
) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for target in TARGETS {
        out.extend(load(dir, &format!("m26-cpu-{stem}-{target}.json"), parse)?);
    }
    Ok(out)
}

/// The native grid records of every platform and both processes.
///
/// # Errors
///
/// A missing, empty or malformed file.
pub fn load_grid(dir: &Path) -> Result<Vec<SweepRecord>, String> {
    let mut out = Vec::new();
    for target in TARGETS {
        for seed in [1, 2] {
            let name = format!("m26-cpu-vector-{target}-s{seed}.json");
            out.extend(load(dir, &name, SweepRecord::from_json)?);
        }
    }
    Ok(out)
}

/// The records of the degree sweeps, the comparison and the turnaround.
pub struct Comparison {
    degree: Vec<DegreeRecord>,
    function: Vec<FunctionRecord>,
    cubecl_vector: Vec<SweepRecord>,
    cubecl_degree: Vec<DegreeRecord>,
    cubecl_function: Vec<FunctionRecord>,
    turnaround: Vec<Turnaround>,
}

struct Turnaround {
    what: String,
    backend: String,
    times_s: Vec<f64>,
}

impl Turnaround {
    fn from_json(v: &Value) -> Result<Turnaround, String> {
        let text = |key: &str| {
            let text = v[key].as_str().map(str::to_owned);
            text.ok_or_else(|| format!("turnaround: no {key}"))
        };
        let times = v["times_s"].as_array().ok_or("turnaround: no times_s")?;
        let times_s: Vec<f64> = times.iter().filter_map(Value::as_f64).collect();
        if times_s.is_empty() || times_s.len() != times.len() {
            return Err("turnaround: times_s is not a list of times".to_owned());
        }
        Ok(Turnaround {
            what: text("what")?,
            backend: text("backend")?,
            times_s,
        })
    }
}

/// Every record besides the grid.
///
/// # Errors
///
/// A missing, empty or malformed file.
pub fn load_comparison(dir: &Path) -> Result<Comparison, String> {
    Ok(Comparison {
        degree: load_targets(dir, "degree", DegreeRecord::from_json)?,
        function: load_targets(dir, "function", FunctionRecord::from_json)?,
        cubecl_vector: load_targets(dir, "cubecl-vector", SweepRecord::from_json)?,
        cubecl_degree: load_targets(dir, "cubecl-degree", DegreeRecord::from_json)?,
        cubecl_function: load_targets(dir, "cubecl-function", FunctionRecord::from_json)?,
        turnaround: load(dir, "m26-cpu-turnaround-m3max.json", Turnaround::from_json)?,
    })
}

type Times = BTreeMap<VectorConfig, f64>;

/// The time of every candidate of (`kind`, `scalar`) at `tile` on `target` at `size`: the
/// geometric mean of the processes' medians. A requested vector size has the time of the size it
/// resolves to, and performance cores that of all threads where the device reports none.
fn times(
    grid: &[SweepRecord],
    target: &str,
    (kind, scalar, size): (KernelKind, Scalar, usize),
    tile: Option<usize>,
) -> Result<Times, String> {
    let what = format!(
        "{target} {kind:?} {} at {size}, tile {tile:?}",
        scalar.name()
    );
    // By configuration, the median of each process.
    let mut seen: BTreeMap<VectorConfig, BTreeMap<Option<u64>, f64>> = BTreeMap::new();
    for r in grid.iter().filter(|r| {
        (r.target.as_str(), r.family, r.scalar) == (target, kind, scalar)
            && (r.nominal_n, r.tile) == (size, tile)
    }) {
        let units = match r.cube_dim {
            CubeDimMode::PerformanceCores => vec![CpuUnits::Performance],
            _ if r.cores.performance.is_none() => vec![CpuUnits::All, CpuUnits::Performance],
            _ => vec![CpuUnits::All],
        };
        for units in units {
            let config = VectorConfig {
                vector_size: r.vector_size_ran,
                tile,
                block_bytes: r.block_bytes,
                units: Some(units),
            };
            let old = seen.entry(config).or_default().insert(r.seed, r.median_s);
            if old.is_some() {
                return Err(format!("{what}: {config:?} measured twice in {:?}", r.seed));
            }
        }
    }
    let widest = seen.keys().map(|c| c.vector_size).max();
    let widest = widest.ok_or_else(|| format!("{what}: not measured"))?;
    native_grid(kind, tile)
        .into_iter()
        .map(|config| {
            let mut ran = config;
            ran.vector_size = config.vector_size.min(widest);
            match seen.get(&ran) {
                Some(t) if t.keys().eq(&[Some(1), Some(2)]) => {
                    let both: Vec<f64> = t.values().copied().collect();
                    Ok((config, geomean(&both)))
                }
                t => Err(format!(
                    "{what}: {ran:?} has {} records, want one of each process",
                    t.map_or(0, BTreeMap::len)
                )),
            }
        })
        .collect()
}

/// One `[Cpu]` entry of the vector policy.
pub struct Entry {
    kind: KernelKind,
    bytes: usize,
    members: Vec<Scalar>,
    outcome: RuleOutcome<VectorConfig>,
    /// By (target, member, size): the time of every candidate.
    cells: Vec<Times>,
}

impl Entry {
    fn decide(
        grid: &[SweepRecord],
        kind: KernelKind,
        bytes: usize,
        members: &[Scalar],
        tile: Option<usize>,
    ) -> Result<Entry, String> {
        let mut cells = Vec::new();
        for target in TARGETS {
            for &scalar in members {
                for size in SIZES {
                    cells.push(times(grid, target, (kind, scalar, size), tile)?);
                }
            }
        }
        let mut baseline = if FUNCTION_KINDS.contains(&kind) {
            VectorConfig {
                vector_size: 1,
                tile,
                block_bytes: Some(DEFAULT_BLOCK_BYTES),
                units: Some(CpuUnits::All),
            }
        } else {
            vector_baseline(DeviceClass::Cpu, kind, bytes)
        };
        baseline.tile = tile;
        let outcome = generic_rule(
            GenericRule::M10c,
            baseline,
            &native_grid(kind, tile),
            TARGETS.len() * members.len(),
            SIZES.len(),
            |config, member, size| Some(cells[member * SIZES.len() + size][&config]),
        );
        Ok(Entry {
            kind,
            bytes,
            members: members.to_vec(),
            outcome,
            cells,
        })
    }

    fn choice(&self) -> VectorConfig {
        self.outcome.choice
    }

    /// The choice's time in every cell.
    fn chosen(&self) -> impl Iterator<Item = f64> {
        self.cells.iter().map(|c| c[&self.outcome.choice])
    }

    fn time(&self, target: usize, member: Scalar, size: usize) -> Option<f64> {
        let member = self.members.iter().position(|&m| m == member)?;
        let cell = (target * self.members.len() + member) * SIZES.len() + size;
        Some(self.cells[cell][&self.outcome.choice])
    }

    fn reason(&self) -> String {
        if self.outcome.fallback {
            format!(
                "worst case: no candidate within {BOUND} everywhere; smallest is {}",
                format_r(self.outcome.worst)
            )
        } else if self.outcome.waived {
            "within the bound only without the admission gain".to_owned()
        } else {
            format!("geometric mean of r {}", format_r(self.outcome.geomean))
        }
    }
}

/// A tile's outcome for one scalar size.
struct TileRatio {
    tile: usize,
    geomean: f64,
    worst: f64,
}

/// The `[Cpu]` vector policy.
pub struct VectorChoice {
    entries: Vec<Entry>,
    /// By scalar size: the tile, whether it is a fallback, and every tile's ratios.
    tiles: BTreeMap<usize, (usize, bool, Vec<TileRatio>)>,
}

impl VectorChoice {
    /// The policy of the grid records (ADR-0106 items 1 to 3).
    ///
    /// # Errors
    ///
    /// A candidate without a record of each process on every platform.
    pub fn new(grid: &[SweepRecord]) -> Result<VectorChoice, String> {
        let mut entries = Vec::new();
        for (kind, scalars) in native_kinds() {
            for bytes in [4, 8] {
                let of = scalars.iter().filter(|s| s.bytes() == bytes);
                let members: Vec<Scalar> = of.copied().collect();
                for tile in native_tiles(kind) {
                    if !members.is_empty() {
                        entries.push(Entry::decide(grid, kind, bytes, &members, tile)?);
                    }
                }
            }
        }
        let tiles: BTreeMap<_, _> = [4, 8].map(|b| (b, choose_tile(&entries, b))).into();
        entries.retain(|e| e.choice().tile.is_none_or(|t| t == tiles[&e.bytes].0));
        Ok(VectorChoice { entries, tiles })
    }

    fn entry(&self, kind: KernelKind, bytes: usize) -> Option<&Entry> {
        let mut entries = self.entries.iter();
        entries.find(|e| e.kind == kind && e.bytes == bytes)
    }

    /// `vector-policy.toml` with this `[Cpu]` and the `[Gpu]` section of `live`.
    ///
    /// # Errors
    ///
    /// If `live` has no `[Gpu]` section.
    pub fn to_toml(&self, live: &str) -> Result<String, String> {
        let mut out = String::from(VECTOR_HEADER);
        let tiles = [4, 8].map(|b| self.tiles[&b].0);
        let _ = writeln!(
            out,
            "\n[Cpu]\nquad_tile = {{ 4 = {}, 8 = {} }}",
            tiles[0], tiles[1]
        );
        type Value = fn(Option<VectorConfig>) -> String;
        let parts: [(&str, Value); 3] = [
            ("vector_size", |c| {
                c.map_or(1, |c| c.vector_size).to_string()
            }),
            ("cpu_block", |c| {
                let bytes = c.and_then(|c| c.block_bytes);
                (bytes.unwrap_or(DEFAULT_BLOCK_BYTES) / BLOCK_UNIT).to_string()
            }),
            ("cpu_units", |c| match c.and_then(|c| c.units) {
                Some(CpuUnits::Performance) => "\"performance\"".to_owned(),
                _ => "\"all\"".to_owned(),
            }),
        ];
        for (part, value) in parts {
            let _ = writeln!(out, "[Cpu.{part}]");
            for (kind, _) in native_kinds() {
                let of = |bytes| value(self.entry(kind, bytes).map(Entry::choice));
                let _ = writeln!(out, "{kind:?} = {{ 4 = {}, 8 = {} }}", of(4), of(8));
            }
        }
        Ok(out + gpu_section(live)?)
    }
}

/// The tile of `bytes`-byte reals (ADR-0106 item 3): over the tiled kinds, each at its own
/// choice, the smallest geometric mean of the time relative to the fastest tile, among the tiles
/// nowhere more than 1.25 times slower; within 3% the smaller tile; without one, the smallest
/// worst case.
fn choose_tile(entries: &[Entry], bytes: usize) -> (usize, bool, Vec<TileRatio>) {
    let time = NATIVE_TILES.map(|tile| -> Vec<f64> {
        let of = entries.iter();
        of.filter(|e| e.bytes == bytes && e.choice().tile == Some(tile))
            .flat_map(Entry::chosen)
            .collect()
    });
    let fastest = |cell: usize| time.iter().map(|t| t[cell]).fold(f64::INFINITY, f64::min);
    let ratios: Vec<TileRatio> = NATIVE_TILES
        .iter()
        .zip(&time)
        .map(|(&tile, t)| {
            let r: Vec<f64> = t.iter().enumerate().map(|(i, t)| t / fastest(i)).collect();
            TileRatio {
                tile,
                geomean: geomean(&r),
                worst: r.into_iter().fold(0.0, f64::max),
            }
        })
        .collect();
    let kept = || ratios.iter().filter(|r| r.worst <= BOUND * (1.0 + SLACK));
    let best = kept().map(|r| r.geomean).fold(f64::INFINITY, f64::min);
    let near = kept().find(|r| r.geomean <= WITHIN * best * (1.0 + SLACK));
    let (tile, fallback) = match near {
        Some(r) => (r.tile, false),
        None => {
            let by = |a: &&TileRatio, b: &&TileRatio| a.worst.total_cmp(&b.worst);
            (ratios.iter().min_by(by).expect("three tiles").tile, true)
        }
    };
    (tile, fallback, ratios)
}

/// The text of a policy file from its `[Gpu]` section on.
fn gpu_section(live: &str) -> Result<&str, String> {
    let at = live
        .find("\n[Gpu")
        .ok_or("the policy has no [Gpu] section")?;
    Ok(&live[at..])
}

/// The cells on which `sumfact` is a candidate for `family` (ADR-0106 item 4).
fn sumfact_cells(family: &str) -> &'static [&'static str] {
    match family {
        "Normals" => &["Quadrilateral"],
        "Points" | "Jacobian" | "FacetNormals" | "PullBack" => {
            &["Quadrilateral", "Hexahedron", "Prism"]
        }
        _ => &[],
    }
}

/// The cells of a policy family: `Normals` has those of codimension 1.
fn cells_of(family: &str) -> &'static [&'static str] {
    if family == "Normals" {
        &CELLS[..3]
    } else {
        &CELLS
    }
}

/// The time of policy family `family` with `strategy`: the Jacobian's is the sum of J, det J and
/// the pseudo-inverse (ADR-0042).
fn degree_time(
    records: &[DegreeRecord],
    target: &str,
    family: &str,
    (cell, degree, scalar): (&str, u32, Scalar),
    strategy: &str,
) -> Result<f64, String> {
    let parts: &[&str] = match family {
        "Jacobian" => &["Jacobian", "DetJ", "Pinv"],
        _ => &[family],
    };
    let points = points(family, cell, degree, scalar);
    let iterations = (family == "PullBack").then_some(9);
    let mut sum = 0.0;
    for part in parts {
        let mut of = records.iter().filter(|r| {
            (r.target.as_str(), r.family.as_str(), r.cell.as_str()) == (target, *part, cell)
                && (r.degree, r.scalar, r.strategy.as_str()) == (degree, scalar, strategy)
                && (r.nominal_points, r.status.as_str()) == (points, "ok")
                && (r.iterations, r.launch_only) == (iterations, false)
                && (strategy == "policy" || r.strategy_ran == strategy)
        });
        match (of.next(), of.next()) {
            (Some(r), None) => sum += r.median_s,
            (r, _) => {
                return Err(format!(
                    "{target} {part} {cell} p = {degree} {} {strategy}: {} records",
                    scalar.name(),
                    if r.is_some() { "several" } else { "no" }
                ));
            }
        }
    }
    Ok(sum)
}

/// The pick of one degree.
struct Pick {
    family: &'static str,
    cell: &'static str,
    scalar: Scalar,
    degree: u32,
    outcome: RuleOutcome<&'static str>,
}

/// The `[Cpu]` degree policy: `loops` or `sumfact` on tensor cells, `loops` elsewhere.
pub struct DegreeChoice {
    picks: Vec<Pick>,
}

impl DegreeChoice {
    /// The picks of the degree records (ADR-0106 item 4).
    ///
    /// # Errors
    ///
    /// A strategy without a record on a platform.
    pub fn new(records: &Comparison) -> Result<DegreeChoice, String> {
        let mut picks = Vec::new();
        for family in FAMILIES {
            for &cell in sumfact_cells(family) {
                for (_, scalar) in REALS {
                    for degree in 1..=8 {
                        let at = (cell, degree, scalar);
                        let mut time = BTreeMap::new();
                        for (m, target) in TARGETS.into_iter().enumerate() {
                            for s in ["loops", "sumfact"] {
                                let t = degree_time(&records.degree, target, family, at, s)?;
                                time.insert((s, m), t);
                            }
                        }
                        let outcome = generic_rule(
                            GenericRule::M10c,
                            "loops",
                            &["loops", "sumfact"],
                            TARGETS.len(),
                            1,
                            |s, m, _| Some(time[&(s, m)]),
                        );
                        picks.push(Pick {
                            family,
                            cell,
                            scalar,
                            degree,
                            outcome,
                        });
                    }
                }
            }
        }
        Ok(DegreeChoice { picks })
    }

    fn strategy(&self, family: &str, cell: &str, scalar: Scalar, degree: u32) -> &'static str {
        let mut picks = self.picks.iter();
        picks
            .find(|p| (p.family, p.cell, p.scalar, p.degree) == (family, cell, scalar, degree))
            .map_or("loops", |p| p.outcome.choice)
    }

    /// `tetraloma-geometry/degree-policy.toml` with this `[Cpu]` and the `[Gpu]` sections of
    /// `live`.
    ///
    /// # Errors
    ///
    /// If `live` has no `[Gpu]` section.
    pub fn to_toml(&self, live: &str) -> Result<String, String> {
        let mut out = String::from(DEGREE_HEADER);
        for family in FAMILIES {
            let _ = writeln!(out, "\n[Cpu.{family}]");
            for cell in cells_of(family) {
                let ranges = REALS.map(|(bytes, scalar)| {
                    let mut last = "";
                    let mut ranges = Vec::new();
                    for degree in 1..=8 {
                        let s = self.strategy(family, cell, scalar, degree);
                        if s != last {
                            ranges.push(format!("[{degree}, \"{s}\"]"));
                            last = s;
                        }
                    }
                    format!("{bytes} = [{}]", ranges.join(", "))
                });
                let _ = writeln!(out, "{cell} = {{ {} }}", ranges.join(", "));
            }
        }
        Ok(out + gpu_section(live)?)
    }
}

/// `tetraloma-function/degree-policy.toml` with the one native strategy in `[Cpu]` and the
/// `[Gpu]` sections of `live`.
///
/// # Errors
///
/// If `live` has no `[Gpu]` section.
pub fn function_toml(live: &str) -> Result<String, String> {
    let mut out = String::from(FUNCTION_HEADER);
    let kinds = FUNCTION_KINDS.map(|k| format!("{k:?}"));
    for family in kinds.iter().map(String::as_str).chain(["Interpolate"]) {
        let _ = writeln!(out, "\n[Cpu.{family}]");
        let of = |cell: &&str| family != "DofTransform" || *cell == "Tetrahedron";
        for cell in CELLS.iter().filter(|c| of(c)) {
            let _ = writeln!(
                out,
                "{cell} = {{ 4 = [[1, \"loops\"]], 8 = [[1, \"loops\"]] }}"
            );
        }
    }
    Ok(out + gpu_section(live)?)
}

fn ms(t: f64) -> String {
    format!("{:.3}", t * 1e3)
}

/// The cells of a comparison row: native time, CubeCL time, and how many times native is faster.
fn against(native: f64, cubecl: f64) -> String {
    format!("{} | {} | {:.2}", ms(native), ms(cubecl), cubecl / native)
}

/// The machines of the grid records, and the noise between their two processes.
fn platforms(grid: &[SweepRecord]) -> Result<String, String> {
    let mut out = String::from(
        "### Platforms\n\n\
         | Row | Platform | Threads | Performance levels | Registers (bits) | Commit |\n\
         |---|---|---|---|---|---|\n",
    );
    for target in TARGETS {
        let r = grid.iter().find(|r| r.target == target);
        let r = r.ok_or_else(|| format!("{target}: no grid record"))?;
        let level = |l: &PerfLevel| format!("{} {}", l.physical, l.name);
        let levels: Vec<String> = r.cores.levels.iter().map(level).collect();
        let levels = if levels.is_empty() {
            "not reported".to_owned()
        } else {
            levels.join(", ")
        };
        let width = r
            .load_width
            .map_or("not reported".to_owned(), |w| w.to_string());
        let (threads, commit) = (r.cores.threads, &r.commit[..r.commit.len().min(7)]);
        let _ = writeln!(
            out,
            "| Platform | {target} | {threads} | {levels} | {width} | {commit} |"
        );
    }
    out.push_str(
        "\nNoise: the slower median of a configuration's two processes over the faster one.\n\n\
         | Row | Platform | Configurations | Median | 90% | Largest |\n|---|---|---|---|---|---|\n",
    );
    for n in process_noise(grid) {
        let _ = writeln!(
            out,
            "| Noise | {} | {} | {:.2} | {:.2} | {:.2} |",
            n.target, n.launches, n.median, n.p90, n.max
        );
    }
    out.push('\n');
    Ok(out)
}

/// The M26 section of `docs/perf/vectorization.md`.
///
/// # Errors
///
/// An entry without a CubeCL record, or a platform without a grid record.
pub fn render_vector(
    choice: &VectorChoice,
    grid: &[SweepRecord],
    records: &Comparison,
) -> Result<String, String> {
    let mut out = platforms(grid)?;
    out.push_str(
        "r is a time relative to the fastest candidate on the same platform, type and size. A \
         row shows the largest r of the choice on its platform.\n\n\
         ### Tile of quadrature fields\n\n\
         | Row | Bytes | Tile | Geometric mean | Largest | Chosen |\n|---|---|---|---|---|---|\n",
    );
    for (bytes, (tile, fallback, ratios)) in &choice.tiles {
        for r in ratios {
            let chosen = match (r.tile == *tile, fallback) {
                (false, _) => "no",
                (true, false) => "yes",
                (true, true) => "yes: smallest worst case, no tile within the bound",
            };
            let (mean, worst) = (format_r(r.geomean), format_r(r.worst));
            let _ = writeln!(
                out,
                "| Tile | {bytes} | {} | {mean} | {worst} | {chosen} |",
                r.tile
            );
        }
    }
    out.push_str(
        "\n### Vector size, block and units\n\n\
         | Row | Kind | Bytes | Platform | Choice | Fastest there | r | Reason |\n\
         |---|---|---|---|---|---|---|---|\n",
    );
    for e in &choice.entries {
        let n = e.cells.len() / TARGETS.len();
        for (t, target) in TARGETS.into_iter().enumerate() {
            let ratios = |c: &VectorConfig| -> Vec<f64> {
                let of = &e.outcome.r[c][t * e.members.len()..][..e.members.len()];
                of.iter().flatten().flatten().copied().collect()
            };
            debug_assert_eq!(ratios(&e.choice()).len(), n);
            let largest = ratios(&e.choice()).into_iter().fold(0.0, f64::max);
            let mean = |c: &VectorConfig| geomean(&ratios(c));
            let candidates = e.outcome.r.keys();
            let best = candidates.min_by(|a, b| mean(a).total_cmp(&mean(b)));
            let _ = writeln!(
                out,
                "| Choice | {:?} | {} | {target} | {} | {} | {} | {} |",
                e.kind,
                e.bytes,
                describe(&e.choice()),
                describe(best.expect("a candidate")),
                format_r(largest),
                e.reason()
            );
        }
    }
    out.push_str(
        "\n### Against CubeCL CPU at its M10c policy\n\n\
         | Row | Kind | Type | Platform | Items | Native (ms) | CubeCL (ms) | CubeCL / native |\n\
         |---|---|---|---|---|---|---|---|\n",
    );
    for (kind, scalars) in native_kinds() {
        for (t, target) in TARGETS.into_iter().enumerate() {
            for &scalar in scalars {
                for (s, size) in SIZES.into_iter().enumerate() {
                    let what = format!("{target} {kind:?} {} at {size}", scalar.name());
                    let native = choice
                        .entry(kind, scalar.bytes())
                        .and_then(|e| e.time(t, scalar, s))
                        .ok_or_else(|| format!("{what}: no native time"))?;
                    let mut of = records.cubecl_vector.iter().filter(|r| {
                        (r.target.as_str(), r.family) == (target, kind)
                            && (r.scalar, r.nominal_n) == (scalar, size)
                    });
                    let (Some(cubecl), None) = (of.next(), of.next()) else {
                        return Err(format!("{what}: not one CubeCL record"));
                    };
                    let _ = writeln!(
                        out,
                        "| CubeCL | {kind:?} | {} | {target} | 10^{} | {} |",
                        scalar.name(),
                        6 + s,
                        against(native, cubecl.median_s)
                    );
                }
            }
        }
    }
    Ok(out)
}

fn function_time(
    records: &[FunctionRecord],
    target: &str,
    family: &str,
    (cell, degree, scalar): (&str, u32, Scalar),
) -> Result<f64, String> {
    let mut found = records.iter().filter(|r| {
        (r.target.as_str(), r.family.as_str(), r.cell.as_str()) == (target, family, cell)
            && (r.degree, r.scalar, r.status.as_str()) == (degree, scalar, "ok")
            && (r.nominal_points, r.launch_only) == (1_000_000, false)
    });
    match (found.next(), found.next()) {
        (Some(r), None) => Ok(r.median_s),
        (r, _) => Err(format!(
            "{target} {family} {cell} p = {degree} {}: {} records",
            scalar.name(),
            if r.is_some() { "several" } else { "no" }
        )),
    }
}

/// The M26 section of `docs/perf/high-order.md`.
///
/// # Errors
///
/// A configuration without a record on either backend.
pub fn render_degree(choice: &DegreeChoice, records: &Comparison) -> Result<String, String> {
    let mut out = String::from(
        "### `loops` or `sumfact`\n\n\
         The platform columns show r of the pick; the fastest strategies are in the same order.\n\n\
         | Row | Family | Cell | Type | p | Pick | m3max | locust | kathleen | Fastest there | \
         Reason |\n|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for p in &choice.picks {
        let of = |m: usize| p.outcome.r[p.outcome.choice][m][0].map_or("-".to_owned(), format_r);
        let fastest = [0, 1, 2].map(|m: usize| {
            let mut all = p.outcome.r.iter();
            let first = all.find(|(_, r)| r[m][0] == Some(1.0));
            first.map_or("-", |(s, _)| *s)
        });
        let reason = if p.outcome.fallback {
            "worst case: neither within the bound"
        } else if p.outcome.waived {
            "within the bound only without the admission gain"
        } else {
            "within the bound"
        };
        let _ = writeln!(
            out,
            "| Strategy | {} | {} | {} | {} | {} | {} | {} | {} | {} | {reason} |",
            p.family,
            p.cell,
            p.scalar.name(),
            p.degree,
            p.outcome.choice,
            of(0),
            of(1),
            of(2),
            fastest.join(", ")
        );
    }
    out.push_str(
        "\n### Against CubeCL CPU at its M10c and M15 policies\n\n\
         10^6 points; FacetNormals on intervals in f32 at p = 8: 10^5 (ADR-0063).\n\n\
         | Row | Family | Cell | p | Type | Platform | Native (ms) | CubeCL (ms) | \
         CubeCL / native |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    let degrees = |cell: &str| -> &[u32] {
        if cell == "Pyramid" {
            &[1, 3]
        } else {
            &[1, 4, 8]
        }
    };
    let mut row = |family: &str, at: (&str, u32, Scalar), target: &str, times: String| {
        let (cell, degree, scalar) = at;
        let scalar = scalar.name();
        let _ = writeln!(
            out,
            "| CubeCL | {family} | {cell} | {degree} | {scalar} | {target} | {times} |"
        );
    };
    for family in FAMILIES {
        for &cell in cells_of(family) {
            for &p in degrees(cell) {
                for (_, scalar) in REALS {
                    for target in TARGETS {
                        let at = (cell, p, scalar);
                        let s = choice.strategy(family, cell, scalar, p);
                        let native = degree_time(&records.degree, target, family, at, s)?;
                        let cubecl =
                            degree_time(&records.cubecl_degree, target, family, at, "policy")?;
                        row(family, at, target, against(native, cubecl));
                    }
                }
            }
        }
    }
    for kind in FUNCTION_KINDS {
        let family = format!("{kind:?}");
        for cell in CELLS {
            let transform = kind == KernelKind::DofTransform;
            if transform && cell != "Tetrahedron" {
                continue;
            }
            for &p in degrees(cell) {
                let p = if transform && p == 1 { 2 } else { p };
                for (_, scalar) in REALS {
                    for target in TARGETS {
                        let at = (cell, p, scalar);
                        let native = function_time(&records.function, target, &family, at)?;
                        let cubecl = function_time(&records.cubecl_function, target, &family, at)?;
                        row(&family, at, target, against(native, cubecl));
                    }
                }
            }
        }
    }
    out.push_str(
        "\n### Turnaround on the Mac\n\n\
         `first-result`: a new process that builds a mesh, evaluates its Jacobians twice and \
         checks them. `test-suite`: `scripts/test-cpu.sh`, its tests built.\n\n\
         | Row | What | Backend | Median (s) | Runs |\n|---|---|---|---|---|\n",
    );
    for t in &records.turnaround {
        let median = crate::protocol::median(&t.times_s);
        let (what, backend, runs) = (&t.what, &t.backend, t.times_s.len());
        let _ = writeln!(
            out,
            "| Turnaround | {what} | {backend} | {median:.2} | {runs} |"
        );
    }
    Ok(out)
}

const VECTOR_HEADER: &str = "\
# Vector policy of tetraloma-device (docs/design.md, \"Launch plans and the vector policy\"; ADR-0015,
# ADR-0058, ADR-0065, ADR-0106).
#
# Two device classes, Cpu (the native CPU backend) and Gpu, each with one generic set per scalar
# size in bytes (4 and 8; ADR-0058): the QuadField tile width by scalar size; the vector size per
# kernel family and scalar size; on Cpu, the CPU block per kernel family and scalar size of the
# widest stream, in units of 4 KiB, and the CPU units (all hardware threads or the performance
# cores; ADR-0017). Cpu is written by `cargo run -p tetraloma-bench --bin native_report` from the
# records docs/perf/data/m26-cpu-vector-*.json (docs/perf/vectorization.md, M26; ADR-0106). Gpu
# is that of tetraloma-bench/history/vector-policy-m10c.toml, which `policy_report` writes from
# M10's records. Do not edit by hand.
";

const DEGREE_HEADER: &str = "\
# Degree policy of tetraloma-geometry (docs/design.md, \"Geometric factors\"; ADR-0042, item 3;
# ADR-0058, ADR-0065, ADR-0106).
#
# Per device class (Cpu, the native CPU backend, or Gpu; ADR-0058) and kernel family, per cell
# type and scalar size in bytes: the strategy of each degree range, as [first degree, strategy]
# pairs with ascending first degrees, starting at 1; the last range is open-ended. Families:
# EVector, Points, Jacobian (J, det J and the pseudo-inverse), Normals (codimension 1: intervals,
# triangles and quadrilaterals), FacetNormals and PullBack (with the device basis evaluator).
# Strategies: direct, loops, sumfact, shared, cooperative; Cpu has loops and sumfact. Cpu is
# written by `cargo run -p tetraloma-bench --bin native_report` from the records
# docs/perf/data/m26-cpu-degree-*.json (docs/perf/high-order.md, M26; ADR-0106). Gpu is that of
# tetraloma-bench/history/degree-policy-m10c.toml, which `high_order_report` writes. Do not edit
# by hand.
";

const FUNCTION_HEADER: &str = "\
# Degree policy of tetraloma-function (docs/design.md, \"Grid functions and their evaluation\";
# ADR-0058, ADR-0065, ADR-0071, ADR-0087, ADR-0106).
#
# Per device class (Cpu, the native CPU backend, or Gpu) and kernel family, per cell type and
# scalar size in bytes: the strategy of each degree range, as [first degree, strategy] pairs with
# ascending first degrees, starting at 1; the last range is open-ended. Families: FunctionGather,
# DofTransform (Tetrahedron only), FunctionEval, FunctionEvalComplex, FunctionAccumulate and
# Interpolate (default [[1, \"loops\"]] until M16). Strategies: direct, loops, sumfact, shared,
# cooperative; Cpu has one, loops, and is written by
# `cargo run -p tetraloma-bench --bin native_report` (ADR-0106). Gpu is that of
# tetraloma-bench/history/function-degree-policy-m15.toml, which `function_report` writes from
# the M15 records. Do not edit by hand.
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidates::TILED_KINDS;
    use crate::families::native_entries;
    use crate::record::Cores;

    /// A complete grid whose times are `time(target, kind, scalar, tile, vector size)`, the same
    /// at every block and unit setting. Locust and Kathleen have no performance cores.
    fn grid(time: impl Fn(&str, KernelKind, Scalar, usize, usize) -> f64) -> Vec<SweepRecord> {
        let mut out = Vec::new();
        for (kind, _, members) in native_entries() {
            for (scalar, tile) in members
                .iter()
                .flat_map(|&s| native_tiles(kind).into_iter().map(move |t| (s, t)))
            {
                for config in native_grid(kind, tile) {
                    for target in TARGETS {
                        let performance = config.units == Some(CpuUnits::Performance);
                        if performance && target != "m3max" {
                            continue;
                        }
                        for (size, seed) in SIZES.into_iter().flat_map(|n| [(n, 1), (n, 2)]) {
                            let v = config.vector_size;
                            let t = time(target, kind, scalar, tile.unwrap_or(0), v);
                            out.push(record(target, (kind, scalar, size), &config, t, seed));
                        }
                    }
                }
            }
        }
        out
    }

    fn record(
        target: &str,
        (kind, scalar, size): (KernelKind, Scalar, usize),
        config: &VectorConfig,
        time: f64,
        seed: u64,
    ) -> SweepRecord {
        let units = match config.units {
            Some(CpuUnits::Performance) => CubeDimMode::PerformanceCores,
            _ => CubeDimMode::Plan,
        };
        SweepRecord {
            target: target.to_owned(),
            family: kind,
            scalar,
            nominal_n: size,
            vector_size: config.vector_size,
            vector_size_ran: config.vector_size,
            tile: config.tile,
            block_bytes: config.block_bytes,
            cube_dim: units,
            seed: Some(seed),
            cores: Cores {
                performance: (target == "m3max").then_some(12),
                efficiency: None,
                threads: 16,
                levels: Vec::new(),
            },
            median_s: time * size as f64,
            backend: "native-cpu".to_owned(),
            device: "test".to_owned(),
            device_class: DeviceClass::Cpu,
            legacy_class: None,
            n: size,
            units: 16,
            times_s: Vec::new(),
            calls_per_run: 1,
            calibration_s: 0.0,
            compile_s: 0.0,
            kernel_cache: "off".to_owned(),
            bandwidth_ratio: None,
            commit: String::new(),
            profile: "release".to_owned(),
            load_width: None,
            fallback_reason: None,
            node_load: None,
            positions: None,
        }
    }

    /// The generic rule per kind, and the tile rule over the tiled kinds.
    #[test]
    fn choices_follow_the_times() {
        // Twice the speed at vector size 4 for `Fill`; the tile matters to the f32 fields only.
        let fast = |target: &str, tile: usize| match (target, tile) {
            ("kathleen", 4) => 2.0,
            (_, 16) => 0.9,
            _ => 1.0,
        };
        let grid_of = |slow_16: f64| {
            grid(move |target, kind, scalar, tile, v| {
                let tiled = TILED_KINDS.contains(&kind) && scalar == Scalar::F32;
                let at_tile = if tiled { fast(target, tile) } else { 1.0 };
                let slow = if tiled && tile == 16 && target == "locust" {
                    slow_16
                } else {
                    1.0
                };
                let at_size = if kind == KernelKind::Fill && v == 4 {
                    0.5
                } else {
                    1.0
                };
                at_tile * slow * at_size
            })
        };
        let choice = VectorChoice::new(&grid_of(1.0)).unwrap();
        let fill = choice.entry(KernelKind::Fill, 4).unwrap().choice();
        assert_eq!((fill.vector_size, fill.tile), (4, None));
        let copy = choice.entry(KernelKind::Copy, 4).unwrap().choice();
        assert_eq!(copy.vector_size, 1);
        // f32: 16 is 10% faster. f64: all tiles are equal, so the smallest.
        assert_eq!((choice.tiles[&4].0, choice.tiles[&4].1), (16, false));
        assert_eq!((choice.tiles[&8].0, choice.tiles[&8].1), (4, false));
        for kind in TILED_KINDS {
            let tile = choice.entry(kind, 4).unwrap().choice().tile;
            assert_eq!(tile, Some(16), "{kind:?}");
        }
        // 16 is more than 1.25 times slower on one platform, and 4 on another: 8.
        let choice = VectorChoice::new(&grid_of(1.5)).unwrap();
        assert_eq!((choice.tiles[&4].0, choice.tiles[&4].1), (8, false));

        let live = include_str!("../history/vector-policy-m10c.toml");
        let text = choice.to_toml(live).unwrap();
        let policy: toml::Table = text.parse().unwrap();
        assert_eq!(policy["Cpu"]["quad_tile"]["4"].as_integer(), Some(8));
        assert_eq!(policy["Cpu"]["vector_size"].as_table().unwrap().len(), 18);
        // Every block has the same time: the smallest, 4 KiB.
        assert_eq!(
            policy["Cpu"]["cpu_block"]["Fill"]["4"].as_integer(),
            Some(1)
        );
        assert_eq!(gpu_section(&text), gpu_section(live));
    }

    /// Without a tile within the bound the smallest worst case is taken, and says so.
    #[test]
    fn tile_falls_back_to_the_smallest_worst_case() {
        let choice = VectorChoice::new(&grid(|target, kind, _, tile, _| match (target, tile) {
            _ if !TILED_KINDS.contains(&kind) => 1.0,
            ("m3max", 4) => 2.0,
            ("locust", 8) => 1.5,
            ("kathleen", 16) => 1.8,
            _ => 1.0,
        }))
        .unwrap();
        assert_eq!((choice.tiles[&4].0, choice.tiles[&4].1), (8, true));
    }

    /// A configuration that one process did not measure is an error, not a gap.
    #[test]
    fn incomplete_grids_are_errors() {
        let mut records = grid(|_, _, _, _, _| 1.0);
        let last = records.pop().unwrap();
        let error = VectorChoice::new(&records).err().unwrap();
        assert!(error.contains(&format!("{:?}", last.family)), "{error}");
    }

    #[test]
    fn function_policy_has_one_native_strategy() {
        let live = include_str!("../history/function-degree-policy-m15.toml");
        let text = function_toml(live).unwrap();
        let policy: toml::Table = text.parse().unwrap();
        let old: toml::Table = live.parse().unwrap();
        let cells = |p: &toml::Table| -> Vec<(String, Vec<String>)> {
            let cpu = p["Cpu"].as_table().unwrap();
            let of = |t: &toml::Value| t.as_table().unwrap().keys().cloned().collect();
            cpu.iter().map(|(k, t)| (k.clone(), of(t))).collect()
        };
        assert_eq!(cells(&policy), cells(&old));
        assert_eq!(gpu_section(&text), gpu_section(live));
    }
}
