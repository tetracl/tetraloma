//! Acceptance tests A2 and A3 of M26 (docs/plans/M26.md; docs/design.md, section 8,
//! "Benchmarks", Native CPU backend, and section 23; ADR-0092, ADR-0106): the committed records
//! `docs/perf/data/m26-cpu-*.json` cover the native CPU backend and CubeCL CPU on every Cpu
//! platform, and the `[Cpu]` sections of the three policy files follow from them. The rules are
//! recomputed here, without the decision code of `tetraloma-bench`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde_json::Value;
use tetraloma_bench::record::{
    Cores, CubeDimMode, DegreeRecord, FunctionRecord, NodeLoad, Scalar, SweepRecord, read_records,
};
use tetraloma_device::{DeviceClass, KernelKind};

/// The platforms of the Cpu class (section 8, "Where"), the local Mac being the M3 Max.
const TARGETS: [&str; 3] = ["m3max", "locust", "kathleen"];
const SIZES: [usize; 2] = [1_000_000, 10_000_000];
const VECTORS: [usize; 4] = [1, 4, 8, 16];
const BLOCKS: [usize; 3] = [4 << 10, 16 << 10, 64 << 10];
const TILES: [usize; 3] = [4, 8, 16];
const TILED: [KernelKind; 4] = [
    KernelKind::GeomFactors,
    KernelKind::PullBack,
    KernelKind::FunctionEval,
    KernelKind::FunctionEvalComplex,
];
const FUNCTION_KINDS: [KernelKind; 5] = [
    KernelKind::FunctionGather,
    KernelKind::DofTransform,
    KernelKind::FunctionEval,
    KernelKind::FunctionEvalComplex,
    KernelKind::FunctionAccumulate,
];
const CELLS: [&str; 7] = [
    "Interval",
    "Triangle",
    "Quadrilateral",
    "Tetrahedron",
    "Hexahedron",
    "Prism",
    "Pyramid",
];
/// The commit of the CubeCL CPU records and the turnaround times, the last measured before that
/// backend was removed (#459).
const BASELINE: &str = "04ad3f33cd099ce966d27e606157d73554338a09";
const BYTES: [(usize, Scalar); 2] = [(4, Scalar::F32), (8, Scalar::F64)];
const BEGIN: &str = "<!-- BEGIN GENERATED M26; do not edit -->";
const END: &str = "<!-- END GENERATED M26 -->";

/// (vector size, tile, block, performance cores), in the order of simplicity.
type Key = (usize, Option<usize>, usize, bool);
type Times = BTreeMap<Key, f64>;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn read(path: &str) -> String {
    std::fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn table(path: &str) -> toml::Table {
    read(path).parse().unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn records<T>(name: &str, parse: impl Fn(&Value) -> Result<T, String>) -> Vec<T> {
    let path = root().join("docs/perf/data").join(name);
    let out = read_records(&path, parse).unwrap_or_else(|e| panic!("{e}"));
    assert!(!out.is_empty(), "{name}: no records");
    out
}

fn grid() -> Vec<SweepRecord> {
    TARGETS
        .iter()
        .flat_map(|t| [1, 2].map(|s| format!("m26-cpu-vector-{t}-s{s}.json")))
        .flat_map(|name| records(&name, SweepRecord::from_json))
        .collect()
}

fn degree(infix: &str) -> Vec<DegreeRecord> {
    TARGETS
        .iter()
        .flat_map(|t| records(&format!("m26-cpu-{infix}{t}.json"), DegreeRecord::from_json))
        .collect()
}

fn function(infix: &str) -> Vec<FunctionRecord> {
    TARGETS
        .iter()
        .flat_map(|t| {
            records(
                &format!("m26-cpu-{infix}{t}.json"),
                FunctionRecord::from_json,
            )
        })
        .collect()
}

/// Every kind of `[Cpu]` with the types it is measured in.
fn kinds() -> Vec<(KernelKind, Vec<Scalar>)> {
    use KernelKind as K;
    use Scalar::{F32, F64, U32};
    let mut out = vec![
        (K::Fill, vec![F32, F64, U32]),
        (K::Copy, vec![U32]),
        (K::Reduce, vec![F32, F64, U32]),
        (K::ScanTile, vec![U32]),
        (K::SortDigits, vec![U32]),
        (K::Gather, vec![F32, F64, U32]),
        (K::Pack, vec![F32, F64]),
        (K::TopologyKeys, vec![U32]),
        (K::PermutationInfo, vec![U32]),
        (K::EVector, vec![F32, F64]),
        (K::GeomFactors, vec![F32, F64]),
        (K::PullBack, vec![F32, F64]),
        (K::Scalar, vec![U32, F64]),
    ];
    out.extend(FUNCTION_KINDS.map(|k| (k, vec![F32, F64])));
    out
}

fn members(scalars: &[Scalar], bytes: usize) -> Vec<Scalar> {
    let of = |s: &&Scalar| s.bytes() == bytes;
    scalars.iter().filter(of).copied().collect()
}

fn geomean(v: &[f64]) -> f64 {
    assert!(!v.is_empty(), "the mean of nothing");
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        0.5 * (v[m - 1] + v[m])
    }
}

/// The vector policy a record ran under.
struct Ran {
    what: String,
    kind: String,
    bytes: usize,
    vector_size: usize,
    tile: Option<usize>,
    block: Option<usize>,
}

impl Ran {
    fn sweep(r: &SweepRecord) -> Ran {
        Ran {
            what: format!("{} CubeCL CPU {:?} {}", r.target, r.family, r.scalar.name()),
            kind: format!("{:?}", r.family),
            bytes: r.scalar.bytes(),
            vector_size: r.vector_size,
            tile: r.tile,
            block: r.block_bytes,
        }
    }

    fn degree(r: &DegreeRecord) -> Ran {
        let kind = match r.family.as_str() {
            "EVector" | "PullBack" => &r.family,
            _ => "GeomFactors",
        };
        Ran {
            what: format!(
                "{} {} {} {}",
                r.target,
                r.backend,
                r.family,
                r.scalar.name()
            ),
            kind: kind.to_owned(),
            bytes: r.scalar.bytes(),
            vector_size: r.policy_vector_size,
            tile: Some(r.tile),
            block: r.block_bytes,
        }
    }

    fn function(r: &FunctionRecord) -> Ran {
        Ran {
            what: format!(
                "{} {} {} {}",
                r.target,
                r.backend,
                r.family,
                r.scalar.name()
            ),
            kind: r.family.clone(),
            bytes: r.scalar.bytes(),
            vector_size: r.policy_vector_size,
            tile: Some(r.tile),
            block: r.block_bytes,
        }
    }

    /// `[Cpu]` of `policy` gives this record's vector size, tile and block; a kind without an
    /// entry has vector size 1 and blocks of 16 KiB.
    fn under(&self, policy: &toml::Table) {
        let (cpu, bytes) = (&policy["Cpu"], self.bytes.to_string());
        let entry = |part: &str, default: usize| {
            let of = cpu[part].get(&self.kind).and_then(|k| k.get(&bytes));
            of.map_or(default, |v| v.as_integer().unwrap() as usize)
        };
        let what = &self.what;
        assert_eq!(self.vector_size, entry("vector_size", 1), "{what}");
        assert_eq!(self.block, Some(entry("cpu_block", 4) * 4096), "{what}");
        let tile = cpu["quad_tile"][&bytes].as_integer().unwrap() as usize;
        assert!(self.tile.is_none_or(|t| t == tile), "{what}: tile");
    }
}

/// What every record must say about its run.
struct Run<'a> {
    what: String,
    target: &'a str,
    backend: (&'a str, &'a str),
    class: DeviceClass,
    commit: &'a str,
    profile: &'a str,
    cores: &'a Cores,
    load_width: Option<u32>,
    fallback: &'a Option<String>,
    load: &'a Option<NodeLoad>,
    times: &'a [f64],
    median_s: f64,
}

fn check_run(r: Run<'_>, commits: &mut BTreeSet<String>) {
    let what = r.what;
    assert_eq!(r.backend.0, r.backend.1, "{what}: backend");
    assert_eq!(r.class, DeviceClass::Cpu, "{what}: class");
    assert_eq!(r.profile, "release", "{what}: profile");
    assert!(
        r.commit.len() == 40 && r.commit.bytes().all(|b| b.is_ascii_hexdigit()),
        "{what}: {:?} is not a clean commit",
        r.commit
    );
    commits.insert(r.commit.to_owned());
    assert_eq!(r.fallback, &None, "{what}: a fallback platform");
    let width = if r.target == "kathleen" { 512 } else { 128 };
    assert_eq!(r.load_width, Some(width), "{what}: register width");
    let threads = match r.target {
        "kathleen" => 20,
        "locust" => 72,
        _ => 16,
    };
    assert_eq!(r.cores.threads, threads, "{what}: threads");
    if r.target == "m3max" {
        let complete = r.cores.performance.is_some() && !r.cores.levels.is_empty();
        assert!(complete, "{what}: no performance levels");
    }
    if r.target == "locust" {
        let load = r
            .load
            .as_ref()
            .unwrap_or_else(|| panic!("{what}: no node load"));
        for l in [&load.before, &load.after] {
            assert_eq!(l, "idle", "{what}: the node was not idle");
        }
    }
    assert_eq!(r.times.len(), 5, "{what}: five timed runs");
    assert!(r.times.iter().all(|&t| t > 0.0), "{what}: {:?}", r.times);
    let m = median(r.times);
    assert!((m - r.median_s).abs() <= 1e-12 * m, "{what}: median");
}

fn check_sweep(r: &SweepRecord, backend: &str, commits: &mut BTreeSet<String>) {
    let run = Run {
        what: format!(
            "{} {} {:?} {} {} v={} tile={:?} block={:?}",
            r.target,
            r.backend,
            r.family,
            r.scalar.name(),
            r.nominal_n,
            r.vector_size,
            r.tile,
            r.block_bytes
        ),
        target: &r.target,
        backend: (&r.backend, backend),
        class: r.device_class,
        commit: &r.commit,
        profile: &r.profile,
        cores: &r.cores,
        load_width: r.load_width,
        fallback: &r.fallback_reason,
        load: &r.node_load,
        times: &r.times_s,
        median_s: r.median_s,
    };
    check_run(run, commits);
}

fn accurate(error: Option<f64>, tolerance: Option<f64>) -> bool {
    matches!((error, tolerance), (Some(e), Some(t)) if e <= t)
}

fn check_degree(r: &DegreeRecord, backend: &str, commits: &mut BTreeSet<String>) {
    let what = format!(
        "{} {} {} {} p={} {} {}",
        r.target,
        r.backend,
        r.family,
        r.cell,
        r.degree,
        r.scalar.name(),
        r.strategy
    );
    assert_eq!(r.status, "ok", "{what}");
    let ok = accurate(r.check_error, r.check_tolerance);
    assert!(ok && !r.launch_only, "{what}: accuracy");
    // ADR-0063: more points on an interval exceed the resolution of f32.
    let coarse = (r.family.as_str(), r.cell.as_str()) == ("FacetNormals", "Interval")
        && (r.degree, r.scalar) == (8, Scalar::F32);
    let points = if coarse { 100_000 } else { 1_000_000 };
    assert_eq!(r.nominal_points, points, "{what}: points");
    let run = Run {
        what,
        target: &r.target,
        backend: (&r.backend, backend),
        class: r.device_class,
        commit: &r.commit,
        profile: &r.profile,
        cores: &r.cores,
        load_width: r.load_width,
        fallback: &r.fallback_reason,
        load: &r.node_load,
        times: &r.times_s,
        median_s: r.median_s,
    };
    check_run(run, commits);
}

fn check_function(r: &FunctionRecord, backend: &str, commits: &mut BTreeSet<String>) {
    let what = format!(
        "{} {} {} {} p={} {} {}",
        r.target,
        r.backend,
        r.family,
        r.cell,
        r.degree,
        r.scalar.name(),
        r.strategy
    );
    assert_eq!(r.status, "ok", "{what}");
    let ok = accurate(r.check_error, r.check_tolerance);
    assert!(ok && !r.launch_only, "{what}: accuracy");
    assert_eq!(r.nominal_points, 1_000_000, "{what}: points");
    let run = Run {
        what,
        target: &r.target,
        backend: (&r.backend, backend),
        class: r.device_class,
        commit: &r.commit,
        profile: &r.profile,
        cores: &r.cores,
        load_width: r.load_width,
        fallback: &r.fallback_reason,
        load: &r.node_load,
        times: &r.times_s,
        median_s: r.median_s,
    };
    check_run(run, commits);
}

/// The unit settings a record counts for: without performance cores all threads count for both.
fn units(r: &SweepRecord) -> Vec<bool> {
    match r.cube_dim {
        CubeDimMode::PerformanceCores => vec![true],
        _ if r.cores.performance.is_none() => vec![false, true],
        _ => vec![false],
    }
}

/// The candidates of an entry at `tile`.
fn candidates(kind: KernelKind, tile: Option<usize>) -> Vec<Key> {
    let mut out = Vec::new();
    for v in VECTORS {
        if (kind == KernelKind::Scalar && v > 1) || tile.is_some_and(|t| v > t) {
            continue;
        }
        for block in BLOCKS {
            for performance in [false, true] {
                out.push((v, tile, block, performance));
            }
        }
    }
    out
}

/// The time of every candidate of (`kind`, `scalar`) at `tile` on `target` at `size`: the
/// geometric mean of the two processes' medians, a requested vector size taking the time of the
/// size it resolves to.
fn times(
    grid: &[SweepRecord],
    target: &str,
    kind: KernelKind,
    scalar: Scalar,
    size: usize,
    tile: Option<usize>,
) -> Times {
    let mut seen: BTreeMap<Key, BTreeMap<u64, f64>> = BTreeMap::new();
    for r in grid.iter().filter(|r| {
        r.target == target
            && r.family == kind
            && r.scalar == scalar
            && r.nominal_n == size
            && r.tile == tile
    }) {
        for performance in units(r) {
            let key = (
                r.vector_size,
                tile,
                r.block_bytes.expect("a block"),
                performance,
            );
            let old = seen
                .entry(key)
                .or_default()
                .insert(r.seed.expect("a seed"), r.median_s);
            assert_eq!(old, None, "{target} {kind:?} {key:?}: measured twice");
        }
    }
    let widest = seen.keys().map(|k| k.0).max().unwrap_or_else(|| {
        panic!(
            "{target} {kind:?} {} {size} tile {tile:?}: not measured",
            scalar.name()
        )
    });
    candidates(kind, tile)
        .into_iter()
        .map(|key| {
            let at = (key.0.min(widest), key.1, key.2, key.3);
            let t = seen.get(&at).unwrap_or_else(|| {
                panic!(
                    "{target} {kind:?} {} {size}: {at:?} not measured",
                    scalar.name()
                )
            });
            assert_eq!(t.len(), 2, "{target} {kind:?} {at:?}: two processes");
            (key, geomean(&t.values().copied().collect::<Vec<_>>()))
        })
        .collect()
}

/// The outcome of the generic rule: the choice, its largest r on each cell, and whether no
/// candidate met the bound.
struct Choice<K> {
    key: K,
    r: Vec<f64>,
    fallback: bool,
}

/// The generic decision rule (ADR-0058 item 4, ADR-0065 item 3): `cells[c]` holds a member's
/// times at the rule size `c % sizes`; the order of `K` is the order of simplicity.
fn rule<K: Copy + Ord>(cells: &[BTreeMap<K, f64>], sizes: usize, baseline: K) -> Choice<K> {
    const SLACK: f64 = 1.0 + 1e-12;
    let all: Vec<K> = cells[0].keys().copied().collect();
    assert!(all.contains(&baseline), "the baseline is not measured");
    let fastest: Vec<f64> = cells
        .iter()
        .map(|c| c.values().copied().fold(f64::INFINITY, f64::min))
        .collect();
    let r = |k: &K| -> Vec<f64> { cells.iter().zip(&fastest).map(|(c, f)| c[k] / f).collect() };
    let worst = |k: &K| r(k).into_iter().fold(0.0, f64::max);
    let admitted: Vec<K> = all
        .iter()
        .copied()
        .filter(|k| {
            *k == baseline
                || (0..sizes).all(|s| {
                    let of = cells.iter().skip(s).step_by(sizes);
                    geomean(&of.map(|c| c[k] / c[&baseline]).collect::<Vec<_>>()) <= SLACK / 1.10
                })
        })
        .collect();
    let bound = |v: &[K]| -> Vec<K> {
        v.iter()
            .copied()
            .filter(|k| worst(k) <= 1.25 * SLACK)
            .collect()
    };
    let mut kept = bound(&admitted);
    if kept.is_empty() {
        kept = bound(&all);
    }
    let fallback = kept.is_empty();
    let key = if fallback {
        let by = |a: &K, b: &K| worst(a).total_cmp(&worst(b)).then(a.cmp(b));
        admitted.into_iter().min_by(by).expect("the baseline")
    } else {
        let best = kept
            .iter()
            .map(|k| geomean(&r(k)))
            .fold(f64::INFINITY, f64::min);
        let near = |k: &K| geomean(&r(k)) <= 1.03 * best * SLACK;
        kept.into_iter().filter(near).min().expect("the best")
    };
    Choice {
        key,
        r: r(&key),
        fallback,
    }
}

/// The baseline: vector size 1 at the entry's block and units before M10 (ADR-0060 item 2), or
/// for the function kinds, which had no entry, at the default block of 16 KiB on all threads.
fn baseline(history: &toml::Table, kind: KernelKind, bytes: usize, tile: Option<usize>) -> Key {
    if FUNCTION_KINDS.contains(&kind) {
        return (1, tile, 16 << 10, false);
    }
    let class = &history["CpuSimd128"];
    let (name, bytes) = (format!("{kind:?}"), bytes.to_string());
    let block = class["cpu_block"][&name][&bytes].as_integer().unwrap() as usize;
    let units = class["cpu_units"][&name][&bytes].as_str().unwrap();
    (1, tile, block * 4096, units == "performance")
}

/// The cells of an entry at `tile`: for every member the two sizes.
fn cells(grid: &[SweepRecord], kind: KernelKind, of: &[Scalar], tile: Option<usize>) -> Vec<Times> {
    let mut out = Vec::new();
    for target in TARGETS {
        for &scalar in of {
            for size in SIZES {
                out.push(times(grid, target, kind, scalar, size, tile));
            }
        }
    }
    out
}

/// The tile of a scalar size (ADR-0106 item 3), whether no tile met the bound, and the choices of
/// the tiled kinds at it.
fn tile_rule(
    grid: &[SweepRecord],
    history: &toml::Table,
    bytes: usize,
    scalar: Scalar,
) -> (usize, bool, BTreeMap<String, Choice<Key>>) {
    let mut choices = BTreeMap::new();
    // By tile, the time of each kind's choice on every platform and size.
    let mut time: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for tile in TILES {
        for kind in TILED {
            let cells = cells(grid, kind, &[scalar], Some(tile));
            let c = rule(&cells, 2, baseline(history, kind, bytes, Some(tile)));
            time.entry(tile)
                .or_default()
                .extend(cells.iter().map(|t| t[&c.key]));
            choices.insert((tile, format!("{kind:?}")), c);
        }
    }
    let fastest: Vec<f64> = (0..time[&4].len())
        .map(|i| time.values().map(|t| t[i]).fold(f64::INFINITY, f64::min))
        .collect();
    let r = |tile: &usize| -> Vec<f64> {
        time[tile]
            .iter()
            .zip(&fastest)
            .map(|(t, f)| t / f)
            .collect()
    };
    let worst = |tile: &usize| r(tile).into_iter().fold(0.0, f64::max);
    let kept: Vec<usize> = TILES
        .into_iter()
        .filter(|t| worst(t) <= 1.25 * (1.0 + 1e-12))
        .collect();
    let fallback = kept.is_empty();
    let tile = if fallback {
        let by = |a: &usize, b: &usize| worst(a).total_cmp(&worst(b)).then(a.cmp(b));
        TILES.into_iter().min_by(by).unwrap()
    } else {
        let best = kept
            .iter()
            .map(|t| geomean(&r(t)))
            .fold(f64::INFINITY, f64::min);
        let near = |t: &usize| geomean(&r(t)) <= 1.03 * best * (1.0 + 1e-12);
        kept.into_iter().filter(near).min().unwrap()
    };
    let at = choices.into_iter().filter(|((t, _), _)| *t == tile);
    let at = at.map(|((_, kind), c)| (kind, c)).collect();
    (tile, fallback, at)
}

/// The strategies' families and cells where `sumfact` is a candidate.
fn sumfact_cells(family: &str) -> &'static [&'static str] {
    match family {
        "Normals" => &["Quadrilateral"],
        "Points" | "Jacobian" | "FacetNormals" | "PullBack" => {
            &["Quadrilateral", "Hexahedron", "Prism"]
        }
        _ => &[],
    }
}

/// The bench families whose times sum to a policy family's (ADR-0042).
fn parts(family: &str) -> Vec<(&str, Option<u32>)> {
    match family {
        "Jacobian" => vec![("Jacobian", None), ("DetJ", None), ("Pinv", None)],
        "PullBack" => vec![("PullBack", Some(9))],
        f => vec![(f, None)],
    }
}

fn degree_time(
    data: &[DegreeRecord],
    target: &str,
    family: &str,
    (cell, p, scalar): (&str, u32, Scalar),
    strategy: &str,
) -> f64 {
    let mut sum = 0.0;
    for (part, iterations) in parts(family) {
        let of: Vec<&DegreeRecord> = data
            .iter()
            .filter(|r| {
                r.target == target
                    && r.family == part
                    && r.iterations == iterations
                    && r.cell == cell
                    && r.degree == p
                    && r.scalar == scalar
                    && r.node_family == "equispaced"
                    && r.strategy == strategy
                    && r.strategy_ran == strategy
                    && r.nominal_points == 1_000_000
            })
            .collect();
        assert_eq!(
            of.len(),
            1,
            "{target} {part} {iterations:?} {cell} p={p} {} {strategy}: one record",
            scalar.name()
        );
        sum += of[0].median_s;
    }
    sum
}

/// The generated M26 section of a report, as table rows.
fn section(path: &str) -> Vec<Vec<String>> {
    let text = read(path);
    let begin = text
        .find(BEGIN)
        .unwrap_or_else(|| panic!("{path}: no M26 section"));
    let end = text[begin..]
        .find(END)
        .unwrap_or_else(|| panic!("{path}: M26 has no end"))
        + begin;
    text[begin..end]
        .lines()
        .filter_map(|l| l.strip_prefix("| ")?.strip_suffix(" |"))
        .map(|l| l.split(" | ").map(str::to_owned).collect())
        .collect()
}

/// The family of `degree-policy.toml` that a bench family belongs to.
fn policy_family(family: &str) -> &str {
    match family {
        "DetJ" | "Pinv" => "Jacobian",
        _ => family,
    }
}

/// A record at the live policy ran the strategy that the `entry` of its cell has at `degree`.
fn check_policy(
    entry: &toml::Value,
    degree: u32,
    scalar: Scalar,
    requested: &str,
    (family, ran): &(String, String),
) {
    let ranges = ranges(&entry[&scalar.bytes().to_string()]);
    let mut from = ranges.iter().rev();
    let want = from.find(|(first, _)| *first <= i64::from(degree)).unwrap();
    let what = format!("CubeCL CPU {family} p={degree} {}", scalar.name());
    assert_eq!((requested, ran), ("policy", &want.1), "{what}");
}

fn has_row(rows: &[Vec<String>], start: &[&str], what: &str) -> Vec<String> {
    let mut of = rows
        .iter()
        .filter(|r| r.len() > start.len() && r[..start.len()] == *start);
    let row = of
        .next()
        .unwrap_or_else(|| panic!("{what}: no row {start:?}"));
    assert!(of.next().is_none(), "{what}: two rows {start:?}");
    assert!(
        row.iter().all(|c| !c.trim().is_empty()),
        "{what}: empty cell in {row:?}"
    );
    row.clone()
}

/// A2: the three Cpu platforms measured the whole grid in two interleaved processes, the
/// strategies and the function kernels at one commit, and CubeCL CPU at its own policies and the
/// turnaround times at `BASELINE`; and both reports have a row for each of them.
#[test]
fn records_and_reports_cover_every_platform() {
    let (mut commits, mut baseline) = (BTreeSet::new(), BTreeSet::new());
    let grid = grid();
    for r in &grid {
        check_sweep(r, "native-cpu", &mut commits);
        assert_eq!(
            r.vector_size, r.vector_size_ran,
            "the record names the resolved size"
        );
        let positions = r.positions.as_ref().expect("the position in every round");
        assert_eq!(positions.len(), 5);
    }
    let vectorization = section("docs/perf/vectorization.md");
    for (kind, scalars) in kinds() {
        let tiles: Vec<Option<usize>> = if TILED.contains(&kind) {
            TILES.map(Some).to_vec()
        } else {
            vec![None]
        };
        for target in TARGETS {
            for &scalar in &scalars {
                for size in SIZES {
                    for &tile in &tiles {
                        times(&grid, target, kind, scalar, size, tile);
                    }
                }
            }
            // Every round of a process is one permutation of the entry's configurations.
            for (bytes, _) in BYTES {
                for seed in [1, 2] {
                    let entry: Vec<&SweepRecord> = grid
                        .iter()
                        .filter(|r| {
                            r.target == target
                                && r.family == kind
                                && r.scalar.bytes() == bytes
                                && r.seed == Some(seed)
                        })
                        .collect();
                    for round in 0..5 {
                        let at: BTreeSet<usize> = entry
                            .iter()
                            .map(|r| r.positions.as_ref().unwrap()[round])
                            .collect();
                        assert!(
                            at.into_iter().eq(0..entry.len()),
                            "{target} {kind:?} {bytes} seed {seed}: round {round}"
                        );
                    }
                }
            }
        }
    }

    for target in TARGETS {
        let of: Vec<&SweepRecord> = grid.iter().filter(|r| r.target == target).collect();
        let row = has_row(&vectorization, &["Platform", target], "vectorization.md");
        for level in &of[0].cores.levels {
            let level = format!("{} {}", level.physical, level.name);
            assert!(row.iter().any(|c| c.contains(&level)), "{target}: {level}");
        }
        // The noise: the larger over the smaller median of a configuration's two processes.
        let mut processes: BTreeMap<_, Vec<f64>> = BTreeMap::new();
        for r in &of {
            let run = (r.scalar.name(), r.nominal_n, r.vector_size, r.tile);
            let units = r.cube_dim == CubeDimMode::PerformanceCores;
            let key = (format!("{:?}", r.family), run, r.block_bytes, units);
            processes.entry(key).or_default().push(r.median_s);
        }
        let ratio = |t: &Vec<f64>| (t[0] / t[1]).max(t[1] / t[0]);
        let noise: Vec<f64> = processes.values().map(ratio).collect();
        let row = has_row(&vectorization, &["Noise", target], "vectorization.md");
        assert_eq!(row[2], noise.len().to_string(), "{target}: configurations");
        assert_eq!(row[3], format!("{:.2}", median(&noise)), "{target}: noise");
    }

    let cubecl = TARGETS
        .iter()
        .flat_map(|t| {
            records(
                &format!("m26-cpu-cubecl-vector-{t}.json"),
                SweepRecord::from_json,
            )
        })
        .collect::<Vec<_>>();
    for r in &cubecl {
        check_sweep(r, "cpu", &mut baseline);
    }
    for (kind, scalars) in kinds() {
        for target in TARGETS {
            for &scalar in &scalars {
                for size in SIZES {
                    let of = |r: &&SweepRecord| {
                        r.target == target
                            && r.family == kind
                            && r.scalar == scalar
                            && r.nominal_n == size
                    };
                    let name = format!("{kind:?}");
                    let exponent = if size == SIZES[0] { "10^6" } else { "10^7" };
                    let what = format!("CubeCL CPU {target} {name} {} {exponent}", scalar.name());
                    assert_eq!(cubecl.iter().filter(of).count(), 1, "{what}: one record");
                    let row = ["CubeCL", &name, scalar.name(), target, exponent];
                    has_row(&vectorization, &row, "docs/perf/vectorization.md");
                }
            }
        }
    }

    let high_order = section("docs/perf/high-order.md");
    let (native, reference) = (degree("degree-"), degree("cubecl-degree-"));
    native
        .iter()
        .for_each(|r| check_degree(r, "native-cpu", &mut commits));
    reference
        .iter()
        .for_each(|r| check_degree(r, "cpu", &mut baseline));
    let (native_f, reference_f) = (function("function-"), function("cubecl-function-"));
    native_f
        .iter()
        .for_each(|r| check_function(r, "native-cpu", &mut commits));
    reference_f
        .iter()
        .for_each(|r| check_function(r, "cpu", &mut baseline));
    // The native sweeps ran under the policy of this task, CubeCL CPU under those it had.
    let policy = table("tetraloma-device/vector-policy.toml");
    native.iter().for_each(|r| Ran::degree(r).under(&policy));
    native_f
        .iter()
        .for_each(|r| Ran::function(r).under(&policy));
    let policy = table("tetraloma-bench/history/vector-policy-m10c.toml");
    cubecl.iter().for_each(|r| Ran::sweep(r).under(&policy));
    reference.iter().for_each(|r| Ran::degree(r).under(&policy));
    reference_f
        .iter()
        .for_each(|r| Ran::function(r).under(&policy));
    for r in &native {
        let both = sumfact_cells(policy_family(&r.family)).contains(&r.cell.as_str());
        assert_eq!(r.interleaved, both, "{} {}: interleaved", r.family, r.cell);
        assert!(both || r.strategy == "loops", "{} {}", r.family, r.cell);
        assert_eq!(r.strategy_ran, r.strategy, "{} {}", r.family, r.cell);
    }
    for r in &native_f {
        assert_eq!(
            (r.strategy.as_str(), r.strategy_ran.as_str()),
            ("loops", "loops")
        );
    }
    let table = |name: &str| table(&format!("tetraloma-bench/history/{name}"));
    let degrees = table("degree-policy-m10c.toml");
    let of_degree = |r: &DegreeRecord| (r.family.clone(), r.strategy_ran.clone());
    for r in &reference {
        let entry = &degrees["Cpu"][policy_family(&r.family)][&r.cell];
        check_policy(entry, r.degree, r.scalar, &r.strategy, &of_degree(r));
    }
    let degrees = table("function-degree-policy-m15.toml");
    for r in &reference_f {
        let entry = &degrees["Cpu"][&r.family][&r.cell];
        let ran = (r.family.clone(), r.strategy_ran.clone());
        check_policy(entry, r.degree, r.scalar, &r.strategy, &ran);
    }

    for target in TARGETS {
        for (_, scalar) in BYTES {
            for cell in CELLS {
                let degrees: &[u32] = if cell == "Pyramid" {
                    &[1, 3]
                } else {
                    &[1, 4, 8]
                };
                for &p in degrees {
                    let p_name = p.to_string();
                    for family in [
                        "EVector",
                        "Points",
                        "Jacobian",
                        "Normals",
                        "FacetNormals",
                        "PullBack",
                    ] {
                        if family == "Normals" && !CELLS[..3].contains(&cell) {
                            continue;
                        }
                        for (part, iterations) in parts(family) {
                            for (data, backend) in [(&native, "native"), (&reference, "CubeCL")] {
                                assert!(
                                    data.iter().any(|r| {
                                        r.target == target
                                            && r.family == part
                                            && r.iterations == iterations
                                            && r.cell == cell
                                            && r.degree == p
                                            && r.scalar == scalar
                                    }),
                                    "{backend} {target} {part} {cell} p={p}: not measured"
                                );
                            }
                        }
                        let row = ["CubeCL", family, cell, &p_name, scalar.name(), target];
                        has_row(&high_order, &row, "docs/perf/high-order.md");
                    }
                    for kind in FUNCTION_KINDS {
                        let family = format!("{kind:?}");
                        let p = match (kind, p) {
                            (KernelKind::DofTransform, 1) => 2,
                            _ => p,
                        };
                        if kind == KernelKind::DofTransform && cell != "Tetrahedron" {
                            continue;
                        }
                        for (data, backend) in [(&native_f, "native"), (&reference_f, "CubeCL")] {
                            let n = data
                                .iter()
                                .filter(|r| {
                                    r.target == target
                                        && r.family == family
                                        && r.cell == cell
                                        && r.degree == p
                                        && r.scalar == scalar
                                })
                                .count();
                            assert_eq!(n, 1, "{backend} {target} {family} {cell} p={p}");
                        }
                        let p = p.to_string();
                        let row = ["CubeCL", &family, cell, &p, scalar.name(), target];
                        has_row(&high_order, &row, "docs/perf/high-order.md");
                    }
                }
            }
        }
    }

    // Turnaround: the first result of a new process, and scripts/test-cpu.sh, on the Mac.
    let turnaround: Value =
        serde_json::from_str(&read("docs/perf/data/m26-cpu-turnaround-m3max.json")).unwrap();
    for what in ["first-result", "test-suite"] {
        for backend in ["native-cpu", "cpu"] {
            let of: Vec<&Value> = turnaround
                .as_array()
                .expect("an array")
                .iter()
                .filter(|r| r["what"] == what && r["backend"] == backend)
                .collect();
            assert_eq!(of.len(), 1, "turnaround {what} {backend}: one record");
            let times = of[0]["times_s"].as_array().expect("times_s");
            assert!(times.iter().all(|t| t.as_f64().is_some_and(|t| t > 0.0)) && !times.is_empty());
            baseline.insert(of[0]["commit"].as_str().expect("a commit").to_owned());
            has_row(
                &high_order,
                &["Turnaround", what, backend],
                "docs/perf/high-order.md",
            );
        }
    }
    assert_eq!(
        commits.len(),
        1,
        "all native records come from one commit: {commits:?}"
    );
    assert!(
        baseline.iter().eq([BASELINE]),
        "CubeCL CPU and the turnaround come from {BASELINE}: {baseline:?}"
    );
}

/// A3: `[Cpu]` of the three policy files is what the rules of section 8 give on the records,
/// `Interpolate` stays `[[1, "loops"]]`, `[Gpu]` is unchanged as text, and the reports show the
/// ratio of every choice on every platform.
#[test]
fn cpu_policies_follow_the_records_and_gpu_sections_are_unchanged() {
    for (live, old) in [
        (
            "tetraloma-device/vector-policy.toml",
            "vector-policy-m10c.toml",
        ),
        (
            "tetraloma-geometry/degree-policy.toml",
            "degree-policy-m10c.toml",
        ),
        (
            "tetraloma-function/degree-policy.toml",
            "function-degree-policy-m15.toml",
        ),
    ] {
        let gpu = |text: String| -> String {
            let at = text
                .find("\n[Gpu")
                .unwrap_or_else(|| panic!("{live}: no [Gpu]"));
            assert!(!text[at..].contains("\n[Cpu"), "{live}: [Cpu] after [Gpu]");
            text[at..].to_owned()
        };
        let old = read(&format!("tetraloma-bench/history/{old}"));
        assert_eq!(gpu(read(live)), gpu(old), "{live}: [Gpu] changed");
    }

    let grid = grid();
    let history = table("tetraloma-bench/history/vector-policy-pre-m10.toml");
    let policy = table("tetraloma-device/vector-policy.toml");
    let cpu = &policy["Cpu"];
    let names: BTreeSet<String> = kinds().iter().map(|(k, _)| format!("{k:?}")).collect();
    for part in ["vector_size", "cpu_block", "cpu_units"] {
        let of: BTreeSet<String> = cpu[part].as_table().unwrap().keys().cloned().collect();
        assert_eq!(of, names, "[Cpu.{part}]: the 18 kinds");
    }
    let rows = section("docs/perf/vectorization.md");
    for (bytes, scalar) in BYTES {
        let b = bytes.to_string();
        let (tile, fallback, mut tiled) = tile_rule(&grid, &history, bytes, scalar);
        let row = has_row(&rows, &["Tile", &b, &tile.to_string()], "vectorization.md");
        let mark = row.last().unwrap();
        assert!(mark.starts_with("yes"), "tile {b}: {mark}");
        assert_eq!(mark.contains("worst case"), fallback, "tile {b}: {mark}");
        assert_eq!(
            cpu["quad_tile"][&b].as_integer(),
            Some(tile as i64),
            "quad_tile {b}"
        );
        for (kind, scalars) in kinds() {
            let name = format!("{kind:?}");
            let got: Key = (
                cpu["vector_size"][&name][&b].as_integer().unwrap() as usize,
                TILED.contains(&kind).then_some(tile),
                cpu["cpu_block"][&name][&b].as_integer().unwrap() as usize * 4096,
                cpu["cpu_units"][&name][&b].as_str() == Some("performance"),
            );
            let of = members(&scalars, bytes);
            if of.is_empty() {
                assert_eq!(
                    (got.0, got.3),
                    (1, false),
                    "{name} {b}: no type of this size"
                );
                continue;
            }
            let want = tiled.remove(&name).unwrap_or_else(|| {
                rule(
                    &cells(&grid, kind, &of, None),
                    2,
                    baseline(&history, kind, bytes, None),
                )
            });
            assert_eq!(got, want.key, "[Cpu] {name} {b}");
            for (i, target) in TARGETS.into_iter().enumerate() {
                let n = want.r.len() / TARGETS.len();
                let r = want.r[i * n..][..n].iter().copied().fold(0.0, f64::max);
                let row = has_row(&rows, &["Choice", &name, &b, target], "vectorization.md");
                let shown: f64 = row[6].parse().expect("a ratio");
                assert!((shown - r).abs() <= 0.005, "{name} {b} {target}: r = {r}");
                assert_eq!(
                    shown > 1.25,
                    r > 1.25 * (1.0 + 1e-12),
                    "{name} {b} {target}"
                );
                if want.fallback {
                    assert!(
                        row.last().unwrap().contains("worst case"),
                        "{name} {b}: unmarked"
                    );
                }
            }
        }
    }

    let data = degree("degree-");
    let policy = table("tetraloma-geometry/degree-policy.toml");
    let rows = section("docs/perf/high-order.md");
    let families = [
        "EVector",
        "Points",
        "Jacobian",
        "Normals",
        "FacetNormals",
        "PullBack",
    ];
    for family in families {
        for cell in CELLS {
            if family == "Normals" && !CELLS[..3].contains(&cell) {
                continue;
            }
            for (bytes, scalar) in BYTES {
                let mut want: Vec<(i64, &str)> = vec![(1, "loops")];
                if sumfact_cells(family).contains(&cell) {
                    want.clear();
                    for p in 1..=8u32 {
                        let cells: Vec<BTreeMap<&str, f64>> = TARGETS
                            .iter()
                            .map(|t| {
                                ["loops", "sumfact"]
                                    .map(|s| {
                                        (s, degree_time(&data, t, family, (cell, p, scalar), s))
                                    })
                                    .into()
                            })
                            .collect();
                        let choice = rule(&cells, 1, "loops");
                        let pick = choice.key;
                        if want.last().is_none_or(|l| l.1 != pick) {
                            want.push((i64::from(p), pick));
                        }
                        let p = p.to_string();
                        let start = ["Strategy", family, cell, scalar.name(), &p];
                        let row = has_row(&rows, &start, "high-order.md");
                        assert_eq!(row[5], pick, "high-order.md {start:?}");
                        for (r, cell) in choice.r.iter().zip(&row[6..9]) {
                            let cell: f64 = cell.parse().expect("a ratio");
                            assert!((r - cell).abs() <= 0.005, "high-order.md {start:?}: {r}");
                        }
                        let marked = row.last().unwrap().contains("worst case");
                        assert_eq!(marked, choice.fallback, "high-order.md {start:?}");
                    }
                }
                let got = ranges(&policy["Cpu"][family][cell][&bytes.to_string()]);
                let want: Vec<(i64, String)> =
                    want.into_iter().map(|(p, s)| (p, s.to_owned())).collect();
                assert_eq!(got, want, "[Cpu.{family}] {cell} {bytes}");
            }
        }
    }

    // Every function family has one native strategy.
    let policy = table("tetraloma-function/degree-policy.toml");
    let cpu = policy["Cpu"].as_table().unwrap();
    let names = FUNCTION_KINDS.map(|k| format!("{k:?}"));
    let mut want: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    want.insert("Interpolate");
    assert!(cpu.keys().map(String::as_str).eq(want), "[Cpu]: families");
    for (family, cells) in cpu {
        let cells = cells.as_table().unwrap();
        let mut want: BTreeSet<&str> = CELLS.into();
        if family == "DofTransform" {
            want = ["Tetrahedron"].into();
        }
        let got: BTreeSet<&str> = cells.keys().map(String::as_str).collect();
        assert_eq!(got, want, "[Cpu.{family}]: cells");
        for (cell, sizes) in cells {
            let sizes = sizes.as_table().unwrap();
            assert!(sizes.keys().eq(["4", "8"]), "[Cpu.{family}] {cell}: sizes");
            for (bytes, r) in sizes {
                let one = vec![(1, "loops".to_owned())];
                assert_eq!(ranges(r), one, "[Cpu.{family}] {cell} {bytes}");
            }
        }
    }
}

fn ranges(v: &toml::Value) -> Vec<(i64, String)> {
    let pair = |p: &toml::Value| {
        (
            p[0].as_integer().expect("a degree"),
            p[1].as_str().expect("a strategy").to_owned(),
        )
    };
    v.as_array().expect("ranges").iter().map(pair).collect()
}
