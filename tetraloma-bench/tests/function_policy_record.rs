//! M15 A14 acceptance test (docs/plans/M15.md; docs/design.md, section 23 row 7 & section 29;
//! ADR-0058, ADR-0065, ADR-0087): independently verifies `history/function-degree-policy-m15.toml`
//! against the committed `docs/perf/data/m15-function-*.json` records and `docs/perf/high-order.md`
//! without calling `tetraloma-bench`'s decision code.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde_json::Value;
use tetraloma_bench::record::{STRATEGIES, Scalar};
use tetraloma_device::DeviceClass;

const CELLS: [&str; 7] = [
    "Interval",
    "Triangle",
    "Quadrilateral",
    "Tetrahedron",
    "Hexahedron",
    "Prism",
    "Pyramid",
];
const ALL_FAMILIES: [&str; 6] = [
    "FunctionGather",
    "DofTransform",
    "FunctionEval",
    "FunctionEvalComplex",
    "FunctionAccumulate",
    "Interpolate",
];
const M15_FAMILIES: [&str; 5] = [
    "FunctionGather",
    "DofTransform",
    "FunctionEval",
    "FunctionEvalComplex",
    "FunctionAccumulate",
];
const SCALARS: [(Scalar, usize); 2] = [(Scalar::F32, 4), (Scalar::F64, 8)];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn read(rel: &str) -> String {
    let p = root().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

struct FunctionRecord {
    backend: String,
    device_class: DeviceClass,
    target: String,
    family: String,
    cell: String,
    degree: u32,
    scalar: Scalar,
    strategy: String,
    strategy_ran: String,
    nominal_points: usize,
    cells: usize,
    points_per_cell: usize,
    status: String,
    launch_only: bool,
    interleaved: bool,
    times_s: Vec<f64>,
    median_s: f64,
    compile_s: f64,
    check_error: Option<f64>,
    check_tolerance: Option<f64>,
    kernel_cache: String,
    profile: String,
    threads: u32,
    load_width: Option<u32>,
    fallback_reason: Option<String>,
    node_load: Option<(String, String)>,
}

fn median_f64(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty(), "cannot take median of empty samples");
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn format_ns(t: f64) -> String {
    let v = t * 1e9;
    if v >= 100.0 {
        format!("{v:.0}")
    } else if v >= 10.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

impl FunctionRecord {
    fn from_json(v: &Value) -> Self {
        let obj = v.as_object().expect("record is a JSON object");
        let str_f = |k: &str| {
            obj.get(k)
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("missing string {k}"))
                .to_owned()
        };
        let u64_f = |k: &str| {
            obj.get(k)
                .and_then(Value::as_u64)
                .unwrap_or_else(|| panic!("missing integer {k}"))
        };
        let f64_f = |k: &str| {
            obj.get(k)
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("missing float {k}"))
        };
        let family = str_f("family");
        assert!(
            M15_FAMILIES.contains(&family.as_str()),
            "unexpected M15 family {family}"
        );
        let cell = str_f("cell");
        assert!(CELLS.contains(&cell.as_str()), "unexpected cell {cell}");
        let scalar = match str_f("scalar").as_str() {
            "f32" => Scalar::F32,
            "f64" => Scalar::F64,
            other => panic!("unexpected scalar {other}"),
        };
        let device_class = match str_f("device_class").as_str() {
            "Cpu" => DeviceClass::Cpu,
            "Gpu" => DeviceClass::Gpu,
            other => panic!("unexpected device_class {other}"),
        };
        let strategy = str_f("strategy");
        let strategy_ran = str_f("strategy_ran");
        assert!(
            STRATEGIES.contains(&strategy.as_str()),
            "unknown strategy {strategy}"
        );
        assert!(
            STRATEGIES.contains(&strategy_ran.as_str()),
            "unknown strategy_ran {strategy_ran}"
        );
        let threads = obj
            .get("cores")
            .and_then(|c| c.get("threads"))
            .and_then(Value::as_u64)
            .expect("missing cores.threads") as u32;
        let node_load = obj.get("node_load").and_then(Value::as_object).map(|nl| {
            (
                nl.get("before")
                    .and_then(Value::as_str)
                    .expect("node_load.before")
                    .to_owned(),
                nl.get("after")
                    .and_then(Value::as_str)
                    .expect("node_load.after")
                    .to_owned(),
            )
        });
        let times_s: Vec<f64> = obj
            .get("times_s")
            .and_then(Value::as_array)
            .expect("times_s array")
            .iter()
            .map(|x| x.as_f64().expect("times_s element is f64"))
            .collect();
        let check_error = obj.get("check_error").and_then(Value::as_f64);
        let check_tolerance = obj.get("check_tolerance").and_then(Value::as_f64);
        Self {
            backend: str_f("backend"),
            device_class,
            target: str_f("target"),
            family,
            cell,
            degree: u64_f("degree") as u32,
            scalar,
            strategy,
            strategy_ran,
            nominal_points: u64_f("nominal_points") as usize,
            cells: u64_f("cells") as usize,
            points_per_cell: u64_f("points_per_cell") as usize,
            status: str_f("status"),
            launch_only: obj
                .get("launch_only")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            interleaved: obj
                .get("interleaved")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            times_s,
            median_s: f64_f("median_s"),
            compile_s: f64_f("compile_s"),
            check_error,
            check_tolerance,
            kernel_cache: str_f("kernel_cache"),
            profile: str_f("profile"),
            threads,
            load_width: obj
                .get("load_width")
                .and_then(Value::as_u64)
                .map(|w| w as u32),
            fallback_reason: obj
                .get("fallback_reason")
                .and_then(Value::as_str)
                .map(str::to_owned),
            node_load,
        }
    }

    /// Time per quadrature point derived independently from raw `times_s` samples (not stored `median_s`).
    fn time_per_point(&self) -> f64 {
        median_f64(&self.times_s) / (self.cells * self.points_per_cell) as f64
    }
}

fn load_m15_records() -> Vec<FunctionRecord> {
    let dir = root().join("docs/perf/data");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("m15-function-") && n.ends_with(".json"))
        .collect();
    names.sort();
    assert!(
        !names.is_empty(),
        "no m15 function data (m15-function-*.json) under docs/perf/data/"
    );
    let mut out = Vec::new();
    for name in names {
        let text = std::fs::read_to_string(dir.join(&name)).expect("read record file");
        let arr: Vec<Value> = serde_json::from_str(&text).expect("parse JSON array");
        out.extend(arr.iter().map(FunctionRecord::from_json));
    }
    out
}

type PolicyMap = BTreeMap<(String, String, String, usize), Vec<(u32, String)>>;

fn parse_policy() -> PolicyMap {
    let text = read("tetraloma-bench/history/function-degree-policy-m15.toml");
    // M26 re-derived the live `[Cpu]` (ADR-0106); the live `[Gpu]` is the archive's.
    let gpu = &text[text.find("\n[Gpu").expect("[Gpu]")..];
    assert!(
        read("tetraloma-function/degree-policy.toml").ends_with(gpu),
        "the live [Gpu] differs"
    );
    let table: toml::Table = text.parse().expect("the policy parses");
    let keys = |t: &toml::Table| t.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(keys(&table), BTreeSet::from(["Cpu".into(), "Gpu".into()]));
    let want_fams: BTreeSet<String> = ALL_FAMILIES.iter().map(|s| (*s).to_owned()).collect();
    let mut out = BTreeMap::new();
    for class in ["Cpu", "Gpu"] {
        let fams = table[class].as_table().unwrap();
        assert_eq!(keys(fams), want_fams, "[{class}] families");
        for &fam in &ALL_FAMILIES {
            let cells = fams[fam].as_table().unwrap();
            let want_cells: BTreeSet<String> = if fam == "DofTransform" {
                BTreeSet::from(["Tetrahedron".into()])
            } else {
                CELLS.iter().map(|s| (*s).to_owned()).collect()
            };
            assert_eq!(keys(cells), want_cells, "[{class}.{fam}] cells");
            for cell in &want_cells {
                let sizes = cells[cell].as_table().unwrap();
                assert_eq!(
                    keys(sizes),
                    BTreeSet::from(["4".into(), "8".into()]),
                    "[{class}.{fam}] {cell}"
                );
                for &(_, bytes) in &SCALARS {
                    let at = format!("{class}.{fam}.{cell}.{bytes}");
                    let ranges: Vec<(u32, String)> = sizes[&bytes.to_string()]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|r| {
                            let a = r.as_array().unwrap();
                            assert_eq!(a.len(), 2, "{at}");
                            let p = a[0].as_integer().unwrap() as u32;
                            let s = a[1].as_str().unwrap().to_owned();
                            assert!(STRATEGIES.contains(&s.as_str()), "{at}: {s}");
                            (p, s)
                        })
                        .collect();
                    assert_eq!(ranges.first().map(|r| r.0), Some(1), "{at}: start at 1");
                    for w in ranges.windows(2) {
                        assert!(w[0].0 < w[1].0 && w[0].1 != w[1].1, "{at}: {ranges:?}");
                    }
                    assert_ne!(
                        ranges.last().map(|r| r.1.as_str()),
                        Some("direct"),
                        "{at}: direct tail"
                    );
                    out.insert((class.into(), fam.into(), cell.clone(), bytes), ranges);
                }
            }
        }
    }
    out
}

fn geomean(v: &[f64]) -> f64 {
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
}

struct GenericPick {
    choice: &'static str,
    base: &'static str,
    admitted_len: usize,
    waived: bool,
    fallback: bool,
    geomean_r: f64,
    worst_r: f64,
}

/// Independent M10c generic rule (ADR-0058, ADR-0065) over selectable candidates in simplicity order.
fn generic_pick(
    cand: &[&'static str],
    m_n: usize,
    k_n: usize,
    t: impl Fn(usize, usize, &str) -> f64,
) -> GenericPick {
    let base = ["direct", "loops"]
        .into_iter()
        .find(|b| cand.contains(b))
        .expect("baseline");
    let r = |s: &str| -> Vec<f64> {
        let mut out = Vec::with_capacity(m_n * k_n);
        for m in 0..m_n {
            for k in 0..k_n {
                let best = cand
                    .iter()
                    .map(|&c| t(m, k, c))
                    .fold(f64::INFINITY, f64::min);
                out.push(t(m, k, s) / best);
            }
        }
        out
    };
    let admitted: Vec<&str> = cand
        .iter()
        .copied()
        .filter(|&s| {
            s == base
                || (0..k_n).all(|k| {
                    let ratios: Vec<f64> = (0..m_n).map(|m| t(m, k, s) / t(m, k, base)).collect();
                    geomean(&ratios) <= 1.0 / 1.10 * (1.0 + 1e-12)
                })
        })
        .collect();
    let worst = |s: &str| r(s).into_iter().fold(0.0, f64::max);
    let within = |s: &&str| worst(s) <= 1.25 * (1.0 + 1e-12);
    let mut kept: Vec<&str> = admitted.iter().copied().filter(within).collect();
    let mut waived = false;
    if kept.is_empty() {
        kept = cand.iter().copied().filter(within).collect();
        waived = !kept.is_empty();
    }
    let rank = |s: &str| STRATEGIES.iter().position(|&x| x == s).unwrap();
    let g = |s: &str| geomean(&r(s));
    if kept.is_empty() {
        let s = admitted
            .iter()
            .copied()
            .min_by(|&a, &b| worst(a).total_cmp(&worst(b)).then(rank(a).cmp(&rank(b))))
            .unwrap();
        return GenericPick {
            choice: s,
            base,
            admitted_len: admitted.len(),
            waived: false,
            fallback: true,
            geomean_r: g(s),
            worst_r: worst(s),
        };
    }
    let best = kept.iter().map(|&s| g(s)).fold(f64::INFINITY, f64::min);
    let s = kept
        .iter()
        .copied()
        .filter(|&s| g(s) <= 1.03 * best * (1.0 + 1e-12))
        .min_by_key(|&s| rank(s))
        .unwrap();
    GenericPick {
        choice: s,
        base,
        admitted_len: admitted.len(),
        waived,
        fallback: false,
        geomean_r: g(s),
        worst_r: worst(s),
    }
}

fn parse_records_list(section: &str) -> BTreeMap<(String, String), usize> {
    let start = section
        .find("Records:")
        .expect("missing Records: heading in M15 generated section");
    let end = section
        .find("### Function degree policy")
        .expect("missing ### Function degree policy after Records:");
    assert!(start < end, "Records: appears after Function degree policy");
    let body = &section[start + "Records:".len()..end];
    let mut parsed = BTreeMap::new();
    for line in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let rest = line
            .strip_prefix("- ")
            .unwrap_or_else(|| panic!("unexpected line in Records list: {line}"));
        let (head, tail) = rest
            .split_once(':')
            .unwrap_or_else(|| panic!("missing ':' in Records bullet: {line}"));
        let mut words = head.split_whitespace();
        let target = words
            .next()
            .unwrap_or_else(|| panic!("missing target in Records bullet: {line}"))
            .to_owned();
        let backend = words
            .next()
            .unwrap_or_else(|| panic!("missing backend in Records bullet: {line}"))
            .to_owned();
        assert!(
            words.next().is_none(),
            "extra tokens before ':' in Records bullet: {line}"
        );
        let parens_start = tail
            .rfind('(')
            .unwrap_or_else(|| panic!("missing '(' in Records bullet: {line}"));
        let parens_end = tail
            .rfind(')')
            .unwrap_or_else(|| panic!("missing ')' in Records bullet: {line}"));
        assert!(parens_start < parens_end, "malformed parens in {line}");
        let meta = &tail[parens_start + 1..parens_end];
        let count = meta
            .split(';')
            .map(str::trim)
            .find_map(|part| part.strip_suffix(" records"))
            .unwrap_or_else(|| panic!("missing '<n> records' in Records bullet: {line}"))
            .parse::<usize>()
            .unwrap_or_else(|e| panic!("invalid record count in {line}: {e}"));
        assert!(
            parsed
                .insert((target.clone(), backend.clone()), count)
                .is_none(),
            "duplicate Records bullet for ({target}, {backend})"
        );
    }
    parsed
}

/// Deterministic degree-range mapping from measured `(degree, strategy)` picks (ADR-0087).
fn ranges_from_picks(cell: &str, picks: &[(u32, &str)]) -> Vec<(u32, String)> {
    let mut raw: Vec<(u32, String)> = vec![(1, picks[0].1.to_owned())];
    for w in picks.windows(2) {
        let start = if w[0].0 == 4 && w[0].1 == "direct" && w[1].0 == 8 {
            5
        } else {
            w[1].0
        };
        raw.push((start, w[1].1.to_owned()));
    }
    if cell == "Pyramid" && raw.last().map(|r| r.1.as_str()) == Some("direct") {
        raw.push((4, "loops".to_owned()));
    }
    let mut out: Vec<(u32, String)> = Vec::new();
    for (p, s) in raw {
        if out.last().is_none_or(|prev| prev.1 != s) {
            out.push((p, s));
        }
    }
    out
}

fn m15_candidates(class: &str, fam: &str, degree: u32) -> Vec<&'static str> {
    let mut c: Vec<&'static str> = match (class, fam) {
        (_, "FunctionAccumulate") => vec!["loops"],
        (_, "FunctionGather") => vec!["direct", "loops"],
        ("Cpu", "DofTransform" | "FunctionEval" | "FunctionEvalComplex") => vec!["direct", "loops"],
        ("Gpu", "DofTransform") => vec!["direct", "loops", "shared"],
        ("Gpu", "FunctionEval" | "FunctionEvalComplex") => {
            vec!["direct", "loops", "shared", "cooperative"]
        }
        _ => unreachable!(),
    };
    if degree > 4 {
        c.retain(|&s| s != "direct");
    }
    c
}

fn row_cells(line: &str) -> Option<Vec<&str>> {
    let line = line.trim();
    (line.starts_with('|') && line.ends_with('|'))
        .then(|| line[1..line.len() - 1].split('|').map(str::trim).collect())
}

fn is_separator_row(cells: &[&str]) -> bool {
    !cells.is_empty()
        && cells.iter().all(|c| {
            let s = c.trim_matches(':');
            !s.is_empty() && s.bytes().all(|b| b == b'-')
        })
}

struct M15Tables<'a> {
    policy: Vec<Vec<&'a str>>,
    choices: Vec<Vec<&'a str>>,
    choices_prose: &'a str,
    costs: Vec<Vec<&'a str>>,
}

fn parse_table_rows<'a>(
    heading: &str,
    body: &'a str,
    want_header: &[&str],
) -> (&'a str, Vec<Vec<&'a str>>) {
    let mut table_started = false;
    let mut table_ended = false;
    let mut header_byte = None;
    let mut rows: Vec<Vec<&'a str>> = Vec::new();
    let mut offset = 0usize;
    for raw in body.split_inclusive('\n') {
        let line = raw.trim();
        if !table_started {
            if line.contains('|') {
                let cells = row_cells(line).unwrap_or_else(|| {
                    panic!("{heading}: malformed table header line (missing outer pipes): {line}")
                });
                table_started = true;
                header_byte = Some(offset);
                rows.push(cells);
            }
        } else if line.is_empty() {
            table_ended = true;
        } else {
            assert!(
                !table_ended,
                "{heading}: unexpected trailing content after table: {line}"
            );
            let cells = row_cells(line).unwrap_or_else(|| {
                panic!("{heading}: malformed table row (missing outer pipes): {line}")
            });
            rows.push(cells);
        }
        offset += raw.len();
    }
    let prose = &body[..header_byte.unwrap_or_else(|| panic!("{heading}: missing table"))];
    assert!(rows.len() >= 2, "{heading}: missing table header/separator");
    assert_eq!(rows[0], want_header, "{heading}: unexpected header");
    assert_eq!(
        rows[1].len(),
        want_header.len(),
        "{heading}: separator column count mismatch"
    );
    assert!(is_separator_row(&rows[1]), "{heading}: missing separator");
    rows.drain(0..2);
    for row in &rows {
        assert_eq!(
            row.len(),
            want_header.len(),
            "{heading}: column count mismatch in {row:?}"
        );
    }
    (prose, rows)
}

/// Parses the Choices summary sentence (`<waived> waived choices (ADR-0065); <fallbacks> of <total>
/// choices need the fallback; <defaults> take the default \`loops\`; <missing> voted with missing
/// class platforms.`) strictly by anchored sentence boundary and integer parsing.
fn parse_choices_summary(prose: &str) -> (usize, usize, usize, usize, usize) {
    let prefix = "fallback cause. ";
    let start = prose
        .find(prefix)
        .unwrap_or_else(|| panic!("Choices summary missing `{prefix}` in: {prose}"));
    let rest = prose[start + prefix.len()..].trim();
    let (w_str, rest) = rest
        .split_once(" waived choices (ADR-0065); ")
        .unwrap_or_else(|| panic!("Choices summary missing waived count in: {rest}"));
    let (fb_str, rest) = rest
        .split_once(" of ")
        .unwrap_or_else(|| panic!("Choices summary missing fallback count in: {rest}"));
    let (tot_str, rest) = rest
        .split_once(" choices need the fallback; ")
        .unwrap_or_else(|| panic!("Choices summary missing total count in: {rest}"));
    let (def_str, rest) = rest
        .split_once(" take the default `loops`; ")
        .unwrap_or_else(|| panic!("Choices summary missing default count in: {rest}"));
    let miss_str = rest
        .strip_suffix(" voted with missing class platforms.")
        .unwrap_or_else(|| panic!("Choices summary missing trailing clause in: {rest}"));
    let parse_u = |s: &str, label: &str| {
        s.parse::<usize>()
            .unwrap_or_else(|e| panic!("Choices summary invalid {label} `{s}`: {e}"))
    };
    (
        parse_u(w_str, "waived"),
        parse_u(fb_str, "fallbacks"),
        parse_u(tot_str, "total"),
        parse_u(def_str, "defaults"),
        parse_u(miss_str, "missing"),
    )
}

fn parse_m15_tables(section: &str) -> M15Tables<'_> {
    let extract = |heading: &str, next_heading: Option<&str>, want_header: &[&str]| {
        let start = section
            .find(heading)
            .unwrap_or_else(|| panic!("missing heading {heading} in M15 generated section"));
        let rest = &section[start + heading.len()..];
        let body = match next_heading {
            Some(nh) => {
                let end = rest
                    .find(nh)
                    .unwrap_or_else(|| panic!("missing heading {nh} after {heading}"));
                &rest[..end]
            }
            None => rest,
        };
        parse_table_rows(heading, body, want_header)
    };
    let (_, policy) = extract(
        "### Function degree policy",
        Some("### Choices at measured degrees"),
        &[
            "Family", "Cell", "Class", "Type", "Degrees", "Strategy", "Note",
        ],
    );
    let (choices_prose, choices) = extract(
        "### Choices at measured degrees",
        Some("### Cost per candidate"),
        &[
            "class",
            "family",
            "cell",
            "bytes",
            "p",
            "target backend",
            "best",
            "choice",
            "r",
            "ns/pt",
            "first use s",
            "reason",
            "cause",
        ],
    );
    let (_, costs) = extract(
        "### Cost per candidate",
        None,
        &[
            "class",
            "family",
            "cell",
            "bytes",
            "p",
            "target backend",
            "direct",
            "loops",
            "shared",
            "cooperative",
            "choice",
        ],
    );
    M15Tables {
        policy,
        choices,
        choices_prose,
        costs,
    }
}

/// M15 A14 (ADR-0087): `history/function-degree-policy-m15.toml` holds the four sets across all six
/// families, matches the M10c generic rule + deterministic degree-range mapping on `m15-function-*.json`
/// (`p = 1, 4, 8`; pyramids `1, 3`; `DofTransform` `2, 4, 8`) with medians recomputed independently
/// from the 5 raw `times_s` samples, keeps `Interpolate` at `[[1, "loops"]]`, and verifies all
/// structured columns of `docs/perf/high-order.md`'s M15 generated tables.
#[test]
fn function_degree_policy_matches_generic_rule() {
    let records = load_m15_records();
    let policy = parse_policy();
    let mut seen_keys = BTreeSet::new();
    let mut counts_by_platform: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for r in &records {
        let key = (
            r.target.as_str(),
            r.backend.as_str(),
            r.family.as_str(),
            r.cell.as_str(),
            r.degree,
            r.scalar,
            r.nominal_points,
            r.strategy.as_str(),
            r.launch_only,
        );
        assert!(
            seen_keys.insert(key),
            "duplicate M15 benchmark record for {key:?}"
        );
        *counts_by_platform
            .entry((r.target.as_str(), r.backend.as_str()))
            .or_insert(0) += 1;
        assert_eq!(
            r.profile, "release",
            "{} {}: release only",
            r.target, r.family
        );
        let want_class = if r.backend == "cpu" {
            DeviceClass::Cpu
        } else {
            DeviceClass::Gpu
        };
        assert_eq!(
            r.device_class, want_class,
            "{} {}: device class",
            r.target, r.family
        );
        assert!(
            r.load_width.is_some(),
            "{} {}: missing load_width",
            r.target,
            r.family
        );
        assert_ne!(
            r.target, "a4000",
            "{} {}: A4000 does not vote (ADR-0037)",
            r.target, r.family
        );
        assert!(
            r.compile_s.is_finite() && r.compile_s >= 0.0,
            "{} {}: invalid compile_s {}",
            r.target,
            r.family,
            r.compile_s
        );
        if r.target.starts_with("myriad-") {
            assert!(
                r.fallback_reason.as_deref().is_some_and(|s| !s.is_empty()),
                "Myriad fallback_reason"
            );
        }
        if r.status == "ok" {
            assert!(
                r.strategy_ran == r.strategy || r.strategy_ran == "loops",
                "{} {} {} p={} {} {}: invalid strategy_ran `{}` for requested `{}`",
                r.target,
                r.family,
                r.cell,
                r.degree,
                r.scalar.name(),
                r.strategy,
                r.strategy_ran,
                r.strategy
            );
            let err = r
                .check_error
                .unwrap_or_else(|| panic!("{} {}: missing check_error", r.target, r.family));
            let tol = r
                .check_tolerance
                .unwrap_or_else(|| panic!("{} {}: missing check_tolerance", r.target, r.family));
            assert!(
                err.is_finite() && tol.is_finite() && err >= 0.0 && tol >= 0.0 && err <= tol,
                "{} {} {} p={} {} {}: check_error {err:e} exceeds check_tolerance {tol:e}",
                r.target,
                r.family,
                r.cell,
                r.degree,
                r.scalar.name(),
                r.strategy
            );
        }
        if r.status == "ok" && !r.launch_only {
            assert_eq!(
                r.times_s.len(),
                5,
                "{} {}: 5 timed runs",
                r.target,
                r.family
            );
            assert!(
                r.times_s.iter().all(|&t| t.is_finite() && t > 0.0),
                "{} {}: non-finite or non-positive times_s {:?}",
                r.target,
                r.family,
                r.times_s
            );
            assert!(
                r.cells > 0 && r.points_per_cell > 0,
                "{} {}: invalid cells/points_per_cell",
                r.target,
                r.family
            );
            let computed_median = median_f64(&r.times_s);
            assert!(
                r.median_s.is_finite()
                    && (r.median_s - computed_median).abs() <= 1e-12 * computed_median.max(1e-30),
                "{} {} {} p={} {} {}: stored median_s {} disagrees with raw times_s median {}",
                r.target,
                r.family,
                r.cell,
                r.degree,
                r.scalar.name(),
                r.strategy,
                r.median_s,
                computed_median
            );
            if r.backend == "cpu" {
                assert!(
                    r.interleaved,
                    "{} {}: CPU runs must be interleaved (ADR-0055)",
                    r.target, r.family
                );
            }
            if r.target == "locust" {
                let (before, after) = r.node_load.as_ref().expect("Locust node_load");
                assert!(
                    before == "idle" && after == "idle",
                    "Locust busy: ({before}, {after})"
                );
                if r.backend == "cuda" {
                    assert_eq!(r.kernel_cache, "disabled", "CUDA_CACHE_DISABLE=1 required");
                }
            }
            if r.target == "kathleen" {
                assert_eq!(r.threads, 20, "Kathleen one socket");
            }
        }
    }
    for class in ["Cpu", "Gpu"] {
        for cell in CELLS {
            for (_, bytes) in SCALARS {
                assert_eq!(
                    policy[&(class.into(), "Interpolate".into(), cell.into(), bytes)],
                    vec![(1, "loops".into())],
                    "Interpolate must stay default loops in M15"
                );
            }
        }
    }
    let has = |t: &str, b: &str| records.iter().any(|r| r.target == t && r.backend == b);
    let avx = if has("kathleen", "cpu") {
        "kathleen"
    } else {
        "myriad-cpu"
    };
    let cuda = if has("locust", "cuda") {
        "locust"
    } else if has("myriad-a100", "cuda") {
        "myriad-a100"
    } else {
        "myriad-v100"
    };
    let report = read("docs/perf/high-order.md");
    let b_idx = report
        .find("<!-- BEGIN M15 GENERATED")
        .expect("missing BEGIN M15 GENERATED in high-order.md");
    let e_idx = report
        .find("<!-- END M15 GENERATED -->")
        .expect("missing END M15 GENERATED in high-order.md");
    let section = &report[b_idx..e_idx];
    let parsed_records = parse_records_list(section);
    let expected_records: BTreeMap<(String, String), usize> = counts_by_platform
        .iter()
        .map(|(&(t, b), &c)| ((t.to_owned(), b.to_owned()), c))
        .collect();
    assert_eq!(
        parsed_records, expected_records,
        "high-order.md Records list does not match exact per-platform record counts"
    );
    type PolicyRowKey = (String, String, String, String, String);
    type MeasuredRowKey = (String, String, String, String, String, String);

    let tables = parse_m15_tables(section);
    let mut policy_by_key: BTreeMap<PolicyRowKey, (&str, &str)> = BTreeMap::new();
    for row in &tables.policy {
        let key = (
            row[0].to_owned(),
            row[1].to_owned(),
            row[2].to_owned(),
            row[3].to_owned(),
            row[4].to_owned(),
        );
        assert!(
            policy_by_key
                .insert(key.clone(), (row[5], row[6]))
                .is_none(),
            "duplicate policy table row {key:?}"
        );
    }
    let mut choices_by_key: BTreeMap<MeasuredRowKey, &[&str]> = BTreeMap::new();
    for row in &tables.choices {
        let key = (
            row[0].to_owned(),
            row[1].to_owned(),
            row[2].to_owned(),
            row[3].to_owned(),
            row[4].to_owned(),
            row[5].to_owned(),
        );
        assert!(
            choices_by_key.insert(key.clone(), row.as_slice()).is_none(),
            "duplicate choices table row {key:?}"
        );
    }
    let mut costs_by_key: BTreeMap<MeasuredRowKey, &[&str]> = BTreeMap::new();
    for row in &tables.costs {
        let key = (
            row[0].to_owned(),
            row[1].to_owned(),
            row[2].to_owned(),
            row[3].to_owned(),
            row[4].to_owned(),
            row[5].to_owned(),
        );
        assert!(
            costs_by_key.insert(key.clone(), row.as_slice()).is_none(),
            "duplicate costs table row {key:?}"
        );
    }

    let mut expected_policy_count = 0usize;
    let mut expected_choice_count = 0usize;
    let mut expected_cost_count = 0usize;
    let mut total_picks = 0usize;
    let mut total_waived = 0usize;
    let mut total_fallbacks = 0usize;

    // Verify Interpolate rows in Table 1 (`### Function degree policy`).
    for cell in CELLS {
        for class in ["Cpu", "Gpu"] {
            for (scalar, _) in SCALARS {
                let key = (
                    "Interpolate".to_owned(),
                    cell.to_owned(),
                    class.to_owned(),
                    scalar.name().to_owned(),
                    "1–".to_owned(),
                );
                let &(strat, note) = policy_by_key
                    .get(&key)
                    .unwrap_or_else(|| panic!("high-order.md missing policy row {key:?}"));
                assert_eq!(strat, "loops", "Interpolate strategy in {key:?}");
                assert_eq!(note, "default until M16", "Interpolate note in {key:?}");
                expected_policy_count += 1;
            }
        }
    }

    for class in ["Cpu", "Gpu"] {
        let sizes: &[usize] = if class == "Gpu" {
            &[1_000_000, 10_000_000]
        } else {
            &[1_000_000]
        };
        for (scalar, bytes) in SCALARS {
            let devs: Vec<(&str, &str)> = if class == "Cpu" {
                vec![("macmini", "cpu"), ("locust", "cpu"), (avx, "cpu")]
            } else if scalar == Scalar::F32 {
                vec![("macmini", "metal"), (cuda, "cuda")]
            } else {
                vec![(cuda, "cuda")]
            };
            for fam in M15_FAMILIES {
                let cells: &[&str] = if fam == "DofTransform" {
                    &["Tetrahedron"]
                } else {
                    &CELLS
                };
                for &cell in cells {
                    let degs: &[u32] = if fam == "DofTransform" {
                        &[2, 4, 8]
                    } else if cell == "Pyramid" {
                        &[1, 3]
                    } else {
                        &[1, 4, 8]
                    };
                    let mut picks = Vec::new();
                    for &p in degs {
                        let all_cands = m15_candidates(class, fam, p);
                        for &s in &all_cands {
                            for &d in &devs {
                                for &n in sizes {
                                    let count = records
                                        .iter()
                                        .filter(|r| {
                                            r.target == d.0
                                                && r.backend == d.1
                                                && r.family == fam
                                                && r.cell == cell
                                                && r.degree == p
                                                && r.scalar == scalar
                                                && r.nominal_points == n
                                                && r.strategy == s
                                                && !r.launch_only
                                        })
                                        .count();
                                    assert_eq!(
                                        count,
                                        1,
                                        "expected exactly 1 record for {} {} {fam} {cell} p={p} {} {s} n={n}, found {count}",
                                        d.0,
                                        d.1,
                                        scalar.name()
                                    );
                                }
                            }
                        }
                        let time = |d: (&str, &str), n: usize, s: &str| -> Option<f64> {
                            let ok: Vec<&FunctionRecord> = records
                                .iter()
                                .filter(|r| {
                                    r.target == d.0
                                        && r.backend == d.1
                                        && r.family == fam
                                        && r.cell == cell
                                        && r.degree == p
                                        && r.scalar == scalar
                                        && r.nominal_points == n
                                        && r.strategy == s
                                        && r.strategy_ran == s
                                        && r.status == "ok"
                                        && !r.launch_only
                                })
                                .collect();
                            assert!(
                                ok.len() <= 1,
                                "duplicate ok records for {} {} {fam} {cell} p={p} {} {s} n={n}",
                                d.0,
                                d.1,
                                scalar.name()
                            );
                            ok.first().map(|r| r.time_per_point())
                        };
                        let first_use_ok = |s: &str| {
                            records.iter().all(|r| {
                                !(devs.contains(&(r.target.as_str(), r.backend.as_str()))
                                    && r.family == fam
                                    && r.cell == cell
                                    && r.degree == p
                                    && r.scalar == scalar
                                    && r.strategy == s)
                                    || (r.status == "ok" && r.compile_s <= 30.0)
                            })
                        };
                        let cand: Vec<&'static str> = all_cands
                            .into_iter()
                            .filter(|&s| {
                                first_use_ok(s)
                                    && devs
                                        .iter()
                                        .all(|&d| sizes.iter().all(|&n| time(d, n, s).is_some()))
                            })
                            .collect();
                        assert!(
                            !cand.is_empty(),
                            "{class} {fam} {cell} p={p} {}: no selectable strategy",
                            scalar.name()
                        );
                        let pick = generic_pick(&cand, devs.len(), sizes.len(), |m, k, s| {
                            time(devs[m], sizes[k], s).unwrap()
                        });
                        let choice = pick.choice;
                        total_picks += 1;
                        if pick.waived {
                            total_waived += 1;
                        }
                        if pick.fallback {
                            total_fallbacks += 1;
                        }
                        let (b_str, p_str) = (bytes.to_string(), p.to_string());
                        // Independently derive per-platform `(name, best, r)` first so the
                        // fallback cause can be derived independently from raw measurements.
                        let plat_stats: Vec<(String, &'static str, f64)> = devs
                            .iter()
                            .map(|&d| {
                                let plat_ratio = |k: usize, s: &str| -> f64 {
                                    let best_t = cand
                                        .iter()
                                        .map(|&c| time(d, sizes[k], c).unwrap())
                                        .fold(f64::INFINITY, f64::min);
                                    time(d, sizes[k], s).unwrap() / best_t
                                };
                                let mut plat_best = cand[0];
                                let mut plat_best_g = geomean(
                                    &(0..sizes.len())
                                        .map(|k| plat_ratio(k, plat_best))
                                        .collect::<Vec<_>>(),
                                );
                                for &c in &cand[1..] {
                                    let g = geomean(
                                        &(0..sizes.len())
                                            .map(|k| plat_ratio(k, c))
                                            .collect::<Vec<_>>(),
                                    );
                                    if g < plat_best_g {
                                        plat_best = c;
                                        plat_best_g = g;
                                    }
                                }
                                let plat_r = (0..sizes.len())
                                    .map(|k| plat_ratio(k, choice))
                                    .fold(0.0, f64::max);
                                (format!("{} {}", d.0, d.1), plat_best, plat_r)
                            })
                            .collect();

                        let want_cause = if pick.fallback {
                            let (worst_plat, worst_best, worst_r) = plat_stats
                                .iter()
                                .fold(None, |w: Option<&(String, &str, f64)>, b| match w {
                                    Some(w) if w.2 >= b.2 => Some(w),
                                    _ => Some(b),
                                })
                                .expect("at least one platform");
                            let conflict = plat_stats
                                .iter()
                                .enumerate()
                                .any(|(i, a)| plat_stats[i + 1..].iter().any(|b| a.1 != b.1));
                            if conflict {
                                let list: Vec<String> = plat_stats
                                    .iter()
                                    .map(|(p, b, _)| format!("{p} best {b}"))
                                    .collect();
                                format!(
                                    "largest r {worst_r:.2} on {worst_plat} (its best: {worst_best}); \
                                     the platforms' bests conflict ({}), and no candidate is within \
                                     1.25 on all of them",
                                    list.join("; ")
                                )
                            } else {
                                format!(
                                    "largest r {worst_r:.2} on {worst_plat} (its best: {worst_best}); \
                                     every platform's best is {worst_best}, but no candidate is within \
                                     1.25 for every type and size"
                                )
                            }
                        } else {
                            "–".to_owned()
                        };

                        let want_reason = if pick.fallback {
                            format!(
                                "worst case r = {:.2}: no admitted strategy within 1.25 on every \
                                 platform and size; the smallest worst case",
                                pick.worst_r
                            )
                        } else {
                            let at: Vec<String> =
                                sizes.iter().map(|n| format!("10^{}", n.ilog10())).collect();
                            let body = if choice == pick.base {
                                if pick.admitted_len == 1 && !pick.waived {
                                    format!(
                                        "{}: no strategy at least 10% faster by the geometric mean \
                                         over the platforms at {}",
                                        pick.base,
                                        at.join(" and ")
                                    )
                                } else {
                                    format!(
                                        "{}: the simplest within 3% of the smallest geometric mean \
                                         of r ({:.3}; worst r {:.2})",
                                        pick.base, pick.geomean_r, pick.worst_r
                                    )
                                }
                            } else {
                                let speedups: Vec<String> = (0..sizes.len())
                                    .map(|k| {
                                        let ratios: Vec<f64> = (0..devs.len())
                                            .map(|m| {
                                                time(devs[m], sizes[k], pick.base).unwrap()
                                                    / time(devs[m], sizes[k], choice).unwrap()
                                            })
                                            .collect();
                                        format!("{:.2}x", geomean(&ratios))
                                    })
                                    .collect();
                                format!(
                                    "{choice} {} over {} at {} (geometric mean over the \
                                     platforms); the simplest within 3% of the smallest geometric \
                                     mean of r ({:.3}; worst r {:.2})",
                                    speedups.join(" / "),
                                    pick.base,
                                    at.join(" / "),
                                    pick.geomean_r,
                                    pick.worst_r
                                )
                            };
                            if pick.waived {
                                format!(
                                    "no admitted strategy within 1.25, so the bound and the \
                                     choice apply to all selectable strategies (ADR-0065): {body}"
                                )
                            } else {
                                body
                            }
                        };

                        for (m, &d) in devs.iter().enumerate() {
                            let (ref target_backend, plat_best, plat_r) = plat_stats[m];
                            let key = (
                                class.to_owned(),
                                fam.to_owned(),
                                cell.to_owned(),
                                b_str.clone(),
                                p_str.clone(),
                                target_backend.clone(),
                            );
                            let want_r = format!("{plat_r:.2}");
                            let want_ns = sizes
                                .iter()
                                .map(|&n| format_ns(time(d, n, choice).unwrap()))
                                .collect::<Vec<_>>()
                                .join(" / ");
                            let max_compile = records
                                .iter()
                                .filter(|r| {
                                    r.target == d.0
                                        && r.backend == d.1
                                        && r.family == fam
                                        && r.cell == cell
                                        && r.degree == p
                                        && r.scalar == scalar
                                        && r.strategy == choice
                                        && r.compile_s.is_finite()
                                })
                                .map(|r| r.compile_s)
                                .fold(0.0_f64, f64::max);
                            let want_compile = format!("{max_compile:.2}");

                            // Verify all 13 structured columns of Table 2 (`### Choices at measured degrees`).
                            let choice_row = choices_by_key.get(&key).unwrap_or_else(|| {
                                panic!("high-order.md missing choices row {key:?} (m={m})")
                            });
                            assert_eq!(choice_row[6], plat_best, "choices best for {key:?}");
                            assert_eq!(choice_row[7], choice, "choices choice for {key:?}");
                            assert_eq!(choice_row[8], want_r, "choices r for {key:?}");
                            assert_eq!(choice_row[9], want_ns, "choices ns/pt for {key:?}");
                            assert_eq!(
                                choice_row[10], want_compile,
                                "choices first use s for {key:?}"
                            );
                            assert_eq!(choice_row[11], want_reason, "choices reason for {key:?}");
                            assert_eq!(choice_row[12], want_cause, "choices cause for {key:?}");
                            expected_choice_count += 1;

                            // Verify all 11 structured columns of Table 3 (`### Cost per candidate`).
                            let cost_row = costs_by_key.get(&key).unwrap_or_else(|| {
                                panic!("high-order.md missing costs row {key:?}")
                            });
                            for (si, &strat) in ["direct", "loops", "shared", "cooperative"]
                                .iter()
                                .enumerate()
                            {
                                let vals: Vec<String> = sizes
                                    .iter()
                                    .filter_map(|&n| time(d, n, strat).map(format_ns))
                                    .collect();
                                let want_col = if vals.is_empty() {
                                    "–".to_owned()
                                } else {
                                    vals.join(" / ")
                                };
                                assert_eq!(
                                    cost_row[6 + si],
                                    want_col,
                                    "costs {strat} column for {key:?}"
                                );
                            }
                            assert_eq!(cost_row[10], choice, "costs choice column for {key:?}");
                            expected_cost_count += 1;
                        }
                        picks.push((p, choice));
                    }
                    let want = ranges_from_picks(cell, &picks);
                    let got = &policy[&(class.into(), fam.into(), cell.into(), bytes)];
                    assert_eq!(
                        got, &want,
                        "{class} {fam} {cell} {bytes}: policy vs generic rule"
                    );
                    for (i, (first, s)) in want.iter().enumerate() {
                        let last = want.get(i + 1).map(|(next, _)| next - 1);
                        let range = match last {
                            Some(last) => format!("{first}–{last}"),
                            None => format!("{first}–"),
                        };
                        let in_span: Vec<String> = picks
                            .iter()
                            .filter(|&&(deg, _)| deg >= *first && last.is_none_or(|l| deg <= l))
                            .map(|(deg, pick)| format!("p={deg}: {pick}"))
                            .collect();
                        let want_note = if in_span.is_empty() {
                            "open-ended tail (direct not allowed)".to_owned()
                        } else {
                            in_span.join(", ")
                        };
                        let key = (
                            fam.to_owned(),
                            cell.to_owned(),
                            class.to_owned(),
                            scalar.name().to_owned(),
                            range,
                        );
                        let &(got_strat, got_note) = policy_by_key
                            .get(&key)
                            .unwrap_or_else(|| panic!("high-order.md missing policy row {key:?}"));
                        assert_eq!(got_strat, s.as_str(), "policy strategy for {key:?}");
                        assert_eq!(got_note, want_note, "policy note for {key:?}");
                        expected_policy_count += 1;
                    }
                }
            }
        }
    }
    assert_eq!(
        tables.policy.len(),
        expected_policy_count,
        "high-order.md policy table row count mismatch"
    );
    assert_eq!(
        tables.choices.len(),
        expected_choice_count,
        "high-order.md choices table row count mismatch"
    );
    assert_eq!(
        tables.costs.len(),
        expected_cost_count,
        "high-order.md costs table row count mismatch"
    );
    assert_eq!(
        parse_choices_summary(tables.choices_prose),
        (total_waived, total_fallbacks, total_picks, 0, 0),
        "high-order.md Choices summary counts mismatch"
    );
}

#[test]
fn report_parsers_reject_prefixed_counts_and_malformed_tables() {
    let good = "Per entry... fallback cause. 13 waived choices (ADR-0065); 8 of 332 choices \
                need the fallback; 0 take the default `loops`; 0 voted with missing class platforms.\n";
    assert_eq!(parse_choices_summary(good), (13, 8, 332, 0, 0));

    let prefixed = good.replace("13 waived", "113 waived");
    assert_ne!(parse_choices_summary(&prefixed), (13, 8, 332, 0, 0));
    assert_eq!(parse_choices_summary(&prefixed), (113, 8, 332, 0, 0));

    let bad_row = "\n| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4\n";
    assert!(
        std::panic::catch_unwind(|| parse_table_rows("test", bad_row, &["a", "b"])).is_err(),
        "row missing trailing pipe must be rejected"
    );
    let bad_sep = "\n| a | b |\n| --- |\n| 1 | 2 |\n";
    assert!(
        std::panic::catch_unwind(|| parse_table_rows("test", bad_sep, &["a", "b"])).is_err(),
        "separator column mismatch must be rejected"
    );
}
