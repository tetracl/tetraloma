//! M15 A14 acceptance test (docs/plans/M15.md; docs/design.md, section 23 row 7 & section 29;
//! ADR-0058, ADR-0065, ADR-0087): independently verifies `tetraloma-function/degree-policy.toml`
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
    times_s_len: usize,
    median_s: f64,
    compile_s: f64,
    kernel_cache: String,
    profile: String,
    threads: u32,
    load_width: Option<u32>,
    fallback_reason: Option<String>,
    node_load: Option<(String, String)>,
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
            times_s_len: obj
                .get("times_s")
                .and_then(Value::as_array)
                .expect("times_s array")
                .len(),
            median_s: f64_f("median_s"),
            compile_s: f64_f("compile_s"),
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

    fn time_per_point(&self) -> f64 {
        self.median_s / (self.cells * self.points_per_cell) as f64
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
    let table: toml::Table = read("tetraloma-function/degree-policy.toml")
        .parse()
        .expect("degree-policy.toml parses");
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

/// Independent M10c generic rule (ADR-0058, ADR-0065) over selectable candidates in simplicity order.
fn generic_pick(
    cand: &[&'static str],
    m_n: usize,
    k_n: usize,
    t: impl Fn(usize, usize, &str) -> f64,
) -> (&'static str, bool) {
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
    if kept.is_empty() {
        kept = cand.iter().copied().filter(within).collect();
    }
    let rank = |s: &str| STRATEGIES.iter().position(|&x| x == s).unwrap();
    if kept.is_empty() {
        let s = admitted
            .iter()
            .copied()
            .min_by(|&a, &b| worst(a).total_cmp(&worst(b)).then(rank(a).cmp(&rank(b))))
            .unwrap();
        return (s, true);
    }
    let g = |s: &str| geomean(&r(s));
    let best = kept.iter().map(|&s| g(s)).fold(f64::INFINITY, f64::min);
    let s = kept
        .iter()
        .copied()
        .filter(|&s| g(s) <= 1.03 * best * (1.0 + 1e-12))
        .min_by_key(|&s| rank(s))
        .unwrap();
    (s, false)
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

/// M15 A14 (ADR-0087): `tetraloma-function/degree-policy.toml` holds the four sets across all six
/// families, matches the M10c generic rule + deterministic degree-range mapping on `m15-function-*.json`
/// (`p = 1, 4, 8`; pyramids `1, 3`; `DofTransform` `2, 4, 8`), keeps `Interpolate` at `[[1, "loops"]]`,
/// and matches `docs/perf/high-order.md`'s M15 generated section.
#[test]
#[ignore = "pending M15.T8"]
fn function_degree_policy_matches_generic_rule() {
    let records = load_m15_records();
    let policy = parse_policy();
    for r in &records {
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
        if r.target.starts_with("myriad-") {
            assert!(
                r.fallback_reason.as_deref().is_some_and(|s| !s.is_empty()),
                "Myriad fallback_reason"
            );
        }
        if r.status == "ok" && !r.launch_only {
            assert_eq!(r.times_s_len, 5, "{} {}: 5 timed runs", r.target, r.family);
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
        .find("BEGIN M15 GENERATED")
        .expect("missing BEGIN M15 GENERATED in high-order.md");
    let e_idx = report
        .find("END M15 GENERATED")
        .expect("missing END M15 GENERATED in high-order.md");
    let rows: Vec<Vec<&str>> = report[b_idx..e_idx].lines().filter_map(row_cells).collect();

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
                                    assert!(
                                        records.iter().any(|r| {
                                            r.target == d.0
                                                && r.backend == d.1
                                                && r.family == fam
                                                && r.cell == cell
                                                && r.degree == p
                                                && r.scalar == scalar
                                                && r.nominal_points == n
                                                && r.strategy == s
                                                && !r.launch_only
                                        }),
                                        "missing record for {} {} {fam} {cell} p={p} {} {s} n={n}",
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
                            ok.iter()
                                .rev()
                                .find(|r| r.interleaved)
                                .or(ok.last())
                                .map(|r| r.time_per_point())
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
                        let (choice, fallback) =
                            generic_pick(&cand, devs.len(), sizes.len(), |m, k, s| {
                                time(devs[m], sizes[k], s).unwrap()
                            });
                        if fallback {
                            let (b_str, p_str) = (bytes.to_string(), p.to_string());
                            let marked = rows.iter().any(|row| {
                                row.len() >= 7
                                    && row[..5]
                                        == [class, fam, cell, b_str.as_str(), p_str.as_str()]
                                    && row.iter().any(|c| c.contains("worst case"))
                                    && row.last().is_some_and(|cause| {
                                        !["", "–", "-"].contains(cause)
                                            && !cause.contains("worst case")
                                    })
                            });
                            assert!(
                                marked,
                                "{class} {fam} {cell} {bytes} p={p}: fallback unmarked or missing \
                                 cause in high-order.md"
                            );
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
                        let range = match want.get(i + 1) {
                            Some((next, _)) => format!("{first}–{}", next - 1),
                            None => format!("{first}–"),
                        };
                        let want_row = [fam, cell, class, scalar.name(), &range, s.as_str()];
                        assert!(
                            rows.iter()
                                .any(|row| want_row.iter().all(|w| row.contains(w))),
                            "high-order.md M15 section missing policy row {want_row:?}"
                        );
                    }
                }
            }
        }
    }
}
