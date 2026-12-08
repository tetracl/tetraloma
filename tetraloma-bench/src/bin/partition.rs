// Design: "Multilevel partitioning on the host", section 33; ADR-0086, ADR-0057, ADR-0020.
//! Host partitioner benchmark (`Multilevel`, `Metis`, `Scotch`) on M7's two acceptance graphs
//! (M19 T5, A11).
//!
//! ```text
//! cargo run --release -p tetraloma-bench --features metis,scotch --bin partition -- \
//!     run --machine <macmini|kathleen> --out <path>
//! cargo run -p tetraloma-bench --bin partition -- report [--check] [--data DIR] [--doc FILE]
//! ```

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tetraloma::{DistGraph, Partitioner, Serial};
use tetraloma_bench::protocol;
#[cfg(feature = "metis")]
use tetraloma_partition::Metis;
#[cfg(feature = "scotch")]
use tetraloma_partition::Scotch;
use tetraloma_partition::{Graph, Multilevel};
use tetraloma_testing::partition::{
    acceptance_meshes, edge_cut, host_dual_graph, unscaled_weighted_imbalance_u128,
};

const BEGIN_MARKER: &str = "<!-- BEGIN GENERATED M19; do not edit -->";
const END_MARKER: &str = "<!-- END GENERATED M19 -->";
const NPARTS: [usize; 3] = [4, 8, 64];
const WARMUPS: usize = 1;
const RUNS: usize = 5;
const TARGETS: [(&str, &str); 2] = [
    ("macmini", "m19-partition-macmini.json"),
    ("kathleen", "m19-partition-kathleen.json"),
];
const GRAPHS: [&str; 2] = ["tetrahedra n=56", "hex/prism/pyramid n=41"];
const TABLE_PARTITIONERS: [&str; 3] = ["multilevel", "metis", "scotch"];
const USAGE: &str = "usage: partition run --machine <macmini|kathleen> [--out FILE] [--seed S]\n\
    \x20      partition report [--check] [--data DIR] [--doc FILE]";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let res = match args.next().as_deref() {
        Some("run") => parse_run(args).and_then(|a| run(&a)),
        Some("report") => parse_report(args).and_then(|a| report(&a)),
        Some("-h" | "--help") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some(other) => Err(format!("unknown subcommand '{other}'\n{USAGE}")),
        None => Err(format!("missing subcommand (run or report)\n{USAGE}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("partition: {msg}");
            ExitCode::FAILURE
        }
    }
}

struct RunArgs {
    machine: String,
    out: Option<PathBuf>,
    seed: u32,
}

fn parse_run(mut args: impl Iterator<Item = String>) -> Result<RunArgs, String> {
    let (mut machine, mut out, mut seed) = (None, None, 0_u32);
    while let Some(flag) = args.next() {
        let mut val = || args.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--machine" => {
                let v = val()?;
                if v.is_empty() || v.chars().any(char::is_whitespace) {
                    return Err(format!("--machine: invalid '{v}'"));
                }
                machine = Some(v);
            }
            "--out" => out = Some(PathBuf::from(val()?)),
            "--seed" => {
                let v = val()?;
                seed = v.parse().map_err(|_| format!("--seed: '{v}'"))?;
            }
            _ => return Err(format!("unknown option '{flag}'")),
        }
    }
    Ok(RunArgs {
        machine: machine.ok_or("--machine <macmini|kathleen> is required")?,
        out,
        seed,
    })
}

struct ReportArgs {
    check: bool,
    data: PathBuf,
    doc: PathBuf,
}

fn parse_report(mut args: impl Iterator<Item = String>) -> Result<ReportArgs, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let (mut check, mut data, mut doc) = (
        false,
        root.join("docs/perf/data"),
        root.join("docs/perf/partition.md"),
    );
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--check" => check = true,
            "--data" => data = PathBuf::from(args.next().ok_or("--data needs a value")?),
            "--doc" => doc = PathBuf::from(args.next().ok_or("--doc needs a value")?),
            _ => return Err(format!("unknown option '{flag}'")),
        }
    }
    Ok(ReportArgs { check, data, doc })
}

fn dist_to_host_graph(g: &DistGraph) -> Result<Graph, String> {
    let narrow = |xs: &[i64], what: &str| -> Result<Vec<u32>, String> {
        xs.iter()
            .map(|&v| u32::try_from(v).map_err(|_| format!("{what}: {v} out of u32 range")))
            .collect()
    };
    let graph = Graph {
        xadj: narrow(&g.xadj, "xadj")?,
        adjncy: narrow(&g.adjncy, "adjncy")?,
        vwgt: g.vwgt.as_deref().map(|w| narrow(w, "vwgt")).transpose()?,
        adjwgt: None,
    };
    graph
        .validate()
        .map_err(|e| format!("Graph::validate: {e}"))?;
    Ok(graph)
}

fn imbalance_from_u128(max_w: u128, total_w: u128, nparts: usize) -> f64 {
    if total_w == 0 {
        0.0
    } else {
        (max_w * nparts as u128).saturating_sub(total_w) as f64 / total_w as f64
    }
}

fn summarize_times(times: &[f64]) -> (f64, f64, f64, f64) {
    let mut s = times.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let iqr = if n == 5 {
        s[3] - s[1]
    } else {
        s[(3 * n) / 4] - s[n / 4]
    };
    (protocol::median(&s), iqr, s[0], s[n - 1])
}

fn time_partition<T: PartialEq>(
    mut f: impl FnMut() -> Result<Vec<T>, String>,
) -> Result<(Vec<T>, Vec<f64>), String> {
    let mut reference: Option<Vec<T>> = None;
    let mut times = Vec::with_capacity(RUNS);
    for i in 0..WARMUPS + RUNS {
        let t0 = Instant::now();
        let out = f()?;
        let dt = t0.elapsed().as_secs_f64();
        match &reference {
            Some(prev) if *prev != out => return Err("non-deterministic output across runs".into()),
            None => reference = Some(out),
            _ => {}
        }
        if i >= WARMUPS {
            times.push(dt);
        }
    }
    Ok((reference.expect("RUNS >= 1"), times))
}

struct PendingRecord {
    graph: String,
    num_vertices: usize,
    nparts: usize,
    partitioner: &'static str,
    seed: u32,
    times_s: Vec<f64>,
    edge_cut: u64,
    weighted_imbalance: f64,
}

impl PendingRecord {
    fn to_json(&self, scotch_cut: Option<u64>) -> Value {
        let (median_s, iqr_s, min_s, max_s) = summarize_times(&self.times_s);
        let ratio = scotch_cut
            .filter(|&sc| sc > 0)
            .map_or(Value::Null, |sc| json!(self.edge_cut as f64 / sc as f64));
        json!({
            "graph": self.graph,
            "num_vertices": self.num_vertices,
            "nparts": self.nparts,
            "partitioner": self.partitioner,
            "seed": self.seed,
            "times_s": self.times_s,
            "median_s": median_s,
            "iqr_s": iqr_s,
            "min_s": min_s,
            "max_s": max_s,
            "edge_cut": self.edge_cut,
            "cut_ratio_to_scotch": ratio,
            "weighted_imbalance": self.weighted_imbalance,
        })
    }
}

fn measure_one(
    graph_name: &str,
    dist: &DistGraph,
    nparts: usize,
    name: &'static str,
    seed: u32,
    mut run_fn: impl FnMut() -> Result<Vec<i32>, String>,
    cut_fn: impl FnOnce(&[i32]) -> Result<u64, String>,
) -> Result<PendingRecord, String> {
    let (parts, times_s) = time_partition(&mut run_fn)?;
    let edge_cut = cut_fn(&parts)?;
    let (max_w, total_w) = unscaled_weighted_imbalance_u128(dist, &parts, nparts);
    let weighted_imbalance = imbalance_from_u128(max_w, total_w, nparts);
    let (med, iqr, _, _) = summarize_times(&times_s);
    eprintln!(
        "partition: {graph_name:<22} nparts={nparts:<2} {name:<16} \
         median={med:.4}s iqr={iqr:.4}s cut={edge_cut} imb={:.2}%",
        weighted_imbalance * 100.0
    );
    Ok(PendingRecord {
        graph: graph_name.to_owned(),
        num_vertices: dist.xadj.len() - 1,
        nparts,
        partitioner: name,
        seed,
        times_s,
        edge_cut,
        weighted_imbalance,
    })
}

fn cpu_model() -> String {
    #[cfg(target_os = "macos")]
    if let Ok(out) = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !s.is_empty() {
            return s;
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        for key in ["model name", "Model"] {
            if let Some(v) = text.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == key).then(|| v.trim().to_owned())
            }) && !v.is_empty()
            {
                return v;
            }
        }
    }
    format!("unknown ({})", std::env::consts::ARCH)
}

fn bench_commit() -> String {
    if let Ok(c) = std::env::var("TETRALOMA_BENCH_COMMIT")
        && !c.is_empty()
    {
        return c;
    }
    if let Ok(c) = std::env::var("TETRALOMA_HPC_COMMIT")
        && !c.is_empty()
    {
        return if std::env::var("TETRALOMA_HPC_DIRTY").ok().as_deref() == Some("yes") {
            format!("{c}-dirty")
        } else {
            c
        };
    }
    protocol::commit()
}

fn format_utc_timestamp(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe as i64 + era * 400 + i64::from(m <= 2);
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

fn canonical_command(args: &RunArgs) -> String {
    let mut feats = Vec::new();
    #[cfg(feature = "metis")]
    feats.push("metis");
    #[cfg(feature = "scotch")]
    feats.push("scotch");
    if feats.is_empty() {
        feats.push("cpu");
    }
    let mut cmd = format!(
        "cargo run --release -p tetraloma-bench --features {} --bin partition -- run --machine {}",
        feats.join(","),
        args.machine
    );
    if let Some(out) = &args.out {
        let name = if out.is_absolute() {
            out.file_name()
                .map_or_else(|| "out.json".into(), |n| n.to_string_lossy().into_owned())
        } else {
            out.to_string_lossy().into_owned()
        };
        let _ = write!(cmd, " --out {name}");
    }
    if args.seed != 0 {
        let _ = write!(cmd, " --seed {}", args.seed);
    }
    cmd
}

fn run(args: &RunArgs) -> Result<(), String> {
    let (cpu, commit, profile, command) = (
        cpu_model(),
        bench_commit(),
        protocol::profile(),
        canonical_command(args),
    );
    let date = format_utc_timestamp(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    );
    eprintln!(
        "partition: target={}, cpu={cpu}, profile={profile}, commit={commit}",
        args.machine
    );

    let ml = Multilevel::default().seed(args.seed);
    #[cfg(feature = "metis")]
    let metis = Metis::default().seed(args.seed);
    #[cfg(feature = "scotch")]
    let scotch = Scotch::default().seed(args.seed);
    let dist_parts: Vec<(&'static str, &dyn Partitioner)> = vec![
        ("multilevel", &ml),
        #[cfg(feature = "metis")]
        ("metis", &metis),
        #[cfg(feature = "scotch")]
        ("scotch", &scotch),
    ];

    let mut records = Vec::new();
    for mesh in acceptance_meshes() {
        let t0 = Instant::now();
        let dist = host_dual_graph(&mesh.host(1));
        let host = dist_to_host_graph(&dist)?;
        eprintln!(
            "partition: built {} ({} vertices, {} directed edges) in {:.2}s",
            mesh.name,
            host.num_vertices(),
            host.adjncy.len(),
            t0.elapsed().as_secs_f64()
        );
        for nparts in NPARTS {
            let mut batch = Vec::new();
            for &(name, p) in &dist_parts {
                batch.push(measure_one(
                    mesh.name,
                    &dist,
                    nparts,
                    name,
                    args.seed,
                    || {
                        p.partition(&Serial, &dist, nparts)
                            .map_err(|e| format!("{name}: {e}"))
                    },
                    |parts| {
                        let c = edge_cut(&Serial, &dist, parts)
                            .map_err(|e| format!("edge_cut: {e}"))?;
                        u64::try_from(c).map_err(|_| format!("negative cut {c}"))
                    },
                )?);
            }
            let (host_parts, host_times) = time_partition(|| {
                ml.partition_graph(&host, nparts)
                    .map_err(|e| format!("multilevel_graph: {e}"))
            })?;
            let host_cut = host
                .edge_cut(&host_parts)
                .map_err(|e| format!("Graph::edge_cut: {e}"))?;
            let host_i32: Vec<i32> = host_parts
                .iter()
                .map(|&p| i32::try_from(p).map_err(|_| format!("part {p} overflows i32")))
                .collect::<Result<_, _>>()?;
            let (max_w, total_w) = unscaled_weighted_imbalance_u128(&dist, &host_i32, nparts);
            let imb = imbalance_from_u128(max_w, total_w, nparts);
            let (med, iqr, _, _) = summarize_times(&host_times);
            eprintln!(
                "partition: {:<22} nparts={nparts:<2} {:<16} median={med:.4}s iqr={iqr:.4}s cut={host_cut} imb={:.2}%",
                mesh.name,
                "multilevel_graph",
                imb * 100.0
            );
            batch.push(PendingRecord {
                graph: mesh.name.to_owned(),
                num_vertices: host.num_vertices(),
                nparts,
                partitioner: "multilevel_graph",
                seed: args.seed,
                times_s: host_times,
                edge_cut: host_cut,
                weighted_imbalance: imb,
            });
            let sc = batch
                .iter()
                .find(|r| r.partitioner == "scotch")
                .map(|r| r.edge_cut);
            records.extend(batch.iter().map(|r| r.to_json(sc)));
        }
    }

    let doc = json!({
        "target": args.machine, "profile": profile, "cpu_model": cpu,
        "commit": commit, "date": date, "command": command, "records": records,
    });
    let text = serde_json::to_string_pretty(&doc).map_err(|e| format!("JSON: {e}"))?;
    if let Some(out) = &args.out {
        if let Some(p) = out.parent()
            && !p.as_os_str().is_empty()
        {
            std::fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        std::fs::write(out, format!("{text}\n"))
            .map_err(|e| format!("write {}: {e}", out.display()))?;
        eprintln!("partition: wrote {}", out.display());
    } else {
        println!("{text}");
    }
    Ok(())
}

fn format_u64_commas(n: u64) -> String {
    let s = n.to_string();
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &c) in b.iter().enumerate() {
        if i > 0 && (b.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c as char);
    }
    out
}

fn req_str<'a>(v: &'a Value, k: &str, ctx: &str) -> Result<&'a str, String> {
    v[k].as_str().ok_or_else(|| format!("{ctx}: missing '{k}'"))
}
fn req_f64(v: &Value, k: &str, ctx: &str) -> Result<f64, String> {
    v[k].as_f64().ok_or_else(|| format!("{ctx}: missing '{k}'"))
}
fn req_u64(v: &Value, k: &str, ctx: &str) -> Result<u64, String> {
    v[k].as_u64().ok_or_else(|| format!("{ctx}: missing '{k}'"))
}

fn render_report(data_dir: &Path) -> Result<String, String> {
    let mut out = String::new();
    for (idx, &(target, file)) in TARGETS.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let text =
            std::fs::read_to_string(data_dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let doc: Value = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
        if req_str(&doc, "target", file)? != target {
            return Err(format!("{file}: target mismatch (expected '{target}')"));
        }
        let commit: String = req_str(&doc, "commit", file)?.chars().take(12).collect();
        let mut by_key: BTreeMap<(&str, u64, &str), &Value> = BTreeMap::new();
        for r in doc["records"]
            .as_array()
            .ok_or_else(|| format!("{file}: missing 'records'"))?
        {
            let key = (
                req_str(r, "graph", file)?,
                req_u64(r, "nparts", file)?,
                req_str(r, "partitioner", file)?,
            );
            if by_key.insert(key, r).is_some() {
                return Err(format!("{file}: duplicate {key:?}"));
            }
        }
        writeln!(
            out,
            "### {target}\n\nCPU: `{}`; profile: `{}`; commit: `{commit}`; date: `{}`.\n\n\
             | Graph | Parts | Partitioner | Median (s) | IQR (s) | Edge cut | Cut / Scotch | Imbalance (%) |\n\
             | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            req_str(&doc, "cpu_model", file)?,
            req_str(&doc, "profile", file)?,
            req_str(&doc, "date", file)?,
        )
        .unwrap();
        for g in GRAPHS {
            for np in NPARTS.map(|n| n as u64) {
                for p in TABLE_PARTITIONERS {
                    let r = by_key
                        .get(&(g, np, p))
                        .ok_or_else(|| format!("{file}: missing ({g}, {np}, {p})"))?;
                    writeln!(
                        out,
                        "| {g} | {np} | {p} | {:.4} | {:.4} | {} | {:.3}x | {:.2}% |",
                        req_f64(r, "median_s", file)?,
                        req_f64(r, "iqr_s", file)?,
                        format_u64_commas(req_u64(r, "edge_cut", file)?),
                        req_f64(r, "cut_ratio_to_scotch", file)?,
                        req_f64(r, "weighted_imbalance", file)? * 100.0
                    )
                    .unwrap();
                }
            }
        }
        writeln!(out, "\n`Multilevel::partition_graph` (`Graph` path, excluding `DistGraph` validation/conversion):\n").unwrap();
        for g in GRAPHS {
            for np in NPARTS.map(|n| n as u64) {
                let r = by_key
                    .get(&(g, np, "multilevel_graph"))
                    .ok_or_else(|| format!("{file}: missing ({g}, {np}, multilevel_graph)"))?;
                let ml = by_key
                    .get(&(g, np, "multilevel"))
                    .ok_or_else(|| format!("{file}: missing ({g}, {np}, multilevel)"))?;
                let med = req_f64(r, "median_s", file)?;
                writeln!(
                    out,
                    "- {g}, {np} parts: median {med:.4} s (IQR {:.4} s), cut {}, `DistGraph` wrapper delta {:+.4} s",
                    req_f64(r, "iqr_s", file)?,
                    format_u64_commas(req_u64(r, "edge_cut", file)?),
                    req_f64(ml, "median_s", file)? - med
                )
                .unwrap();
            }
        }
    }
    Ok(out)
}

fn report(args: &ReportArgs) -> Result<(), String> {
    let tables = render_report(&args.data)?;
    let text = std::fs::read_to_string(&args.doc)
        .map_err(|e| format!("read {}: {e}", args.doc.display()))?;
    let (Some(begin), Some(end)) = (text.find(BEGIN_MARKER), text.find(END_MARKER)) else {
        return Err(format!("{}: missing M19 markers", args.doc.display()));
    };
    if begin >= end {
        return Err(format!("{}: M19 markers out of order", args.doc.display()));
    }
    let updated = format!(
        "{}{BEGIN_MARKER}\n\n{tables}\n{}",
        &text[..begin],
        &text[end..]
    );
    if args.check {
        if updated != text {
            return Err(format!("{} is out of date", args.doc.display()));
        }
        eprintln!("partition: {} is up to date", args.doc.display());
    } else {
        std::fs::write(&args.doc, updated)
            .map_err(|e| format!("write {}: {e}", args.doc.display()))?;
        eprintln!("partition: updated {}", args.doc.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_and_helpers() {
        let p = |l: &[&str]| parse_run(l.iter().map(|s| s.to_string()));
        let a = p(&["--machine", "macmini"]).unwrap();
        assert_eq!((a.machine.as_str(), a.out, a.seed), ("macmini", None, 0));
        let b = p(&["--machine", "kathleen", "--out", "o.json", "--seed", "7"]).unwrap();
        assert_eq!(
            (b.machine.as_str(), b.out, b.seed),
            ("kathleen", Some(PathBuf::from("o.json")), 7)
        );
        for bad in [&[][..], &["--machine", ""], &["--machine", "m", "--bad"]] {
            assert!(p(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            summarize_times(&[5.0, 1.0, 4.0, 2.0, 3.0]),
            (3.0, 2.0, 1.0, 5.0)
        );
        assert_eq!(format_utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_utc_timestamp(19_782 * 86_400 + 12 * 3_600 + 34 * 60 + 56),
            "2024-02-29T12:34:56Z"
        );
        assert_eq!(
            (format_u64_commas(999), format_u64_commas(1_053_696)),
            ("999".into(), "1,053,696".into())
        );
        assert!((imbalance_from_u128(26, 100, 4) - 0.04).abs() < 1e-15);
    }

    #[test]
    fn report_round_trip() {
        let tmp = std::env::temp_dir().join(format!("tetraloma-m19-part-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        for (target, file) in TARGETS {
            let mut recs = Vec::new();
            for (g, nv) in [
                ("tetrahedra n=56", 1_053_696_u64),
                ("hex/prism/pyramid n=41", 208_444),
            ] {
                for np in [4_u64, 8, 64] {
                    let sc = 10_000 * np;
                    for (p, cut, med) in [
                        ("multilevel", sc + 500, 0.5),
                        ("metis", sc - 200, 0.3),
                        ("scotch", sc, 0.4),
                        ("multilevel_graph", sc + 500, 0.48),
                    ] {
                        recs.push(json!({
                            "graph": g, "num_vertices": nv, "nparts": np, "partitioner": p, "seed": 0,
                            "times_s": [med - 0.02, med - 0.01, med, med + 0.01, med + 0.02],
                            "median_s": med, "iqr_s": 0.02, "min_s": med - 0.02, "max_s": med + 0.02,
                            "edge_cut": cut, "cut_ratio_to_scotch": cut as f64 / sc as f64, "weighted_imbalance": 0.025,
                        }));
                    }
                }
            }
            let doc = json!({
                "target": target, "profile": "release", "cpu_model": "Test CPU",
                "commit": "0123456789abcdef", "date": "2026-12-08T00:00:00Z",
                "command": "partition run", "records": recs,
            });
            std::fs::write(tmp.join(file), serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        }
        let doc = tmp.join("partition.md");
        std::fs::write(&doc, format!("# Title\n\n{BEGIN_MARKER}\n\n{END_MARKER}\n")).unwrap();
        report(&ReportArgs {
            check: false,
            data: tmp.clone(),
            doc: doc.clone(),
        })
        .unwrap();
        report(&ReportArgs {
            check: true,
            data: tmp.clone(),
            doc: doc.clone(),
        })
        .unwrap();
        let text = std::fs::read_to_string(&doc).unwrap();
        assert!(text.contains("### macmini") && text.contains("### kathleen"));
        assert!(text.contains("| tetrahedra n=56 | 4 | multilevel |"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
