// Design: "Multilevel partitioning on the host", section 33; ADR-0086, ADR-0057, ADR-0020.
//! Host partitioner benchmark (`Multilevel`, `Metis`, `Scotch`) on M7's two acceptance graphs
//! (M19 T5, A11).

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
use tetraloma_partition::{Multilevel, gather_graph};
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
        Some("report") => parse_report(args).and_then(|(c, d, p)| report(c, &d, &p)),
        Some("-h" | "--help") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some(other) => Err(format!("unknown subcommand '{other}'\n{USAGE}")),
        None => Err(format!("missing subcommand (run or report)\n{USAGE}")),
    };
    if let Err(msg) = res {
        eprintln!("partition: {msg}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

struct RunArgs {
    machine: String,
    out: Option<PathBuf>,
    seed: u32,
}

fn parse_run(mut args: impl Iterator<Item = String>) -> Result<RunArgs, String> {
    let (mut machine, mut out, mut seed) = (None, None, 0_u32);
    while let Some(flag) = args.next() {
        let val = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--machine" if !val.is_empty() && !val.chars().any(char::is_whitespace) => {
                machine = Some(val);
            }
            "--machine" => return Err(format!("--machine: invalid '{val}'")),
            "--out" => out = Some(PathBuf::from(val)),
            "--seed" => seed = val.parse().map_err(|_| format!("--seed: '{val}'"))?,
            _ => return Err(format!("unknown option '{flag}'")),
        }
    }
    Ok(RunArgs {
        machine: machine.ok_or("--machine <macmini|kathleen> is required")?,
        out,
        seed,
    })
}

fn parse_report(
    mut args: impl Iterator<Item = String>,
) -> Result<(bool, PathBuf, PathBuf), String> {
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
    Ok((check, data, doc))
}

fn summarize_times(times: &[f64]) -> (f64, f64, f64, f64) {
    let mut s = times.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    (
        protocol::median(&s),
        s[(3 * n) / 4] - s[n / 4],
        s[0],
        s[n - 1],
    )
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

fn parts_hash(parts: &[i32]) -> String {
    let hash = parts
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{hash:016x}")
}

fn build_record(
    graph: &str,
    dist: &DistGraph,
    nparts: usize,
    partitioner: &str,
    seed: u32,
    (parts, times_s, cut): (&[i32], Vec<f64>, u64),
) -> (u64, Value) {
    let (max_w, total_w) = unscaled_weighted_imbalance_u128(dist, parts, nparts);
    let imb = if total_w == 0 {
        0.0
    } else {
        (max_w * nparts as u128).saturating_sub(total_w) as f64 / total_w as f64
    };
    let (med, iqr, min, max) = summarize_times(&times_s);
    let hash = parts_hash(parts);
    eprintln!(
        "partition: {graph:<22} nparts={nparts:<2} {partitioner:<16} \
         median={med:.4}s iqr={iqr:.4}s cut={cut} imb={:.2}% hash={hash}",
        imb * 100.0
    );
    (
        cut,
        json!({
            "graph": graph, "num_vertices": dist.xadj.len() - 1, "nparts": nparts,
            "partitioner": partitioner, "seed": seed, "times_s": times_s,
            "median_s": med, "iqr_s": iqr, "min_s": min, "max_s": max,
            "edge_cut": cut, "cut_ratio_to_scotch": Value::Null,
            "weighted_imbalance": imb, "parts_hash": hash,
        }),
    )
}

fn cpu_model() -> String {
    #[cfg(target_os = "macos")]
    if let Ok(o) = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        && o.status.success()
    {
        let s = String::from_utf8_lossy(&o.stdout).trim().to_owned();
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
    if let Some(c) = std::env::var("TETRALOMA_BENCH_COMMIT")
        .ok()
        .filter(|s| !s.is_empty())
    {
        return c;
    }
    if let Some(c) = std::env::var("TETRALOMA_HPC_COMMIT")
        .ok()
        .filter(|s| !s.is_empty())
    {
        let clean = std::env::var("TETRALOMA_HPC_DIRTY").ok().as_deref() == Some("no");
        return if clean { c } else { format!("{c}-dirty") };
    }
    protocol::commit()
}

fn format_utc_timestamp(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097) as u64);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    let year = yoe as i64 + era * 400 + i64::from(m <= 2);
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

fn run(args: &RunArgs) -> Result<(), String> {
    let mut feats = Vec::new();
    #[cfg(feature = "metis")]
    feats.push("metis");
    #[cfg(feature = "scotch")]
    feats.push("scotch");
    if feats.is_empty() {
        feats.push("cpu");
    }
    let mut command = format!(
        "cargo run --release -p tetraloma-bench --features {} --bin partition -- run --machine {}",
        feats.join(","),
        args.machine
    );
    if let Some(out) = &args.out {
        let name = if out.is_absolute() {
            out.file_name()
                .map_or("out.json".into(), |n| n.to_string_lossy())
        } else {
            out.to_string_lossy()
        };
        let _ = write!(command, " --out {name}");
    }
    if args.seed != 0 {
        let _ = write!(command, " --seed {}", args.seed);
    }
    let (cpu, commit, profile) = (cpu_model(), bench_commit(), protocol::profile());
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
        // Build the exact scaled Graph that Multilevel::partition runs on.
        let host = gather_graph(&Serial, &dist, NPARTS[0], "multilevel")
            .map_err(|e| format!("gather_graph: {e}"))?
            .ok_or("gather_graph returned None on rank 0")?;
        eprintln!(
            "partition: built {} ({} vertices, {} directed edges) in {:.2}s",
            mesh.name,
            host.num_vertices(),
            host.adjncy.len(),
            t0.elapsed().as_secs_f64()
        );
        for nparts in NPARTS {
            let (mut batch, mut ml_parts, mut scotch_cut) = (Vec::new(), Vec::new(), None);
            for &(name, p) in &dist_parts {
                let (parts, times) = time_partition(|| {
                    p.partition(&Serial, &dist, nparts)
                        .map_err(|e| format!("{name}: {e}"))
                })?;
                let cut = edge_cut(&Serial, &dist, &parts).map_err(|e| format!("edge_cut: {e}"))?;
                let cut = u64::try_from(cut).map_err(|_| format!("negative cut {cut}"))?;
                if name == "multilevel" {
                    ml_parts = parts.clone();
                } else if name == "scotch" {
                    scotch_cut = Some(cut);
                }
                batch.push(build_record(
                    mesh.name,
                    &dist,
                    nparts,
                    name,
                    args.seed,
                    (&parts, times, cut),
                ));
            }
            let (hp, ht) = time_partition(|| {
                ml.partition_graph(&host, nparts)
                    .map_err(|e| format!("multilevel_graph: {e}"))
            })?;
            let hi: Vec<i32> = hp
                .iter()
                .map(|&p| i32::try_from(p).map_err(|_| format!("part {p}")))
                .collect::<Result<_, _>>()?;
            if hi != ml_parts {
                return Err(format!(
                    "{} nparts={nparts}: partition_graph != partition",
                    mesh.name
                ));
            }
            let hcut = host
                .edge_cut(&hp)
                .map_err(|e| format!("Graph::edge_cut: {e}"))?;
            batch.push(build_record(
                mesh.name,
                &dist,
                nparts,
                "multilevel_graph",
                args.seed,
                (&hi, ht, hcut),
            ));
            for (cut, mut rec) in batch {
                if let Some(sc) = scotch_cut.filter(|&c| c > 0) {
                    rec["cut_ratio_to_scotch"] = json!(cut as f64 / sc as f64);
                }
                records.push(rec);
            }
        }
    }

    let doc = json!({
        "target": args.machine, "profile": profile, "cpu_model": cpu,
        "commit": commit, "date": date, "command": command, "records": records,
    });
    let text = serde_json::to_string_pretty(&doc).map_err(|e| format!("JSON: {e}"))?;
    if let Some(out) = &args.out {
        if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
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
    s.as_bytes()
        .rchunks(3)
        .rev()
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect::<Vec<_>>()
        .join(",")
}

fn str_f<'a>(v: &'a Value, k: &str, file: &str) -> Result<&'a str, String> {
    v[k].as_str()
        .ok_or_else(|| format!("{file}: missing '{k}'"))
}

fn optional_parts_hash<'a>(v: &'a Value, file: &str) -> Result<Option<&'a str>, String> {
    let Some(raw) = v.get("parts_hash").filter(|x| !x.is_null()) else {
        return Ok(None);
    };
    let s = raw
        .as_str()
        .ok_or_else(|| format!("{file}: invalid 'parts_hash' (expected 16-hex string)"))?;
    if s.len() != 16 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!("{file}: invalid 'parts_hash' '{s}'"));
    }
    Ok(Some(s))
}

fn render_report(data_dir: &Path) -> Result<String, String> {
    let mut out = String::new();
    let mut ml_hashes: BTreeMap<(&'static str, u64, &'static str), (&'static str, String)> =
        BTreeMap::new();
    for (idx, &(target, file)) in TARGETS.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let f = |v: &Value, k| {
            v[k].as_f64()
                .ok_or_else(|| format!("{file}: missing '{k}'"))
        };
        let u = |v: &Value, k| {
            v[k].as_u64()
                .ok_or_else(|| format!("{file}: missing '{k}'"))
        };
        let text =
            std::fs::read_to_string(data_dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let doc: Value = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
        if str_f(&doc, "target", file)? != target {
            return Err(format!("{file}: target mismatch (expected '{target}')"));
        }
        let commit: String = str_f(&doc, "commit", file)?.chars().take(12).collect();
        let mut map: BTreeMap<(&str, u64, &str), &Value> = BTreeMap::new();
        for r in doc["records"]
            .as_array()
            .ok_or_else(|| format!("{file}: missing 'records'"))?
        {
            optional_parts_hash(r, file)?;
            let key = (
                str_f(r, "graph", file)?,
                u(r, "nparts")?,
                str_f(r, "partitioner", file)?,
            );
            if map.insert(key, r).is_some() {
                return Err(format!("{file}: duplicate {key:?}"));
            }
        }
        let row = |g, np, p| {
            map.get(&(g, np, p))
                .copied()
                .ok_or_else(|| format!("{file}: missing ({g}, {np}, {p})"))
        };
        writeln!(
            out,
            "### {target}\n\nCPU: `{}`; profile: `{}`; commit: `{commit}`; date: `{}`.\n\n\
             | Graph | Parts | Partitioner | Median (s) | IQR (s) | Edge cut | Cut / Scotch | Imbalance (%) |\n\
             | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            str_f(&doc, "cpu_model", file)?,
            str_f(&doc, "profile", file)?,
            str_f(&doc, "date", file)?,
        )
        .unwrap();
        for g in GRAPHS {
            for np in NPARTS.map(|n| n as u64) {
                for p in TABLE_PARTITIONERS {
                    let r = row(g, np, p)?;
                    writeln!(
                        out,
                        "| {g} | {np} | {p} | {:.4} | {:.4} | {} | {:.3}x | {:.2}% |",
                        f(r, "median_s")?,
                        f(r, "iqr_s")?,
                        format_u64_commas(u(r, "edge_cut")?),
                        f(r, "cut_ratio_to_scotch")?,
                        f(r, "weighted_imbalance")? * 100.0,
                    )
                    .unwrap();
                }
            }
        }
        writeln!(
            out,
            "\n`Multilevel::partition_graph` (`Graph` path, excluding `DistGraph` validation/conversion):\n"
        )
        .unwrap();
        for g in GRAPHS {
            for np in NPARTS.map(|n| n as u64) {
                let (r, ml) = (row(g, np, "multilevel_graph")?, row(g, np, "multilevel")?);
                let (h_graph, h_dist) = (
                    optional_parts_hash(r, file)?,
                    optional_parts_hash(ml, file)?,
                );
                if let (Some(a), Some(b)) = (h_dist, h_graph)
                    && a != b
                {
                    return Err(format!(
                        "{file}: parts_hash mismatch between multilevel ({a}) and multilevel_graph ({b}) for ({g}, {np})"
                    ));
                }
                for (p, h) in [("multilevel", h_dist), ("multilevel_graph", h_graph)] {
                    if let Some(h) = h {
                        if let Some((prev_t, prev_h)) = ml_hashes.get(&(g, np, p)) {
                            if prev_h != h {
                                return Err(format!(
                                    "cross-target parts_hash mismatch for ({g}, {np}, {p}): {prev_t}={prev_h}, {target}={h}"
                                ));
                            }
                        } else {
                            ml_hashes.insert((g, np, p), (target, h.to_owned()));
                        }
                    }
                }
                let med = f(r, "median_s")?;
                writeln!(
                    out,
                    "- {g}, {np} parts: median {med:.4} s (IQR {:.4} s), cut {}, `DistGraph` wrapper delta {:+.4} s",
                    f(r, "iqr_s")?,
                    format_u64_commas(u(r, "edge_cut")?),
                    f(ml, "median_s")? - med,
                )
                .unwrap();
            }
        }
    }
    Ok(out)
}

fn report(check: bool, data: &Path, doc: &Path) -> Result<(), String> {
    let tables = render_report(data)?;
    let text = std::fs::read_to_string(doc).map_err(|e| format!("read {}: {e}", doc.display()))?;
    let (Some(begin), Some(end)) = (text.find(BEGIN_MARKER), text.find(END_MARKER)) else {
        return Err(format!("{}: missing M19 markers", doc.display()));
    };
    if begin >= end {
        return Err(format!("{}: M19 markers out of order", doc.display()));
    }
    let updated = format!(
        "{}{BEGIN_MARKER}\n\n{tables}\n{}",
        &text[..begin],
        &text[end..]
    );
    if check {
        if updated != text {
            return Err(format!("{} is out of date", doc.display()));
        }
        eprintln!("partition: {} is up to date", doc.display());
    } else {
        std::fs::write(doc, updated).map_err(|e| format!("write {}: {e}", doc.display()))?;
        eprintln!("partition: updated {}", doc.display());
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
        let mut n = 0_u32;
        assert!(
            time_partition(|| {
                n += 1;
                Ok(vec![n])
            })
            .is_err()
        );
    }

    #[test]
    fn committed_report_is_up_to_date() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        report(
            true,
            &root.join("docs/perf/data"),
            &root.join("docs/perf/partition.md"),
        )
        .unwrap();
    }

    fn weighted_grid_8x8x4() -> DistGraph {
        let (nx, ny, nz) = (8_usize, 8_usize, 4_usize);
        let id = |x, y, z| ((z * ny + y) * nx + x) as i64;
        let n = nx * ny * nz;
        let (mut xadj, mut adjncy) = (Vec::with_capacity(n + 1), Vec::new());
        xadj.push(0);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x > 0 {
                        adjncy.push(id(x - 1, y, z));
                    }
                    if x + 1 < nx {
                        adjncy.push(id(x + 1, y, z));
                    }
                    if y > 0 {
                        adjncy.push(id(x, y - 1, z));
                    }
                    if y + 1 < ny {
                        adjncy.push(id(x, y + 1, z));
                    }
                    if z > 0 {
                        adjncy.push(id(x, y, z - 1));
                    }
                    if z + 1 < nz {
                        adjncy.push(id(x, y, z + 1));
                    }
                    xadj.push(adjncy.len() as i64);
                }
            }
        }
        // Even weights with odd quotient at v = 0 -> gcd = 2 and reduced sum > i32::MAX,
        // exercising both the GCD step and the power-of-two shift step of section 33.
        let vwgt = (0..n)
            .map(|v| 2 * ((v as i64 % 5 + 1) * 1_000_000_000_000 + i64::from(v == 0)))
            .collect();
        DistGraph {
            vtxdist: vec![0, n as i64],
            xadj,
            adjncy,
            vwgt: Some(vwgt),
        }
    }

    #[test]
    fn parts_hash_is_deterministic_fnv1a_and_recorded_in_json() {
        let empty = DistGraph {
            vtxdist: vec![0, 0],
            xadj: vec![0],
            adjncy: vec![],
            vwgt: None,
        };
        let (_, empty_rec) = build_record("empty", &empty, 1, "multilevel", 0, (&[], vec![1.0], 0));
        assert_eq!(empty_rec["parts_hash"].as_str(), Some("cbf29ce484222325"));

        // Published FNV-1a-64 reference vector for 4-byte "foo\0" (0xdd1270790c25b935).
        assert_eq!(
            parts_hash(&[i32::from_le_bytes(*b"foo\0")]),
            "dd1270790c25b935"
        );
        assert_eq!(parts_hash(&[0, 1, 2, 3]), "30d77e22c5da0365");

        let path4 = DistGraph {
            vtxdist: vec![0, 4],
            xadj: vec![0, 1, 3, 5, 6],
            adjncy: vec![1, 0, 2, 1, 3, 2],
            vwgt: None,
        };
        let (_, fixed_rec) = build_record(
            "path4",
            &path4,
            4,
            "multilevel",
            0,
            (&[0, 1, 2, 3], vec![1.0], 3),
        );
        assert_eq!(fixed_rec["parts_hash"].as_str(), Some("30d77e22c5da0365"));

        // Order and value sensitivity.
        let (_, r01) = build_record(
            "p",
            &path4,
            2,
            "multilevel",
            0,
            (&[0, 1, 0, 0], vec![1.0], 1),
        );
        let (_, r10) = build_record(
            "p",
            &path4,
            2,
            "multilevel",
            0,
            (&[1, 0, 0, 0], vec![1.0], 1),
        );
        let (_, r02) = build_record(
            "p",
            &path4,
            3,
            "multilevel",
            0,
            (&[0, 2, 0, 0], vec![1.0], 1),
        );
        assert_ne!(r01["parts_hash"], r10["parts_hash"]);
        assert_ne!(r01["parts_hash"], r02["parts_hash"]);

        // 256-vertex (> 64, coarsens) DistGraph with large weights exercising both GCD division
        // and power-of-two shift scaling; pinned hash verifies bitwise equality across arm64 and
        // x86-64 on every test run.
        let dist = weighted_grid_8x8x4();
        let ml = Multilevel::default().seed(0);
        let dist_parts = ml.partition(&Serial, &dist, 4).unwrap();
        let host = gather_graph(&Serial, &dist, 4, "multilevel")
            .unwrap()
            .unwrap();
        let host_parts: Vec<i32> = ml
            .partition_graph(&host, 4)
            .unwrap()
            .into_iter()
            .map(|p| p as i32)
            .collect();
        let cut = u64::try_from(edge_cut(&Serial, &dist, &dist_parts).unwrap()).unwrap();
        let (_, rec_dist) = build_record(
            "grid8x8x4",
            &dist,
            4,
            "multilevel",
            0,
            (&dist_parts, vec![1.0], cut),
        );
        let (_, rec_graph) = build_record(
            "grid8x8x4",
            &dist,
            4,
            "multilevel_graph",
            0,
            (&host_parts, vec![1.0], cut),
        );
        assert!(rec_dist["weighted_imbalance"].as_f64().unwrap() <= 0.05);
        assert_eq!(rec_dist["parts_hash"], rec_graph["parts_hash"]);
        assert_eq!(rec_dist["parts_hash"].as_str(), Some("d9fef0c52799acf5"));
    }

    #[test]
    fn render_report_validates_and_compares_parts_hash_across_targets() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let src_dir = root.join("docs/perf/data");
        let tmp = std::env::temp_dir().join(format!(
            "tetraloma-partition-report-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let write_pair = |mutator: &dyn Fn(&str, &mut Value)| {
            for (target, file) in TARGETS {
                let text = std::fs::read_to_string(src_dir.join(file)).unwrap();
                let mut doc: Value = serde_json::from_str(&text).unwrap();
                for r in doc["records"].as_array_mut().unwrap() {
                    let p = r["partitioner"].as_str().unwrap();
                    let hash = match p {
                        "multilevel" | "multilevel_graph" => "0123456789abcdef",
                        "metis" if target == "macmini" => "aaaaaaaaaaaaaaaa",
                        "metis" => "bbbbbbbbbbbbbbbb",
                        _ if target == "macmini" => "cccccccccccccccc",
                        _ => "dddddddddddddddd",
                    };
                    r["parts_hash"] = json!(hash);
                }
                mutator(target, &mut doc);
                std::fs::write(tmp.join(file), serde_json::to_string(&doc).unwrap()).unwrap();
            }
        };

        // Matching multilevel/multilevel_graph hashes pass even when metis/scotch differ.
        write_pair(&|_, _| {});
        assert!(render_report(&tmp).is_ok());

        // Cross-target mismatch on multilevel (internally consistent on kathleen) fails.
        write_pair(&|target, doc| {
            if target == "kathleen" {
                for r in doc["records"].as_array_mut().unwrap() {
                    if r["graph"] == GRAPHS[0]
                        && r["nparts"] == NPARTS[0]
                        && matches!(
                            r["partitioner"].as_str(),
                            Some("multilevel" | "multilevel_graph")
                        )
                    {
                        r["parts_hash"] = json!("fedcba9876543210");
                    }
                }
            }
        });
        let err = render_report(&tmp).unwrap_err();
        assert!(
            err.contains("cross-target parts_hash mismatch"),
            "unexpected error: {err}"
        );

        // Intra-target mismatch between multilevel and multilevel_graph fails.
        write_pair(&|target, doc| {
            if target == "macmini" {
                let r = doc["records"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|r| r["partitioner"] == "multilevel_graph")
                    .unwrap();
                r["parts_hash"] = json!("fedcba9876543210");
            }
        });
        let err = render_report(&tmp).unwrap_err();
        assert!(
            err.contains("parts_hash mismatch between multilevel"),
            "unexpected error: {err}"
        );

        // Malformed parts_hash fails.
        write_pair(&|target, doc| {
            if target == "macmini" {
                doc["records"][0]["parts_hash"] = json!("not-16-hex");
            }
        });
        let err = render_report(&tmp).unwrap_err();
        assert!(
            err.contains("invalid 'parts_hash'"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
