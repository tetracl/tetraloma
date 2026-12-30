//! Applies the M15 function-evaluation decision rule (`decide_function`) to
//! `docs/perf/data/m15-function-*.json`, writing
//! `tetraloma-bench/history/function-degree-policy-m15.toml` (whose `[Gpu]` is the live one;
//! `native_report` writes the live `[Cpu]`) and splicing the `BEGIN M15 GENERATED`..`END M15 GENERATED` section of `docs/perf/high-order.md`.
//!
//! ```text
//! cargo run -p tetraloma-bench --bin function_report -- [--data DIR] [--policy FILE]
//!     [--report FILE] [--check]
//! ```
//!
//! - `--data`: directory of `m15-function-*.json` records, default `docs/perf/data/`;
//! - `--policy`: default `tetraloma-bench/history/function-degree-policy-m15.toml`;
//! - `--report`: default `docs/perf/high-order.md` (splices only between the M15 markers,
//!   appending them if absent);
//! - `--check`: writes nothing, and fails if either file differs from what it would write.
//!
//! Default paths are relative to the workspace root.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tetraloma_bench::decide_function::{decide_function, render_m15_high_order, splice_m15};
use tetraloma_bench::decide_generic::GenericFit;
use tetraloma_bench::record::{FunctionRecord, load_m15_dir};

const USAGE: &str = "usage: function_report [--data DIR] [--policy FILE] [--report FILE] [--check]";

/// Title of a report created from scratch when `--report` does not exist.
const TITLE: &str = "# High-order kernels on tetraloma's devices\n";

fn main() -> ExitCode {
    match Args::parse(std::env::args().skip(1)).and_then(|args| run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("function_report: {message}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    data: PathBuf,
    policy: PathBuf,
    report: PathBuf,
    check: bool,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut parsed = Args {
            data: root.join("docs/perf/data"),
            policy: root.join("tetraloma-bench/history/function-degree-policy-m15.toml"),
            report: root.join("docs/perf/high-order.md"),
            check: false,
        };
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .map(PathBuf::from)
                    .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
            };
            match flag.as_str() {
                "--data" => parsed.data = value()?,
                "--policy" => parsed.policy = value()?,
                "--report" => parsed.report = value()?,
                "--check" => parsed.check = true,
                "-h" | "--help" => return Err(USAGE.to_owned()),
                _ => return Err(format!("unknown argument {flag}\n{USAGE}")),
            }
        }
        Ok(parsed)
    }
}

fn warn_record_conditions(records: &[FunctionRecord]) {
    for r in records {
        if r.status != "ok" || r.launch_only {
            continue;
        }
        let at = format!(
            "{} {} {} {} p={} {} {}",
            r.target,
            r.backend,
            r.family,
            r.cell,
            r.degree,
            r.scalar.name(),
            r.strategy
        );
        if r.profile != "release" {
            eprintln!("function_report: warning {at}: profile is '{}'", r.profile);
        }
        if r.target == "locust" {
            match r.node_load.as_ref() {
                Some(nl) if nl.before == "idle" && nl.after == "idle" => {}
                Some(nl) => eprintln!(
                    "function_report: warning {at}: Locust node_load ({}, {})",
                    nl.before, nl.after
                ),
                None => eprintln!("function_report: warning {at}: missing Locust node_load"),
            }
            if r.backend == "cuda" && r.kernel_cache != "disabled" {
                eprintln!(
                    "function_report: warning {at}: CUDA kernel_cache is '{}'",
                    r.kernel_cache
                );
            }
        }
    }
}

fn run(args: &Args) -> Result<(), String> {
    let records = load_m15_dir(&args.data)?;
    warn_record_conditions(&records);
    let decision = decide_function(&records);
    let policy = decision.to_toml();
    let old_report = match std::fs::read_to_string(&args.report) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => TITLE.to_owned(),
        Err(e) => return Err(format!("{}: {e}", args.report.display())),
    };
    let report = splice_m15(&old_report, &render_m15_high_order(&records, &decision))
        .map_err(|e| format!("{}: {e}", args.report.display()))?;

    let mut stale = Vec::new();
    // Write the report before the protected policy file so a report write failure does not leave
    // the policy updated ahead of the report.
    for (path, text) in [(&args.report, &report), (&args.policy, &policy)] {
        let current = std::fs::read_to_string(path).ok();
        if current.as_deref() == Some(text.as_str()) {
            continue;
        }
        if args.check {
            stale.push(path.display().to_string());
        } else {
            std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
            eprintln!("function_report: wrote {}", path.display());
        }
    }
    eprintln!("function_report: {} M15 function records", records.len());
    for e in &decision.entries {
        let at = format!("{:?} {} {} {}", e.class, e.family, e.cell, e.scalar.name());
        for k in &e.picks {
            if !k.platforms.is_empty() && !k.missing_platforms.is_empty() {
                let miss: Vec<String> = k
                    .missing_platforms
                    .iter()
                    .map(|p| format!("{} {}", p.target, p.backend))
                    .collect();
                eprintln!(
                    "function_report: M15 missing platforms {at} p={}: {}",
                    k.degree,
                    miss.join(", ")
                );
            }
            match &k.fit {
                GenericFit::Fallback { worst, cause } => eprintln!(
                    "function_report: M15 fallback {at} p={}: {} (worst r {worst:.2}; {cause})",
                    k.degree, k.strategy
                ),
                GenericFit::Default => eprintln!(
                    "function_report: M15 default {at} p={}: {}",
                    k.degree, k.reason
                ),
                GenericFit::Bound => {}
            }
        }
    }
    if !stale.is_empty() {
        Err(format!("stale: {}", stale.join(", ")))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetraloma_bench::decide_function::{M15_BEGIN_MARKER, M15_END_MARKER};

    #[test]
    fn args_parse_accepts_flags_and_rejects_unknown() {
        let a = Args::parse(
            [
                "--data", "d", "--policy", "p.toml", "--report", "r.md", "--check",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(a.data, PathBuf::from("d"));
        assert_eq!(a.policy, PathBuf::from("p.toml"));
        assert_eq!(a.report, PathBuf::from("r.md"));
        assert!(a.check);
        assert!(Args::parse(["--bogus".to_owned()].into_iter()).is_err());
        assert!(Args::parse(["--data".to_owned()].into_iter()).is_err());
    }

    #[test]
    fn cli_writes_and_checks_policy_and_report() {
        let dir = std::env::temp_dir().join(format!(
            "tetraloma-function-report-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let data_dir = dir.join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::write(data_dir.join("m15-function-cpu-macmini.json"), "[]").unwrap();

        let policy_path = dir.join("degree-policy.toml");
        let report_path = dir.join("high-order.md");
        std::fs::write(&report_path, "# Existing prose\n\nKeep me.\n").unwrap();

        let mut args = Args {
            data: data_dir,
            policy: policy_path.clone(),
            report: report_path.clone(),
            check: false,
        };
        run(&args).expect("initial write");
        let report = std::fs::read_to_string(&report_path).unwrap();
        assert!(report.contains("Keep me."));
        assert!(report.contains(M15_BEGIN_MARKER));
        assert!(report.contains(M15_END_MARKER));

        args.check = true;
        run(&args).expect("fresh check passes");

        std::fs::write(&policy_path, "# modified\n").unwrap();
        let err = run(&args).unwrap_err();
        assert!(err.starts_with("stale:"), "{err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
