//! The M15 function-evaluation sweep (docs/plans/M15.md, T7a; docs/design.md, section 8 & 29;
//! ADR-0087) on the device named by `TETRALOMA_TEST_DEVICE`, as JSON records
//! (`tetraloma_bench::record::FunctionRecord`).
//!
//! ```text
//! cargo run --release -p tetraloma-bench --bin function_sweep -- [--target NAME] [--run-id ID]
//!     [--families FunctionGather,...] [--cells Triangle,...] [--degrees 1,4,8]
//!     [--types f32,f64] [--sizes 1000000,...] [--strategies direct,loops,... | --policy]
//!     [--skip family:strategy,...] [--launch-only] [--interleave] [--runs R]
//!     [--fallback-reason TEXT] [--vector-policy FILE] [--out FILE] [--resume] [--stopped-after S]
//! function_sweep annotate [--node-load RESULTS_DIR] [--commit-from RESULTS_DIR] FILE...
//! ```
//!
//! By default, runs the M15 candidate protocol:
//! - families: `FunctionGather`, `DofTransform` (`Tetrahedron` only), `FunctionEval`,
//!   `FunctionEvalComplex`, `FunctionAccumulate`;
//! - degrees: `1, 4, 8` (`Pyramid`: `1, 3`; `DofTransform`: `2, 4, 8`);
//! - sizes: `10^6` quadrature points on `Cpu`, `10^6` and `10^7` on `Gpu`;
//! - strategies: ADR-0087 §8 per-family, per-class candidate sets (`interleaved` on `Cpu`);
//! - timed runs: `5` runs of at least `20 ms` each after warm-up accuracy check and calibration.
//!
//! `--policy` runs every family once, at the live degree policy's strategy; `--vector-policy`
//! runs under the `[Cpu]` entries of a file instead of the live vector policy (ADR-0106).
//!
//! Committed files are `docs/perf/data/m15-function-<backend>-<target>.json`.

use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::Value;
use tetraloma_bench::families::degree::{CELLS, LAUNCH_SIZE};
use tetraloma_bench::families::function::{
    FunctionFamily, FunctionOptions, POLICY, default_sizes, function_sweep,
};
use tetraloma_bench::families::{FilePolicy, Machine};
use tetraloma_bench::protocol::{CANDIDATE_RUNS, is_cpu};
use tetraloma_bench::record::{
    FunctionRecord, NodeLoad, STRATEGIES, Scalar, annotate_commit, annotate_node_load, job_commit,
    read_records, write_records,
};
use tetraloma_dims::CellType;

const USAGE: &str = "usage: function_sweep [--target NAME] [--run-id ID] [--families LIST] \
    [--cells LIST] [--degrees LIST] [--types LIST] [--sizes LIST] [--strategies LIST | --policy] \
    [--skip LIST] [--launch-only] [--interleave] [--runs R] [--fallback-reason TEXT] \
    [--vector-policy FILE] [--out FILE] [--resume] [--stopped-after S]\n       \
    function_sweep annotate [--node-load RESULTS_DIR] [--commit-from RESULTS_DIR] FILE...";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1).peekable();
    let result = if args.peek().map(String::as_str) == Some("annotate") {
        args.next();
        annotate(args)
    } else {
        Args::parse(args).and_then(run)
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Usage(message)) => {
            eprintln!("function_sweep: {message}\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Failure::Run(message)) => {
            eprintln!("function_sweep: {message}");
            ExitCode::FAILURE
        }
    }
}

enum Failure {
    Usage(String),
    Run(String),
}

impl From<String> for Failure {
    fn from(message: String) -> Failure {
        Failure::Usage(message)
    }
}

impl From<&str> for Failure {
    fn from(message: &str) -> Failure {
        Failure::Usage(message.to_owned())
    }
}

#[derive(Debug)]
struct Args {
    target: String,
    run_id: String,
    families: Vec<FunctionFamily>,
    cells: Vec<CellType>,
    degrees: Option<Vec<u32>>,
    scalars: Vec<Scalar>,
    sizes: Option<Vec<usize>>,
    strategies: Option<Vec<String>>,
    skip: Vec<(FunctionFamily, String)>,
    launch_only: bool,
    runs: usize,
    interleave: bool,
    fallback_reason: Option<String>,
    vector_policy: Option<FilePolicy>,
    out: Option<PathBuf>,
    resume: bool,
    stopped_after: Option<f64>,
}

fn env(vars: &[&str]) -> Option<String> {
    vars.iter()
        .find_map(|v| std::env::var(v).ok().filter(|s| !s.is_empty()))
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, Failure> {
        let mut parsed = Args {
            target: env(&["TETRALOMA_HPC_TARGET"]).unwrap_or_else(|| "local".to_owned()),
            run_id: env(&["TETRALOMA_BENCH_RUN_ID", "JOB_ID"]).unwrap_or_else(|| {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                format!("local-{now}")
            }),
            families: FunctionFamily::ALL.to_vec(),
            cells: CELLS.to_vec(),
            degrees: None,
            scalars: vec![Scalar::F32, Scalar::F64],
            sizes: None,
            strategies: None,
            skip: Vec::new(),
            launch_only: false,
            runs: CANDIDATE_RUNS,
            interleave: false,
            fallback_reason: None,
            vector_policy: None,
            out: None,
            resume: false,
            stopped_after: None,
        };
        while let Some(flag) = args.next() {
            if matches!(flag.as_str(), "--policy" | "--strategies") && parsed.strategies.is_some() {
                return Err("--policy and --strategies exclude each other".into());
            }
            match flag.as_str() {
                "--launch-only" => {
                    parsed.launch_only = true;
                    continue;
                }
                "--resume" => {
                    parsed.resume = true;
                    continue;
                }
                "--policy" => {
                    parsed.strategies = Some(vec![POLICY.to_owned()]);
                    continue;
                }
                "--interleave" => {
                    parsed.interleave = true;
                    continue;
                }
                _ => {}
            }
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--target" => parsed.target = value()?,
                "--run-id" => parsed.run_id = value()?,
                "--families" => parsed.families = list(&flag, &value()?, FunctionFamily::named)?,
                "--cells" => {
                    parsed.cells = list(&flag, &value()?, |name| {
                        CELLS
                            .into_iter()
                            .find(|c| format!("{c:?}").eq_ignore_ascii_case(name))
                    })?
                }
                "--degrees" => {
                    parsed.degrees = Some(list(&flag, &value()?, |v| {
                        v.parse::<u32>().ok().filter(|p| (1..=8).contains(p))
                    })?)
                }
                "--types" => {
                    parsed.scalars = list(&flag, &value()?, |v| {
                        Scalar::named(v).filter(|&s| s != Scalar::U32)
                    })?
                }
                "--sizes" => {
                    let mut sizes = list(&flag, &value()?, positive)?;
                    sizes.sort_unstable();
                    sizes.dedup();
                    parsed.sizes = Some(sizes);
                }
                "--strategies" => {
                    parsed.strategies = Some(list(&flag, &value()?, |v| {
                        let v = v.to_lowercase();
                        STRATEGIES.contains(&v.as_str()).then_some(v)
                    })?)
                }
                "--skip" => {
                    parsed.skip = list(&flag, &value()?, |v| {
                        let (family, strategy) = v.split_once(':')?;
                        let strategy = strategy.to_lowercase();
                        STRATEGIES
                            .contains(&strategy.as_str())
                            .then_some((FunctionFamily::named(family)?, strategy))
                    })?
                }
                "--runs" => {
                    parsed.runs = positive(&value()?).ok_or("--runs needs a positive integer")?
                }
                "--vector-policy" => {
                    let path = value()?;
                    let text =
                        std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                    let policy = FilePolicy::new(text).map_err(|e| format!("{path}: {e}"))?;
                    parsed.vector_policy = Some(policy);
                }
                "--fallback-reason" => parsed.fallback_reason = Some(value()?),
                "--out" => parsed.out = Some(PathBuf::from(value()?)),
                "--stopped-after" => {
                    let limit = positive(&value()?).ok_or("--stopped-after needs seconds")?;
                    parsed.stopped_after = Some(limit as f64);
                    parsed.resume = true;
                }
                _ => return Err(format!("unknown option {flag}").into()),
            }
        }
        if parsed.resume && parsed.out.is_none() {
            return Err("--resume and --stopped-after need --out".into());
        }
        Ok(parsed)
    }

    fn resolved_sizes(&self, class: tetraloma_device::DeviceClass) -> Vec<usize> {
        self.sizes.clone().unwrap_or_else(|| {
            if self.launch_only {
                vec![LAUNCH_SIZE]
            } else {
                default_sizes(class)
            }
        })
    }
}

fn list<T>(flag: &str, value: &str, item: impl Fn(&str) -> Option<T>) -> Result<Vec<T>, String> {
    let items: Option<Vec<T>> = value.split(',').map(|s| item(s.trim())).collect();
    items
        .filter(|items| !items.is_empty())
        .ok_or_else(|| format!("{flag}: cannot read '{value}'"))
}

fn positive(value: &str) -> Option<usize> {
    value.parse::<usize>().ok().filter(|&v| v > 0)
}

fn run(args: Args) -> Result<(), Failure> {
    if cfg!(debug_assertions) {
        eprintln!("function_sweep: debug build; record only release builds (--release)");
    }
    let mut written: Vec<Value> = Vec::new();
    let mut done = Vec::new();
    if let Some(path) = args.out.as_deref().filter(|p| args.resume && p.exists()) {
        written = read_records(path, |v| Ok(v.clone())).map_err(Failure::Run)?;
        done = read_records(path, FunctionRecord::from_json).map_err(Failure::Run)?;
    }
    let client = tetraloma_testing::test_client();
    let machine = Machine::new(&client);
    eprintln!(
        "function_sweep: {} on {} ({:?}, target {}, run {}, {}), cores {:?}, kernel cache {}",
        machine.backend,
        machine.device,
        machine.class,
        args.target,
        args.run_id,
        machine.commit,
        machine.cores,
        machine.kernel_cache
    );
    let options = FunctionOptions {
        interleave: args.interleave || (!args.launch_only && is_cpu(machine.class)),
        sizes: args.resolved_sizes(machine.class),
        target: args.target,
        run_id: args.run_id,
        families: args.families,
        cells: args.cells,
        degrees: args.degrees,
        scalars: args.scalars,
        strategies: args.strategies,
        skip: args.skip,
        launch_only: args.launch_only,
        runs: args.runs,
        vector_policy: args.vector_policy,
        fallback_reason: args.fallback_reason,
        done,
        stopped_after: args.stopped_after,
    };

    let mut write_error = None;
    let out = args.out.as_deref();
    let records = function_sweep(&client, &machine, &options, &mut |r| {
        eprintln!(
            "{} {} p={} {} {} (ran {}) n={} ({} cells × {}) v={} (ran {}): {}, median {:.3} ms \
             ({} calls a run), compile {:.3} s{}",
            r.family,
            r.cell,
            r.degree,
            r.scalar.name(),
            r.strategy,
            r.strategy_ran,
            r.nominal_points,
            r.cells,
            r.points_per_cell,
            r.vector_size,
            r.vector_size_ran,
            r.status,
            r.median_s * 1e3,
            r.calls_per_run,
            r.compile_s,
            match (r.check_error, r.check_tolerance) {
                (Some(e), Some(t)) => format!(", check {e:.1e} / {t:.1e}"),
                _ => String::new(),
            }
        );
        written.push(r.to_json());
        if let Some(path) = out
            && write_error.is_none()
        {
            write_error = write_records(path, &written).err();
        }
    })
    .map_err(Failure::Usage)?;
    if let Some(error) = write_error {
        return Err(Failure::Run(error));
    }
    if let Some(path) = out {
        write_records(path, &written).map_err(Failure::Run)?;
    } else {
        let values: Vec<Value> = records.iter().map(FunctionRecord::to_json).collect();
        let text = serde_json::to_string_pretty(&values).expect("JSON of records");
        println!("{text}");
    }
    Ok(())
}

fn annotate(mut args: impl Iterator<Item = String>) -> Result<(), Failure> {
    let mut load_dir = None;
    let mut commit_dir = None;
    let mut files = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--node-load" | "--commit-from" => {
                let dir = PathBuf::from(args.next().ok_or(format!("{arg} needs a value"))?);
                if arg == "--node-load" {
                    load_dir = Some(dir);
                } else {
                    commit_dir = Some(dir);
                }
            }
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}").into()),
            _ => files.push(PathBuf::from(arg)),
        }
    }
    if load_dir.is_none() && commit_dir.is_none() {
        return Err("annotate needs --node-load or --commit-from RESULTS_DIR".into());
    }
    if files.is_empty() {
        return Err("annotate needs at least one FILE".into());
    }
    let load = load_dir.map(|dir| NodeLoad::from_results_dir(&dir));
    if let Some(load) = &load {
        eprintln!(
            "function_sweep: node load before: {}; after: {}",
            load.before, load.after
        );
    }
    let commit = commit_dir
        .map(|dir| job_commit(&dir))
        .transpose()
        .map_err(Failure::Run)?;
    for file in files {
        if let Some(load) = &load {
            annotate_node_load(&file, load).map_err(Failure::Run)?;
        }
        if let Some(commit) = &commit {
            annotate_commit(&file, commit).map_err(Failure::Run)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tetraloma_device::DeviceClass;

    use super::*;

    fn args(list: &[&str]) -> Result<Args, Failure> {
        Args::parse(list.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn defaults_are_the_m15_protocol() {
        let parsed = args(&[]).ok().unwrap();
        assert_eq!(parsed.families, FunctionFamily::ALL);
        assert_eq!(parsed.cells, CELLS);
        assert_eq!(parsed.degrees, None);
        assert_eq!(parsed.scalars, [Scalar::F32, Scalar::F64]);
        assert_eq!(parsed.runs, CANDIDATE_RUNS);
        assert_eq!(parsed.strategies, None);
        assert_eq!(parsed.resolved_sizes(DeviceClass::Cpu), [1_000_000]);
        assert_eq!(
            parsed.resolved_sizes(DeviceClass::Gpu),
            [1_000_000, 10_000_000]
        );
        let launch = args(&["--launch-only"]).ok().unwrap();
        assert_eq!(launch.resolved_sizes(DeviceClass::Gpu), [LAUNCH_SIZE]);
    }

    #[test]
    fn filters_and_resume_flags_are_parsed() {
        let parsed = args(&[
            "--target",
            "locust",
            "--run-id",
            "m15",
            "--families",
            "functioneval,DOFTRANSFORM",
            "--cells",
            "triangle,Tetrahedron",
            "--degrees",
            "1,4,8",
            "--types",
            "f32",
            "--sizes",
            "10000000,1000000",
            "--strategies",
            "direct,shared",
            "--skip",
            "functioneval:cooperative",
            "--runs",
            "3",
            "--interleave",
            "--out",
            "out.json",
            "--stopped-after",
            "300",
        ])
        .ok()
        .unwrap();
        assert_eq!(parsed.target, "locust");
        assert_eq!(parsed.run_id, "m15");
        assert_eq!(
            parsed.families,
            [FunctionFamily::FunctionEval, FunctionFamily::DofTransform]
        );
        assert_eq!(parsed.cells, [CellType::Triangle, CellType::Tetrahedron]);
        assert_eq!(parsed.degrees, Some(vec![1, 4, 8]));
        assert_eq!(parsed.scalars, [Scalar::F32]);
        assert_eq!(
            parsed.resolved_sizes(DeviceClass::Cpu),
            [1_000_000, 10_000_000]
        );
        assert_eq!(
            parsed.strategies,
            Some(vec!["direct".to_owned(), "shared".to_owned()])
        );
        assert_eq!(
            parsed.skip,
            [(FunctionFamily::FunctionEval, "cooperative".to_owned())]
        );
        assert_eq!(parsed.runs, 3);
        assert!(parsed.interleave);
        assert!(parsed.resume);
        assert_eq!(parsed.stopped_after, Some(300.0));
    }

    #[test]
    fn bad_options_are_rejected() {
        for list in [
            &["--sizes"][..],
            &["--sizes", "0"],
            &["--families", "points"],
            &["--cells", "point"],
            &["--degrees", "0"],
            &["--degrees", "9"],
            &["--types", "u32"],
            &["--strategies", "fast"],
            &["--strategies", "policy"],
            &["--skip", "functioneval"],
            &["--skip", "functioneval:policy"],
            &["--resume"],
            &["--stopped-after", "0", "--out", "x.json"],
            &["--unknown"],
        ] {
            assert!(matches!(args(list), Err(Failure::Usage(_))), "{list:?}");
        }
    }
}
