//! Writes the `[Cpu]` sections of the three policy files and the M26 sections of
//! `docs/perf/vectorization.md` and `docs/perf/high-order.md` from the records
//! `docs/perf/data/m26-cpu-*.json` (ADR-0106; `tetraloma_bench::native`). The `[Gpu]` sections and
//! everything outside the M26 markers stay as they are.
//!
//! ```text
//! cargo run -p tetraloma-bench --bin native_report -- [--data DIR] [--check]
//! cargo run -p tetraloma-bench --bin native_report -- --vector-policy FILE [--data DIR]
//! ```
//!
//! - `--data`: the records, default `docs/perf/data/`;
//! - `--check`: writes nothing, and fails if a file differs from what it would write;
//! - `--vector-policy`: only the vector policy, from the grid records alone, into FILE: the policy
//!   the degree and function sweeps run under (`scripts/bench/m26-cpu.sh --policy`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tetraloma_bench::native::{
    BEGIN_MARKER, DegreeChoice, END_MARKER, VectorChoice, function_toml, load_comparison,
    load_grid, render_degree, render_vector,
};
use tetraloma_bench::report::splice_between;

const USAGE: &str = "usage: native_report [--data DIR] [--check | --vector-policy FILE]";

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("native_report: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut data = root.join("docs/perf/data");
    let (mut check, mut only) = (false, None);
    while let Some(flag) = args.next() {
        let mut value = || {
            let value = args.next().map(PathBuf::from);
            value.ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
        };
        match flag.as_str() {
            "--data" => data = value()?,
            "--vector-policy" => only = Some(value()?),
            "--check" => check = true,
            _ => return Err(format!("unknown argument {flag}\n{USAGE}")),
        }
    }
    if check && only.is_some() {
        return Err(USAGE.to_owned());
    }
    let read =
        |path: &Path| std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()));
    let write = |path: &Path, text: &str| {
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    };
    let grid = load_grid(&data)?;
    let vector = VectorChoice::new(&grid)?;
    let live = root.join("tetraloma-device/vector-policy.toml");
    if let Some(path) = only {
        return write(&path, &vector.to_toml(&read(&live)?)?);
    }
    let records = load_comparison(&data)?;
    let degree = DegreeChoice::new(&records)?;
    let mut files = vec![(live.clone(), vector.to_toml(&read(&live)?)?)];
    let geometry = root.join("tetraloma-geometry/degree-policy.toml");
    files.push((geometry.clone(), degree.to_toml(&read(&geometry)?)?));
    let function = root.join("tetraloma-function/degree-policy.toml");
    files.push((function.clone(), function_toml(&read(&function)?)?));
    for (name, section) in [
        ("vectorization.md", render_vector(&vector, &grid, &records)?),
        ("high-order.md", render_degree(&degree, &records)?),
    ] {
        let path = root.join("docs/perf").join(name);
        let text = splice_between(&read(&path)?, BEGIN_MARKER, END_MARKER, "M26", &section);
        files.push((path, text.map_err(|e| format!("{name}: {e}"))?));
    }
    for (path, text) in files {
        if read(&path)? == text {
            continue;
        }
        if check {
            return Err(format!("{} is not up to date", path.display()));
        }
        write(&path, &text)?;
        eprintln!("native_report: wrote {}", path.display());
    }
    Ok(())
}
