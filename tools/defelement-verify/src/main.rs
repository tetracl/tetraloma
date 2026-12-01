//! CLI bridge exposing `tetraloma-element` to DefElement's `verify.py`.
//!
//! Exit codes:
//! - `0`: success
//! - `1`: unexpected I/O or element-construction failure
//! - `2`: invalid command-line arguments or malformed stdin
//! - `3`: unsupported element key (`ElementError::Unsupported`)

use std::env;
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

use tetraloma_dims::CellType;
use tetraloma_element::{Element, ElementError, ElementKey, Family, Variant};
use tetraloma_refcell::{NodeFamily, num_sub_entities, tdim};

const EXIT_INTERNAL: u8 = 1;
const EXIT_USAGE: u8 = 2;
const EXIT_UNSUPPORTED: u8 = 3;

const USAGE: &str = "\
Usage:
  tetraloma-defelement-verify --version
  tetraloma-defelement-verify entity-dofs --family <F> --cell <C> --degree <P> --variant <V>
  tetraloma-defelement-verify tabulate    --family <F> --cell <C> --degree <P> --variant <V>

Options:
  --family <F>   Lagrange | N1curl | RaviartThomas
  --cell <C>     interval | triangle | quadrilateral | tetrahedron | hexahedron | prism | pyramid
  --degree <P>   non-negative integer superdegree
  --variant <V>  equispaced | gll | legendre
";

#[derive(Clone, Copy)]
enum Command {
    EntityDofs,
    Tabulate,
}

struct CliError {
    code: u8,
    message: String,
}

impl CliError {
    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: EXIT_USAGE,
            message: msg.into(),
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            code: EXIT_INTERNAL,
            message: msg.into(),
        }
    }

    fn from_element(err: ElementError) -> Self {
        match err {
            ElementError::Unsupported { .. } => Self {
                code: EXIT_UNSUPPORTED,
                message: err.to_string(),
            },
            other => Self {
                code: EXIT_INTERNAL,
                message: other.to_string(),
            },
        }
    }
}

fn parse_family(s: &str) -> Result<Family, CliError> {
    match s {
        "Lagrange" => Ok(Family::Lagrange),
        "N1curl" => Ok(Family::N1curl),
        "RaviartThomas" => Ok(Family::RaviartThomas),
        other => Err(CliError::usage(format!("unknown family '{other}'"))),
    }
}

fn parse_cell(s: &str) -> Result<CellType, CliError> {
    match s {
        "interval" => Ok(CellType::Interval),
        "triangle" => Ok(CellType::Triangle),
        "quadrilateral" => Ok(CellType::Quadrilateral),
        "tetrahedron" => Ok(CellType::Tetrahedron),
        "hexahedron" => Ok(CellType::Hexahedron),
        "prism" => Ok(CellType::Prism),
        "pyramid" => Ok(CellType::Pyramid),
        other => Err(CliError::usage(format!("unknown cell '{other}'"))),
    }
}

fn parse_variant(s: &str) -> Result<Variant, CliError> {
    match s {
        "equispaced" => Ok(Variant::Nodal(NodeFamily::Equispaced)),
        "gll" => Ok(Variant::Nodal(NodeFamily::Gll)),
        "legendre" => Ok(Variant::Legendre),
        other => Err(CliError::usage(format!("unknown variant '{other}'"))),
    }
}

fn parse_key(args: &[String]) -> Result<ElementKey, CliError> {
    let mut family: Option<Family> = None;
    let mut cell: Option<CellType> = None;
    let mut degree: Option<u32> = None;
    let mut variant: Option<Variant> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, CliError> {
            args.get(idx)
                .map(String::as_str)
                .ok_or_else(|| CliError::usage(format!("missing value for {flag}")))
        };
        match flag {
            "--family" => {
                if family.is_some() {
                    return Err(CliError::usage("duplicate --family flag"));
                }
                family = Some(parse_family(next(i + 1)?)?);
                i += 2;
            }
            "--cell" => {
                if cell.is_some() {
                    return Err(CliError::usage("duplicate --cell flag"));
                }
                cell = Some(parse_cell(next(i + 1)?)?);
                i += 2;
            }
            "--degree" => {
                if degree.is_some() {
                    return Err(CliError::usage("duplicate --degree flag"));
                }
                let raw = next(i + 1)?;
                let parsed = raw
                    .parse::<u32>()
                    .map_err(|_| CliError::usage(format!("invalid degree '{raw}'")))?;
                degree = Some(parsed);
                i += 2;
            }
            "--variant" => {
                if variant.is_some() {
                    return Err(CliError::usage("duplicate --variant flag"));
                }
                variant = Some(parse_variant(next(i + 1)?)?);
                i += 2;
            }
            other => return Err(CliError::usage(format!("unknown argument '{other}'"))),
        }
    }

    Ok(ElementKey {
        family: family.ok_or_else(|| CliError::usage("missing --family"))?,
        cell: cell.ok_or_else(|| CliError::usage("missing --cell"))?,
        degree: degree.ok_or_else(|| CliError::usage("missing --degree"))?,
        variant: variant.ok_or_else(|| CliError::usage("missing --variant"))?,
    })
}

fn write_entity_dofs(el: &Element, cell: CellType) -> Result<(), CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let td = tdim(cell);
    write!(out, "[").map_err(|e| CliError::internal(e.to_string()))?;
    for d in 0..=td {
        if d > 0 {
            write!(out, ",").map_err(|e| CliError::internal(e.to_string()))?;
        }
        write!(out, "[").map_err(|e| CliError::internal(e.to_string()))?;
        for e in 0..num_sub_entities(cell, d) {
            if e > 0 {
                write!(out, ",").map_err(|e| CliError::internal(e.to_string()))?;
            }
            write!(out, "[").map_err(|e| CliError::internal(e.to_string()))?;
            for (idx, &dof) in el.entity_dofs(d, e).iter().enumerate() {
                if idx > 0 {
                    write!(out, ",").map_err(|e| CliError::internal(e.to_string()))?;
                }
                write!(out, "{dof}").map_err(|e| CliError::internal(e.to_string()))?;
            }
            write!(out, "]").map_err(|e| CliError::internal(e.to_string()))?;
        }
        write!(out, "]").map_err(|e| CliError::internal(e.to_string()))?;
    }
    writeln!(out, "]").map_err(|e| CliError::internal(e.to_string()))?;
    out.flush().map_err(|e| CliError::internal(e.to_string()))
}

fn read_points(expected_tdim: usize) -> Result<(usize, Vec<f64>), CliError> {
    let mut raw_bytes = Vec::new();
    io::stdin()
        .read_to_end(&mut raw_bytes)
        .map_err(|e| CliError::internal(format!("failed to read stdin: {e}")))?;
    let input =
        String::from_utf8(raw_bytes).map_err(|_| CliError::usage("stdin is not valid UTF-8"))?;

    let mut tokens = input.split_whitespace();
    let n_points_raw = tokens
        .next()
        .ok_or_else(|| CliError::usage("stdin missing point count"))?;
    let tdim_raw = tokens
        .next()
        .ok_or_else(|| CliError::usage("stdin missing topological dimension"))?;

    let n_points = n_points_raw
        .parse::<usize>()
        .map_err(|_| CliError::usage(format!("invalid point count '{n_points_raw}'")))?;
    let in_tdim = tdim_raw
        .parse::<usize>()
        .map_err(|_| CliError::usage(format!("invalid topological dimension '{tdim_raw}'")))?;

    if in_tdim != expected_tdim {
        return Err(CliError::usage(format!(
            "stdin tdim {in_tdim} does not match cell tdim {expected_tdim}"
        )));
    }

    let expected_floats = n_points
        .checked_mul(expected_tdim)
        .ok_or_else(|| CliError::usage("point count overflow"))?;

    // Bound initial reservation by stdin length so a malformed header with a huge point count
    // cannot trigger capacity overflow or OOM before token-count validation returns exit code 2.
    let mut points = Vec::with_capacity(expected_floats.min(input.len() / 2 + 1));
    for raw in tokens {
        let val = raw
            .parse::<f64>()
            .map_err(|_| CliError::usage(format!("invalid coordinate '{raw}'")))?;
        if !val.is_finite() {
            return Err(CliError::usage(format!("non-finite coordinate '{raw}'")));
        }
        points.push(val);
    }

    if points.len() != expected_floats {
        return Err(CliError::usage(format!(
            "expected {expected_floats} coordinates for {n_points} points in {expected_tdim}D, got {}",
            points.len()
        )));
    }

    Ok((n_points, points))
}

fn write_tabulation(el: &Element, cell: CellType) -> Result<(), CliError> {
    let expected_tdim = tdim(cell);
    let (n_points, points) = read_points(expected_tdim)?;

    let value_size = el.reference_value_size();
    let dim = el.dim();

    let tab = if n_points == 0 {
        None
    } else {
        let t = el.tabulate(&points, 0).map_err(CliError::from_element)?;
        debug_assert_eq!(t.num_points, n_points);
        debug_assert_eq!(t.value_size, value_size);
        debug_assert_eq!(t.dim, dim);
        Some(t)
    };

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    writeln!(out, "{n_points} {value_size} {dim}")
        .map_err(|e| CliError::internal(e.to_string()))?;

    let Some(tab) = tab else {
        return out.flush().map_err(|e| CliError::internal(e.to_string()));
    };

    // Transpose tetraloma's [point][basis][component] layout to DefElement's
    // [point][component][basis] layout.
    for p in 0..n_points {
        let mut first = true;
        for c in 0..value_size {
            for b in 0..dim {
                if !first {
                    write!(out, " ").map_err(|e| CliError::internal(e.to_string()))?;
                }
                first = false;
                let v = tab.values[(p * dim + b) * value_size + c];
                write!(out, "{v:.17e}").map_err(|e| CliError::internal(e.to_string()))?;
            }
        }
        writeln!(out).map_err(|e| CliError::internal(e.to_string()))?;
    }
    out.flush().map_err(|e| CliError::internal(e.to_string()))
}

fn run(args: &[String]) -> Result<(), CliError> {
    let Some(first) = args.first().map(String::as_str) else {
        return Err(CliError::usage(format!("missing subcommand\n{USAGE}")));
    };

    match first {
        "--version" | "-V" => {
            if args.len() != 1 {
                return Err(CliError::usage("--version takes no extra arguments"));
            }
            println!("{}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "--help" | "-h" => {
            if args.len() != 1 {
                return Err(CliError::usage("--help takes no extra arguments"));
            }
            print!("{USAGE}");
            Ok(())
        }
        "entity-dofs" | "tabulate" => {
            let cmd = if first == "entity-dofs" {
                Command::EntityDofs
            } else {
                Command::Tabulate
            };
            let key = parse_key(&args[1..])?;
            let el = Element::get(key).map_err(CliError::from_element)?;
            match cmd {
                Command::EntityDofs => write_entity_dofs(&el, key.cell),
                Command::Tabulate => write_tabulation(&el, key.cell),
            }
        }
        other => Err(CliError::usage(format!(
            "unknown subcommand '{other}'\n{USAGE}"
        ))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("tetraloma-defelement-verify: {}", err.message);
            ExitCode::from(err.code)
        }
    }
}
