//! Integration tests for the `tetraloma-defelement-verify` CLI bridge.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use tetraloma_dims::CellType;
use tetraloma_element::{Element, ElementKey, Family, Variant};
use tetraloma_refcell::NodeFamily;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_tetraloma-defelement-verify")
}

fn run_bytes(args: &[&str], stdin_data: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(bin());
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("failed to spawn binary");
    if let Some(data) = stdin_data {
        child
            .stdin
            .take()
            .expect("stdin piped")
            .write_all(data)
            .expect("write stdin");
    }
    child.wait_with_output().expect("wait for binary")
}

fn run(args: &[&str], stdin_data: Option<&str>) -> Output {
    run_bytes(args, stdin_data.map(str::as_bytes))
}

#[test]
fn prints_version_matching_workspace() {
    let manifest_path = format!("{}/../../Cargo.toml", env!("CARGO_MANIFEST_DIR"));
    let root_manifest = std::fs::read_to_string(&manifest_path).expect("read root Cargo.toml");
    let mut in_workspace_pkg = false;
    let mut workspace_version = None;
    for line in root_manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_workspace_pkg = trimmed == "[workspace.package]";
        } else if in_workspace_pkg && let Some(rest) = trimmed.strip_prefix("version") {
            let val = rest.trim().strip_prefix('=').expect("version =").trim();
            workspace_version = Some(val.trim_matches('"').to_owned());
            break;
        }
    }
    let workspace_version =
        workspace_version.expect("[workspace.package] version in root Cargo.toml");
    assert_eq!(env!("CARGO_PKG_VERSION"), workspace_version);

    for flag in ["--version", "-V"] {
        let out = run(&[flag], None);
        assert!(
            out.status.success(),
            "flag {flag} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(stdout.trim(), workspace_version);
    }

    let help = run(&["--help"], None);
    assert!(help.status.success());
    assert!(String::from_utf8(help.stdout).unwrap().contains("Usage:"));

    let bad_help = run(&["--help", "extra"], None);
    assert_eq!(bad_help.status.code(), Some(2));
}

#[test]
fn entity_dofs_lagrange_triangle_p2() {
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "Lagrange",
            "--cell",
            "triangle",
            "--degree",
            "2",
            "--variant",
            "equispaced",
        ],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(stdout.trim(), "[[[0],[1],[2]],[[3],[4],[5]],[[]]]");
}

#[test]
fn entity_dofs_discontinuous_lagrange_variants() {
    // p = 0 equispaced: single cell-interior DOF on tetrahedron.
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "Lagrange",
            "--cell",
            "tetrahedron",
            "--degree",
            "0",
            "--variant",
            "equispaced",
        ],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        stdout.trim(),
        "[[[],[],[],[]],[[],[],[],[],[],[]],[[],[],[],[]],[[0]]]"
    );

    // Legendre p = 1 pyramid: 5 DOFs, all in cell interior.
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "Lagrange",
            "--cell",
            "pyramid",
            "--degree",
            "1",
            "--variant",
            "legendre",
        ],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        stdout.trim(),
        "[[[],[],[],[],[]],[[],[],[],[],[],[],[],[]],[[],[],[],[],[]],[[0,1,2,3,4]]]"
    );
}

#[test]
fn entity_dofs_n1curl_and_rt_match_crate() {
    // Hard-coded DefElement layout check: N1curl triangle p = 1 has 1 DOF on each of the 3 edges.
    let n1_tri = run(
        &[
            "entity-dofs",
            "--family",
            "N1curl",
            "--cell",
            "triangle",
            "--degree",
            "1",
            "--variant",
            "legendre",
        ],
        None,
    );
    assert!(
        n1_tri.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&n1_tri.stderr)
    );
    assert_eq!(
        String::from_utf8(n1_tri.stdout).unwrap().trim(),
        "[[[],[],[]],[[0],[1],[2]],[[]]]"
    );

    let cases = [
        ("N1curl", Family::N1curl, "triangle", CellType::Triangle, 1),
        (
            "N1curl",
            Family::N1curl,
            "quadrilateral",
            CellType::Quadrilateral,
            2,
        ),
        (
            "RaviartThomas",
            Family::RaviartThomas,
            "tetrahedron",
            CellType::Tetrahedron,
            1,
        ),
        (
            "RaviartThomas",
            Family::RaviartThomas,
            "hexahedron",
            CellType::Hexahedron,
            1,
        ),
    ];
    for (fam_str, family, cell_str, cell, degree) in cases {
        let out = run(
            &[
                "entity-dofs",
                "--family",
                fam_str,
                "--cell",
                cell_str,
                "--degree",
                &degree.to_string(),
                "--variant",
                "legendre",
            ],
            None,
        );
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let el = Element::get(ElementKey {
            family,
            cell,
            degree,
            variant: Variant::Legendre,
        })
        .unwrap();
        let td = tetraloma_refcell::tdim(cell);
        let mut expected = String::from("[");
        for d in 0..=td {
            if d > 0 {
                expected.push(',');
            }
            expected.push('[');
            let n = tetraloma_refcell::num_sub_entities(cell, d);
            for e in 0..n {
                if e > 0 {
                    expected.push(',');
                }
                expected.push('[');
                for (i, &dof) in el.entity_dofs(d, e).iter().enumerate() {
                    if i > 0 {
                        expected.push(',');
                    }
                    expected.push_str(&dof.to_string());
                }
                expected.push(']');
            }
            expected.push(']');
        }
        expected.push(']');
        assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), expected);
    }
}

#[test]
fn tabulate_transposes_vector_element_to_defelement_layout() {
    // N1curl on triangle, p = 1: value_size = 2, dim = 3.
    let pts = [0.25_f64, 0.25, 0.1, 0.7, 0.0, 0.5];
    let stdin = "3 2\n0.25 0.25\n0.1 0.7\n0.0 0.5\n";
    let out = run(
        &[
            "tabulate",
            "--family",
            "N1curl",
            "--cell",
            "triangle",
            "--degree",
            "1",
            "--variant",
            "legendre",
        ],
        Some(stdin),
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let mut tokens = stdout.split_whitespace();
    let n_pts: usize = tokens.next().unwrap().parse().unwrap();
    let value_size: usize = tokens.next().unwrap().parse().unwrap();
    let dim: usize = tokens.next().unwrap().parse().unwrap();
    assert_eq!((n_pts, value_size, dim), (3, 2, 3));

    let parsed: Vec<f64> = tokens.map(|t| t.parse::<f64>().unwrap()).collect();
    assert_eq!(parsed.len(), n_pts * value_size * dim);

    let el = Element::get(ElementKey {
        family: Family::N1curl,
        cell: CellType::Triangle,
        degree: 1,
        variant: Variant::Legendre,
    })
    .unwrap();
    let tab = el.tabulate(&pts, 0).unwrap();
    for p in 0..n_pts {
        for c in 0..value_size {
            for b in 0..dim {
                // DefElement layout: [point][component][basis]
                let got = parsed[(p * value_size + c) * dim + b];
                // tetraloma layout: [point][basis][component]
                let want = tab.values[(p * dim + b) * value_size + c];
                assert_eq!(
                    got, want,
                    "mismatch at (p={p}, c={c}, b={b}): got {got}, want {want}"
                );
            }
        }
    }
}

#[test]
fn tabulate_handles_zero_points() {
    let out = run(
        &[
            "tabulate",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "2",
            "--variant",
            "gll",
        ],
        Some("0 1\n"),
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(stdout.trim(), "0 1 3");
}

#[test]
fn exit_codes_for_unsupported_and_invalid_inputs() {
    // Unsupported element (pyramid GLL) -> exit code 3.
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "Lagrange",
            "--cell",
            "pyramid",
            "--degree",
            "2",
            "--variant",
            "gll",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(3));

    // Unsupported element (N1curl degree 0) -> exit code 3.
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "N1curl",
            "--cell",
            "triangle",
            "--degree",
            "0",
            "--variant",
            "legendre",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(3));

    // Invalid CLI flag -> exit code 2.
    let out = run(&["entity-dofs", "--bogus"], None);
    assert_eq!(out.status.code(), Some(2));

    // Wrong tdim on stdin -> exit code 2.
    let out = run(
        &[
            "tabulate",
            "--family",
            "Lagrange",
            "--cell",
            "triangle",
            "--degree",
            "1",
            "--variant",
            "equispaced",
        ],
        Some("1 3\n0.0 0.0 0.0\n"),
    );
    assert_eq!(out.status.code(), Some(2));

    // Non-finite coordinate on stdin -> exit code 2.
    let out = run(
        &[
            "tabulate",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "1",
            "--variant",
            "equispaced",
        ],
        Some("1 1\nNaN\n"),
    );
    assert_eq!(out.status.code(), Some(2));

    // Extra trailing tokens on stdin -> exit code 2.
    let out = run(
        &[
            "tabulate",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "1",
            "--variant",
            "equispaced",
        ],
        Some("1 1\n0.5 0.6\n"),
    );
    assert_eq!(out.status.code(), Some(2));

    // Malformed huge point counts on stdin -> exit code 2 (no capacity-overflow panic or OOM).
    for huge in [
        "2000000000000000000 1\n0.5\n",
        "1000000000000000000 1\n0.5\n",
    ] {
        let out = run(
            &[
                "tabulate",
                "--family",
                "Lagrange",
                "--cell",
                "interval",
                "--degree",
                "1",
                "--variant",
                "equispaced",
            ],
            Some(huge),
        );
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
    }

    // Duplicate flag -> exit code 2.
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "Lagrange",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "1",
            "--variant",
            "equispaced",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(2));

    // Missing required flag -> exit code 2.
    let out = run(
        &[
            "entity-dofs",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "1",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(2));

    // Invalid UTF-8 bytes on stdin -> exit code 2 (malformed stdin, not internal error 1).
    let out = run_bytes(
        &[
            "tabulate",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "1",
            "--variant",
            "equispaced",
        ],
        Some(b"1 1\n\xff\n"),
    );
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
}

#[test]
fn tabulate_scalar_lagrange_matches_crate() {
    let pts = [0.0_f64, 0.5, 1.0];
    let out = run(
        &[
            "tabulate",
            "--family",
            "Lagrange",
            "--cell",
            "interval",
            "--degree",
            "2",
            "--variant",
            "equispaced",
        ],
        Some("3 1\n0.0\n0.5\n1.0\n"),
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let mut tokens = stdout.split_whitespace();
    assert_eq!(tokens.next().unwrap(), "3");
    assert_eq!(tokens.next().unwrap(), "1");
    assert_eq!(tokens.next().unwrap(), "3");
    let got: Vec<f64> = tokens.map(|t| t.parse().unwrap()).collect();

    let el = Element::get(ElementKey {
        family: Family::Lagrange,
        cell: CellType::Interval,
        degree: 2,
        variant: Variant::Nodal(NodeFamily::Equispaced),
    })
    .unwrap();
    let tab = el.tabulate(&pts, 0).unwrap();
    assert_eq!(got.len(), tab.values.len());
    assert_eq!(got, tab.values);
}
