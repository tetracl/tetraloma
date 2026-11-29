//! Compact-orbit symmetric simplex quadrature tables (degrees 1–30).
//!
//! Parses the committed plain-text tables under `tetraloma-refcell/tables/` without external
//! dependencies (preserving the `tetraloma-dims`-only dependency rule) and expands each symmetry
//! orbit once per cell type via [`OnceLock`].

use std::sync::OnceLock;

pub(crate) const MIN_DEGREE: u32 = 1;
pub(crate) const MAX_DEGREE: u32 = 30;

const TRIANGLE_TABLE: &str = include_str!("../tables/triangle.dat");
const TETRAHEDRON_TABLE: &str = include_str!("../tables/tetrahedron.dat");

type ExpandedTable = Vec<(Vec<f64>, Vec<f64>)>;

static TRIANGLE_RULES: OnceLock<ExpandedTable> = OnceLock::new();
static TETRAHEDRON_RULES: OnceLock<ExpandedTable> = OnceLock::new();

/// Expanded `(points, weights)` for the symmetric triangle rule of `degree` in `1..=30`.
pub(crate) fn triangle_rule(degree: u32) -> (Vec<f64>, Vec<f64>) {
    debug_assert!((MIN_DEGREE..=MAX_DEGREE).contains(&degree));
    let table = TRIANGLE_RULES.get_or_init(|| {
        parse_table(TRIANGLE_TABLE, false)
            .expect("committed triangle symmetric quadrature table must be valid")
    });
    table[(degree - MIN_DEGREE) as usize].clone()
}

/// Expanded `(points, weights)` for the symmetric tetrahedron rule of `degree` in `1..=30`.
pub(crate) fn tetrahedron_rule(degree: u32) -> (Vec<f64>, Vec<f64>) {
    debug_assert!((MIN_DEGREE..=MAX_DEGREE).contains(&degree));
    let table = TETRAHEDRON_RULES.get_or_init(|| {
        parse_table(TETRAHEDRON_TABLE, true)
            .expect("committed tetrahedron symmetric quadrature table must be valid")
    });
    table[(degree - MIN_DEGREE) as usize].clone()
}

fn parse_f64(tok: &str, lineno: usize) -> Result<f64, String> {
    let val: f64 = tok
        .parse()
        .map_err(|_| format!("line {lineno}: invalid float {tok:?}"))?;
    if !val.is_finite() {
        return Err(format!("line {lineno}: non-finite float {tok:?}"));
    }
    Ok(val)
}

fn parse_table(src: &str, is_tet: bool) -> Result<ExpandedTable, String> {
    let mut rules: ExpandedTable = Vec::with_capacity(MAX_DEGREE as usize);
    let mut expected_degree = MIN_DEGREE;

    for (idx, raw) in src.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let tag = parts
            .next()
            .ok_or_else(|| format!("line {lineno}: empty token stream"))?;

        if tag == "degree" {
            let deg_tok = parts
                .next()
                .ok_or_else(|| format!("line {lineno}: missing degree value"))?;
            if parts.next().is_some() {
                return Err(format!("line {lineno}: trailing tokens after degree"));
            }
            let deg: u32 = deg_tok
                .parse()
                .map_err(|_| format!("line {lineno}: invalid degree {deg_tok:?}"))?;
            if deg != expected_degree || deg > MAX_DEGREE {
                return Err(format!(
                    "line {lineno}: expected degree {expected_degree}, found {deg}"
                ));
            }
            rules.push((Vec::new(), Vec::new()));
            expected_degree += 1;
            continue;
        }

        let (points, weights) = rules
            .last_mut()
            .ok_or_else(|| format!("line {lineno}: orbit {tag:?} before first degree header"))?;

        let nums: Vec<f64> = parts
            .map(|t| parse_f64(t, lineno))
            .collect::<Result<_, _>>()?;

        if is_tet {
            expand_tetrahedron_orbit(tag, &nums, lineno, points, weights)?;
        } else {
            expand_triangle_orbit(tag, &nums, lineno, points, weights)?;
        }
    }

    if rules.len() != MAX_DEGREE as usize {
        return Err(format!(
            "expected {MAX_DEGREE} degrees, found {}",
            rules.len()
        ));
    }
    for (i, (_, w)) in rules.iter().enumerate() {
        if w.is_empty() {
            return Err(format!("degree {} has no orbits", i + 1));
        }
    }
    Ok(rules)
}

fn expand_triangle_orbit(
    tag: &str,
    nums: &[f64],
    lineno: usize,
    points: &mut Vec<f64>,
    weights: &mut Vec<f64>,
) -> Result<(), String> {
    const AREA: f64 = 0.5;
    match (tag, nums) {
        ("S1", &[w]) => {
            points.extend_from_slice(&[1.0 / 3.0, 1.0 / 3.0]);
            weights.push(w * AREA);
        }
        ("S21", &[a, w]) => {
            let b = 1.0 - 2.0 * a;
            let scaled = w * AREA;
            for pos in 0..3 {
                let mut bary = [a; 3];
                bary[pos] = b;
                points.extend_from_slice(&[bary[1], bary[2]]);
                weights.push(scaled);
            }
        }
        ("S111", &[a, b, w]) => {
            let vals = [a, b, 1.0 - a - b];
            let scaled = w * AREA;
            for i0 in 0..3 {
                for i1 in 0..3 {
                    if i1 == i0 {
                        continue;
                    }
                    let i2 = 3 - i0 - i1;
                    points.extend_from_slice(&[vals[i1], vals[i2]]);
                    weights.push(scaled);
                }
            }
        }
        _ => {
            return Err(format!(
                "line {lineno}: invalid triangle orbit {tag:?} with {} numbers",
                nums.len()
            ));
        }
    }
    Ok(())
}

fn expand_tetrahedron_orbit(
    tag: &str,
    nums: &[f64],
    lineno: usize,
    points: &mut Vec<f64>,
    weights: &mut Vec<f64>,
) -> Result<(), String> {
    const VOLUME: f64 = 1.0 / 6.0;
    match (tag, nums) {
        ("S1", &[w]) => {
            points.extend_from_slice(&[0.25, 0.25, 0.25]);
            weights.push(w * VOLUME);
        }
        ("S31", &[a, w]) => {
            let b = 1.0 - 3.0 * a;
            let scaled = w * VOLUME;
            for pos in 0..4 {
                let mut bary = [a; 4];
                bary[pos] = b;
                points.extend_from_slice(&[bary[1], bary[2], bary[3]]);
                weights.push(scaled);
            }
        }
        ("S22", &[a, w]) => {
            let b = 0.5 - a;
            let scaled = w * VOLUME;
            for j0 in 0..4 {
                for j1 in (j0 + 1)..4 {
                    let mut bary = [a; 4];
                    bary[j0] = b;
                    bary[j1] = b;
                    points.extend_from_slice(&[bary[1], bary[2], bary[3]]);
                    weights.push(scaled);
                }
            }
        }
        ("S211", &[a, b, w]) => {
            let c = 1.0 - 2.0 * a - b;
            let scaled = w * VOLUME;
            for pos_b in 0..4 {
                for pos_c in 0..4 {
                    if pos_c == pos_b {
                        continue;
                    }
                    let mut bary = [a; 4];
                    bary[pos_b] = b;
                    bary[pos_c] = c;
                    points.extend_from_slice(&[bary[1], bary[2], bary[3]]);
                    weights.push(scaled);
                }
            }
        }
        ("S1111", &[a, b, c, w]) => {
            let vals = [a, b, c, 1.0 - a - b - c];
            let scaled = w * VOLUME;
            for i0 in 0..4 {
                for i1 in 0..4 {
                    if i1 == i0 {
                        continue;
                    }
                    for i2 in 0..4 {
                        if i2 == i0 || i2 == i1 {
                            continue;
                        }
                        let i3 = 6 - i0 - i1 - i2;
                        points.extend_from_slice(&[vals[i1], vals[i2], vals[i3]]);
                        weights.push(scaled);
                    }
                }
            }
        }
        _ => {
            return Err(format!(
                "line {lineno}: invalid tetrahedron orbit {tag:?} with {} numbers",
                nums.len()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_expansion_counts_and_volumes() {
        for degree in MIN_DEGREE..=MAX_DEGREE {
            let (tp, tw) = triangle_rule(degree);
            assert_eq!(tp.len(), 2 * tw.len());
            assert!((tw.iter().sum::<f64>() - 0.5).abs() <= 1e-14);

            let (ep, ew) = tetrahedron_rule(degree);
            assert_eq!(ep.len(), 3 * ew.len());
            assert!((ew.iter().sum::<f64>() - 1.0 / 6.0).abs() <= 1e-14);
        }
    }

    #[test]
    fn parser_rejects_malformed_tables() {
        assert!(parse_table("S1 1.0\n", false).is_err());
        assert!(parse_table("degree 2\nS1 1.0\n", false).is_err());
        assert!(parse_table("degree 1\nS99 1.0\n", false).is_err());
        assert!(parse_table("degree 1\nS21 0.1\n", false).is_err());
        assert!(parse_table("degree 1\nS1 NaN\n", false).is_err());
        assert!(parse_table("degree 1\nS1 1.0\n", true).is_err()); // missing degrees 2..=30
    }
}
