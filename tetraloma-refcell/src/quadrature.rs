//! Quadrature rules on the reference cells (docs/design.md, "Tabulation and quadrature").

use tetraloma_dims::CellType;

use crate::RefCellError;
use crate::jacobi::{gauss_jacobi, gll_rule};
use crate::symmetric;

const GAUSS_MAX_DEGREE: u32 = 60;
const GLL_MAX_DEGREE: u32 = 79;

// Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
/// The family of quadrature rule requested from [`quadrature_rule`].
///
/// The enum is `#[non_exhaustive]`, so a `match` on it needs a `_` arm. See [Quadrature rules]
/// for the cell types, degree ranges and properties of each family.
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::{QuadratureType, quadrature_rule};
///
/// // On a degree-4 triangle, `Default` picks the 6-point symmetric rule rather than 9-point Gauss.
/// let sym = quadrature_rule(CellType::Triangle, 4, QuadratureType::Default)?;
/// let gauss = quadrature_rule(CellType::Triangle, 4, QuadratureType::Gauss)?;
/// assert_eq!((sym.weights.len(), gauss.weights.len()), (6, 9));
/// # Ok::<(), tetraloma_refcell::RefCellError>(())
/// ```
///
/// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuadratureType {
    /// The recommended rule for the cell and degree: [`Symmetric`](Self::Symmetric) on triangles
    /// and tetrahedra for degrees 1–30, and [`Gauss`](Self::Gauss) otherwise (degrees 0–60 on
    /// every cell).
    #[default]
    Default,
    /// Tensor Gauss–Legendre on intervals, quadrilaterals and hexahedra; collapsed Gauss–Jacobi
    /// on triangles, tetrahedra and pyramids; triangle times interval on prisms (degrees 0–60 on
    /// all eight cell types).
    Gauss,
    /// Fully symmetric, positive-interior rules on triangles and tetrahedra (and the single-point
    /// rule on points), for degrees 1–30.
    Symmetric,
    /// Tensor Gauss–Lobatto–Legendre rules on intervals, quadrilaterals and hexahedra (and the
    /// single-point rule on points), for degrees 0–79 (`n = ⌈(degree + 3) / 2⌉` ∈ 2–41 points per
    /// direction, exact to degree 2n − 3). Points include the cell boundary.
    GaussLobatto,
}

// Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
/// A quadrature rule of type `kind` on `cell`, exact for polynomials of degree `degree`.
///
/// Supported cells and degree ranges by [`QuadratureType`]:
///
/// - [`QuadratureType::Default`]: degrees 0–60 on all eight cells (`Symmetric` on triangles and
///   tetrahedra for degrees 1–30, `Gauss` for degree 0, degrees 31–60, and all other cells).
/// - [`QuadratureType::Gauss`]: degrees 0–60 on all eight cells, matching [`gauss_rule`].
/// - [`QuadratureType::Symmetric`]: degrees 1–30 on triangles, tetrahedra and points; strictly
///   interior points, positive weights, invariant under every vertex permutation of the simplex.
/// - [`QuadratureType::GaussLobatto`]: degrees 0–79 on intervals, quadrilaterals, hexahedra and
///   points (`n = ⌈(degree + 3) / 2⌉` ∈ 2–41 points per direction, exact to degree 2n − 3);
///   positive weights, points include the boundary, ordered with the first coordinate fastest.
///
/// On [`CellType::Point`], every supported `kind` and `degree` returns one point with empty
/// coordinates and weight 1. See [Quadrature rules].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::{QuadratureType, RefCellError, quadrature_rule};
///
/// // 3-point Gauss–Lobatto rule on the interval (exact to degree 3): endpoints 0, 1 and 1/2.
/// let gll = quadrature_rule(CellType::Interval, 3, QuadratureType::GaussLobatto)?;
/// assert_eq!(gll.points, [0.0, 0.5, 1.0]);
/// assert!((gll.weights[0] - 1.0 / 6.0).abs() < 1e-15);
/// assert!((gll.weights[1] - 2.0 / 3.0).abs() < 1e-15);
/// assert!((gll.weights[2] - 1.0 / 6.0).abs() < 1e-15);
///
/// // Unsupported cell–type and degree combinations return explicit errors.
/// assert_eq!(
///     quadrature_rule(CellType::Quadrilateral, 4, QuadratureType::Symmetric),
///     Err(RefCellError::UnsupportedQuadratureType {
///         cell: CellType::Quadrilateral,
///         kind: QuadratureType::Symmetric,
///     })
/// );
/// assert_eq!(
///     quadrature_rule(CellType::Triangle, 61, QuadratureType::Default),
///     Err(RefCellError::UnsupportedDegree { cell: CellType::Triangle, degree: 61 })
/// );
/// # Ok::<(), tetraloma_refcell::RefCellError>(())
/// ```
///
/// # Errors
///
/// Cell support for `kind` is checked before the degree range:
///
/// - [`RefCellError::UnsupportedQuadratureType`] if `kind` is not offered on `cell` (such as
///   `Symmetric` on a quadrilateral or `GaussLobatto` on a triangle).
/// - [`RefCellError::UnsupportedDegree`] if `degree` lies outside the supported range of `kind`.
///
/// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
pub fn quadrature_rule(
    cell: CellType,
    degree: u32,
    kind: QuadratureType,
) -> Result<QuadratureRule, RefCellError> {
    match kind {
        QuadratureType::Default => {
            if degree > GAUSS_MAX_DEGREE {
                return Err(RefCellError::UnsupportedDegree { cell, degree });
            }
            if matches!(cell, CellType::Triangle | CellType::Tetrahedron)
                && (symmetric::MIN_DEGREE..=symmetric::MAX_DEGREE).contains(&degree)
            {
                quadrature_rule(cell, degree, QuadratureType::Symmetric)
            } else {
                Ok(gauss_rule(cell, degree))
            }
        }
        QuadratureType::Gauss => {
            if degree > GAUSS_MAX_DEGREE {
                return Err(RefCellError::UnsupportedDegree { cell, degree });
            }
            Ok(gauss_rule(cell, degree))
        }
        QuadratureType::Symmetric => {
            if !matches!(
                cell,
                CellType::Point | CellType::Triangle | CellType::Tetrahedron
            ) {
                return Err(RefCellError::UnsupportedQuadratureType { cell, kind });
            }
            if !(symmetric::MIN_DEGREE..=symmetric::MAX_DEGREE).contains(&degree) {
                return Err(RefCellError::UnsupportedDegree { cell, degree });
            }
            let (points, weights) = match cell {
                CellType::Point => (Vec::new(), vec![1.0]),
                CellType::Triangle => symmetric::triangle_rule(degree),
                CellType::Tetrahedron => symmetric::tetrahedron_rule(degree),
                _ => unreachable!(),
            };
            Ok(QuadratureRule {
                cell,
                degree,
                points,
                weights,
            })
        }
        QuadratureType::GaussLobatto => {
            if !matches!(
                cell,
                CellType::Point
                    | CellType::Interval
                    | CellType::Quadrilateral
                    | CellType::Hexahedron
            ) {
                return Err(RefCellError::UnsupportedQuadratureType { cell, kind });
            }
            if degree > GLL_MAX_DEGREE {
                return Err(RefCellError::UnsupportedDegree { cell, degree });
            }
            let n = (degree + 3).div_ceil(2) as usize;
            let (points, weights) = match cell {
                CellType::Point => (Vec::new(), vec![1.0]),
                CellType::Interval => gll_rule(n),
                CellType::Quadrilateral => {
                    let g = gll_rule(n);
                    tensor(&[&g, &g], |p| p.to_vec())
                }
                CellType::Hexahedron => {
                    let g = gll_rule(n);
                    tensor(&[&g, &g, &g], |p| p.to_vec())
                }
                _ => unreachable!(),
            };
            Ok(QuadratureRule {
                cell,
                degree,
                points,
                weights,
            })
        }
    }
}

/// A quadrature rule on a reference cell, in f64.
///
/// The device rules of tetraloma (`QuadRule<F, TD>`) build on it. See [Quadrature rules].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::gauss_rule;
///
/// // Degree 3 on the quadrilateral: 2 × 2 tensor Gauss points of weight 1/4 each.
/// let rule = gauss_rule(CellType::Quadrilateral, 3);
/// assert_eq!((rule.cell, rule.degree), (CellType::Quadrilateral, 3));
/// assert_eq!(rule.weights.len(), 4);
/// assert!(rule.weights.iter().all(|w| (w - 0.25).abs() < 1e-14));
/// ```
///
/// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
#[derive(Clone, Debug, PartialEq)]
pub struct QuadratureRule {
    /// The cell type.
    pub cell: CellType,
    /// The degree of exactness.
    pub degree: u32,
    /// The points, flat and node-major with [`tdim`](crate::tdim) coordinates per point.
    pub points: Vec<f64>,
    /// One weight per point; they sum to the volume of the reference cell.
    pub weights: Vec<f64>,
}

/// A Gauss rule on `cell` that is exact for polynomials of degree `degree`.
///
/// Collapsed Gauss–Jacobi on triangles, tetrahedra and pyramids; tensor Gauss on quadrilaterals and
/// hexahedra; triangle times interval on prisms. On pyramids the rule is exact for the rationomials
/// of degree `degree` of the pyramid's Lagrange space. The point cell gets one point of weight 1.
/// See [Quadrature rules].
///
/// Exactness by cell: x^a y^b z^c with every exponent at most `degree` on intervals,
/// quadrilaterals and hexahedra; total degree at most `degree` on triangles and tetrahedra;
/// a + b ≤ `degree` and c ≤ `degree` on prisms. Every rule uses m = ⌊degree/2⌋ + 1 points
/// per direction, so the number of points is m^tdim. All points lie strictly inside the cell
/// and all weights are positive. Points are ordered with the first coordinate running fastest.
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::gauss_rule;
///
/// // A rule of degree 4 on the reference triangle integrates x² y² exactly: 2! 2! / 6! = 1/180.
/// let rule = gauss_rule(CellType::Triangle, 4);
/// assert_eq!(rule.points.len(), 2 * rule.weights.len());
/// let integral: f64 = rule
///     .points
///     .chunks_exact(2)
///     .zip(&rule.weights)
///     .map(|(p, w)| w * p[0] * p[0] * p[1] * p[1])
///     .sum();
/// assert!((integral - 1.0 / 180.0).abs() < 1e-15);
///
/// // The weights sum to the area 1/2.
/// assert!((rule.weights.iter().sum::<f64>() - 0.5).abs() < 1e-15);
/// ```
///
/// # Panics
///
/// If the Newton iteration for a Gauss–Jacobi node does not converge (tested for up to 120
/// points per direction, `degree` ≤ 239).
///
/// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
pub fn gauss_rule(cell: CellType, degree: u32) -> QuadratureRule {
    // m points are exact to degree 2m − 1 ≥ degree in every collapsed direction.
    let m = degree as usize / 2 + 1;
    let (points, weights) = match cell {
        CellType::Point => (Vec::new(), vec![1.0]),
        CellType::Interval => gauss_jacobi(m, 0.0),
        CellType::Quadrilateral => {
            let g = gauss_jacobi(m, 0.0);
            tensor(&[&g, &g], |p| p.to_vec())
        }
        CellType::Hexahedron => {
            let g = gauss_jacobi(m, 0.0);
            tensor(&[&g, &g, &g], |p| p.to_vec())
        }
        CellType::Triangle => {
            // x = ξ (1 − η), y = η; Jacobian (1 − η) in the Gauss–Jacobi(1, 0) weight.
            let (g, j1) = (gauss_jacobi(m, 0.0), gauss_jacobi(m, 1.0));
            tensor(&[&g, &j1], |p| vec![p[0] * (1.0 - p[1]), p[1]])
        }
        CellType::Tetrahedron => {
            // x = ξ (1 − η)(1 − ζ), y = η (1 − ζ), z = ζ; Jacobian (1 − η)(1 − ζ)².
            let (g, j1, j2) = (
                gauss_jacobi(m, 0.0),
                gauss_jacobi(m, 1.0),
                gauss_jacobi(m, 2.0),
            );
            tensor(&[&g, &j1, &j2], |p| {
                let s = 1.0 - p[2];
                vec![p[0] * (1.0 - p[1]) * s, p[1] * s, p[2]]
            })
        }
        CellType::Prism => {
            // The triangle rule times a Gauss rule in z.
            let (g, j1) = (gauss_jacobi(m, 0.0), gauss_jacobi(m, 1.0));
            tensor(&[&g, &j1, &g], |p| vec![p[0] * (1.0 - p[1]), p[1], p[2]])
        }
        CellType::Pyramid => {
            // x = ξ (1 − z), y = η (1 − z); Jacobian (1 − z)² in the Gauss–Jacobi(2, 0) weight.
            let (g, j2) = (gauss_jacobi(m, 0.0), gauss_jacobi(m, 2.0));
            tensor(&[&g, &g, &j2], |p| {
                let s = 1.0 - p[2];
                vec![p[0] * s, p[1] * s, p[2]]
            })
        }
    };
    QuadratureRule {
        cell,
        degree,
        points,
        weights,
    }
}

/// The tensor product of one-dimensional rules `(points, weights)`, the first running fastest,
/// with each tensor point mapped to the cell by `map`. Returns flat points and weights.
fn tensor(
    rules: &[&(Vec<f64>, Vec<f64>)],
    map: impl Fn(&[f64]) -> Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let total: usize = rules.iter().map(|r| r.1.len()).product();
    let mut points = Vec::with_capacity(total * rules.len());
    let mut weights = Vec::with_capacity(total);
    let mut index = vec![0usize; rules.len()];
    let mut p = vec![0.0; rules.len()];
    for _ in 0..total {
        let mut w = 1.0;
        for (d, (rule, &i)) in rules.iter().zip(&index).enumerate() {
            p[d] = rule.0[i];
            w *= rule.1[i];
        }
        points.extend(map(&p));
        weights.push(w);
        // Advance the multi-index, first direction fastest.
        for (i, rule) in index.iter_mut().zip(rules) {
            *i += 1;
            if *i < rule.1.len() {
                break;
            }
            *i = 0;
        }
    }
    (points, weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tdim;

    const CELLS: [CellType; 8] = [
        CellType::Point,
        CellType::Interval,
        CellType::Triangle,
        CellType::Quadrilateral,
        CellType::Tetrahedron,
        CellType::Hexahedron,
        CellType::Prism,
        CellType::Pyramid,
    ];

    fn volume(cell: CellType) -> f64 {
        match cell {
            CellType::Point
            | CellType::Interval
            | CellType::Quadrilateral
            | CellType::Hexahedron => 1.0,
            CellType::Triangle | CellType::Prism => 0.5,
            CellType::Tetrahedron => 1.0 / 6.0,
            CellType::Pyramid => 1.0 / 3.0,
        }
    }

    /// Whether `p` lies strictly inside the reference cell (A.1).
    fn strictly_inside(cell: CellType, p: &[f64]) -> bool {
        let unit = |t: f64| 0.0 < t && t < 1.0;
        match cell {
            CellType::Point => p.is_empty(),
            CellType::Interval | CellType::Quadrilateral | CellType::Hexahedron => {
                p.iter().all(|&t| unit(t))
            }
            CellType::Triangle => p[0] > 0.0 && p[1] > 0.0 && p[0] + p[1] < 1.0,
            CellType::Tetrahedron => p.iter().all(|&t| t > 0.0) && p[0] + p[1] + p[2] < 1.0,
            CellType::Prism => p[0] > 0.0 && p[1] > 0.0 && p[0] + p[1] < 1.0 && unit(p[2]),
            CellType::Pyramid => {
                p[0] > 0.0 && p[1] > 0.0 && p[2] > 0.0 && p[0].max(p[1]) + p[2] < 1.0
            }
        }
    }

    #[test]
    fn weights_sum_to_the_cell_volume() {
        for cell in CELLS {
            for n in 0..=20 {
                let rule = gauss_rule(cell, n);
                let sum: f64 = rule.weights.iter().sum();
                let v = volume(cell);
                assert!(
                    ((sum - v) / v).abs() <= 1e-14,
                    "{cell:?}, degree {n}: {sum}"
                );
                assert!(rule.weights.iter().all(|&w| w > 0.0), "{cell:?}: positive");
            }
        }
    }

    #[test]
    fn points_lie_strictly_inside_the_cell() {
        for cell in CELLS {
            let td = tdim(cell);
            for n in 0..=20 {
                let rule = gauss_rule(cell, n);
                assert_eq!(rule.cell, cell);
                assert_eq!(rule.degree, n);
                assert_eq!(rule.points.len(), rule.weights.len() * td);
                if td > 0 {
                    for p in rule.points.chunks_exact(td) {
                        assert!(strictly_inside(cell, p), "{cell:?}, degree {n}: {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn point_count_is_m_to_the_tdim() {
        for cell in CELLS {
            for n in 0..=20u32 {
                let m = n as usize / 2 + 1;
                let expected = m.pow(tdim(cell) as u32);
                assert_eq!(gauss_rule(cell, n).weights.len(), expected, "{cell:?}, {n}");
            }
        }
    }

    #[test]
    fn point_rule_is_one_point_of_weight_one() {
        for n in [0, 1, 7] {
            let rule = gauss_rule(CellType::Point, n);
            assert_eq!(
                rule,
                QuadratureRule {
                    cell: CellType::Point,
                    degree: n,
                    points: Vec::new(),
                    weights: vec![1.0],
                }
            );
        }
    }

    #[test]
    fn tensor_order_runs_the_first_coordinate_fastest() {
        let rule = gauss_rule(CellType::Quadrilateral, 2);
        let (g, _) = gauss_jacobi(2, 0.0);
        let expected: Vec<f64> = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .iter()
            .flat_map(|&(i, j)| [g[i], g[j]])
            .collect();
        assert_eq!(rule.points, expected);
    }

    #[test]
    fn quadrature_rule_error_cases() {
        for cell in CELLS {
            for degree in [61, u32::MAX] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Default),
                    Err(RefCellError::UnsupportedDegree { cell, degree })
                );
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Gauss),
                    Err(RefCellError::UnsupportedDegree { cell, degree })
                );
            }
        }

        for cell in [CellType::Point, CellType::Triangle, CellType::Tetrahedron] {
            for degree in [0, 31, 60, u32::MAX] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Symmetric),
                    Err(RefCellError::UnsupportedDegree { cell, degree })
                );
            }
        }
        for cell in [
            CellType::Interval,
            CellType::Quadrilateral,
            CellType::Hexahedron,
            CellType::Prism,
            CellType::Pyramid,
        ] {
            for degree in [0, 5, 31, u32::MAX] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Symmetric),
                    Err(RefCellError::UnsupportedQuadratureType {
                        cell,
                        kind: QuadratureType::Symmetric,
                    })
                );
            }
        }

        for cell in [
            CellType::Point,
            CellType::Interval,
            CellType::Quadrilateral,
            CellType::Hexahedron,
        ] {
            for degree in [80, u32::MAX] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::GaussLobatto),
                    Err(RefCellError::UnsupportedDegree { cell, degree })
                );
            }
        }
        for cell in [
            CellType::Triangle,
            CellType::Tetrahedron,
            CellType::Prism,
            CellType::Pyramid,
        ] {
            for degree in [0, 5, 80, u32::MAX] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::GaussLobatto),
                    Err(RefCellError::UnsupportedQuadratureType {
                        cell,
                        kind: QuadratureType::GaussLobatto,
                    })
                );
            }
        }
    }

    #[test]
    fn point_cell_accepts_every_quadrature_type() {
        let cases = [
            (QuadratureType::Default, 0..=60),
            (QuadratureType::Gauss, 0..=60),
            (QuadratureType::Symmetric, 1..=30),
            (QuadratureType::GaussLobatto, 0..=79),
        ];
        for (kind, range) in cases {
            for degree in [
                *range.start(),
                (*range.start() + *range.end()) / 2,
                *range.end(),
            ] {
                let rule = quadrature_rule(CellType::Point, degree, kind).unwrap();
                assert_eq!(
                    rule,
                    QuadratureRule {
                        cell: CellType::Point,
                        degree,
                        points: Vec::new(),
                        weights: vec![1.0],
                    }
                );
            }
        }
    }

    #[test]
    fn default_rule_dispatch() {
        for cell in [CellType::Triangle, CellType::Tetrahedron] {
            assert_eq!(
                quadrature_rule(cell, 0, QuadratureType::Default).unwrap(),
                quadrature_rule(cell, 0, QuadratureType::Gauss).unwrap()
            );
            for degree in [1, 5, 30] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Default).unwrap(),
                    quadrature_rule(cell, degree, QuadratureType::Symmetric).unwrap()
                );
            }
            for degree in [31, 60] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Default).unwrap(),
                    quadrature_rule(cell, degree, QuadratureType::Gauss).unwrap()
                );
            }
        }
        for cell in [
            CellType::Point,
            CellType::Interval,
            CellType::Quadrilateral,
            CellType::Hexahedron,
            CellType::Prism,
            CellType::Pyramid,
        ] {
            for degree in [0, 5, 30, 60] {
                assert_eq!(
                    quadrature_rule(cell, degree, QuadratureType::Default).unwrap(),
                    quadrature_rule(cell, degree, QuadratureType::Gauss).unwrap()
                );
            }
        }
    }

    #[test]
    fn gauss_lobatto_boundary_weights_and_order() {
        for degree in 0..=79u32 {
            let n = (degree + 3).div_ceil(2) as usize;
            let r1 =
                quadrature_rule(CellType::Interval, degree, QuadratureType::GaussLobatto).unwrap();
            assert_eq!((r1.cell, r1.degree), (CellType::Interval, degree));
            assert_eq!(r1.points.len(), n);
            assert_eq!(r1.weights.len(), n);
            assert_eq!(r1.points[0], 0.0);
            assert_eq!(r1.points[n - 1], 1.0);
            assert!(r1.points.iter().all(|&t| (0.0..=1.0).contains(&t)));
            assert!(r1.weights.iter().all(|&w| w > 0.0));
            assert!((r1.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-14);
        }

        // First coordinate runs fastest on Quadrilateral and Hexahedron, with boundary corners.
        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let td = tdim(cell);
            let rule = quadrature_rule(cell, 3, QuadratureType::GaussLobatto).unwrap();
            assert_eq!(rule.weights.len(), 3usize.pow(td as u32));
            assert!(rule.points.iter().all(|&t| (0.0..=1.0).contains(&t)));
            assert!(rule.weights.iter().all(|&w| w > 0.0));
            assert!((rule.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-14);
            // First point is the origin (0, ..., 0); second steps along axis 0 to (0.5, 0, ...).
            assert_eq!(&rule.points[..td], vec![0.0; td]);
            assert_eq!(rule.points[td], 0.5);
            assert!(rule.points[td + 1..2 * td].iter().all(|&t| t == 0.0));
            // Last point is (1, ..., 1).
            assert_eq!(&rule.points[rule.points.len() - td..], vec![1.0; td]);
        }
    }

    #[test]
    fn quadrature_rule_matches_golden_order_and_values() {
        // Golden check on `Symmetric` through `quadrature_rule` (all orbit kinds are pinned
        // bitwise in `symmetric::tests::parse_table_pins_orbit_expansion_order`).
        let tri = quadrature_rule(CellType::Triangle, 6, QuadratureType::Symmetric).unwrap();
        assert_eq!(tri.points[0].to_bits(), 0.06308901449150225_f64.to_bits());
        assert_eq!(
            tri.points[tri.points.len() - 1].to_bits(),
            0.6365024991213987_f64.to_bits()
        );

        // Non-trivial GLL interior nodes and weights (n = 12, degree 21), checked against
        // independent Basix reference values to 1e-15 plus exact bitwise mirror symmetry.
        let gll = quadrature_rule(CellType::Interval, 21, QuadratureType::GaussLobatto).unwrap();
        assert_eq!(gll.weights.len(), 12);
        assert!((gll.points[1] - 0.027550363888559026).abs() <= 1e-15);
        assert!((gll.weights[1] - 0.045842258706598235).abs() <= 1e-15);
        assert!((gll.points[5] - 0.4317235335725363).abs() <= 1e-15);
        assert!((gll.weights[5] - 0.13570262045534812).abs() <= 1e-15);
        for i in 0..12 {
            assert_eq!(
                gll.points[i].to_bits(),
                (1.0 - gll.points[11 - i]).to_bits()
            );
            assert_eq!(gll.weights[i].to_bits(), gll.weights[11 - i].to_bits());
        }

        // Non-trivial collapsed-Gauss rule on the pyramid (degree 5, m = 3), checked against an
        // independent 50-digit Gauss–Legendre × Gauss–Jacobi(2, 0) reference.
        let pyr = quadrature_rule(CellType::Pyramid, 5, QuadratureType::Gauss).unwrap();
        assert_eq!(pyr.weights.len(), 27);
        assert!((pyr.points[0] - 0.10447511730348066).abs() <= 1e-15);
        assert!((pyr.points[1] - 0.10447511730348066).abs() <= 1e-15);
        assert!((pyr.points[2] - 0.07299402407314973).abs() <= 1e-15);
        assert!((pyr.weights[0] - 0.012124719217969647).abs() <= 1e-15);
    }

    #[test]
    fn gauss_rule_degrees_41_to_60_match_collapsed_factors() {
        for degree in 41..=60u32 {
            let m = degree as usize / 2 + 1;
            let (g0_x, g0_w) = gauss_jacobi(m, 0.0);
            let (g1_x, g1_w) = gauss_jacobi(m, 1.0);
            let (g2_x, g2_w) = gauss_jacobi(m, 2.0);

            for cell in [CellType::Tetrahedron, CellType::Prism, CellType::Pyramid] {
                let rule = quadrature_rule(cell, degree, QuadratureType::Gauss).unwrap();
                assert_eq!(
                    rule,
                    quadrature_rule(cell, degree, QuadratureType::Default).unwrap(),
                    "{cell:?} d={degree}: Default must equal Gauss"
                );
                assert_eq!(rule.weights.len(), m * m * m);
                assert_eq!(rule.points.len(), 3 * m * m * m);

                let mut q = 0usize;
                for k in 0..m {
                    for j in 0..m {
                        for i in 0..m {
                            let (expected_pt, expected_w) = match cell {
                                CellType::Tetrahedron => {
                                    let s = 1.0 - g2_x[k];
                                    (
                                        [g0_x[i] * (1.0 - g1_x[j]) * s, g1_x[j] * s, g2_x[k]],
                                        g0_w[i] * g1_w[j] * g2_w[k],
                                    )
                                }
                                CellType::Prism => (
                                    [g0_x[i] * (1.0 - g1_x[j]), g1_x[j], g0_x[k]],
                                    g0_w[i] * g1_w[j] * g0_w[k],
                                ),
                                CellType::Pyramid => {
                                    let s = 1.0 - g2_x[k];
                                    (
                                        [g0_x[i] * s, g0_x[j] * s, g2_x[k]],
                                        g0_w[i] * g0_w[j] * g2_w[k],
                                    )
                                }
                                _ => unreachable!(),
                            };
                            assert_eq!(
                                rule.points[3 * q..3 * q + 3],
                                expected_pt,
                                "{cell:?} d={degree} q={q}"
                            );
                            assert_eq!(
                                rule.weights[q].to_bits(),
                                expected_w.to_bits(),
                                "{cell:?} d={degree} q={q}"
                            );
                            q += 1;
                        }
                    }
                }
            }
        }
    }
}
