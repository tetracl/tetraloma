// Design: section 26 ("Finite elements", "Tensor factors"), Listing E1; ADR-0071, ADR-0072,
// ADR-0077, ADR-0080.
//! Tensor-product factorisation of finite elements on quadrilaterals and hexahedra.

use std::sync::OnceLock;

use tetraloma_dims::CellType;
use tetraloma_refcell::{
    NodeFamily, gauss_rule, polyset, sub_entities, sub_entity_types, tdim, vertices,
};

use crate::{Element, ElementError, ElementKey, ElementTabulation, Family, Variant, ciarlet};

// Design: section 26 ("Finite elements", "Tensor factors"), Listing E1; ADR-0072, ADR-0077.
/// One-dimensional basis factor along a single coordinate direction of a quadrilateral or
/// hexahedron.
///
/// Each reference component of a tensor-cell element is the tensor product of one `Factor1d` per
/// coordinate direction; see [Tensor factors].
///
/// [Tensor factors]: https://tetracl.github.io/tetraloma/fem/elements.html#tensor-factors
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Factor1d {
    /// One-dimensional Lagrange basis at a `tetraloma-refcell` point family (`Equispaced` or
    /// `Gll`), in interval DOF order (endpoints `0` and `1` first, then interior nodes). A factor
    /// of degree `d` has `d + 1` basis functions; at degree 0 this is the single constant
    /// function `1`.
    NodalH1(NodeFamily),
    /// Endpoint evaluations at `0` and `1` plus interior moments against the L²-orthonormal
    /// Legendre basis of `P_{d − 2}` on `[0, 1]` in ascending degree (the
    /// [`Factor1d::LegendreL2`] basis of degree `d − 2`, in interval DOF order: endpoints `0` and
    /// `1` first, then the `d − 1` interior moments), used in the continuous directions of
    /// tensor-product H(curl) and H(div) elements. A factor of degree `d` (`1..=20`) spans `P_d`
    /// on `[0, 1]` and has `d + 1` basis functions.
    MomentH1,
    /// Orthonormal Legendre basis on `[0, 1]` with integral-moment DOFs. A factor of degree `d`
    /// spans the 1D polynomials of degree at most `d` (`P_d`) and has `d + 1` basis functions.
    LegendreL2,
}

// Design: section 26 ("Finite elements", "Tensor factors"), Listing E1; ADR-0080.
/// Tensor-product decomposition of a quadrilateral or hexahedron element into one-dimensional
/// factors.
///
/// Returned by [`Element::tensor_factors`]. For each reference component `c`, `factors[c]` lists
/// the `(Factor1d, degree)` pair along each coordinate direction `0..tdim`, `lexicographic[c]`
/// maps each x-fastest tensor multi-index `a₀ + n₀ a₁ (+ n₀ n₁ a₂)` (where `n_d` is the basis
/// count of direction `d`) to the element's local DOF index, and `negate[c]` records whether the
/// tensor product for component `c` is negated. See [Tensor factors].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_element::{Element, ElementKey, Factor1d, Family, Variant};
/// use tetraloma_refcell::NodeFamily;
///
/// let el = Element::get(ElementKey {
///     family: Family::Lagrange,
///     cell: CellType::Quadrilateral,
///     degree: 2,
///     variant: Variant::Nodal(NodeFamily::Gll),
/// })?;
/// let tf = el.tensor_factors().expect("quadrilateral has tensor factors");
/// assert_eq!(
///     tf.factors,
///     vec![vec![
///         (Factor1d::NodalH1(NodeFamily::Gll), 2),
///         (Factor1d::NodalH1(NodeFamily::Gll), 2),
///     ]]
/// );
/// assert_eq!(tf.lexicographic[0].len(), el.dim());
/// assert_eq!(tf.negate, vec![false]);
/// # Ok::<(), tetraloma_element::ElementError>(())
/// ```
///
/// [Tensor factors]: https://tetracl.github.io/tetraloma/fem/elements.html#tensor-factors
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorFactors {
    /// Per-component, per-direction `(kind, degree)` descriptors: `[component][direction]`.
    pub factors: Vec<Vec<(Factor1d, u32)>>,
    /// Per-component map from x-fastest tensor index to local element DOF:
    /// `[component][tensor_index] -> dof`.
    pub lexicographic: Vec<Vec<usize>>,
    // Design: section 26 ("Tensor factors"), Listing E1; ADR-0080.
    /// Per-component sign flip: if `true`, negate the tensor product for that component.
    pub negate: Vec<bool>,
}

impl TensorFactors {
    // Design: section 26 ("Finite elements", "Tensor factors", "Derivative orders"), Listing E1;
    // ADR-0072.
    /// Tabulates one 1D factor at scalar points in `[0, 1]`, returning entries in
    /// `[derivative][point][basis]` order.
    ///
    /// Block `0` holds values; when `nderivs == 1`, block `1` holds first derivatives. For an
    /// empty `points` slice the returned vector is empty. See [Tensor factors].
    ///
    /// # Panics
    ///
    /// - If `nderivs > 1`.
    /// - If `component` or `direction` is out of range for `self.factors`.
    /// - If the factor kind or degree is unsupported (for example an unsupported node family, or a
    ///   degree outside `0..=20` for [`Factor1d::NodalH1`] and [`Factor1d::LegendreL2`] or
    ///   `1..=20` for [`Factor1d::MomentH1`]).
    /// - If the output table size overflows `usize`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let el = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Quadrilateral,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })?;
    /// let tf = el.tensor_factors().unwrap();
    /// let t = tf.tabulate_1d(0, 0, &[0.25], 1);
    /// // Values: φ₀(0.25) = 0.75, φ₁(0.25) = 0.25; derivatives: −1, +1.
    /// assert_eq!(t.len(), 4);
    /// assert!((t[0] - 0.75).abs() < 1e-14 && (t[1] - 0.25).abs() < 1e-14);
    /// assert!((t[2] + 1.0).abs() < 1e-14 && (t[3] - 1.0).abs() < 1e-14);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Tensor factors]: https://tetracl.github.io/tetraloma/fem/elements.html#tensor-factors
    pub fn tabulate_1d(
        &self,
        component: usize,
        direction: usize,
        points: &[f64],
        nderivs: u32,
    ) -> Vec<f64> {
        assert!(
            nderivs <= 1,
            "TensorFactors::tabulate_1d: derivative order {nderivs} is not supported (0 or 1)"
        );
        let dirs = self.factors.get(component).unwrap_or_else(|| {
            panic!(
                "TensorFactors::tabulate_1d: component {component} out of range (num components is {})",
                self.factors.len()
            )
        });
        let &(kind, degree) = dirs.get(direction).unwrap_or_else(|| {
            panic!(
                "TensorFactors::tabulate_1d: direction {direction} out of range for component {component} (num directions is {})",
                dirs.len()
            )
        });
        let npts = points.len();
        let num_derivs: usize = if nderivs == 0 { 1 } else { 2 };

        match kind {
            Factor1d::NodalH1(family) => {
                let el = Element::get(interval_factor_key(degree, Variant::Nodal(family)))
                    .unwrap_or_else(|e| {
                        panic!(
                            "TensorFactors::tabulate_1d: unsupported 1D factor ({kind:?}, {degree}): {e}"
                        )
                    });
                let _ = num_derivs
                    .checked_mul(npts)
                    .and_then(|v| v.checked_mul(el.dim()))
                    .expect("TensorFactors::tabulate_1d: table size overflows usize");
                el.tabulate(points, nderivs)
                    .expect("validated 1D tabulate cannot fail")
                    .values
            }
            Factor1d::LegendreL2 => {
                crate::layout::validate_key(interval_factor_key(degree, Variant::Legendre))
                    .unwrap_or_else(|e| {
                        panic!(
                            "TensorFactors::tabulate_1d: unsupported 1D factor ({kind:?}, {degree}): {e}"
                        )
                    });
                let nb = polyset::dim(CellType::Interval, degree);
                let len = num_derivs
                    .checked_mul(npts)
                    .and_then(|v| v.checked_mul(nb))
                    .expect("TensorFactors::tabulate_1d: table size overflows usize");
                if npts == 0 {
                    return Vec::new();
                }
                let poly = polyset::tabulate(CellType::Interval, degree, points, nderivs);
                let mut out = vec![0.0; len];
                for d in 0..num_derivs {
                    let src = &poly[d * nb * npts..(d + 1) * nb * npts];
                    let dst = &mut out[d * npts * nb..(d + 1) * npts * nb];
                    ciarlet::transpose_block(src, nb, npts, dst);
                }
                out
            }
            Factor1d::MomentH1 => {
                assert!(
                    (1..=MOMENT_H1_MAX_DEGREE).contains(&degree),
                    "TensorFactors::tabulate_1d: unsupported 1D factor ({kind:?}, {degree}): degree must be in 1..={MOMENT_H1_MAX_DEGREE}"
                );
                let nb = degree as usize + 1;
                let _ = num_derivs
                    .checked_mul(npts)
                    .and_then(|v| v.checked_mul(nb))
                    .expect("TensorFactors::tabulate_1d: table size overflows usize");
                if npts == 0 {
                    return Vec::new();
                }
                let coeffs = moment_h1_coefficients(degree);
                ciarlet::tabulate_from_coefficients(
                    CellType::Interval,
                    degree,
                    nb,
                    1,
                    coeffs,
                    points,
                    nderivs,
                )
                .expect("validated 1D MomentH1 tabulate cannot fail")
                .values
            }
        }
    }
}

/// Maximum supported degree for [`Factor1d::MomentH1`].
const MOMENT_H1_MAX_DEGREE: u32 = 20;

/// Process-wide cache of 1D `MomentH1` expansion coefficients in `polyset(Interval, d)` for
/// `d = 1..=MOMENT_H1_MAX_DEGREE`, indexed by `d - 1`.
static MOMENT_H1_CACHE: [OnceLock<Vec<f64>>; MOMENT_H1_MAX_DEGREE as usize] =
    [const { OnceLock::new() }; MOMENT_H1_MAX_DEGREE as usize];

/// Builds the `[d + 1][d + 1]` expansion coefficients of `(Factor1d::MomentH1, d)` in
/// `polyset(Interval, d)`.
///
/// DOFs are ordered with endpoint evaluations at `0` and `1` first, followed by the `d − 1`
/// interior Legendre moments against `polyset(Interval, d − 2)` integrated with
/// `gauss_rule(Interval, 2d − 2)`.
fn build_moment_h1_coefficients(degree: u32) -> Vec<f64> {
    debug_assert!((1..=MOMENT_H1_MAX_DEGREE).contains(&degree));
    let dim = degree as usize + 1;
    let endpoint_pts = [0.0, 1.0];
    let endpoint_weights = [1.0, 0.0, 0.0, 1.0];
    let endpoint_block = ciarlet::FunctionalBlock {
        points: &endpoint_pts,
        weights: &endpoint_weights,
        num_dofs: 2,
    };

    if degree == 1 {
        return ciarlet::solve_ciarlet_coefficients_from_blocks(
            CellType::Interval,
            degree,
            dim,
            1,
            None,
            &[endpoint_block],
        )
        .expect("1D MomentH1 dual matrix is non-singular");
    }

    let n_interior = degree as usize - 1;
    let rule = gauss_rule(CellType::Interval, 2 * degree - 2);
    let m = rule.weights.len();
    let psi = polyset::tabulate(CellType::Interval, degree - 2, &rule.points, 0);
    debug_assert_eq!(psi.len(), n_interior * m);
    let mut interior_weights = vec![0.0; n_interior * m];
    for (w_row, psi_row) in interior_weights
        .chunks_exact_mut(m)
        .zip(psi.chunks_exact(m))
    {
        for ((dst, &p_val), &qw) in w_row.iter_mut().zip(psi_row).zip(&rule.weights) {
            *dst = qw * p_val;
        }
    }
    let interior_block = ciarlet::FunctionalBlock {
        points: &rule.points,
        weights: &interior_weights,
        num_dofs: n_interior,
    };
    ciarlet::solve_ciarlet_coefficients_from_blocks(
        CellType::Interval,
        degree,
        dim,
        1,
        None,
        &[endpoint_block, interior_block],
    )
    .expect("1D MomentH1 dual matrix is non-singular")
}

/// Returns the cached `[d + 1][d + 1]` expansion coefficients of `(Factor1d::MomentH1, d)` in
/// `polyset(Interval, d)`.
fn moment_h1_coefficients(degree: u32) -> &'static [f64] {
    assert!(
        (1..=MOMENT_H1_MAX_DEGREE).contains(&degree),
        "moment_h1_coefficients: unsupported degree {degree} (expected 1..={MOMENT_H1_MAX_DEGREE})"
    );
    MOMENT_H1_CACHE[degree as usize - 1]
        .get_or_init(|| build_moment_h1_coefficients(degree))
        .as_slice()
}

/// The 1D interval Lagrange `ElementKey` backing a tensor factor of `degree` and `variant`.
fn interval_factor_key(degree: u32, variant: Variant) -> ElementKey {
    ElementKey {
        family: Family::Lagrange,
        cell: CellType::Interval,
        degree,
        variant,
    }
}

/// Whether `cell` is a tensor-product cell (quadrilateral or hexahedron).
pub(crate) fn is_tensor_cell(cell: CellType) -> bool {
    matches!(cell, CellType::Quadrilateral | CellType::Hexahedron)
}

/// Coordinate axis along which `verts[v_idx]` differs from `v0` on an axis-aligned tensor cell.
fn axis_of(verts: &[&[f64]], td: usize, v0: &[f64], v_idx: usize) -> usize {
    (0..td)
        .find(|&c| (verts[v_idx][c] - v0[c]).abs() > 0.5)
        .expect("tensor-cell sub-entity edge is axis-aligned")
}

/// Builds the x-fastest tensor-index-to-DOF map for a nodal Lagrange element on a quadrilateral
/// or hexahedron, with each 1D direction indexed in interval DOF order (endpoints `0` and `1`,
/// followed by interior nodes `2..=degree`).
fn nodal_lexicographic(cell: CellType, degree: u32) -> Vec<usize> {
    debug_assert!(is_tensor_cell(cell));
    if degree == 0 {
        return vec![0];
    }
    let (td, p) = (tdim(cell), degree as usize);
    let (n, verts) = (p + 1, vertices(cell));
    let dim = n.pow(td as u32);
    let mut lex_to_dof = vec![usize::MAX; dim];
    let mut dof = 0usize;

    for d in 0..=td {
        for (entity, &ety) in sub_entities(cell, d).iter().zip(sub_entity_types(cell, d)) {
            let v0 = verts[entity[0]];
            let mut base = [0usize; 3];
            for c in 0..td {
                base[c] = usize::from(v0[c] > 0.5);
            }
            let free: &[usize] = match ety {
                CellType::Point => &[],
                CellType::Interval => &[axis_of(verts, td, v0, entity[1])],
                CellType::Quadrilateral => &[
                    axis_of(verts, td, v0, entity[1]),
                    axis_of(verts, td, v0, entity[2]),
                ],
                CellType::Hexahedron => &[
                    axis_of(verts, td, v0, entity[1]),
                    axis_of(verts, td, v0, entity[2]),
                    axis_of(verts, td, v0, entity[4]),
                ],
                _ => unreachable!("unexpected sub-entity {ety:?} on {cell:?}"),
            };
            let m = p - 1;
            for flat in 0..m.pow(free.len() as u32) {
                let mut idx = base;
                let mut rem = flat;
                for &ax in free {
                    idx[ax] = 2 + (rem % m);
                    rem /= m;
                }
                let lex = (0..td).rev().fold(0usize, |acc, c| acc * n + idx[c]);
                debug_assert_eq!(lex_to_dof[lex], usize::MAX);
                lex_to_dof[lex] = dof;
                dof += 1;
            }
        }
    }
    debug_assert_eq!(dof, dim);
    lex_to_dof
}

/// Builds the per-component x-fastest tensor-index-to-DOF maps for `N1curl` (`RTCE`, `NCE`) and
/// `RaviartThomas` (`RTCF`, `NCF`) on a quadrilateral or hexahedron, matching the sub-entity
/// ordering of `layout::build_hcurl_hdiv_layout` and `moments::all_entity_moments`.
fn hcurl_hdiv_lexicographic(
    family: Family,
    cell: CellType,
    degree: u32,
    dim: usize,
) -> Vec<Vec<usize>> {
    debug_assert!(matches!(family, Family::N1curl | Family::RaviartThomas) && is_tensor_cell(cell));
    let (td, p, verts) = (tdim(cell), degree as usize, vertices(cell));
    let is_curl = family == Family::N1curl;
    let n_dir: Vec<[usize; 3]> = (0..td)
        .map(|comp| {
            std::array::from_fn(|d| {
                if d >= td {
                    1
                } else if is_curl == (d == comp) {
                    p
                } else {
                    p + 1
                }
            })
        })
        .collect();
    let mut lex_to_dof: Vec<Vec<usize>> = n_dir
        .iter()
        .map(|nd| vec![usize::MAX; nd[0] * nd[1] * nd[2]])
        .collect();
    let mut dof = 0usize;
    let mut assign = |comp: usize, idx: [usize; 3]| {
        let nd = n_dir[comp];
        let lex = (0..td).rev().fold(0usize, |acc, d| acc * nd[d] + idx[d]);
        debug_assert_eq!(lex_to_dof[comp][lex], usize::MAX);
        lex_to_dof[comp][lex] = dof;
        dof += 1;
    };

    // d = 1: edges (N1curl on Quad and Hex; RaviartThomas on Quad).
    if is_curl || td == 2 {
        for entity in sub_entities(cell, 1) {
            let v0 = verts[entity[0]];
            let mut base = [0usize; 3];
            for c in 0..td {
                base[c] = usize::from(v0[c] > 0.5);
            }
            let edge_ax = axis_of(verts, td, v0, entity[1]);
            let comp = if is_curl { edge_ax } else { 1 - edge_ax };
            for k in 0..p {
                let mut idx = base;
                idx[edge_ax] = k;
                assign(comp, idx);
            }
        }
    }

    // d = 2 on Hexahedron: faces.
    if td == 3 {
        for entity in sub_entities(cell, 2) {
            let v0 = verts[entity[0]];
            let base: [usize; 3] = std::array::from_fn(|c| usize::from(v0[c] > 0.5));
            let ax0 = axis_of(verts, 3, v0, entity[1]);
            let ax1 = axis_of(verts, 3, v0, entity[2]);
            let ax_n = 3 - ax0 - ax1;
            if is_curl {
                if degree >= 2 {
                    for k1 in 0..(p - 1) {
                        for k0 in 0..p {
                            let mut idx = base;
                            idx[ax0] = k0;
                            idx[ax1] = 2 + k1;
                            assign(ax0, idx);
                        }
                    }
                    for k1 in 0..p {
                        for k0 in 0..(p - 1) {
                            let mut idx = base;
                            idx[ax0] = 2 + k0;
                            idx[ax1] = k1;
                            assign(ax1, idx);
                        }
                    }
                }
            } else {
                for k1 in 0..p {
                    for k0 in 0..p {
                        let mut idx = base;
                        idx[ax0] = k0;
                        idx[ax1] = k1;
                        assign(ax_n, idx);
                    }
                }
            }
        }
    }

    // d = td: cell interior (p >= 2).
    if degree >= 2 {
        for comp in 0..td {
            let m_dir: [usize; 3] = std::array::from_fn(|d| {
                if d >= td {
                    1
                } else if is_curl == (d == comp) {
                    p
                } else {
                    p - 1
                }
            });
            for flat in 0..(m_dir[0] * m_dir[1] * m_dir[2]) {
                let k = [
                    flat % m_dir[0],
                    (flat / m_dir[0]) % m_dir[1],
                    flat / (m_dir[0] * m_dir[1]),
                ];
                let idx: [usize; 3] = std::array::from_fn(|d| {
                    if d >= td {
                        0
                    } else if is_curl == (d == comp) {
                        k[d]
                    } else {
                        2 + k[d]
                    }
                });
                assign(comp, idx);
            }
        }
    }

    debug_assert_eq!(dof, dim);
    debug_assert!(
        lex_to_dof
            .iter()
            .all(|v| v.iter().all(|&entry| entry != usize::MAX))
    );
    lex_to_dof
}

/// Builds the `TensorFactors` of a validated `N1curl` (`RTCE`, `NCE`) or `RaviartThomas`
/// (`RTCF`, `NCF`) element on a quadrilateral or hexahedron (`p = 1..=20`), warming the 1D
/// `MomentH1` factor cache.
pub(crate) fn build_hcurl_hdiv_tensor_factors(key: ElementKey, dim: usize) -> TensorFactors {
    assert!(
        matches!(key.family, Family::N1curl | Family::RaviartThomas)
            && is_tensor_cell(key.cell)
            && key.variant == Variant::Legendre
            && (1..=MOMENT_H1_MAX_DEGREE).contains(&key.degree),
        "build_hcurl_hdiv_tensor_factors: unsupported key {key:?}"
    );
    let _ = moment_h1_coefficients(key.degree);
    let td = tdim(key.cell);
    let is_curl = key.family == Family::N1curl;
    let factors: Vec<Vec<(Factor1d, u32)>> = (0..td)
        .map(|comp| {
            (0..td)
                .map(|dir| {
                    if is_curl == (dir == comp) {
                        (Factor1d::LegendreL2, key.degree - 1)
                    } else {
                        (Factor1d::MomentH1, key.degree)
                    }
                })
                .collect()
        })
        .collect();
    // ADR-0080: consistent facet-normal handedness negates RTCF comp 0 and NCF comp 1.
    let negate = match (key.family, key.cell) {
        (Family::RaviartThomas, CellType::Quadrilateral) => vec![true, false],
        (Family::RaviartThomas, CellType::Hexahedron) => vec![false, true, false],
        (Family::N1curl, CellType::Quadrilateral | CellType::Hexahedron) => vec![false; td],
        _ => unreachable!(),
    };
    let lexicographic = hcurl_hdiv_lexicographic(key.family, key.cell, key.degree, dim);
    TensorFactors {
        factors,
        lexicographic,
        negate,
    }
}

/// Builds the `TensorFactors` of a validated Lagrange element on a quadrilateral or hexahedron,
/// warming the 1D interval element in the cache for nodal variants.
pub(crate) fn build_lagrange_tensor_factors(
    key: ElementKey,
    dim: usize,
) -> Result<TensorFactors, ElementError> {
    debug_assert!(key.family == Family::Lagrange && is_tensor_cell(key.cell));
    let td = tdim(key.cell);
    let (factor1d, lexicographic) = match key.variant {
        Variant::Nodal(family) => {
            let _ = Element::get(interval_factor_key(key.degree, key.variant))?;
            (
                Factor1d::NodalH1(family),
                nodal_lexicographic(key.cell, key.degree),
            )
        }
        Variant::Legendre => (Factor1d::LegendreL2, (0..dim).collect()),
    };
    Ok(TensorFactors {
        factors: vec![vec![(factor1d, key.degree); td]],
        lexicographic: vec![lexicographic],
        negate: vec![false],
    })
}

/// Writes the signed outer product of 2 or 3 1D factor slices into component `comp` of `out`
/// (`[basis][value_size]`) via `lex_map` (x-fastest multi-index to element DOF).
fn write_tensor_product(
    out: &mut [f64],
    value_size: usize,
    comp: usize,
    sign: f64,
    lex_map: &[usize],
    f: &[&[f64]],
) {
    match f {
        [f0, f1] => {
            let n0 = f0.len();
            for (a1, &y) in f1.iter().enumerate() {
                let sy = sign * y;
                let row = n0 * a1;
                for (a0, &x) in f0.iter().enumerate() {
                    out[lex_map[row + a0] * value_size + comp] = x * sy;
                }
            }
        }
        [f0, f1, f2] => {
            let (n0, n1) = (f0.len(), f1.len());
            for (a2, &z) in f2.iter().enumerate() {
                let sz = sign * z;
                for (a1, &y) in f1.iter().enumerate() {
                    let syz = y * sz;
                    let base = n0 * (a1 + n1 * a2);
                    for (a0, &x) in f0.iter().enumerate() {
                        out[lex_map[base + a0] * value_size + comp] = x * syz;
                    }
                }
            }
        }
        _ => unreachable!("write_tensor_product only handles 2 or 3 directions"),
    }
}

/// Tabulates a scalar or vector element on a quadrilateral or hexahedron from its 1D tensor
/// factors into `[derivative][point][basis][component]` order.
pub(crate) fn tabulate_tensor(
    cell: CellType,
    dim: usize,
    tf: &TensorFactors,
    points: &[f64],
    nderivs: u32,
) -> Result<ElementTabulation, ElementError> {
    let num_points = ciarlet::validate_tabulate_args(cell, points, nderivs)?;
    let td = tdim(cell);
    let value_size = tf.factors.len();
    debug_assert_eq!(tf.lexicographic.len(), value_size);
    debug_assert_eq!(tf.negate.len(), value_size);
    let num_derivs = if nderivs == 0 { 1 } else { 1 + td };
    if num_points == 0 {
        return Ok(ElementTabulation {
            nderivs,
            num_points: 0,
            dim,
            value_size,
            values: Vec::new(),
        });
    }

    let coords: Vec<Vec<f64>> = (0..td)
        .map(|d| (0..num_points).map(|q| points[q * td + d]).collect())
        .collect();
    let row_stride = dim * value_size;
    let block = num_points * row_stride;
    let mut values = vec![0.0; num_derivs * block];

    for comp in 0..value_size {
        let t1d: Vec<Vec<f64>> = (0..td)
            .map(|d| tf.tabulate_1d(comp, d, &coords[d], nderivs))
            .collect();
        let n_dir: Vec<usize> = (0..td)
            .map(|d| tf.factors[comp][d].1 as usize + 1)
            .collect();
        let lex_map = &tf.lexicographic[comp];
        let sign = if tf.negate[comp] { -1.0 } else { 1.0 };

        for q in 0..num_points {
            let vals: Vec<&[f64]> = (0..td)
                .map(|d| &t1d[d][q * n_dir[d]..(q + 1) * n_dir[d]])
                .collect();
            write_tensor_product(
                &mut values[q * row_stride..(q + 1) * row_stride],
                value_size,
                comp,
                sign,
                lex_map,
                &vals,
            );
            if nderivs == 1 {
                for deriv_dir in 0..td {
                    let mut f = vals.clone();
                    let nd = n_dir[deriv_dir];
                    f[deriv_dir] =
                        &t1d[deriv_dir][(num_points + q) * nd..(num_points + q + 1) * nd];
                    let base = (1 + deriv_dir) * block + q * row_stride;
                    write_tensor_product(
                        &mut values[base..base + row_stride],
                        value_size,
                        comp,
                        sign,
                        lex_map,
                        &f,
                    );
                }
            }
        }
    }

    Ok(ElementTabulation {
        nderivs,
        num_points,
        dim,
        value_size,
        values,
    })
}

/// Tabulates only the distinct basis functions listed in `dofs` (values only, `nderivs == 0`) on
/// a quadrilateral or hexahedron from its 1D tensor factors, returning `[point][dof_idx][component]`
/// where `dof_idx` indexes `dofs`.
pub(crate) fn tabulate_dofs_tensor(
    cell: CellType,
    dim: usize,
    tf: &TensorFactors,
    dofs: &[usize],
    points: &[f64],
) -> Result<Vec<f64>, ElementError> {
    let num_points = ciarlet::validate_tabulate_args(cell, points, 0)?;
    let td = tdim(cell);
    let value_size = tf.factors.len();
    debug_assert!(is_tensor_cell(cell));
    debug_assert_eq!(tf.lexicographic.len(), value_size);
    debug_assert_eq!(tf.negate.len(), value_size);
    let mut dof_to_col = vec![usize::MAX; dim];
    for (col, &dof) in dofs.iter().enumerate() {
        assert!(
            dof < dim,
            "tabulate_dofs_tensor: dof {dof} out of range for dim {dim}"
        );
        assert_eq!(
            dof_to_col[dof],
            usize::MAX,
            "tabulate_dofs_tensor: duplicate dof {dof}"
        );
        dof_to_col[dof] = col;
    }
    let n_dofs = dofs.len();
    if num_points == 0 || n_dofs == 0 {
        return Ok(Vec::new());
    }

    let coords: Vec<Vec<f64>> = (0..td)
        .map(|d| (0..num_points).map(|q| points[q * td + d]).collect())
        .collect();
    let point_stride = n_dofs * value_size;
    let mut values = vec![0.0; num_points * point_stride];

    for comp in 0..value_size {
        let n_dir: [usize; 3] = std::array::from_fn(|d| {
            if d < td {
                tf.factors[comp][d].1 as usize + 1
            } else {
                1
            }
        });
        let n01 = n_dir[0] * n_dir[1];
        let mut active: Vec<(usize, [usize; 3])> = Vec::new();
        for (lex, &dof) in tf.lexicographic[comp].iter().enumerate() {
            let col = dof_to_col[dof];
            if col != usize::MAX {
                active.push((
                    col,
                    [lex % n_dir[0], (lex / n_dir[0]) % n_dir[1], lex / n01],
                ));
            }
        }
        if active.is_empty() {
            continue;
        }
        let t1d: Vec<Vec<f64>> = (0..td)
            .map(|d| tf.tabulate_1d(comp, d, &coords[d], 0))
            .collect();
        let sign = if tf.negate[comp] { -1.0 } else { 1.0 };
        for (q, out_q) in values.chunks_exact_mut(point_stride).enumerate() {
            let f0 = &t1d[0][q * n_dir[0]..(q + 1) * n_dir[0]];
            let f1 = &t1d[1][q * n_dir[1]..(q + 1) * n_dir[1]];
            if td == 2 {
                for &(col, [a0, a1, _]) in &active {
                    out_q[col * value_size + comp] = sign * f0[a0] * f1[a1];
                }
            } else {
                let f2 = &t1d[2][q * n_dir[2]..(q + 1) * n_dir[2]];
                for &(col, [a0, a1, a2]) in &active {
                    out_q[col * value_size + comp] = sign * f0[a0] * f1[a1] * f2[a2];
                }
            }
        }
    }
    Ok(values)
}

/// Row-major `rows × cols` matrix view for rectangular Kronecker assembly.
#[derive(Clone, Copy)]
struct Mat<'a> {
    data: &'a [f64],
    rows: usize,
    cols: usize,
}

impl<'a> Mat<'a> {
    fn new(data: &'a [f64], rows: usize, cols: usize) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self { data, rows, cols }
    }
}

/// Zero-initialised destination buffer for rectangular Kronecker assembly.
struct Dst<'a> {
    data: &'a mut [f64],
    stride: usize,
    col_offset: usize,
}

/// Writes `scale * (outer ⊗ inner)` into zero-initialised `dst`, placing row
/// `lex = i_o * inner.rows + i_i` at `dst.data[row_map(lex) * dst.stride + dst.col_offset..]`.
fn kronecker_into(
    outer: Mat<'_>,
    inner: Mat<'_>,
    scale: f64,
    dst: &mut Dst<'_>,
    row_map: impl Fn(usize) -> usize,
) {
    let out_cols = outer.cols * inner.cols;
    for i_o in 0..outer.rows {
        let ro = &outer.data[i_o * outer.cols..(i_o + 1) * outer.cols];
        for i_i in 0..inner.rows {
            let ri = &inner.data[i_i * inner.cols..(i_i + 1) * inner.cols];
            let row = row_map(i_o * inner.rows + i_i);
            let out_row = &mut dst.data[row * dst.stride + dst.col_offset..][..out_cols];
            for (j_o, &vo) in ro.iter().enumerate() {
                if vo == 0.0 {
                    continue;
                }
                let svo = scale * vo;
                let col = j_o * inner.cols;
                for (j_i, &vi) in ri.iter().enumerate() {
                    out_row[col + j_i] = svo * vi;
                }
            }
        }
    }
}

/// Writes `scale * (m_{d-1} ⊗ ... ⊗ m_0)` (`d = 2` or `3`, `m_0` fastest) into `dst`.
fn kronecker_nd(mats: &[Mat<'_>], scale: f64, dst: &mut Dst<'_>, row_map: impl Fn(usize) -> usize) {
    match mats {
        [m0, m1] => kronecker_into(*m1, *m0, scale, dst, row_map),
        [m0, m1, m2] => {
            let (r10, c10) = (m1.rows * m0.rows, m1.cols * m0.cols);
            let mut m10_data = vec![0.0; r10 * c10];
            let mut mid = Dst {
                data: &mut m10_data,
                stride: c10,
                col_offset: 0,
            };
            kronecker_into(*m1, *m0, 1.0, &mut mid, |lex| lex);
            kronecker_into(*m2, Mat::new(&m10_data, r10, c10), scale, dst, row_map);
        }
        _ => unreachable!("kronecker_nd only handles 2 or 3 factors"),
    }
}

/// Returns the `(factor_degree + 1) × (target_degree + 1)` expansion matrix of a 1D factor in
/// `polyset(Interval, target_degree)`.
fn factor_1d_coefficients(kind: Factor1d, factor_degree: u32, target_degree: u32) -> Vec<f64> {
    let (r, c) = (factor_degree as usize + 1, target_degree as usize + 1);
    debug_assert!(r <= c);
    match kind {
        Factor1d::NodalH1(family) => {
            debug_assert_eq!(r, c);
            Element::get(interval_factor_key(factor_degree, Variant::Nodal(family)))
                .expect("1D interval element already validated")
                .coefficients()
                .to_vec()
        }
        Factor1d::MomentH1 => {
            debug_assert_eq!(r, c);
            moment_h1_coefficients(factor_degree).to_vec()
        }
        Factor1d::LegendreL2 => {
            let mut mat = vec![0.0; r * c];
            for i in 0..r {
                mat[i * c + i] = 1.0;
            }
            mat
        }
    }
}

/// Assembles the lazy `coefficients` table `[dim][component][polyset]` for a tensor-cell element
/// from its 1D factors.
pub(crate) fn assemble_coefficients(key: ElementKey, dim: usize, tf: &TensorFactors) -> Vec<f64> {
    if key.family == Family::Lagrange && key.variant == Variant::Legendre {
        return ciarlet::identity(dim);
    }
    let n_col = key.degree as usize + 1;
    let n_poly = polyset::dim(key.cell, key.degree);
    let value_size = tf.factors.len();
    let mut out = vec![0.0; dim * value_size * n_poly];

    for comp in 0..value_size {
        let owned: Vec<(Vec<f64>, usize)> = tf.factors[comp]
            .iter()
            .map(|&(kind, deg)| {
                (
                    factor_1d_coefficients(kind, deg, key.degree),
                    deg as usize + 1,
                )
            })
            .collect();
        let views: Vec<Mat<'_>> = owned
            .iter()
            .map(|(data, rows)| Mat::new(data, *rows, n_col))
            .collect();
        let scale = if tf.negate[comp] { -1.0 } else { 1.0 };
        let lex_map = &tf.lexicographic[comp];
        let mut dst = Dst {
            data: &mut out,
            stride: value_size * n_poly,
            col_offset: comp * n_poly,
        };
        kronecker_nd(&views, scale, &mut dst, |lex| lex_map[lex]);
    }
    out
}

/// Assembles the lazy `interpolation_matrix` table `[dim][point][component]` for a tensor-cell
/// element.
pub(crate) fn assemble_interpolation_matrix(key: ElementKey, dim: usize) -> Vec<f64> {
    match key.family {
        Family::Lagrange => match key.variant {
            Variant::Nodal(_) => ciarlet::identity(dim),
            Variant::Legendre => {
                let td = tdim(key.cell);
                let n = key.degree as usize + 1;
                let (pts, m1) = ciarlet::lagrange_interpolation(
                    CellType::Interval,
                    key.degree,
                    Variant::Legendre,
                    n,
                )
                .expect("1D Legendre interpolation cannot fail");
                assert_eq!(
                    pts.len(),
                    n,
                    "1D Gauss rule for degree {} must have {n} points, got {}",
                    2 * key.degree,
                    pts.len()
                );
                let views = vec![Mat::new(&m1, n, n); td];
                let mut out = vec![0.0; dim * dim];
                let mut dst = Dst {
                    data: &mut out,
                    stride: dim,
                    col_offset: 0,
                };
                kronecker_nd(&views, 1.0, &mut dst, |lex| lex);
                out
            }
        },
        Family::N1curl | Family::RaviartThomas => {
            crate::moments::assemble_interpolation_matrix(key.family, key.cell, key.degree, dim)
        }
    }
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::CellType;
    use tetraloma_refcell::{NodeFamily, RefCellError, gauss_rule, lagrange_points, tdim};

    use super::*;
    use crate::{Element, ElementKey, ElementTabulation, Family, Generator, Variant};

    const TOL: f64 = 1e-12;

    fn lagrange(cell: CellType, degree: u32, variant: Variant) -> ElementKey {
        ElementKey {
            family: Family::Lagrange,
            cell,
            degree,
            variant,
        }
    }

    /// Reference dense construction for tensor cells (section 26: "used there only by tests, for
    /// p <= 8").
    fn dense_tabulate(key: ElementKey, points: &[f64], nderivs: u32) -> ElementTabulation {
        let dim = crate::layout::build_lagrange_layout(key).dim;
        let data = crate::ciarlet::build_lagrange_dense(key, dim).unwrap();
        crate::ciarlet::tabulate_from_coefficients(
            key.cell,
            key.degree,
            dim,
            1,
            &data.coefficients,
            points,
            nderivs,
        )
        .unwrap()
    }

    fn tensor_grid(coords: &[f64], td: usize) -> Vec<f64> {
        let m = coords.len();
        let mut pts = Vec::with_capacity(m.pow(td as u32) * td);
        for idx in 0..m.pow(td as u32) {
            let mut rem = idx;
            for _ in 0..td {
                pts.push(coords[rem % m]);
                rem /= m;
            }
        }
        pts
    }

    /// M11 acceptance A11: on quadrilaterals and hexahedra, the product of the tensor factors
    /// reproduces the dense construction's values and first derivatives to 1e-12 for p <= 8.
    #[test]
    fn factors_reproduce_dense_construction() {
        let coords_1d = [0.0, 0.19, 0.63, 1.0];
        let variants = [
            Variant::Nodal(NodeFamily::Equispaced),
            Variant::Nodal(NodeFamily::Gll),
            Variant::Legendre,
        ];

        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let td = tdim(cell);
            let points = tensor_grid(&coords_1d, td);
            let npts = points.len() / td;
            let per_dir: Vec<Vec<f64>> = (0..td)
                .map(|d| (0..npts).map(|q| points[q * td + d]).collect())
                .collect();

            for variant in variants {
                for degree in 0..=8 {
                    let key = lagrange(cell, degree, variant);
                    let el = Element::get(key).unwrap();
                    let tf = el.tensor_factors().expect("tensor cell has tensor factors");
                    assert_eq!((tf.factors.len(), tf.factors[0].len()), (1, td));
                    assert_eq!(tf.negate, vec![false]);

                    let t1d: Vec<Vec<f64>> = (0..td)
                        .map(|d| tf.tabulate_1d(0, d, &per_dir[d], 1))
                        .collect();
                    let n_dir: Vec<usize> = t1d.iter().map(|t| t.len() / (2 * npts)).collect();
                    let dim = el.dim();
                    assert_eq!(n_dir.iter().product::<usize>(), dim);
                    assert_eq!(tf.lexicographic[0].len(), dim);

                    let dense = dense_tabulate(key, &points, 1);
                    assert_eq!(
                        (dense.nderivs, dense.num_points, dense.dim, dense.value_size),
                        (1, npts, dim, 1)
                    );

                    let mut got = vec![0.0; (1 + td) * npts * dim];
                    for q in 0..npts {
                        for lex in 0..dim {
                            let dof = tf.lexicographic[0][lex];
                            let mut rem = lex;
                            let mut a = [0usize; 3];
                            for d in 0..td {
                                a[d] = rem % n_dir[d];
                                rem /= n_dir[d];
                            }
                            let val_at = |d: usize, deriv: usize| {
                                t1d[d][(deriv * npts + q) * n_dir[d] + a[d]]
                            };
                            got[q * dim + dof] = (0..td).map(|d| val_at(d, 0)).product();
                            for deriv_dir in 0..td {
                                let prod: f64 = (0..td)
                                    .map(|d| val_at(d, usize::from(d == deriv_dir)))
                                    .product();
                                got[((1 + deriv_dir) * npts + q) * dim + dof] = prod;
                            }
                        }
                    }

                    let block = npts * dim;
                    for d in 0..=td {
                        let want = &dense.values[d * block..(d + 1) * block];
                        let actual = &got[d * block..(d + 1) * block];
                        let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                        for (idx, (&g, &w)) in actual.iter().zip(want).enumerate() {
                            let err = (g - w).abs() / scale;
                            assert!(
                                err <= TOL,
                                "{key:?} deriv {d} entry {idx}: {g} vs {w} (rel err {err:e})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn non_tensor_cells_and_lexicographic_node_map() {
        for cell in [
            CellType::Interval,
            CellType::Triangle,
            CellType::Tetrahedron,
            CellType::Prism,
            CellType::Pyramid,
        ] {
            let el =
                Element::get(lagrange(cell, 2, Variant::Nodal(NodeFamily::Equispaced))).unwrap();
            assert!(el.tensor_factors().is_none(), "{cell:?}");
        }
        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let td = tdim(cell);
            for family in [NodeFamily::Equispaced, NodeFamily::Gll] {
                for degree in [1u32, 2, 3, 5, 10, 20] {
                    let line = lagrange_points(CellType::Interval, degree, family).unwrap();
                    let cell_pts = lagrange_points(cell, degree, family).unwrap();
                    let n = degree as usize + 1;
                    let lex = nodal_lexicographic(cell, degree);
                    assert_eq!(lex.len(), n.pow(td as u32));
                    for (idx, &dof) in lex.iter().enumerate() {
                        let mut rem = idx;
                        for d in 0..td {
                            assert!((cell_pts[dof * td + d] - line[rem % n]).abs() < 1e-15);
                            rem /= n;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn high_degree_hexahedron_stays_lazy_and_matches_dense_tables() {
        for variant in [
            Variant::Nodal(NodeFamily::Gll),
            Variant::Nodal(NodeFamily::Equispaced),
            Variant::Legendre,
        ] {
            // Use fresh `Element::build` instances here so laziness checks are independent of
            // process-wide cache state and test execution order.
            let el = Element::build(lagrange(CellType::Hexahedron, 20, variant)).unwrap();
            assert_eq!(el.dim(), 9261);
            assert_eq!(el.lazy_tables_initialised(), (false, false));
            let tab = el.tabulate(&[0.23, 0.41, 0.79], 1).unwrap();
            assert_eq!(
                (tab.nderivs, tab.num_points, tab.dim, tab.value_size),
                (1, 1, 9261, 1)
            );
            if matches!(variant, Variant::Nodal(_)) {
                let sum: f64 = tab.values[..9261].iter().sum();
                let lebesgue: f64 = tab.values[..9261].iter().map(|v| v.abs()).sum();
                assert!(
                    (sum - 1.0).abs() <= TOL * lebesgue.max(1.0),
                    "{variant:?}: sum={sum}, lebesgue={lebesgue}"
                );
                assert!(
                    el.base_transformation(CellType::Interval, Generator::Reversal)
                        .is_some()
                );
                assert!(
                    el.base_transformation(CellType::Quadrilateral, Generator::Rotation)
                        .is_some()
                );
            }
            assert_eq!(el.lazy_tables_initialised(), (false, false));

            for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
                for degree in [0u32, 1, 2, 4] {
                    let key = lagrange(cell, degree, variant);
                    let e = Element::build(key).unwrap();
                    assert_eq!(e.lazy_tables_initialised(), (false, false));
                    let dense = crate::ciarlet::build_lagrange_dense(key, e.dim()).unwrap();

                    let c_got = e.coefficients();
                    assert_eq!(e.lazy_tables_initialised(), (true, false));
                    assert_eq!(c_got.len(), dense.coefficients.len());
                    let c_scale = dense
                        .coefficients
                        .iter()
                        .fold(1.0_f64, |m, v| m.max(v.abs()));
                    assert!(
                        c_got
                            .iter()
                            .zip(&dense.coefficients)
                            .all(|(&g, &w)| (g - w).abs() / c_scale <= TOL)
                    );

                    assert_eq!(e.interpolation_points(), dense.interpolation_points);
                    let m_got = e.interpolation_matrix();
                    assert_eq!(e.lazy_tables_initialised(), (true, true));
                    assert_eq!(m_got.len(), dense.interpolation_matrix.len());
                    let m_scale = dense
                        .interpolation_matrix
                        .iter()
                        .fold(1.0_f64, |m, v| m.max(v.abs()));
                    assert!(
                        m_got
                            .iter()
                            .zip(&dense.interpolation_matrix)
                            .all(|(&g, &w)| (g - w).abs() / m_scale <= TOL)
                    );
                }
            }
        }
    }

    #[test]
    fn degree_zero_empty_points_and_tensor_tabulate_errors() {
        let q0 = Element::get(lagrange(
            CellType::Quadrilateral,
            0,
            Variant::Nodal(NodeFamily::Gll),
        ))
        .unwrap();
        let tf = q0.tensor_factors().unwrap();
        assert_eq!(
            tf.factors,
            vec![vec![(Factor1d::NodalH1(NodeFamily::Gll), 0); 2]]
        );
        assert_eq!(tf.lexicographic, vec![vec![0]]);
        assert_eq!(tf.negate, vec![false]);
        assert!(tf.tabulate_1d(0, 0, &[], 0).is_empty() && tf.tabulate_1d(0, 0, &[], 1).is_empty());
        assert_eq!(
            tf.tabulate_1d(0, 0, &[0.1, 0.9], 1),
            vec![1.0, 1.0, 0.0, 0.0]
        );

        let h2 = Element::get(lagrange(CellType::Hexahedron, 2, Variant::Legendre)).unwrap();
        let ltf = h2.tensor_factors().unwrap();
        assert!(
            ltf.tabulate_1d(0, 0, &[], 0).is_empty() && ltf.tabulate_1d(0, 0, &[], 1).is_empty()
        );
        assert_eq!(
            h2.tabulate(&[0.1], 2),
            Err(ElementError::RefCell(
                RefCellError::UnsupportedDerivativeOrder(2)
            ))
        );
        assert_eq!(
            h2.tabulate(&[0.1, 0.2], 0),
            Err(ElementError::RefCell(RefCellError::PointsShape {
                len: 2,
                tdim: 3
            }))
        );
        for nd in [0, 1] {
            let empty = h2.tabulate(&[], nd).unwrap();
            assert_eq!(
                (empty.nderivs, empty.num_points, empty.dim, empty.value_size),
                (nd, 0, 27, 1)
            );
            assert!(empty.values.is_empty());
        }
    }

    fn moment_h1_factors(degree: u32) -> TensorFactors {
        TensorFactors {
            factors: vec![vec![(Factor1d::MomentH1, degree)]],
            lexicographic: vec![(0..=degree as usize).collect()],
            negate: vec![false],
        }
    }

    #[test]
    fn moment_h1_values_dual_identity_and_reproduction() {
        // Keep MOMENT_H1_MAX_DEGREE tied to layout.rs's tensor-cell degree limits.
        assert_eq!(
            crate::layout::hcurl_hdiv_max_degree(CellType::Quadrilateral),
            Some(MOMENT_H1_MAX_DEGREE)
        );
        assert_eq!(
            crate::layout::hcurl_hdiv_max_degree(CellType::Hexahedron),
            Some(MOMENT_H1_MAX_DEGREE)
        );
        assert_eq!(
            crate::layout::lagrange_max_degree(CellType::Interval),
            Some(MOMENT_H1_MAX_DEGREE)
        );

        let test_pts = [0.0, 0.13, 0.37, 0.5, 0.71, 0.89, 1.0];
        let npts = test_pts.len();

        for d in 1..=20u32 {
            let nb = d as usize + 1;
            let tf = moment_h1_factors(d);

            // Empty points return an empty table for both derivative orders.
            assert!(
                tf.tabulate_1d(0, 0, &[], 0).is_empty() && tf.tabulate_1d(0, 0, &[], 1).is_empty(),
                "MomentH1 d={d}: empty points"
            );

            // Dual basis at endpoints: phi_j(0) = delta_{0,j}, phi_j(1) = delta_{1,j}.
            let end_vals = tf.tabulate_1d(0, 0, &[0.0, 1.0], 0);
            assert_eq!(end_vals.len(), 2 * nb);
            for (e_idx, row) in end_vals.chunks_exact(nb).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    let want = if j == e_idx { 1.0 } else { 0.0 };
                    assert!(
                        (v - want).abs() <= TOL,
                        "MomentH1 d={d} endpoint {e_idx} basis {j}: got {v}, want {want}"
                    );
                }
            }

            // Dual basis interior Legendre moments (using a degree-2d rule, strictly higher than
            // the 2d-2 construction rule): int_0^1 phi_j(t) psi_m(t) dt = delta_{2+m, j}.
            if d >= 2 {
                let rule = gauss_rule(CellType::Interval, 2 * d);
                let nq = rule.weights.len();
                let phi = tf.tabulate_1d(0, 0, &rule.points, 0);
                let psi = polyset::tabulate(CellType::Interval, d - 2, &rule.points, 0);
                for m in 0..(d as usize - 1) {
                    let psi_m = &psi[m * nq..(m + 1) * nq];
                    for j in 0..nb {
                        let moment: f64 = (0..nq)
                            .map(|q| rule.weights[q] * phi[q * nb + j] * psi_m[q])
                            .sum();
                        let want = if j == 2 + m { 1.0 } else { 0.0 };
                        assert!(
                            (moment - want).abs() <= TOL,
                            "MomentH1 d={d} moment m={m} basis {j}: got {moment}, want {want}"
                        );
                    }
                }
            }

            // Tabulate values and first derivatives at test points.
            let tab = tf.tabulate_1d(0, 0, &test_pts, 1);
            assert_eq!(tab.len(), 2 * npts * nb);
            let tab_vals_only = tf.tabulate_1d(0, 0, &test_pts, 0);
            assert_eq!(tab_vals_only, &tab[..npts * nb]);

            // Linear case: phi_0(t) = 1 - t, phi_1(t) = t.
            if d == 1 {
                for (q, &t) in test_pts.iter().enumerate() {
                    assert!((tab[q * 2] - (1.0 - t)).abs() <= 1e-14);
                    assert!((tab[q * 2 + 1] - t).abs() <= 1e-14);
                    assert!((tab[(npts + q) * 2] + 1.0).abs() <= 1e-14);
                    assert!((tab[(npts + q) * 2 + 1] - 1.0).abs() <= 1e-14);
                }
            }

            // Constant reproduction: 1 = phi_0 + phi_1 (d=1) or phi_0 + phi_1 + phi_2 (d>=2).
            let const_terms = if d == 1 { 2 } else { 3 };
            for q in 0..npts {
                let sum_v: f64 = tab[q * nb..q * nb + const_terms].iter().sum();
                let sum_dv: f64 = tab[(npts + q) * nb..(npts + q) * nb + const_terms]
                    .iter()
                    .sum();
                assert!(
                    (sum_v - 1.0).abs() <= TOL,
                    "MomentH1 d={d} q={q}: constant sum {sum_v}"
                );
                assert!(
                    sum_dv.abs() <= TOL * (d * d) as f64,
                    "MomentH1 d={d} q={q}: constant deriv sum {sum_dv}"
                );
            }

            // Exact reproduction of every polyset basis function psi_k (values and derivatives).
            let psi_end = polyset::tabulate(CellType::Interval, d, &[0.0, 1.0], 0);
            let psi_test = polyset::tabulate(CellType::Interval, d, &test_pts, 1);
            for k in 0..nb {
                let mut c = vec![0.0; nb];
                c[0] = psi_end[k * 2];
                c[1] = psi_end[k * 2 + 1];
                if k + 2 < nb {
                    c[k + 2] = 1.0;
                }
                for deriv in 0..2 {
                    let want_row = &psi_test[(deriv * nb + k) * npts..(deriv * nb + k + 1) * npts];
                    let row_scale = want_row.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                    for (q, &want) in want_row.iter().enumerate() {
                        let base = (deriv * npts + q) * nb;
                        let terms = c.iter().zip(&tab[base..base + nb]);
                        let got: f64 = terms.clone().map(|(&ci, &bi)| ci * bi).sum();
                        let term_scale: f64 = terms.map(|(&ci, &bi)| (ci * bi).abs()).sum();
                        let scale = row_scale.max(term_scale);
                        let err = (got - want).abs() / scale;
                        assert!(
                            err <= TOL,
                            "MomentH1 d={d} reproduce psi_{k} deriv {deriv} q={q}: {got} vs {want} (rel {err:e})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn moment_h1_derivatives_match_central_differences() {
        let h = 1e-6;
        let pts = [0.13, 0.37, 0.5, 0.71, 0.89];
        let pts_p: Vec<f64> = pts.iter().map(|&t| t + h).collect();
        let pts_m: Vec<f64> = pts.iter().map(|&t| t - h).collect();
        let npts = pts.len();

        for d in 1..=20u32 {
            let nb = d as usize + 1;
            let tf = moment_h1_factors(d);
            let tab = tf.tabulate_1d(0, 0, &pts, 1);
            let tp = tf.tabulate_1d(0, 0, &pts_p, 0);
            let tm = tf.tabulate_1d(0, 0, &pts_m, 0);
            let derivs = &tab[npts * nb..];
            let scale = derivs.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            // Truncation error of central difference scales with h^2 * f''' ~ h^2 * d^4 * |f'|.
            let fd_tol = 1e-9 * scale * ((d as f64).powi(4)).max(1.0);
            for (idx, &dv) in derivs.iter().enumerate() {
                let fd = (tp[idx] - tm[idx]) / (2.0 * h);
                assert!(
                    (fd - dv).abs() <= fd_tol,
                    "MomentH1 d={d} idx={idx}: fd={fd} vs analytic={dv} (diff {:e}, tol {:e})",
                    (fd - dv).abs(),
                    fd_tol
                );
            }
        }
    }

    #[test]
    fn moment_h1_reversal_symmetry() {
        let pts = [0.0, 0.11, 0.27, 0.43, 0.68, 0.91, 1.0];
        let rev: Vec<f64> = pts.iter().map(|&t| 1.0 - t).collect();
        let npts = pts.len();

        for d in 1..=20u32 {
            let nb = d as usize + 1;
            let tf = moment_h1_factors(d);
            let cached_a = moment_h1_coefficients(d);
            let cached_b = moment_h1_coefficients(d);
            assert_eq!(cached_a.len(), nb * nb);
            assert!(std::ptr::eq(cached_a.as_ptr(), cached_b.as_ptr()));
            let t_fwd = tf.tabulate_1d(0, 0, &pts, 1);
            let t_rev = tf.tabulate_1d(0, 0, &rev, 1);

            for deriv in 0..2 {
                let deriv_sign = if deriv == 0 { 1.0 } else { -1.0 };
                let fwd_block = &t_fwd[deriv * npts * nb..(deriv + 1) * npts * nb];
                let rev_block = &t_rev[deriv * npts * nb..(deriv + 1) * npts * nb];
                let scale = fwd_block.iter().fold(1.0_f64, |m, v| m.max(v.abs()));

                for q in 0..npts {
                    let f = &fwd_block[q * nb..(q + 1) * nb];
                    let r = &rev_block[q * nb..(q + 1) * nb];
                    assert!(
                        (r[0] - deriv_sign * f[1]).abs() <= TOL * scale,
                        "MomentH1 d={d} deriv {deriv} q={q}: phi_0(1-t) vs phi_1(t)"
                    );
                    assert!(
                        (r[1] - deriv_sign * f[0]).abs() <= TOL * scale,
                        "MomentH1 d={d} deriv {deriv} q={q}: phi_1(1-t) vs phi_0(t)"
                    );
                    for m in 0..(nb - 2) {
                        let parity = if m % 2 == 0 { 1.0 } else { -1.0 };
                        let want = deriv_sign * parity * f[2 + m];
                        assert!(
                            (r[2 + m] - want).abs() <= TOL * scale,
                            "MomentH1 d={d} deriv {deriv} q={q} m={m}: {} vs {want}",
                            r[2 + m]
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "unsupported 1D factor")]
    fn tabulate_1d_panics_on_moment_h1_degree_zero() {
        let tf = moment_h1_factors(0);
        let _ = tf.tabulate_1d(0, 0, &[0.5], 0);
    }

    #[test]
    #[should_panic(expected = "unsupported 1D factor")]
    fn tabulate_1d_panics_on_moment_h1_degree_zero_empty_points() {
        let tf = moment_h1_factors(0);
        let _ = tf.tabulate_1d(0, 0, &[], 0);
    }

    #[test]
    #[should_panic(expected = "unsupported 1D factor")]
    fn tabulate_1d_panics_on_moment_h1_degree_above_max() {
        let tf = moment_h1_factors(21);
        let _ = tf.tabulate_1d(0, 0, &[0.5], 0);
    }

    #[test]
    #[should_panic(expected = "unsupported 1D factor")]
    fn tabulate_1d_panics_on_unsupported_nodal_degree() {
        let tf = TensorFactors {
            factors: vec![vec![(Factor1d::NodalH1(NodeFamily::Gll), 21)]],
            lexicographic: vec![Vec::new()],
            negate: vec![false],
        };
        let _ = tf.tabulate_1d(0, 0, &[0.5], 0);
    }

    #[test]
    #[should_panic(expected = "unsupported 1D factor")]
    fn tabulate_1d_panics_on_unsupported_legendre_degree() {
        let tf = TensorFactors {
            factors: vec![vec![(Factor1d::LegendreL2, 21)]],
            lexicographic: vec![Vec::new()],
            negate: vec![false],
        };
        let _ = tf.tabulate_1d(0, 0, &[0.5], 0);
    }

    #[test]
    #[should_panic(expected = "derivative order 2 is not supported")]
    fn tabulate_1d_panics_above_order_1() {
        let el = Element::get(lagrange(
            CellType::Quadrilateral,
            2,
            Variant::Nodal(NodeFamily::Gll),
        ))
        .unwrap();
        let _ = el.tensor_factors().unwrap().tabulate_1d(0, 0, &[0.5], 2);
    }

    #[test]
    #[should_panic(expected = "component 1 out of range")]
    fn tabulate_1d_panics_on_bad_component() {
        let el = Element::get(lagrange(CellType::Quadrilateral, 1, Variant::Legendre)).unwrap();
        let _ = el.tensor_factors().unwrap().tabulate_1d(1, 0, &[0.5], 0);
    }

    #[test]
    #[should_panic(expected = "direction 2 out of range")]
    fn tabulate_1d_panics_on_bad_direction() {
        let el = Element::get(lagrange(CellType::Quadrilateral, 1, Variant::Legendre)).unwrap();
        let _ = el.tensor_factors().unwrap().tabulate_1d(0, 2, &[0.5], 0);
    }

    #[test]
    fn interval_factor_key_builds_interval_lagrange_keys() {
        assert_eq!(
            interval_factor_key(3, Variant::Nodal(NodeFamily::Gll)),
            lagrange(CellType::Interval, 3, Variant::Nodal(NodeFamily::Gll))
        );
        assert_eq!(
            interval_factor_key(2, Variant::Legendre),
            lagrange(CellType::Interval, 2, Variant::Legendre)
        );
    }

    /// Reference dense Ciarlet construction for vector tensor elements (`RTCE`, `RTCF`, `NCE`,
    /// `NCF`; section 26: "used there only by tests, for p <= 8"), reusing `moments.rs`.
    fn dense_vector_coefficients(key: ElementKey) -> (usize, Vec<f64>) {
        let dim = crate::layout::build_hcurl_hdiv_layout(key).dim;
        let td = tdim(key.cell);
        let p = key.degree as usize;
        let n_col = p + 1;
        let n_poly = polyset::dim(key.cell, key.degree);
        let stride = td * n_poly;
        let is_curl = key.family == Family::N1curl;

        let mut span = vec![0.0; dim * stride];
        let mut row = 0usize;
        for comp in 0..td {
            let lim: [usize; 3] = std::array::from_fn(|d| {
                if d >= td {
                    1
                } else if is_curl == (d == comp) {
                    p
                } else {
                    p + 1
                }
            });
            for j2 in 0..lim[2] {
                for j1 in 0..lim[1] {
                    for j0 in 0..lim[0] {
                        let k = j0 + n_col * (j1 + n_col * j2);
                        span[row * stride + comp * n_poly + k] = 1.0;
                        row += 1;
                    }
                }
            }
        }
        debug_assert_eq!(row, dim);

        let moments = crate::moments::all_entity_moments(key.family, key.cell, key.degree);
        let blocks: Vec<ciarlet::FunctionalBlock<'_>> = moments
            .iter()
            .map(crate::moments::EntityMoments::as_block)
            .collect();
        let coeffs = ciarlet::solve_ciarlet_coefficients_from_blocks(
            key.cell,
            key.degree,
            dim,
            td,
            Some(&span),
            &blocks,
        )
        .expect("vector tensor dual matrix is non-singular");
        (dim, coeffs)
    }

    /// Reference dense vector construction for tensor cells (section 26: "used there only by
    /// tests, for p <= 8").
    fn dense_vector_tabulate(key: ElementKey, points: &[f64], nderivs: u32) -> ElementTabulation {
        let (dim, coeffs) = dense_vector_coefficients(key);
        ciarlet::tabulate_from_coefficients(
            key.cell,
            key.degree,
            dim,
            tdim(key.cell),
            &coeffs,
            points,
            nderivs,
        )
        .unwrap()
    }

    /// Looks up a validated tensor-cell vector element through `Element::get` and returns its
    /// dimension and cloned `TensorFactors`.
    fn hcurl_hdiv_factors_for_test(key: ElementKey) -> (usize, TensorFactors) {
        let el = Element::get(key).unwrap();
        (el.dim(), el.tensor_factors().unwrap().clone())
    }

    /// M12 acceptance A11: on quadrilaterals and hexahedra, the product of the tensor factors
    /// (negated where `negate[c]` is true) reproduces the dense construction's values and first
    /// derivatives to 1e-12 for p <= 8.
    #[test]
    fn hcurl_hdiv_factors_reproduce_dense_construction() {
        let coords_1d = [0.0, 0.19, 0.63, 1.0];

        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let td = tdim(cell);
            let points = tensor_grid(&coords_1d, td);
            let npts = points.len() / td;
            let per_dir: Vec<Vec<f64>> = (0..td)
                .map(|d| (0..npts).map(|q| points[q * td + d]).collect())
                .collect();

            for family in [Family::N1curl, Family::RaviartThomas] {
                let want_negate: &[bool] = match (cell, family) {
                    (CellType::Quadrilateral, Family::N1curl) => &[false, false],
                    (CellType::Quadrilateral, Family::RaviartThomas) => &[true, false],
                    (CellType::Hexahedron, Family::N1curl) => &[false, false, false],
                    (CellType::Hexahedron, Family::RaviartThomas) => &[false, true, false],
                    _ => unreachable!(),
                };

                for degree in 1..=8 {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    let (dim, tf) = hcurl_hdiv_factors_for_test(key);
                    assert_eq!(tf.factors.len(), td, "{key:?}");
                    assert_eq!(tf.lexicographic.len(), td, "{key:?}");
                    assert_eq!(tf.negate.as_slice(), want_negate, "{key:?}");

                    let dense = dense_vector_tabulate(key, &points, 1);
                    assert_eq!(
                        (dense.nderivs, dense.num_points, dense.dim, dense.value_size),
                        (1, npts, dim, td)
                    );

                    let mut seen = vec![false; dim];
                    let mut got = vec![0.0; (1 + td) * npts * dim * td];
                    for c in 0..td {
                        assert_eq!(tf.factors[c].len(), td, "{key:?} comp {c}");
                        let t1d: Vec<Vec<f64>> = (0..td)
                            .map(|d| tf.tabulate_1d(c, d, &per_dir[d], 1))
                            .collect();
                        let n_dir: Vec<usize> = t1d.iter().map(|t| t.len() / (2 * npts)).collect();
                        let comp_dim: usize = n_dir.iter().product();
                        assert_eq!(tf.lexicographic[c].len(), comp_dim, "{key:?} comp {c}");
                        let sign = if tf.negate[c] { -1.0 } else { 1.0 };

                        for &dof in &tf.lexicographic[c] {
                            assert!(dof < dim && !seen[dof], "{key:?}: duplicate/bad dof {dof}");
                            seen[dof] = true;
                        }

                        for q in 0..npts {
                            for (lex, &dof) in tf.lexicographic[c].iter().enumerate() {
                                let mut rem = lex;
                                let mut a = [0usize; 3];
                                for d in 0..td {
                                    a[d] = rem % n_dir[d];
                                    rem /= n_dir[d];
                                }
                                let val_at = |d: usize, deriv: usize| {
                                    t1d[d][(deriv * npts + q) * n_dir[d] + a[d]]
                                };
                                got[(q * dim + dof) * td + c] =
                                    sign * (0..td).map(|d| val_at(d, 0)).product::<f64>();
                                for deriv_dir in 0..td {
                                    let prod: f64 = (0..td)
                                        .map(|d| val_at(d, usize::from(d == deriv_dir)))
                                        .product();
                                    got[(((1 + deriv_dir) * npts + q) * dim + dof) * td + c] =
                                        sign * prod;
                                }
                            }
                        }
                    }
                    assert!(seen.iter().all(|&b| b), "{key:?}: missing DOFs");

                    let block = npts * dim * td;
                    for d in 0..=td {
                        let want = &dense.values[d * block..(d + 1) * block];
                        let actual = &got[d * block..(d + 1) * block];
                        let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                        for (idx, (&g, &w)) in actual.iter().zip(want).enumerate() {
                            let err = (g - w).abs() / scale;
                            assert!(
                                err <= TOL,
                                "{key:?} deriv {d} entry {idx}: {g} vs {w} (rel err {err:e})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vector_tensor_tabulate_and_lazy_tables_match_dense_construction() {
        let coords_1d = [0.0, 0.27, 0.73, 1.0];
        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let td = tdim(cell);
            let pts = tensor_grid(&coords_1d, td);
            let npts = pts.len() / td;
            for family in [Family::N1curl, Family::RaviartThomas] {
                for degree in 1..=4u32 {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    let (dim, tf) = hcurl_hdiv_factors_for_test(key);
                    let (l2, mh1) = (
                        (Factor1d::LegendreL2, degree - 1),
                        (Factor1d::MomentH1, degree),
                    );
                    let want_factors: Vec<Vec<(Factor1d, u32)>> = match (cell, family) {
                        (CellType::Quadrilateral, Family::N1curl) => {
                            vec![vec![l2, mh1], vec![mh1, l2]]
                        }
                        (CellType::Quadrilateral, Family::RaviartThomas) => {
                            vec![vec![mh1, l2], vec![l2, mh1]]
                        }
                        (CellType::Hexahedron, Family::N1curl) => {
                            vec![vec![l2, mh1, mh1], vec![mh1, l2, mh1], vec![mh1, mh1, l2]]
                        }
                        (CellType::Hexahedron, Family::RaviartThomas) => {
                            vec![vec![mh1, l2, l2], vec![l2, mh1, l2], vec![l2, l2, mh1]]
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(tf.factors, want_factors, "{key:?}");

                    // tabulate_tensor (0 and 1 derivs) matches dense reference.
                    let (dense_dim, dense_coeffs) = dense_vector_coefficients(key);
                    assert_eq!(dense_dim, dim);
                    let dense = ciarlet::tabulate_from_coefficients(
                        cell,
                        degree,
                        dim,
                        td,
                        &dense_coeffs,
                        &pts,
                        1,
                    )
                    .unwrap();
                    let tab1 = tabulate_tensor(cell, dim, &tf, &pts, 1).unwrap();
                    let tab0 = tabulate_tensor(cell, dim, &tf, &pts, 0).unwrap();
                    assert_eq!(tab0.values, &tab1.values[..npts * dim * td]);
                    let block = npts * dim * td;
                    for d in 0..=td {
                        let want = &dense.values[d * block..(d + 1) * block];
                        let got = &tab1.values[d * block..(d + 1) * block];
                        let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                        assert!(
                            got.iter()
                                .zip(want)
                                .all(|(&g, &w)| (g - w).abs() / scale <= TOL),
                            "{key:?} tabulate_tensor deriv {d}"
                        );
                    }

                    // Lazy coefficients match dense Ciarlet coefficients entry-by-entry.
                    let c_got = assemble_coefficients(key, dim, &tf);
                    assert_eq!(c_got.len(), dense_coeffs.len());
                    let c_scale = dense_coeffs.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                    assert!(
                        c_got
                            .iter()
                            .zip(&dense_coeffs)
                            .all(|(&g, &w)| (g - w).abs() / c_scale <= TOL),
                        "{key:?} assemble_coefficients"
                    );

                    // Lazy interpolation matrix satisfies M * B = I_dim.
                    let blocks = crate::moments::all_entity_moments(family, cell, degree);
                    let ipts = crate::moments::collect_interpolation_points(&blocks);
                    let m = ipts.len() / td;
                    let imat = assemble_interpolation_matrix(key, dim);
                    assert_eq!(imat.len(), dim * m * td);
                    let b = tabulate_tensor(cell, dim, &tf, &ipts, 0).unwrap();
                    for i in 0..dim {
                        let m_row = &imat[i * m * td..(i + 1) * m * td];
                        let nz: Vec<(usize, usize, f64)> = m_row
                            .iter()
                            .enumerate()
                            .filter(|&(_, &v)| v != 0.0)
                            .map(|(col, &v)| (col / td, col % td, v))
                            .collect();
                        for j in 0..dim {
                            let val: f64 = nz
                                .iter()
                                .map(|&(q, c, w)| w * b.values[(q * dim + j) * td + c])
                                .sum();
                            let want = if i == j { 1.0 } else { 0.0 };
                            assert!(
                                (val - want).abs() <= TOL,
                                "{key:?} M*B[{i},{j}] = {val} (want {want})"
                            );
                        }
                    }
                }

                // For p = 5..=8, verify `tabulate_tensor` agrees with the explicit 1D factor
                // product (which A11 compares to the dense construction for p = 1..=8).
                let per_dir: Vec<Vec<f64>> = (0..td)
                    .map(|d| (0..npts).map(|q| pts[q * td + d]).collect())
                    .collect();
                for degree in 5..=8u32 {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    let (dim, tf) = hcurl_hdiv_factors_for_test(key);
                    let tab = tabulate_tensor(cell, dim, &tf, &pts, 1).unwrap();
                    let mut ref_vals = vec![0.0; (1 + td) * npts * dim * td];
                    for comp in 0..td {
                        let t1d: Vec<Vec<f64>> = (0..td)
                            .map(|d| tf.tabulate_1d(comp, d, &per_dir[d], 1))
                            .collect();
                        let n_dir: Vec<usize> = t1d.iter().map(|t| t.len() / (2 * npts)).collect();
                        let sign = if tf.negate[comp] { -1.0 } else { 1.0 };
                        for q in 0..npts {
                            for (lex, &dof) in tf.lexicographic[comp].iter().enumerate() {
                                let mut rem = lex;
                                let mut a = [0usize; 3];
                                for d in 0..td {
                                    a[d] = rem % n_dir[d];
                                    rem /= n_dir[d];
                                }
                                let val_at = |d: usize, deriv: usize| {
                                    t1d[d][(deriv * npts + q) * n_dir[d] + a[d]]
                                };
                                ref_vals[(q * dim + dof) * td + comp] =
                                    sign * (0..td).map(|d| val_at(d, 0)).product::<f64>();
                                for deriv_dir in 0..td {
                                    let prod: f64 = (0..td)
                                        .map(|d| val_at(d, usize::from(d == deriv_dir)))
                                        .product();
                                    ref_vals
                                        [(((1 + deriv_dir) * npts + q) * dim + dof) * td + comp] =
                                        sign * prod;
                                }
                            }
                        }
                    }
                    let block = npts * dim * td;
                    for d in 0..=td {
                        let want = &ref_vals[d * block..(d + 1) * block];
                        let got = &tab.values[d * block..(d + 1) * block];
                        let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                        assert!(
                            got.iter()
                                .zip(want)
                                .all(|(&g, &w)| (g - w).abs() / scale <= TOL),
                            "{key:?} tabulate_tensor vs factor product deriv {d}"
                        );
                    }
                }
            }
        }

        // Empty points and error paths on vector tabulate_tensor.
        let ncf2 = ElementKey {
            family: Family::RaviartThomas,
            cell: CellType::Hexahedron,
            degree: 2,
            variant: Variant::Legendre,
        };
        let (dim, tf) = hcurl_hdiv_factors_for_test(ncf2);
        for nd in [0, 1] {
            let empty = tabulate_tensor(CellType::Hexahedron, dim, &tf, &[], nd).unwrap();
            assert_eq!(
                (empty.nderivs, empty.num_points, empty.dim, empty.value_size),
                (nd, 0, dim, 3)
            );
            assert!(empty.values.is_empty());
        }
        assert_eq!(
            tabulate_tensor(CellType::Hexahedron, dim, &tf, &[0.1, 0.2, 0.3], 2),
            Err(ElementError::RefCell(
                RefCellError::UnsupportedDerivativeOrder(2)
            ))
        );
        assert_eq!(
            tabulate_tensor(CellType::Hexahedron, dim, &tf, &[0.1, 0.2], 0),
            Err(ElementError::RefCell(RefCellError::PointsShape {
                len: 2,
                tdim: 3
            }))
        );
    }

    #[test]
    fn vector_tensor_coefficients_match_tabulate_at_higher_degrees() {
        let quad_pts = [0.0, 0.37, 0.19, 0.73, 0.67, 0.23, 1.0, 0.61];
        let hex_pts = [
            0.0, 0.37, 0.53, 0.23, 0.41, 0.79, 0.67, 0.83, 0.17, 0.13, 0.61, 0.29, 0.47, 0.19,
            0.89, 0.81, 0.53, 0.37,
        ];
        let cases: &[(CellType, &[f64], &[u32])] = &[
            (CellType::Quadrilateral, &quad_pts, &[5, 6, 7, 8, 20]),
            (CellType::Hexahedron, &hex_pts, &[5, 6, 7, 8]),
        ];

        for &(cell, pts, degrees) in cases {
            let td = tdim(cell);
            let npts = pts.len() / td;
            let nd = 1 + td;
            for &degree in degrees {
                let n_poly = polyset::dim(cell, degree);
                let poly = polyset::tabulate(cell, degree, pts, 1);
                assert_eq!(poly.len(), nd * n_poly * npts);

                // Rearrange `poly` from [deriv][polyset][point] into contiguous
                // [deriv][point][polyset] rows for dot products against `coefficients()`.
                let mut poly_dpk = vec![0.0; nd * npts * n_poly];
                for d in 0..nd {
                    for k in 0..n_poly {
                        for q in 0..npts {
                            poly_dpk[(d * npts + q) * n_poly + k] =
                                poly[(d * n_poly + k) * npts + q];
                        }
                    }
                }

                for family in [Family::N1curl, Family::RaviartThomas] {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    // Use fresh `Element::build` instances so the ~34 MB Hex p = 8 tables are
                    // dropped after each iteration rather than kept in the process-wide cache.
                    let el = Element::build(key).unwrap();
                    let dim = el.dim();
                    assert_eq!(el.lazy_tables_initialised(), (false, false), "{key:?}");

                    let tab = el.tabulate(pts, 1).unwrap();
                    assert_eq!(el.lazy_tables_initialised(), (false, false), "{key:?}");

                    let coeffs = el.coefficients();
                    assert_eq!(el.lazy_tables_initialised(), (true, false), "{key:?}");
                    assert_eq!(coeffs.len(), dim * td * n_poly, "{key:?}");

                    let block = npts * dim * td;
                    let scales: Vec<f64> = (0..nd)
                        .map(|d| {
                            tab.values[d * block..(d + 1) * block]
                                .iter()
                                .fold(1.0_f64, |m, v| m.max(v.abs()))
                        })
                        .collect();

                    for i in 0..dim {
                        for c in 0..td {
                            let c_row = &coeffs[(i * td + c) * n_poly..(i * td + c + 1) * n_poly];
                            for d in 0..nd {
                                for q in 0..npts {
                                    let p_row = &poly_dpk
                                        [(d * npts + q) * n_poly..(d * npts + q + 1) * n_poly];
                                    let got: f64 =
                                        c_row.iter().zip(p_row).map(|(&a, &b)| a * b).sum();
                                    let want = tab.values[((d * npts + q) * dim + i) * td + c];
                                    let err = (got - want).abs() / scales[d];
                                    assert!(
                                        err <= TOL,
                                        "{key:?} deriv={d} q={q} dof={i} comp={c}: {got} vs {want} (rel err {err:e})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn high_degree_vector_tensor_elements_reproduce_polynomials_and_duals() {
        // Sampled high-degree validation (M11 G8 carry-over): p = 12, 16, 20 on Quad and Hex,
        // verifying fresh `Element::build` instances keep both dense tables lazy through
        // `Element::tabulate` (`lazy_tables_initialised() == (false, false)`).
        let quad_pts = [0.23, 0.71, 0.67, 0.19];
        let hex_pts = [0.23, 0.41, 0.79, 0.67, 0.83, 0.17];

        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let td = tdim(cell);
            let pts: &[f64] = if td == 2 { &quad_pts } else { &hex_pts };
            let npts = pts.len() / td;
            for family in [Family::N1curl, Family::RaviartThomas] {
                let is_curl = family == Family::N1curl;
                for degree in [12u32, 16, 20] {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    let layout = crate::layout::build_hcurl_hdiv_layout(key);
                    let dim = layout.dim;
                    if degree == 20 {
                        let want_dim = match (cell, family) {
                            (CellType::Quadrilateral, _) => 840,
                            (CellType::Hexahedron, Family::N1curl) => 26_460,
                            (CellType::Hexahedron, Family::RaviartThomas) => 25_200,
                            _ => unreachable!(),
                        };
                        assert_eq!(dim, want_dim, "{key:?}");
                    }

                    // Building `Element` and tabulating stays strictly 1D without calling
                    // `assemble_coefficients` (~5.9 GB for NCE_20) or
                    // `assemble_interpolation_matrix` (~6.8 GB for NCE_20).
                    let el = Element::build(key).unwrap();
                    assert_eq!(el.dim(), dim, "{key:?}");
                    assert_eq!(el.lazy_tables_initialised(), (false, false), "{key:?}");
                    let tf = el.tensor_factors().unwrap();

                    let mut seen = vec![false; dim];
                    for comp in 0..td {
                        for &dof in &tf.lexicographic[comp] {
                            assert!(dof < dim && !seen[dof], "{key:?}: bad/dup dof {dof}");
                            seen[dof] = true;
                        }
                    }
                    assert!(seen.iter().all(|&b| b));

                    // Exact reproduction of sampled degree-p tensor Legendre modes (values and
                    // first derivatives) via sparse 1D dual coefficients.
                    let tab = el.tabulate(pts, 1).unwrap();
                    assert_eq!(el.lazy_tables_initialised(), (false, false), "{key:?}");
                    let p = degree as usize;
                    let n_poly_1d = p + 1;
                    let end_1d = polyset::tabulate(CellType::Interval, degree, &[0.0, 1.0], 0);
                    let axis_poly: Vec<Vec<f64>> = (0..td)
                        .map(|d| {
                            let coords: Vec<f64> = (0..npts).map(|q| pts[q * td + d]).collect();
                            polyset::tabulate(CellType::Interval, degree, &coords, 1)
                        })
                        .collect();

                    for comp in 0..td {
                        let sign = if tf.negate[comp] { -1.0 } else { 1.0 };
                        let n_dir: [usize; 3] = std::array::from_fn(|d| {
                            if d >= td {
                                1
                            } else {
                                tf.factors[comp][d].1 as usize + 1
                            }
                        });
                        let modes: [[usize; 3]; 3] = [
                            [0, 0, 0],
                            [n_dir[0] - 1, n_dir[1] - 1, n_dir[2] - 1],
                            [n_dir[0] / 2, n_dir[1] - 1, n_dir[2] / 2],
                        ];
                        for mode in modes {
                            let sparse_1d: Vec<Vec<(usize, f64)>> = (0..td)
                                .map(|d| {
                                    let j = mode[d];
                                    match tf.factors[comp][d].0 {
                                        Factor1d::LegendreL2 => vec![(j, 1.0)],
                                        Factor1d::MomentH1 => {
                                            let mut terms =
                                                vec![(0, end_1d[j * 2]), (1, end_1d[j * 2 + 1])];
                                            if j + 2 < n_dir[d] {
                                                terms.push((2 + j, 1.0));
                                            }
                                            terms
                                        }
                                        Factor1d::NodalH1(_) => unreachable!(),
                                    }
                                })
                                .collect();
                            let mut dof_terms: Vec<(usize, f64)> = Vec::new();
                            for &(a0, w0) in &sparse_1d[0] {
                                for &(a1, w1) in &sparse_1d[1] {
                                    if td == 2 {
                                        let lex = a0 + n_dir[0] * a1;
                                        dof_terms
                                            .push((tf.lexicographic[comp][lex], sign * w0 * w1));
                                    } else {
                                        for &(a2, w2) in &sparse_1d[2] {
                                            let lex = a0 + n_dir[0] * (a1 + n_dir[1] * a2);
                                            dof_terms.push((
                                                tf.lexicographic[comp][lex],
                                                sign * w0 * w1 * w2,
                                            ));
                                        }
                                    }
                                }
                            }

                            for deriv in 0..=td {
                                for q in 0..npts {
                                    let want: f64 = (0..td)
                                        .map(|d| {
                                            let d1 = usize::from(deriv == 1 + d);
                                            axis_poly[d][(d1 * n_poly_1d + mode[d]) * npts + q]
                                        })
                                        .product();
                                    let base = (deriv * npts + q) * dim * td;
                                    for c_out in 0..td {
                                        let want_c = if c_out == comp { want } else { 0.0 };
                                        let mut got = 0.0;
                                        let mut term_scale = 0.0_f64;
                                        for &(dof, coef) in &dof_terms {
                                            let prod = coef * tab.values[base + dof * td + c_out];
                                            got += prod;
                                            term_scale += prod.abs();
                                        }
                                        let scale = want_c.abs().max(term_scale).max(1.0);
                                        let err = (got - want_c).abs() / scale;
                                        assert!(
                                            err <= TOL,
                                            "{key:?} comp={comp} mode={mode:?} deriv={deriv} q={q} c={c_out}: {got} vs {want_c} (rel {err:e})"
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Direct dual-basis check on representative sub-entities (facet e = 1: x = 0
                    // on Quad, y = 0 on Hex, exercising ADR-0080's negative normals for RTCF and
                    // NCF; plus edge e = 1 on Hex NCE) in chunks of 32 points to keep transient
                    // memory small at p = 20.
                    let entities: &[(usize, usize)] = if td == 3 && is_curl {
                        &[(1, 1), (2, 1)]
                    } else {
                        &[(td - 1, 1)]
                    };
                    for &(ent_d, ent_e) in entities {
                        let blk = crate::moments::entity_moments(
                            cell, family, degree, ent_d, ent_e, None,
                        );
                        let ent_dofs = &layout.entity_dofs[ent_d][ent_e];
                        assert_eq!(blk.num_dofs, ent_dofs.len());
                        let m_blk = blk.points.len() / td;
                        // Check every entity DOF on the diagonal, plus strided off-diagonal and
                        // external DOFs, to verify orthogonality and exact dual normalization.
                        let step = (ent_dofs.len() / 16).max(1);
                        let mut check_dofs: Vec<usize> =
                            ent_dofs.iter().step_by(step).copied().collect();
                        check_dofs.push(0);
                        check_dofs.push(dim - 1);
                        let mut diag = vec![0.0; blk.num_dofs];
                        let mut cross = vec![0.0; blk.num_dofs * check_dofs.len()];
                        const CHUNK: usize = 32;
                        for q0 in (0..m_blk).step_by(CHUNK) {
                            let q1 = (q0 + CHUNK).min(m_blk);
                            let sub = el.tabulate(&blk.points[q0 * td..q1 * td], 0).unwrap();
                            for r in 0..blk.num_dofs {
                                let w_row = &blk.weights[r * m_blk * td..(r + 1) * m_blk * td];
                                let d_self = ent_dofs[r];
                                for q in q0..q1 {
                                    let wq = &w_row[q * td..(q + 1) * td];
                                    let b_off = (q - q0) * dim * td;
                                    diag[r] += (0..td)
                                        .map(|c| wq[c] * sub.values[b_off + d_self * td + c])
                                        .sum::<f64>();
                                    for (ci, &dj) in check_dofs.iter().enumerate() {
                                        cross[r * check_dofs.len() + ci] += (0..td)
                                            .map(|c| wq[c] * sub.values[b_off + dj * td + c])
                                            .sum::<f64>();
                                    }
                                }
                            }
                        }
                        for (r, &v) in diag.iter().enumerate() {
                            assert!(
                                (v - 1.0).abs() <= TOL,
                                "{key:?} ({ent_d}, {ent_e}) diag row {r}: {v}"
                            );
                        }
                        for r in 0..blk.num_dofs {
                            let d_self = ent_dofs[r];
                            for (ci, &dj) in check_dofs.iter().enumerate() {
                                let want = if dj == d_self { 1.0 } else { 0.0 };
                                let got = cross[r * check_dofs.len() + ci];
                                assert!(
                                    (got - want).abs() <= TOL,
                                    "{key:?} ({ent_d}, {ent_e}) row {r} dof {dj}: {got} vs {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tabulate_dofs_tensor_matches_full_columns_and_handles_edge_cases() {
        for (family, cell, degree) in [
            (Family::Lagrange, CellType::Quadrilateral, 3),
            (Family::N1curl, CellType::Quadrilateral, 3),
            (Family::RaviartThomas, CellType::Quadrilateral, 3),
            (Family::N1curl, CellType::Hexahedron, 3),
            (Family::RaviartThomas, CellType::Hexahedron, 3),
        ] {
            let td = tdim(cell);
            let variant = if family == Family::Lagrange {
                Variant::Nodal(NodeFamily::Gll)
            } else {
                Variant::Legendre
            };
            let key = ElementKey {
                family,
                cell,
                degree,
                variant,
            };
            let (dim, tf, entity_dofs) = if family == Family::Lagrange {
                let l = crate::layout::build_lagrange_layout(key);
                (
                    l.dim,
                    build_lagrange_tensor_factors(key, l.dim).unwrap(),
                    l.entity_dofs,
                )
            } else {
                let l = crate::layout::build_hcurl_hdiv_layout(key);
                (
                    l.dim,
                    build_hcurl_hdiv_tensor_factors(key, l.dim),
                    l.entity_dofs,
                )
            };
            let vs = tf.factors.len();
            let pts = gauss_rule(cell, 3).points;
            let npts = pts.len() / td;
            let full = tabulate_tensor(cell, dim, &tf, &pts, 0).unwrap();
            // Exercise both a contiguous sub-entity slice (face/edge 1, covering negated RTCF/NCF
            // components and two-component NCE faces) and a non-contiguous reversed subset.
            let mut mixed: Vec<usize> = entity_dofs[td - 1][1].iter().rev().copied().collect();
            if !mixed.contains(&(dim - 1)) {
                mixed.push(dim - 1);
            }
            for dofs in [entity_dofs[td - 1][1].as_slice(), mixed.as_slice()] {
                let sub = tabulate_dofs_tensor(cell, dim, &tf, dofs, &pts).unwrap();
                assert_eq!(sub.len(), npts * dofs.len() * vs);
                for q in 0..npts {
                    for (ci, &dof) in dofs.iter().enumerate() {
                        for c in 0..vs {
                            let got = sub[(q * dofs.len() + ci) * vs + c];
                            let want = full.values[(q * dim + dof) * vs + c];
                            assert!((got - want).abs() <= 1e-14, "{key:?} ({q},{ci},{c})");
                        }
                    }
                }
            }
            assert!(
                tabulate_dofs_tensor(cell, dim, &tf, &[], &pts)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                tabulate_dofs_tensor(cell, dim, &tf, &mixed, &[])
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                tabulate_dofs_tensor(cell, dim, &tf, &mixed, &[0.1]),
                Err(ElementError::RefCell(RefCellError::PointsShape {
                    len: 1,
                    tdim: td
                }))
            );
        }
    }

    #[test]
    #[should_panic(expected = "duplicate dof")]
    fn tabulate_dofs_tensor_rejects_duplicate_dof() {
        let key = ElementKey {
            family: Family::N1curl,
            cell: CellType::Quadrilateral,
            degree: 1,
            variant: Variant::Legendre,
        };
        let tf = build_hcurl_hdiv_tensor_factors(key, 4);
        let _ = tabulate_dofs_tensor(CellType::Quadrilateral, 4, &tf, &[1, 1], &[0.2, 0.3]);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn tabulate_dofs_tensor_rejects_out_of_range_dof() {
        let key = ElementKey {
            family: Family::N1curl,
            cell: CellType::Quadrilateral,
            degree: 1,
            variant: Variant::Legendre,
        };
        let tf = build_hcurl_hdiv_tensor_factors(key, 4);
        let _ = tabulate_dofs_tensor(CellType::Quadrilateral, 4, &tf, &[4], &[0.2, 0.3]);
    }
}
