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
            let axis_of = |v_idx: usize| -> usize {
                (0..td)
                    .find(|&c| (verts[v_idx][c] - v0[c]).abs() > 0.5)
                    .expect("tensor-cell sub-entity edge is axis-aligned")
            };
            let free: &[usize] = match ety {
                CellType::Point => &[],
                CellType::Interval => &[axis_of(entity[1])],
                CellType::Quadrilateral => &[axis_of(entity[1]), axis_of(entity[2])],
                CellType::Hexahedron => {
                    &[axis_of(entity[1]), axis_of(entity[2]), axis_of(entity[4])]
                }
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

/// Writes the outer product of 2 or 3 length-`n` 1D factor slices into `out` via `lex_map`.
fn write_tensor_product(out: &mut [f64], lex_map: &[usize], f: &[&[f64]]) {
    let n = f[0].len();
    match f {
        [f0, f1] => {
            for (a1, &y) in f1.iter().enumerate() {
                for (a0, &x) in f0.iter().enumerate() {
                    out[lex_map[a0 + n * a1]] = x * y;
                }
            }
        }
        [f0, f1, f2] => {
            for (a2, &z) in f2.iter().enumerate() {
                for (a1, &y) in f1.iter().enumerate() {
                    let yz = y * z;
                    let base = n * (a1 + n * a2);
                    for (a0, &x) in f0.iter().enumerate() {
                        out[lex_map[base + a0]] = x * yz;
                    }
                }
            }
        }
        _ => unreachable!("write_tensor_product only handles 2 or 3 directions"),
    }
}

/// Tabulates a scalar Lagrange element on a quadrilateral or hexahedron from its 1D tensor
/// factors into `[derivative][point][basis][component=1]` order.
pub(crate) fn tabulate_lagrange(
    cell: CellType,
    dim: usize,
    tf: &TensorFactors,
    points: &[f64],
    nderivs: u32,
) -> Result<ElementTabulation, ElementError> {
    let num_points = ciarlet::validate_tabulate_args(cell, points, nderivs)?;
    let td = tdim(cell);
    let num_derivs = if nderivs == 0 { 1 } else { 1 + td };
    if num_points == 0 {
        return Ok(ElementTabulation {
            nderivs,
            num_points: 0,
            dim,
            value_size: 1,
            values: Vec::new(),
        });
    }

    let t1d: Vec<Vec<f64>> = (0..td)
        .map(|d| {
            let coords: Vec<f64> = (0..num_points).map(|q| points[q * td + d]).collect();
            tf.tabulate_1d(0, d, &coords, nderivs)
        })
        .collect();
    let n = tf.factors[0][0].1 as usize + 1;
    let lex_map = &tf.lexicographic[0];
    let block = num_points * dim;
    let mut values = vec![0.0; num_derivs * block];

    for q in 0..num_points {
        let vals: Vec<&[f64]> = (0..td).map(|d| &t1d[d][q * n..(q + 1) * n]).collect();
        write_tensor_product(&mut values[q * dim..(q + 1) * dim], lex_map, &vals);
        if nderivs == 1 {
            for deriv_dir in 0..td {
                let mut f = vals.clone();
                f[deriv_dir] = &t1d[deriv_dir][(num_points + q) * n..(num_points + q + 1) * n];
                let base = (1 + deriv_dir) * block + q * dim;
                write_tensor_product(&mut values[base..base + dim], lex_map, &f);
            }
        }
    }

    Ok(ElementTabulation {
        nderivs,
        num_points,
        dim,
        value_size: 1,
        values,
    })
}

/// Kronecker product `outer ⊗ inner` (row-major square matrices of sizes `n_out` and `n_in`),
/// optionally permuting output rows via `row_map[lex] -> dof`.
fn kronecker(
    outer: &[f64],
    n_out: usize,
    inner: &[f64],
    n_in: usize,
    row_map: Option<&[usize]>,
) -> Vec<f64> {
    let dim = n_out * n_in;
    let mut out = vec![0.0; dim * dim];
    for i_o in 0..n_out {
        let ro = &outer[i_o * n_out..(i_o + 1) * n_out];
        for i_i in 0..n_in {
            let ri = &inner[i_i * n_in..(i_i + 1) * n_in];
            let lex = i_o * n_in + i_i;
            let dof = row_map.map_or(lex, |m| m[lex]);
            let dst = &mut out[dof * dim..(dof + 1) * dim];
            for (j_o, &vo) in ro.iter().enumerate() {
                let col = j_o * n_in;
                for (j_i, &vi) in ri.iter().enumerate() {
                    dst[col + j_i] = vo * vi;
                }
            }
        }
    }
    out
}

fn kronecker_power(a: &[f64], n: usize, td: usize, row_map: Option<&[usize]>) -> Vec<f64> {
    match td {
        2 => kronecker(a, n, a, n, row_map),
        3 => {
            let sq = kronecker(a, n, a, n, None);
            kronecker(a, n, &sq, n * n, row_map)
        }
        _ => unreachable!("kronecker_power only handles td = 2 or 3"),
    }
}

/// Assembles the lazy `coefficients` table `[dim][dim]` for a tensor-cell Lagrange element from
/// its 1D factors.
pub(crate) fn assemble_lagrange_coefficients(key: ElementKey, tf: &TensorFactors) -> Vec<f64> {
    let td = tdim(key.cell);
    let n = key.degree as usize + 1;
    match key.variant {
        Variant::Legendre => ciarlet::identity(n.pow(td as u32)),
        Variant::Nodal(_) => {
            let el_1d = Element::get(interval_factor_key(key.degree, key.variant))
                .expect("1D interval element already validated");
            kronecker_power(el_1d.coefficients(), n, td, Some(&tf.lexicographic[0]))
        }
    }
}

/// Assembles the lazy `interpolation_matrix` table `[dim][dim]` for a tensor-cell Lagrange
/// element from its 1D factors.
pub(crate) fn assemble_lagrange_interpolation_matrix(key: ElementKey, dim: usize) -> Vec<f64> {
    match key.variant {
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
            kronecker_power(&m1, n, td, None)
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

    /// Reference dense vector construction for tensor cells (section 26: "used there only by
    /// tests, for p <= 8").
    fn dense_vector_tabulate(
        _key: ElementKey,
        _points: &[f64],
        _nderivs: u32,
    ) -> ElementTabulation {
        unimplemented!("pending M12.T5: dense vector tensor-cell reference construction")
    }

    /// Internal builder hook for M12 A11 before `Element::get` enables `N1curl` and
    /// `RaviartThomas` in T7.
    fn hcurl_hdiv_factors_for_test(_key: ElementKey) -> (usize, TensorFactors) {
        unimplemented!("pending M12.T5: vector tensor-factor builder")
    }

    /// M12 acceptance A11: on quadrilaterals and hexahedra, the product of the tensor factors
    /// (negated where `negate[c]` is true) reproduces the dense construction's values and first
    /// derivatives to 1e-12 for p <= 8.
    #[test]
    #[ignore = "pending M12.T5"]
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
}
