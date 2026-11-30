// Design: section 26 ("Finite elements", "Construction"); ADR-0071, ADR-0080.
//! Simplex `N1curl` and `RaviartThomas` element construction on `Triangle` and `Tetrahedron`
//! (`p = 1..=15`).

use tetraloma_dims::CellType;
use tetraloma_refcell::{gauss_rule, polyset, tdim};

use crate::ciarlet::{
    FunctionalBlock, orthonormalise_vector_basis, solve_ciarlet_coefficients_from_blocks,
};
use crate::layout::hcurl_hdiv_max_degree;
use crate::moments::{EntityMoments, all_entity_moments, collect_interpolation_points};
use crate::{ElementError, ElementKey, Family, Variant};

/// Eagerly computed simplex vector element data (`interpolation_matrix` is assembled lazily on
/// first use via `moments::assemble_interpolation_matrix`).
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
pub(crate) struct SimplexVectorData {
    /// `[dim][component][polyset]` (row-major `[dim][tdim * polyset_dim]`).
    pub(crate) coefficients: Vec<f64>,
    /// `[m][tdim]`.
    pub(crate) interpolation_points: Vec<f64>,
}

/// Splits the Dubiner indices of `polyset(cell, degree)` into:
/// - `low_in_p`: indices in `polyset(cell, degree)` of degree `<= degree - 1` (same order as
///   `polyset(cell, degree - 1)`), and
/// - `top_in_prev`: indices in `polyset(cell, degree - 1)` of exact total degree `degree - 1`.
fn dubiner_split_indices(cell: CellType, degree: u32) -> (Vec<usize>, Vec<usize>) {
    let p = degree as usize;
    let (mut low_in_p, mut top_in_prev) = (Vec::new(), Vec::new());
    let (mut idx_p, mut idx_prev) = (0usize, 0usize);
    match cell {
        CellType::Triangle => {
            for i in 0..=p {
                for j in 0..=(p - i) {
                    if i + j < p {
                        low_in_p.push(idx_p);
                        if i + j == p - 1 {
                            top_in_prev.push(idx_prev);
                        }
                        idx_prev += 1;
                    }
                    idx_p += 1;
                }
            }
        }
        CellType::Tetrahedron => {
            for i in 0..=p {
                for j in 0..=(p - i) {
                    for k in 0..=(p - i - j) {
                        if i + j + k < p {
                            low_in_p.push(idx_p);
                            if i + j + k == p - 1 {
                                top_in_prev.push(idx_prev);
                            }
                            idx_prev += 1;
                        }
                        idx_p += 1;
                    }
                }
            }
        }
        _ => unreachable!("dubiner_split_indices: expected Triangle or Tetrahedron, got {cell:?}"),
    }
    (low_in_p, top_in_prev)
}

/// Builds an `L²`-orthonormal basis of simplex `N1curl_p` (`P_{p−1}^d ⊕ {q ∈ P̃_p^d : q · x = 0}`)
/// or `RT_p` (`P_{p−1}^d ⊕ x P̃_{p−1}`) over `polyset(cell, p)` in `[dim][component][polyset]`
/// layout.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
pub(crate) fn simplex_vector_span(
    family: Family,
    cell: CellType,
    degree: u32,
    expected_dim: usize,
) -> Vec<f64> {
    assert!(
        matches!(family, Family::N1curl | Family::RaviartThomas)
            && matches!(cell, CellType::Triangle | CellType::Tetrahedron)
            && hcurl_hdiv_max_degree(cell).is_some_and(|max_p| degree >= 1 && degree <= max_p),
        "simplex_vector_span: unsupported ({family:?}, {cell:?}, degree={degree})"
    );
    let td = tdim(cell);
    let n_poly = polyset::dim(cell, degree);
    let stride = td * n_poly;
    let (low_in_p, top_in_prev) = dubiner_split_indices(cell, degree);
    let n_prev = low_in_p.len();
    debug_assert_eq!(n_prev, polyset::dim(cell, degree - 1));

    // P_{p-1}^d is already L²-orthonormal in polyset(cell, p) with unit Dubiner coefficients.
    let low_dim = td * n_prev;
    let mut span = vec![0.0; expected_dim * stride];
    for (m, &k_p) in low_in_p.iter().enumerate() {
        for c in 0..td {
            span[(m * td + c) * stride + c * n_poly + k_p] = 1.0;
        }
    }

    // Project top-degree homogeneous complement candidates onto (P_{p-1}^d)^⊥ and orthonormalise
    // via `ciarlet::orthonormalise_vector_basis` under an exact `2 * degree` Gauss rule.
    let rule = gauss_rule(cell, 2 * degree);
    let nq = rule.weights.len();
    let poly_prev = polyset::tabulate(cell, degree - 1, &rule.points, 0);
    let mut w_poly_prev = poly_prev.clone();
    for row in w_poly_prev.chunks_exact_mut(nq) {
        for (v, &w) in row.iter_mut().zip(&rule.weights) {
            *v *= w;
        }
    }

    let n_c = if family == Family::N1curl && td == 3 {
        3
    } else {
        1
    };
    let num_cands = top_in_prev.len() * n_c;
    let mut comp_buf = vec![0.0; nq];
    let (num_comp, comp_span) =
        orthonormalise_vector_basis(cell, degree, td, &rule, num_cands, |idx, vals| {
            let m = top_in_prev[idx / n_c];
            let c_idx = idx % n_c;
            let psi_m = &poly_prev[m * nq..(m + 1) * nq];
            for (q, &pm) in psi_m.iter().enumerate() {
                let x = &rule.points[q * td..(q + 1) * td];
                match (family, td) {
                    (Family::RaviartThomas, _) => {
                        for d in 0..td {
                            vals[q * td + d] = x[d] * pm;
                        }
                    }
                    (Family::N1curl, 2) => {
                        vals[q * 2] = -x[1] * pm;
                        vals[q * 2 + 1] = x[0] * pm;
                    }
                    (Family::N1curl, 3) => {
                        let (a, b) = ((c_idx + 1) % 3, (c_idx + 2) % 3);
                        vals[q * 3 + a] = x[b] * pm;
                        vals[q * 3 + b] = -x[a] * pm;
                    }
                    _ => unreachable!(),
                }
            }
            // Two-pass orthogonal projection onto (P_{p-1}^d)^⊥ so complement basis vectors are
            // orthogonal to the P_{p-1}^d block to machine precision.
            for comp in 0..td {
                if family == Family::N1curl && td == 3 && comp == c_idx {
                    continue;
                }
                for q in 0..nq {
                    comp_buf[q] = vals[q * td + comp];
                }
                for _ in 0..2 {
                    for (p_row, wp_row) in
                        poly_prev.chunks_exact(nq).zip(w_poly_prev.chunks_exact(nq))
                    {
                        let h: f64 = wp_row.iter().zip(&comp_buf).map(|(&wp, &v)| wp * v).sum();
                        if h != 0.0 {
                            for (v, &pv) in comp_buf.iter_mut().zip(p_row) {
                                *v -= h * pv;
                            }
                        }
                    }
                }
                for (q, &v) in comp_buf.iter().enumerate() {
                    vals[q * td + comp] = v;
                }
            }
        });

    assert_eq!(
        low_dim + num_comp,
        expected_dim,
        "simplex_vector_span: ({family:?}, {cell:?}, p={degree}) spanned {} functions, expected {expected_dim}",
        low_dim + num_comp
    );
    span[low_dim * stride..].copy_from_slice(&comp_span);
    span
}

fn build_simplex_with_span(
    key: ElementKey,
    dim: usize,
    span: &[f64],
) -> Result<SimplexVectorData, ElementError> {
    let td = tdim(key.cell);
    let moments = all_entity_moments(key.family, key.cell, key.degree);
    let blocks: Vec<FunctionalBlock<'_>> = moments.iter().map(EntityMoments::as_block).collect();
    let coefficients =
        solve_ciarlet_coefficients_from_blocks(key.cell, key.degree, dim, td, Some(span), &blocks)?;
    let interpolation_points = collect_interpolation_points(&moments);
    Ok(SimplexVectorData {
        coefficients,
        interpolation_points,
    })
}

/// Constructs a simplex `N1curl` or `RaviartThomas` element directly from per-entity moment
/// blocks without eagerly allocating the flat `dim × (m · tdim)` interpolation matrix.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
pub(crate) fn build_simplex_hcurl_hdiv(
    key: ElementKey,
    dim: usize,
) -> Result<SimplexVectorData, ElementError> {
    assert!(
        matches!(key.family, Family::N1curl | Family::RaviartThomas)
            && matches!(key.cell, CellType::Triangle | CellType::Tetrahedron)
            && key.variant == Variant::Legendre,
        "build_simplex_hcurl_hdiv: unsupported key {key:?}"
    );
    let span = simplex_vector_span(key.family, key.cell, key.degree, dim);
    build_simplex_with_span(key, dim, &span)
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::CellType;
    use tetraloma_refcell::{NodeFamily, gauss_rule, polyset, tdim};

    use super::*;
    use crate::ciarlet::tabulate_from_coefficients;
    use crate::layout::build_hcurl_hdiv_layout;
    use crate::moments::{all_entity_moments, assemble_interpolation_from_blocks};
    use crate::{Element, ElementTabulation, Variant};

    const SIMPLICES: [CellType; 2] = [CellType::Triangle, CellType::Tetrahedron];
    const FAMILIES: [Family; 2] = [Family::N1curl, Family::RaviartThomas];

    fn key(family: Family, cell: CellType, degree: u32) -> ElementKey {
        ElementKey {
            family,
            cell,
            degree,
            variant: Variant::Legendre,
        }
    }

    fn weighted_norm(weights: &[f64], v: &[f64], vs: usize) -> f64 {
        weights
            .iter()
            .enumerate()
            .map(|(q, &w)| w * (0..vs).map(|c| v[q * vs + c].powi(2)).sum::<f64>())
            .sum::<f64>()
            .sqrt()
    }

    fn eval_blocks_dofs(blocks: &[EntityMoments], vals: &[f64], td: usize) -> Vec<f64> {
        let mut dofs = Vec::new();
        let mut off = 0usize;
        for blk in blocks {
            if blk.num_dofs == 0 {
                continue;
            }
            let m_e = blk.points.len() / td;
            let slice = &vals[off * td..(off + m_e) * td];
            for w in blk.weights.chunks_exact(m_e * td) {
                dofs.push(w.iter().zip(slice).map(|(&a, &b)| a * b).sum());
            }
            off += m_e;
        }
        dofs
    }

    #[test]
    fn simplex_span_is_orthonormal_to_1e13() {
        for family in FAMILIES {
            for cell in SIMPLICES {
                let td = tdim(cell);
                let degrees: &[u32] = if cell == CellType::Triangle {
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                } else {
                    &[1, 2, 3, 4, 6, 8, 10, 11, 12, 13, 14, 15]
                };
                for &degree in degrees {
                    let dim = build_hcurl_hdiv_layout(key(family, cell, degree)).dim;
                    let stride = td * polyset::dim(cell, degree);
                    let span = simplex_vector_span(family, cell, degree, dim);
                    assert_eq!(span.len(), dim * stride);

                    let rows: Vec<usize> = if dim <= 300 {
                        (0..dim).collect()
                    } else {
                        let mut idxs: Vec<usize> = (0..dim).step_by(dim.div_ceil(32)).collect();
                        idxs.extend(dim.saturating_sub(20)..dim);
                        idxs.sort_unstable();
                        idxs.dedup();
                        idxs
                    };
                    for &i in &rows {
                        let ri = &span[i * stride..(i + 1) * stride];
                        for (j, rj) in span.chunks_exact(stride).enumerate() {
                            let dot: f64 = ri.iter().zip(rj).map(|(&a, &b)| a * b).sum();
                            let want = f64::from(u8::from(i == j));
                            assert!(
                                (dot - want).abs() <= 1e-13,
                                "{family:?} {cell:?} p={degree} ({i},{j}): {dot}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simplex_interpolation_of_basis_is_identity_up_to_p10() {
        for family in FAMILIES {
            for cell in SIMPLICES {
                let td = tdim(cell);
                for degree in 1..=10 {
                    let k = key(family, cell, degree);
                    let dim = build_hcurl_hdiv_layout(k).dim;
                    let data = build_simplex_hcurl_hdiv(k, dim).unwrap();
                    let blocks = all_entity_moments(family, cell, degree);
                    let (pts, mat) = assemble_interpolation_from_blocks(td, dim, &blocks);
                    assert_eq!(data.interpolation_points, pts);
                    let m = pts.len() / td;
                    let tab = tabulate_from_coefficients(
                        cell,
                        degree,
                        dim,
                        td,
                        &data.coefficients,
                        &pts,
                        0,
                    )
                    .unwrap();

                    let mut b_comp = vec![vec![0.0; m * dim]; td];
                    for q in 0..m {
                        for j in 0..dim {
                            for (c, comp) in b_comp.iter_mut().enumerate() {
                                comp[q * dim + j] = tab.values[(q * dim + j) * td + c];
                            }
                        }
                    }
                    let mut row = vec![0.0; dim];
                    for (i, m_row) in mat.chunks_exact(m * td).enumerate() {
                        row.fill(0.0);
                        for (q, mq) in m_row.chunks_exact(td).enumerate() {
                            for (c, &a) in mq.iter().enumerate() {
                                if a != 0.0 {
                                    for (r, &b) in
                                        row.iter_mut().zip(&b_comp[c][q * dim..(q + 1) * dim])
                                    {
                                        *r += a * b;
                                    }
                                }
                            }
                        }
                        for (j, &v) in row.iter().enumerate() {
                            let err = (v - f64::from(u8::from(i == j))).abs();
                            assert!(err <= 1e-12, "{k:?} (M B)[{i},{j}] = {v} ({err:e})");
                        }
                    }
                }
            }
        }
    }

    fn check_inclusion(
        label: &str,
        weights: &[f64],
        src_dim: usize,
        dst_tab_q: &ElementTabulation,
        mut eval_src_q: impl FnMut(usize) -> Vec<f64>,
        mut project_dofs: impl FnMut(usize) -> Vec<f64>,
    ) {
        let (nq, dst_dim, vs) = (dst_tab_q.num_points, dst_tab_q.dim, dst_tab_q.value_size);
        let mut checked = 0usize;
        for j in 0..src_dim {
            let mut diff = eval_src_q(j);
            let norm = weighted_norm(weights, &diff, vs);
            if norm <= 1e-14 {
                continue;
            }
            checked += 1;
            let dofs = project_dofs(j);
            for q in 0..nq {
                for c in 0..vs {
                    let approx: f64 = (0..dst_dim)
                        .map(|b| dofs[b] * dst_tab_q.values[(q * dst_dim + b) * vs + c])
                        .sum();
                    diff[q * vs + c] -= approx;
                }
            }
            let rel = weighted_norm(weights, &diff, vs) / norm;
            assert!(rel <= 1e-12, "{label} basis {j}: residual {rel:e}");
        }
        assert!(checked > 0, "{label}: no nonzero derivatives");
    }

    #[test]
    fn simplex_de_rham_inclusions_hold_up_to_p8() {
        for cell in SIMPLICES {
            let td = tdim(cell);
            for degree in 1..=8 {
                let rule = gauss_rule(cell, 2 * degree);
                let lag = Element::get(ElementKey {
                    family: Family::Lagrange,
                    cell,
                    degree,
                    variant: Variant::Nodal(NodeFamily::Gll),
                })
                .unwrap();
                let dg = Element::get(ElementKey {
                    family: Family::Lagrange,
                    cell,
                    degree: degree - 1,
                    variant: Variant::Legendre,
                })
                .unwrap();
                let dg_q = dg.tabulate(&rule.points, 0).unwrap();
                let (dg_pts, dg_mat) = (dg.interpolation_points(), dg.interpolation_matrix());
                let mi_dg = dg_pts.len() / td;
                let proj_dg = |vals: &[f64]| -> Vec<f64> {
                    dg_mat
                        .chunks_exact(mi_dg)
                        .map(|row| row.iter().zip(vals).map(|(&a, &b)| a * b).sum())
                        .collect()
                };

                let k_curl = key(Family::N1curl, cell, degree);
                let dim_curl = build_hcurl_hdiv_layout(k_curl).dim;
                let d_curl = build_simplex_hcurl_hdiv(k_curl, dim_curl).unwrap();
                let b_curl = all_entity_moments(Family::N1curl, cell, degree);

                let k_rt = key(Family::RaviartThomas, cell, degree);
                let dim_rt = build_hcurl_hdiv_layout(k_rt).dim;
                let d_rt = build_simplex_hcurl_hdiv(k_rt, dim_rt).unwrap();
                let b_rt = all_entity_moments(Family::RaviartThomas, cell, degree);

                // 1. grad(Lagrange_p) in N1curl_p.
                let lag_i = lag.tabulate(&d_curl.interpolation_points, 1).unwrap();
                let lag_q = lag.tabulate(&rule.points, 1).unwrap();
                let curl_q = tabulate_from_coefficients(
                    cell,
                    degree,
                    dim_curl,
                    td,
                    &d_curl.coefficients,
                    &rule.points,
                    0,
                )
                .unwrap();
                let grad = |tab: &ElementTabulation, j: usize| -> Vec<f64> {
                    let b = tab.num_points * tab.dim;
                    (0..tab.num_points)
                        .flat_map(|q| {
                            (0..td).map(move |d| tab.values[(1 + d) * b + q * tab.dim + j])
                        })
                        .collect()
                };
                check_inclusion(
                    &format!("grad {cell:?} p={degree}"),
                    &rule.weights,
                    lag.dim(),
                    &curl_q,
                    |j| grad(&lag_q, j),
                    |j| eval_blocks_dofs(&b_curl, &grad(&lag_i, j), td),
                );

                // 2. rot/curl(N1curl_p) in DG_{p-1} (2D) or RT_p (3D).
                let curl_q1 = tabulate_from_coefficients(
                    cell,
                    degree,
                    dim_curl,
                    td,
                    &d_curl.coefficients,
                    &rule.points,
                    1,
                )
                .unwrap();
                if td == 2 {
                    let curl_i = tabulate_from_coefficients(
                        cell,
                        degree,
                        dim_curl,
                        2,
                        &d_curl.coefficients,
                        dg_pts,
                        1,
                    )
                    .unwrap();
                    let rot = |tab: &ElementTabulation, j: usize| -> Vec<f64> {
                        let b = tab.num_points * dim_curl * 2;
                        (0..tab.num_points)
                            .map(|q| {
                                tab.values[b + (q * dim_curl + j) * 2 + 1]
                                    - tab.values[2 * b + (q * dim_curl + j) * 2]
                            })
                            .collect()
                    };
                    check_inclusion(
                        &format!("rot Tri p={degree}"),
                        &rule.weights,
                        dim_curl,
                        &dg_q,
                        |j| rot(&curl_q1, j),
                        |j| proj_dg(&rot(&curl_i, j)),
                    );
                } else {
                    let curl_i = tabulate_from_coefficients(
                        cell,
                        degree,
                        dim_curl,
                        3,
                        &d_curl.coefficients,
                        &d_rt.interpolation_points,
                        1,
                    )
                    .unwrap();
                    let rt_q = tabulate_from_coefficients(
                        cell,
                        degree,
                        dim_rt,
                        3,
                        &d_rt.coefficients,
                        &rule.points,
                        0,
                    )
                    .unwrap();
                    let curl3 = |tab: &ElementTabulation, j: usize| -> Vec<f64> {
                        let b = tab.num_points * dim_curl * 3;
                        let dv = |d: usize, q: usize, c: usize| {
                            tab.values[(1 + d) * b + (q * dim_curl + j) * 3 + c]
                        };
                        (0..tab.num_points)
                            .flat_map(|q| {
                                [
                                    dv(1, q, 2) - dv(2, q, 1),
                                    dv(2, q, 0) - dv(0, q, 2),
                                    dv(0, q, 1) - dv(1, q, 0),
                                ]
                            })
                            .collect()
                    };
                    check_inclusion(
                        &format!("curl Tet p={degree}"),
                        &rule.weights,
                        dim_curl,
                        &rt_q,
                        |j| curl3(&curl_q1, j),
                        |j| eval_blocks_dofs(&b_rt, &curl3(&curl_i, j), 3),
                    );
                }

                // 3. div(RT_p) in DG_{p-1}.
                let rt_i = tabulate_from_coefficients(
                    cell,
                    degree,
                    dim_rt,
                    td,
                    &d_rt.coefficients,
                    dg_pts,
                    1,
                )
                .unwrap();
                let rt_q1 = tabulate_from_coefficients(
                    cell,
                    degree,
                    dim_rt,
                    td,
                    &d_rt.coefficients,
                    &rule.points,
                    1,
                )
                .unwrap();
                let div = |tab: &ElementTabulation, j: usize| -> Vec<f64> {
                    let b = tab.num_points * dim_rt * td;
                    (0..tab.num_points)
                        .map(|q| {
                            (0..td)
                                .map(|d| tab.values[(1 + d) * b + (q * dim_rt + j) * td + d])
                                .sum()
                        })
                        .collect()
                };
                check_inclusion(
                    &format!("div {cell:?} p={degree}"),
                    &rule.weights,
                    dim_rt,
                    &dg_q,
                    |j| div(&rt_q1, j),
                    |j| proj_dg(&div(&rt_i, j)),
                );
            }
        }
    }

    #[test]
    fn simplex_high_degree_validation_p12_and_p15_without_flat_matrix() {
        for family in FAMILIES {
            for cell in SIMPLICES {
                let td = tdim(cell);
                let test_pts: &[f64] = if td == 2 {
                    &[0.11, 0.17, 0.31, 0.43, 0.0, 0.41]
                } else {
                    &[0.11, 0.13, 0.19, 0.27, 0.31, 0.17, 0.0, 0.23, 0.29]
                };
                for degree in [12, 15] {
                    let k = key(family, cell, degree);
                    let layout = build_hcurl_hdiv_layout(k);
                    let dim = layout.dim;
                    let span = simplex_vector_span(family, cell, degree, dim);
                    let data = build_simplex_with_span(k, dim, &span).unwrap();
                    crate::transform::tests::verify_simplex_transforms(
                        k,
                        dim,
                        &layout.entity_dofs,
                        &data.coefficients,
                    );
                    let blocks = all_entity_moments(family, cell, degree);

                    let n_poly = polyset::dim(cell, degree);
                    let stride = td * n_poly;
                    let mut l_row = vec![0.0; stride];
                    let mut row_off = 0usize;
                    for blk in &blocks {
                        if blk.num_dofs == 0 {
                            continue;
                        }
                        let m_e = blk.points.len() / td;
                        let poly = polyset::tabulate(cell, degree, &blk.points, 0);
                        let sample_rows: Vec<usize> = if blk.num_dofs <= 32 {
                            (0..blk.num_dofs).collect()
                        } else {
                            let mut v: Vec<usize> = (0..blk.num_dofs)
                                .step_by(blk.num_dofs.div_ceil(16))
                                .collect();
                            if *v.last().unwrap() != blk.num_dofs - 1 {
                                v.push(blk.num_dofs - 1);
                            }
                            v
                        };
                        for r in sample_rows {
                            let i = row_off + r;
                            let w_row = &blk.weights[r * m_e * td..(r + 1) * m_e * td];
                            l_row.fill(0.0);
                            for c in 0..td {
                                for (k, p_row) in poly.chunks_exact(m_e).enumerate() {
                                    l_row[c * n_poly + k] =
                                        (0..m_e).map(|q| w_row[q * td + c] * p_row[q]).sum();
                                }
                            }
                            for (j, c_row) in data.coefficients.chunks_exact(stride).enumerate() {
                                let val: f64 = l_row.iter().zip(c_row).map(|(&a, &b)| a * b).sum();
                                let err = (val - f64::from(u8::from(i == j))).abs();
                                assert!(err <= 1e-12, "{k:?} high-deg (M B)[{i},{j}] = {val}");
                            }
                        }
                        row_off += blk.num_dofs;
                    }
                    assert_eq!(row_off, dim);

                    let tab_test = tabulate_from_coefficients(
                        cell,
                        degree,
                        dim,
                        td,
                        &data.coefficients,
                        test_pts,
                        0,
                    )
                    .unwrap();
                    let ntest = test_pts.len() / td;
                    for &member in &[0, dim / 2, dim - 1] {
                        let coeffs_m = &span[member * stride..(member + 1) * stride];
                        let exact =
                            tabulate_from_coefficients(cell, degree, 1, td, coeffs_m, test_pts, 0)
                                .unwrap()
                                .values;
                        let mut dofs: Vec<f64> = Vec::with_capacity(dim);
                        for blk in &blocks {
                            if blk.num_dofs == 0 {
                                continue;
                            }
                            let m_e = blk.points.len() / td;
                            let u_e = tabulate_from_coefficients(
                                cell,
                                degree,
                                1,
                                td,
                                coeffs_m,
                                &blk.points,
                                0,
                            )
                            .unwrap()
                            .values;
                            for w_row in blk.weights.chunks_exact(m_e * td) {
                                dofs.push(w_row.iter().zip(&u_e).map(|(&a, &b)| a * b).sum());
                            }
                        }
                        let scale = exact.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                        for q in 0..ntest {
                            for c in 0..td {
                                let got: f64 = (0..dim)
                                    .map(|j| dofs[j] * tab_test.values[(q * dim + j) * td + c])
                                    .sum();
                                let err = (got - exact[q * td + c]).abs() / scale;
                                assert!(err <= 1e-11, "{k:?} member {member} ({q},{c}): {err:e}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simplex_reoriented_moments_satisfy_group_relations() {
        use crate::Generator;
        use crate::moments::entity_moments;

        let mat_mul = |a: &[f64], b: &[f64], n: usize| -> Vec<f64> {
            let mut out = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
                }
            }
            out
        };
        let assert_id = |label: &str, m: &[f64], n: usize| {
            for i in 0..n {
                for j in 0..n {
                    let err = (m[i * n + j] - f64::from(u8::from(i == j))).abs();
                    assert!(
                        err <= 1e-12,
                        "{label} [{i},{j}]: {} ({err:e})",
                        m[i * n + j]
                    );
                }
            }
        };
        let eval_gen = |k: ElementKey,
                        dim: usize,
                        coeffs: &[f64],
                        dofs: &[usize],
                        d: usize,
                        e: usize,
                        g: Generator|
         -> Vec<f64> {
            let td = tdim(k.cell);
            let blk = entity_moments(k.cell, k.family, k.degree, d, e, Some(g));
            let m_e = blk.points.len() / td;
            let n = dofs.len();
            assert_eq!(blk.num_dofs, n);
            let tab = tabulate_from_coefficients(k.cell, k.degree, dim, td, coeffs, &blk.points, 0)
                .unwrap();
            let mut mat = vec![0.0; n * n];
            for (r, w_row) in blk.weights.chunks_exact(m_e * td).enumerate() {
                for (c_idx, &dof) in dofs.iter().enumerate() {
                    mat[r * n + c_idx] = (0..m_e)
                        .map(|q| {
                            (0..td)
                                .map(|c| w_row[q * td + c] * tab.values[(q * dim + dof) * td + c])
                                .sum::<f64>()
                        })
                        .sum();
                }
            }
            mat
        };

        for family in FAMILIES {
            for cell in SIMPLICES {
                let k = key(family, cell, 3);
                let layout = build_hcurl_hdiv_layout(k);
                let data = build_simplex_hcurl_hdiv(k, layout.dim).unwrap();
                let edge_dofs = &layout.entity_dofs[1][0];
                if !edge_dofs.is_empty() {
                    let n = edge_dofs.len();
                    let rev = eval_gen(
                        k,
                        layout.dim,
                        &data.coefficients,
                        edge_dofs,
                        1,
                        0,
                        Generator::Reversal,
                    );
                    assert_id(&format!("{k:?} Rev^2"), &mat_mul(&rev, &rev, n), n);
                }
                if cell == CellType::Tetrahedron {
                    let face_dofs = &layout.entity_dofs[2][0];
                    let n = face_dofs.len();
                    let r = eval_gen(
                        k,
                        layout.dim,
                        &data.coefficients,
                        face_dofs,
                        2,
                        0,
                        Generator::Rotation,
                    );
                    let s = eval_gen(
                        k,
                        layout.dim,
                        &data.coefficients,
                        face_dofs,
                        2,
                        0,
                        Generator::Reflection,
                    );
                    let r2 = mat_mul(&r, &r, n);
                    let rs = mat_mul(&r, &s, n);
                    assert_id(&format!("{k:?} R^3"), &mat_mul(&r2, &r, n), n);
                    assert_id(&format!("{k:?} S^2"), &mat_mul(&s, &s, n), n);
                    assert_id(&format!("{k:?} (RS)^2"), &mat_mul(&rs, &rs, n), n);
                }
            }
        }
    }
}
