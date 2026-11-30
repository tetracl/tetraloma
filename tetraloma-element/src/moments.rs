// Design: section 26 ("Finite elements", "Construction", "DOF transformations", "Tensor factors");
// Appendix A.1–A.3, A.6; ADR-0071, ADR-0077, ADR-0080.
//! Shared sub-entity Legendre moment functional builder for `Family::N1curl` and
//! `Family::RaviartThomas` on triangles, quadrilaterals, tetrahedra and hexahedra.

use tetraloma_dims::CellType;
use tetraloma_refcell::{
    QuadratureRule, gauss_rule, num_sub_entities, polyset, reorient_sub_entity_points,
    sub_entities, sub_entity_points_to_cell, sub_entity_types, tdim, vertices,
};

use crate::ciarlet::FunctionalBlock;
use crate::layout::{
    TensorScope, hcurl_hdiv_tensor_comp_dofs, hcurl_hdiv_tensor_dir_counts, validate_key,
};
use crate::{ElementKey, Family, Generator, Variant};

/// One sub-entity's moment functional block.
pub(crate) struct EntityMoments {
    /// Number of interior DOFs (`n_e`) on this sub-entity.
    pub(crate) num_dofs: usize,
    /// Reference sample points in `[m_e][tdim]` order (empty when `num_dofs == 0`).
    pub(crate) points: Vec<f64>,
    /// Functional weights in `[n_e][m_e][tdim]` order (empty when `num_dofs == 0`).
    pub(crate) weights: Vec<f64>,
}

impl EntityMoments {
    fn empty() -> Self {
        Self {
            num_dofs: 0,
            points: Vec::new(),
            weights: Vec::new(),
        }
    }

    pub(crate) fn as_block(&self) -> FunctionalBlock<'_> {
        FunctionalBlock {
            points: &self.points,
            weights: &self.weights,
            num_dofs: self.num_dofs,
        }
    }
}

/// Applies the local → canonical reorientation map `Φ_G: K̂_entity → K̂_entity` of `generator`
/// to flat reference points on `entity`, delegating to `tetraloma_refcell::reorient_sub_entity_points`.
pub(crate) fn apply_generator(entity: CellType, generator: Generator, points: &[f64]) -> Vec<f64> {
    // `reorient_sub_entity_points` applies canonical → local = (R⁻¹)^rot ∘ S^refl, whereas DOF
    // base transformations apply local → canonical = S^refl ∘ R^rot with R = (R⁻¹)^{order - 1}.
    let bits = match (entity, generator) {
        (CellType::Interval, Generator::Reversal) => 0b001,
        (CellType::Triangle, Generator::Rotation) => 0b010,
        (CellType::Triangle | CellType::Quadrilateral, Generator::Reflection) => 0b100,
        (CellType::Quadrilateral, Generator::Rotation) => 0b011,
        _ => unreachable!("apply_generator called with unsupported ({entity:?}, {generator:?})"),
    };
    reorient_sub_entity_points(entity, bits, points)
        .expect("apply_generator called with validated entity, bits and point shape")
}

/// Jacobian `(J_G, det(J_G))` of optional affine sub-entity generator `G` (`apply_generator`),
/// derived by evaluating `G` on the reference vertices so `D(E o G) = T J_G` stays tied to one
/// source of truth (`reorient_sub_entity_points`).
fn generator_jacobian(entity: CellType, generator: Option<Generator>) -> ([[f64; 2]; 2], f64) {
    let Some(g) = generator else {
        return ([[1.0, 0.0], [0.0, 1.0]], 1.0);
    };
    match tdim(entity) {
        1 => {
            let img = apply_generator(entity, g, &[0.0, 1.0]);
            let j00 = img[1] - img[0];
            ([[j00, 0.0], [0.0, 0.0]], j00)
        }
        2 => {
            let img = apply_generator(entity, g, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
            let jg = [
                [img[2] - img[0], img[4] - img[0]],
                [img[3] - img[1], img[5] - img[1]],
            ];
            let det = jg[0][0] * jg[1][1] - jg[0][1] * jg[1][0];
            (jg, det)
        }
        _ => panic!("generator_jacobian: generator {g:?} does not apply to {entity:?}"),
    }
}

/// Applies optional sub-entity generator `G` via `apply_generator` and returns
/// `(G(points), J_G, det(J_G))`.
fn reorient(
    entity: CellType,
    generator: Option<Generator>,
    points: &[f64],
) -> (Vec<f64>, [[f64; 2]; 2], f64) {
    let (jg, det) = generator_jacobian(entity, generator);
    let pts = match generator {
        Some(g) => apply_generator(entity, g, points),
        None => points.to_vec(),
    };
    (pts, jg, det)
}

/// Tabulates 1D orthonormal Legendre polynomials of degree `max_deg` along each coordinate axis of
/// flat `[m][dim]` points.
fn tabulate_1d_axes(max_deg: u32, dim: usize, points: &[f64]) -> Vec<Vec<f64>> {
    let m = points.len() / dim;
    (0..dim)
        .map(|axis| {
            let coords: Vec<f64> = (0..m).map(|q| points[q * dim + axis]).collect();
            polyset::tabulate(CellType::Interval, max_deg, &coords, 0)
        })
        .collect()
}

/// Appends `n_rows` functional rows whose test values `psi` (`[n_rows][m]`) pair with direction
/// vector `dir` (`[td]`) and quadrature weights `q_weights` (`[m]`).
fn push_scalar_dir_rows(
    weights: &mut Vec<f64>,
    psi: &[f64],
    q_weights: &[f64],
    dir: &[f64],
    m: usize,
) {
    for row in psi.chunks_exact(m) {
        for (&p_val, &qw) in row.iter().zip(q_weights) {
            let s = qw * p_val;
            for &dc in dir {
                weights.push(s * dc);
            }
        }
    }
}

/// Returns `(test_degree, quadrature_rule)` for moment functionals on sub-entities of dimension
/// `d` of `cell` under `(family, degree)`, or `None` if those sub-entities carry no DOFs.
///
/// `test_degree` is the isotropic test-space degree (`degree - min_deg`, where `rule` has
/// exactness `degree + test_degree = 2 * degree - min_deg`). For anisotropic tensor-cell faces and
/// interiors, the directional degrees are `degree - 1` and `degree - 2`, whose product with the
/// element space also has directional degree `2 * degree - 2 = degree + test_degree`.
fn moment_quadrature_rule(
    cell: CellType,
    family: Family,
    degree: u32,
    d: usize,
) -> Option<(u32, QuadratureRule)> {
    let td = tdim(cell);
    let min_deg = match (d, td, cell, family) {
        (0, ..) | (1, 3, _, Family::RaviartThomas) => return None,
        (1, ..) | (2, 3, _, Family::RaviartThomas) => 1,
        (2, 3, _, Family::N1curl) => 2,
        (d, td, CellType::Tetrahedron, Family::N1curl) if d == td => 3,
        (d, td, _, _) if d == td => 2,
        _ => unreachable!("moment_quadrature_rule: unsupported ({cell:?}, {family:?}, d={d})"),
    };
    let test_deg = degree.checked_sub(min_deg)?;
    let entity_ty = if d == td {
        cell
    } else {
        let types = sub_entity_types(cell, d);
        debug_assert!(
            types.iter().all(|&t| t == types[0]),
            "moment_quadrature_rule assumes uniform sub-entity types for ({cell:?}, d={d})"
        );
        types[0]
    };
    Some((test_deg, gauss_rule(entity_ty, degree + test_deg)))
}

/// Writes the tensor-cell interior moment weights for `Quadrilateral` or `Hexahedron`
/// (`degree >= 2`) into `out` at row offset `dof_off` and column offset `col_off` (with row
/// stride `row_len`), returning the number of interior DOFs written.
#[expect(clippy::too_many_arguments)]
fn write_tensor_interior_weights(
    cell: CellType,
    family: Family,
    degree: u32,
    rule: &QuadratureRule,
    out: &mut [f64],
    row_len: usize,
    dof_off: usize,
    col_off: usize,
) -> usize {
    let td = tdim(cell);
    let m = rule.weights.len();
    let p1d = tabulate_1d_axes(degree - 1, td, &rule.points);
    let comp_dofs = hcurl_hdiv_tensor_comp_dofs(family, td, degree, TensorScope::Interior);
    for comp in 0..td {
        // ADR-0080: RTCF comp 0 and NCF comp 1 carry -1 to match consistent facet normals.
        let sign = if family == Family::RaviartThomas
            && ((td == 2 && comp == 0) || (td == 3 && comp == 1))
        {
            -1.0
        } else {
            1.0
        };
        let n_dir = hcurl_hdiv_tensor_dir_counts(family, td, degree, comp, TensorScope::Interior);
        debug_assert_eq!(n_dir[0] * n_dir[1] * n_dir[2], comp_dofs);
        let base_dof = dof_off + comp * comp_dofs;
        for lex in 0..comp_dofs {
            let k0 = lex % n_dir[0];
            let k1 = (lex / n_dir[0]) % n_dir[1];
            let k2 = lex / (n_dir[0] * n_dir[1]);
            let dst = &mut out[(base_dof + lex) * row_len + col_off..][..m * td];
            for (q, &qw) in rule.weights.iter().enumerate() {
                let mut val = sign * qw * p1d[0][k0 * m + q] * p1d[1][k1 * m + q];
                if td == 3 {
                    val *= p1d[2][k2 * m + q];
                }
                dst[q * td + comp] = val;
            }
        }
    }
    td * comp_dofs
}

/// Builds the interior (`d == tdim`) moment block on all four cells.
fn interior_moments(cell: CellType, family: Family, degree: u32) -> EntityMoments {
    let td = tdim(cell);
    let Some((test_deg, rule)) = moment_quadrature_rule(cell, family, degree, td) else {
        return EntityMoments::empty();
    };
    let m = rule.weights.len();
    match cell {
        CellType::Triangle | CellType::Tetrahedron => {
            let psi = polyset::tabulate(cell, test_deg, &rule.points, 0);
            let n_comp = polyset::dim(cell, test_deg);
            let mut weights = Vec::with_capacity(td * n_comp * m * td);
            for comp in 0..td {
                let mut axis = [0.0; 3];
                axis[comp] = 1.0;
                push_scalar_dir_rows(&mut weights, &psi, &rule.weights, &axis[..td], m);
            }
            EntityMoments {
                num_dofs: td * n_comp,
                points: rule.points,
                weights,
            }
        }
        CellType::Quadrilateral | CellType::Hexahedron => {
            let num_dofs =
                td * hcurl_hdiv_tensor_comp_dofs(family, td, degree, TensorScope::Interior);
            let mut weights = vec![0.0; num_dofs * m * td];
            let written = write_tensor_interior_weights(
                cell,
                family,
                degree,
                &rule,
                &mut weights,
                m * td,
                0,
                0,
            );
            debug_assert_eq!(written, num_dofs);
            EntityMoments {
                num_dofs,
                points: rule.points,
                weights,
            }
        }
        _ => unreachable!("unsupported cell {cell:?}"),
    }
}

/// Builds the moment functional block `(points, weights)` for sub-entity `(d, e)` of `cell`
/// under `family` (`N1curl` or `RaviartThomas`) and `degree`, optionally reoriented by `generator`.
pub(crate) fn entity_moments(
    cell: CellType,
    family: Family,
    degree: u32,
    d: usize,
    e: usize,
    generator: Option<Generator>,
) -> EntityMoments {
    debug_assert!(
        matches!(family, Family::N1curl | Family::RaviartThomas)
            && validate_key(ElementKey {
                family,
                cell,
                degree,
                variant: Variant::Legendre,
            })
            .is_ok(),
        "entity_moments: unsupported ({family:?}, {cell:?}, degree={degree})"
    );
    let td = tdim(cell);
    assert!(
        d <= td && e < num_sub_entities(cell, d),
        "entity_moments: sub-entity ({d}, {e}) out of range for {cell:?}"
    );
    if d == 0 {
        assert!(
            generator.is_none(),
            "entity_moments: generator does not apply to vertices"
        );
        return EntityMoments::empty();
    }
    if d == td {
        assert!(
            generator.is_none(),
            "entity_moments: generator does not apply to cell interior"
        );
        return interior_moments(cell, family, degree);
    }

    let entity_ty = sub_entity_types(cell, d)[e];
    let Some((test_deg, rule)) = moment_quadrature_rule(cell, family, degree, d) else {
        let _ = reorient(entity_ty, generator, &[]);
        return EntityMoments::empty();
    };
    let m = rule.weights.len();
    let (reor_pts, jg, det_jg) = reorient(entity_ty, generator, &rule.points);
    let points = sub_entity_points_to_cell(cell, d, e, &reor_pts)
        .expect("validated sub-entity and quadrature points");
    let verts = vertices(cell);
    let ev = sub_entities(cell, d)[e];
    let v0 = verts[ev[0]];

    if d == 1 {
        let t: Vec<f64> = (0..td).map(|c| verts[ev[1]][c] - v0[c]).collect();
        let dir: Vec<f64> = match family {
            Family::N1curl => t.iter().map(|&x| det_jg * x).collect(),
            // ADR-0080: 2D consistent facet normal (-t_y, t_x).
            Family::RaviartThomas => vec![-det_jg * t[1], det_jg * t[0]],
            Family::Lagrange => unreachable!(),
        };
        let psi = polyset::tabulate(CellType::Interval, test_deg, &rule.points, 0);
        let num_dofs = degree as usize;
        let mut weights = Vec::with_capacity(num_dofs * m * td);
        push_scalar_dir_rows(&mut weights, &psi, &rule.weights, &dir, m);
        return EntityMoments {
            num_dofs,
            points,
            weights,
        };
    }

    // Remaining case: d == 2, td == 3 (triangular or quadrilateral face of Tet or Hex).
    debug_assert_eq!((d, td), (2, 3));
    let t0 = [
        verts[ev[1]][0] - v0[0],
        verts[ev[1]][1] - v0[1],
        verts[ev[1]][2] - v0[2],
    ];
    let t1 = [
        verts[ev[2]][0] - v0[0],
        verts[ev[2]][1] - v0[1],
        verts[ev[2]][2] - v0[2],
    ];

    match family {
        Family::RaviartThomas => {
            // ADR-0080: 3D consistent facet normal (v1 - v0) x (v2 - v0).
            let dir = [
                det_jg * (t0[1] * t1[2] - t0[2] * t1[1]),
                det_jg * (t0[2] * t1[0] - t0[0] * t1[2]),
                det_jg * (t0[0] * t1[1] - t0[1] * t1[0]),
            ];
            let psi = polyset::tabulate(entity_ty, test_deg, &rule.points, 0);
            let num_dofs = polyset::dim(entity_ty, test_deg);
            let mut weights = Vec::with_capacity(num_dofs * m * 3);
            push_scalar_dir_rows(&mut weights, &psi, &rule.weights, &dir, m);
            EntityMoments {
                num_dofs,
                points,
                weights,
            }
        }
        Family::N1curl => {
            let b0: [f64; 3] = std::array::from_fn(|c| jg[0][0] * t0[c] + jg[1][0] * t1[c]);
            let b1: [f64; 3] = std::array::from_fn(|c| jg[0][1] * t0[c] + jg[1][1] * t1[c]);

            if entity_ty == CellType::Triangle {
                let psi = polyset::tabulate(CellType::Triangle, test_deg, &rule.points, 0);
                let n_comp = polyset::dim(CellType::Triangle, test_deg);
                let mut weights = Vec::with_capacity(2 * n_comp * m * 3);
                push_scalar_dir_rows(&mut weights, &psi, &rule.weights, &b0, m);
                push_scalar_dir_rows(&mut weights, &psi, &rule.weights, &b1, m);
                EntityMoments {
                    num_dofs: 2 * n_comp,
                    points,
                    weights,
                }
            } else {
                // Quadrilateral face: Q_{p-1, p-2} along b0, Q_{p-2, p-1} along b1 (s0 fastest).
                let p1d = tabulate_1d_axes(degree - 1, 2, &rule.points);
                let n_comp =
                    hcurl_hdiv_tensor_comp_dofs(Family::N1curl, 2, degree, TensorScope::Interior);
                let mut weights = Vec::with_capacity(2 * n_comp * m * 3);
                for (comp, b_vec) in [b0, b1].into_iter().enumerate() {
                    let [n0, n1, _] = hcurl_hdiv_tensor_dir_counts(
                        Family::N1curl,
                        2,
                        degree,
                        comp,
                        TensorScope::Interior,
                    );
                    for k1 in 0..n1 {
                        for k0 in 0..n0 {
                            for (q, &qw) in rule.weights.iter().enumerate() {
                                let s = qw * p1d[0][k0 * m + q] * p1d[1][k1 * m + q];
                                for bc in b_vec {
                                    weights.push(s * bc);
                                }
                            }
                        }
                    }
                }
                EntityMoments {
                    num_dofs: 2 * n_comp,
                    points,
                    weights,
                }
            }
        }
        Family::Lagrange => unreachable!(),
    }
}

/// Builds all per-entity moment functional blocks for `(family, cell, degree)` in ascending
/// `(d, e)` order (matching `layout::build_hcurl_hdiv_layout`).
pub(crate) fn all_entity_moments(
    family: Family,
    cell: CellType,
    degree: u32,
) -> Vec<EntityMoments> {
    let td = tdim(cell);
    let mut blocks = Vec::new();
    for d in 0..=td {
        for e in 0..num_sub_entities(cell, d) {
            blocks.push(entity_moments(cell, family, degree, d, e, None));
        }
    }
    blocks
}

/// Concatenates the sample points of all non-empty functional blocks in `[m][tdim]` order.
pub(crate) fn collect_interpolation_points(blocks: &[EntityMoments]) -> Vec<f64> {
    let total_len: usize = blocks
        .iter()
        .filter(|b| b.num_dofs > 0)
        .map(|b| b.points.len())
        .sum();
    let mut points = Vec::with_capacity(total_len);
    for blk in blocks {
        if blk.num_dofs > 0 {
            points.extend_from_slice(&blk.points);
        }
    }
    points
}

/// Returns the concatenated reference sample points `[m][tdim]` of all non-empty moment blocks
/// for `(family, cell, degree)` without allocating any moment weights.
pub(crate) fn interpolation_points(family: Family, cell: CellType, degree: u32) -> Vec<f64> {
    debug_assert!(
        matches!(family, Family::N1curl | Family::RaviartThomas)
            && validate_key(ElementKey {
                family,
                cell,
                degree,
                variant: Variant::Legendre,
            })
            .is_ok(),
        "interpolation_points: unsupported ({family:?}, {cell:?}, degree={degree})"
    );
    let td = tdim(cell);
    let mut points = Vec::new();
    for d in 0..=td {
        let Some((_, rule)) = moment_quadrature_rule(cell, family, degree, d) else {
            continue;
        };
        if d == td {
            points.extend_from_slice(&rule.points);
        } else {
            for e in 0..num_sub_entities(cell, d) {
                let mapped = sub_entity_points_to_cell(cell, d, e, &rule.points)
                    .expect("validated sub-entity and quadrature points");
                points.extend_from_slice(&mapped);
            }
        }
    }
    points
}

/// Assembles the flat `(interpolation_points, interpolation_matrix)` (`[m][tdim]` and
/// `[dim][m][tdim]`) from per-entity functional blocks.
#[cfg(test)]
pub(crate) fn assemble_interpolation_from_blocks(
    td: usize,
    dim: usize,
    blocks: &[EntityMoments],
) -> (Vec<f64>, Vec<f64>) {
    let points = collect_interpolation_points(blocks);
    let row_len = points.len();
    debug_assert!(row_len.is_multiple_of(td));
    let mut matrix = vec![0.0; dim * row_len];
    let mut dof_off = 0usize;
    let mut col_off = 0usize;
    for blk in blocks {
        if blk.num_dofs == 0 {
            continue;
        }
        let blk_cols = blk.points.len();
        for (r, w_row) in blk.weights.chunks_exact(blk_cols).enumerate() {
            let dst = &mut matrix[(dof_off + r) * row_len + col_off..][..blk_cols];
            dst.copy_from_slice(w_row);
        }
        dof_off += blk.num_dofs;
        col_off += blk_cols;
    }
    assert_eq!(
        dof_off, dim,
        "assemble_interpolation_from_blocks: blocks sum to {dof_off} DOFs, expected {dim}"
    );
    (points, matrix)
}

/// Assembles the flat `[dim][m][tdim]` interpolation matrix block-by-block on demand for lazy
/// caching, writing tensor-cell interior weights directly into the output matrix so peak memory
/// stays at one dense table. `row_len` is `interpolation_points.len()` (`m * tdim`).
pub(crate) fn assemble_interpolation_matrix(
    family: Family,
    cell: CellType,
    degree: u32,
    dim: usize,
    row_len: usize,
) -> Vec<f64> {
    debug_assert!(
        matches!(family, Family::N1curl | Family::RaviartThomas)
            && validate_key(ElementKey {
                family,
                cell,
                degree,
                variant: Variant::Legendre,
            })
            .is_ok(),
        "assemble_interpolation_matrix: unsupported ({family:?}, {cell:?}, degree={degree})"
    );
    let td = tdim(cell);
    debug_assert!(row_len.is_multiple_of(td));
    let mut matrix = vec![0.0; dim * row_len];
    let mut dof_off = 0usize;
    let mut col_off = 0usize;
    for d in 0..=td {
        for e in 0..num_sub_entities(cell, d) {
            if d == td && matches!(cell, CellType::Quadrilateral | CellType::Hexahedron) {
                if let Some((_, rule)) = moment_quadrature_rule(cell, family, degree, td) {
                    let blk_cols = rule.points.len();
                    dof_off += write_tensor_interior_weights(
                        cell,
                        family,
                        degree,
                        &rule,
                        &mut matrix,
                        row_len,
                        dof_off,
                        col_off,
                    );
                    col_off += blk_cols;
                }
                continue;
            }
            let blk = entity_moments(cell, family, degree, d, e, None);
            if blk.num_dofs == 0 {
                continue;
            }
            let blk_cols = blk.points.len();
            for (r, w_row) in blk.weights.chunks_exact(blk_cols).enumerate() {
                matrix[(dof_off + r) * row_len + col_off..][..blk_cols].copy_from_slice(w_row);
            }
            dof_off += blk.num_dofs;
            col_off += blk_cols;
        }
    }
    assert_eq!(
        dof_off, dim,
        "assemble_interpolation_matrix: blocks sum to {dof_off} DOFs, expected {dim}"
    );
    assert_eq!(
        col_off, row_len,
        "assemble_interpolation_matrix: blocks span {col_off} columns, expected {row_len}"
    );
    matrix
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::CellType;
    use tetraloma_refcell::{num_sub_entities, sub_entity_types, tdim};

    use super::*;
    use crate::layout::{build_hcurl_hdiv_layout, hcurl_hdiv_max_degree};
    use crate::{ElementKey, Variant};

    const CELLS: [CellType; 4] = [
        CellType::Triangle,
        CellType::Quadrilateral,
        CellType::Tetrahedron,
        CellType::Hexahedron,
    ];

    /// Non-symmetric polynomial vector field used to verify flat-matrix assembly and reoriented
    /// functionals independently of `generator_jacobian`.
    fn test_field(x: &[f64]) -> [f64; 3] {
        let (x0, x1, x2) = (x[0], x[1], *x.get(2).unwrap_or(&0.0));
        [
            0.3 + 1.1 * x0 - 0.7 * x1 + 0.4 * x0 * x0 - 0.5 * x2 + 0.6 * x1 * x2,
            -0.2 + 0.6 * x0 + 0.9 * x1 - 0.3 * x1 * x2 + 0.8 * x2 * x2 + 0.5 * x0 * x1,
            0.5 - 0.4 * x0 * x1 + 0.9 * x2 + 0.7 * x0 * x2 - 0.2 * x1 * x1,
        ]
    }

    #[test]
    fn moment_counts_shapes_and_assembly_match_layout_across_all_cells() {
        for family in [Family::N1curl, Family::RaviartThomas] {
            for cell in CELLS {
                let td = tdim(cell);
                let max_p = hcurl_hdiv_max_degree(cell).unwrap();
                // On Hexahedron, dense interior blocks at p = 20 would be >4 GB (section 26:
                // dense tensor construction is for p <= 8); test full blocks up to p = 8 and
                // proper sub-entities (d < 3) up to max_p = 20.
                let full_degrees: &[u32] = if cell == CellType::Hexahedron {
                    &[1, 2, 3, 5, 8]
                } else {
                    &[1, 2, 3, 5, max_p]
                };
                for &degree in full_degrees {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    let layout = build_hcurl_hdiv_layout(key);
                    let blocks = all_entity_moments(family, cell, degree);
                    let mut idx = 0;
                    for d in 0..=td {
                        for e in 0..num_sub_entities(cell, d) {
                            let blk = &blocks[idx];
                            idx += 1;
                            assert_eq!(
                                blk.num_dofs,
                                layout.entity_dofs[d][e].len(),
                                "{key:?} ({d}, {e})"
                            );
                            if blk.num_dofs == 0 {
                                assert!(blk.points.is_empty() && blk.weights.is_empty());
                            } else {
                                assert!(blk.points.len().is_multiple_of(td));
                                let m_e = blk.points.len() / td;
                                assert_eq!(blk.weights.len(), blk.num_dofs * m_e * td);
                            }
                        }
                    }
                    assert_eq!(idx, blocks.len());
                    assert_eq!(
                        interpolation_points(family, cell, degree),
                        collect_interpolation_points(&blocks),
                        "{key:?}: points-only collector"
                    );

                    // Independent flat-matrix block-placement check on all four cells: apply the
                    // assembled matrix to `test_field(pts)` and compare row-by-row with direct
                    // per-block evaluation.
                    if degree <= 4 {
                        let (pts, mat) =
                            assemble_interpolation_from_blocks(td, layout.dim, &blocks);
                        assert_eq!(
                            mat,
                            assemble_interpolation_matrix(
                                family,
                                cell,
                                degree,
                                layout.dim,
                                pts.len()
                            ),
                            "{key:?}: streaming interpolation matrix"
                        );
                        let m = pts.len() / td;
                        assert_eq!(mat.len(), layout.dim * m * td);
                        let u_flat: Vec<f64> = pts
                            .chunks_exact(td)
                            .flat_map(|x| test_field(x)[..td].to_vec())
                            .collect();
                        let mut expected: Vec<f64> = Vec::with_capacity(layout.dim);
                        for blk in &blocks {
                            if blk.num_dofs == 0 {
                                continue;
                            }
                            let m_e = blk.points.len() / td;
                            let u_blk: Vec<f64> = blk
                                .points
                                .chunks_exact(td)
                                .flat_map(|x| test_field(x)[..td].to_vec())
                                .collect();
                            for w_row in blk.weights.chunks_exact(m_e * td) {
                                expected.push(w_row.iter().zip(&u_blk).map(|(&a, &b)| a * b).sum());
                            }
                        }
                        assert_eq!(expected.len(), layout.dim);
                        for (i, (m_row, &want)) in
                            mat.chunks_exact(m * td).zip(&expected).enumerate()
                        {
                            let got: f64 = m_row.iter().zip(&u_flat).map(|(&a, &b)| a * b).sum();
                            assert!(
                                (got - want).abs() <= 1e-14,
                                "{key:?} dof {i}: flat {got} vs block {want}"
                            );
                        }
                    }
                }
                if cell == CellType::Hexahedron {
                    let key = ElementKey {
                        family,
                        cell,
                        degree: max_p,
                        variant: Variant::Legendre,
                    };
                    let layout = build_hcurl_hdiv_layout(key);
                    for d in 0..td {
                        for e in 0..num_sub_entities(cell, d) {
                            let blk = entity_moments(cell, family, max_p, d, e, None);
                            assert_eq!(blk.num_dofs, layout.entity_dofs[d][e].len());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rt_facet_normals_and_tensor_interior_signs_match_adr0080() {
        let sum_vec = |blk: &EntityMoments, row: usize, td: usize| -> Vec<f64> {
            let m = blk.points.len() / td;
            (0..td)
                .map(|c| (0..m).map(|q| blk.weights[(row * m + q) * td + c]).sum())
                .collect()
        };
        // Quadrilateral RTCF_2: edges 0,3 -> +e_y; edges 1,2 -> -e_x; interior comp 0 -> -1, comp 1 -> +1.
        let q_e0 = entity_moments(
            CellType::Quadrilateral,
            Family::RaviartThomas,
            2,
            1,
            0,
            None,
        );
        let q_e1 = entity_moments(
            CellType::Quadrilateral,
            Family::RaviartThomas,
            2,
            1,
            1,
            None,
        );
        let q_int = entity_moments(
            CellType::Quadrilateral,
            Family::RaviartThomas,
            2,
            2,
            0,
            None,
        );
        let s0 = sum_vec(&q_e0, 0, 2);
        let s1 = sum_vec(&q_e1, 0, 2);
        assert!(s0[0].abs() < 1e-14 && (s0[1] - 1.0).abs() < 1e-14, "{s0:?}");
        assert!((s1[0] + 1.0).abs() < 1e-14 && s1[1].abs() < 1e-14, "{s1:?}");
        let qi0 = sum_vec(&q_int, 0, 2);
        let qi1 = sum_vec(&q_int, 2, 2);
        assert!(
            (qi0[0] + 1.0).abs() < 1e-14 && qi0[1].abs() < 1e-14,
            "{qi0:?}"
        );
        assert!(
            qi1[0].abs() < 1e-14 && (qi1[1] - 1.0).abs() < 1e-14,
            "{qi1:?}"
        );

        // Hexahedron NCF_2: face normals and interior component signs (comp 1 carries -1).
        for (f, want) in [
            (0, [0.0, 0.0, 1.0]),
            (1, [0.0, -1.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 0.0, 0.0]),
            (4, [0.0, -1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
        ] {
            let blk = entity_moments(CellType::Hexahedron, Family::RaviartThomas, 2, 2, f, None);
            let got = sum_vec(&blk, 0, 3);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-14, "hex face {f}: {got:?} vs {want:?}");
            }
        }
        let h_int = entity_moments(CellType::Hexahedron, Family::RaviartThomas, 2, 3, 0, None);
        for (comp, want) in [
            (0, [1.0, 0.0, 0.0]),
            (1, [0.0, -1.0, 0.0]),
            (2, [0.0, 0.0, 1.0]),
        ] {
            let got = sum_vec(&h_int, comp * 4, 3);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-14, "hex int comp {comp}: {got:?}");
            }
        }
    }

    #[test]
    fn reoriented_moments_match_independent_affine_pullback_on_every_row() {
        let eval_block = |blk: &EntityMoments, td: usize| -> Vec<f64> {
            let m = blk.points.len() / td;
            let u: Vec<f64> = blk
                .points
                .chunks_exact(td)
                .flat_map(|x| test_field(x)[..td].to_vec())
                .collect();
            blk.weights
                .chunks_exact(m * td)
                .map(|w| w.iter().zip(&u).map(|(&a, &b)| a * b).sum())
                .collect()
        };

        // 1D edges (d = 1) on Triangle and Quadrilateral: compare every row under Reversal
        // against the independent affine Jacobian column `E(G(1)) - E(G(0))`.
        let deg = 3u32;
        let edge_rule = gauss_rule(CellType::Interval, 2 * deg - 1);
        let edge_psi = polyset::tabulate(CellType::Interval, deg - 1, &edge_rule.points, 0);
        let m_edge = edge_rule.weights.len();
        for family in [Family::N1curl, Family::RaviartThomas] {
            for cell in [CellType::Triangle, CellType::Quadrilateral] {
                let td = tdim(cell);
                for e in 0..num_sub_entities(cell, 1) {
                    let rev = entity_moments(cell, family, deg, 1, e, Some(Generator::Reversal));
                    let got = eval_block(&rev, td);
                    let ends = sub_entity_points_to_cell(
                        cell,
                        1,
                        e,
                        &apply_generator(CellType::Interval, Generator::Reversal, &[0.0, 1.0]),
                    )
                    .unwrap();
                    let col = [ends[2] - ends[0], ends[3] - ends[1]];
                    let dir = if family == Family::N1curl {
                        col
                    } else {
                        [-col[1], col[0]]
                    };
                    let pts = sub_entity_points_to_cell(
                        cell,
                        1,
                        e,
                        &apply_generator(
                            CellType::Interval,
                            Generator::Reversal,
                            &edge_rule.points,
                        ),
                    )
                    .unwrap();
                    for (r, &g_val) in got.iter().enumerate() {
                        let want: f64 = (0..m_edge)
                            .map(|q| {
                                let u = test_field(&pts[q * td..(q + 1) * td]);
                                edge_rule.weights[q]
                                    * edge_psi[r * m_edge + q]
                                    * (u[0] * dir[0] + u[1] * dir[1])
                            })
                            .sum();
                        assert!(
                            (g_val - want).abs() <= 1e-13,
                            "{family:?} {cell:?} e={e} row {r}: {g_val} vs {want}"
                        );
                    }
                }
            }
        }

        // 2D faces (d = 2) on Tetrahedron and Hexahedron: derive `B = D(E o G)` directly from
        // `E(G(0,0))`, `E(G(1,0))`, `E(G(0,1))` and verify every row under Rotation and Reflection.
        for cell in [CellType::Tetrahedron, CellType::Hexahedron] {
            for (f, &fty) in sub_entity_types(cell, 2).iter().enumerate() {
                for g in [Generator::Rotation, Generator::Reflection] {
                    let ref_pts = apply_generator(fty, g, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
                    let img = sub_entity_points_to_cell(cell, 2, f, &ref_pts).unwrap();
                    let col0 = [img[3] - img[0], img[4] - img[1], img[5] - img[2]];
                    let col1 = [img[6] - img[0], img[7] - img[1], img[8] - img[2]];
                    let n_reor = [
                        col0[1] * col1[2] - col0[2] * col1[1],
                        col0[2] * col1[0] - col0[0] * col1[2],
                        col0[0] * col1[1] - col0[1] * col1[0],
                    ];

                    // RT face: every row matches integral of `psi_r(s) * (u(E(G(s))) . (col0 x col1))`.
                    let rt_blk = entity_moments(cell, Family::RaviartThomas, deg, 2, f, Some(g));
                    let rt_got = eval_block(&rt_blk, 3);
                    let rt_rule = gauss_rule(fty, 2 * deg - 1);
                    let rt_pts = sub_entity_points_to_cell(
                        cell,
                        2,
                        f,
                        &apply_generator(fty, g, &rt_rule.points),
                    )
                    .unwrap();
                    let rt_psi = polyset::tabulate(fty, deg - 1, &rt_rule.points, 0);
                    let m_rt = rt_rule.weights.len();
                    for (r, &g_val) in rt_got.iter().enumerate() {
                        let want: f64 = (0..m_rt)
                            .map(|q| {
                                let u = test_field(&rt_pts[q * 3..(q + 1) * 3]);
                                rt_rule.weights[q]
                                    * rt_psi[r * m_rt + q]
                                    * (u[0] * n_reor[0] + u[1] * n_reor[1] + u[2] * n_reor[2])
                            })
                            .sum();
                        assert!(
                            (g_val - want).abs() <= 1e-13,
                            "RT {cell:?} f={f} {g:?} row {r}: {g_val} vs {want}"
                        );
                    }

                    // N1curl face: every row matches integral of `psi_r(s) * (u(E(G(s))) . col_a)`.
                    let nc_blk = entity_moments(cell, Family::N1curl, deg, 2, f, Some(g));
                    let nc_got = eval_block(&nc_blk, 3);
                    let nc_rule = gauss_rule(fty, 2 * deg - 2);
                    let nc_pts = sub_entity_points_to_cell(
                        cell,
                        2,
                        f,
                        &apply_generator(fty, g, &nc_rule.points),
                    )
                    .unwrap();
                    let m_nc = nc_rule.weights.len();
                    let mut nc_want: Vec<f64> = Vec::with_capacity(nc_blk.num_dofs);
                    if fty == CellType::Triangle {
                        let psi =
                            polyset::tabulate(CellType::Triangle, deg - 2, &nc_rule.points, 0);
                        for col in [col0, col1] {
                            for p_row in psi.chunks_exact(m_nc) {
                                nc_want.push(
                                    (0..m_nc)
                                        .map(|q| {
                                            let u = test_field(&nc_pts[q * 3..(q + 1) * 3]);
                                            nc_rule.weights[q]
                                                * p_row[q]
                                                * (u[0] * col[0] + u[1] * col[1] + u[2] * col[2])
                                        })
                                        .sum(),
                                );
                            }
                        }
                    } else {
                        let p = deg as usize;
                        let p1d = tabulate_1d_axes(deg - 1, 2, &nc_rule.points);
                        for (col, (n0, n1)) in [(col0, (p, p - 1)), (col1, (p - 1, p))] {
                            for k1 in 0..n1 {
                                for k0 in 0..n0 {
                                    nc_want.push(
                                        (0..m_nc)
                                            .map(|q| {
                                                let u = test_field(&nc_pts[q * 3..(q + 1) * 3]);
                                                nc_rule.weights[q]
                                                    * p1d[0][k0 * m_nc + q]
                                                    * p1d[1][k1 * m_nc + q]
                                                    * (u[0] * col[0]
                                                        + u[1] * col[1]
                                                        + u[2] * col[2])
                                            })
                                            .sum(),
                                    );
                                }
                            }
                        }
                    }
                    assert_eq!(nc_got.len(), nc_want.len());
                    for (r, (&g_val, &w_val)) in nc_got.iter().zip(&nc_want).enumerate() {
                        assert!(
                            (g_val - w_val).abs() <= 1e-13,
                            "N1curl {cell:?} f={f} {g:?} row {r}: {g_val} vs {w_val}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn generator_jacobian_derived_from_apply_generator_matches_appendix_a6() {
        let cases = [
            (CellType::Interval, None, [[1.0, 0.0], [0.0, 1.0]], 1.0),
            (
                CellType::Interval,
                Some(Generator::Reversal),
                [[-1.0, 0.0], [0.0, 0.0]],
                -1.0,
            ),
            (
                CellType::Triangle,
                Some(Generator::Rotation),
                [[0.0, 1.0], [-1.0, -1.0]],
                1.0,
            ),
            (
                CellType::Triangle,
                Some(Generator::Reflection),
                [[0.0, 1.0], [1.0, 0.0]],
                -1.0,
            ),
            (
                CellType::Quadrilateral,
                Some(Generator::Rotation),
                [[0.0, 1.0], [-1.0, 0.0]],
                1.0,
            ),
            (
                CellType::Quadrilateral,
                Some(Generator::Reflection),
                [[0.0, 1.0], [1.0, 0.0]],
                -1.0,
            ),
        ];
        for (entity, generator, want_jg, want_det) in cases {
            let (jg, det) = generator_jacobian(entity, generator);
            for r in 0..2 {
                for c in 0..2 {
                    assert!(
                        (jg[r][c] - want_jg[r][c]).abs() <= 1e-15,
                        "{entity:?} {generator:?} J[{r},{c}]: {} vs {}",
                        jg[r][c],
                        want_jg[r][c]
                    );
                }
            }
            assert!(
                (det - want_det).abs() <= 1e-15,
                "{entity:?} {generator:?} det: {det} vs {want_det}"
            );
        }
    }

    #[test]
    fn moment_quadrature_rule_matches_dof_presence_and_exactness_bounds() {
        for family in [Family::N1curl, Family::RaviartThomas] {
            for cell in CELLS {
                let td = tdim(cell);
                let max_p = hcurl_hdiv_max_degree(cell).unwrap();
                for degree in [1u32, 2, 3, max_p] {
                    let layout = build_hcurl_hdiv_layout(ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    });
                    for d in 0..=td {
                        let has_dofs = !layout.entity_dofs[d][0].is_empty();
                        let got = moment_quadrature_rule(cell, family, degree, d);
                        assert_eq!(
                            got.is_some(),
                            has_dofs,
                            "{family:?} {cell:?} p={degree} d={d}"
                        );
                        if let Some((test_deg, rule)) = got {
                            // Independent literal table of `(entity_ty, min_deg)` for each
                            // `(cell, family, d)` so the test pins exact `test_deg` and requested
                            // rule degree (not just the function's own `test_deg`).
                            let (want_ety, want_min_deg) = match (cell, family, d) {
                                (_, _, 1) => (CellType::Interval, 1u32),
                                (CellType::Triangle, _, 2) => (CellType::Triangle, 2),
                                (CellType::Quadrilateral, _, 2) => (CellType::Quadrilateral, 2),
                                (CellType::Tetrahedron, Family::RaviartThomas, 2) => {
                                    (CellType::Triangle, 1)
                                }
                                (CellType::Tetrahedron, Family::N1curl, 2) => {
                                    (CellType::Triangle, 2)
                                }
                                (CellType::Hexahedron, Family::RaviartThomas, 2) => {
                                    (CellType::Quadrilateral, 1)
                                }
                                (CellType::Hexahedron, Family::N1curl, 2) => {
                                    (CellType::Quadrilateral, 2)
                                }
                                (CellType::Tetrahedron, Family::N1curl, 3) => {
                                    (CellType::Tetrahedron, 3)
                                }
                                (CellType::Tetrahedron, Family::RaviartThomas, 3) => {
                                    (CellType::Tetrahedron, 2)
                                }
                                (CellType::Hexahedron, _, 3) => (CellType::Hexahedron, 2),
                                _ => unreachable!(),
                            };
                            let want_req_deg = 2 * degree - want_min_deg;
                            assert_eq!(test_deg, degree - want_min_deg);
                            assert_eq!(rule.cell, want_ety);
                            assert_eq!(
                                rule.points.len(),
                                gauss_rule(want_ety, want_req_deg).points.len(),
                                "{family:?} {cell:?} p={degree} d={d}"
                            );
                        }
                    }
                }
            }
        }
    }
}
