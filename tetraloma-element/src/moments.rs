// Design: section 26 ("Finite elements", "Construction", "DOF transformations", "Tensor factors");
// Appendix A.1–A.3, A.6; ADR-0071, ADR-0077, ADR-0080.
//! Shared sub-entity Legendre moment functional builder for `Family::N1curl` and
//! `Family::RaviartThomas` on triangles, quadrilaterals, tetrahedra and hexahedra.

use tetraloma_dims::CellType;
use tetraloma_refcell::{
    gauss_rule, num_sub_entities, polyset, sub_entities, sub_entity_types, tdim, vertices,
};

use crate::ciarlet::FunctionalBlock;
use crate::layout::hcurl_hdiv_max_degree;
use crate::{Family, Generator};

/// One sub-entity's moment functional block.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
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

    #[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
    pub(crate) fn as_block(&self) -> FunctionalBlock<'_> {
        FunctionalBlock {
            points: &self.points,
            weights: &self.weights,
            num_dofs: self.num_dofs,
        }
    }
}

/// Maps flat points `[m][d]` on proper sub-entity `(d, e)` (`1 <= d < tdim(cell)`) into cell
/// reference coordinates `[m][tdim]` via `v0 + sum_k s_k (v_{k+1} - v0)`.
fn map_sub_entity_points(cell: CellType, d: usize, e: usize, points: &[f64]) -> Vec<f64> {
    let td = tdim(cell);
    let verts = vertices(cell);
    let ev = sub_entities(cell, d)[e];
    let v0 = verts[ev[0]];
    debug_assert!(d > 0 && d < td && points.len().is_multiple_of(d));
    let mut out = Vec::with_capacity((points.len() / d) * td);
    for s in points.chunks_exact(d) {
        for c in 0..td {
            let delta: f64 = (0..d).map(|k| s[k] * (verts[ev[k + 1]][c] - v0[c])).sum();
            out.push(v0[c] + delta);
        }
    }
    out
}

/// Applies optional sub-entity generator `G` to `points`, returning `(G(points), J_G, det(J_G))`.
///
/// Matches Appendix A.6 and `transform.rs`: `s_canon = G(s_local)`, so `D(E o G) = T J_G`.
fn reorient(
    entity: CellType,
    generator: Option<Generator>,
    points: &[f64],
) -> (Vec<f64>, [[f64; 2]; 2], f64) {
    let Some(g) = generator else {
        return (points.to_vec(), [[1.0, 0.0], [0.0, 1.0]], 1.0);
    };
    match (entity, g) {
        (CellType::Interval, Generator::Reversal) => (
            points.iter().map(|&t| 1.0 - t).collect(),
            [[-1.0, 0.0], [0.0, 0.0]],
            -1.0,
        ),
        (CellType::Triangle, Generator::Rotation) => (
            points
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|p| [p[1], 1.0 - p[0] - p[1]])
                .collect(),
            [[0.0, 1.0], [-1.0, -1.0]],
            1.0,
        ),
        (CellType::Triangle | CellType::Quadrilateral, Generator::Reflection) => (
            points
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|p| [p[1], p[0]])
                .collect(),
            [[0.0, 1.0], [1.0, 0.0]],
            -1.0,
        ),
        (CellType::Quadrilateral, Generator::Rotation) => (
            points
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|p| [p[1], 1.0 - p[0]])
                .collect(),
            [[0.0, 1.0], [-1.0, 0.0]],
            1.0,
        ),
        _ => panic!("entity_moments: generator {g:?} does not apply to {entity:?}"),
    }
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

/// Builds the interior (`d == tdim`) moment block on all four cells.
fn interior_moments(cell: CellType, family: Family, degree: u32) -> EntityMoments {
    let td = tdim(cell);
    let p = degree as usize;
    match cell {
        CellType::Triangle | CellType::Tetrahedron => {
            let min_deg = if cell == CellType::Tetrahedron && family == Family::N1curl {
                3
            } else {
                2
            };
            if degree < min_deg {
                return EntityMoments::empty();
            }
            let test_deg = degree - min_deg;
            let rule = gauss_rule(cell, degree + test_deg);
            let m = rule.weights.len();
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
            if degree == 1 {
                return EntityMoments::empty();
            }
            let rule = gauss_rule(cell, 2 * degree - 2);
            let m = rule.weights.len();
            let p1d = tabulate_1d_axes(degree - 1, td, &rule.points);
            let mut num_dofs = 0usize;
            let mut weights = Vec::new();
            for comp in 0..td {
                // ADR-0080: RTCF comp 0 and NCF comp 1 carry -1 to match consistent facet normals.
                let sign = if family == Family::RaviartThomas
                    && ((td == 2 && comp == 0) || (td == 3 && comp == 1))
                {
                    -1.0
                } else {
                    1.0
                };
                let n_dir: [usize; 3] = std::array::from_fn(|d| {
                    if d >= td {
                        1
                    } else if (family == Family::N1curl) == (d == comp) {
                        p
                    } else {
                        p - 1
                    }
                });
                let comp_dofs = n_dir[0] * n_dir[1] * n_dir[2];
                num_dofs += comp_dofs;
                let base = weights.len();
                weights.resize(base + comp_dofs * m * td, 0.0);
                for lex in 0..comp_dofs {
                    let k0 = lex % n_dir[0];
                    let k1 = (lex / n_dir[0]) % n_dir[1];
                    let k2 = lex / (n_dir[0] * n_dir[1]);
                    let dst = &mut weights[base + lex * m * td..base + (lex + 1) * m * td];
                    for (q, &qw) in rule.weights.iter().enumerate() {
                        let mut val = sign * qw * p1d[0][k0 * m + q] * p1d[1][k1 * m + q];
                        if td == 3 {
                            val *= p1d[2][k2 * m + q];
                        }
                        dst[q * td + comp] = val;
                    }
                }
            }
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
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
pub(crate) fn entity_moments(
    cell: CellType,
    family: Family,
    degree: u32,
    d: usize,
    e: usize,
    generator: Option<Generator>,
) -> EntityMoments {
    assert!(
        matches!(family, Family::N1curl | Family::RaviartThomas)
            && hcurl_hdiv_max_degree(cell).is_some_and(|max_p| degree >= 1 && degree <= max_p),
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
    let verts = vertices(cell);
    let ev = sub_entities(cell, d)[e];
    let v0 = verts[ev[0]];

    if d == 1 {
        if family == Family::RaviartThomas && td == 3 {
            let _ = reorient(entity_ty, generator, &[]);
            return EntityMoments::empty();
        }
        let rule = gauss_rule(CellType::Interval, 2 * degree - 1);
        let m = rule.weights.len();
        let (reor_pts, _, det_jg) = reorient(CellType::Interval, generator, &rule.points);
        let points = map_sub_entity_points(cell, 1, e, &reor_pts);
        let t: Vec<f64> = (0..td).map(|c| verts[ev[1]][c] - v0[c]).collect();
        let dir: Vec<f64> = match family {
            Family::N1curl => t.iter().map(|&x| det_jg * x).collect(),
            // ADR-0080: 2D consistent facet normal (-t_y, t_x).
            Family::RaviartThomas => vec![-det_jg * t[1], det_jg * t[0]],
            Family::Lagrange => unreachable!(),
        };
        let psi = polyset::tabulate(CellType::Interval, degree - 1, &rule.points, 0);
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
            let rule = gauss_rule(entity_ty, 2 * degree - 1);
            let m = rule.weights.len();
            let (reor_pts, _, det_jg) = reorient(entity_ty, generator, &rule.points);
            let points = map_sub_entity_points(cell, 2, e, &reor_pts);
            // ADR-0080: 3D consistent facet normal (v1 - v0) x (v2 - v0).
            let dir = [
                det_jg * (t0[1] * t1[2] - t0[2] * t1[1]),
                det_jg * (t0[2] * t1[0] - t0[0] * t1[2]),
                det_jg * (t0[0] * t1[1] - t0[1] * t1[0]),
            ];
            let psi = polyset::tabulate(entity_ty, degree - 1, &rule.points, 0);
            let num_dofs = polyset::dim(entity_ty, degree - 1);
            let mut weights = Vec::with_capacity(num_dofs * m * 3);
            push_scalar_dir_rows(&mut weights, &psi, &rule.weights, &dir, m);
            EntityMoments {
                num_dofs,
                points,
                weights,
            }
        }
        Family::N1curl => {
            if degree == 1 {
                let _ = reorient(entity_ty, generator, &[]);
                return EntityMoments::empty();
            }
            let rule = gauss_rule(entity_ty, 2 * degree - 2);
            let m = rule.weights.len();
            let (reor_pts, jg, _) = reorient(entity_ty, generator, &rule.points);
            let points = map_sub_entity_points(cell, 2, e, &reor_pts);
            let b0: [f64; 3] = std::array::from_fn(|c| jg[0][0] * t0[c] + jg[1][0] * t1[c]);
            let b1: [f64; 3] = std::array::from_fn(|c| jg[0][1] * t0[c] + jg[1][1] * t1[c]);

            if entity_ty == CellType::Triangle {
                let psi = polyset::tabulate(CellType::Triangle, degree - 2, &rule.points, 0);
                let n_comp = polyset::dim(CellType::Triangle, degree - 2);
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
                let p = degree as usize;
                let p1d = tabulate_1d_axes(degree - 1, 2, &rule.points);
                let n_comp = p * (p - 1);
                let mut weights = Vec::with_capacity(2 * n_comp * m * 3);
                for (b_vec, (n0, n1)) in [(b0, (p, p - 1)), (b1, (p - 1, p))] {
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
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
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
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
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

/// Assembles the flat `(interpolation_points, interpolation_matrix)` (`[m][tdim]` and
/// `[dim][m][tdim]`) from per-entity functional blocks.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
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

/// Assembles the flat `[dim][m][tdim]` interpolation matrix on demand for lazy caching.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
pub(crate) fn assemble_interpolation_matrix(
    family: Family,
    cell: CellType,
    degree: u32,
    dim: usize,
) -> Vec<f64> {
    let blocks = all_entity_moments(family, cell, degree);
    assemble_interpolation_from_blocks(tdim(cell), dim, &blocks).1
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::CellType;
    use tetraloma_refcell::{num_sub_entities, sub_entities, sub_entity_types, tdim, vertices};

    use super::*;
    use crate::layout::{build_hcurl_hdiv_layout, hcurl_hdiv_max_degree};
    use crate::{ElementKey, Variant};

    const CELLS: [CellType; 4] = [
        CellType::Triangle,
        CellType::Quadrilateral,
        CellType::Tetrahedron,
        CellType::Hexahedron,
    ];

    #[test]
    fn moment_counts_shapes_and_assembly_match_layout_across_all_cells() {
        for family in [Family::N1curl, Family::RaviartThomas] {
            for cell in CELLS {
                let td = tdim(cell);
                let max_p = hcurl_hdiv_max_degree(cell).unwrap();
                for degree in [1, 2, 3, 5, max_p] {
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

                    if degree <= 5 {
                        let pts_only = collect_interpolation_points(&blocks);
                        let (pts, mat) =
                            assemble_interpolation_from_blocks(td, layout.dim, &blocks);
                        assert_eq!(pts, pts_only);
                        assert_eq!(
                            mat,
                            assemble_interpolation_matrix(family, cell, degree, layout.dim)
                        );
                        let m = pts.len() / td;
                        assert_eq!(mat.len(), layout.dim * m * td);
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
    fn reoriented_moments_stay_on_sub_entity_and_flip_orientations() {
        for family in [Family::N1curl, Family::RaviartThomas] {
            for cell in [CellType::Triangle, CellType::Quadrilateral] {
                let td = tdim(cell);
                let id = entity_moments(cell, family, 3, 1, 2, None);
                let rev = entity_moments(cell, family, 3, 1, 2, Some(Generator::Reversal));
                assert_eq!(id.num_dofs, rev.num_dofs);
                let m = id.points.len() / td;
                for q in 0..m {
                    for c in 0..td {
                        assert!(
                            (id.points[q * td + c] - rev.points[(m - 1 - q) * td + c]).abs()
                                < 1e-14
                        );
                    }
                }
                for (a, b) in id.weights[..m * td].iter().zip(&rev.weights[..m * td]) {
                    assert!((a + b).abs() < 1e-14);
                }
            }
        }

        for cell in [CellType::Tetrahedron, CellType::Hexahedron] {
            let verts = vertices(cell);
            for (f, (&fv, &fty)) in sub_entities(cell, 2)
                .iter()
                .zip(sub_entity_types(cell, 2))
                .enumerate()
            {
                let v0 = verts[fv[0]];
                let t0 = [
                    verts[fv[1]][0] - v0[0],
                    verts[fv[1]][1] - v0[1],
                    verts[fv[1]][2] - v0[2],
                ];
                let t1 = [
                    verts[fv[2]][0] - v0[0],
                    verts[fv[2]][1] - v0[1],
                    verts[fv[2]][2] - v0[2],
                ];
                let n = [
                    t0[1] * t1[2] - t0[2] * t1[1],
                    t0[2] * t1[0] - t0[0] * t1[2],
                    t0[0] * t1[1] - t0[1] * t1[0],
                ];
                for family in [Family::N1curl, Family::RaviartThomas] {
                    let id = entity_moments(cell, family, 3, 2, f, None);
                    for g in [Generator::Rotation, Generator::Reflection] {
                        let reor = entity_moments(cell, family, 3, 2, f, Some(g));
                        assert_eq!(reor.num_dofs, id.num_dofs);
                        for pt in reor.points.as_chunks::<3>().0 {
                            let d = (pt[0] - v0[0]) * n[0]
                                + (pt[1] - v0[1]) * n[1]
                                + (pt[2] - v0[2]) * n[2];
                            assert!(
                                d.abs() < 1e-14,
                                "{cell:?} {fty:?} f={f} {g:?}: off plane {d}"
                            );
                        }
                        if family == Family::RaviartThomas {
                            let m = reor.points.len() / 3;
                            let want_sign = if g == Generator::Rotation { 1.0 } else { -1.0 };
                            let s_id: [f64; 3] = std::array::from_fn(|c| {
                                (0..m).map(|q| id.weights[q * 3 + c]).sum()
                            });
                            let s_re: [f64; 3] = std::array::from_fn(|c| {
                                (0..m).map(|q| reor.weights[q * 3 + c]).sum()
                            });
                            for c in 0..3 {
                                assert!(
                                    (s_re[c] - want_sign * s_id[c]).abs() < 1e-13,
                                    "{cell:?} f={f} {g:?}: {s_re:?} vs {s_id:?}"
                                );
                            }
                        } else {
                            // N1curl face weights are purely tangential (orthogonal to face normal n).
                            for w in reor.weights.as_chunks::<3>().0 {
                                let dot = w[0] * n[0] + w[1] * n[1] + w[2] * n[2];
                                assert!(
                                    dot.abs() < 1e-14,
                                    "{cell:?} f={f} {g:?}: normal dot {dot}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
