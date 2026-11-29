//! Reference facet normals and facet-to-cell point maps (ADR-0012), for facet quadrature rules
//! and the facet normals of tetraloma-geometry.

use tetraloma_dims::CellType;

use crate::{RefCellError, sub_entities, tdim, vertices};

/// The centroid of the vertices `list` of `cell`.
fn centroid(cell: CellType, list: &[usize]) -> Vec<f64> {
    let verts = vertices(cell);
    let td = tdim(cell);
    let mut c = vec![0.0; td];
    for &v in list {
        for (ci, x) in c.iter_mut().zip(verts[v]) {
            *ci += x;
        }
    }
    c.iter().map(|x| x / list.len() as f64).collect()
}

/// The outward unit normal of every facet of `cell`, in facet order: `tdim(cell)` entries per
/// facet, in reference coordinates.
///
/// The facets are the sub-entities of dimension `tdim − 1`, numbered as in
/// [Reference cell definitions]; an interval's facets are its two vertices. The chapter
/// [Facet normals] shows how the physical normals follow from them.
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::reference_facet_normals;
///
/// // Facet 0 of the triangle is the edge (0, 1), on y = 0.
/// let n = reference_facet_normals(CellType::Triangle);
/// assert_eq!(n.len(), 3 * 2);
/// assert_eq!(&n[0..2], &[0.0, -1.0]);
/// ```
///
/// # Panics
///
/// If `cell` is the point cell, which has no facets.
///
/// [Reference cell definitions]: https://tetracl.github.io/tetraloma/elements/reference-cells.html
/// [Facet normals]: https://tetracl.github.io/tetraloma/concepts/geometric-factors.html#facet-normals
pub fn reference_facet_normals(cell: CellType) -> Vec<f64> {
    let td = tdim(cell);
    assert!(
        td >= 1,
        "reference_facet_normals: the point cell has no facets"
    );
    let verts = vertices(cell);
    let all: Vec<usize> = (0..verts.len()).collect();
    let middle = centroid(cell, &all);
    let mut out = Vec::new();
    for facet in sub_entities(cell, td - 1) {
        let v = |k: usize| verts[facet[k]];
        let diff =
            |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
        // A normal of the facet's affine hull, of either sign.
        let mut n = match td {
            1 => vec![1.0],
            2 => {
                let t = diff(v(1), v(0));
                vec![t[1], -t[0]]
            }
            _ => {
                let (a, b) = (diff(v(1), v(0)), diff(v(2), v(0)));
                vec![
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]
            }
        };
        let outward: f64 = n
            .iter()
            .zip(diff(&centroid(cell, facet), &middle))
            .map(|(a, b)| a * b)
            .sum();
        let len = n.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = if outward > 0.0 { 1.0 / len } else { -1.0 / len };
        n.iter_mut().for_each(|x| *x *= scale);
        out.extend(n);
    }
    out
}

// Design: Appendix A, A.5 (the affine facet rule).
/// Maps `points` on the reference cell of facet `facet` of `cell` into cell coordinates, with
/// the affine rule ξ = v₀ + Σₖ tₖ (vₖ − v₀) over the facet's vertex list v₀, v₁, ….
///
/// Facet quadrature rules use it to place a rule of the facet's cell type on each facet; see
/// [Facet rules].
///
/// `points` are flat with `tdim(cell) − 1` coordinates per point; the result has `tdim(cell)`
/// per point. For an interval, whose facets are points, `points` is empty and stands for the
/// facet's one point.
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::facet_points_to_cell;
///
/// // Facet 2 of the triangle is the edge (1, 2): t = 0.25 lies at (0.75, 0.25).
/// assert_eq!(facet_points_to_cell(CellType::Triangle, 2, &[0.25]), vec![0.75, 0.25]);
/// ```
///
/// # Panics
///
/// If `facet` is not a facet of `cell`, or `points.len()` is not a multiple of the facet's
/// dimension.
///
/// [Facet rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#facet-rules
pub fn facet_points_to_cell(cell: CellType, facet: usize, points: &[f64]) -> Vec<f64> {
    let td = tdim(cell);
    assert!(
        td >= 1,
        "facet_points_to_cell: the point cell has no facets"
    );
    sub_entity_points_to_cell(cell, td - 1, facet, points).unwrap_or_else(|err| match err {
        RefCellError::InvalidSubEntity { .. } => panic!(
            "facet_points_to_cell: {cell:?} has {} facets, not {}",
            sub_entities(cell, td - 1).len(),
            facet + 1
        ),
        RefCellError::PointsShape { tdim: 0, .. } => {
            panic!("facet_points_to_cell: a point facet takes no coordinates")
        }
        RefCellError::PointsShape { len, tdim } => {
            panic!("facet_points_to_cell: {len} coordinates are not points of dimension {tdim}")
        }
        other => panic!("facet_points_to_cell: {other}"),
    })
}

// Design: section 27 ("Quadrature rules and point sets"), Listing Q1; Appendix A.5; ADR-0081.
/// Maps `points` on reference sub-entity `(d, e)` of `cell` into reference coordinates of `cell`.
///
/// This generalises [`facet_points_to_cell`] to every sub-entity dimension `0 ≤ d ≤ tdim(cell)`:
///
/// - For `d == 0`, `points` must be empty and the coordinates of vertex `e` are returned.
/// - For `0 < d < tdim(cell)`, the affine map ξ = v₀ + Σₖ sₖ (vₖ₊₁ − v₀) runs over the
///   sub-entity's vertex list v₀, v₁, … (simplices in vertex order, quadrilateral faces in
///   tensor order), with sub-entity coordinates sₖ.
/// - For `d == tdim(cell)` (`e == 0`), the map is the identity and returns `points` unchanged.
///
/// `points` are flat with `d` coordinates per point; the result has `tdim(cell)` coordinates per
/// point. See [Facet rules].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::sub_entity_points_to_cell;
///
/// // Edge 5 of the tetrahedron is (2, 3), running from (0, 1, 0) to (0, 0, 1).
/// let pts = sub_entity_points_to_cell(CellType::Tetrahedron, 1, 5, &[0.25, 0.75])?;
/// assert_eq!(pts, [0.0, 0.75, 0.25, 0.0, 0.25, 0.75]);
/// # Ok::<(), tetraloma_refcell::RefCellError>(())
/// ```
///
/// # Errors
///
/// - [`RefCellError::InvalidSubEntity`] if `d > tdim(cell)` or `e` is out of range for `(cell, d)`.
/// - [`RefCellError::PointsShape`] (with `tdim: d`) if `d == 0` and `points` is non-empty, or
///   `d > 0` and `points.len()` is not a multiple of `d`.
///
/// [Facet rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#facet-rules
pub fn sub_entity_points_to_cell(
    cell: CellType,
    d: usize,
    e: usize,
    points: &[f64],
) -> Result<Vec<f64>, RefCellError> {
    let td = tdim(cell);
    let list = sub_entities(cell, d)
        .get(e)
        .ok_or(RefCellError::InvalidSubEntity {
            cell,
            dim: d,
            index: e,
        })?;
    let verts = vertices(cell);
    if d == 0 {
        if !points.is_empty() {
            return Err(RefCellError::PointsShape {
                len: points.len(),
                tdim: 0,
            });
        }
        return Ok(verts[list[0]].to_vec());
    }
    if !points.len().is_multiple_of(d) {
        return Err(RefCellError::PointsShape {
            len: points.len(),
            tdim: d,
        });
    }
    if d == td {
        return Ok(points.to_vec());
    }
    let v0 = verts[list[0]];
    // For 0 < d < td, every sub-entity is an interval, triangle or tensor-ordered quadrilateral,
    // so its reference axes are v_{list[k+1]} - v_{list[0]} for k = 0..d.
    let mut out = Vec::with_capacity(points.len() / d * td);
    for t in points.chunks_exact(d) {
        for i in 0..td {
            let x = v0[i]
                + (0..d)
                    .map(|k| t[k] * (verts[list[k + 1]][i] - v0[i]))
                    .sum::<f64>();
            out.push(x);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sub_entity_types;
    use CellType::*;

    const CELLS: [CellType; 7] = [
        Interval,
        Triangle,
        Quadrilateral,
        Tetrahedron,
        Hexahedron,
        Prism,
        Pyramid,
    ];

    #[test]
    fn normals_are_unit_and_outward() {
        for cell in CELLS {
            let td = tdim(cell);
            let normals = reference_facet_normals(cell);
            let facets = sub_entities(cell, td - 1);
            assert_eq!(normals.len(), facets.len() * td, "{cell:?}");
            let all: Vec<usize> = (0..vertices(cell).len()).collect();
            let middle = centroid(cell, &all);
            for (f, facet) in facets.iter().enumerate() {
                let n = &normals[f * td..(f + 1) * td];
                let len = n.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!((len - 1.0).abs() < 1e-15, "{cell:?} facet {f}: |n| = {len}");
                let c = centroid(cell, facet);
                let dot: f64 = n
                    .iter()
                    .zip(c.iter().zip(&middle))
                    .map(|(a, (x, m))| a * (x - m))
                    .sum();
                assert!(dot > 0.0, "{cell:?} facet {f} points inward");
                // Normal to every edge of the facet.
                for &v in facet.iter() {
                    let d: f64 = n
                        .iter()
                        .zip(vertices(cell)[v].iter().zip(vertices(cell)[facet[0]]))
                        .map(|(a, (x, y))| a * (x - y))
                        .sum();
                    assert!(
                        d.abs() < 1e-15,
                        "{cell:?} facet {f} is not normal to its vertices"
                    );
                }
            }
        }
    }

    #[test]
    fn known_normals() {
        let s = 1.0 / 3f64.sqrt();
        assert_eq!(reference_facet_normals(Interval), [-1.0, 1.0]);
        // Tetrahedron face 3 is (1, 2, 3), on x + y + z = 1.
        let n = reference_facet_normals(Tetrahedron);
        for (a, b) in n[9..12].iter().zip([s, s, s]) {
            assert!((a - b).abs() < 1e-15);
        }
        // Hexahedron face 0 is z = 0, face 5 is z = 1.
        let n = reference_facet_normals(Hexahedron);
        assert_eq!(&n[0..3], &[0.0, 0.0, -1.0]);
        assert_eq!(&n[15..18], &[0.0, 0.0, 1.0]);
    }

    #[test]
    fn mapped_points_lie_on_their_facet() {
        for cell in CELLS {
            let td = tdim(cell);
            let normals = reference_facet_normals(cell);
            for (f, (facet, ty)) in sub_entities(cell, td - 1)
                .iter()
                .zip(sub_entity_types(cell, td - 1))
                .enumerate()
            {
                // The facet's vertices map to the cell's vertices.
                let ref_verts: Vec<f64> = vertices(*ty).iter().flat_map(|v| v.to_vec()).collect();
                let mapped = if tdim(*ty) == 0 {
                    facet_points_to_cell(cell, f, &[])
                } else {
                    facet_points_to_cell(cell, f, &ref_verts)
                };
                let want: Vec<f64> = facet
                    .iter()
                    .flat_map(|&v| vertices(cell)[v].to_vec())
                    .collect();
                assert_eq!(mapped, want, "{cell:?} facet {f}: vertices");
                // Gauss points of the facet land on the facet's plane.
                if tdim(*ty) > 0 {
                    let rule = crate::gauss_rule(*ty, 3);
                    let pts = facet_points_to_cell(cell, f, &rule.points);
                    let n = &normals[f * td..(f + 1) * td];
                    let v0 = vertices(cell)[facet[0]];
                    for x in pts.chunks_exact(td) {
                        let d: f64 = n
                            .iter()
                            .zip(x.iter().zip(v0))
                            .map(|(a, (p, q))| a * (p - q))
                            .sum();
                        assert!(d.abs() < 1e-14, "{cell:?} facet {f}: point off the facet");
                    }
                }
            }
        }
    }

    #[test]
    fn sub_entity_points_to_cell_all_dims_and_errors() {
        // Point cell: (0, 0) with empty points -> empty coordinates; invalid dim/index/shape fail.
        assert_eq!(sub_entity_points_to_cell(Point, 0, 0, &[]), Ok(vec![]));
        assert_eq!(
            sub_entity_points_to_cell(Point, 0, 0, &[0.0]),
            Err(RefCellError::PointsShape { len: 1, tdim: 0 })
        );
        assert_eq!(
            sub_entity_points_to_cell(Point, 0, 1, &[]),
            Err(RefCellError::InvalidSubEntity {
                cell: Point,
                dim: 0,
                index: 1,
            })
        );
        assert_eq!(
            sub_entity_points_to_cell(Point, 1, 0, &[]),
            Err(RefCellError::InvalidSubEntity {
                cell: Point,
                dim: 1,
                index: 0,
            })
        );

        for cell in CELLS {
            let td = tdim(cell);
            let verts = vertices(cell);
            // d == 0: each vertex returns its coordinates; non-empty points fail.
            for (v, &coord) in verts.iter().enumerate() {
                assert_eq!(
                    sub_entity_points_to_cell(cell, 0, v, &[]),
                    Ok(coord.to_vec())
                );
            }
            assert_eq!(
                sub_entity_points_to_cell(cell, 0, 0, &[0.25]),
                Err(RefCellError::PointsShape { len: 1, tdim: 0 })
            );

            // 0 < d <= td: sub-entity vertices map to cell vertices, and empty points map to empty.
            for d in 1..=td {
                assert_eq!(sub_entity_points_to_cell(cell, d, 0, &[]), Ok(vec![]));
                for (e, (se, &sty)) in sub_entities(cell, d)
                    .iter()
                    .zip(sub_entity_types(cell, d))
                    .enumerate()
                {
                    let ref_verts: Vec<f64> =
                        vertices(sty).iter().flat_map(|v| v.to_vec()).collect();
                    let want: Vec<f64> = se.iter().flat_map(|&v| verts[v].to_vec()).collect();
                    assert_eq!(
                        sub_entity_points_to_cell(cell, d, e, &ref_verts),
                        Ok(want),
                        "{cell:?} ({d}, {e})"
                    );
                }
                // Out-of-range sub-entity index.
                let n = sub_entities(cell, d).len();
                assert_eq!(
                    sub_entity_points_to_cell(cell, d, n, &[]),
                    Err(RefCellError::InvalidSubEntity {
                        cell,
                        dim: d,
                        index: n,
                    })
                );
            }

            // d == td is the exact identity (crucially on Hexahedron and Pyramid where
            // list[3] is (1, 1, 0), not (0, 0, 1)).
            let sample: Vec<f64> = (0..2 * td).map(|k| 0.11 + 0.07 * k as f64).collect();
            assert_eq!(
                sub_entity_points_to_cell(cell, td, 0, &sample),
                Ok(sample.clone()),
                "{cell:?} d == tdim identity"
            );
            if td >= 2 {
                assert_eq!(
                    sub_entity_points_to_cell(cell, td, 0, &sample[..td + 1]),
                    Err(RefCellError::PointsShape {
                        len: td + 1,
                        tdim: td,
                    })
                );
            }

            // d > td fails with InvalidSubEntity.
            assert_eq!(
                sub_entity_points_to_cell(cell, td + 1, 0, &[]),
                Err(RefCellError::InvalidSubEntity {
                    cell,
                    dim: td + 1,
                    index: 0,
                })
            );

            // d == td - 1 matches facet_points_to_cell.
            for (f, &fty) in sub_entity_types(cell, td - 1).iter().enumerate() {
                let pts: &[f64] = match tdim(fty) {
                    0 => &[],
                    1 => &[0.0, 0.25, 0.7, 1.0],
                    2 => &[0.1, 0.2, 0.4, 0.3],
                    _ => unreachable!(),
                };
                assert_eq!(
                    sub_entity_points_to_cell(cell, td - 1, f, pts),
                    Ok(facet_points_to_cell(cell, f, pts)),
                    "{cell:?} facet {f}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "the point cell has no facets")]
    fn facet_points_to_cell_rejects_point() {
        let _ = facet_points_to_cell(Point, 0, &[]);
    }

    #[test]
    #[should_panic(expected = "a point facet takes no coordinates")]
    fn facet_points_to_cell_rejects_interval_coords() {
        let _ = facet_points_to_cell(Interval, 0, &[0.5]);
    }
}
