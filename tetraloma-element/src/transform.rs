// Design: section 26 ("Finite elements", "DOF transformations"), Listing E1; Appendix A.6;
// ADR-0071.
//! Numerical computation and classification of sub-entity base DOF transformations.

use tetraloma_dims::CellType;
use tetraloma_refcell::{
    lagrange_entity_nodes, lagrange_points, reorient_sub_entity_points, sub_entity_points_to_cell,
    sub_entity_types, tdim,
};

use crate::moments::entity_moments;
use crate::{
    BaseTransformation, ElementError, ElementKey, ElementTabulation, Family, Generator,
    TransformationKind, Variant,
};

/// Tolerance for recognising a numerically computed base transformation matrix as a signed
/// permutation (one entry per row and column within `SIGNED_PERM_TOL` of `±1`, all others
/// within `SIGNED_PERM_TOL` of `0`).
///
/// Tight enough to reject any genuinely dense transformation block, while staying well above
/// rounding error across all supported elements with sub-entity DOFs (`Lagrange` up to degree 20
/// on quadrilaterals and hexahedra, degree 15 on triangles, tetrahedra and prisms, and degree 8 on
/// pyramids; `N1curl` and `RaviartThomas` up to degree 15 on triangles and tetrahedra and
/// degree 20 on quadrilaterals and hexahedra).
const SIGNED_PERM_TOL: f64 = 1e-9;

/// All five `(sub-entity type, generator)` pairs defined by Appendix A.6.
const ENTITY_GENERATORS: [(CellType, Generator); 5] = [
    (CellType::Interval, Generator::Reversal),
    (CellType::Triangle, Generator::Rotation),
    (CellType::Triangle, Generator::Reflection),
    (CellType::Quadrilateral, Generator::Rotation),
    (CellType::Quadrilateral, Generator::Reflection),
];

/// Maps a valid `(sub-entity type, generator)` pair to its slot in `BaseTransformations::tables`.
fn slot(entity: CellType, generator: Generator) -> Option<usize> {
    match (entity, generator) {
        (CellType::Interval, Generator::Reversal) => Some(0),
        (CellType::Triangle, Generator::Rotation) => Some(1),
        (CellType::Triangle, Generator::Reflection) => Some(2),
        (CellType::Quadrilateral, Generator::Rotation) => Some(3),
        (CellType::Quadrilateral, Generator::Reflection) => Some(4),
        _ => None,
    }
}

/// Stored base transformations and classification of one element.
pub(crate) struct BaseTransformations {
    pub(crate) kind: TransformationKind,
    tables: [Option<BaseTransformation>; 5],
}

impl BaseTransformations {
    pub(crate) fn get(
        &self,
        entity: CellType,
        generator: Generator,
    ) -> Option<&BaseTransformation> {
        slot(entity, generator).and_then(|idx| self.tables[idx].as_ref())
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

/// Classifies a row-major `n × n` matrix as a `SignedPermutation` if every row and column has
/// one entry within `SIGNED_PERM_TOL` of `±1` and all other entries within `SIGNED_PERM_TOL` of
/// `0`, or as `Dense` otherwise. Non-finite entries (including `NaN`) are classified as `Dense`.
fn classify_matrix(matrix: Vec<f64>, n: usize) -> BaseTransformation {
    debug_assert_eq!(matrix.len(), n * n);
    let mut perm = Vec::with_capacity(n);
    let mut negate = Vec::with_capacity(n);
    let mut seen = vec![false; n];

    for row in matrix.chunks_exact(n) {
        let mut best_col = 0;
        let mut best_val = 0.0_f64;
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return BaseTransformation::Dense { n, matrix };
            }
            if v.abs() > best_val.abs() {
                best_col = j;
                best_val = v;
            }
        }
        if (best_val.abs() - 1.0).abs() > SIGNED_PERM_TOL || seen[best_col] {
            return BaseTransformation::Dense { n, matrix };
        }
        for (j, &v) in row.iter().enumerate() {
            if j != best_col && v.abs() > SIGNED_PERM_TOL {
                return BaseTransformation::Dense { n, matrix };
            }
        }
        seen[best_col] = true;
        perm.push(u32::try_from(best_col).expect("sub-entity DOF index fits in u32"));
        negate.push(best_val < 0.0);
    }

    BaseTransformation::SignedPermutation { perm, negate }
}

/// Classifies the element's overall `TransformationKind` from its stored base transformations.
fn classify_kind(tables: &[Option<BaseTransformation>; 5]) -> TransformationKind {
    let mut any_nontrivial = false;
    for bt in tables.iter().flatten() {
        match bt {
            BaseTransformation::Dense { .. } => return TransformationKind::Dense,
            BaseTransformation::SignedPermutation { perm, negate } => {
                any_nontrivial |= perm.iter().enumerate().any(|(i, &p)| p as usize != i)
                    || negate.iter().any(|&neg| neg);
            }
        }
    }
    if any_nontrivial {
        TransformationKind::SignedPermutation
    } else {
        TransformationKind::Identity
    }
}

/// Reference data for one representative sub-entity of a cell.
struct SubEntityRef<'a> {
    entity: CellType,
    index: usize,
    dofs: &'a [usize],
    points: &'a [f64],
}

/// Numerically computes the `n × n` base transformation matrix on one sub-entity of a nodal
/// Lagrange element by evaluating the basis at the reoriented interior nodes of that sub-entity.
fn compute_nodal_matrix<F>(
    cell: CellType,
    dim: usize,
    tabulate_values: &F,
    sub: SubEntityRef<'_>,
    generator: Generator,
) -> Result<Vec<f64>, ElementError>
where
    F: Fn(&[f64]) -> Result<ElementTabulation, ElementError>,
{
    let ed = tdim(sub.entity);
    let n = sub.dofs.len();
    let reoriented = apply_generator(sub.entity, generator, sub.points);
    let cell_pts = sub_entity_points_to_cell(cell, ed, sub.index, &reoriented)?;
    let tab = tabulate_values(&cell_pts)?;
    let mut matrix = Vec::with_capacity(n * n);
    for i in 0..n {
        let row = &tab.values[i * dim..(i + 1) * dim];
        for &dof in sub.dofs {
            matrix.push(row[dof]);
        }
    }
    Ok(matrix)
}

/// Shared representative-entity driver for computing, classifying, validating and storing all
/// sub-entity base transformations of an element.
fn build_transformations<M, V>(
    key: ElementKey,
    entity_dofs: &[Vec<Vec<usize>>],
    mut build_matrix: M,
    mut validate: V,
) -> Result<BaseTransformations, ElementError>
where
    M: FnMut(CellType, usize, &[usize], Generator) -> Result<Vec<f64>, ElementError>,
    V: FnMut(CellType, Generator, &BaseTransformation),
{
    let mut tables: [Option<BaseTransformation>; 5] = [None, None, None, None, None];
    let td = tdim(key.cell);

    for (entity, generator) in ENTITY_GENERATORS {
        let ed = tdim(entity);
        if ed >= td {
            continue;
        }
        let Some(e) = sub_entity_types(key.cell, ed)
            .iter()
            .position(|&ty| ty == entity)
        else {
            continue;
        };
        let dofs = &entity_dofs[ed][e];
        if dofs.is_empty() {
            continue;
        }
        let matrix = build_matrix(entity, e, dofs, generator)?;
        let bt = classify_matrix(matrix, dofs.len());
        validate(entity, generator, &bt);
        let idx = slot(entity, generator).expect("ENTITY_GENERATORS entry has a slot");
        tables[idx] = Some(bt);
    }

    let kind = classify_kind(&tables);
    Ok(BaseTransformations { kind, tables })
}

/// Computes and classifies all base transformations of a validated Lagrange element.
pub(crate) fn build_lagrange_transformations<F>(
    key: ElementKey,
    dim: usize,
    entity_dofs: &[Vec<Vec<usize>>],
    tabulate_values: F,
) -> Result<BaseTransformations, ElementError>
where
    F: Fn(&[f64]) -> Result<ElementTabulation, ElementError>,
{
    debug_assert_eq!(key.family, Family::Lagrange);
    let Variant::Nodal(family) = key.variant else {
        return Ok(BaseTransformations {
            kind: TransformationKind::Identity,
            tables: [None, None, None, None, None],
        });
    };
    if key.degree == 0 {
        return Ok(BaseTransformations {
            kind: TransformationKind::Identity,
            tables: [None, None, None, None, None],
        });
    }

    let mut cached_entity: Option<(CellType, Vec<f64>)> = None;
    build_transformations(
        key,
        entity_dofs,
        |entity, e, dofs, generator| {
            let ed = tdim(entity);
            let entity_pts = match &cached_entity {
                Some((c, pts)) if *c == entity => pts.as_slice(),
                _ => {
                    let all_pts = lagrange_points(entity, key.degree, family)?;
                    let interior = lagrange_entity_nodes(entity, key.degree, ed, 0);
                    let slice = all_pts[interior.start * ed..interior.end * ed].to_vec();
                    debug_assert_eq!(slice.len(), dofs.len() * ed);
                    cached_entity = Some((entity, slice));
                    cached_entity.as_ref().unwrap().1.as_slice()
                }
            };
            let sub = SubEntityRef {
                entity,
                index: e,
                dofs,
                points: entity_pts,
            };
            compute_nodal_matrix(key.cell, dim, &tabulate_values, sub, generator)
        },
        |entity, generator, bt| {
            assert!(
                matches!(
                    bt,
                    BaseTransformation::SignedPermutation { negate, .. }
                        if negate.iter().all(|&b| !b)
                ),
                "Lagrange base transformation for {key:?} ({entity:?}, {generator:?}) was not a pure permutation"
            );
        },
    )
}

/// Numerically computes the `n × n` base transformation matrix on one sub-entity of an `N1curl`
/// or `RaviartThomas` element by evaluating the reoriented moment functionals
/// (`moments::entity_moments`) on the sub-entity's DOF basis functions only.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
fn compute_moment_matrix<F>(
    key: ElementKey,
    ed: usize,
    e: usize,
    dofs: &[usize],
    generator: Generator,
    tabulate_dofs: &F,
) -> Result<Vec<f64>, ElementError>
where
    F: Fn(&[usize], &[f64]) -> Result<Vec<f64>, ElementError>,
{
    let td = tdim(key.cell);
    let blk = entity_moments(key.cell, key.family, key.degree, ed, e, Some(generator));
    let n = dofs.len();
    assert_eq!(
        blk.num_dofs, n,
        "compute_moment_matrix: moment block for {key:?} ({ed}, {e}) has {} DOFs, expected {n}",
        blk.num_dofs
    );
    let m_e = blk.points.len() / td;
    let tab = tabulate_dofs(dofs, &blk.points)?;
    debug_assert_eq!(tab.len(), m_e * n * td);

    let mut matrix = vec![0.0; n * n];
    let mut b_qc = vec![0.0; n];
    for q in 0..m_e {
        let tab_q = &tab[q * n * td..(q + 1) * n * td];
        for c in 0..td {
            let mut any_nz = false;
            for (dst, b_j) in b_qc.iter_mut().zip(tab_q.chunks_exact(td)) {
                let v = b_j[c];
                *dst = v;
                any_nz |= v != 0.0;
            }
            if !any_nz {
                continue;
            }
            for (r, out_row) in matrix.chunks_exact_mut(n).enumerate() {
                let w_c = blk.weights[(r * m_e + q) * td + c];
                if w_c != 0.0 {
                    for (dst, &b) in out_row.iter_mut().zip(&b_qc) {
                        *dst += w_c * b;
                    }
                }
            }
        }
    }
    Ok(matrix)
}

/// Computes and classifies all base transformations of a validated `N1curl` or `RaviartThomas`
/// element.
#[cfg_attr(not(test), expect(dead_code))] // wired in M12.T7
pub(crate) fn build_hcurl_hdiv_transformations<F>(
    key: ElementKey,
    entity_dofs: &[Vec<Vec<usize>>],
    tabulate_dofs: F,
) -> Result<BaseTransformations, ElementError>
where
    F: Fn(&[usize], &[f64]) -> Result<Vec<f64>, ElementError>,
{
    assert!(
        matches!(key.family, Family::N1curl | Family::RaviartThomas)
            && key.variant == Variant::Legendre,
        "build_hcurl_hdiv_transformations: unsupported key {key:?}"
    );
    build_transformations(
        key,
        entity_dofs,
        |entity, e, dofs, generator| {
            compute_moment_matrix(key, tdim(entity), e, dofs, generator, &tabulate_dofs)
        },
        |entity, generator, bt| {
            if entity != CellType::Triangle || key.degree == 1 {
                assert!(
                    matches!(bt, BaseTransformation::SignedPermutation { .. }),
                    "vector base transformation for {key:?} ({entity:?}, {generator:?}) was not a signed permutation"
                );
            }
        },
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use tetraloma_dims::CellType;
    use tetraloma_refcell::{
        NodeFamily, lagrange_entity_nodes, lagrange_points, sub_entity_types, tdim,
    };

    use super::*;
    use crate::{Element, ElementKey, Family, Variant};

    fn lagrange(cell: CellType, degree: u32, variant: Variant) -> ElementKey {
        ElementKey {
            family: Family::Lagrange,
            cell,
            degree,
            variant,
        }
    }

    #[test]
    fn classify_matrix_and_kind_cover_all_variants_and_nan() {
        let id = classify_matrix(vec![1.0, 0.0, 0.0, 1.0], 2);
        assert_eq!(
            id,
            BaseTransformation::SignedPermutation {
                perm: vec![0, 1],
                negate: vec![false, false],
            }
        );
        assert_eq!(
            classify_kind(&[Some(id.clone()), None, None, None, None]),
            TransformationKind::Identity
        );

        let neg1 = classify_matrix(vec![-1.0 + 1e-12], 1);
        assert_eq!(
            neg1,
            BaseTransformation::SignedPermutation {
                perm: vec![0],
                negate: vec![true],
            }
        );
        assert_eq!(
            classify_kind(&[Some(neg1), None, None, None, None]),
            TransformationKind::SignedPermutation
        );

        let sp = classify_matrix(vec![1e-11, -1.0 + 1e-11, 1.0 - 1e-11, -1e-11], 2);
        assert_eq!(
            sp,
            BaseTransformation::SignedPermutation {
                perm: vec![1, 0],
                negate: vec![true, false],
            }
        );
        assert_eq!(
            classify_kind(&[Some(id), Some(sp.clone()), None, None, None]),
            TransformationKind::SignedPermutation
        );

        let s = 3.0_f64.sqrt() * 0.5;
        let rot = vec![-0.5, -s, s, -0.5];
        let dense = classify_matrix(rot.clone(), 2);
        assert_eq!(dense, BaseTransformation::Dense { n: 2, matrix: rot });
        assert_eq!(
            classify_kind(&[Some(sp), Some(dense), None, None, None]),
            TransformationKind::Dense
        );

        // Threshold boundary: just below SIGNED_PERM_TOL classifies as SignedPermutation;
        // just above (on diagonal or off-diagonal) classifies as Dense.
        let eps_ok = 0.5 * SIGNED_PERM_TOL;
        let eps_bad = 2.0 * SIGNED_PERM_TOL;
        assert_eq!(
            classify_matrix(vec![eps_ok, -1.0 + eps_ok, 1.0 - eps_ok, -eps_ok], 2),
            BaseTransformation::SignedPermutation {
                perm: vec![1, 0],
                negate: vec![true, false],
            }
        );
        for bad in [
            vec![0.0, -1.0 + eps_bad, 1.0, 0.0],
            vec![eps_bad, -1.0, 1.0, 0.0],
            vec![1.0, 0.0, 1.0, 0.0],
            vec![1.0, f64::NAN, 0.0, 1.0],
            vec![f64::NAN, 0.0, 0.0, 1.0],
        ] {
            assert!(matches!(
                classify_matrix(bad, 2),
                BaseTransformation::Dense { n: 2, .. }
            ));
        }
    }

    #[test]
    fn inapplicable_pairs_return_none_and_generators_obey_group_relations() {
        let tet4 = Element::get(lagrange(
            CellType::Tetrahedron,
            4,
            Variant::Nodal(NodeFamily::Gll),
        ))
        .unwrap();
        for (entity, generator) in [
            (CellType::Point, Generator::Reversal),
            (CellType::Interval, Generator::Rotation),
            (CellType::Interval, Generator::Reflection),
            (CellType::Triangle, Generator::Reversal),
            (CellType::Quadrilateral, Generator::Reversal),
            (CellType::Quadrilateral, Generator::Rotation),
            (CellType::Quadrilateral, Generator::Reflection),
            (CellType::Tetrahedron, Generator::Rotation),
        ] {
            assert!(tet4.base_transformation(entity, generator).is_none());
        }

        let pow = |perm: &[u32], k: usize| -> Vec<u32> {
            let mut cur: Vec<u32> = (0..perm.len() as u32).collect();
            for _ in 0..k {
                cur = perm.iter().map(|&i| cur[i as usize]).collect();
            }
            cur
        };

        for (cell, family, degree) in [
            (CellType::Triangle, NodeFamily::Equispaced, 15),
            (CellType::Triangle, NodeFamily::Gll, 15),
            (CellType::Quadrilateral, NodeFamily::Equispaced, 20),
            (CellType::Quadrilateral, NodeFamily::Gll, 20),
            (CellType::Tetrahedron, NodeFamily::Equispaced, 15),
            (CellType::Tetrahedron, NodeFamily::Gll, 15),
            (CellType::Hexahedron, NodeFamily::Equispaced, 20),
            (CellType::Hexahedron, NodeFamily::Gll, 20),
            (CellType::Prism, NodeFamily::Equispaced, 15),
            (CellType::Prism, NodeFamily::Gll, 15),
            (CellType::Pyramid, NodeFamily::Equispaced, 8),
        ] {
            let el = Element::get(lagrange(cell, degree, Variant::Nodal(family))).unwrap();
            let td = tdim(cell);
            let Some(BaseTransformation::SignedPermutation { perm: rev, .. }) =
                el.base_transformation(CellType::Interval, Generator::Reversal)
            else {
                panic!("{cell:?} p={degree}: expected SignedPermutation for edge reversal");
            };
            assert_eq!(pow(rev, 2), (0..(degree - 1)).collect::<Vec<_>>());

            if td == 3 {
                for (face_ty, order) in [(CellType::Triangle, 3), (CellType::Quadrilateral, 4)] {
                    if let (
                        Some(BaseTransformation::SignedPermutation { perm: r, .. }),
                        Some(BaseTransformation::SignedPermutation { perm: s, .. }),
                    ) = (
                        el.base_transformation(face_ty, Generator::Rotation),
                        el.base_transformation(face_ty, Generator::Reflection),
                    ) {
                        let id_f: Vec<u32> = (0..r.len() as u32).collect();
                        let rs: Vec<u32> = r.iter().map(|&i| s[i as usize]).collect();
                        assert_eq!(pow(r, order), id_f, "{cell:?} {face_ty:?} R^{order}");
                        assert_eq!(pow(s, 2), id_f, "{cell:?} {face_ty:?} S^2");
                        assert_eq!(pow(&rs, 2), id_f, "{cell:?} {face_ty:?} (RS)^2");
                    }
                }
            }

            // Every sub-entity of the same type produces the exact same base transformation.
            for (entity, generator) in ENTITY_GENERATORS {
                let ed = tdim(entity);
                let Some(want) = el.base_transformation(entity, generator) else {
                    continue;
                };
                let all_pts = lagrange_points(entity, degree, family).unwrap();
                let interior = lagrange_entity_nodes(entity, degree, ed, 0);
                let epts = &all_pts[interior.start * ed..interior.end * ed];
                for (e, &ty) in sub_entity_types(cell, ed).iter().enumerate() {
                    if ty != entity {
                        continue;
                    }
                    let dofs = el.entity_dofs(ed, e);
                    let sub = SubEntityRef {
                        entity,
                        index: e,
                        dofs,
                        points: epts,
                    };
                    let mat = compute_nodal_matrix(
                        cell,
                        el.dim(),
                        &|pts| el.tabulate(pts, 0),
                        sub,
                        generator,
                    )
                    .unwrap();
                    assert_eq!(&classify_matrix(mat, dofs.len()), want);
                }
            }
        }
    }

    fn hcurl_hdiv_key(family: Family, cell: CellType, degree: u32) -> ElementKey {
        ElementKey {
            family,
            cell,
            degree,
            variant: Variant::Legendre,
        }
    }

    fn bt_to_matrix(bt: &BaseTransformation) -> (usize, Vec<f64>) {
        match bt {
            BaseTransformation::SignedPermutation { perm, negate } => {
                let n = perm.len();
                let mut m = vec![0.0; n * n];
                for i in 0..n {
                    m[i * n + perm[i] as usize] = if negate[i] { -1.0 } else { 1.0 };
                }
                (n, m)
            }
            BaseTransformation::Dense { n, matrix } => (*n, matrix.clone()),
        }
    }

    fn mat_mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                let aik = a[i * n + k];
                if aik != 0.0 {
                    for j in 0..n {
                        out[i * n + j] += aik * b[k * n + j];
                    }
                }
            }
        }
        out
    }

    fn mat_pow(a: &[f64], n: usize, k: usize) -> Vec<f64> {
        (0..k).fold(crate::ciarlet::identity(n), |cur, _| mat_mul(&cur, a, n))
    }

    fn assert_mat_near(label: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{label} [{idx}]: {g} vs {w} ({:e})",
                (g - w).abs()
            );
        }
    }

    enum VecBasis {
        Simplex(Vec<f64>),
        Tensor(crate::TensorFactors),
    }

    struct VectorFixture {
        key: ElementKey,
        dim: usize,
        entity_dofs: Vec<Vec<Vec<usize>>>,
        transforms: BaseTransformations,
        basis: VecBasis,
    }

    impl VectorFixture {
        fn build(key: ElementKey) -> Self {
            let layout = crate::layout::build_hcurl_hdiv_layout(key);
            let basis = if crate::tensor::is_tensor_cell(key.cell) {
                VecBasis::Tensor(crate::tensor::build_hcurl_hdiv_tensor_factors(
                    key, layout.dim,
                ))
            } else {
                VecBasis::Simplex(
                    crate::simplex::build_simplex_hcurl_hdiv(key, layout.dim)
                        .unwrap()
                        .coefficients,
                )
            };
            let tab = |dofs: &[usize], pts: &[f64]| match &basis {
                VecBasis::Tensor(tf) => {
                    crate::tensor::tabulate_dofs_tensor(key.cell, layout.dim, tf, dofs, pts)
                }
                VecBasis::Simplex(c) => crate::ciarlet::tabulate_dofs_from_coefficients(
                    key.cell,
                    key.degree,
                    layout.dim,
                    tdim(key.cell),
                    c,
                    dofs,
                    pts,
                ),
            };
            let transforms =
                build_hcurl_hdiv_transformations(key, &layout.entity_dofs, tab).unwrap();
            Self {
                key,
                dim: layout.dim,
                entity_dofs: layout.entity_dofs,
                transforms,
                basis,
            }
        }

        fn tabulate_dofs(&self, dofs: &[usize], pts: &[f64]) -> Result<Vec<f64>, ElementError> {
            match &self.basis {
                VecBasis::Tensor(tf) => {
                    crate::tensor::tabulate_dofs_tensor(self.key.cell, self.dim, tf, dofs, pts)
                }
                VecBasis::Simplex(c) => crate::ciarlet::tabulate_dofs_from_coefficients(
                    self.key.cell,
                    self.key.degree,
                    self.dim,
                    tdim(self.key.cell),
                    c,
                    dofs,
                    pts,
                ),
            }
        }
    }

    fn check_hcurl_hdiv_fixture(fx: &VectorFixture) {
        const TOL: f64 = 1e-12;
        let key = fx.key;
        let (family, cell, degree) = (key.family, key.cell, key.degree);
        let td = tdim(cell);
        let want_kind = if cell == CellType::Tetrahedron && degree >= 2 {
            TransformationKind::Dense
        } else {
            TransformationKind::SignedPermutation
        };
        assert_eq!(fx.transforms.kind, want_kind, "{key:?}");

        for (entity, generator) in [
            (CellType::Point, Generator::Reversal),
            (CellType::Interval, Generator::Rotation),
            (CellType::Interval, Generator::Reflection),
            (CellType::Triangle, Generator::Reversal),
            (CellType::Quadrilateral, Generator::Reversal),
            (cell, Generator::Rotation),
        ] {
            assert!(fx.transforms.get(entity, generator).is_none(), "{key:?}");
        }

        // Edge reversal: SignedPermutation and Rev^2 = I when edges carry DOFs.
        let edge_bt = fx.transforms.get(CellType::Interval, Generator::Reversal);
        if family == Family::N1curl || td == 2 {
            let bt = edge_bt.expect("edge DOFs have Reversal transform");
            assert!(matches!(bt, BaseTransformation::SignedPermutation { .. }));
            let (n, rev) = bt_to_matrix(bt);
            assert_mat_near(
                &format!("{key:?} Rev^2"),
                &mat_pow(&rev, n, 2),
                &crate::ciarlet::identity(n),
                TOL,
            );
        } else {
            assert!(edge_bt.is_none(), "{key:?}: 3D RT has no edge DOFs");
        }

        // 3D faces: dihedral/symmetric group relations R^k = I, S^2 = I, (RS)^2 = I.
        if td == 3 {
            let (face_ty, order) = if cell == CellType::Tetrahedron {
                (CellType::Triangle, 3)
            } else {
                (CellType::Quadrilateral, 4)
            };
            let pair = (
                fx.transforms.get(face_ty, Generator::Rotation),
                fx.transforms.get(face_ty, Generator::Reflection),
            );
            if family == Family::RaviartThomas || degree >= 2 {
                let (bt_r, bt_s) = (pair.0.unwrap(), pair.1.unwrap());
                if face_ty == CellType::Quadrilateral || degree == 1 {
                    assert!(matches!(bt_r, BaseTransformation::SignedPermutation { .. }));
                    assert!(matches!(bt_s, BaseTransformation::SignedPermutation { .. }));
                } else {
                    assert!(matches!(bt_r, BaseTransformation::Dense { .. }));
                }
                let ((n, r), (ns, s)) = (bt_to_matrix(bt_r), bt_to_matrix(bt_s));
                assert_eq!(n, ns);
                let id = crate::ciarlet::identity(n);
                let rs = mat_mul(&r, &s, n);
                assert_mat_near(
                    &format!("{key:?} R^{order}"),
                    &mat_pow(&r, n, order),
                    &id,
                    TOL,
                );
                assert_mat_near(&format!("{key:?} S^2"), &mat_pow(&s, n, 2), &id, TOL);
                assert_mat_near(&format!("{key:?} (RS)^2"), &mat_pow(&rs, n, 2), &id, TOL);
            } else {
                assert!(pair.0.is_none() && pair.1.is_none());
            }
        }

        // Invariance across every sub-entity of the same type on the cell (for SignedPermutation
        // the representative entity also checks raw vs classified to 1e-12; for Dense the
        // non-representative entities verify invariance across all faces).
        for (entity, generator) in ENTITY_GENERATORS {
            let Some(want_bt) = fx.transforms.get(entity, generator) else {
                continue;
            };
            let ed = tdim(entity);
            let (_, want_mat) = bt_to_matrix(want_bt);
            for (e, &ty) in sub_entity_types(cell, ed).iter().enumerate() {
                if ty != entity {
                    continue;
                }
                let got = compute_moment_matrix(
                    key,
                    ed,
                    e,
                    &fx.entity_dofs[ed][e],
                    generator,
                    &|d, p| fx.tabulate_dofs(d, p),
                )
                .unwrap();
                assert_mat_near(
                    &format!("{key:?} ({entity:?} e={e}, {generator:?})"),
                    &got,
                    &want_mat,
                    TOL,
                );
            }
        }
    }

    /// Verifies classification, group relations and sub-entity invariance for a pre-built simplex
    /// vector element (reused by `simplex::tests` at `p = 12, 15` to avoid repeating LU solves).
    pub(crate) fn verify_simplex_transforms(
        key: ElementKey,
        dim: usize,
        entity_dofs: &[Vec<Vec<usize>>],
        coeffs: &[f64],
    ) {
        let td = tdim(key.cell);
        let transforms = build_hcurl_hdiv_transformations(key, entity_dofs, |dofs, pts| {
            crate::ciarlet::tabulate_dofs_from_coefficients(
                key.cell, key.degree, dim, td, coeffs, dofs, pts,
            )
        })
        .unwrap();
        let fx = VectorFixture {
            key,
            dim,
            entity_dofs: entity_dofs.to_vec(),
            transforms,
            basis: VecBasis::Simplex(coeffs.to_vec()),
        };
        check_hcurl_hdiv_fixture(&fx);
    }

    #[test]
    fn hcurl_hdiv_classification_group_relations_and_entity_invariance() {
        // High/maximum degrees: p = 15 on Tri, p = 20 on Quad/Hex (including NCE_20's 760-column
        // face path); Tet p = 12 and p = 15 are verified via `verify_simplex_transforms` inside
        // `simplex::tests::simplex_high_degree_validation_p12_and_p15_without_flat_matrix`.
        let cases: &[(CellType, &[u32])] = &[
            (CellType::Triangle, &[1, 2, 3, 4, 15]),
            (CellType::Quadrilateral, &[1, 2, 3, 4, 20]),
            (CellType::Tetrahedron, &[1, 2, 3, 4, 10]),
            (CellType::Hexahedron, &[1, 2, 3, 4, 20]),
        ];

        for family in [Family::N1curl, Family::RaviartThomas] {
            for &(cell, degrees) in cases {
                for &degree in degrees {
                    check_hcurl_hdiv_fixture(&VectorFixture::build(hcurl_hdiv_key(
                        family, cell, degree,
                    )));
                }
            }
        }
    }

    fn apply_cell_transforms(fx: &VectorFixture, bits: u32, coeffs: &mut [f64]) {
        let mut apply = |dofs: &[usize], bt: &BaseTransformation, times: u32| {
            let mut blk: Vec<f64> = dofs.iter().map(|&d| coeffs[d]).collect();
            for _ in 0..times {
                let orig = blk.clone();
                match bt {
                    BaseTransformation::SignedPermutation { perm, negate } => {
                        for (i, out) in blk.iter_mut().enumerate() {
                            let v = orig[perm[i] as usize];
                            *out = if negate[i] { -v } else { v };
                        }
                    }
                    BaseTransformation::Dense { n, matrix } => {
                        for (i, out) in blk.iter_mut().enumerate() {
                            *out = (0..*n).map(|j| matrix[i * n + j] * orig[j]).sum();
                        }
                    }
                }
            }
            for (&d, v) in dofs.iter().zip(blk) {
                coeffs[d] = v;
            }
        };
        if let Some(bt) = fx.transforms.get(CellType::Interval, Generator::Reversal) {
            for (e, dofs) in fx.entity_dofs[1].iter().enumerate() {
                if (bits >> e) & 1 == 1 {
                    apply(dofs, bt, 1);
                }
            }
        }
        if tdim(fx.key.cell) == 3 {
            let n_edges = tetraloma_refcell::num_sub_entities(fx.key.cell, 1);
            for (f, &fty) in sub_entity_types(fx.key.cell, 2).iter().enumerate() {
                let shift = n_edges + 3 * f;
                let (rot, refl) = ((bits >> shift) & 3, (bits >> (shift + 2)) & 1);
                if refl == 1
                    && let Some(bt) = fx.transforms.get(fty, Generator::Reflection)
                {
                    apply(&fx.entity_dofs[2][f], bt, 1);
                }
                if rot > 0
                    && let Some(bt) = fx.transforms.get(fty, Generator::Rotation)
                {
                    apply(&fx.entity_dofs[2][f], bt, rot);
                }
            }
        }
    }

    fn cross3(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    }

    fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    /// Affine physical map `F(xi) = x0 + J xi` (`cols` holds columns of `J`, `det > 0`).
    struct AffineCell {
        td: usize,
        x0: [f64; 3],
        cols: [[f64; 3]; 3],
        inv_cols: [[f64; 3]; 3],
        det: f64,
    }

    impl AffineCell {
        fn new(td: usize, x0: [f64; 3], cols: [[f64; 3]; 3]) -> Self {
            let (det, inv_cols) = if td == 2 {
                let det = cols[0][0] * cols[1][1] - cols[1][0] * cols[0][1];
                assert!(det > 1e-9);
                (
                    det,
                    [
                        [cols[1][1] / det, -cols[0][1] / det, 0.0],
                        [-cols[1][0] / det, cols[0][0] / det, 0.0],
                        [0.0; 3],
                    ],
                )
            } else {
                let (c0, c1, c2) = (
                    cross3(cols[1], cols[2]),
                    cross3(cols[2], cols[0]),
                    cross3(cols[0], cols[1]),
                );
                let det = cols[0][0] * c0[0] + cols[0][1] * c0[1] + cols[0][2] * c0[2];
                assert!(det > 1e-9);
                (
                    det,
                    [
                        [c0[0] / det, c1[0] / det, c2[0] / det],
                        [c0[1] / det, c1[1] / det, c2[1] / det],
                        [c0[2] / det, c1[2] / det, c2[2] / det],
                    ],
                )
            };
            Self {
                td,
                x0,
                cols,
                inv_cols,
                det,
            }
        }

        fn eval_physical(
            &self,
            fx: &VectorFixture,
            coeffs: &[f64],
            phys_pts: &[[f64; 3]],
        ) -> Vec<[f64; 3]> {
            let ref_pts: Vec<f64> = phys_pts
                .iter()
                .flat_map(|&x| {
                    let dx = sub3(x, self.x0);
                    (0..self.td)
                        .map(move |r| (0..self.td).map(|c| self.inv_cols[c][r] * dx[c]).sum())
                })
                .collect();
            let all_dofs: Vec<usize> = (0..fx.dim).collect();
            let tab = fx.tabulate_dofs(&all_dofs, &ref_pts).unwrap();
            (0..phys_pts.len())
                .map(|q| {
                    let mut uh = [0.0; 3];
                    for (j, &cj) in coeffs.iter().enumerate() {
                        for c in 0..self.td {
                            uh[c] += cj * tab[(q * fx.dim + j) * self.td + c];
                        }
                    }
                    let mut u = [0.0; 3];
                    for (i, dst) in u.iter_mut().enumerate().take(self.td) {
                        *dst = match fx.key.family {
                            // Covariant Piola: u = K^T u_hat = J^{-T} u_hat.
                            Family::N1curl => {
                                (0..self.td).map(|j| self.inv_cols[i][j] * uh[j]).sum()
                            }
                            // Contravariant Piola: u = (J u_hat) / det J.
                            Family::RaviartThomas => {
                                (0..self.td).map(|j| self.cols[j][i] * uh[j]).sum::<f64>()
                                    / self.det
                            }
                            Family::Lagrange => unreachable!(),
                        };
                    }
                    u
                })
                .collect()
        }
    }

    #[test]
    fn hcurl_hdiv_physical_piola_continuity_on_rotated_cell_pairs() {
        use std::collections::BTreeMap;
        use tetraloma_refcell::{canonical_order, orientation_bits, sub_entities, vertices};

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_f64 = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0
        };
        let mut cell_coeffs =
            |fx: &VectorFixture,
             ids: &[i64],
             global: &mut BTreeMap<(usize, Vec<i64>), Vec<f64>>| {
                let td = tdim(fx.key.cell);
                let mut c = vec![0.0; fx.dim];
                for d in 0..=td {
                    for (e, (&vs, &ty)) in sub_entities(fx.key.cell, d)
                        .iter()
                        .zip(sub_entity_types(fx.key.cell, d))
                        .enumerate()
                    {
                        let dofs = &fx.entity_dofs[d][e];
                        if dofs.is_empty() {
                            continue;
                        }
                        let local: Vec<i64> = vs.iter().map(|&v| ids[v]).collect();
                        let k = if d < td {
                            canonical_order(ty, &local)
                                .into_iter()
                                .map(|s| local[s])
                                .collect()
                        } else {
                            local
                        };
                        let vals = global
                            .entry((d, k))
                            .or_insert_with(|| (0..dofs.len()).map(|_| next_f64()).collect());
                        for (&dof, &v) in dofs.iter().zip(vals.iter()) {
                            c[dof] = v;
                        }
                    }
                }
                apply_cell_transforms(fx, orientation_bits(fx.key.cell, ids), &mut c);
                c
            };
        let check_trace = |label: &str, ua: &[[f64; 3]], ub: &[[f64; 3]], probes: &[[f64; 3]]| {
            for (pi, &pr) in probes.iter().enumerate() {
                let dot = |u: &[f64; 3]| u[0] * pr[0] + u[1] * pr[1] + u[2] * pr[2];
                let scale = ua
                    .iter()
                    .chain(ub)
                    .map(|u| dot(u).abs())
                    .fold(1.0_f64, f64::max);
                for (q, (a, b)) in ua.iter().zip(ub).enumerate() {
                    assert!(
                        (dot(a) - dot(b)).abs() <= 1e-12 * scale,
                        "{label} probe {pi} pt {q}"
                    );
                }
            }
        };
        let make_ids = |cell: CellType, sym: &[usize], base: i64| -> Vec<i64> {
            let mut ids: Vec<i64> = (base..base + vertices(cell).len() as i64).collect();
            for (k, &s) in sym.iter().enumerate() {
                ids[k] = s as i64;
            }
            ids
        };

        // 2D edge pairs: (Tri, Tri), (Quad, Quad), (Tri, Quad), both orientations.
        let (p0, p1) = ([0.3, -0.2, 0.0], [1.4, 0.5, 0.0]);
        let tau = sub3(p1, p0);
        let epts: Vec<[f64; 3]> = [0.13, 0.37, 0.61, 0.89]
            .iter()
            .map(|&s| [p0[0] + s * tau[0], p0[1] + s * tau[1], 0.0])
            .collect();
        let make_2d = |sym: &[usize], sh: f64| {
            let (x0, x1) = (
                if sym[0] == 0 { p0 } else { p1 },
                if sym[1] == 0 { p0 } else { p1 },
            );
            let a0 = sub3(x1, x0);
            AffineCell::new(
                2,
                x0,
                [a0, [-a0[1] + sh * a0[0], a0[0] + sh * a0[1], 0.0], [0.0; 3]],
            )
        };
        for family in [Family::N1curl, Family::RaviartThomas] {
            let probe = [if family == Family::N1curl {
                tau
            } else {
                [-tau[1], tau[0], 0.0]
            }];
            for (ca, cb) in [
                (CellType::Triangle, CellType::Triangle),
                (CellType::Quadrilateral, CellType::Quadrilateral),
                (CellType::Triangle, CellType::Quadrilateral),
            ] {
                for degree in 1..=4 {
                    let fa = VectorFixture::build(hcurl_hdiv_key(family, ca, degree));
                    let fb = VectorFixture::build(hcurl_hdiv_key(family, cb, degree));
                    let (aff_a, ids_a) = (make_2d(&[0, 1], 0.17), make_ids(ca, &[0, 1], 100));
                    for sym in [[0, 1], [1, 0]] {
                        let (aff_b, ids_b) = (make_2d(&sym, -0.23), make_ids(cb, &sym, 200));
                        let mut g = BTreeMap::new();
                        let ca_v = cell_coeffs(&fa, &ids_a, &mut g);
                        let cb_v = cell_coeffs(&fb, &ids_b, &mut g);
                        check_trace(
                            &format!("2D {family:?} {ca:?}/{cb:?} p={degree} {sym:?}"),
                            &aff_a.eval_physical(&fa, &ca_v, &epts),
                            &aff_b.eval_physical(&fb, &cb_v, &epts),
                            &probe,
                        );
                    }
                }
            }
        }

        // 3D face pairs (Tet: all 6 orientations exercising Dense for p >= 2 and SignedPermutation
        // for RT_1; Hex: all 8 orientations) plus 3D cross-cell edge pair (Tet, Hex) for N1curl.
        let fp = [
            [0.2, -0.3, 0.5],
            [1.3, 0.1, 0.8],
            [0.5, 1.1, -0.1],
            [1.6, 1.5, 0.2],
        ];
        let (ft0, ft1) = (sub3(fp[1], fp[0]), sub3(fp[2], fp[0]));
        let fn_vec = cross3(ft0, ft1);
        let make_3d = |sym: &[usize], sh0: f64, sh1: f64| {
            let x0 = fp[sym[0]];
            let (a0, a1) = (sub3(fp[sym[1]], x0), sub3(fp[sym[2]], x0));
            let n = cross3(a0, a1);
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let a2 = std::array::from_fn(|c| n[c] / nl + sh0 * a0[c] + sh1 * a1[c]);
            AffineCell::new(3, x0, [a0, a1, a2])
        };
        let tet_syms: &[&[usize]] = &[
            &[0, 1, 2],
            &[1, 2, 0],
            &[2, 0, 1],
            &[0, 2, 1],
            &[2, 1, 0],
            &[1, 0, 2],
        ];
        let hex_syms: &[&[usize]] = &[
            &[0, 1, 2, 3],
            &[1, 3, 0, 2],
            &[3, 2, 1, 0],
            &[2, 0, 3, 1],
            &[0, 2, 1, 3],
            &[2, 3, 0, 1],
            &[3, 1, 2, 0],
            &[1, 0, 3, 2],
        ];
        for family in [Family::N1curl, Family::RaviartThomas] {
            let probes: &[[f64; 3]] = if family == Family::N1curl {
                &[ft0, ft1]
            } else {
                &[fn_vec]
            };
            for (cell, syms, st) in [
                (
                    CellType::Tetrahedron,
                    tet_syms,
                    &[(0.13, 0.21), (0.57, 0.19), (0.19, 0.63)][..],
                ),
                (
                    CellType::Hexahedron,
                    hex_syms,
                    &[(0.13, 0.21), (0.79, 0.27), (0.31, 0.83)][..],
                ),
            ] {
                let pts: Vec<[f64; 3]> = st
                    .iter()
                    .map(|&(s, t)| std::array::from_fn(|c| fp[0][c] + s * ft0[c] + t * ft1[c]))
                    .collect();
                for degree in 1..=3 {
                    let fx = VectorFixture::build(hcurl_hdiv_key(family, cell, degree));
                    let (aff_a, ids_a) =
                        (make_3d(syms[0], 0.19, -0.13), make_ids(cell, syms[0], 100));
                    for &sym in syms {
                        let (aff_b, ids_b) = (make_3d(sym, -0.17, 0.21), make_ids(cell, sym, 200));
                        let mut g = BTreeMap::new();
                        let ca_v = cell_coeffs(&fx, &ids_a, &mut g);
                        let cb_v = cell_coeffs(&fx, &ids_b, &mut g);
                        check_trace(
                            &format!("3D {family:?} {cell:?} p={degree} {sym:?}"),
                            &aff_a.eval_physical(&fx, &ca_v, &pts),
                            &aff_b.eval_physical(&fx, &cb_v, &pts),
                            probes,
                        );
                    }
                }
            }
        }
        // 3D cross-cell shared edge (Tet, Hex) for N1curl across both edge orientations.
        let e3pts: Vec<[f64; 3]> = [0.17, 0.49, 0.83]
            .iter()
            .map(|&s| std::array::from_fn(|c| fp[0][c] + s * ft0[c]))
            .collect();
        for degree in 1..=3 {
            let fa = VectorFixture::build(hcurl_hdiv_key(
                Family::N1curl,
                CellType::Tetrahedron,
                degree,
            ));
            let fb =
                VectorFixture::build(hcurl_hdiv_key(Family::N1curl, CellType::Hexahedron, degree));
            let (aff_a, ids_a) = (
                make_3d(&[0, 1, 2], 0.19, -0.13),
                make_ids(CellType::Tetrahedron, &[0, 1], 100),
            );
            for sym in [[0, 1, 2], [1, 0, 2]] {
                let (aff_b, ids_b) = (
                    make_3d(&sym, -0.15, 0.22),
                    make_ids(CellType::Hexahedron, &sym[..2], 200),
                );
                let mut g = BTreeMap::new();
                let ca_v = cell_coeffs(&fa, &ids_a, &mut g);
                let cb_v = cell_coeffs(&fb, &ids_b, &mut g);
                check_trace(
                    &format!("3D N1curl Tet/Hex edge p={degree} {:?}", &sym[..2]),
                    &aff_a.eval_physical(&fa, &ca_v, &e3pts),
                    &aff_b.eval_physical(&fb, &cb_v, &e3pts),
                    &[ft0],
                );
            }
        }
    }
}
