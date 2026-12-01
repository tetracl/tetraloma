//! Orientation and permutation bits, A.6 (docs/design.md, Appendix A).

use tetraloma_dims::CellType;

use crate::{
    QuadratureRule, RefCellError, check_points, sub_entities, sub_entity_types, tdim, vertices,
};

// Design: Appendix A, A.6 (including its worked example).
/// The permutation info of a cell: one bit per edge, then three bits per face, with
/// ndelement's layout (`compute_orientation`).
///
/// The chapter [Orientation bits] gives the layout of every cell, and [Permutation bits] says what
/// they are for.
///
/// `vertex_ids` are the origin ids of the cell's vertices in local order; never local or
/// post-partition global ids. Only their order matters. From the least significant bit:
///
/// - one bit per edge in edge order, set when the edge's first listed vertex has the higher id;
/// - three bits per face in face order (cells of dimension 3 only): the low two hold the
///   rotation count, the cyclic position of the face's lowest vertex in the face cycle
///   (triangles: list order; quadrilaterals: tensor order, cycle 0–1–3–2); the third is the
///   reflection, set when that vertex's successor on the cycle has a higher id than its
///   predecessor.
///
/// Cells of dimension below 2 have no bits, and bits 30 and 31 are always zero.
///
/// # Example
///
/// The book's worked example: a hexahedron whose face 0 carries origin ids 17, 4, 9, 12 in its
/// tensor slots has rotation 1 and no reflection on that face (bits 12–14 are `0b001`).
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::orientation_bits;
///
/// let ids = [17, 4, 9, 12, 100, 101, 102, 103];
/// let bits = orientation_bits(CellType::Hexahedron, &ids);
/// assert_eq!((bits >> 12) & 0b111, 0b001);
/// // Edge 0 runs from id 17 to id 4, against the reference orientation.
/// assert_eq!(bits & 1, 1);
/// ```
///
/// # Panics
///
/// If `vertex_ids.len()` is not the cell's vertex count.
///
/// [Orientation bits]: https://tetracl.github.io/tetraloma/elements/orientation-bits.html
/// [Permutation bits]: https://tetracl.github.io/tetraloma/concepts/orientation.html#permutation-bits
pub fn orientation_bits(cell: CellType, vertex_ids: &[i64]) -> u32 {
    assert_eq!(
        vertex_ids.len(),
        vertices(cell).len(),
        "orientation_bits: {cell:?} has {} vertices, got {} ids",
        vertices(cell).len(),
        vertex_ids.len()
    );
    let td = tdim(cell);
    let mut bits = 0u32;
    let mut n = 0;
    if td >= 2 {
        for edge in sub_entities(cell, 1) {
            if vertex_ids[edge[0]] > vertex_ids[edge[1]] {
                bits |= 1 << n;
            }
            n += 1;
        }
    }
    if td == 3 {
        for (face, face_type) in sub_entities(cell, 2).iter().zip(sub_entity_types(cell, 2)) {
            // The face cycle as slots of the face's vertex list.
            let cycle: &[usize] = match face_type {
                CellType::Triangle => &[0, 1, 2],
                CellType::Quadrilateral => &[0, 1, 3, 2],
                _ => unreachable!("faces are triangles or quadrilaterals"),
            };
            let id = |position: usize| vertex_ids[face[cycle[position % cycle.len()]]];
            let len = cycle.len();
            let rotation = (0..len)
                .min_by_key(|&k| id(k))
                .expect("a face has vertices");
            let successor = id(rotation + 1);
            let predecessor = id(rotation + len - 1);
            bits |= (rotation as u32) << n;
            if successor > predecessor {
                bits |= 1 << (n + 2);
            }
            n += 3;
        }
    }
    bits
}

// Design: Appendix A, A.6 (including its worked example).
/// The storage slots of an entity: the local positions of its vertices in canonical
/// orientation, so the stored entity is `[local[slots[0]], local[slots[1]], …]`.
///
/// See [Face bits], which states the rule with a worked example.
///
/// `ids` are the origin ids of the entity's vertices in their local order (the order of the
/// cell's sub-entity table). Points keep their one vertex; an edge is stored (lower, higher); a
/// triangle in ascending order; a quadrilateral in tensor order starting at its lowest vertex,
/// then that vertex's lower neighbour on the cycle 0–1–3–2, its other neighbour, and the
/// opposite vertex. It is the host reference of the device kernels of entity creation.
///
/// # Example
///
/// The book's worked example: a quadrilateral with origin ids 17, 4, 9, 12 in its tensor slots
/// is stored as [4, 12, 17, 9].
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::canonical_order;
///
/// let ids = [17, 4, 9, 12];
/// let slots = canonical_order(CellType::Quadrilateral, &ids);
/// let stored: Vec<i64> = slots.iter().map(|&s| ids[s]).collect();
/// assert_eq!(stored, [4, 12, 17, 9]);
/// assert_eq!(canonical_order(CellType::Interval, &[30, 4]), [1, 0]);
/// ```
///
/// # Panics
///
/// If `entity` is not a point, interval, triangle or quadrilateral, or `ids.len()` is not its
/// vertex count.
///
/// [Face bits]: https://tetracl.github.io/tetraloma/elements/orientation-bits.html#face-bits
pub fn canonical_order(entity: CellType, ids: &[i64]) -> Vec<usize> {
    let nv = match entity {
        CellType::Point => 1,
        CellType::Interval => 2,
        CellType::Triangle => 3,
        CellType::Quadrilateral => 4,
        _ => panic!("canonical_order: {entity:?} is not an entity of a cell"),
    };
    assert_eq!(
        ids.len(),
        nv,
        "canonical_order: {entity:?} has {nv} vertices, got {} ids",
        ids.len()
    );
    let mut slots: Vec<usize> = (0..nv).collect();
    if entity != CellType::Quadrilateral {
        // Points, edges and triangles: ascending, since every vertex neighbours the lowest.
        slots.sort_by_key(|&s| ids[s]);
        return slots;
    }
    // Tensor slots on the cycle 0–1–3–2: the neighbours of slot s are s ^ 1 and s ^ 2, and
    // the opposite slot is s ^ 3.
    let lowest = (0..4).min_by_key(|&s| ids[s]).expect("four vertices");
    let (a, b) = (lowest ^ 1, lowest ^ 2);
    let (lower, other) = if ids[a] < ids[b] { (a, b) } else { (b, a) };
    vec![lowest, lower, other, lowest ^ 3]
}

/// Coordinate and weight tolerance used by [`rule_permutation`] to match reoriented points.
const RULE_PERM_TOL: f64 = 1e-12;

/// Checks that `entity` is a valid sub-entity type (`Point`, `Interval`, `Triangle` or
/// `Quadrilateral`) and `bits` is a valid orientation bit field for it.
fn validate_orientation_bits(entity: CellType, bits: u32) -> Result<(), RefCellError> {
    let ok = match entity {
        CellType::Point => bits == 0,
        CellType::Interval => bits <= 1,
        CellType::Triangle => matches!(bits, 0..=2 | 4..=6),
        CellType::Quadrilateral => bits <= 7,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(RefCellError::InvalidOrientationBits { entity, bits })
    }
}

/// Checks whether `perm` is a combinatorial symmetry (vertex-edge graph automorphism) of `cell`.
fn is_cell_symmetry(cell: CellType, perm: &[usize]) -> bool {
    let nv = vertices(cell).len();
    if perm.len() != nv {
        return false;
    }
    let mut seen = [false; 8];
    for &v in perm {
        if v >= nv || seen[v] {
            return false;
        }
        seen[v] = true;
    }
    let edges = sub_entities(cell, 1);
    let mut adj = [0u8; 8];
    for e in edges {
        adj[e[0]] |= 1 << e[1];
        adj[e[1]] |= 1 << e[0];
    }
    edges
        .iter()
        .all(|e| (adj[perm[e[0]]] & (1 << perm[e[1]])) != 0)
}

// Design: section 27 ("Quadrature rules and point sets"), Listing Q1; Appendix A.6; ADR-0081.
/// The gather permutation of a symmetric quadrature rule on `entity` under the orientation bit
/// field `bits`.
///
/// Two cells sharing an interior facet generally orient it differently. Given the facet's
/// cell-local orientation `bits` (extracted from [`orientation_bits`]; see [Orientation bits])
/// and a quadrature rule on `entity` that is invariant under that reorientation, this returns
/// `perm` of length `rule.weights.len()` such that cell-local point `perm[q]` coincides in
/// physical space with canonical point `q`: `rule.points[perm[q]] == Φ(rule.points[q])` and
/// `rule.weights[perm[q]] == rule.weights[q]` to `10⁻¹²`, where Φ maps canonical facet
/// coordinates (stored vertex order) to the facet's cell-local coordinates under `bits`. See
/// [Facet rules].
///
/// Valid `(entity, bits)` pairs are `Point` (`0`), `Interval` (`0..=1`), `Triangle`
/// (`0..=2` or `4..=6`) and `Quadrilateral` (`0..=7`).
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::{QuadratureType, quadrature_rule, rule_permutation};
///
/// // Reversing an interval reverses its 3-point Gauss rule.
/// let rule = quadrature_rule(CellType::Interval, 5, QuadratureType::Gauss)?;
/// assert_eq!(rule_permutation(CellType::Interval, &rule, 1)?, [2, 1, 0]);
/// # Ok::<(), tetraloma_refcell::RefCellError>(())
/// ```
///
/// # Errors
///
/// - [`RefCellError::InvalidOrientationBits`] if `entity` is not `Point`, `Interval`, `Triangle`
///   or `Quadrilateral`, or `bits` is out of range for `entity`.
/// - [`RefCellError::CellMismatch`] if `rule.cell != entity`.
/// - [`RefCellError::PointsShape`] if `rule.points.len() != rule.weights.len() * tdim(entity)`.
/// - [`RefCellError::UnsymmetricRule`] if `rule` is not invariant under the reorientation
///   (for example, a collapsed Gauss rule of degree ≥ 2 on a triangle under a non-trivial rotation).
///
/// [Orientation bits]: https://tetracl.github.io/tetraloma/elements/orientation-bits.html
/// [Facet rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#facet-rules
pub fn rule_permutation(
    entity: CellType,
    rule: &QuadratureRule,
    bits: u32,
) -> Result<Vec<u32>, RefCellError> {
    validate_orientation_bits(entity, bits)?;
    if rule.cell != entity {
        return Err(RefCellError::CellMismatch {
            expected: entity,
            found: rule.cell,
        });
    }
    let td = tdim(entity);
    // For `td == 0`, `check_points` validates that `rule.points` is empty and returns `1`,
    // whereas a `Point` rule may hold any number of weights `nq` (since `nq * 0 == 0`).
    // Compare `count != nq` only after the `td == 0` branch.
    let count = check_points(td, &rule.points)?;
    let nq = rule.weights.len();
    if td == 0 {
        if !rule.weights.iter().all(|w| w.is_finite()) {
            return Err(RefCellError::UnsymmetricRule { entity });
        }
        return Ok((0..nq)
            .map(|q| u32::try_from(q).expect("quadrature point index fits in u32"))
            .collect());
    }
    if count != nq {
        return Err(RefCellError::PointsShape {
            len: rule.points.len(),
            tdim: td,
        });
    }
    let mapped = reorient_sub_entity_points(entity, bits, &rule.points)?;
    let mut perm = Vec::with_capacity(nq);
    let mut used = vec![false; nq];
    for q in 0..nq {
        let mp = &mapped[q * td..(q + 1) * td];
        let wq = rule.weights[q];
        let mut best: Option<(usize, f64)> = None;
        for (j, &is_used) in used.iter().enumerate() {
            if is_used {
                continue;
            }
            let w_diff = (rule.weights[j] - wq).abs();
            if w_diff.is_nan() || w_diff > RULE_PERM_TOL {
                continue;
            }
            let rp = &rule.points[j * td..(j + 1) * td];
            let mut max_diff = 0.0_f64;
            let mut ok = true;
            for d in 0..td {
                let diff = (mp[d] - rp[d]).abs();
                if diff.is_nan() || diff > RULE_PERM_TOL {
                    ok = false;
                    break;
                }
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            if ok && best.is_none_or(|(_, best_d)| max_diff < best_d) {
                best = Some((j, max_diff));
            }
        }
        let (j, _) = best.ok_or(RefCellError::UnsymmetricRule { entity })?;
        used[j] = true;
        perm.push(u32::try_from(j).expect("quadrature point index fits in u32"));
    }
    Ok(perm)
}

// Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
/// Maps reference `points` of `cell` under a vertex symmetry `perm`.
///
/// `perm` must be a combinatorial symmetry (vertex-edge graph automorphism) of `cell`, in gather
/// order: local vertex `k` receives original vertex `perm[k]`, so the affine bijection Φ sends
/// reference vertex `v̂[k]` to `v̂[perm[k]]`. A cell whose vertices are reordered as
/// `[V[perm[0]], …]` then satisfies `X_permuted(ξ) = X_original(permute_vertices(cell, perm, ξ))`.
///
/// The symmetry group sizes are 1 (`Point`), 2 (`Interval`), 6 (`Triangle`), 8 (`Quadrilateral`),
/// 24 (`Tetrahedron`), 48 (`Hexahedron`), 12 (`Prism`) and 8 (`Pyramid`). `points` are flat with
/// `tdim(cell)` coordinates per point. See [Tabulation].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_refcell::permute_vertices;
///
/// // Cyclically shifting a triangle's vertices by [1, 2, 0] sends (1, 0) to (0, 1).
/// let mapped = permute_vertices(CellType::Triangle, &[1, 2, 0], &[1.0, 0.0])?;
/// assert_eq!(mapped, [0.0, 1.0]);
/// # Ok::<(), tetraloma_refcell::RefCellError>(())
/// ```
///
/// # Errors
///
/// - [`RefCellError::InvalidVertexPermutation`] if `perm` is not a combinatorial symmetry of
///   `cell`.
/// - [`RefCellError::PointsShape`] if `cell` is `Point` and `points` is non-empty, or otherwise
///   if `points.len()` is not a multiple of `tdim(cell)`.
///
/// [Tabulation]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#tabulation
pub fn permute_vertices(
    cell: CellType,
    perm: &[usize],
    points: &[f64],
) -> Result<Vec<f64>, RefCellError> {
    if !is_cell_symmetry(cell, perm) {
        return Err(RefCellError::InvalidVertexPermutation { cell });
    }
    let td = tdim(cell);
    check_points(td, points)?;
    if td == 0 {
        return Ok(Vec::new());
    }
    let verts = vertices(cell);
    // Axis vertices v_{axes[k]} - v_0 = e_k on every reference cell (A.1).
    let axes: &[usize] = match cell {
        CellType::Hexahedron | CellType::Pyramid => &[1, 2, 4],
        _ => &[1, 2, 3][..td],
    };
    let v0 = verts[perm[0]];
    let mut dv = [[0.0_f64; 3]; 3];
    for (k, &a) in axes.iter().enumerate() {
        let va = verts[perm[a]];
        for i in 0..td {
            dv[k][i] = va[i] - v0[i];
        }
    }
    let mut out = Vec::with_capacity(points.len());
    for p in points.chunks_exact(td) {
        for i in 0..td {
            let mut x = v0[i];
            for k in 0..td {
                x += p[k] * dv[k][i];
            }
            out.push(x);
        }
    }
    Ok(out)
}

// Permanent `#[doc(hidden)] pub` helper (docs/plans/M13.md, "Hidden items"; dependency rule 7).
/// Reorients reference `points` on `entity` under the orientation bit field `bits`.
///
/// Internal helper shared with `tetraloma-element`; not part of the stable public API.
///
/// Applies `Φ_bits: canonical → local = (R⁻¹)^rot ∘ S^refl` (reflection first, then `rot` inverse
/// rotations advancing along the face cycle). Callers applying local → canonical base generators
/// `R = (R⁻¹)^{order − 1}` pass `0b001` (`Interval` reversal), `0b010` (`Triangle` rotation),
/// `0b011` (`Quadrilateral` rotation), or `0b100` (`Triangle` / `Quadrilateral` reflection).
///
/// # Errors
///
/// - [`RefCellError::InvalidOrientationBits`] if `entity` is not `Point`, `Interval`, `Triangle`
///   or `Quadrilateral`, or `bits` is out of range for `entity`.
/// - [`RefCellError::PointsShape`] if `entity` is `Point` and `points` is non-empty, or otherwise
///   if `points.len()` is not a multiple of `tdim(entity)`.
#[doc(hidden)]
pub fn reorient_sub_entity_points(
    entity: CellType,
    bits: u32,
    points: &[f64],
) -> Result<Vec<f64>, RefCellError> {
    validate_orientation_bits(entity, bits)?;
    let td = tdim(entity);
    check_points(td, points)?;
    if td == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(points.len());
    match entity {
        CellType::Interval => {
            if bits == 0 {
                out.extend_from_slice(points);
            } else {
                out.extend(points.iter().map(|&t| 1.0 - t));
            }
        }
        CellType::Triangle => {
            let rot = bits & 0b11;
            let refl = (bits >> 2) != 0;
            for p in points.as_chunks::<2>().0 {
                let (s, t) = if refl { (p[1], p[0]) } else { (p[0], p[1]) };
                let (u, v) = match rot {
                    0 => (s, t),
                    1 => (1.0 - s - t, s),
                    2 => (t, 1.0 - s - t),
                    _ => unreachable!("validated rot in 0..=2"),
                };
                out.push(u);
                out.push(v);
            }
        }
        CellType::Quadrilateral => {
            let rot = bits & 0b11;
            let refl = (bits >> 2) != 0;
            for p in points.as_chunks::<2>().0 {
                let (s, t) = if refl { (p[1], p[0]) } else { (p[0], p[1]) };
                let (u, v) = match rot {
                    0 => (s, t),
                    1 => (1.0 - t, s),
                    2 => (1.0 - s, 1.0 - t),
                    3 => (t, 1.0 - s),
                    _ => unreachable!("validated rot in 0..=3"),
                };
                out.push(u);
                out.push(v);
            }
        }
        _ => unreachable!("validated sub-entity cell type"),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use CellType::*;
    use proptest::prelude::*;

    const CELLS: [CellType; 8] = [
        Point,
        Interval,
        Triangle,
        Quadrilateral,
        Tetrahedron,
        Hexahedron,
        Prism,
        Pyramid,
    ];

    /// A.6, "Bits used".
    fn bits_used(cell: CellType) -> u32 {
        match cell {
            Point | Interval => 0,
            Triangle => 3,
            Quadrilateral => 4,
            Tetrahedron => 18,
            Hexahedron => 30,
            Prism => 24,
            Pyramid => 23,
        }
    }

    /// All permutations of 0..n (in insertion order; the order does not matter here).
    fn permutations(n: usize) -> Vec<Vec<i64>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut out = vec![];
        for rest in permutations(n - 1) {
            for k in 0..n {
                let mut p = rest.clone();
                p.insert(k, (n - 1) as i64);
                out.push(p);
            }
        }
        out
    }

    #[test]
    fn worked_example_of_a6() {
        // Quadrilateral face 0 of a hexahedron with ids 17, 4, 9, 12 in its tensor slots.
        let bits = orientation_bits(Hexahedron, &[17, 4, 9, 12, 100, 101, 102, 103]);
        assert_eq!((bits >> 12) & 0b111, 0b001);
        // Triangle face 0 of a tetrahedron with ids (9, 30, 4): the lowest id sits at position
        // 2; its successor 9 is lower than its predecessor 30, so no reflection.
        let bits = orientation_bits(Tetrahedron, &[9, 30, 4, 50]);
        assert_eq!((bits >> 6) & 0b111, 0b010);
        // Edge with ids (30, 4): edge 0 of a triangle, reversed.
        assert_eq!(orientation_bits(Triangle, &[30, 4, 50]) & 1, 1);
    }

    #[test]
    fn canonical_order_of_the_worked_example() {
        let stored = |cell, ids: &[i64]| -> Vec<i64> {
            canonical_order(cell, ids).iter().map(|&s| ids[s]).collect()
        };
        assert_eq!(stored(Quadrilateral, &[17, 4, 9, 12]), [4, 12, 17, 9]);
        assert_eq!(stored(Triangle, &[9, 30, 4]), [4, 9, 30]);
        assert_eq!(stored(Interval, &[30, 4]), [4, 30]);
        assert_eq!(stored(Point, &[7]), [7]);
    }

    #[test]
    fn stored_quadrilaterals_keep_their_edges() {
        // The stored face is again a tensor-ordered quadrilateral with the same four edges.
        let edges = |v: &[i64]| -> Vec<(i64, i64)> {
            let mut e: Vec<(i64, i64)> = [(0, 1), (1, 3), (3, 2), (2, 0)]
                .iter()
                .map(|&(a, b)| (v[a].min(v[b]), v[a].max(v[b])))
                .collect();
            e.sort_unstable();
            e
        };
        for ids in permutations(4) {
            let stored: Vec<i64> = canonical_order(Quadrilateral, &ids)
                .iter()
                .map(|&s| ids[s])
                .collect();
            assert_eq!(edges(&stored), edges(&ids), "{ids:?}");
            assert_eq!(stored[0], 0);
            assert!(stored[1] < stored[2]);
        }
    }

    /// The stored entity of every edge and face of `cell` agrees with the bits of
    /// `orientation_bits`: edge bit set iff the edge is stored reversed; the stored face starts
    /// at the cycle position of the rotation count and continues to the successor iff the
    /// reflection bit is clear.
    fn check_against_bits(cell: CellType, ids: &[i64]) {
        let bits = orientation_bits(cell, ids);
        let mut n = 0;
        if tdim(cell) >= 2 {
            for edge in sub_entities(cell, 1) {
                let slots = canonical_order(Interval, &[ids[edge[0]], ids[edge[1]]]);
                assert_eq!(slots == [1, 0], (bits >> n) & 1 == 1, "{cell:?} edge {n}");
                n += 1;
            }
        }
        if tdim(cell) == 3 {
            for (f, (face, ty)) in sub_entities(cell, 2)
                .iter()
                .zip(sub_entity_types(cell, 2))
                .enumerate()
            {
                let cycle: &[usize] = match ty {
                    Triangle => &[0, 1, 2],
                    _ => &[0, 1, 3, 2],
                };
                let face_ids: Vec<i64> = face.iter().map(|&v| ids[v]).collect();
                let slots = canonical_order(*ty, &face_ids);
                let field = (bits >> n) & 0b111;
                let rotation = (field & 0b11) as usize;
                let reflection = field >> 2;
                assert_eq!(slots[0], cycle[rotation], "{cell:?} face {f}: rotation");
                let successor = cycle[(rotation + 1) % cycle.len()];
                assert_eq!(
                    slots[1] == successor,
                    reflection == 0,
                    "{cell:?} face {f}: reflection"
                );
                n += 3;
            }
        }
    }

    proptest! {
        #[test]
        fn canonical_order_matches_bits(
            cell in prop::sample::select(vec![Triangle, Quadrilateral, Tetrahedron, Hexahedron, Prism, Pyramid]),
            seed in prop::collection::vec(any::<i64>(), 8),
        ) {
            let nv = vertices(cell).len();
            let mut ids = seed[..nv].to_vec();
            ids.sort_unstable();
            ids.dedup();
            prop_assume!(ids.len() == nv);
            // A random order of distinct random ids.
            let mut ids = seed[..nv].to_vec();
            ids.rotate_left((seed[7].unsigned_abs() % nv as u64) as usize);
            check_against_bits(cell, &ids);
        }
    }

    #[test]
    fn canonical_order_matches_bits_for_every_numbering() {
        for cell in [Triangle, Quadrilateral, Tetrahedron, Prism, Pyramid] {
            for ids in permutations(vertices(cell).len()) {
                check_against_bits(cell, &ids);
            }
        }
    }

    #[test]
    fn no_bits_below_dimension_two() {
        assert_eq!(orientation_bits(Point, &[7]), 0);
        assert_eq!(orientation_bits(Interval, &[9, 3]), 0);
    }

    #[test]
    fn bits_stay_within_the_table_of_a6() {
        for cell in CELLS {
            let nv = vertices(cell).len();
            let mut seen = 0u32;
            for ids in permutations(nv) {
                seen |= orientation_bits(cell, &ids);
            }
            let used = bits_used(cell);
            // Every bit below the count is set by some numbering, and none above it.
            let mask = if used == 0 {
                0
            } else {
                u32::MAX >> (32 - used)
            };
            assert_eq!(seen, mask, "{cell:?}");
            assert_eq!(seen >> 30, 0, "{cell:?}");
        }
    }

    #[test]
    fn negative_ids() {
        let ids = [-5, -9_000_000_000, 3, i64::MIN, i64::MAX, 0];
        let ranks = [2, 1, 4, 0, 5, 3];
        assert_eq!(
            orientation_bits(Prism, &ids),
            orientation_bits(Prism, &ranks)
        );
    }

    #[test]
    #[should_panic(expected = "has 4 vertices")]
    fn wrong_vertex_count() {
        orientation_bits(Tetrahedron, &[0, 1, 2]);
    }

    /// Strategy: a cell with D_TOP ≥ 2 and two sets of distinct ids of its vertex count.
    fn cell_and_two_id_sets() -> impl Strategy<Value = (CellType, Vec<i64>, Vec<i64>)> {
        proptest::sample::select(&CELLS[2..]).prop_flat_map(|cell| {
            let nv = vertices(cell).len();
            let ids = proptest::collection::btree_set(any::<i64>(), nv)
                .prop_map(|s| s.into_iter().collect::<Vec<_>>());
            (Just(cell), ids.clone().prop_shuffle(), ids)
        })
    }

    proptest! {
        /// A strictly increasing relabelling of the ids keeps the word (A.6 depends only on
        /// the order of the origin ids).
        #[test]
        fn bits_depend_only_on_order((cell, ids, targets) in cell_and_two_id_sets()) {
            let mut sorted = ids.clone();
            sorted.sort();
            // targets is sorted ascending (from a BTreeSet): map the k-th smallest id to the
            // k-th smallest target.
            let relabelled: Vec<i64> = ids
                .iter()
                .map(|id| targets[sorted.binary_search(id).unwrap()])
                .collect();
            prop_assert_eq!(orientation_bits(cell, &ids), orientation_bits(cell, &relabelled));
        }
    }

    /// Valid A.6 orientation bit fields for a sub-entity type.
    fn valid_entity_bits(entity: CellType) -> &'static [u32] {
        match entity {
            Point => &[0],
            Interval => &[0, 1],
            Triangle => &[0, 1, 2, 4, 5, 6],
            Quadrilateral => &[0, 1, 2, 3, 4, 5, 6, 7],
            _ => &[],
        }
    }

    /// Reference A.6 orientation bits of a standalone sub-entity given its local vertex origin ids.
    fn entity_bits_from_ids(entity: CellType, ids: &[i64]) -> u32 {
        match entity {
            Point => 0,
            Interval => u32::from(ids[0] > ids[1]),
            Triangle => {
                (orientation_bits(Tetrahedron, &[ids[0], ids[1], ids[2], i64::MAX]) >> 6) & 7
            }
            Quadrilateral => {
                (orientation_bits(
                    Hexahedron,
                    &[
                        ids[0],
                        ids[1],
                        ids[2],
                        ids[3],
                        i64::MAX,
                        i64::MAX,
                        i64::MAX,
                        i64::MAX,
                    ],
                ) >> 12)
                    & 7
            }
            _ => unreachable!(),
        }
    }

    /// Independent generator composition `(R⁻¹)^rot ∘ S^refl` (canonical -> local) on one point.
    fn expected_reorient_point(entity: CellType, bits: u32, p: &[f64]) -> Vec<f64> {
        match entity {
            Point => vec![],
            Interval => vec![if bits == 1 { 1.0 - p[0] } else { p[0] }],
            Triangle | Quadrilateral => {
                let (mut s, mut t) = if (bits >> 2) != 0 {
                    (p[1], p[0])
                } else {
                    (p[0], p[1])
                };
                for _ in 0..(bits & 0b11) {
                    (s, t) = if entity == Triangle {
                        (1.0 - s - t, s)
                    } else {
                        (1.0 - t, s)
                    };
                }
                vec![s, t]
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn reorient_sub_entity_points_matches_generators() {
        // Explicit check of the five A.6 generators used by tetraloma-element/src/transform.rs:
        // R = (R⁻¹)^{order - 1} maps local -> canonical.
        assert_eq!(reorient_sub_entity_points(Point, 0, &[]), Ok(vec![]));
        assert_eq!(
            reorient_sub_entity_points(Interval, 0b001, &[0.2, 0.75]),
            Ok(vec![0.8, 0.25])
        );
        let tri = [0.13, 0.29, 0.51, 0.17];
        let tri_rot = reorient_sub_entity_points(Triangle, 0b010, &tri).unwrap();
        let want_tri_rot = [0.29, 1.0 - 0.13 - 0.29, 0.17, 1.0 - 0.51 - 0.17];
        assert_eq!(tri_rot.len(), want_tri_rot.len());
        for (a, b) in tri_rot.iter().zip(want_tri_rot) {
            assert!((a - b).abs() < 1e-15);
        }
        assert_eq!(
            reorient_sub_entity_points(Triangle, 0b100, &tri),
            Ok(vec![0.29, 0.13, 0.17, 0.51])
        );
        let quad = [0.13, 0.29, 0.71, 0.83];
        let quad_rot = reorient_sub_entity_points(Quadrilateral, 0b011, &quad).unwrap();
        let want_quad_rot = [0.29, 1.0 - 0.13, 0.83, 1.0 - 0.71];
        assert_eq!(quad_rot.len(), want_quad_rot.len());
        for (a, b) in quad_rot.iter().zip(want_quad_rot) {
            assert!((a - b).abs() < 1e-15);
        }
        assert_eq!(
            reorient_sub_entity_points(Quadrilateral, 0b100, &quad),
            Ok(vec![0.29, 0.13, 0.83, 0.71])
        );

        // Every valid (entity, bits) matches (R⁻¹)^rot ∘ S^refl, and agrees with canonical_order
        // and permute_vertices across every vertex ordering.
        for (entity, sample) in [
            (Point, &[][..]),
            (Interval, &[0.17, 0.63][..]),
            (Triangle, &[0.11, 0.23, 0.41, 0.37][..]),
            (Quadrilateral, &[0.13, 0.29, 0.67, 0.83][..]),
        ] {
            let td = tdim(entity);
            assert_eq!(reorient_sub_entity_points(entity, 0, &[]), Ok(vec![]));
            for &bits in valid_entity_bits(entity) {
                let got = reorient_sub_entity_points(entity, bits, sample).unwrap();
                let want: Vec<f64> = if td == 0 {
                    vec![]
                } else {
                    sample
                        .chunks_exact(td)
                        .flat_map(|p| expected_reorient_point(entity, bits, p))
                        .collect()
                };
                assert_eq!(got.len(), want.len(), "{entity:?} bits={bits:#x}");
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() < 1e-15, "{entity:?} bits={bits:#x}");
                }
            }
            let ref_verts: Vec<f64> = vertices(entity).iter().flat_map(|v| v.to_vec()).collect();
            for ids in permutations(vertices(entity).len()) {
                let slots = canonical_order(entity, &ids);
                let bits = entity_bits_from_ids(entity, &ids);
                let mapped = reorient_sub_entity_points(entity, bits, &ref_verts).unwrap();
                let want: Vec<f64> = slots
                    .iter()
                    .flat_map(|&s| vertices(entity)[s].to_vec())
                    .collect();
                assert_eq!(mapped, want, "{entity:?} ids={ids:?} bits={bits:#x}");
                let a = reorient_sub_entity_points(entity, bits, sample).unwrap();
                let b = permute_vertices(entity, &slots, sample).unwrap();
                assert_eq!(a.len(), b.len(), "{entity:?} ids={ids:?}");
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() < 1e-15, "{entity:?} ids={ids:?}");
                }
            }
        }

        // Error cases: invalid bits, 3D cells, and malformed point shapes.
        for (entity, bits) in [
            (Point, 1),
            (Interval, 2),
            (Triangle, 3),
            (Triangle, 7),
            (Triangle, 8),
            (Quadrilateral, 8),
            (Tetrahedron, 0),
            (Hexahedron, 0),
            (Prism, 0),
            (Pyramid, 0),
        ] {
            assert_eq!(
                reorient_sub_entity_points(entity, bits, &[]),
                Err(RefCellError::InvalidOrientationBits { entity, bits })
            );
        }
        assert_eq!(
            reorient_sub_entity_points(Point, 0, &[0.0]),
            Err(RefCellError::PointsShape { len: 1, tdim: 0 })
        );
        assert_eq!(
            reorient_sub_entity_points(Triangle, 0, &[0.1, 0.2, 0.3]),
            Err(RefCellError::PointsShape { len: 3, tdim: 2 })
        );
        assert_eq!(
            reorient_sub_entity_points(Quadrilateral, 5, &[0.1]),
            Err(RefCellError::PointsShape { len: 1, tdim: 2 })
        );
    }

    #[test]
    fn permute_vertices_symmetry_groups_and_errors() {
        for (cell, want_order) in [
            (Point, 1usize),
            (Interval, 2),
            (Triangle, 6),
            (Quadrilateral, 8),
            (Tetrahedron, 24),
            (Hexahedron, 48),
            (Prism, 12),
            (Pyramid, 8),
        ] {
            let td = tdim(cell);
            let verts = vertices(cell);
            let ref_verts: Vec<f64> = verts.iter().flat_map(|v| v.to_vec()).collect();
            let mut accepted = 0usize;
            for p_i64 in permutations(verts.len()) {
                let perm: Vec<usize> = p_i64.iter().map(|&v| v as usize).collect();
                match permute_vertices(cell, &perm, &ref_verts) {
                    Ok(mapped) => {
                        accepted += 1;
                        let want: Vec<f64> = perm.iter().flat_map(|&k| verts[k].to_vec()).collect();
                        assert_eq!(mapped.len(), want.len(), "{cell:?} {perm:?}");
                        for (a, b) in mapped.iter().zip(&want) {
                            assert!((a - b).abs() < 1e-15, "{cell:?} {perm:?}");
                        }
                        if cell == Pyramid {
                            assert_eq!(
                                permute_vertices(Pyramid, &perm, &[0.0, 0.0, 1.0]),
                                Ok(vec![0.0, 0.0, 1.0])
                            );
                        }
                    }
                    Err(err) => assert_eq!(err, RefCellError::InvalidVertexPermutation { cell }),
                }
            }
            assert_eq!(accepted, want_order, "{cell:?} symmetry group order");
            let id: Vec<usize> = (0..verts.len()).collect();
            assert_eq!(permute_vertices(cell, &id, &[]), Ok(vec![]));
            if td != 1 {
                assert_eq!(
                    permute_vertices(cell, &id, &[0.1]),
                    Err(RefCellError::PointsShape { len: 1, tdim: td })
                );
            }
        }
        for (cell, bad) in [
            (Point, &[][..]),
            (Point, &[1][..]),
            (Triangle, &[0, 1][..]),
            (Triangle, &[0, 1, 3][..]),
            (Triangle, &[0, 1, 1][..]),
            (Quadrilateral, &[0, 3, 1, 2][..]),
            (Pyramid, &[4, 1, 2, 3, 0][..]),
            (Prism, &[0, 1, 3, 2, 4, 5][..]),
            (Hexahedron, &[0, 1, 2, 3, 4, 5, 7, 6][..]),
        ] {
            assert_eq!(
                permute_vertices(cell, bad, &[]),
                Err(RefCellError::InvalidVertexPermutation { cell })
            );
        }
    }

    fn cell_two_symmetries_and_point()
    -> impl Strategy<Value = (CellType, Vec<usize>, Vec<usize>, Vec<f64>)> {
        prop::sample::select(CELLS.to_vec()).prop_flat_map(|cell| {
            let td = tdim(cell);
            let syms: Vec<Vec<usize>> = if cell == Hexahedron {
                permutations(3)
                    .into_iter()
                    .flat_map(|ax| {
                        (0..8usize).map(move |flip| {
                            (0..8usize)
                                .map(|v| {
                                    let b = [v & 1, (v >> 1) & 1, (v >> 2) & 1];
                                    (b[ax[0] as usize] ^ (flip & 1))
                                        | ((b[ax[1] as usize] ^ ((flip >> 1) & 1)) << 1)
                                        | ((b[ax[2] as usize] ^ ((flip >> 2) & 1)) << 2)
                                })
                                .collect()
                        })
                    })
                    .collect()
            } else {
                permutations(vertices(cell).len())
                    .into_iter()
                    .map(|v| v.into_iter().map(|x| x as usize).collect::<Vec<_>>())
                    .filter(|p| is_cell_symmetry(cell, p))
                    .collect()
            };
            (
                Just(cell),
                prop::sample::select(syms.clone()),
                prop::sample::select(syms),
                prop::collection::vec(0.05..0.3f64, td),
            )
        })
    }

    proptest! {
        #[test]
        fn permute_vertices_obeys_group_composition(
            (cell, p, q, pt) in cell_two_symmetries_and_point()
        ) {
            let composed: Vec<usize> = q.iter().map(|&k| p[k]).collect();
            let lhs = permute_vertices(cell, &composed, &pt).unwrap();
            let mid = permute_vertices(cell, &q, &pt).unwrap();
            let rhs = permute_vertices(cell, &p, &mid).unwrap();
            prop_assert_eq!(lhs.len(), pt.len());
            prop_assert_eq!(mid.len(), pt.len());
            prop_assert_eq!(rhs.len(), pt.len());
            for (a, b) in lhs.iter().zip(&rhs) {
                prop_assert!((a - b).abs() < 1e-14, "{cell:?} p={p:?} q={q:?}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn rule_permutation_symmetric_rules_and_errors() {
        use crate::{QuadratureType, quadrature_rule};

        for (entity, kind, deg) in [
            (Point, QuadratureType::Default, 0u32),
            (Point, QuadratureType::Symmetric, 5),
            (Point, QuadratureType::GaussLobatto, 7),
            (Interval, QuadratureType::Gauss, 0),
            (Interval, QuadratureType::Gauss, 5),
            (Interval, QuadratureType::Gauss, 20),
            (Interval, QuadratureType::GaussLobatto, 0),
            (Interval, QuadratureType::GaussLobatto, 5),
            (Interval, QuadratureType::GaussLobatto, 25),
            (Triangle, QuadratureType::Default, 0),
            (Triangle, QuadratureType::Symmetric, 1),
            (Triangle, QuadratureType::Symmetric, 4),
            (Triangle, QuadratureType::Symmetric, 12),
            (Triangle, QuadratureType::Symmetric, 30),
            (Quadrilateral, QuadratureType::Gauss, 0),
            (Quadrilateral, QuadratureType::Gauss, 5),
            (Quadrilateral, QuadratureType::Gauss, 15),
            (Quadrilateral, QuadratureType::GaussLobatto, 1),
            (Quadrilateral, QuadratureType::GaussLobatto, 9),
            (Quadrilateral, QuadratureType::GaussLobatto, 21),
        ] {
            let rule = quadrature_rule(entity, deg, kind).unwrap();
            let (td, nq) = (tdim(entity), rule.weights.len());
            for &bits in valid_entity_bits(entity) {
                let perm = rule_permutation(entity, &rule, bits).unwrap();
                assert_eq!(perm.len(), nq);
                let mut seen = vec![false; nq];
                let mapped = reorient_sub_entity_points(entity, bits, &rule.points).unwrap();
                for (q, &idx) in perm.iter().enumerate() {
                    let j = idx as usize;
                    assert!(
                        !seen[j],
                        "{entity:?} {kind:?} d={deg} bits={bits:#x}: duplicate {j}"
                    );
                    seen[j] = true;
                    assert!((rule.weights[j] - rule.weights[q]).abs() <= 1e-12);
                    for c in 0..td {
                        assert!((rule.points[j * td + c] - mapped[q * td + c]).abs() <= 1e-12);
                    }
                }
            }
        }

        // Collapsed Duffy Gauss on Triangle (degree >= 2) has only the reflection swapping
        // vertices 0 and 1 (bits 0b101) plus identity (0); all other orientations fail.
        for deg in [2u32, 3, 5] {
            let g = quadrature_rule(Triangle, deg, QuadratureType::Gauss).unwrap();
            assert!(rule_permutation(Triangle, &g, 0).is_ok());
            assert!(rule_permutation(Triangle, &g, 0b101).is_ok());
            for bits in [1u32, 2, 4, 6] {
                assert_eq!(
                    rule_permutation(Triangle, &g, bits),
                    Err(RefCellError::UnsymmetricRule { entity: Triangle })
                );
            }
        }

        // Symmetric coordinates with mismatched weights are rejected.
        let bad_w = QuadratureRule {
            cell: Interval,
            degree: 1,
            points: vec![0.25, 0.75],
            weights: vec![0.4, 0.6],
        };
        assert_eq!(
            rule_permutation(Interval, &bad_w, 1),
            Err(RefCellError::UnsymmetricRule { entity: Interval })
        );

        // Error variants: InvalidOrientationBits, CellMismatch, PointsShape.
        let tri = quadrature_rule(Triangle, 3, QuadratureType::Symmetric).unwrap();
        assert_eq!(
            rule_permutation(Triangle, &tri, 3),
            Err(RefCellError::InvalidOrientationBits {
                entity: Triangle,
                bits: 3
            })
        );
        let tet = quadrature_rule(Tetrahedron, 1, QuadratureType::Default).unwrap();
        assert_eq!(
            rule_permutation(Tetrahedron, &tet, 0),
            Err(RefCellError::InvalidOrientationBits {
                entity: Tetrahedron,
                bits: 0
            })
        );
        assert_eq!(
            rule_permutation(Quadrilateral, &tri, 0),
            Err(RefCellError::CellMismatch {
                expected: Quadrilateral,
                found: Triangle
            })
        );
        let bad_shape = QuadratureRule {
            cell: Triangle,
            degree: 1,
            points: vec![0.1, 0.2, 0.3],
            weights: vec![0.25, 0.25],
        };
        assert_eq!(
            rule_permutation(Triangle, &bad_shape, 0),
            Err(RefCellError::PointsShape { len: 3, tdim: 2 })
        );
        let mismatched_count = QuadratureRule {
            cell: Triangle,
            degree: 1,
            points: vec![0.1, 0.2],
            weights: vec![0.25, 0.25],
        };
        assert_eq!(
            rule_permutation(Triangle, &mismatched_count, 0),
            Err(RefCellError::PointsShape { len: 2, tdim: 2 })
        );
        let bad_point_shape = QuadratureRule {
            cell: Point,
            degree: 0,
            points: vec![0.1],
            weights: vec![1.0],
        };
        assert_eq!(
            rule_permutation(Point, &bad_point_shape, 0),
            Err(RefCellError::PointsShape { len: 1, tdim: 0 })
        );
        // Point rules with empty coordinates and any number of finite weights are accepted.
        let empty_point = QuadratureRule {
            cell: Point,
            degree: 0,
            points: vec![],
            weights: vec![],
        };
        assert_eq!(rule_permutation(Point, &empty_point, 0), Ok(vec![]));
        let two_weight_point = QuadratureRule {
            cell: Point,
            degree: 0,
            points: vec![],
            weights: vec![0.5, 0.5],
        };
        assert_eq!(
            rule_permutation(Point, &two_weight_point, 0),
            Ok(vec![0, 1])
        );
        let non_finite_point = QuadratureRule {
            cell: Point,
            degree: 0,
            points: vec![],
            weights: vec![f64::NAN],
        };
        assert_eq!(
            rule_permutation(Point, &non_finite_point, 0),
            Err(RefCellError::UnsymmetricRule { entity: Point })
        );
    }

    #[test]
    fn rule_permutation_matches_shared_facet_from_both_sides() {
        use crate::{QuadratureType, quadrature_rule, sub_entity_points_to_cell};

        fn check_shared_face(
            entity: CellType,
            rule: &QuadratureRule,
            orientations: &[Vec<i64>],
            eval: impl Fn(&[i64]) -> Vec<[f64; 3]>,
        ) {
            let sides: Vec<_> = orientations
                .iter()
                .map(|ids| {
                    let bits = entity_bits_from_ids(entity, ids);
                    (rule_permutation(entity, rule, bits).unwrap(), eval(ids))
                })
                .collect();
            for (pa, xa) in &sides {
                for (pb, xb) in &sides {
                    for q in 0..rule.weights.len() {
                        for c in 0..3 {
                            assert!((xa[pa[q] as usize][c] - xb[pb[q] as usize][c]).abs() < 1e-13);
                        }
                    }
                }
            }
        }

        // Shared triangular face across all 6 × 6 orientations.
        let tri_rule = quadrature_rule(Triangle, 5, QuadratureType::Symmetric).unwrap();
        let tri_v = [[0.0, 0.0, 0.0], [2.0, 0.5, 0.1], [0.3, 1.7, -0.4]];
        let tri_pts = sub_entity_points_to_cell(Tetrahedron, 2, 0, &tri_rule.points).unwrap();
        check_shared_face(Triangle, &tri_rule, &permutations(3), |ids| {
            tri_pts
                .as_chunks::<3>()
                .0
                .iter()
                .map(|xi| {
                    let b = [1.0 - xi[0] - xi[1], xi[0], xi[1]];
                    std::array::from_fn(|c| (0..3).map(|k| b[k] * tri_v[ids[k] as usize][c]).sum())
                })
                .collect()
        });

        // Shared quadrilateral face across all 8 × 8 dihedral orientations.
        let quad_rule = quadrature_rule(Quadrilateral, 5, QuadratureType::Gauss).unwrap();
        let quad_v = [
            [0.0, 0.0, 0.0],
            [1.5, 0.2, 0.0],
            [0.1, 1.3, 0.4],
            [1.6, 1.5, 0.4],
        ];
        let quad_syms: Vec<Vec<i64>> = permutations(4)
            .into_iter()
            .filter(|p| {
                is_cell_symmetry(
                    Quadrilateral,
                    &p.iter().map(|&v| v as usize).collect::<Vec<_>>(),
                )
            })
            .collect();
        check_shared_face(Quadrilateral, &quad_rule, &quad_syms, |ids| {
            quad_rule
                .points
                .as_chunks::<2>()
                .0
                .iter()
                .map(|xi| {
                    let (s, t) = (xi[0], xi[1]);
                    let w = [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t];
                    std::array::from_fn(|c| (0..4).map(|k| w[k] * quad_v[ids[k] as usize][c]).sum())
                })
                .collect()
        });
    }
}
