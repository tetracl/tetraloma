//! Independent host `f64` reference evaluator, section 16 function tolerance scaling, and shared
//! multi-rank facet-continuity acceptance checks A4–A6 (docs/plans/M15.md, T0b and T0d;
//! docs/design.md, sections 16, 26 and 29; ADR-0087, ADR-0089).
//!
//! Built on the host in `f64` from `tetraloma-element::Element::tabulate`, [`crate::reference`],
//! `CellBlock::flags` (codimension-1 surface sign `s_c = (-1)^{flags & 1}` for `TD = 2, GD = 3`),
//! the space's folded `DofMap::{dofs, signs}` for signed-permutation sub-entities (independently
//! verified by M14 A5 `tetraloma-function/tests/dofmap.rs::shared_entity_dofs_agree_after_folding`
//! and M15 A4–A6; A1–A3 against this reference cannot independently catch a folding bug in
//! `tetraloma-function/src/dofmap.rs`), and composed `M_c = M_R^rot M_S^refl` matrices from
//! `Element::base_transformation` and `permutation_info` for `Dense` sub-entities (tetrahedral
//! `N1curl`/`RaviartThomas` triangular faces at `p >= 2`, combining `SignedPermutation` and
//! `Dense` generator matrices).
//!
//! Results of [`reference_evaluate`] and [`reference_evaluate_coefficients`] are flat
//! `[cell][point][block_comp][op_comp][part]` in `f64`, matching
//! `FunctionFields::to_host_cell_major(b)` widened to `f64`.
//!
//! [`check_lagrange_continuity`], [`check_n1curl_continuity`] and [`check_rt_continuity`] are
//! generic over `Comm`: `tetraloma-function/tests/eval_parallel.rs` runs them on
//! [`ThreadComm`](crate::ThreadComm) (1–4 ranks) and `tetraloma-mpi-tests` runs them on `Mpi`.

use cubecl::prelude::Client;
use tetraloma::{
    BaseTransformation, Cell2, Cell3, CellType, Comm, CommExt, Continuity, D2, D3, DeviceBuffer,
    DeviceGrid, Dim, Element, ElementFamily, ElementKey, ElementTabulation, EmbeddedIn,
    FacetQuadRule, Family, FieldScalar, FunctionSpace, Generator, GhostMode, GridError,
    GridFunction, MapType, Mesh, NodeFamily, Op, OrientationRule, QuadratureType, Real, Result,
    TopoDim, TransformationKind, Variant,
};
use tetraloma_refcell::{num_sub_entities, sub_entities, sub_entity_types, tdim, vertices};

use crate::facet_rule::{FacetTopology, expected_interior_facets};
use crate::{
    HostBlock, HostMesh, TOL_F32, TOL_F64, cube_box, mixed_box, mixed_surface, reference, sphere,
    square_box, supports, with_permuted_vertices,
};

/// Number of physical operator components per block component for `(map_type, op)` on `(td, gd)`.
///
/// # Errors
///
/// Returns `GridError::SpaceMismatch` when `(map_type, op, td, gd)` is unsupported.
pub fn op_value_size(map_type: MapType, op: Op, td: usize, gd: usize) -> Result<usize> {
    if td == 0 || td > gd || gd > 3 {
        return Err(GridError::SpaceMismatch("unsupported (TD, GD) dimensions"));
    }
    match (map_type, op) {
        (MapType::Identity | MapType::L2Piola, Op::Value)
        | (MapType::ContravariantPiola, Op::Div) => Ok(1),
        (MapType::Identity, Op::Grad)
        | (MapType::CovariantPiola | MapType::ContravariantPiola, Op::Value) => Ok(gd),
        (MapType::CovariantPiola, Op::Curl) if td == 2 => Ok(1),
        (MapType::CovariantPiola, Op::Curl) if td == 3 => Ok(3),
        _ => Err(GridError::SpaceMismatch(
            "operator is not supported for this map type and dimension",
        )),
    }
}

fn validate_block_and_points<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    points: &[f64],
    op: Op,
) -> Result<(MapType, usize)> {
    let grid = space.grid();
    if b >= grid.cell_blocks().len() {
        return Err(GridError::SpaceMismatch("cell block index out of range"));
    }
    let (td, gd) = (<G::TD as Dim>::N, <G::GD as Dim>::N);
    if !points.len().is_multiple_of(td) {
        return Err(GridError::LengthMismatch {
            expected: points.len().next_multiple_of(td),
            found: points.len(),
        });
    }
    let map_type = space
        .family()
        .map
        .unwrap_or_else(|| space.dofmap(b).element.map_type());
    Ok((map_type, op_value_size(map_type, op, td, gd)?))
}

fn identity_matrix(k: usize) -> Vec<f64> {
    (0..k * k)
        .map(|i| if i / k == i % k { 1.0 } else { 0.0 })
        .collect()
}

/// Left-multiplies `m` (`k × k` row-major) by `bt`: returns `bt * m`.
fn left_mul_bt(bt: &BaseTransformation, m: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * k];
    match bt {
        BaseTransformation::SignedPermutation { perm, negate } => {
            assert_eq!((perm.len(), negate.len()), (k, k), "base transform size");
            for i in 0..k {
                let (src, s) = (perm[i] as usize, if negate[i] { -1.0 } else { 1.0 });
                for j in 0..k {
                    out[i * k + j] = s * m[src * k + j];
                }
            }
        }
        BaseTransformation::Dense { n, matrix } => {
            assert_eq!(*n, k, "dense base transform size");
            for i in 0..k {
                for j in 0..k {
                    out[i * k + j] = (0..k).map(|l| matrix[i * k + l] * m[l * k + j]).sum();
                }
            }
        }
    }
    out
}

struct DenseSubEntity {
    shift: u32,
    mask: u32,
    slots: Vec<usize>,
    matrices: Vec<Vec<f64>>,
}

/// Precomputes `M_c = M_R^rot M_S^refl` for every sub-entity whose base transformations include a
/// `Dense` block (`FunctionSpace::new` folds signed-permutation sub-entities into `dofs`/`signs`).
fn build_dense_tables(el: &Element) -> Vec<DenseSubEntity> {
    let cell = el.key().cell;
    let n_edges = num_sub_entities(cell, 1);
    let mut out = Vec::new();
    for d in 1..tdim(cell) {
        for (le, &e_ty) in sub_entity_types(cell, d).iter().enumerate() {
            let slots = el.entity_dofs(d, le);
            let k = slots.len();
            if k == 0 {
                continue;
            }
            if d == 1 {
                if let Some(bt @ BaseTransformation::Dense { .. }) =
                    el.base_transformation(e_ty, Generator::Reversal)
                {
                    let id = identity_matrix(k);
                    let rev = left_mul_bt(bt, &id, k);
                    out.push(DenseSubEntity {
                        shift: le as u32,
                        mask: 1,
                        slots: slots.to_vec(),
                        matrices: vec![id, rev],
                    });
                }
            } else if d == 2 {
                let bt_s = el.base_transformation(e_ty, Generator::Reflection);
                let bt_r = el.base_transformation(e_ty, Generator::Rotation);
                let is_dense = |bt: Option<&BaseTransformation>| {
                    matches!(bt, Some(BaseTransformation::Dense { .. }))
                };
                if !is_dense(bt_s) && !is_dense(bt_r) {
                    continue;
                }
                let max_rot = if e_ty == CellType::Triangle { 3 } else { 4 };
                let matrices = (0..8u32)
                    .map(|f| {
                        let (rot, refl) = (f & 3, (f >> 2) & 1 != 0);
                        let mut m = identity_matrix(k);
                        if rot < max_rot {
                            if refl && let Some(bs) = bt_s {
                                m = left_mul_bt(bs, &m, k);
                            }
                            if let Some(br) = bt_r {
                                for _ in 0..rot {
                                    m = left_mul_bt(br, &m, k);
                                }
                            }
                        }
                        m
                    })
                    .collect();
                out.push(DenseSubEntity {
                    shift: (n_edges + 3 * le) as u32,
                    mask: 7,
                    slots: slots.to_vec(),
                    matrices,
                });
            }
        }
    }
    out
}

/// Evaluates block `b` of `function` at reference points `points` (`[q][tdim]`) on the host in
/// `f64`, returning `[cell][point][block_comp][op_comp][part]`.
///
/// # Errors
///
/// Same as [`reference_evaluate_coefficients`].
pub fn reference_evaluate<G: DeviceGrid, T: FieldScalar<Real = G::F>>(
    function: &GridFunction<'_, G, T>,
    b: usize,
    points: &[f64],
    op: Op,
) -> Result<Vec<f64>> {
    reference_evaluate_coefficients(
        function.space(),
        function.coefficients(),
        T::PARTS,
        b,
        points,
        op,
    )
}

/// Evaluates block `b` of a coefficient vector (`parts = 1` real, `2` complex) on `space` at
/// reference points `points` (`[q][tdim]`) on the host in `f64`, returning
/// `[cell][point][block_comp][op_comp][part]`.
///
/// # Errors
///
/// Returns `GridError::SpaceMismatch` for invalid `(MapType, Op)`, `parts`, or out-of-range `b`,
/// `GridError::LengthMismatch` for malformed `points` or `coefficients`, or device errors.
pub fn reference_evaluate_coefficients<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    coefficients: &DeviceBuffer<G::F>,
    parts: usize,
    b: usize,
    points: &[f64],
    op: Op,
) -> Result<Vec<f64>> {
    if parts != 1 && parts != 2 {
        return Err(GridError::SpaceMismatch("parts must be 1 or 2"));
    }
    let (map_type, op_val_size) = validate_block_and_points(space, b, points, op)?;
    let (grid, td, gd) = (space.grid(), <G::TD as Dim>::N, <G::GD as Dim>::N);
    let (block_size, width) = (space.block_size(), space.block_size() * parts);
    let expected = space.index_map().num_local() * width;
    if coefficients.len() != expected {
        return Err(GridError::LengthMismatch {
            expected,
            found: coefficients.len(),
        });
    }
    let (num_cells, nq) = (
        grid.cell_blocks()[b].index_map.num_local(),
        points.len() / td,
    );
    if num_cells == 0 || nq == 0 {
        return Ok(Vec::new());
    }

    let dm = space.dofmap(b);
    let (el, dim) = (&dm.element, dm.element.dim());
    assert_eq!(dm.dofs.stride as usize, dim, "dofmap stride");
    let tab = el
        .tabulate(points, u32::from(op != Op::Value))
        .map_err(|_| GridError::SpaceMismatch("element tabulation failed"))?;
    let coeffs: Vec<f64> = coefficients
        .to_host()?
        .into_iter()
        .map(Real::widen)
        .collect();
    let dofs = dm.dofs.data.to_host()?;
    let signs = dm
        .signs
        .as_ref()
        .map(|s| Ok::<_, GridError>((s.stride as usize, s.data.to_host()?)))
        .transpose()?;
    let is_dense = space.continuity() == Continuity::Continuous
        && el.transformation_kind() == TransformationKind::Dense;
    assert_eq!(dm.dense_transforms, is_dense, "dense_transforms flag");
    let (perm_info, dense_subs) = if is_dense {
        let p = grid
            .permutation_info(b)
            .ok_or(GridError::SpaceMismatch("missing permutation_info"))?
            .to_host()?;
        (Some(p), build_dense_tables(el))
    } else {
        (None, Vec::new())
    };
    let needs_pinv = matches!(
        (map_type, op),
        (MapType::Identity, Op::Grad) | (MapType::CovariantPiola, Op::Value)
    );
    let needs_det_s = matches!(
        (map_type, op),
        (MapType::L2Piola, Op::Value)
            | (MapType::CovariantPiola, Op::Curl)
            | (MapType::ContravariantPiola, Op::Value | Op::Div)
    );
    let jac = ((map_type, op) != (MapType::Identity, Op::Value))
        .then(|| reference::jacobians(grid, b, points))
        .transpose()?;
    let flags = (needs_det_s && td == 2 && gd == 3)
        .then(|| grid.cell_blocks()[b].flags.to_host())
        .transpose()?;

    let mut out = Vec::with_capacity(num_cells * nq * block_size * op_val_size * parts);
    let mut e_local = vec![0.0; width * dim];
    let mut tmp = vec![0.0; dense_subs.iter().map(|s| s.slots.len()).max().unwrap_or(0)];
    let mut phys = [[0.0; 3]; 2];

    for c in 0..num_cells {
        for k in 0..dim {
            let d = dofs[c * dim + k] as usize;
            let sign = match &signs {
                Some((st, w)) if (w[c * st + k / 32] >> (k % 32)) & 1 != 0 => -1.0,
                _ => 1.0,
            };
            for col in 0..width {
                e_local[col * dim + k] = sign * coeffs[d * width + col];
            }
        }
        if let Some(perms) = &perm_info {
            for sub in &dense_subs {
                let mat = &sub.matrices[((perms[c] >> sub.shift) & sub.mask) as usize];
                let kf = sub.slots.len();
                for col in 0..width {
                    let base = col * dim;
                    for (i, &s) in sub.slots.iter().enumerate() {
                        tmp[i] = e_local[base + s];
                    }
                    for (i, &s) in sub.slots.iter().enumerate() {
                        e_local[base + s] = (0..kf).map(|j| mat[i * kf + j] * tmp[j]).sum();
                    }
                }
            }
        }
        let s_c = match &flags {
            Some(fl) if fl[c] & 1 != 0 => -1.0,
            _ => 1.0,
        };
        for q in 0..nq {
            let j_cq = jac
                .as_deref()
                .map(|j| &j[(c * nq + q) * td * gd..(c * nq + q + 1) * td * gd]);
            let k_cq = needs_pinv.then(|| reference::pinv_of(j_cq.unwrap(), td, gd));
            let det_s = if needs_det_s {
                reference::detj_of(j_cq.unwrap(), td, gd) * s_c
            } else {
                1.0
            };
            for bc in 0..block_size {
                for (part, p_out) in phys.iter_mut().enumerate().take(parts) {
                    let e_vec = &e_local[(bc * parts + part) * dim..(bc * parts + part + 1) * dim];
                    push_forward(
                        (map_type, op, td, gd),
                        (&tab, q, e_vec),
                        (j_cq, k_cq.as_deref(), det_s),
                        p_out,
                    );
                }
                for oc in 0..op_val_size {
                    for p_out in phys.iter().take(parts) {
                        out.push(p_out[oc]);
                    }
                }
            }
        }
    }
    Ok(out)
}

fn push_forward(
    (map_type, op, td, gd): (MapType, Op, usize, usize),
    (tab, q, e): (&ElementTabulation, usize, &[f64]),
    (j_cq, k_cq, det_s): (Option<&[f64]>, Option<&[f64]>, f64),
    out: &mut [f64; 3],
) {
    let (nq, dim, vs) = (tab.num_points, tab.dim, tab.value_size);
    let at = |deriv: usize, comp: usize| -> f64 {
        let base = (deriv * nq + q) * dim * vs;
        (0..dim)
            .map(|k| e[k] * tab.values[base + k * vs + comp])
            .sum()
    };
    match (map_type, op) {
        (MapType::Identity, Op::Value) => out[0] = at(0, 0),
        (MapType::L2Piola, Op::Value) => out[0] = at(0, 0) / det_s,
        (MapType::Identity, Op::Grad) | (MapType::CovariantPiola, Op::Value) => {
            let k = k_cq.unwrap();
            let v = [0, 1, 2].map(|t| {
                if t >= td {
                    0.0
                } else if op == Op::Grad {
                    at(1 + t, 0)
                } else {
                    at(0, t)
                }
            });
            for (g, dst) in out.iter_mut().enumerate().take(gd) {
                *dst = (0..td).map(|t| k[g * td + t] * v[t]).sum();
            }
        }
        (MapType::CovariantPiola, Op::Curl) if td == 2 => {
            out[0] = (at(1, 1) - at(2, 0)) / det_s;
        }
        (MapType::CovariantPiola, Op::Curl) => {
            let j = j_cq.unwrap();
            let r = [
                at(2, 2) - at(3, 1),
                at(3, 0) - at(1, 2),
                at(1, 1) - at(2, 0),
            ];
            for (g, dst) in out.iter_mut().enumerate().take(3) {
                *dst = (0..3).map(|t| j[t * 3 + g] * r[t]).sum::<f64>() / det_s;
            }
        }
        (MapType::ContravariantPiola, Op::Value) => {
            let j = j_cq.unwrap();
            let u = [0, 1, 2].map(|t| if t < td { at(0, t) } else { 0.0 });
            for (g, dst) in out.iter_mut().enumerate().take(gd) {
                *dst = (0..td).map(|t| j[t * gd + g] * u[t]).sum::<f64>() / det_s;
            }
        }
        (MapType::ContravariantPiola, Op::Div) => {
            out[0] = (0..td).map(|t| at(1 + t, t)).sum::<f64>() / det_s;
        }
        _ => unreachable!("validated by op_value_size"),
    }
}

fn raw_element_amplification(element: &Element, points: &[f64], nderivs: u32) -> f64 {
    let tab = element.tabulate(points, nderivs).expect("tabulate");
    let (nq, dim, vs) = (tab.num_points, tab.dim, tab.value_size);
    let derivs = if nderivs == 0 {
        0..1
    } else {
        1..(1 + tdim(element.key().cell))
    };
    let mut best = 0.0_f64;
    for d in derivs {
        for q in 0..nq {
            let base = (d * nq + q) * dim * vs;
            for c in 0..vs {
                best = best.max((0..dim).map(|k| tab.values[base + k * vs + c].abs()).sum());
            }
        }
    }
    best
}

/// Element-only section 16 amplification scale for evaluating `element` with `op` at `points`
/// (`[q][tdim]`): `max(1, A / A_ref)` for `Op::Value` (matching §16's physical-point scale), and
/// `max(1, A / A_ref) · max(1, dim / dim_ref)` for derivative operators (`Grad`, `Curl`, `Div`).
///
/// The reference element uses [`crate::reference::reference_degree`] (`4`, or `3` on pyramids) of
/// the same family and cell, with `Variant::Nodal(Equispaced)` for nodal `Lagrange` and
/// `Variant::Legendre` for `Lagrange(Legendre)`, `N1curl` and `RaviartThomas` (keeping the factor
/// `<= 1.01` at `p <= 4` on the reference cells; M15 short decision, 2026-12-07).
///
/// # Panics
///
/// Panics if `points.len()` is not a multiple of `tdim(element.key().cell)` or if `element`'s
/// reference-degree counterpart cannot be constructed.
pub fn element_tolerance_scale(element: &Element, points: &[f64], op: Op) -> f64 {
    if points.is_empty() {
        return 1.0;
    }
    let key = element.key();
    let variant = match (key.family, key.variant) {
        (Family::Lagrange, Variant::Nodal(_)) => Variant::Nodal(NodeFamily::Equispaced),
        (_, v) => v,
    };
    let ref_el = Element::get(ElementKey {
        family: key.family,
        cell: key.cell,
        degree: reference::reference_degree(key.cell),
        variant,
    })
    .expect("reference element");
    let nderivs = u32::from(op != Op::Value);
    let a = raw_element_amplification(element, points, nderivs);
    let a_ref = raw_element_amplification(&ref_el, points, nderivs);
    let amp_ratio = if a_ref > 0.0 {
        (a / a_ref).max(1.0)
    } else {
        1.0
    };
    if op == Op::Value {
        amp_ratio
    } else {
        amp_ratio * (element.dim() as f64 / ref_el.dim() as f64).max(1.0)
    }
}

/// Section 16 tolerance scale for evaluating block `b` of `space` with `op` at `points`:
/// [`element_tolerance_scale`] multiplied by the geometric factor scale of the push-forward
/// (`1.0` for `Identity` `Op::Value`; [`crate::reference::pinv_scale`] whenever `K` or `1 / det J`
/// enters, covering sheared-cell `det J` cancellation as well as `K`; M15 short decision,
/// 2026-12-07).
///
/// # Errors
///
/// Returns `GridError::SpaceMismatch` for invalid `(MapType, Op)` or out-of-range `b`,
/// `GridError::LengthMismatch` for malformed `points`, or device errors.
///
/// # Panics
///
/// Panics if [`element_tolerance_scale`] panics on the block's element (e.g. if its
/// reference-degree counterpart cannot be constructed).
pub fn function_tolerance_scale<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    points: &[f64],
    op: Op,
) -> Result<f64> {
    let (map_type, _) = validate_block_and_points(space, b, points, op)?;
    let grid = space.grid();
    if points.is_empty() || grid.cell_blocks()[b].index_map.num_local() == 0 {
        return Ok(1.0);
    }
    let geom_scale = if (map_type, op) == (MapType::Identity, Op::Value) {
        1.0
    } else {
        reference::pinv_scale(grid, b, points)?
    };
    Ok(element_tolerance_scale(&space.dofmap(b).element, points, op) * geom_scale)
}

/// Section 16 relative tolerance for evaluating block `b` of `space` with `op` at `points`, in
/// `G::F`'s precision (`scale · 1e-5` in `f32`, `scale · 1e-12` in `f64`).
///
/// # Errors
///
/// Same as [`function_tolerance_scale`].
///
/// # Panics
///
/// Same as [`function_tolerance_scale`], or if the resulting scale is non-finite (e.g. from a
/// singular reference Jacobian, via [`crate::reference::tolerance`]).
pub fn function_tolerance<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    points: &[f64],
    op: Op,
) -> Result<f64> {
    Ok(reference::tolerance::<G::F>(function_tolerance_scale(
        space, b, points, op,
    )?))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContinuityKind {
    ScalarValue,
    Tangential,
    NormalOrConormal,
}

type ContinuitySpec = (Family, Variant, ContinuityKind);

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalise(v: &mut [f64]) {
    let n = norm(v);
    assert!(n > 1e-12, "degenerate facet tangent or normal: |v| = {n:e}");
    v.iter_mut().for_each(|x| *x /= n);
}

/// Flat lifted 3×2 mixed triangle/quadrilateral surface at `z = 0.5` (`gdim = 3`, 6 triangles + 3
/// quads = 9 cells) for A6 mixed-orientation flat-surface conormal continuity (M12 G14).
fn flat_mixed_surface() -> HostMesh {
    let (nx, ny) = (3usize, 2usize);
    let vid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let nodes = (0..=ny)
        .flat_map(|j| (0..=nx).flat_map(move |i| [i as f64, j as f64, 0.5]))
        .collect();
    let (mut tris, mut quads) = (Vec::new(), Vec::new());
    for j in 0..ny {
        for i in 0..nx {
            let [v0, v1, v2, v3] = [vid(i, j), vid(i + 1, j), vid(i, j + 1), vid(i + 1, j + 1)];
            if (i + j) % 2 == 0 {
                quads.extend([v0, v1, v2, v3]);
            } else {
                tris.extend([v0, v1, v3, v0, v3, v2]);
            }
        }
    }
    let block = |cell, cells| HostBlock {
        cell,
        degree: 1,
        family: NodeFamily::Equispaced,
        cells,
        cell_ids: None,
    };
    HostMesh {
        gdim: 3,
        nodes,
        node_ids: None,
        blocks: vec![
            block(CellType::Triangle, tris),
            block(CellType::Quadrilateral, quads),
        ],
    }
}

/// Deterministic pseudo-random coefficient in `[-1.0, 1.0]` keyed by global DOF id `g`.
fn seed_dof_value(g: i64, seed: u64) -> f64 {
    let mut z = (g as u64).wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    2.0 * (((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) - 1.0
}

/// Builds a distributed `Mesh` with `GhostMode::SharedFacet`, clearing unused auto-generated
/// boundary tags (C26) and creating all `1..TD::N` entities plus `(TD - 1) -> TD` connectivity.
fn build_facet_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    host: &HostMesh,
) -> Mesh<F, TD, GD, C> {
    let mut chunk = host.chunk(comm.rank(), comm.size());
    chunk.tags.clear();
    chunk.tag_names.clear();
    let mut mesh = chunk
        .builder::<F, TD, GD>(client)
        .unwrap()
        .ghosts(GhostMode::SharedFacet)
        .build_on(comm.clone())
        .unwrap();
    for d in 1..TD::N {
        mesh.create_entities(d).unwrap();
    }
    mesh.create_connectivity(TD::N - 1, TD::N).unwrap();
    mesh
}

/// Populates owned DOFs deterministically from their global DOF numbers, fills ghosts with a
/// poison sentinel, and runs `update_ghosts()` so cross-rank facets verify halo propagation too.
fn make_distributed_function<'a, G: DeviceGrid>(
    space: &'a FunctionSpace<'a, G>,
    seed: u64,
) -> GridFunction<'a, G, G::F>
where
    G::F: FieldScalar<Real = G::F>,
{
    let im = space.index_map();
    let (owned, local, begin) = (im.num_owned(), im.num_local(), im.owned_range().0);
    let mut host = vec![G::F::narrow(1.0e6); local];
    for (i, dst) in host[..owned].iter_mut().enumerate() {
        *dst = G::F::narrow(seed_dof_value(begin + i as i64, seed));
    }
    let buf = DeviceBuffer::from_host(space.grid().client(), &host).unwrap();
    let mut u = GridFunction::from_coefficients(space, buf).unwrap();
    u.update_ghosts().unwrap();
    u
}

fn edge_unit_tangent(ct: CellType, lf: usize, j: &[f64], gd: usize) -> Vec<f64> {
    let (ev, v) = (sub_entities(ct, 1)[lf], vertices(ct));
    let dt = [v[ev[1]][0] - v[ev[0]][0], v[ev[1]][1] - v[ev[0]][1]];
    let mut t: Vec<f64> = (0..gd).map(|g| j[g] * dt[0] + j[gd + g] * dt[1]).collect();
    normalise(&mut t);
    t
}

fn codim0_facet_normal(j: &[f64], n_ref: &[f64], td: usize) -> Vec<f64> {
    let k = reference::pinv_of(j, td, td);
    let mut n: Vec<f64> = (0..td)
        .map(|g| (0..td).map(|t| k[g * td + t] * n_ref[t]).sum())
        .collect();
    normalise(&mut n);
    n
}

fn surface_oriented_normal(j: &[f64], flag: u32) -> [f64; 3] {
    let mut raw = cross3([j[0], j[1], j[2]], [j[3], j[4], j[5]]);
    let s = if flag & 1 != 0 { -1.0 } else { 1.0 };
    normalise(&mut raw);
    raw.map(|x| x * s)
}

fn facet_jump(
    kind: ContinuityKind,
    (td, gd): (usize, usize),
    (u0, u1): (&[f64], &[f64]),
    (ct0, lf0, n_ref0): (CellType, usize, &[f64]),
    (j0, j1): (Option<&[f64]>, Option<&[f64]>),
    (fl0, fl1): (u32, u32),
) -> (f64, f64) {
    match kind {
        ContinuityKind::ScalarValue => (u0[0].abs().max(u1[0].abs()), (u0[0] - u1[0]).abs()),
        ContinuityKind::Tangential if td == 2 => {
            let tau = edge_unit_tangent(ct0, lf0, j0.unwrap(), gd);
            let (v0, v1) = (dot(u0, &tau), dot(u1, &tau));
            (v0.abs().max(v1.abs()), (v0 - v1).abs())
        }
        ContinuityKind::Tangential => {
            let n = codim0_facet_normal(j0.unwrap(), n_ref0, td);
            let (un0, un1) = (dot(u0, &n), dot(u1, &n));
            let t0 = [0, 1, 2].map(|g| u0[g] - un0 * n[g]);
            let diff = [0, 1, 2].map(|g| (u0[g] - u1[g]) - (un0 - un1) * n[g]);
            (norm(&t0), norm(&diff))
        }
        ContinuityKind::NormalOrConormal if td == gd => {
            let n = codim0_facet_normal(j0.unwrap(), n_ref0, td);
            let (v0, v1) = (dot(u0, &n), dot(u1, &n));
            (v0.abs().max(v1.abs()), (v0 - v1).abs())
        }
        ContinuityKind::NormalOrConormal => {
            let tau = edge_unit_tangent(ct0, lf0, j0.unwrap(), gd);
            let t3 = [tau[0], tau[1], tau[2]];
            let nu0 = cross3(surface_oriented_normal(j0.unwrap(), fl0), t3);
            let nu1 = cross3(surface_oriented_normal(j1.unwrap(), fl1), t3);
            let (v0, v1) = (dot(u0, &nu0), dot(u1, &nu1));
            (v0.abs().max(v1.abs()), (v0 - v1).abs())
        }
    }
}

fn check_continuity_mesh_with<F, TD, GD, C, Eval>(
    comm: &C,
    mesh: &Mesh<F, TD, GD, C>,
    (name, host, expect_mixed): (&str, &HostMesh, bool),
    (family, variant, kind): ContinuitySpec,
    degrees: &[u32],
    eval: Eval,
) where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
    Eval: Fn(&GridFunction<'_, Mesh<F, TD, GD, C>, F>, &FacetQuadRule<F, TD>) -> Vec<Vec<f64>>,
{
    let (client, td, gd) = (mesh.client(), TD::N, GD::N);
    let base_tol = if size_of::<F>() == 4 {
        TOL_F32
    } else {
        TOL_F64
    };
    let topo = FacetTopology::of(mesh);
    let cbs = mesh.cell_blocks();
    let flags: Vec<_> = cbs.iter().map(|cb| cb.flags.to_host().unwrap()).collect();
    let owned_cells: Vec<usize> = cbs.iter().map(|cb| cb.index_map.num_owned()).collect();
    let cell_types: Vec<TD::Cell> = cbs.iter().map(|cb| cb.cell).collect();
    let expected_int = expected_interior_facets(host, td);
    assert!(expected_int > 0, "{name}: mesh has no interior facets");
    if expect_mixed {
        let (flip, unflip) = flags
            .iter()
            .zip(&owned_cells)
            .fold((0u64, 0u64), |acc, (fl, &n)| {
                fl[..n].iter().fold(acc, |(a, b), &w| {
                    (a + u64::from(w & 1 != 0), b + u64::from(w & 1 == 0))
                })
            });
        assert!(
            comm.sum(flip) > 0 && comm.sum(unflip) > 0,
            "{name}: need mixed flags"
        );
    }

    for &p in degrees {
        let ef = ElementFamily {
            family,
            degree: p,
            variant,
            map: None,
        };
        let sp = FunctionSpace::new(mesh, ef, Continuity::Continuous, &[]).unwrap();
        if matches!(family, Family::N1curl | Family::RaviartThomas) && p >= 2 {
            let tet_ok = (0..cbs.len())
                .filter(|&b| Into::<CellType>::into(cbs[b].cell) == CellType::Tetrahedron)
                .all(|b| sp.dofmap(b).dense_transforms);
            assert!(
                tet_ok,
                "{name} {family:?} p={p}: expected dense_transforms on Tetrahedron"
            );
        }
        let u = make_distributed_function(&sp, u64::from(p) * 31 + td as u64 * 7 + gd as u64);
        let rdeg = if p <= 2 { 3 } else { 5 };
        let frule = FacetQuadRule::<F, TD>::new(client, &cell_types, rdeg, QuadratureType::Default)
            .unwrap();
        let vals = eval(&u, &frule);
        let comps = if kind == ContinuityKind::ScalarValue {
            1
        } else {
            gd
        };
        // Unscaled 1e-12 in f64 (A4–A6) and 1e-5 in f32 for p <= 4; §16 element scaling for f32 p > 4.
        let elem_scales: Vec<f64> = (0..cbs.len())
            .map(|b| {
                if size_of::<F>() == 4 && p > 4 {
                    let pts = frule.get(cbs[b].cell).unwrap().points().points();
                    element_tolerance_scale(&sp.dofmap(b).element, pts, Op::Value)
                } else {
                    1.0
                }
            })
            .collect();
        let jacs: Option<Vec<Vec<f64>>> = (kind != ContinuityKind::ScalarValue).then(|| {
            (0..cbs.len())
                .map(|b| {
                    let pts = frule.get(cbs[b].cell).unwrap().points().points();
                    reference::jacobians(mesh, b, pts).unwrap()
                })
                .collect()
        });

        let (mut cross_rank, mut mixed_orient, mut max_sig) = (0u64, 0u64, 0.0_f64);
        let owned_int =
            topo.for_each_owned_interior(mesh, name, &frule, rdeg, |f_flat, nq, s0, s1| {
                let (b0, c0, b1, c1) = (s0.block, s0.cell, s1.block, s1.cell);
                cross_rank += u64::from(c0 >= owned_cells[b0] || c1 >= owned_cells[b1]);
                mixed_orient += u64::from((flags[b0][c0] & 1) != (flags[b1][c1] & 1));
                let (n0, n1) = (s0.fps.points().len(), s1.fps.points().len());
                let tol = base_tol * elem_scales[b0].max(elem_scales[b1]);
                for q in 0..nq {
                    let (pt0, pt1) = (
                        s0.offset + s0.perm[q] as usize,
                        s1.offset + s1.perm[q] as usize,
                    );
                    let (i0, i1) = (c0 * n0 + pt0, c1 * n1 + pt1);
                    let u0 = &vals[b0][i0 * comps..(i0 + 1) * comps];
                    let u1 = &vals[b1][i1 * comps..(i1 + 1) * comps];
                    let j0 = jacs
                        .as_deref()
                        .map(|js| &js[b0][i0 * td * gd..(i0 + 1) * td * gd]);
                    let j1 = jacs
                        .as_deref()
                        .map(|js| &js[b1][i1 * td * gd..(i1 + 1) * td * gd]);
                    let (sig, err) = facet_jump(
                        kind,
                        (td, gd),
                        (u0, u1),
                        (s0.cell_type, s0.local_facet, s0.fps.reference_normal(pt0)),
                        (j0, j1),
                        (flags[b0][c0], flags[b1][c1]),
                    );
                    let scale = norm(u0).max(norm(u1)).max(1.0);
                    max_sig = max_sig.max(sig);
                    assert!(
                        err <= tol * scale,
                        "{name} {family:?} p={p} r={} f={f_flat} q={q}: {err:.3e} > {:.3e}",
                        comm.rank(),
                        tol * scale
                    );
                }
            });
        assert_eq!(
            comm.sum(owned_int),
            expected_int,
            "{name} {family:?} p={p}: interior facets"
        );
        assert!(
            comm.size() == 1 || comm.sum(cross_rank) > 0,
            "{name} {family:?} p={p}: cross-rank"
        );
        assert!(
            !expect_mixed || comm.sum(mixed_orient) > 0,
            "{name} {family:?} p={p}: mixed flags"
        );
        assert!(
            comm.max(max_sig) > 1e-3,
            "{name} {family:?} p={p}: near-zero signal {max_sig:.3e}"
        );
    }
}

fn eval_device_facets<F, TD, GD, C>(
    u: &GridFunction<'_, Mesh<F, TD, GD, C>, F>,
    frule: &FacetQuadRule<F, TD>,
) -> Vec<Vec<f64>>
where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let fields = u.evaluate_facets(frule, Op::Value).unwrap();
    (0..fields.num_blocks())
        .map(|b| {
            fields
                .to_host_cell_major(b)
                .unwrap()
                .into_iter()
                .map(Real::widen)
                .collect()
        })
        .collect()
}

const LAG_SPEC: ContinuitySpec = (
    Family::Lagrange,
    Variant::Nodal(NodeFamily::Equispaced),
    ContinuityKind::ScalarValue,
);
const N1C_SPEC: ContinuitySpec = (
    Family::N1curl,
    Variant::Legendre,
    ContinuityKind::Tangential,
);
const RT_SPEC: ContinuitySpec = (
    Family::RaviartThomas,
    Variant::Legendre,
    ContinuityKind::NormalOrConormal,
);
const P3: &[u32] = &[1, 2, 3];
const P5: &[u32] = &[1, 2, 3, 4, 5];
const P6: &[u32] = &[1, 2, 3, 4, 5, 6];

fn sq(c: Cell2, seed: u64) -> HostMesh {
    with_permuted_vertices(&square_box(c, 3, 1), seed)
}

fn cb(c: Cell3, seed: u64) -> HostMesh {
    with_permuted_vertices(&cube_box(c, 2, 1), seed)
}

fn pm(h: HostMesh, seed: u64) -> HostMesh {
    with_permuted_vertices(&h, seed)
}

fn run_continuity_family<C: Comm>(
    comm: &C,
    client: &Client,
    spec: ContinuitySpec,
    d2: &[(&str, HostMesh, &[u32])],
    surf: &[(&str, HostMesh, Option<OrientationRule>, &[u32])],
    d3: &[(&str, HostMesh, &[u32])],
) {
    macro_rules! run {
        ($f:ty) => {
            for (name, h, degs) in d2 {
                let m = build_facet_mesh::<$f, D2, D2, C>(comm, client, h);
                check_continuity_mesh_with(
                    comm,
                    &m,
                    (name, h, false),
                    spec,
                    degs,
                    eval_device_facets,
                );
            }
            for (name, h, orient, degs) in surf {
                let mut m = build_facet_mesh::<$f, D2, D3, C>(comm, client, h);
                if let Some(r) = *orient {
                    m.orient(r).unwrap();
                }
                let mixed = orient.is_some();
                check_continuity_mesh_with(
                    comm,
                    &m,
                    (name, h, mixed),
                    spec,
                    degs,
                    eval_device_facets,
                );
            }
            for (name, h, degs) in d3 {
                let m = build_facet_mesh::<$f, D3, D3, C>(comm, client, h);
                check_continuity_mesh_with(
                    comm,
                    &m,
                    (name, h, false),
                    spec,
                    degs,
                    eval_device_facets,
                );
            }
        };
    }
    run!(f32);
    if supports::<f64>(client) {
        run!(f64);
    }
}

/// M15 A4: Lagrange value continuity across interior facets on randomly permuted meshes (`p = 1..=6`,
/// pyramids and `mixed_box` `p = 1..=3`, including curved degree-2 `mixed_surface` and `sphere`),
/// generic over `Comm` (1–4 ranks).
pub fn check_lagrange_continuity<C: Comm>(comm: &C, client: &Client) {
    let d2 = [
        ("tri_box", sq(Cell2::Triangle, 101), P6),
        ("quad_box", sq(Cell2::Quadrilateral, 103), P6),
    ];
    let surf = [
        ("mixed_surface", pm(mixed_surface(1, 2), 107), None, P6),
        ("sphere", pm(sphere(0, 2), 109), None, P6),
    ];
    let d3 = [
        ("tet_box", cb(Cell3::Tetrahedron, 113), P6),
        ("hex_box", cb(Cell3::Hexahedron, 127), P6),
        ("prism_box", cb(Cell3::Prism, 131), P6),
        ("pyramid_box", cb(Cell3::Pyramid, 137), P3),
        ("mixed_box", pm(mixed_box(2, 1), 139), P3),
    ];
    run_continuity_family(comm, client, LAG_SPEC, &d2, &surf, &d3);
}

/// M15 A5: N1curl tangential continuity across interior facets on randomly permuted meshes
/// (`p = 1..=6`; curved degree-2 surfaces; tetrahedra `p = 1..=5` exercising dense triangular-face
/// transforms at `p = 2..=5`), generic over `Comm` (1–4 ranks).
pub fn check_n1curl_continuity<C: Comm>(comm: &C, client: &Client) {
    let d2 = [
        ("tri_box", sq(Cell2::Triangle, 211), P6),
        ("quad_box", sq(Cell2::Quadrilateral, 223), P6),
    ];
    let surf = [
        ("mixed_surface", pm(mixed_surface(1, 2), 227), None, P6),
        ("sphere", pm(sphere(0, 2), 229), None, P6),
    ];
    let d3 = [
        ("tet_box", cb(Cell3::Tetrahedron, 233), P5),
        ("hex_box", cb(Cell3::Hexahedron, 239), P6),
    ];
    run_continuity_family(comm, client, N1C_SPEC, &d2, &surf, &d3);
}

/// M15 A6: Raviart–Thomas normal continuity on 2D/3D meshes and oriented in-plane conormal
/// continuity on randomly permuted 3D surface meshes (flat lifted mixed surface plus curved
/// degree-2 `mixed_surface` and `sphere`, closing M12 G14, ADR-0087) for `p = 1..=6`, generic over
/// `Comm` (1–4 ranks).
pub fn check_rt_continuity<C: Comm>(comm: &C, client: &Client) {
    let d2 = [
        ("tri_box", sq(Cell2::Triangle, 307), P6),
        ("quad_box", sq(Cell2::Quadrilateral, 311), P6),
    ];
    let away = Some(OrientationRule::AwayFrom([1.5, 1.0, -2.0]));
    let out = Some(OrientationRule::Outward);
    let surf = [
        (
            "flat_mixed_surface",
            pm(flat_mixed_surface(), 313),
            away,
            P6,
        ),
        ("mixed_surface", pm(mixed_surface(1, 2), 317), out, P6),
        ("sphere", pm(sphere(0, 2), 331), out, P6),
    ];
    let d3 = [
        ("tet_box", cb(Cell3::Tetrahedron, 337), P6),
        ("hex_box", cb(Cell3::Hexahedron, 347), P6),
    ];
    run_continuity_family(comm, client, RT_SPEC, &d2, &surf, &d3);
}

#[cfg(test)]
mod tests {
    use cubecl::prelude::Client;
    use num_complex::Complex;
    use tetraloma::{
        Cell2, Cell3, Continuity, D1, D2, D3, ElementFamily, EmbeddedIn, Mesh, MeshBuilder,
        OrientationRule, PlanarMesh, TopoDim,
    };
    use tetraloma_refcell::{DenseLu, gauss_rule};

    use super::*;
    use crate::{
        cube_box, interval_box, mixed_surface, square_box, supports, test_client,
        with_permuted_vertices,
    };

    fn lag(degree: u32, map: Option<MapType>) -> ElementFamily {
        let variant = Variant::Nodal(NodeFamily::Equispaced);
        ElementFamily {
            family: Family::Lagrange,
            degree,
            variant,
            map,
        }
    }

    fn vec_ef(family: Family, degree: u32) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant: Variant::Legendre,
            map: None,
        }
    }

    fn check_eval<G: DeviceGrid, T: FieldScalar<Real = G::F>>(
        u: &GridFunction<'_, G, T>,
        b: usize,
        q: &[f64],
        op: Op,
        want: &[f64],
    ) {
        let got = reference_evaluate(u, b, q, op).unwrap();
        let (err, tol) = (
            reference::rel_err(&got, want),
            reference::tolerance::<G::F>(1.0),
        );
        assert!(err <= tol, "{op:?}: rel_err {err:e} > {tol:e}");
    }

    fn run_both(f32_fn: impl Fn(&Client), f64_fn: impl Fn(&Client)) {
        let client = test_client();
        f32_fn(&client);
        if supports::<f64>(&client) {
            f64_fn(&client);
        }
    }

    fn interp_real<'a, F: Real + FieldScalar<Real = F>, TD, GD>(
        space: &'a FunctionSpace<'a, Mesh<F, TD, GD>>,
        f: impl Fn(&[f64]) -> Vec<f64>,
    ) -> GridFunction<'a, Mesh<F, TD, GD>, F>
    where
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let (grid, td, gd) = (space.grid(), TD::N, GD::N);
        let n_dofs = space.index_map().num_local();
        let (mut coeffs, mut seen) = (vec![0.0; n_dofs], vec![false; n_dofs]);
        for b in 0..grid.cell_blocks().len() {
            let dm = space.dofmap(b);
            let (el, mt) = (
                &dm.element,
                space.family().map.unwrap_or_else(|| dm.element.map_type()),
            );
            let (dim, vs) = (el.dim(), el.reference_value_size());
            let dofs = dm.dofs.data.to_host().unwrap();
            let signs = dm
                .signs
                .as_ref()
                .map(|s| (s.stride as usize, s.data.to_host().unwrap()));
            let flags = grid.cell_blocks()[b].flags.to_host().unwrap();
            let (perms, subs) = if dm.dense_transforms {
                (
                    Some(grid.permutation_info(b).unwrap().to_host().unwrap()),
                    build_dense_tables(el),
                )
            } else {
                (None, Vec::new())
            };
            let (pts, imat) = (el.interpolation_points(), el.interpolation_matrix());
            let m = pts.len() / td;
            let phys = reference::points(grid, b, pts).unwrap();
            let jac = reference::jacobians(grid, b, pts).unwrap();
            for (c, &fl) in flags.iter().enumerate() {
                let s_c = if td == 2 && gd == 3 && (fl & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                let mut u_hat = vec![0.0; m * vs];
                for q in 0..m {
                    let x = &phys[(c * m + q) * gd..(c * m + q + 1) * gd];
                    let j = &jac[(c * m + q) * td * gd..(c * m + q + 1) * td * gd];
                    let (u, det_s) = (f(x), reference::detj_of(j, td, gd) * s_c);
                    match mt {
                        MapType::Identity => u_hat[q] = u[0],
                        MapType::L2Piola => u_hat[q] = det_s * u[0],
                        MapType::CovariantPiola => {
                            for t in 0..td {
                                u_hat[q * td + t] = (0..gd).map(|g| j[t * gd + g] * u[g]).sum();
                            }
                        }
                        MapType::ContravariantPiola => {
                            let km = reference::pinv_of(j, td, gd);
                            for t in 0..td {
                                u_hat[q * td + t] =
                                    det_s * (0..gd).map(|g| km[g * td + t] * u[g]).sum::<f64>();
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                let mut eloc: Vec<f64> = (0..dim)
                    .map(|k| (0..m * vs).map(|j| imat[k * m * vs + j] * u_hat[j]).sum())
                    .collect();
                if let Some(perms) = &perms {
                    for sub in &subs {
                        let mat = &sub.matrices[((perms[c] >> sub.shift) & sub.mask) as usize];
                        let lu = DenseLu::factor(mat.clone(), sub.slots.len()).unwrap();
                        let mut rhs: Vec<f64> = sub.slots.iter().map(|&s| eloc[s]).collect();
                        lu.solve(&mut rhs, 1);
                        for (&s, v) in sub.slots.iter().zip(rhs) {
                            eloc[s] = v;
                        }
                    }
                }
                for (k, &val) in eloc.iter().enumerate() {
                    let sign = match &signs {
                        Some((st, w)) if (w[c * st + k / 32] >> (k % 32)) & 1 != 0 => -1.0,
                        _ => 1.0,
                    };
                    let (d, gv) = (dofs[c * dim + k] as usize, sign * val);
                    if seen[d] {
                        assert!(
                            (coeffs[d] - gv).abs() < 1e-12,
                            "DOF {d}: {} vs {gv}",
                            coeffs[d]
                        );
                    } else {
                        (coeffs[d], seen[d]) = (gv, true);
                    }
                }
            }
        }
        let narrowed: Vec<F> = coeffs.into_iter().map(F::narrow).collect();
        let buf = DeviceBuffer::from_host(grid.client(), &narrowed).unwrap();
        GridFunction::from_coefficients(space, buf).unwrap()
    }

    #[test]
    fn invalid_map_op_and_empty_inputs() {
        for (mt, op, td, gd, want) in [
            (MapType::Identity, Op::Value, 2, 3, 1),
            (MapType::Identity, Op::Grad, 2, 3, 3),
            (MapType::L2Piola, Op::Value, 2, 3, 1),
            (MapType::CovariantPiola, Op::Value, 2, 3, 3),
            (MapType::CovariantPiola, Op::Curl, 2, 2, 1),
            (MapType::CovariantPiola, Op::Curl, 2, 3, 1),
            (MapType::CovariantPiola, Op::Curl, 3, 3, 3),
            (MapType::ContravariantPiola, Op::Value, 2, 3, 3),
            (MapType::ContravariantPiola, Op::Div, 3, 3, 1),
        ] {
            assert_eq!(op_value_size(mt, op, td, gd).unwrap(), want);
        }
        for (mt, op, td, gd) in [
            (MapType::Identity, Op::Curl, 2, 2),
            (MapType::Identity, Op::Div, 3, 3),
            (MapType::L2Piola, Op::Grad, 2, 2),
            (MapType::CovariantPiola, Op::Grad, 2, 2),
            (MapType::CovariantPiola, Op::Div, 3, 3),
            (MapType::CovariantPiola, Op::Curl, 1, 1),
            (MapType::ContravariantPiola, Op::Grad, 2, 2),
            (MapType::ContravariantPiola, Op::Curl, 3, 3),
        ] {
            assert!(matches!(
                op_value_size(mt, op, td, gd),
                Err(GridError::SpaceMismatch(_))
            ));
        }

        let client = test_client();
        let mesh = square_box(Cell2::Triangle, 1, 1)
            .build::<f32, D2, D2>(&client)
            .unwrap();
        let sp = FunctionSpace::new(&mesh, lag(1, None), Continuity::Continuous, &[]).unwrap();
        let u = GridFunction::<_, f32>::zeros(&sp).unwrap();
        assert!(matches!(
            reference_evaluate(&u, 0, &[0.2, 0.3], Op::Curl),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            reference_evaluate(&u, 1, &[0.2, 0.3], Op::Value),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            reference_evaluate(&u, 0, &[0.2], Op::Value),
            Err(GridError::LengthMismatch { .. })
        ));
        assert!(
            reference_evaluate(&u, 0, &[], Op::Value)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            reference_evaluate_coefficients(&sp, u.coefficients(), 0, 0, &[0.2, 0.3], Op::Value),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            reference_evaluate_coefficients(&sp, u.coefficients(), 3, 0, &[0.2, 0.3], Op::Value),
            Err(GridError::SpaceMismatch(_))
        ));
        let short = DeviceBuffer::<f32>::zeros(&client, 1).unwrap();
        assert!(matches!(
            reference_evaluate_coefficients(&sp, &short, 1, 0, &[0.2, 0.3], Op::Value),
            Err(GridError::LengthMismatch { .. })
        ));
        let empty: PlanarMesh<f32> = MeshBuilder::new(&client).build().unwrap();
        let sp_e = FunctionSpace::new(&empty, lag(1, None), Continuity::Continuous, &[]).unwrap();
        let u_e = GridFunction::<_, f32>::zeros(&sp_e).unwrap();
        assert!(matches!(
            reference_evaluate(&u_e, 0, &[0.2, 0.3], Op::Value),
            Err(GridError::SpaceMismatch(_))
        ));
    }

    fn check_lagrange_and_geometry<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let mut mesh = square_box(Cell2::Triangle, 2, 2)
            .perturbed(0.05)
            .build::<F, D2, D2>(client)
            .unwrap();
        let p2 = lag(2, None);
        mesh.create_entities_for(&p2, Continuity::Continuous)
            .unwrap();
        let sp = FunctionSpace::new(&mesh, p2, Continuity::Continuous, &[2]).unwrap();
        let eval_u = |x: f64, y: f64| {
            [
                [1.0 + 2.0 * x - 3.0 * y, -0.5 + x + 2.0 * y],
                [0.25 - x + 4.0 * y, 3.0 - 2.0 * x + y],
            ]
        };
        let grad_ex = [[[2.0, 1.0], [-3.0, 2.0]], [[-1.0, -2.0], [4.0, 1.0]]];
        let dm = sp.dofmap(0);
        let dofs = dm.dofs.data.to_host().unwrap();
        let x_n = reference::points(&mesh, 0, dm.element.interpolation_points()).unwrap();
        let mut coeffs = vec![F::narrow(0.0); sp.index_map().num_local() * 4];
        for (i, &[x, y]) in x_n.as_chunks::<2>().0.iter().enumerate() {
            let (d, u) = (dofs[i] as usize, eval_u(x, y));
            for (j, v) in [u[0][0], u[0][1], u[1][0], u[1][1]].into_iter().enumerate() {
                coeffs[d * 4 + j] = F::narrow(v);
            }
        }
        let buf = DeviceBuffer::from_host(client, &coeffs).unwrap();
        let u = GridFunction::<_, Complex<F>>::from_coefficients(&sp, buf).unwrap();
        let qpts = gauss_rule(CellType::Triangle, 4).points;
        let xq = reference::points(&mesh, 0, &qpts).unwrap();
        let (mut wv, mut wg) = (Vec::new(), Vec::new());
        for &[x, y] in xq.as_chunks::<2>().0 {
            let u_ex = eval_u(x, y);
            for (bc, g_bc) in grad_ex.iter().enumerate() {
                wv.extend(u_ex[bc]);
                for g_oc in g_bc {
                    wg.extend(g_oc);
                }
            }
        }
        check_eval(&u, 0, &qpts, Op::Value, &wv);
        check_eval(&u, 0, &qpts, Op::Grad, &wg);

        let gsp = FunctionSpace::geometry(&mesh).unwrap();
        let gv =
            reference_evaluate_coefficients(&gsp, mesh.nodes(), 1, 0, &qpts, Op::Value).unwrap();
        let origin = mesh.origin();
        let wg_x: Vec<f64> = xq
            .iter()
            .enumerate()
            .map(|(i, &x)| x - origin[i % 2])
            .collect();
        assert!(reference::rel_err(&gv, &wg_x) <= reference::tolerance::<F>(1.0));

        // Embedded 1D curve in 3D: tangential gradient of a·x is (a·t) t.
        let (t_dir, a_vec) = ([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], [2.0, -1.0, 3.0]);
        let a_dot_t: f64 = a_vec.iter().zip(t_dir).map(|(a, t)| a * t).sum();
        let curve = interval_box(3, 1)
            .mapped(3, |x| {
                vec![t_dir[0] * x[0], t_dir[1] * x[0], t_dir[2] * x[0]]
            })
            .build::<F, D1, D3>(client)
            .unwrap();
        let sp_c = FunctionSpace::new(&curve, lag(1, None), Continuity::Continuous, &[]).unwrap();
        let f_c = |x: &[f64]| vec![0.5 + a_vec[0] * x[0] + a_vec[1] * x[1] + a_vec[2] * x[2]];
        let u_c = interp_real(&sp_c, f_c);
        let q1 = gauss_rule(CellType::Interval, 2).points;
        let x1 = reference::points(&curve, 0, &q1).unwrap();
        let wcv: Vec<f64> = x1.as_chunks::<3>().0.iter().map(|x| f_c(x)[0]).collect();
        let wcg: Vec<f64> = (0..wcv.len())
            .flat_map(|_| t_dir.map(|t| a_dot_t * t))
            .collect();
        check_eval(&u_c, 0, &q1, Op::Value, &wcv);
        check_eval(&u_c, 0, &q1, Op::Grad, &wcg);

        // Tilted 2D surface in 3D: tangential surface gradient of a·x is a - (a·n) n.
        let n_s = [0.0, -0.6, 0.8];
        let a_dot_n: f64 = a_vec.iter().zip(n_s).map(|(a, n)| a * n).sum();
        let surf_grad = [
            a_vec[0] - a_dot_n * n_s[0],
            a_vec[1] - a_dot_n * n_s[1],
            a_vec[2] - a_dot_n * n_s[2],
        ];
        let surf = square_box(Cell2::Triangle, 1, 1)
            .mapped(3, |x| vec![x[0], 0.8 * x[1], 0.6 * x[1]])
            .build::<F, D2, D3>(client)
            .unwrap();
        let sp_s = FunctionSpace::new(&surf, lag(1, None), Continuity::Continuous, &[]).unwrap();
        let u_s = interp_real(&sp_s, f_c);
        let q2 = gauss_rule(CellType::Triangle, 2).points;
        let x2 = reference::points(&surf, 0, &q2).unwrap();
        let wsv: Vec<f64> = x2.as_chunks::<3>().0.iter().map(|x| f_c(x)[0]).collect();
        let wsg: Vec<f64> = (0..wsv.len()).flat_map(|_| surf_grad).collect();
        check_eval(&u_s, 0, &q2, Op::Value, &wsv);
        check_eval(&u_s, 0, &q2, Op::Grad, &wsg);
    }

    #[test]
    fn lagrange_complex_curved_geometry_and_curve_grad() {
        run_both(
            check_lagrange_and_geometry::<f32>,
            check_lagrange_and_geometry::<f64>,
        );
    }

    fn check_piola_and_dense_transforms<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let dg1 = lag(1, Some(MapType::L2Piola));
        let mut m2 = with_permuted_vertices(&square_box(Cell2::Triangle, 2, 1), 17)
            .mapped(2, |x| vec![2.5 * x[0], 3.0 * x[1]])
            .build::<F, D2, D2>(client)
            .unwrap();
        let sp_l2 = FunctionSpace::new(&m2, dg1, Continuity::Discontinuous, &[]).unwrap();
        let f_l2 = |x: &[f64]| vec![0.7 + 1.2 * x[0] - 0.5 * x[1]];
        let u_l2 = interp_real(&sp_l2, f_l2);
        let q2 = gauss_rule(CellType::Triangle, 2).points;
        let dets = reference::detj(&m2, 0, &q2).unwrap();
        assert!(dets.iter().any(|&d| d < 0.0) && dets.iter().any(|&d| d > 0.0));
        let x2 = reference::points(&m2, 0, &q2).unwrap();
        let w_l2: Vec<f64> = x2.as_chunks::<2>().0.iter().map(|x| f_l2(x)[0]).collect();
        check_eval(&u_l2, 0, &q2, Op::Value, &w_l2);
        // Independent planar all-ones L2Piola check verifies signed det J directly (catches |det J|).
        let ones_m2 = vec![F::narrow(1.0); sp_l2.index_map().num_local()];
        let u_l2_one = GridFunction::<_, F>::from_coefficients(
            &sp_l2,
            DeviceBuffer::from_host(client, &ones_m2).unwrap(),
        )
        .unwrap();
        let want_inv_det: Vec<f64> = dets.iter().map(|&d| 1.0 / d).collect();
        check_eval(&u_l2_one, 0, &q2, Op::Value, &want_inv_det);

        // 2D planar (TD = GD = 2) N1curl Value and scalar Curl (rot).
        let n1_2d = vec_ef(Family::N1curl, 1);
        m2.create_entities_for(&n1_2d, Continuity::Continuous)
            .unwrap();
        let sp_2d = FunctionSpace::new(&m2, n1_2d, Continuity::Continuous, &[]).unwrap();
        let f_2d = |x: &[f64]| vec![1.3 - 0.7 * x[1], -0.4 + 0.7 * x[0]];
        let u_2d = interp_real(&sp_2d, f_2d);
        let w_2d: Vec<f64> = x2.as_chunks::<2>().0.iter().flat_map(|x| f_2d(x)).collect();
        check_eval(&u_2d, 0, &q2, Op::Value, &w_2d);
        check_eval(&u_2d, 0, &q2, Op::Curl, &vec![1.4; x2.len() / 2]);

        let mut ms = with_permuted_vertices(&mixed_surface(1, 1), 23)
            .build::<F, D2, D3>(client)
            .unwrap();
        ms.orient(OrientationRule::Outward).unwrap();
        let sp_ms = FunctionSpace::new(&ms, dg1, Continuity::Discontinuous, &[]).unwrap();
        let ones = vec![F::narrow(1.0); sp_ms.index_map().num_local()];
        let buf = DeviceBuffer::from_host(client, &ones).unwrap();
        let u_ms = GridFunction::<_, F>::from_coefficients(&sp_ms, buf).unwrap();
        let (mut flip, mut unflip) = (false, false);
        for b in 0..ms.cell_blocks().len() {
            let q = gauss_rule(ms.cell_blocks()[b].cell.into(), 2).points;
            let (det, nq) = (reference::detj(&ms, b, &q).unwrap(), q.len() / 2);
            let mut want = Vec::with_capacity(det.len());
            for (c, &fl) in ms.cell_blocks()[b]
                .flags
                .to_host()
                .unwrap()
                .iter()
                .enumerate()
            {
                let s_c = if fl & 1 != 0 {
                    flip = true;
                    -1.0
                } else {
                    unflip = true;
                    1.0
                };
                want.extend((0..nq).map(|iq| 1.0 / (s_c * det[c * nq + iq])));
            }
            check_eval(&u_ms, b, &q, Op::Value, &want);
        }
        assert!(flip && unflip);

        // 3D tetrahedron N1curl & RT at p = 2 on permuted vertices (dense_transforms == true).
        let mut m3 = with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 41)
            .build::<F, D3, D3>(client)
            .unwrap();
        let (n1_2, rt_2) = (vec_ef(Family::N1curl, 2), vec_ef(Family::RaviartThomas, 2));
        m3.create_entities_for(&n1_2, Continuity::Continuous)
            .unwrap();
        let sp_nc = FunctionSpace::new(&m3, n1_2, Continuity::Continuous, &[]).unwrap();
        let sp_rt = FunctionSpace::new(&m3, rt_2, Continuity::Continuous, &[]).unwrap();
        assert!(sp_nc.dofmap(0).dense_transforms && sp_rt.dofmap(0).dense_transforms);
        let f3 = |x: &[f64]| {
            vec![
                0.5 + 1.1 * x[0] - 0.8 * x[1] + 0.3 * x[2],
                -0.2 + 0.4 * x[0] + 0.9 * x[1] - 1.2 * x[2],
                1.0 - 0.6 * x[0] + 0.7 * x[1] + 0.2 * x[2],
            ]
        };
        let (u_nc, u_rt) = (interp_real(&sp_nc, f3), interp_real(&sp_rt, f3));
        let q3 = gauss_rule(CellType::Tetrahedron, 4).points;
        let x3 = reference::points(&m3, 0, &q3).unwrap();
        let wv3: Vec<f64> = x3.as_chunks::<3>().0.iter().flat_map(|x| f3(x)).collect();
        let wcurl: Vec<f64> = (0..x3.len() / 3).flat_map(|_| [1.9, 0.9, 1.2]).collect();
        check_eval(&u_nc, 0, &q3, Op::Value, &wv3);
        check_eval(&u_nc, 0, &q3, Op::Curl, &wcurl);
        check_eval(&u_rt, 0, &q3, Op::Value, &wv3);
        check_eval(&u_rt, 0, &q3, Op::Div, &vec![2.2; x3.len() / 3]);

        // Complex (parts = 2) N1curl on permuted tetrahedra exercises signs + dense M_c with parts = 2.
        let c_re = u_nc.coefficients().to_host().unwrap();
        let c_im: Vec<F> = c_re.iter().map(|&v| F::narrow(-0.5 * v.widen())).collect();
        let c_cx: Vec<F> = c_re
            .into_iter()
            .zip(c_im)
            .flat_map(|(r, i)| [r, i])
            .collect();
        let u_nc_cx = GridFunction::<_, Complex<F>>::from_coefficients(
            &sp_nc,
            DeviceBuffer::from_host(client, &c_cx).unwrap(),
        )
        .unwrap();
        let wv3_cx: Vec<f64> = wv3.iter().flat_map(|&v| [v, -0.5 * v]).collect();
        let wcurl_cx: Vec<f64> = wcurl.iter().flat_map(|&v| [v, -0.5 * v]).collect();
        check_eval(&u_nc_cx, 0, &q3, Op::Value, &wv3_cx);
        check_eval(&u_nc_cx, 0, &q3, Op::Curl, &wcurl_cx);

        // Oriented planar 3D tri & quad surfaces (mixed flags 0/1): RT Value/Div & N1curl Value/Curl.
        for cell2 in [Cell2::Triangle, Cell2::Quadrilateral] {
            let mut surf = with_permuted_vertices(&square_box(cell2, 2, 1), 67)
                .mapped(3, |x| vec![x[0], x[1], 0.5])
                .build::<F, D2, D3>(client)
                .unwrap();
            surf.orient(OrientationRule::AwayFrom([0.0, 0.0, -5.0]))
                .unwrap();
            let fl = surf.cell_blocks()[0].flags.to_host().unwrap();
            assert!(fl.iter().any(|&f| f & 1 != 0) && fl.iter().any(|&f| f & 1 == 0));
            let (rt1, nc1) = (vec_ef(Family::RaviartThomas, 1), vec_ef(Family::N1curl, 1));
            surf.create_entities_for(&rt1, Continuity::Continuous)
                .unwrap();
            let sp_s_rt = FunctionSpace::new(&surf, rt1, Continuity::Continuous, &[]).unwrap();
            let sp_s_nc = FunctionSpace::new(&surf, nc1, Continuity::Continuous, &[]).unwrap();
            let f_rt = |x: &[f64]| vec![0.3 + 0.5 * x[0], -0.2 + 0.5 * x[1], 0.0];
            let f_nc = |x: &[f64]| vec![0.4 - 0.6 * x[1], 0.1 + 0.6 * x[0], 0.0];
            let (u_s_rt, u_s_nc) = (interp_real(&sp_s_rt, f_rt), interp_real(&sp_s_nc, f_nc));
            let qs = gauss_rule(surf.cell_blocks()[0].cell.into(), 2).points;
            let xs = reference::points(&surf, 0, &qs).unwrap();
            let wrt: Vec<f64> = xs.as_chunks::<3>().0.iter().flat_map(|x| f_rt(x)).collect();
            let wnc: Vec<f64> = xs.as_chunks::<3>().0.iter().flat_map(|x| f_nc(x)).collect();
            check_eval(&u_s_rt, 0, &qs, Op::Value, &wrt);
            check_eval(&u_s_rt, 0, &qs, Op::Div, &vec![1.0; xs.len() / 3]);
            check_eval(&u_s_nc, 0, &qs, Op::Value, &wnc);
            check_eval(&u_s_nc, 0, &qs, Op::Curl, &vec![1.2; xs.len() / 3]);
        }
    }

    #[test]
    fn piola_push_forwards_dense_tet_and_oriented_surfaces() {
        run_both(
            check_piola_and_dense_transforms::<f32>,
            check_piola_and_dense_transforms::<f64>,
        );
    }

    fn check_tolerance_scales<F: Real>(client: &Client) {
        let q_tri = gauss_rule(CellType::Triangle, 4).points;
        for (fam, var, op) in [
            (
                Family::Lagrange,
                Variant::Nodal(NodeFamily::Equispaced),
                Op::Value,
            ),
            (Family::Lagrange, Variant::Nodal(NodeFamily::Gll), Op::Grad),
            (Family::Lagrange, Variant::Legendre, Op::Value),
            (Family::N1curl, Variant::Legendre, Op::Curl),
            (Family::RaviartThomas, Variant::Legendre, Op::Div),
        ] {
            for p in 1..=4 {
                let key = ElementKey {
                    family: fam,
                    cell: CellType::Triangle,
                    degree: p,
                    variant: var,
                };
                let s = element_tolerance_scale(&Element::get(key).unwrap(), &q_tri, op);
                assert!(
                    (1.0..=1.01).contains(&s),
                    "{fam:?} {var:?} p={p} {op:?}: {s}"
                );
            }
        }
        let q_hi = gauss_rule(CellType::Triangle, 12).points;
        let key6 = ElementKey {
            family: Family::Lagrange,
            cell: CellType::Triangle,
            degree: 6,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        };
        let el6 = Element::get(key6).unwrap();
        // Op::Value uses max(1, A/A_ref) alone (no node_ratio), matching §16 physical points X.
        let got_val = element_tolerance_scale(&el6, &q_hi, Op::Value);
        let want_val = reference::tolerance_scale(
            CellType::Triangle,
            6,
            NodeFamily::Equispaced,
            &q_hi,
            reference::Amplification::Values,
        );
        assert!((got_val - want_val).abs() < 1e-12 * want_val && got_val > 1.0);
        // Derivative ops include node_ratio, matching §16 J and derivatives.
        let got = element_tolerance_scale(&el6, &q_hi, Op::Grad);
        let want = reference::tolerance_scale(
            CellType::Triangle,
            6,
            NodeFamily::Equispaced,
            &q_hi,
            reference::Amplification::Derivatives,
        ) * reference::node_ratio(CellType::Triangle, 6);
        assert!((got - want).abs() < 1e-12 * want && got > 1.0);

        // Sheared 2D quad (J = [[1, 1], [0, 0.01]], det J = 0.01 cancels under perturbation):
        // Identity Value stays 1.0 while both Identity Grad (K) and L2Piola Value (1/det J)
        // scale by κ_F(J)/TD via pinv_scale.
        let sheared = square_box(Cell2::Quadrilateral, 1, 1)
            .mapped(2, |x| vec![x[0] + x[1], 0.01 * x[1]])
            .build::<F, D2, D2>(client)
            .unwrap();
        let sp = FunctionSpace::new(&sheared, lag(1, None), Continuity::Continuous, &[]).unwrap();
        let sp_l2 = FunctionSpace::new(
            &sheared,
            lag(1, Some(MapType::L2Piola)),
            Continuity::Discontinuous,
            &[],
        )
        .unwrap();
        let pt = [0.5, 0.5];
        assert_eq!(
            function_tolerance_scale(&sp, 0, &pt, Op::Value).unwrap(),
            1.0
        );
        let j_sh = [1.0, 0.0, 1.0, 0.01];
        let want_pinv = reference::pinv_scale(&sheared, 0, &pt).unwrap();
        let kappa = reference::condition_of(&j_sh, 2, 2) / 2.0;
        let rel_tol = if size_of::<F>() == 4 { 1e-5 } else { 1e-9 };
        assert!(kappa > 50.0);
        let s_grad = function_tolerance_scale(&sp, 0, &pt, Op::Grad).unwrap();
        let s_l2 = function_tolerance_scale(&sp_l2, 0, &pt, Op::Value).unwrap();
        assert!((s_grad - want_pinv).abs() <= rel_tol * want_pinv);
        assert!((s_l2 - want_pinv).abs() <= rel_tol * want_pinv);
        assert!(s_l2 >= kappa * (1.0 - rel_tol));
        // Verifies G::F precision dispatch (TOL_F32 vs TOL_F64).
        assert_eq!(
            function_tolerance(&sp, 0, &pt, Op::Grad).unwrap(),
            reference::tolerance::<F>(s_grad)
        );
    }

    #[test]
    fn section16_tolerance_scales() {
        run_both(check_tolerance_scales::<f32>, check_tolerance_scales::<f64>);
    }

    fn eval_ref_facets<F, TD, GD, C>(
        u: &GridFunction<'_, Mesh<F, TD, GD, C>, F>,
        frule: &FacetQuadRule<F, TD>,
    ) -> Vec<Vec<f64>>
    where
        F: Real + FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
        C: Comm,
    {
        let grid = u.space().grid();
        (0..grid.cell_blocks().len())
            .map(|b| {
                let pts = frule
                    .get(grid.cell_blocks()[b].cell)
                    .unwrap()
                    .points()
                    .points();
                reference_evaluate(u, b, pts, Op::Value).unwrap()
            })
            .collect()
    }

    /// Exercises `check_continuity_mesh_with` via `reference_evaluate` on 2 `ThreadComm` ranks
    /// across every A4–A6 cell type (including quad/hex 8-orientation faces, prism/pyramid/mixed
    /// dual facet blocks, curved degree-2 `mixed_surface` and `sphere`, `p = 6` with `f32` §16
    /// scaling, tetrahedral `dense_transforms` at `p = 2..=5`, and A6's mixed-flag surface seeds).
    #[test]
    fn multi_rank_facet_continuity_harness_matches_reference() {
        let tri = pm(square_box(Cell2::Triangle, 2, 1), 101);
        let quad = pm(square_box(Cell2::Quadrilateral, 2, 1), 103);
        let tet = pm(cube_box(Cell3::Tetrahedron, 1, 1), 233);
        let hex = pm(cube_box(Cell3::Hexahedron, 2, 1), 127);
        let prism = pm(cube_box(Cell3::Prism, 2, 1), 131);
        let pyr = pm(cube_box(Cell3::Pyramid, 2, 1), 137);
        let mixed = pm(mixed_box(2, 1), 139);
        let flat = pm(flat_mixed_surface(), 313);
        let ms = pm(mixed_surface(1, 2), 317);
        let sph = pm(sphere(0, 2), 331);
        let away = OrientationRule::AwayFrom([1.5, 1.0, -2.0]);
        crate::ThreadComm::run(2, |comm| {
            let client = test_client();
            macro_rules! run_all_cells {
                ($f:ty) => {
                    let m_tri = build_facet_mesh::<$f, D2, D2, _>(&comm, &client, &tri);
                    for s in [LAG_SPEC, N1C_SPEC, RT_SPEC] {
                        let a = ("tri_box", &tri, false);
                        check_continuity_mesh_with(&comm, &m_tri, a, s, &[1, 6], eval_ref_facets);
                    }
                    let m_quad = build_facet_mesh::<$f, D2, D2, _>(&comm, &client, &quad);
                    for s in [LAG_SPEC, N1C_SPEC, RT_SPEC] {
                        let a = ("quad_box", &quad, false);
                        check_continuity_mesh_with(&comm, &m_quad, a, s, &[2], eval_ref_facets);
                    }
                    let m_tet = build_facet_mesh::<$f, D3, D3, _>(&comm, &client, &tet);
                    let a_tet = ("tet_box", &tet, false);
                    check_continuity_mesh_with(
                        &comm,
                        &m_tet,
                        a_tet,
                        N1C_SPEC,
                        &[2, 3, 4, 5],
                        eval_ref_facets,
                    );
                    check_continuity_mesh_with(
                        &comm,
                        &m_tet,
                        a_tet,
                        RT_SPEC,
                        &[2],
                        eval_ref_facets,
                    );
                    let m_hex = build_facet_mesh::<$f, D3, D3, _>(&comm, &client, &hex);
                    for s in [LAG_SPEC, N1C_SPEC, RT_SPEC] {
                        let a = ("hex_box", &hex, false);
                        check_continuity_mesh_with(&comm, &m_hex, a, s, &[2], eval_ref_facets);
                    }
                    for (name, h, degs) in [
                        ("prism_box", &prism, &[2, 6][..]),
                        ("pyramid_box", &pyr, &[1, 3][..]),
                        ("mixed_box", &mixed, &[1, 3][..]),
                    ] {
                        let m = build_facet_mesh::<$f, D3, D3, _>(&comm, &client, h);
                        check_continuity_mesh_with(
                            &comm,
                            &m,
                            (name, h, false),
                            LAG_SPEC,
                            degs,
                            eval_ref_facets,
                        );
                    }
                    for (name, h, orient) in [
                        ("flat_mixed_surface", &flat, away),
                        ("mixed_surface", &ms, OrientationRule::Outward),
                        ("sphere", &sph, OrientationRule::Outward),
                    ] {
                        let mut m = build_facet_mesh::<$f, D2, D3, _>(&comm, &client, h);
                        m.orient(orient).unwrap();
                        for s in [LAG_SPEC, N1C_SPEC, RT_SPEC] {
                            check_continuity_mesh_with(
                                &comm,
                                &m,
                                (name, h, true),
                                s,
                                &[2],
                                eval_ref_facets,
                            );
                        }
                    }
                };
            }
            // Exercise `f32` `p > 4` scaling and curved surface on every backend, plus the full cell
            // matrix in `f64` (or `f32` when `f64` is unsupported).
            if supports::<f64>(&client) {
                let m_tri32 = build_facet_mesh::<f32, D2, D2, _>(&comm, &client, &tri);
                for s in [LAG_SPEC, N1C_SPEC, RT_SPEC] {
                    let a = ("tri_box", &tri, false);
                    check_continuity_mesh_with(&comm, &m_tri32, a, s, &[1, 6], eval_ref_facets);
                }
                let mut m_sph32 = build_facet_mesh::<f32, D2, D3, _>(&comm, &client, &sph);
                m_sph32.orient(OrientationRule::Outward).unwrap();
                check_continuity_mesh_with(
                    &comm,
                    &m_sph32,
                    ("sphere", &sph, true),
                    RT_SPEC,
                    &[2],
                    eval_ref_facets,
                );
                run_all_cells!(f64);
            } else {
                run_all_cells!(f32);
            }
        });
    }
}
