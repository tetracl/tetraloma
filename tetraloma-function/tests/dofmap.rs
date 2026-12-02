//! M14 single-rank acceptance tests A1 and A5 for `DofMap` counts and signed-permutation folding.

use std::collections::HashMap;

use cubecl::prelude::Client;
use tetraloma::{
    Cell2, Cell3, CellType, Comm, CommDyn, ConnKey, Connectivity, D1, D2, D3, DeviceGrid, Dim,
    EmbeddedIn, GhostMode, IndexMap, Mesh, NodeFamily, Real, Serial, TopoDim,
};
use tetraloma_element::{BaseTransformation, Element, Family, Generator, Variant};
use tetraloma_function::{Continuity, ElementFamily, FunctionSpace};
use tetraloma_refcell::{num_sub_entities, sub_entity_types};
use tetraloma_testing::{
    BoxMeshKind, HostMesh, ThreadComm, box_counts, cube_box, interval_box, mixed_box,
    mixed_surface, square_box, test_client, with_permuted_vertices,
};

use crate::{ef, run_real};

/// Closed-form interior DOF count of one entity of type `e` at degree `p >= 1` (`td` = mesh tdim).
fn entity_dofs_formula(family: Family, td: usize, e: CellType, p: usize) -> usize {
    use CellType::*;
    match (family, e) {
        (Family::Lagrange, Point) => 1,
        (Family::Lagrange, Interval) => p - 1,
        (Family::Lagrange, Triangle) => {
            if p >= 3 {
                (p - 1) * (p - 2) / 2
            } else {
                0
            }
        }
        (Family::Lagrange, Quadrilateral) => (p - 1) * (p - 1),
        (Family::Lagrange, Tetrahedron) => {
            if p >= 4 {
                (p - 1) * (p - 2) * (p - 3) / 6
            } else {
                0
            }
        }
        (Family::Lagrange, Hexahedron) => (p - 1).pow(3),
        (Family::Lagrange, Prism) => {
            if p >= 3 {
                (p - 1) * (p - 2) / 2 * (p - 1)
            } else {
                0
            }
        }
        (Family::Lagrange, Pyramid) => {
            if p >= 3 {
                (p - 1) * (p - 2) * (2 * p - 3) / 6
            } else {
                0
            }
        }
        (Family::N1curl, Point) => 0,
        (Family::N1curl, Interval) => p,
        (Family::N1curl, Triangle) => p * (p - 1),
        (Family::N1curl, Quadrilateral) => 2 * p * (p - 1),
        (Family::N1curl, Tetrahedron) => {
            if p >= 3 {
                p * (p - 1) * (p - 2) / 2
            } else {
                0
            }
        }
        (Family::N1curl, Hexahedron) => 3 * p * (p - 1) * (p - 1),
        (Family::RaviartThomas, Point) => 0,
        (Family::RaviartThomas, Interval) => {
            if td == 2 {
                p
            } else {
                0
            }
        }
        (Family::RaviartThomas, Triangle) => {
            if td == 2 {
                p * (p - 1)
            } else {
                p * (p + 1) / 2
            }
        }
        (Family::RaviartThomas, Quadrilateral) => {
            if td == 2 {
                2 * p * (p - 1)
            } else {
                p * p
            }
        }
        (Family::RaviartThomas, Tetrahedron) => p * (p * p - 1) / 2,
        (Family::RaviartThomas, Hexahedron) => 3 * p * p * (p - 1),
        _ => unreachable!(),
    }
}

/// Closed-form total DOF count of one cell of type `cell` at degree `p >= 1`.
fn cell_total_dofs_formula(family: Family, cell: CellType, p: usize) -> usize {
    use CellType::*;
    match (family, cell) {
        (Family::Lagrange, Interval) => p + 1,
        (Family::Lagrange, Triangle) => (p + 1) * (p + 2) / 2,
        (Family::Lagrange, Quadrilateral) => (p + 1) * (p + 1),
        (Family::Lagrange, Tetrahedron) => (p + 1) * (p + 2) * (p + 3) / 6,
        (Family::Lagrange, Hexahedron) => (p + 1).pow(3),
        (Family::Lagrange, Prism) => (p + 1) * (p + 2) / 2 * (p + 1),
        (Family::Lagrange, Pyramid) => (p + 1) * (p + 2) * (2 * p + 3) / 6,
        (Family::N1curl | Family::RaviartThomas, Triangle) => p * (p + 2),
        (Family::N1curl | Family::RaviartThomas, Quadrilateral) => 2 * p * (p + 1),
        (Family::N1curl, Tetrahedron) => p * (p + 2) * (p + 3) / 2,
        (Family::N1curl, Hexahedron) => 3 * p * (p + 1) * (p + 1),
        (Family::RaviartThomas, Tetrahedron) => p * (p + 1) * (p + 3) / 2,
        (Family::RaviartThomas, Hexahedron) => 3 * p * p * (p + 1),
        _ => unreachable!(),
    }
}

type EntityCounts = Vec<(CellType, usize)>;

fn counts_for_box(kind: BoxMeshKind, n: usize) -> (EntityCounts, EntityCounts) {
    let (per_dim, per_type) = box_counts(kind, n);
    let mut lower = vec![(CellType::Point, per_dim[0])];
    lower.extend(per_type.into_iter().map(|(_, ct, c)| (ct, c)));
    let cells = match kind {
        BoxMeshKind::Interval => vec![(CellType::Interval, per_dim[1])],
        BoxMeshKind::Triangle => vec![(CellType::Triangle, per_dim[2])],
        BoxMeshKind::Quadrilateral => vec![(CellType::Quadrilateral, per_dim[2])],
        BoxMeshKind::Tetrahedron => vec![(CellType::Tetrahedron, per_dim[3])],
        BoxMeshKind::Hexahedron => vec![(CellType::Hexahedron, per_dim[3])],
        BoxMeshKind::Prism => vec![(CellType::Prism, per_dim[3])],
        BoxMeshKind::Pyramid => vec![(CellType::Pyramid, per_dim[3])],
        BoxMeshKind::Mixed => {
            let (n3, split, at_x0) = (n * n * n, (n * n * n).div_ceil(2), (n * n).div_ceil(2));
            let c = vec![
                (CellType::Tetrahedron, 2 * at_x0),
                (CellType::Hexahedron, n3 - split),
                (CellType::Pyramid, 6 * split - at_x0),
            ];
            assert_eq!(c.iter().map(|&(_, k)| k).sum::<usize>(), per_dim[3]);
            c
        }
        BoxMeshKind::HexPrismPyramid => unreachable!(),
    };
    (lower, cells)
}

fn check_a1_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    host: &HostMesh,
    lower: &[(CellType, usize)],
    cells: &[(CellType, usize)],
    has_gll: bool,
    has_vec: bool,
) {
    let mut mesh: Mesh<F, TD, GD> = host.build(client).unwrap();
    for d in 1..TD::N {
        mesh.create_entities(d).unwrap();
    }
    let (c, dc) = (Continuity::Continuous, Continuity::Discontinuous);
    let (eq, gll, leg) = (
        Variant::Nodal(NodeFamily::Equispaced),
        Variant::Nodal(NodeFamily::Gll),
        Variant::Legendre,
    );
    let mut cases = vec![
        (Family::Lagrange, eq, c),
        (Family::Lagrange, eq, dc),
        (Family::Lagrange, leg, dc),
    ];
    if has_gll {
        cases.extend([(Family::Lagrange, gll, c), (Family::Lagrange, gll, dc)]);
    }
    if has_vec {
        for fam in [Family::N1curl, Family::RaviartThomas] {
            cases.extend([(fam, leg, c), (fam, leg, dc)]);
        }
    }
    for (family, variant, cont) in cases {
        for p in 1..=4u32 {
            let expected: usize = match cont {
                Continuity::Continuous => lower
                    .iter()
                    .chain(cells)
                    .map(|&(ct, cnt)| cnt * entity_dofs_formula(family, TD::N, ct, p as usize))
                    .sum(),
                Continuity::Discontinuous => cells
                    .iter()
                    .map(|&(ct, cnt)| cnt * cell_total_dofs_formula(family, ct, p as usize))
                    .sum(),
            };
            let f = ef(family, p, variant, None);
            for (shape, bs) in [(&[][..], 1usize), (&[3][..], 3usize)] {
                let sp = FunctionSpace::new(&mesh, f, cont, shape).unwrap();
                assert_eq!(sp.block_size(), bs);
                assert_eq!(
                    sp.num_global_dofs(),
                    expected as u64,
                    "{f:?} {cont:?} {shape:?}"
                );
                assert_eq!(sp.index_map().size_global() as u64, sp.num_global_dofs());
            }
        }
    }
}

fn check_a1<F: Real>(client: &Client) {
    for n in 1..=3 {
        let (l, c) = counts_for_box(BoxMeshKind::Interval, n);
        check_a1_mesh::<F, D1, D1>(client, &interval_box(n, 1), &l, &c, true, false);
        for (cell, kind) in [
            (Cell2::Triangle, BoxMeshKind::Triangle),
            (Cell2::Quadrilateral, BoxMeshKind::Quadrilateral),
        ] {
            let (l, c) = counts_for_box(kind, n);
            check_a1_mesh::<F, D2, D2>(client, &square_box(cell, n, 1), &l, &c, true, true);
        }
        let (r, m) = ((n - 1) as u32, 1usize << (n - 1));
        check_a1_mesh::<F, D2, D3>(
            client,
            &mixed_surface(r, 1),
            &[
                (CellType::Point, 6 * m * m + 2),
                (CellType::Interval, 14 * m * m),
            ],
            &[
                (CellType::Triangle, 4 * m * m),
                (CellType::Quadrilateral, 4 * m * m),
            ],
            true,
            true,
        );
        for (cell, kind, gll, vec) in [
            (Cell3::Tetrahedron, BoxMeshKind::Tetrahedron, true, true),
            (Cell3::Hexahedron, BoxMeshKind::Hexahedron, true, true),
            (Cell3::Prism, BoxMeshKind::Prism, true, false),
            (Cell3::Pyramid, BoxMeshKind::Pyramid, false, false),
        ] {
            let (l, c) = counts_for_box(kind, n);
            check_a1_mesh::<F, D3, D3>(client, &cube_box(cell, n, 1), &l, &c, gll, vec);
        }
        let (l, c) = counts_for_box(BoxMeshKind::Mixed, n);
        check_a1_mesh::<F, D3, D3>(client, &mixed_box(n, 1), &l, &c, false, false);
    }
}

/// M14 A1: global DOF counts equal closed-form counts across every supported family, variant,
/// continuity, block shape (`[]`, `[3]`), cell type, mixed mesh and refinement at `p = 1..=4`.
#[test]
#[ignore = "pending M14.T4a"]
fn global_dof_counts_match_closed_form() {
    run_real!(check_a1);
}

fn global_of(im: &IndexMap, local: u32) -> i64 {
    let i = local as usize;
    if i < im.num_owned() {
        im.owned_range().0 + i as i64
    } else {
        im.ghosts()[i - im.num_owned()]
    }
}

fn apply_sp(perm: &mut [u32], negate: &mut [bool], sp: &[u32], sn: &[bool]) {
    let (old_p, old_n) = (perm.to_vec(), negate.to_vec());
    for i in 0..perm.len() {
        let j = sp[i] as usize;
        perm[i] = old_p[j];
        negate[i] = sn[i] ^ old_n[j];
    }
}

/// Composes `M_c = M_R^rot M_S^refl` on sub-entity `(d, local_idx)`; returns `(perm, negate, is_dense)`.
fn compose_transform(
    el: &Element,
    d: usize,
    e_ty: CellType,
    word: u32,
    local_idx: usize,
    k: usize,
) -> (Vec<u32>, Vec<bool>, bool) {
    let (mut perm, mut negate) = ((0..k as u32).collect::<Vec<_>>(), vec![false; k]);
    if k == 0 || d == 0 {
        return (perm, negate, false);
    }
    if d == 1 {
        return match el.base_transformation(CellType::Interval, Generator::Reversal) {
            Some(BaseTransformation::Dense { .. }) => (perm, negate, true),
            Some(BaseTransformation::SignedPermutation { perm: p, negate: n })
                if (word >> local_idx) & 1 != 0 =>
            {
                (p.clone(), n.clone(), false)
            }
            _ => (perm, negate, false),
        };
    }
    let shift = num_sub_entities(el.key().cell, 1) + 3 * local_idx;
    let (rot, refl) = ((word >> shift) & 3, ((word >> (shift + 2)) & 1) != 0);
    let (bt_s, bt_r) = (
        el.base_transformation(e_ty, Generator::Reflection),
        el.base_transformation(e_ty, Generator::Rotation),
    );
    if matches!(bt_s, Some(BaseTransformation::Dense { .. }))
        || matches!(bt_r, Some(BaseTransformation::Dense { .. }))
    {
        return (perm, negate, true);
    }
    if refl && let Some(BaseTransformation::SignedPermutation { perm: p, negate: n }) = bt_s {
        apply_sp(&mut perm, &mut negate, p, n);
    }
    if rot > 0
        && let Some(BaseTransformation::SignedPermutation { perm: p, negate: n }) = bt_r
    {
        for _ in 0..rot {
            apply_sp(&mut perm, &mut negate, p, n);
        }
    }
    (perm, negate, false)
}

type EntityDofsMap = HashMap<(usize, CellType, i64), Vec<i64>>;

fn verify_folding<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    mesh: &Mesh<F, TD, GD, C>,
    f: ElementFamily,
) -> (EntityDofsMap, usize) {
    let sp = FunctionSpace::new(mesh, f, Continuity::Continuous, &[]).unwrap();
    let (im, cbs) = (sp.index_map(), mesh.cell_blocks());
    let perms: Vec<_> = (0..cbs.len())
        .map(|b| mesh.permutation_info(b).unwrap().to_host().unwrap())
        .collect();
    let down: Vec<_> = (1..TD::N)
        .map(|d| {
            match mesh
                .connectivity(ConnKey {
                    from: TD::N as u8,
                    to: d as u8,
                })
                .unwrap()
            {
                Connectivity::Downward(dr) => dr
                    .iter()
                    .map(|s| (s.stride as usize, s.data.to_host().unwrap()))
                    .collect::<Vec<_>>(),
                _ => unreachable!(),
            }
        })
        .collect();
    let (mut seen, mut pairs) = (EntityDofsMap::new(), 0usize);

    for (b, cb) in cbs.iter().enumerate() {
        let dm = sp.dofmap(b);
        let (el, n_cells, cell_ty) = (&dm.element, cb.index_map.num_local(), cb.cell.into());
        let (dofs, ds) = (dm.dofs.data.to_host().unwrap(), dm.dofs.stride as usize);
        let signs = dm
            .signs
            .as_ref()
            .map(|s| (s.stride as usize, s.data.to_host().unwrap()));
        let (verts, vs) = (
            cb.vertices.data.to_host().unwrap(),
            cb.vertices.stride as usize,
        );
        if let Some((ss, ref sd)) = signs
            && el.dim() % 32 != 0
        {
            let mask = !((1u32 << (el.dim() % 32)) - 1);
            for c in 0..n_cells {
                assert_eq!(sd[c * ss + ss - 1] & mask, 0);
            }
        }
        let sign_at = |c: usize, slot: usize| {
            signs
                .as_ref()
                .is_some_and(|(ss, sd)| ((sd[c * ss + slot / 32] >> (slot % 32)) & 1) != 0)
        };
        for d in 0..TD::N {
            for (le, &e_ty) in sub_entity_types(cell_ty, d).iter().enumerate() {
                let slots = el.entity_dofs(d, le);
                if slots.is_empty() {
                    continue;
                }
                for c in 0..n_cells {
                    let eg = if d == 0 {
                        global_of(mesh.vertex_index_map(), verts[c * vs + le])
                    } else {
                        let (st, ref data) = down[d - 1][b];
                        let ef_idx = data[c * st + le];
                        let eb = mesh
                            .entity_blocks(d)
                            .unwrap()
                            .iter()
                            .find(|eb| {
                                ef_idx >= eb.offset
                                    && (ef_idx - eb.offset) < eb.index_map.num_local() as u32
                            })
                            .unwrap();
                        global_of(&eb.index_map, ef_idx - eb.offset)
                    };
                    let (perm, negate, dense) =
                        compose_transform(el, d, e_ty, perms[b][c], le, slots.len());
                    if dense {
                        assert!(dm.dense_transforms);
                    }
                    let mut canonical = vec![i64::MIN; slots.len()];
                    for (i, &slot) in slots.iter().enumerate() {
                        assert_eq!(sign_at(c, slot), negate[i]);
                        canonical[perm[i] as usize] = global_of(im, dofs[c * ds + slot]);
                    }
                    let key = (d, e_ty, eg);
                    if let Some(prev) = seen.get(&key) {
                        assert_eq!(prev, &canonical, "{f:?} d={d} entity={eg}");
                        pairs += 1;
                    } else {
                        seen.insert(key, canonical);
                    }
                }
            }
        }
    }
    (seen, pairs)
}

fn check_a5_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    host: &HostMesh,
    has_vec: bool,
) {
    let mut fams = vec![(Family::Lagrange, Variant::Nodal(NodeFamily::Equispaced))];
    if has_vec {
        fams.extend([
            (Family::N1curl, Variant::Legendre),
            (Family::RaviartThomas, Variant::Legendre),
        ]);
    }
    let mut serial: Mesh<F, TD, GD, Serial> = host.build(client).unwrap();
    for d in 1..TD::N {
        serial.create_entities(d).unwrap();
    }
    for &(fam, var) in &fams {
        for p in 1..=4 {
            assert!(verify_folding(&serial, ef(fam, p, var, None)).1 > 0);
        }
    }
    for n_ranks in 1..=4 {
        let per_rank = ThreadComm::run(n_ranks, |comm| {
            let client = test_client();
            let mut m = host
                .chunk(comm.rank(), comm.size())
                .builder::<F, TD, GD>(&client)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm)
                .unwrap();
            for d in 1..TD::N {
                m.create_entities(d).unwrap();
            }
            fams.iter()
                .flat_map(|&(fam, var)| (1..=4).map(move |p| ef(fam, p, var, None)))
                .map(|f| verify_folding(&m, f))
                .collect::<Vec<_>>()
        });
        for ci in 0..per_rank[0].len() {
            let (mut merged, mut total) = (EntityDofsMap::new(), 0usize);
            for r in &per_rank {
                total += r[ci].1;
                for (k, v) in &r[ci].0 {
                    if let Some(prev) = merged.get(k) {
                        assert_eq!(prev, v, "cross-rank mismatch {k:?}");
                        total += 1;
                    } else {
                        merged.insert(*k, v.clone());
                    }
                }
            }
            assert!(total > 0);
        }
    }
}

fn check_a5<F: Real>(client: &Client) {
    check_a5_mesh::<F, D2, D2>(
        client,
        &with_permuted_vertices(&square_box(Cell2::Triangle, 2, 1), 11),
        true,
    );
    check_a5_mesh::<F, D2, D2>(
        client,
        &with_permuted_vertices(&square_box(Cell2::Quadrilateral, 2, 1), 17),
        true,
    );
    check_a5_mesh::<F, D2, D3>(
        client,
        &with_permuted_vertices(&mixed_surface(1, 1), 23),
        true,
    );
    check_a5_mesh::<F, D3, D3>(
        client,
        &with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 29),
        true,
    );
    check_a5_mesh::<F, D3, D3>(
        client,
        &with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 31),
        true,
    );
    check_a5_mesh::<F, D3, D3>(
        client,
        &with_permuted_vertices(&cube_box(Cell3::Prism, 2, 1), 37),
        false,
    );
    check_a5_mesh::<F, D3, D3>(
        client,
        &with_permuted_vertices(&cube_box(Cell3::Pyramid, 2, 1), 41),
        false,
    );
    check_a5_mesh::<F, D3, D3>(client, &with_permuted_vertices(&mixed_box(2, 1), 43), false);
}

/// M14 A5: for every pair of cells sharing an entity, the global DOFs of that entity agree in
/// number and order after the folded permutations and signs.
#[test]
#[ignore = "pending M14.T4a"]
fn shared_entity_dofs_agree_after_folding() {
    run_real!(check_a5);
}
