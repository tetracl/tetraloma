//! M14 single-rank acceptance tests A1 and A5 for `DofMap` counts and signed-permutation folding.

use std::collections::HashMap;

use tetraloma::{
    Cell2, Cell3, CellType, Comm, ConnKey, Connectivity, CoordinateElement, D1, D2, D3, DeviceGrid,
    Dim, EmbeddedIn, GhostMode, IndexMap, Mesh, MeshBuilder, NodeFamily, Real, Serial, TopoDim,
};
use tetraloma_device::Client;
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

fn a5_families(has_vec: bool) -> Vec<(Family, Variant)> {
    let mut fams = vec![(Family::Lagrange, Variant::Nodal(NodeFamily::Equispaced))];
    if has_vec {
        fams.extend([
            (Family::N1curl, Variant::Legendre),
            (Family::RaviartThomas, Variant::Legendre),
        ]);
    }
    fams
}

fn check_a5_serial<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    host: &HostMesh,
    has_vec: bool,
) {
    let fams = a5_families(has_vec);
    let mut serial: Mesh<F, TD, GD, Serial> = host.build(client).unwrap();
    for d in 1..TD::N {
        serial.create_entities(d).unwrap();
    }
    for &(fam, var) in &fams {
        for p in 1..=4 {
            assert!(verify_folding(&serial, ef(fam, p, var, None)).1 > 0);
        }
    }
}

fn collect_a5_rank<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    client: &Client,
    comm: &C,
    host: &HostMesh,
    has_vec: bool,
    out: &mut Vec<(EntityDofsMap, usize)>,
) {
    let mut chunk = host.chunk(comm.rank(), comm.size());
    // Clear auto-generated boundary facet tags so `build_on` Stage 10 does not run unnecessary
    // `release_pools` (`memory_cleanup`) across concurrent `ThreadComm` streams (C26).
    chunk.tags.clear();
    chunk.tag_names.clear();
    let mut m = chunk
        .builder::<F, TD, GD>(client)
        .unwrap()
        .ghosts(GhostMode::SharedFacet)
        .build_on(comm.clone())
        .unwrap();
    for d in 1..TD::N {
        m.create_entities(d).unwrap();
    }
    for (fam, var) in a5_families(has_vec) {
        for p in 1..=4 {
            out.push(verify_folding(&m, ef(fam, p, var, None)));
        }
    }
}

fn check_a5<F: Real>(client: &Client) {
    let tri = with_permuted_vertices(&square_box(Cell2::Triangle, 2, 1), 11);
    let quad = with_permuted_vertices(&square_box(Cell2::Quadrilateral, 2, 1), 17);
    let surf = with_permuted_vertices(&mixed_surface(1, 1), 23);
    let tet = with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 29);
    let hex = with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 31);
    let prism = with_permuted_vertices(&cube_box(Cell3::Prism, 2, 1), 37);
    let pyr = with_permuted_vertices(&cube_box(Cell3::Pyramid, 2, 1), 41);
    let mix = with_permuted_vertices(&mixed_box(2, 1), 43);

    check_a5_serial::<F, D2, D2>(client, &tri, true);
    check_a5_serial::<F, D2, D2>(client, &quad, true);
    check_a5_serial::<F, D2, D3>(client, &surf, true);
    check_a5_serial::<F, D3, D3>(client, &tet, true);
    check_a5_serial::<F, D3, D3>(client, &hex, true);
    check_a5_serial::<F, D3, D3>(client, &prism, false);
    check_a5_serial::<F, D3, D3>(client, &pyr, false);
    check_a5_serial::<F, D3, D3>(client, &mix, false);

    // One `ThreadComm::run` per rank count across all 8 meshes keeps total streams well below
    // CubeCL's `default_max_streams = 128` (docs/cubecl-upstream.md, C26).
    for n_ranks in 1..=4 {
        let per_rank = ThreadComm::run(n_ranks, |comm| {
            let client = test_client();
            let mut out = Vec::new();
            collect_a5_rank::<F, D2, D2, _>(&client, &comm, &tri, true, &mut out);
            collect_a5_rank::<F, D2, D2, _>(&client, &comm, &quad, true, &mut out);
            collect_a5_rank::<F, D2, D3, _>(&client, &comm, &surf, true, &mut out);
            collect_a5_rank::<F, D3, D3, _>(&client, &comm, &tet, true, &mut out);
            collect_a5_rank::<F, D3, D3, _>(&client, &comm, &hex, true, &mut out);
            collect_a5_rank::<F, D3, D3, _>(&client, &comm, &prism, false, &mut out);
            collect_a5_rank::<F, D3, D3, _>(&client, &comm, &pyr, false, &mut out);
            collect_a5_rank::<F, D3, D3, _>(&client, &comm, &mix, false, &mut out);
            out
        });
        for ci in 0..per_rank[0].len() {
            let (mut merged, mut total, mut cross_rank) = (EntityDofsMap::new(), 0usize, 0usize);
            for r in &per_rank {
                total += r[ci].1;
                for (k, v) in &r[ci].0 {
                    if let Some(prev) = merged.get(k) {
                        assert_eq!(prev, v, "cross-rank mismatch {k:?}");
                        total += 1;
                        cross_rank += 1;
                    } else {
                        merged.insert(*k, v.clone());
                    }
                }
            }
            assert!(total > 0);
            if n_ranks >= 2 {
                assert!(cross_rank > 0, "expected cross-rank entity matches");
            }
        }
    }
}

/// M14 A5: for every pair of cells sharing an entity, the global DOFs of that entity agree in
/// number and order after the folded permutations and signs.
#[test]
fn shared_entity_dofs_agree_after_folding() {
    run_real!(check_a5);
}

fn check_signs_dense_determinism_and_empty<F: Real>(client: &Client) {
    let eq = Variant::Nodal(NodeFamily::Equispaced);
    let leg = Variant::Legendre;
    let c = Continuity::Continuous;

    // 1. Continuous Lagrange has signs = None and dense_transforms = false across 1D/2D/3D/mixed.
    let mut iv: Mesh<F, D1, D1> = interval_box(2, 1).build(client).unwrap();
    for p in 1..=4 {
        let f = ef(Family::Lagrange, p, eq, None);
        iv.create_entities_for(&f, c).unwrap();
        let sp = FunctionSpace::new(&iv, f, c, &[]).unwrap();
        assert!(sp.dofmap(0).signs.is_none() && !sp.dofmap(0).dense_transforms);
    }
    let mut mix: Mesh<F, D3, D3> = with_permuted_vertices(&mixed_box(2, 1), 51)
        .build(client)
        .unwrap();
    for d in 1..3 {
        mix.create_entities(d).unwrap();
    }
    for p in 1..=4 {
        let sp = FunctionSpace::new(&mix, ef(Family::Lagrange, p, eq, None), c, &[]).unwrap();
        for b in 0..mix.cell_blocks().len() {
            assert!(sp.dofmap(b).signs.is_none() && !sp.dofmap(b).dense_transforms);
        }
    }

    // 2. N1curl / RaviartThomas signs & dense_transforms on 2D, Tet and Hex (vertex-permuted).
    let mut surf: Mesh<F, D2, D3> = with_permuted_vertices(&mixed_surface(1, 1), 53)
        .build(client)
        .unwrap();
    surf.create_entities(1).unwrap();
    for fam in [Family::N1curl, Family::RaviartThomas] {
        for p in 1..=3 {
            let sp = FunctionSpace::new(&surf, ef(fam, p, leg, None), c, &[]).unwrap();
            for b in 0..2 {
                let dm = sp.dofmap(b);
                assert!(!dm.dense_transforms);
                let s = dm.signs.as_ref().expect("2D H(curl)/H(div) needs signs");
                assert!(s.data.to_host().unwrap().iter().any(|&w| w != 0));
            }
        }
    }

    let mut tet: Mesh<F, D3, D3> = with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 59)
        .build(client)
        .unwrap();
    tet.create_entities(1).unwrap();
    tet.create_entities(2).unwrap();
    let tet_curl1 = FunctionSpace::new(&tet, ef(Family::N1curl, 1, leg, None), c, &[]).unwrap();
    assert!(tet_curl1.dofmap(0).signs.is_some() && !tet_curl1.dofmap(0).dense_transforms);
    for p in [2, 3] {
        let f = ef(Family::N1curl, p, leg, None);
        let sp = FunctionSpace::new(&tet, f, c, &[]).unwrap();
        let dm = sp.dofmap(0);
        assert!(dm.dense_transforms, "tet N1curl p={p} is Dense on faces");
        let s = dm.signs.as_ref().expect("tet N1curl edges have signs");
        let s_host = s.data.to_host().unwrap();
        let ss = s.stride as usize;
        // Edges are folded (at least one negative edge sign); dense face slots have sign bit 0.
        let mut edge_neg = 0usize;
        for cell_idx in 0..tet.cell_blocks()[0].index_map.num_local() {
            for le in 0..num_sub_entities(CellType::Tetrahedron, 1) {
                for &slot in dm.element.entity_dofs(1, le) {
                    if ((s_host[cell_idx * ss + slot / 32] >> (slot % 32)) & 1) != 0 {
                        edge_neg += 1;
                    }
                }
            }
            for lf in 0..num_sub_entities(CellType::Tetrahedron, 2) {
                for &slot in dm.element.entity_dofs(2, lf) {
                    assert_eq!((s_host[cell_idx * ss + slot / 32] >> (slot % 32)) & 1, 0);
                }
            }
        }
        assert!(edge_neg > 0, "expected reversed edges to set sign bits");
    }
    let tet_rt1 =
        FunctionSpace::new(&tet, ef(Family::RaviartThomas, 1, leg, None), c, &[]).unwrap();
    assert!(tet_rt1.dofmap(0).signs.is_some() && !tet_rt1.dofmap(0).dense_transforms);
    assert!(
        tet_rt1
            .dofmap(0)
            .signs
            .as_ref()
            .unwrap()
            .data
            .to_host()
            .unwrap()
            .iter()
            .any(|&w| w != 0)
    );
    for p in [2, 3] {
        let sp = FunctionSpace::new(&tet, ef(Family::RaviartThomas, p, leg, None), c, &[]).unwrap();
        let dm = sp.dofmap(0);
        assert!(dm.dense_transforms && dm.signs.is_none());
    }

    // Hex N1curl p = 2 (dim = 54 -> 2 sign words) & RT p = 2 (dim = 36 -> 2 sign words).
    let mut hex: Mesh<F, D3, D3> = with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 61)
        .build(client)
        .unwrap();
    hex.create_entities(1).unwrap();
    hex.create_entities(2).unwrap();
    for fam in [Family::N1curl, Family::RaviartThomas] {
        let sp = FunctionSpace::new(&hex, ef(fam, 2, leg, None), c, &[]).unwrap();
        let dm = sp.dofmap(0);
        assert!(!dm.dense_transforms);
        let s = dm.signs.as_ref().expect("hex H(curl)/H(div) has signs");
        assert_eq!(s.stride as usize, dm.element.dim().div_ceil(32));
        assert!(s.stride >= 2);
        let s_host = s.data.to_host().unwrap();
        assert!(s_host.iter().any(|&w| w != 0));
    }

    // 3. Bitwise determinism across two runs (dofs, signs, writers).
    for (mesh, f) in [
        (&tet, ef(Family::N1curl, 2, leg, None)),
        (&hex, ef(Family::N1curl, 2, leg, None)),
        (&mix, ef(Family::Lagrange, 3, eq, None)),
    ] {
        let a = FunctionSpace::new(mesh, f, c, &[]).unwrap();
        let b = FunctionSpace::new(mesh, f, c, &[]).unwrap();
        assert_eq!(a.index_map().owned_range(), b.index_map().owned_range());
        assert_eq!(a.num_global_dofs(), b.num_global_dofs());
        for blk in 0..mesh.cell_blocks().len() {
            let (da, db) = (a.dofmap(blk), b.dofmap(blk));
            assert_eq!(
                da.dofs.data.to_host().unwrap(),
                db.dofs.data.to_host().unwrap()
            );
            assert_eq!(
                da.writers.data.to_host().unwrap(),
                db.writers.data.to_host().unwrap()
            );
            assert_eq!(
                da.signs.as_ref().map(|s| s.data.to_host().unwrap()),
                db.signs.as_ref().map(|s| s.data.to_host().unwrap()),
            );
        }
    }

    // 4. Empty mesh (zero cell blocks) and a mesh containing an empty (0-cell) block alongside
    //    a non-empty block.
    let mut vol: Mesh<F, D3, D3> = cube_box(Cell3::Tetrahedron, 1, 1).build(client).unwrap();
    vol.create_entities(2).unwrap();
    let (mut surface, _) = vol.boundary().unwrap();
    surface.create_entities(1).unwrap();
    let (empty, _) = surface.boundary().unwrap();
    assert!(empty.cell_blocks().is_empty());
    let sp_empty = FunctionSpace::new(&empty, ef(Family::Lagrange, 2, eq, None), c, &[]).unwrap();
    assert_eq!(
        (sp_empty.num_global_dofs(), sp_empty.index_map().num_local()),
        (0, 0)
    );

    let h1 = cube_box(Cell3::Hexahedron, 1, 1);
    let ce = |cell| CoordinateElement {
        cell,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let mut with_empty_tet = MeshBuilder::<F, D3, D3>::new(client)
        .nodes(&h1.nodes, None)
        .cell_block(ce(Cell3::Tetrahedron), &[], None)
        .cell_block(ce(Cell3::Hexahedron), &h1.blocks[0].cells, None)
        .build()
        .unwrap();
    with_empty_tet.create_entities(1).unwrap();
    with_empty_tet.create_entities(2).unwrap();
    for (f, tet_signs, tet_dense, hex_signs) in [
        (ef(Family::Lagrange, 2, eq, None), false, false, false),
        (ef(Family::N1curl, 2, leg, None), true, true, true),
        (ef(Family::RaviartThomas, 2, leg, None), false, true, true),
    ] {
        let sp = FunctionSpace::new(&with_empty_tet, f, c, &[]).unwrap();
        let (dm0, dm1) = (sp.dofmap(0), sp.dofmap(1));
        assert_eq!(
            (dm0.dofs.data.len(), dm0.dofs.stride as usize),
            (0, dm0.element.dim())
        );
        assert_eq!(
            (dm0.writers.data.len(), dm0.writers.stride as usize),
            (0, dm0.element.dim().div_ceil(32))
        );
        assert_eq!(dm0.signs.is_some(), tet_signs);
        if let Some(s) = &dm0.signs {
            assert_eq!(
                (s.data.len(), s.stride as usize),
                (0, dm0.element.dim().div_ceil(32))
            );
        }
        assert_eq!(dm0.dense_transforms, tet_dense);
        assert_eq!(dm1.signs.is_some(), hex_signs);
        assert!(!dm1.dense_transforms);
        assert_eq!(dm1.dofs.data.len(), dm1.element.dim());
    }
}

#[test]
fn continuous_signs_dense_determinism_and_empty_blocks() {
    run_real!(check_signs_dense_determinism_and_empty);
}

/// Independent physical-point oracle for folded Lagrange permutations: maps every cell's P4
/// interpolation points through the degree-1 geometry map (zero orientation/permutation logic)
/// and verifies every cell touching a shared DOF lands on the same 3D physical point.
fn check_lagrange_physical_points<F: Real>(client: &Client) {
    let eq = Variant::Nodal(NodeFamily::Equispaced);
    let p4 = ef(Family::Lagrange, 4, eq, None);
    let p1 = ef(Family::Lagrange, 1, eq, None);
    let tol = if size_of::<F>() == 4 { 1e-5 } else { 1e-12 };

    for host in [
        with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 73),
        with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 79),
        with_permuted_vertices(&cube_box(Cell3::Prism, 2, 1), 83),
        with_permuted_vertices(&mixed_box(2, 1), 89),
    ] {
        let mut mesh: Mesh<F, D3, D3> = host.build(client).unwrap();
        mesh.create_entities_for(&p4, Continuity::Continuous)
            .unwrap();
        let sp = FunctionSpace::new(&mesh, p4, Continuity::Continuous, &[]).unwrap();
        let nodes: Vec<f64> = mesh
            .nodes()
            .to_host()
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        let mut seen: Vec<Option<[f64; 3]>> = vec![None; sp.index_map().num_local()];
        let mut shared_hits = 0usize;

        for (b, cb) in mesh.cell_blocks().iter().enumerate() {
            let dm = sp.dofmap(b);
            let el = &dm.element;
            let el1 = p1.element(cb.cell.into()).unwrap();
            let nv = el1.dim();
            let tab = el1.tabulate(el.interpolation_points(), 0).unwrap();
            let (dim, ds, dofs) = (
                el.dim(),
                dm.dofs.stride as usize,
                dm.dofs.data.to_host().unwrap(),
            );
            let gb = mesh.geometry_block(b);
            let (gs, gdofs) = (gb.dofmap.stride as usize, gb.dofmap.data.to_host().unwrap());
            for c in 0..cb.index_map.num_local() {
                for k in 0..dim {
                    let mut x = [0.0f64; 3];
                    for v in 0..nv {
                        let w = tab.values[k * nv + v];
                        let nid = gdofs[c * gs + v] as usize;
                        for ax in 0..3 {
                            x[ax] += w * nodes[nid * 3 + ax];
                        }
                    }
                    let dof = dofs[c * ds + k] as usize;
                    if let Some(prev) = seen[dof] {
                        for ax in 0..3 {
                            assert!(
                                (prev[ax] - x[ax]).abs() <= tol,
                                "DOF {dof} physical mismatch: prev={prev:?}, got={x:?}"
                            );
                        }
                        shared_hits += 1;
                    } else {
                        seen[dof] = Some(x);
                    }
                }
            }
        }
        assert!(shared_hits > 0);
    }
}

#[test]
fn continuous_lagrange_dofs_agree_at_physical_interpolation_points() {
    run_real!(check_lagrange_physical_points);
}
