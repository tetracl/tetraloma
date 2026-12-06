//! M14 single-rank acceptance tests A6, A7, A8, A12 and A14 for `FunctionSpace` and
//! `Mesh::create_entities_for`.

use cubecl::prelude::Client;
use tetraloma::{
    Cell2, Cell3, CellType, Comm, CommDyn, CoordinateElement, D1, D2, D3, DeviceGrid, Dim,
    EmbeddedIn, GhostMode, GridError, Mesh, MeshBuilder, NodeFamily, Real, TopoDim,
};
use tetraloma_element::{Family, MapType, Variant};
use tetraloma_function::{Continuity, ElementFamily, FunctionSpace};
use tetraloma_testing::{
    HostMesh, ThreadComm, cube_box, interval_box, mixed_box, mixed_surface, square_box, test_client,
};

use crate::{ef, run_real};

fn lag(p: u32) -> ElementFamily {
    ef(
        Family::Lagrange,
        p,
        Variant::Nodal(NodeFamily::Equispaced),
        None,
    )
}

fn check_a6<F: Real>(client: &Client) {
    let n1 = ef(Family::N1curl, 1, Variant::Legendre, None);
    let rt1 = ef(Family::RaviartThomas, 1, Variant::Legendre, None);
    let expect_missing = |err: Option<GridError>, d: usize, ctx: &str| {
        assert!(
            matches!(err, Some(GridError::EntitiesNotCreated(x)) if x == d),
            "{ctx}: {err:?}"
        );
    };
    for cell in [Cell2::Triangle, Cell2::Quadrilateral] {
        let m: Mesh<F, D2, D2> = square_box(cell, 2, 1).build(client).unwrap();
        for f in [lag(2), n1, rt1] {
            expect_missing(
                FunctionSpace::new(&m, f, Continuity::Continuous, &[]).err(),
                1,
                "2D",
            );
        }
    }
    for cell in [Cell3::Tetrahedron, Cell3::Hexahedron] {
        let mut m: Mesh<F, D3, D3> = cube_box(cell, 2, 1).build(client).unwrap();
        for f in [lag(2), lag(3), n1] {
            expect_missing(
                FunctionSpace::new(&m, f, Continuity::Continuous, &[]).err(),
                1,
                "3D",
            );
        }
        // RT1 in 3D needs faces (d = 2) only, not edges.
        expect_missing(
            FunctionSpace::new(&m, rt1, Continuity::Continuous, &[]).err(),
            2,
            "3D RT1",
        );
        m.create_entities(1).unwrap();
        for f in [lag(3), rt1] {
            expect_missing(
                FunctionSpace::new(&m, f, Continuity::Continuous, &[]).err(),
                2,
                "3D d=1",
            );
        }
    }
}

/// M14 A6: `FunctionSpace::new` returns `EntitiesNotCreated(d)` for a mesh lacking a needed `d`.
#[test]
fn new_returns_entities_not_created() {
    run_real!(check_a6);
}

fn check_create_for<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    host: &HostMesh,
    cases: &[(ElementFamily, Continuity, &[usize])],
) {
    for &(f, cont, want) in cases {
        let mut m: Mesh<F, TD, GD> = host.build(client).unwrap();
        let cells: Vec<CellType> = m.cell_blocks().iter().map(|b| b.cell.into()).collect();
        assert_eq!(f.dof_dimensions(&cells, cont), want, "{f:?} {cont:?}");
        m.create_entities_for(&f, cont).unwrap();
        let _sp = FunctionSpace::new(&m, f, cont, &[]).unwrap();
        for d in 0..TD::N {
            if want.contains(&d) {
                assert!(m.entity_blocks(d).is_ok(), "{f:?}: dim {d} missing");
            } else {
                assert!(
                    matches!(m.entity_blocks(d), Err(GridError::EntitiesNotCreated(x)) if x == d)
                );
            }
        }
    }
}

fn check_a7<F: Real>(client: &Client) {
    let (c, dc) = (Continuity::Continuous, Continuity::Discontinuous);
    let n1 = |p| ef(Family::N1curl, p, Variant::Legendre, None);
    let rt = |p| ef(Family::RaviartThomas, p, Variant::Legendre, None);

    check_create_for::<F, D1, D1>(
        client,
        &interval_box(2, 1),
        &[
            (lag(1), c, &[]),
            (lag(2), c, &[]),
            (lag(3), c, &[]),
            (lag(2), dc, &[]),
        ],
    );
    let cases_2d = [
        (lag(1), c, &[][..]),
        (lag(2), c, &[1][..]),
        (lag(3), c, &[1][..]),
        (n1(1), c, &[1][..]),
        (n1(2), c, &[1][..]),
        (rt(1), c, &[1][..]),
        (rt(2), c, &[1][..]),
        (lag(2), dc, &[][..]),
    ];
    check_create_for::<F, D2, D2>(client, &square_box(Cell2::Triangle, 2, 1), &cases_2d);
    check_create_for::<F, D2, D3>(client, &mixed_surface(0, 1), &cases_2d);
    check_create_for::<F, D3, D3>(
        client,
        &cube_box(Cell3::Tetrahedron, 2, 1),
        &[
            (lag(1), c, &[]),
            (lag(2), c, &[1]),
            (lag(3), c, &[1, 2]),
            (n1(1), c, &[1]),
            (n1(2), c, &[1, 2]),
            (rt(1), c, &[2]),
            (rt(2), c, &[2]),
            (lag(2), dc, &[]),
        ],
    );
    check_create_for::<F, D3, D3>(
        client,
        &cube_box(Cell3::Hexahedron, 2, 1),
        &[
            (lag(1), c, &[]),
            (lag(2), c, &[1, 2]),
            (lag(3), c, &[1, 2]),
            (n1(1), c, &[1]),
            (n1(2), c, &[1, 2]),
            (rt(1), c, &[2]),
            (rt(2), c, &[2]),
            (n1(2), dc, &[]),
        ],
    );
    check_create_for::<F, D3, D3>(
        client,
        &mixed_box(2, 1),
        &[
            (lag(1), c, &[]),
            (lag(2), c, &[1, 2]),
            (lag(3), c, &[1, 2]),
            (lag(2), dc, &[]),
        ],
    );
}

/// M14 A7: after `create_entities_for`, `FunctionSpace::new` succeeds and no extra entity
/// dimension outside `dof_dimensions` exists.
#[test]
fn create_entities_for_creates_exact_dof_dimensions() {
    run_real!(check_a7);
}

fn check_dg_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    host: &HostMesh,
    has_gll: bool,
    has_vec: bool,
) {
    let m: Mesh<F, TD, GD> = host.build(client).unwrap();
    for d in 0..TD::N {
        assert!(m.entity_blocks(d).is_err());
    }
    let mut variants = vec![Variant::Nodal(NodeFamily::Equispaced), Variant::Legendre];
    if has_gll {
        variants.push(Variant::Nodal(NodeFamily::Gll));
    }
    for v in variants {
        for map in [None, Some(MapType::L2Piola)] {
            for p in 0..=4 {
                FunctionSpace::new(
                    &m,
                    ef(Family::Lagrange, p, v, map),
                    Continuity::Discontinuous,
                    &[],
                )
                .unwrap();
            }
        }
    }
    if has_vec {
        for fam in [Family::N1curl, Family::RaviartThomas] {
            for p in 1..=4 {
                FunctionSpace::new(
                    &m,
                    ef(fam, p, Variant::Legendre, None),
                    Continuity::Discontinuous,
                    &[],
                )
                .unwrap();
            }
        }
    }
    for d in 0..TD::N {
        assert!(matches!(m.entity_blocks(d), Err(GridError::EntitiesNotCreated(x)) if x == d));
    }
}

fn check_a8<F: Real>(client: &Client) {
    check_dg_mesh::<F, D1, D1>(client, &interval_box(2, 1), true, false);
    check_dg_mesh::<F, D2, D2>(client, &square_box(Cell2::Triangle, 2, 1), true, true);
    check_dg_mesh::<F, D2, D2>(client, &square_box(Cell2::Quadrilateral, 2, 1), true, true);
    check_dg_mesh::<F, D2, D3>(client, &mixed_surface(0, 1), true, true);
    check_dg_mesh::<F, D3, D3>(client, &cube_box(Cell3::Tetrahedron, 1, 1), true, true);
    check_dg_mesh::<F, D3, D3>(client, &cube_box(Cell3::Hexahedron, 1, 1), true, true);
    check_dg_mesh::<F, D3, D3>(client, &cube_box(Cell3::Prism, 1, 1), true, false);
    check_dg_mesh::<F, D3, D3>(client, &cube_box(Cell3::Pyramid, 1, 1), false, false);
    check_dg_mesh::<F, D3, D3>(client, &mixed_box(2, 1), false, false);
}

/// M14 A8: a discontinuous space is created on a mesh without created entities.
#[test]
fn discontinuous_space_needs_no_entities() {
    run_real!(check_a8);
}

fn check_geom_on_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    m: &Mesh<F, TD, GD, C>,
    p: u32,
    nf: NodeFamily,
) {
    let sp = FunctionSpace::geometry(m).unwrap();
    assert_eq!(
        (sp.block_shape(), sp.block_size(), sp.continuity()),
        (&[GD::N][..], GD::N, Continuity::Continuous)
    );
    assert_eq!(
        sp.family(),
        ef(Family::Lagrange, p, Variant::Nodal(nf), None)
    );
    for b in 0..m.cell_blocks().len() {
        let (dm, gb) = (sp.dofmap(b), m.geometry_block(b));
        assert_eq!(
            (dm.dofs.stride, dm.dofs.data.len()),
            (gb.dofmap.stride, gb.dofmap.data.len())
        );
        assert_eq!(
            dm.dofs.data.handle().clone().binding().claim_key(),
            gb.dofmap.data.handle().clone().binding().claim_key(),
        );
        assert_eq!(
            dm.dofs.data.to_host().unwrap(),
            gb.dofmap.data.to_host().unwrap()
        );
        assert!(dm.signs.is_none() && !dm.dense_transforms);
    }
    let (sim, nim) = (sp.index_map(), m.node_index_map());
    assert_eq!(
        (
            sim.owned_range(),
            sim.ghosts(),
            sim.ghost_owners(),
            sim.size_global(),
            sp.num_global_dofs()
        ),
        (
            nim.owned_range(),
            nim.ghosts(),
            nim.ghost_owners(),
            nim.size_global(),
            nim.size_global() as u64
        ),
    );
    for d in 0..TD::N {
        assert!(m.entity_blocks(d).is_err());
    }
}

fn check_geom_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    host: &HostMesh,
    p: u32,
    nf: NodeFamily,
) {
    let m: Mesh<F, TD, GD> = host.build(client).unwrap();
    check_geom_on_mesh(&m, p, nf);
}

fn check_a12<F: Real>(client: &Client) {
    for p in [1, 2, 3] {
        for nf in [NodeFamily::Equispaced, NodeFamily::Gll] {
            let f = |h: HostMesh| h.with_node_family(nf);
            check_geom_mesh::<F, D1, D1>(client, &f(interval_box(2, p)), p, nf);
            check_geom_mesh::<F, D2, D2>(client, &f(square_box(Cell2::Triangle, 2, p)), p, nf);
            check_geom_mesh::<F, D2, D2>(client, &f(square_box(Cell2::Quadrilateral, 2, p)), p, nf);
            check_geom_mesh::<F, D2, D3>(client, &f(mixed_surface(0, p)), p, nf);
            check_geom_mesh::<F, D3, D3>(client, &f(cube_box(Cell3::Tetrahedron, 1, p)), p, nf);
            check_geom_mesh::<F, D3, D3>(client, &f(cube_box(Cell3::Hexahedron, 1, p)), p, nf);
        }
        check_geom_mesh::<F, D3, D3>(client, &mixed_box(2, p), p, NodeFamily::Equispaced);
    }
    // Multi-rank check so non-empty `ghosts()` and `ghost_owners()` are compared against
    // `node_index_map()`.
    let tet2 = cube_box(Cell3::Tetrahedron, 2, 2);
    for n_ranks in [2, 3, 4] {
        let ghosts: usize = ThreadComm::run(n_ranks, |comm| {
            let c = test_client();
            // Clear `HostMesh::chunk`'s auto-generated boundary facet tags so `build_on` does not
            // create `entity_blocks(2)` before `check_geom_on_mesh` asserts zero created entities.
            let mut chunk = tet2.chunk(comm.rank(), comm.size());
            chunk.tags.clear();
            chunk.tag_names.clear();
            let m = chunk
                .builder::<F, D3, D3>(&c)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm)
                .unwrap();
            check_geom_on_mesh(&m, 2, NodeFamily::Equispaced);
            m.node_index_map().ghosts().len()
        })
        .into_iter()
        .sum();
        assert!(
            ghosts > 0,
            "n_ranks={n_ranks}: expected non-empty node ghosts"
        );
    }
    // Mixed-degree mesh (P1 triangle + P2 quadrilateral) must return SpaceMismatch.
    let q2 = square_box(Cell2::Quadrilateral, 1, 2);
    let mut nodes = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    nodes.extend(
        q2.nodes
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|xy| [xy[0] + 2.0, xy[1]]),
    );
    let q_cells: Vec<u32> = q2.blocks[0].cells.iter().map(|&i| i + 3).collect();
    let ce = |cell, degree| CoordinateElement {
        cell,
        degree,
        family: NodeFamily::Equispaced,
    };
    let mixed_deg = MeshBuilder::<F, D2, D2>::new(client)
        .nodes(&nodes, None)
        .cell_block(ce(Cell2::Triangle, 1), &[0, 1, 2], None)
        .cell_block(ce(Cell2::Quadrilateral, 2), &q_cells, None)
        .build()
        .unwrap();
    assert!(matches!(
        FunctionSpace::geometry(&mixed_deg),
        Err(GridError::SpaceMismatch(_))
    ));
}

/// M14 A12: the geometry space's dofmaps and `IndexMap` are the geometry blocks' and node map.
#[test]
fn geometry_space_shares_geometry_blocks_and_node_map() {
    run_real!(check_a12);
}

fn check_a14<F: Real>(client: &Client) {
    let mut m: Mesh<F, D2, D2> = square_box(Cell2::Triangle, 2, 1).build(client).unwrap();
    m.create_entities(1).unwrap();
    let (c, dc) = (Continuity::Continuous, Continuity::Discontinuous);
    let (eq, gll, leg) = (
        Variant::Nodal(NodeFamily::Equispaced),
        Variant::Nodal(NodeFamily::Gll),
        Variant::Legendre,
    );
    let expect_mm = |f, cont, shape: &[usize]| {
        assert!(
            matches!(
                FunctionSpace::new(&m, f, cont, shape),
                Err(GridError::SpaceMismatch(_))
            ),
            "{f:?} {cont:?} {shape:?}"
        );
    };
    for p in 0..=4 {
        expect_mm(ef(Family::Lagrange, p, leg, None), c, &[]);
    }
    for v in [eq, gll] {
        expect_mm(ef(Family::Lagrange, 0, v, None), c, &[]);
    }
    for (v, p) in [(eq, 1), (eq, 2), (gll, 1), (leg, 0), (leg, 1)] {
        expect_mm(ef(Family::Lagrange, p, v, Some(MapType::L2Piola)), c, &[]);
    }
    for f in [
        ef(Family::Lagrange, 1, eq, Some(MapType::CovariantPiola)),
        ef(Family::Lagrange, 1, eq, Some(MapType::ContravariantPiola)),
        ef(Family::Lagrange, 1, eq, Some(MapType::Identity)),
        ef(Family::N1curl, 1, leg, Some(MapType::L2Piola)),
        ef(Family::RaviartThomas, 1, leg, Some(MapType::L2Piola)),
    ] {
        for cont in [c, dc] {
            expect_mm(f, cont, &[]);
        }
    }
    for shape in [&[0][..], &[4][..], &[2, 0][..], &[1, 4][..], &[1, 1, 1][..]] {
        for cont in [c, dc] {
            expect_mm(lag(1), cont, shape);
        }
    }
}

/// M14 A14: `Legendre` Lagrange or `map = Some(L2Piola)` in a continuous space (and invalid map
/// overrides or block shapes) return `SpaceMismatch`.
#[test]
fn legendre_or_l2_piola_continuous_returns_space_mismatch() {
    run_real!(check_a14);
}

fn check_dg_details<F: Real>(client: &Client) {
    // Discontinuous tetrahedral N1curl/RaviartThomas at p = 2, 3: no signs, no dense transforms,
    // and multi-word writer bitsets (dim > 32 at p = 3: N1curl dim = 45, RT dim = 36).
    let tet: Mesh<F, D3, D3> = cube_box(Cell3::Tetrahedron, 1, 1).build(client).unwrap();
    let n_cells = tet.cell_blocks()[0].index_map.num_local();
    for fam in [Family::N1curl, Family::RaviartThomas] {
        for p in [2, 3] {
            let f = ef(fam, p, Variant::Legendre, None);
            let sp = FunctionSpace::new(&tet, f, Continuity::Discontinuous, &[]).unwrap();
            assert_eq!(sp.family(), f);
            assert_eq!(sp.continuity(), Continuity::Discontinuous);
            assert_eq!(sp.grid().cell_blocks().len(), 1);
            let dm = sp.dofmap(0);
            let dim = dm.element.dim();
            assert!(dm.signs.is_none() && !dm.dense_transforms);
            assert_eq!(sp.num_global_dofs(), (n_cells * dim) as u64);
            assert_eq!(sp.index_map().size_global() as u64, sp.num_global_dofs());
            assert_eq!(dm.dofs.stride as usize, dim);
            let expected_dofs: Vec<u32> = (0..(n_cells * dim) as u32).collect();
            assert_eq!(dm.dofs.data.to_host().unwrap(), expected_dofs);
            let ws = dim.div_ceil(32);
            assert_eq!(dm.writers.stride as usize, ws);
            let writers = dm.writers.data.to_host().unwrap();
            let last_mask = if dim.is_multiple_of(32) {
                u32::MAX
            } else {
                (1_u32 << (dim % 32)) - 1
            };
            for c in 0..n_cells {
                for w in 0..ws {
                    let want = if w + 1 == ws { last_mask } else { u32::MAX };
                    assert_eq!(writers[c * ws + w], want);
                }
            }
        }
    }

    // Valid block shapes [], [2], [3], [2, 3]; num_global_dofs is unblocked.
    let sq: Mesh<F, D2, D2> = square_box(Cell2::Triangle, 2, 1).build(client).unwrap();
    let base_dofs = (sq.cell_blocks()[0].index_map.num_local() * 3) as u64;
    for (shape, want_size) in [(&[][..], 1), (&[2][..], 2), (&[3][..], 3), (&[2, 3][..], 6)] {
        let sp = FunctionSpace::new(&sq, lag(1), Continuity::Discontinuous, shape).unwrap();
        assert_eq!(sp.block_shape(), shape);
        assert_eq!(sp.block_size(), want_size);
        assert_eq!(sp.num_global_dofs(), base_dofs);
    }
}

#[test]
fn discontinuous_tet_vec_elements_and_block_shapes() {
    run_real!(check_dg_details);
}

fn check_dg_multirank<F: Real>() {
    use tetraloma::DeviceBuffer;

    // Multi-rank discontinuous numbering, dofmaps, writers and forward scatter on mixed_box.
    let host = mixed_box(2, 1);
    let serial_mesh: Mesh<F, D3, D3> = host.build(&test_client()).unwrap();
    let f = lag(2);
    let serial_sp = FunctionSpace::new(&serial_mesh, f, Continuity::Discontinuous, &[3]).unwrap();
    let serial_total = serial_sp.num_global_dofs();

    for n_ranks in [2, 3, 4] {
        let ranges = ThreadComm::run(n_ranks, |comm| {
            let client = test_client();
            let mesh = host
                .chunk(comm.rank(), comm.size())
                .builder::<F, D3, D3>(&client)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm)
                .unwrap();
            let sp = FunctionSpace::new(&mesh, f, Continuity::Discontinuous, &[3]).unwrap();
            let im = sp.index_map();
            assert_eq!(sp.num_global_dofs(), serial_total);
            assert_eq!(im.size_global() as u64, serial_total);
            assert_eq!((sp.block_shape(), sp.block_size()), (&[3][..], 3));

            // Forward scatter of (block, global cell id, slot k) verifies both IndexMap ghosts
            // and the ghost-cell branch of `fill_dg_dofs_kernel`.
            let encode = |b: usize, gcell: i64, k: usize| -> u32 {
                ((b as u32) << 24) | ((gcell as u32) << 8) | (k as u32)
            };
            let mut tags = vec![u32::MAX; im.num_local()];
            let mut writer_hits = vec![0_usize; im.num_local()];
            let block_dofs: Vec<Vec<u32>> = (0..mesh.cell_blocks().len())
                .map(|b| sp.dofmap(b).dofs.data.to_host().unwrap())
                .collect();
            for (b, cb) in mesh.cell_blocks().iter().enumerate() {
                let dm = sp.dofmap(b);
                let dim = dm.element.dim();
                let (n_owned, n_local) = (cb.index_map.num_owned(), cb.index_map.num_local());
                let dofs = &block_dofs[b];
                let writers = dm.writers.data.to_host().unwrap();
                let ws = dm.writers.stride as usize;
                assert_eq!(ws, dim.div_ceil(32));
                for c in 0..n_local {
                    for k in 0..dim {
                        let dof = dofs[c * dim + k] as usize;
                        let bit = (writers[c * ws + k / 32] >> (k % 32)) & 1;
                        if c < n_owned {
                            assert!(dof < im.num_owned());
                            assert_eq!(bit, 1);
                            writer_hits[dof] += 1;
                            tags[dof] = encode(b, cb.index_map.owned_range().0 + c as i64, k);
                        } else {
                            assert!(dof >= im.num_owned() && dof < im.num_local());
                            assert_eq!(bit, 0);
                        }
                    }
                }
            }
            assert!(writer_hits[..im.num_owned()].iter().all(|&h| h == 1));
            assert!(writer_hits[im.num_owned()..].iter().all(|&h| h == 0));

            let scatterer = im.scatterer(&client, 1).unwrap();
            let mut tag_buf = DeviceBuffer::from_host(&client, &tags).unwrap();
            scatterer.forward(&mut tag_buf).unwrap();
            let got_tags = tag_buf.to_host().unwrap();
            for (b, cb) in mesh.cell_blocks().iter().enumerate() {
                let dim = sp.dofmap(b).element.dim();
                let (n_owned, n_local) = (cb.index_map.num_owned(), cb.index_map.num_local());
                let dofs = &block_dofs[b];
                for c in n_owned..n_local {
                    let gcell = cb.index_map.ghosts()[c - n_owned];
                    for k in 0..dim {
                        let dof = dofs[c * dim + k] as usize;
                        assert_eq!(got_tags[dof], encode(b, gcell, k));
                    }
                }
            }

            // Also verify ghost DOF global numbers directly via forward scatter of global ids.
            let mut vals: Vec<u32> = (0..im.num_owned())
                .map(|i| (im.owned_range().0 + i as i64) as u32)
                .collect();
            vals.resize(im.num_local(), u32::MAX);
            let mut buf = DeviceBuffer::from_host(&client, &vals).unwrap();
            scatterer.forward(&mut buf).unwrap();
            let got = buf.to_host().unwrap();
            for (g, &gid) in im.ghosts().iter().enumerate() {
                assert_eq!(got[im.num_owned() + g], gid as u32);
            }
            (im.owned_range(), im.num_ghosts())
        });

        let mut cursor = 0_i64;
        let mut total_ghosts = 0_usize;
        for ((begin, end), ng) in ranges {
            assert_eq!(begin, cursor);
            assert!(end >= begin);
            cursor = end;
            total_ghosts += ng;
        }
        assert_eq!(cursor as u64, serial_total);
        assert!(total_ghosts > 0, "n_ranks={n_ranks}: expected ghosts");
    }
}

#[test]
fn discontinuous_multirank_numbering_and_writers() {
    check_dg_multirank::<f32>();
    if tetraloma_testing::supports::<f64>(&test_client()) {
        check_dg_multirank::<f64>();
    }
}

fn verify_writers_owned_first<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    mesh: &Mesh<F, TD, GD, C>,
    sp: &FunctionSpace<'_, Mesh<F, TD, GD, C>>,
) -> bool {
    let im = sp.index_map();
    let (num_owned, num_local) = (im.num_owned(), im.num_local());
    let mut count = vec![0usize; num_local];
    let mut minimal: Vec<Option<(bool, usize, usize, usize)>> = vec![None; num_local];
    let mut flagged: Vec<Option<(bool, usize, usize, usize)>> = vec![None; num_local];
    let mut earliest_ghost_block: Vec<Option<usize>> = vec![None; num_local];

    for (b, cb) in mesh.cell_blocks().iter().enumerate() {
        let dm = sp.dofmap(b);
        let (dim, n_cells, n_owned) = (
            dm.element.dim(),
            cb.index_map.num_local(),
            cb.index_map.num_owned(),
        );
        let (ds, dofs) = (dm.dofs.stride as usize, dm.dofs.data.to_host().unwrap());
        let (ws, writers) = (
            dm.writers.stride as usize,
            dm.writers.data.to_host().unwrap(),
        );
        assert_eq!(ws, dim.div_ceil(32));
        if !dim.is_multiple_of(32) {
            let high_mask = !((1u32 << (dim % 32)) - 1);
            assert!((0..n_cells).all(|c| writers[c * ws + ws - 1] & high_mask == 0));
        }
        for c in 0..n_cells {
            let is_ghost = c >= n_owned;
            for (slot, &dof_u) in dofs[c * ds..c * ds + dim].iter().enumerate() {
                let dof = dof_u as usize;
                assert!(dof < num_local);
                if is_ghost {
                    earliest_ghost_block[dof] =
                        Some(earliest_ghost_block[dof].map_or(b, |p| p.min(b)));
                }
                let key = (is_ghost, b, c, slot);
                minimal[dof] = Some(minimal[dof].map_or(key, |p| p.min(key)));
                if ((writers[c * ws + slot / 32] >> (slot % 32)) & 1) != 0 {
                    count[dof] += 1;
                    flagged[dof] = Some(key);
                }
            }
        }
    }

    let mut saw_earlier_ghost_lose = false;
    for dof in 0..num_owned {
        assert_eq!(count[dof], 1, "owned dof {dof}");
        let fk = flagged[dof].unwrap();
        assert!(!fk.0 && Some(fk) == minimal[dof], "owned dof {dof}: {fk:?}");
        if earliest_ghost_block[dof].is_some_and(|gb| gb < fk.1) {
            saw_earlier_ghost_lose = true;
        }
    }
    assert!(count[num_owned..].iter().all(|&n| n == 0));
    saw_earlier_ghost_lose
}

fn check_geom_edge_cases_and_writers<F: Real>() {
    let client = test_client();

    // 1. Empty mesh (zero cell blocks) uses (Lagrange, 1, Nodal(Equispaced)) and block_shape [GD].
    let mut vol: Mesh<F, D3, D3> = cube_box(Cell3::Tetrahedron, 1, 2).build(&client).unwrap();
    vol.create_entities(2).unwrap();
    let (mut surface, _) = vol.boundary().unwrap();
    surface.create_entities(1).unwrap();
    let (empty, _) = surface.boundary().unwrap();
    assert!(empty.cell_blocks().is_empty());
    let sp_empty = FunctionSpace::geometry(&empty).unwrap();
    assert_eq!(sp_empty.family(), lag(1));
    assert_eq!(sp_empty.continuity(), Continuity::Continuous);
    assert_eq!(
        (sp_empty.block_shape(), sp_empty.block_size()),
        (&[3][..], 3)
    );
    assert_eq!(
        (sp_empty.num_global_dofs(), sp_empty.index_map().num_local()),
        (0, 0)
    );

    // 2. Mixed node-family mesh (P2 Equispaced triangle + P2 GLL quad) returns SpaceMismatch.
    let t2 = square_box(Cell2::Triangle, 1, 2);
    let q2 = square_box(Cell2::Quadrilateral, 1, 2).with_node_family(NodeFamily::Gll);
    let mut nodes = t2.nodes.clone();
    let t_count = (t2.nodes.len() / 2) as u32;
    nodes.extend(
        q2.nodes
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|xy| [xy[0] + 2.0, xy[1]]),
    );
    let q_cells: Vec<u32> = q2.blocks[0].cells.iter().map(|&i| i + t_count).collect();
    let mixed_fam = MeshBuilder::<F, D2, D2>::new(&client)
        .nodes(&nodes, None)
        .cell_block(
            CoordinateElement {
                cell: Cell2::Triangle,
                degree: 2,
                family: NodeFamily::Equispaced,
            },
            &t2.blocks[0].cells,
            None,
        )
        .cell_block(
            CoordinateElement {
                cell: Cell2::Quadrilateral,
                degree: 2,
                family: NodeFamily::Gll,
            },
            &q_cells,
            None,
        )
        .build()
        .unwrap();
    assert!(matches!(
        FunctionSpace::geometry(&mixed_fam),
        Err(GridError::SpaceMismatch(_))
    ));

    // 3. Multi-rank (1-4 ranks) owned-first writer bits on single-type and mixed geometry meshes.
    let tet2 = cube_box(Cell3::Tetrahedron, 2, 2);
    let mixed2 = mixed_box(2, 2);
    let mut saw_mixed_earlier_ghost_lose = false;
    for (is_mixed, host, modes) in [
        (false, &tet2, &[GhostMode::SharedFacet][..]),
        (
            true,
            &mixed2,
            &[
                GhostMode::SharedFacet,
                GhostMode::SharedVertex { layers: 1 },
            ][..],
        ),
    ] {
        for &mode in modes {
            for n_ranks in 1..=4 {
                let hits = ThreadComm::run(n_ranks, |comm| {
                    let c = test_client();
                    let mut chunk = host.chunk(comm.rank(), comm.size());
                    chunk.tags.clear();
                    chunk.tag_names.clear();
                    let mesh = chunk
                        .builder::<F, D3, D3>(&c)
                        .unwrap()
                        .ghosts(mode)
                        .build_on(comm)
                        .unwrap();
                    let sp = FunctionSpace::geometry(&mesh).unwrap();
                    verify_writers_owned_first(&mesh, &sp)
                });
                if is_mixed && n_ranks >= 2 && hits.into_iter().any(|h| h) {
                    saw_mixed_earlier_ghost_lose = true;
                }
            }
        }
    }
    assert!(
        saw_mixed_earlier_ghost_lose,
        "expected mixed_box multi-rank runs to exercise an earlier-block ghost cell losing to a later-block owned cell"
    );
}

#[test]
fn geometry_space_edge_cases_and_multirank_writers() {
    check_geom_edge_cases_and_writers::<f32>();
    if tetraloma_testing::supports::<f64>(&test_client()) {
        check_geom_edge_cases_and_writers::<f64>();
    }
}

fn check_tagged_space<
    F: Real + tetraloma_function::FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
>(
    mesh: &Mesh<F, TD, GD, C>,
    family: ElementFamily,
    serial_dofs: u64,
) -> ((i64, i64), usize) {
    let sp = FunctionSpace::new(mesh, family, Continuity::Continuous, &[]).unwrap();
    assert_eq!(sp.num_global_dofs(), serial_dofs);
    verify_writers_owned_first(mesh, &sp);
    let im = sp.index_map();
    let (owned, local, (begin, end)) = (im.num_owned(), im.num_local(), im.owned_range());
    let mut vals: Vec<F> = (0..owned)
        .map(|i| F::narrow((begin + i as i64 + 1) as f64))
        .collect();
    vals.resize(local, F::narrow(-1.0));
    let buf = tetraloma::DeviceBuffer::from_host(mesh.client(), &vals).unwrap();
    let mut gf = tetraloma_function::GridFunction::<_, F>::from_coefficients(&sp, buf).unwrap();
    gf.update_ghosts().unwrap();
    let fwd = gf.coefficients().to_host().unwrap();
    for (g, &gid) in im.ghosts().iter().enumerate() {
        assert_eq!(fwd[owned + g].widen(), F::narrow((gid + 1) as f64).widen());
    }
    gf.accumulate_ghosts().unwrap();
    let acc = gf.coefficients().to_host().unwrap();
    assert!(acc[owned..].iter().all(|v| v.widen().to_bits() == 0));
    ((begin, end), im.num_ghosts())
}

fn check_tagged_multirank<F: Real + tetraloma_function::FieldScalar<Real = F>>() {
    let n1_2 = ef(Family::N1curl, 2, Variant::Legendre, None);
    let rt_1 = ef(Family::RaviartThomas, 1, Variant::Legendre, None);
    let (tri_host, tet_host) = (
        square_box(Cell2::Triangle, 3, 1),
        cube_box(Cell3::Tetrahedron, 2, 1),
    );
    let mut tri_ser: Mesh<F, D2, D2> = tri_host.build(&test_client()).unwrap();
    tri_ser.create_entities(1).unwrap();
    let mut tet_ser: Mesh<F, D3, D3> = tet_host.build(&test_client()).unwrap();
    tet_ser.create_entities(1).unwrap();
    tet_ser.create_entities(2).unwrap();
    let count_2d = |f| {
        FunctionSpace::new(&tri_ser, f, Continuity::Continuous, &[])
            .unwrap()
            .num_global_dofs()
    };
    let count_3d = |f| {
        FunctionSpace::new(&tet_ser, f, Continuity::Continuous, &[])
            .unwrap()
            .num_global_dofs()
    };
    let (tri_p2_n, tri_n1_n) = (count_2d(lag(2)), count_2d(n1_2));
    let (tet_rt_n, tet_p3_n) = (count_3d(rt_1), count_3d(lag(3)));

    for n_ranks in [2, 3] {
        let results = ThreadComm::run(n_ranks, |comm| {
            let c = test_client();
            // 2D tagged mesh: `build_on` pre-creates tagged boundary edges (d = 1).
            let tri = tri_host
                .chunk(comm.rank(), comm.size())
                .builder::<F, D2, D2>(&c)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm.clone())
                .unwrap();
            assert!(tri.entity_blocks(1).is_ok());
            assert!(tri.tags().physical(1).is_some());
            let r_p2 = check_tagged_space(&tri, lag(2), tri_p2_n);
            let r_n1 = check_tagged_space(&tri, n1_2, tri_n1_n);

            // 3D tagged mesh: `build_on` pre-creates tagged boundary faces (d = 2), not edges (d = 1).
            let mut tet = tet_host
                .chunk(comm.rank(), comm.size())
                .builder::<F, D3, D3>(&c)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm)
                .unwrap();
            let faces_before: Vec<_> = tet
                .entity_blocks(2)
                .unwrap()
                .iter()
                .map(|eb| {
                    (
                        eb.index_map.owned_range(),
                        eb.index_map.size_global(),
                        eb.vertices.data.handle().clone().binding().claim_key(),
                    )
                })
                .collect();
            let tags_before = tet
                .tags()
                .physical(2)
                .map(|t| (t.indices.to_host().unwrap(), t.values.to_host().unwrap()));
            assert!(tags_before.is_some());
            assert!(matches!(
                tet.entity_blocks(1),
                Err(GridError::EntitiesNotCreated(1))
            ));
            let r_rt = check_tagged_space(&tet, rt_1, tet_rt_n);
            assert!(matches!(
                FunctionSpace::new(&tet, lag(3), Continuity::Continuous, &[]),
                Err(GridError::EntitiesNotCreated(1))
            ));
            tet.create_entities_for(&lag(3), Continuity::Continuous)
                .unwrap();
            assert!(tet.entity_blocks(1).is_ok());
            let faces_after: Vec<_> = tet
                .entity_blocks(2)
                .unwrap()
                .iter()
                .map(|eb| {
                    (
                        eb.index_map.owned_range(),
                        eb.index_map.size_global(),
                        eb.vertices.data.handle().clone().binding().claim_key(),
                    )
                })
                .collect();
            let tags_after = tet
                .tags()
                .physical(2)
                .map(|t| (t.indices.to_host().unwrap(), t.values.to_host().unwrap()));
            assert_eq!(faces_after, faces_before);
            assert_eq!(tags_after, tags_before);
            let r_p3 = check_tagged_space(&tet, lag(3), tet_p3_n);
            [r_p2, r_n1, r_rt, r_p3]
        });
        for (idx, want) in [tri_p2_n, tri_n1_n, tet_rt_n, tet_p3_n]
            .into_iter()
            .enumerate()
        {
            let mut ghosts = 0usize;
            let end = results.iter().fold(0i64, |cur, r| {
                assert_eq!(r[idx].0.0, cur);
                ghosts += r[idx].1;
                r[idx].0.1
            });
            assert_eq!(end as u64, want);
            assert!(ghosts > 0, "n_ranks={n_ranks} idx={idx}: expected ghosts");
        }
    }
}

/// M14 gate G15: multi-rank `FunctionSpace` construction on meshes that retain boundary physical
/// tags (so `build_on` pre-creates tagged facets).
#[test]
fn multirank_tagged_mesh_preserves_precreated_facets() {
    check_tagged_multirank::<f32>();
    if tetraloma_testing::supports::<f64>(&test_client()) {
        check_tagged_multirank::<f64>();
    }
}
