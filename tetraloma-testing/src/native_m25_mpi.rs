//! Collective native CPU checks of `Mesh::orient` and the submeshes (docs/plans/M25.md, A3),
//! shared by `Serial`, `ThreadComm` and the MPI test executable.

use std::collections::BTreeMap;

use tetraloma::prelude::*;
use tetraloma::{Codim1, DeviceBuffer};
use tetraloma_device::testing::record_backend_launches;

use crate::parallel::{self, Case, Coverage, Distribution, Family, decode_ids};
use crate::reference::tolerance;
use crate::{HostMesh, circle, cube_box, sphere};

/// Runs every check on every rank of `comm` with the native CPU client, and asserts that each
/// rank launched native kernels and no CubeCL kernel.
///
/// - `orient`: the flags of a one-rank build under `Outward`, `AwayFrom` and `Towards` on closed
///   and open surfaces and on curves in 2D, surfaces and curves of two components, and the agreed
///   `NonManifold`, `NonOrientable` and `NeedsReferencePoint` ([`parallel::orient`]).
/// - `cell_submesh`, `boundary`, `facet_submesh` and `edge_submesh`: the children of a one-rank
///   build with their `EntityMap`s, tags, outward normals (`facet_flags`), and the agreed
///   `InteriorFacet` and `NonManifold` ([`parallel::submesh`], [`parallel::submesh_topology`],
///   [`parallel::submesh_non_manifold`], [`parallel::submesh_corner_cases`]).
/// - Both on meshes whose cells all lie on one rank, and on meshes without cells.
///
/// The one-rank references are native too, so nothing here may launch a CubeCL kernel.
///
/// # Panics
///
/// If a check fails on this rank.
pub fn check_orient_and_submeshes<C: Comm>(comm: &C) {
    let client = Client::cpu().expect("native CPU client");
    let (_, counts) = record_backend_launches(|| {
        for case in in_both_precisions(parallel::orient_cases(Coverage::Quick)) {
            parallel::orient(comm, &client, &case);
            if case.family == Family::Book {
                parallel::submesh_non_manifold(comm, &client, &case);
            }
        }
        for degree in 1..=2 {
            two_components::<f32, D2, D3, C>(comm, &client, &sphere(1, degree), degree);
            two_components::<f64, D2, D3, C>(comm, &client, &sphere(1, degree), degree);
            two_components::<f32, D1, D2, C>(comm, &client, &circle(12, degree), degree);
            two_components::<f64, D1, D2, C>(comm, &client, &circle(12, degree), degree);
        }
        for holder in [Some(0), Some(comm.size() - 1), None] {
            one_triangle::<f32, C>(comm, &client, holder);
            one_triangle::<f64, C>(comm, &client, holder);
        }
        for case in in_both_precisions(parallel::submesh_cases(Coverage::Quick)) {
            parallel::submesh(comm, &client, &case);
            parallel::submesh_topology(comm, &client, &case);
        }
        parallel::submesh_corner_cases(comm, &client);
        one_edge::<f32, C>(comm, &client);
        one_edge::<f64, C>(comm, &client);
    });
    let rank = comm.rank();
    assert!(
        counts.native > 0,
        "rank {rank}: no native launch: {counts:?}"
    );
    assert_eq!(counts.cubecl, 0, "rank {rank}: CubeCL launches: {counts:?}");
}

/// Every case in f32 and in f64: the quick lists hold f64 cases only.
fn in_both_precisions(cases: Vec<Case>) -> impl Iterator<Item = Case> {
    let both = |case: Case| [false, true].map(|double| Case { double, ..case });
    cases.into_iter().flat_map(both)
}

/// The `Case` of `family` that puts all input on rank 0 and migrates by the `Block` partitioner,
/// with facet ghosts.
fn from_rank_zero(family: Family, degree: u32) -> Case {
    Case {
        family,
        degree,
        ghosts: GhostMode::SharedFacet,
        distribution: Distribution::RankZero,
        double: false,
    }
}

/// Bit 0 of the flags of every local cell, by cell origin id.
fn flags_by_id<F, TD, GD, C>(mesh: &Mesh<F, TD, GD, C>) -> BTreeMap<i64, u32>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let mut out = BTreeMap::new();
    for block in mesh.cell_blocks() {
        let ids = decode_ids(&block.origin_ids.to_host().expect("origin ids"));
        let flags = block.flags.to_host().expect("flags");
        out.extend(ids.into_iter().zip(flags.into_iter().map(|f| f & 1)));
    }
    out
}

/// `Outward` on two disjoint copies of the closed unit mesh `base`, centred at x = ∓3, with half
/// of the cells flipped: every normal points away from the centre of its own copy, and the flags
/// are those of a one-rank build.
fn two_components<F, TD, GD, C>(comm: &C, client: &Client, base: &HostMesh, degree: u32)
where
    F: Real,
    TD: TopoDim + Codim1<GD>,
    GD: Dim,
    C: Comm,
{
    let gd = GD::N;
    let mut host = base.clone();
    host.nodes = [-3.0, 3.0]
        .iter()
        .flat_map(|shift| {
            let moved = |(i, x): (usize, &f64)| if i % gd == 0 { x + shift } else { *x };
            base.nodes.iter().enumerate().map(moved).collect::<Vec<_>>()
        })
        .collect();
    // Ids by position, since the copies would share those of `base`.
    host.node_ids = None;
    let offset = base.num_nodes() as u32;
    for block in &mut host.blocks {
        let second: Vec<u32> = block.cells.iter().map(|n| n + offset).collect();
        block.cells.extend(second);
        block.cell_ids = None;
    }
    let host = host.with_flipped_cells(29 + u64::from(degree), 0.5);

    // The family only names the case; the mesh is `host`.
    let case = from_rank_zero(Family::Sphere, degree);
    let at = format!(
        "two components in {gd}D, p={degree}, rank {} of {}",
        comm.rank(),
        comm.size()
    );
    let mut serial =
        parallel::build::<F, TD, GD, _>(Serial, client, &host, &case, CellOrdering::Input)
            .unwrap_or_else(|e| panic!("{at}: one-rank build: {e}"));
    serial
        .orient(OrientationRule::Outward)
        .unwrap_or_else(|e| panic!("{at}: one-rank orient: {e}"));
    let want = flags_by_id(&serial);
    let mut mesh =
        parallel::build::<F, TD, GD, _>(comm.clone(), client, &host, &case, CellOrdering::Input)
            .unwrap_or_else(|e| panic!("{at}: build: {e}"));
    mesh.orient(OrientationRule::Outward)
        .unwrap_or_else(|e| panic!("{at}: orient: {e}"));
    for (id, flag) in flags_by_id(&mesh) {
        assert_eq!(Some(&flag), want.get(&id), "{at}: flag of cell {id}");
    }

    let rule = QuadRule::for_grid(&mesh, 2 * degree).expect("rule");
    let x = mesh.physical_points(&rule).expect("X");
    let n = mesh.normals(&rule).expect("normals");
    for (x, n) in x.blocks.iter().zip(&n.blocks) {
        let (x, n) = (x.to_host_cell_major().unwrap(), n.to_host_cell_major());
        for (x, n) in x.iter().zip(n.unwrap()) {
            let outward: f64 = (0..gd)
                .map(|g| {
                    let x = x.as_ref()[g].widen();
                    let centre = if g == 0 { 3f64.copysign(x) } else { 0.0 };
                    (x - centre) * n.as_ref()[g].widen()
                })
                .sum();
            assert!(outward > 0.0, "{at}: a normal points inward ({outward:e})");
        }
    }
}

/// One triangle in the plane z = 0 on rank `holder`, or no cell anywhere: `orient` with every
/// rule, `boundary`, `facet_submesh`, and `cell_submesh`, with ranks that hold nothing.
fn one_triangle<F: Real, C: Comm>(comm: &C, client: &Client, holder: Option<usize>) {
    let at = format!("one triangle on {holder:?}, rank {}", comm.rank());
    let here = holder == Some(comm.rank());
    let cells = i64::from(holder.is_some());
    let triangle = CoordinateElement::<D2> {
        cell: Cell2::Triangle,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let builder = MeshBuilder::<F, D2, D3>::new(client).partitioner(KeepInPlace);
    let mut mesh = if here {
        builder
            .nodes(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], Some(&[0, 1, 2]))
            .cell_block(triangle, &[0, 1, 2], Some(&[0]))
    } else {
        builder.cell_block(triangle, &[], Some(&[]))
    }
    .build_on(comm.clone())
    .unwrap_or_else(|e| panic!("{at}: build: {e}"));
    assert_eq!(
        mesh.cell_blocks()[0].index_map.num_local(),
        usize::from(here),
        "{at}: local cells"
    );

    // The normal of flag 0 is +z, away from a point below the plane.
    let below = [0.0, 0.0, -1.0];
    for (rule, flag) in [
        (OrientationRule::Towards(below), 1),
        (OrientationRule::AwayFrom(below), 0),
    ] {
        mesh.orient(rule)
            .unwrap_or_else(|e| panic!("{at}: orient({rule:?}): {e}"));
        let flags = mesh.cell_blocks()[0].flags.to_host().expect("flags");
        assert_eq!(flags, vec![flag; usize::from(here)], "{at}: {rule:?}");
    }
    let outward = mesh.orient(OrientationRule::Outward);
    if holder.is_some() {
        assert!(
            matches!(outward, Err(GridError::NeedsReferencePoint)),
            "{at}: Outward on an open surface: {outward:?}"
        );
    } else {
        outward.unwrap_or_else(|e| panic!("{at}: Outward without cells: {e}"));
    }

    mesh.create_entities(1).expect("edges");
    let tags = |dim: usize, indices: &[u32]| MeshTags {
        dim,
        indices: DeviceBuffer::from_host(client, indices).expect("indices"),
        values: DeviceBuffer::from_host(client, &vec![5; indices.len()]).expect("values"),
    };
    let count = |blocks: &[tetraloma::CellBlock<D1>]| -> i64 {
        blocks.iter().map(|b| b.index_map.size_global()).sum()
    };
    let (child, _) = mesh
        .boundary()
        .unwrap_or_else(|e| panic!("{at}: boundary: {e}"));
    assert_eq!(count(child.cell_blocks()), 3 * cells, "{at}: boundary");
    let length = child.measure(1).expect("boundary length");
    let want = cells as f64 * (2.0 + 2f64.sqrt());
    assert!(
        (length - want).abs() <= tolerance::<F>(1.0) * want.max(1.0),
        "{at}: boundary length {length} vs {want}"
    );
    let chosen: &[u32] = if here { &[1] } else { &[] };
    let (child, _) = mesh
        .facet_submesh(&tags(1, chosen))
        .unwrap_or_else(|e| panic!("{at}: facet_submesh: {e}"));
    assert_eq!(count(child.cell_blocks()), cells, "{at}: facet_submesh");
    let chosen: &[u32] = if here { &[0] } else { &[] };
    let (child, map) = mesh
        .cell_submesh(&tags(2, chosen))
        .unwrap_or_else(|e| panic!("{at}: cell_submesh: {e}"));
    let global: i64 = child
        .cell_blocks()
        .iter()
        .map(|b| b.index_map.size_global())
        .sum();
    assert_eq!(global, cells, "{at}: cell_submesh");
    assert_eq!(
        map.child_to_parent().to_host().expect("child to parent"),
        chosen,
        "{at}: cell_submesh map"
    );
}

/// `edge_submesh` of the first edge of a single hexahedron, which one rank owns.
fn one_edge<F: Real, C: Comm>(comm: &C, client: &Client) {
    let at = format!("one edge, rank {}", comm.rank());
    let mut mesh = parallel::build::<F, D3, D3, _>(
        comm.clone(),
        client,
        &cube_box(Cell3::Hexahedron, 1, 2),
        &from_rank_zero(Family::Cube(Cell3::Hexahedron), 2),
        CellOrdering::Input,
    )
    .unwrap_or_else(|e| panic!("{at}: build: {e}"));
    mesh.create_entities(1).expect("edges");
    mesh.create_connectivity(1, 3).expect("edges to cells");
    let holds_cell = mesh
        .cell_blocks()
        .iter()
        .any(|b| b.index_map.num_local() > 0);
    let chosen: &[u32] = if holds_cell { &[0] } else { &[] };
    let tags = MeshTags {
        dim: 1,
        indices: DeviceBuffer::from_host(client, chosen).expect("indices"),
        values: DeviceBuffer::from_host(client, &vec![5; chosen.len()]).expect("values"),
    };
    let (child, map) = mesh
        .edge_submesh(&tags)
        .unwrap_or_else(|e| panic!("{at}: edge_submesh: {e}"));
    let global: i64 = child
        .cell_blocks()
        .iter()
        .map(|b| b.index_map.size_global())
        .sum();
    assert_eq!(global, 1, "{at}: child cells");
    assert_eq!(
        map.child_to_parent().to_host().expect("child to parent"),
        chosen,
        "{at}: map"
    );
    let length = child.measure(1).expect("length");
    assert!(
        (length - 1.0).abs() <= tolerance::<F>(1.0),
        "{at}: length {length}"
    );
}

/// Leaves every cell on the rank that supplied it.
#[derive(Clone, Copy, Debug, Default)]
struct KeepInPlace;

impl Partitioner for KeepInPlace {
    fn name(&self) -> &str {
        "keep-in-place"
    }

    fn partition(
        &self,
        comm: &dyn CommDyn,
        g: &tetraloma::DistGraph,
        _nparts: usize,
    ) -> Result<Vec<i32>, tetraloma::PartitionError> {
        Ok(vec![comm.rank() as i32; g.xadj.len().saturating_sub(1)])
    }
}
