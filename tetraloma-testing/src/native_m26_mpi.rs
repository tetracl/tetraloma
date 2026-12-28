//! Collective native CPU checks of the function spaces, the halo exchange, evaluation and
//! integration (docs/plans/M26.md, A1), shared by `ThreadComm` and the MPI test executable.

use std::collections::BTreeMap;

use num_complex::Complex;
use tetraloma::prelude::*;
use tetraloma::{DeviceBuffer, FacetQuadRule, QuadratureType};
use tetraloma_device::testing::record_backend_launches;

use crate::function_space::{self, DofEntityKey, MeshMeta, build_mesh, collect_dof_entities, ef};
use crate::parallel::{self, decode_ids};
use crate::with_permuted_vertices;
use crate::{HostMesh, cube_box, function_eval, mixed_box, mixed_surface, reference, square_box};

/// Runs every check on every rank of `comm` with the native CPU client, and asserts that each
/// rank launched native kernels and no CubeCL kernel.
///
/// - The M14 checks of the numbering, exactly: bijection onto `[0, N)`, the count of one rank,
///   ghosts, writers, and the halo exchange of real and complex functions
///   ([`function_space`]).
/// - Continuous and discontinuous Lagrange, N1curl and Raviart–Thomas spaces, real and complex,
///   against one rank. The coefficients depend on the DOF's entity alone, so `evaluate`,
///   `evaluate_facets` and `evaluate_at` give the same bits on a cell whichever rank holds it, as an
///   owned cell or a ghost. `integrate_basis` sums over ranks and agrees within section 16.
///
/// The one-rank references are native too, so nothing here may launch a CubeCL kernel.
///
/// # Panics
///
/// If a check fails on this rank.
pub fn check_functions<C: Comm>(comm: &C) {
    let client = Client::cpu().expect("native CPU client");
    let (_, counts) = record_backend_launches(|| {
        function_space::check_bijection(comm, &client);
        function_space::check_count_invariance(comm, &client);
        function_space::check_ghosts(comm, &client);
        function_space::check_writers(comm, &client);
        function_space::check_complex_halo(comm, &client);
        against_one_rank::<f32, C>(comm, &client);
        against_one_rank::<f64, C>(comm, &client);
    });
    let rank = comm.rank();
    assert!(
        counts.native > 0,
        "rank {rank}: no native launch: {counts:?}"
    );
    assert_eq!(counts.cubecl, 0, "rank {rank}: CubeCL launches: {counts:?}");
}

/// A space and its two operators.
struct Case {
    family: ElementFamily,
    continuity: Continuity,
    shape: &'static [usize],
    ops: [Op; 2],
}

fn cases(vector_valued: bool) -> Vec<Case> {
    let nodal = Variant::Nodal(NodeFamily::Equispaced);
    let mut spaces = vec![
        (ef(Family::Lagrange, 2, nodal), &[][..], Op::Grad),
        (ef(Family::Lagrange, 3, nodal), &[2][..], Op::Grad),
    ];
    if vector_valued {
        let legendre = Variant::Legendre;
        spaces.push((ef(Family::N1curl, 2, legendre), &[], Op::Curl));
        spaces.push((ef(Family::RaviartThomas, 2, legendre), &[], Op::Div));
    }
    let both = [Continuity::Continuous, Continuity::Discontinuous];
    spaces
        .into_iter()
        .flat_map(|(family, shape, derivative)| {
            both.map(|continuity| Case {
                family,
                continuity,
                shape,
                ops: [Op::Value, derivative],
            })
        })
        .collect()
}

fn against_one_rank<F, C>(comm: &C, client: &Client)
where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
    C: Comm,
{
    let permuted = |h: HostMesh| with_permuted_vertices(&h, 11);
    for h in [
        permuted(square_box(Cell2::Triangle, 3, 1)),
        square_box(Cell2::Quadrilateral, 3, 2).perturbed(0.03),
    ] {
        compare::<F, D2, D2, C>(comm, client, &h, true);
    }
    let surface = mixed_surface(1, 1).with_flipped_cells(13, 0.5);
    compare::<F, D2, D3, C>(comm, client, &surface, true);
    for (h, vector_valued) in [
        (permuted(cube_box(Cell3::Tetrahedron, 2, 1)), true),
        (permuted(cube_box(Cell3::Hexahedron, 2, 1)), true),
        (mixed_box(1, 1), false),
    ] {
        compare::<F, D3, D3, C>(comm, client, &h, vector_valued);
    }
}

/// Every case on `host`, distributed over `comm`, against one rank.
fn compare<F, TD, GD, C>(comm: &C, client: &Client, host: &HostMesh, vector_valued: bool)
where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let one_rank = oriented::<F, TD, GD, _>(&Serial, client, host);
    let mesh = oriented::<F, TD, GD, C>(comm, client, host);
    for case in cases(vector_valued) {
        let at = format!(
            "{:?} {:?} {:?} on {:?} in {}D, rank {} of {}",
            case.family,
            case.continuity,
            case.shape,
            host.blocks[0].cell,
            GD::N,
            comm.rank(),
            comm.size()
        );
        compare_case::<F, F, TD, GD, C>(&one_rank, &mesh, &case, &at);
        let at = format!("complex {at}");
        compare_case::<F, Complex<F>, TD, GD, C>(&one_rank, &mesh, &case, &at);
    }
}

/// The distributed mesh with its entities; a surface with the signs of its determinants.
fn oriented<F, TD, GD, C>(comm: &C, client: &Client, host: &HostMesh) -> Mesh<F, TD, GD, C>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let mesh = build_mesh::<F, TD, GD, C>(comm, client, host, GhostMode::SharedFacet);
    if TD::N < GD::N {
        // By origin id, so that every rank agrees on the sign of a cell.
        for block in mesh.cell_blocks() {
            let ids = decode_ids(&block.origin_ids.to_host().expect("origin ids"));
            let flags: Vec<u32> = ids.iter().map(|id| (id % 3 == 0).into()).collect();
            block.flags.share().write_host(&flags).expect("flags");
        }
    }
    mesh
}

/// The bits of the values on a cell, by quantity, block and cell origin id.
type CellBits = BTreeMap<(String, usize, i64), Vec<u64>>;
/// The integrals of the owned DOFs, by operator and the DOF's entity.
type Integrals = BTreeMap<(String, DofEntityKey), Vec<f64>>;

fn compare_case<F, T, TD, GD, C>(
    one_rank: &Mesh<F, TD, GD, Serial>,
    mesh: &Mesh<F, TD, GD, C>,
    case: &Case,
    at: &str,
) where
    F: Real + FieldScalar<Real = F>,
    T: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let (want_cells, want_dofs, tolerances) = compute::<F, T, TD, GD, _>(one_rank, case, at);
    let (cells, dofs, _) = compute::<F, T, TD, GD, C>(mesh, case, at);
    for (key, got) in &cells {
        assert_eq!(Some(got), want_cells.get(key), "{at}: {key:?}");
    }
    // Every DOF of one rank has exactly one owner.
    let comm = mesh.comm();
    let owned = parallel::gather_to_root(comm, &[dofs.len() as u64]).expect("gather");
    if comm.rank() == 0 {
        assert_eq!(
            owned.iter().sum::<u64>(),
            want_dofs.len() as u64,
            "{at}: DOFs"
        );
    }
    for (op, tolerance) in case.ops.iter().zip(tolerances) {
        let op = format!("{op:?}");
        let of_op = |(key, want): (&(String, DofEntityKey), &Vec<f64>)| {
            (key.0 == op).then(|| want.iter().fold(0f64, |m, x| m.max(x.abs())))
        };
        let largest = want_dofs.iter().filter_map(of_op).fold(0f64, f64::max);
        for (key, got) in dofs.iter().filter(|(key, _)| key.0 == op) {
            let want = want_dofs.get(key);
            let want = want.unwrap_or_else(|| panic!("{at}: no DOF {key:?} on one rank"));
            for (got, want) in got.iter().zip(want) {
                assert!(
                    (got - want).abs() <= tolerance * largest,
                    "{at}: integral {key:?}: {got} against {want}, largest {largest}"
                );
            }
        }
    }
}

/// A value in [-1, 1) that depends on `key` alone.
fn hashed(key: impl IntoIterator<Item = i64>) -> f64 {
    let mix = |h: u64, x: i64| {
        let z = (h ^ x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (z ^ (z >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (z >> 32)
    };
    let h = key.into_iter().fold(0x94d0_49bb_1331_11eb, mix);
    (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Everything `case` computes on `mesh`, and the tolerance of section 16 for each operator.
fn compute<F, T, TD, GD, C>(
    mesh: &Mesh<F, TD, GD, C>,
    case: &Case,
    at: &str,
) -> (CellBits, Integrals, Vec<f64>)
where
    F: Real + FieldScalar<Real = F>,
    T: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let client = mesh.client();
    let space = FunctionSpace::new(mesh, case.family, case.continuity, case.shape)
        .unwrap_or_else(|e| panic!("{at}: {e}"));
    let entities = collect_dof_entities(mesh, &space, case.continuity, &MeshMeta::of(mesh), at);
    let (map, width) = (space.index_map(), space.block_size() * T::PARTS);

    // Ghosts start with another value: the halo exchange must bring the owner's.
    let mut values = vec![F::narrow(1e6); map.num_local() * width];
    for (i, x) in values[..map.num_owned() * width].iter_mut().enumerate() {
        let (dim, vertices, index) = &entities[i / width];
        let key = [i64::from(*dim), i64::from(*index), (i % width) as i64];
        *x = F::narrow(hashed(key.into_iter().chain(vertices.iter().copied())));
    }
    let values = DeviceBuffer::from_host(client, &values).expect("coefficients");
    let mut u = GridFunction::<_, T>::from_coefficients(&space, values).expect("function");
    u.update_ghosts().expect("halo exchange");

    let rule = QuadRule::for_grid(mesh, 3).expect("rule");
    let types: Vec<_> = mesh.cell_blocks().iter().map(|b| b.cell).collect();
    let facets = FacetQuadRule::new(client, &types, 2, QuadratureType::Default);
    let facets = facets.expect("facet rule");
    let ids: Vec<Vec<i64>> = mesh
        .cell_blocks()
        .iter()
        .map(|b| decode_ids(&b.origin_ids.to_host().expect("origin ids")))
        .collect();

    let mut cells = CellBits::new();
    let mut dofs = Integrals::new();
    let mut tolerances = Vec::new();
    for op in case.ops {
        let mut tolerance = reference::tolerance::<F>(1.0);
        let volume = u.evaluate(&rule, op).expect("evaluate");
        let on_facets = u.evaluate_facets(&facets, op).expect("evaluate_facets");
        for (b, &cell) in types.iter().enumerate() {
            let mut push = |name: &str, values: Vec<F>| {
                let row = values.len().checked_div(ids[b].len()).unwrap_or(0);
                for (id, row) in ids[b].iter().zip(values.chunks_exact(row.max(1))) {
                    let row = row.iter().map(|x| x.widen().to_bits()).collect();
                    let twice = cells.insert((format!("{name} {op:?}"), b, *id), row);
                    assert!(twice.is_none(), "{at}: cell {id} twice");
                }
            };
            let points = rule.get(cell).expect("points").points();
            push("evaluate", volume.to_host_cell_major(b).expect("fields"));
            let values = on_facets.to_host_cell_major(b).expect("facet fields");
            push("evaluate_facets", values);
            let nq = points.len() / TD::N;
            let each = 0..ids[b].len() as u32;
            let which: Vec<u32> = each.flat_map(|c| std::iter::repeat_n(c, nq)).collect();
            let xi: Vec<F> = points.iter().map(|&x| F::narrow(x)).collect();
            let at_points = CellPoints::new(
                client,
                b,
                DeviceBuffer::from_host(client, &which).expect("cells"),
                DeviceBuffer::from_host(client, &xi.repeat(ids[b].len())).expect("points"),
            );
            let values = u.evaluate_at(&at_points.expect("cell points"), op);
            let values = values.expect("evaluate_at").to_host_cell_major(b);
            push("evaluate_at", values.expect("point values"));
            let block = function_eval::function_tolerance(&space, b, points, op);
            tolerance = tolerance.max(block.expect("tolerance"));
        }
        tolerances.push(tolerance);

        let mut fields = FunctionFields::uninit(mesh, &rule, volume.components()).expect("fields");
        let (comps, tile) = (fields.components(), fields.tile());
        for (b, ids) in ids.iter().enumerate() {
            let rows = fields.num_points(b) * comps;
            for chunk in fields.block_mut(b) {
                let mut data = vec![F::narrow(0.0); chunk.data.len()];
                for lane in 0..chunk.num_cells {
                    let id = ids[chunk.first_cell + lane];
                    for r in 0..rows {
                        data[(lane / tile * rows + r) * tile + lane % tile] =
                            F::narrow(hashed([b as i64, id, r as i64]));
                    }
                }
                chunk.data.write_host(&data).expect("fields");
            }
        }
        let integrals = space.integrate_basis(&rule, &fields, op);
        let integrals = integrals
            .expect("integrate_basis")
            .to_host()
            .expect("integrals");
        let (owned, ghosts) = integrals.split_at(map.num_owned() * width);
        for (row, entity) in owned.chunks_exact(width).zip(&entities) {
            let row = row.iter().map(|x| x.widen()).collect();
            let twice = dofs.insert((format!("{op:?}"), entity.clone()), row);
            assert!(twice.is_none(), "{at}: DOF {entity:?} twice");
        }
        assert!(
            ghosts.iter().all(|x| x.widen().to_bits() == 0),
            "{at}: the ghosts of integrate_basis are not zero"
        );
    }
    (cells, dofs, tolerances)
}
