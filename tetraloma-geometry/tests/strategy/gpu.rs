//! The strategies that only a GPU runs, `shared` and `cooperative` (`direct` is in the unit tests of
//! `basis_eval`).

use tetraloma_testing::cubecl_reference_client;

use super::*;
use tetraloma::VecShape;

#[test]
fn forced_shared_matches_the_kernels_it_stages_for() {
    let client = cubecl_reference_client();
    shared_against_kernels::<f32>(&client, 1e-5);
    if tetraloma_testing::supports::<f64>(&client) {
        shared_against_kernels::<f64>(&client, 1e-12);
    }
}

/// X, J, det J, K, the facet normals and the pull-back's ξ under `shared` against the kernels
/// whose table it stages: `sumfact` on perturbed hexahedra (both node families) and prisms at
/// the Gauss points of degree 6, `loops` on perturbed tetrahedra, at p = 3. Every family but
/// the E-vector runs `shared`. The results agree within `tol` of the largest entry.
fn shared_against_kernels<F: Real>(client: &tetraloma_device::Client, tol: f64) {
    use StrategyFamily::*;
    fn quantities<F: Real>(mesh: &Mesh<F, D3, D3>) -> Quantities {
        let rule = QuadRule::for_grid(mesh, 6).unwrap();
        let facets = FacetQuadRule::for_grid(mesh, 6).unwrap();
        let x = mesh.physical_points(&rule).unwrap();
        let pb = mesh.pull_back(&x, &PullBackOptions::default()).unwrap();
        vec![
            ("X", blocks_f64(&x)),
            ("J", blocks_f64(&mesh.jacobians(&rule).unwrap())),
            ("det J", blocks_f64(&mesh.detj(&rule).unwrap())),
            (
                "K",
                blocks_f64(&mesh.pseudo_inverse_jacobians(&rule).unwrap()),
            ),
            (
                "facet normals",
                blocks_f64(&mesh.facet_normals(&facets).unwrap()),
            ),
            ("ξ", blocks_f64(&pb.reference)),
        ]
    }
    for (cell, family, staged_for) in [
        (
            Cell3::Hexahedron,
            NodeFamily::Equispaced,
            Strategy::SumFactorised,
        ),
        (Cell3::Hexahedron, NodeFamily::Gll, Strategy::SumFactorised),
        (
            Cell3::Prism,
            NodeFamily::Equispaced,
            Strategy::SumFactorised,
        ),
        (Cell3::Tetrahedron, NodeFamily::Equispaced, Strategy::Loops),
    ] {
        let mesh = tetraloma_testing::cube_box(cell, 2, 3)
            .perturbed(0.05)
            .with_node_family(family)
            .build::<F, D3, D3>(client)
            .unwrap();
        let what = format!("{} {cell:?} {family:?}", std::any::type_name::<F>());
        let (got, ran) = forced(&mesh, Strategy::Shared, quantities);
        for want in [Points, Jacobian, FacetNormals, PullBack] {
            assert!(ran.contains(&(want, Strategy::Shared)), "{what}: {ran:?}");
        }
        assert!(
            ran.iter()
                .all(|r| r.1 == Strategy::Shared || *r == (EVector, Strategy::Loops)),
            "{what}: {ran:?}"
        );
        let (want, _) = forced(&mesh, staged_for, quantities);
        for ((name, got), (_, want)) in got.iter().zip(&want) {
            assert_eq!(got.len(), want.len());
            let scale = finite_scale(want);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= tol * scale, "{name} of {what}: {g} vs {w}");
            }
        }
    }
}

/// Where the table exceeds the shared memory per cube, `shared` falls back to `loops`: every
/// family on hexahedra (the tensor table) and tetrahedra (the full tabulation) at p = 2 with
/// 64 bytes of shared memory, against the device's own limit, under which they run `shared`.
#[test]
fn shared_falls_back_to_loops_above_the_limit() {
    each_precision_on(&cubecl_reference_client(), shared_fallback::<f32>, shared_fallback::<f64>);
}

fn shared_fallback<F: Real>(client: &tetraloma_device::Client) {
    use StrategyFamily::*;
    for cell in [Cell3::Hexahedron, Cell3::Tetrahedron] {
        let mesh = tetraloma_testing::cube_box(cell, 1, 2)
            .build::<F, D3, D3>(client)
            .unwrap();
        let rule = QuadRule::for_grid(&mesh, 4).unwrap();
        let run = |mesh: &Mesh<F, D3, D3>| {
            let x = mesh.physical_points(&rule).unwrap();
            mesh.jacobians(&rule).unwrap();
            mesh.pull_back(&x, &PullBackOptions::default()).unwrap();
            vec![]
        };
        let (_, ran) = forced(&mesh, Strategy::Shared, run);
        let want = |s| {
            vec![
                (Points, s),
                (EVector, Strategy::Loops),
                (Jacobian, s),
                (PullBack, s),
            ]
        };
        assert_eq!(ran, want(Strategy::Shared), "{cell:?}");
        let mut props = (*tetraloma_device::device_properties(client)).clone();
        props.hardware.max_shared_memory_size = 64;
        let (_, ran) = tetraloma_device::testing::with_properties(props, || {
            forced(&mesh, Strategy::Shared, run)
        });
        assert_eq!(ran, want(Strategy::Loops), "{cell:?}");
    }
}

/// A forced `cooperative` falls back to `loops` where the shared memory cannot hold one
/// component per unit of a cube (ADR-0042, item 3, addendum of 2026-11-15): with 16 bytes of shared
/// memory, and at one byte below the size of one component per unit of the largest cube; at that
/// size it runs.
#[test]
fn cooperative_falls_back_to_loops_above_the_limit() {
    each_precision_on(&cubecl_reference_client(), cooperative_fallback::<f32>, cooperative_fallback::<f64>);
}

fn cooperative_fallback<F: Real>(client: &tetraloma_device::Client) {
    use StrategyFamily::*;
    use tetraloma_device::VectorSizeOverride;
    use tetraloma_device::testing::{record_plans, with_properties, with_vector_size};
    let name = std::any::type_name::<F>();
    for cell in [Cell3::Hexahedron, Cell3::Tetrahedron] {
        let mesh = tetraloma_testing::cube_box(cell, 1, 2)
            .build::<F, D3, D3>(client)
            .unwrap();
        let rule = QuadRule::for_grid(&mesh, 4).unwrap();
        let run = |mesh: &Mesh<F, D3, D3>| {
            let x = mesh.physical_points(&rule).unwrap();
            mesh.jacobians(&rule).unwrap();
            mesh.pull_back(&x, &PullBackOptions::default()).unwrap();
            vec![]
        };
        let want = |s| {
            vec![
                (Points, s),
                (EVector, Strategy::Loops),
                (Jacobian, s),
                (PullBack, s),
            ]
        };
        let (_, ran) = forced(&mesh, Strategy::Cooperative, run);
        assert_eq!(ran, want(Strategy::Cooperative), "{name} {cell:?}");
        let limit = |bytes: usize| {
            let mut props = (*tetraloma_device::device_properties(client)).clone();
            props.hardware.max_shared_memory_size = bytes;
            props
        };
        let (_, ran) = with_properties(limit(16), || forced(&mesh, Strategy::Cooperative, run));
        assert_eq!(ran, want(Strategy::Loops), "{name} {cell:?}");
        // The boundary: shared memory for exactly one component per unit of the cube that
        // `LaunchPlan::per_group` plans, at the widest vector, runs `cooperative`, and its
        // plans succeed at every vector size; one byte less runs `loops`. The cube is read
        // from a recorded plan, so on a GPU with at least 256 units per cube the test fails
        // if `cooperative::fits` and `per_group` ever disagree on the cube.
        let (_, plans) = record_plans(|| forced(&mesh, Strategy::Cooperative, run));
        let cube = plans
            .iter()
            .filter(|(_, p)| p.units_per_group > 1)
            .map(|(_, p)| p.cube_dim.num_elems() as usize)
            .max()
            .expect("a plan with several units per group");
        let hw = &tetraloma_device::device_properties(client).hardware;
        let widest = hw.max_vector_size.clamp(1, tetraloma_device::VECTOR_PAD);
        let exact = cube * widest * size_of::<F>();
        for vector in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
            let at = format!("{name} {cell:?}, {exact} bytes, {vector:?}");
            let (_, ran) = with_properties(limit(exact), || {
                with_vector_size(vector, || forced(&mesh, Strategy::Cooperative, run))
            });
            assert_eq!(ran, want(Strategy::Cooperative), "{at}");
            let (_, ran) = with_properties(limit(exact - 1), || {
                with_vector_size(vector, || forced(&mesh, Strategy::Cooperative, run))
            });
            assert_eq!(ran, want(Strategy::Loops), "{at}, one byte less");
        }
    }
}

#[test]
fn forced_cooperative_is_independent_of_units_per_group() {
    let client = cubecl_reference_client();
    cooperative_units::<f32>(&client, 1e-5);
    if tetraloma_testing::supports::<f64>(&client) {
        cooperative_units::<f64>(&client, 1e-12);
    }
}

/// X, J, det J, K, the facet normals and ξ of the pull-back of X of perturbed hexahedra (both
/// node families; 64 nodes, so L = 32 leaves) and tetrahedra (20 nodes, L = 16), and the
/// normals and ξ of the sphere (10 nodes, L = 8), at p = 3 and the Gauss points of degree 6
/// (every point converges), under `cooperative` with 1, 2 and
/// L units per group, L at most the device's own units per cube, through injected properties with
/// `units` units per cube, at vector sizes 1 and the widest: within `tol` of the largest entry of
/// one unit at vector size 1, and of `loops` (another summation order). Every family but the
/// E-vector runs `cooperative`, the E-vector `loops`.
fn cooperative_units<F: Real>(client: &tetraloma_device::Client, tol: f64) {
    fn reference<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        mesh: &Mesh<F, TD, GD>,
        x: &BlockFields<F, VecShape<GD>>,
    ) -> Vec<f64> {
        let pb = mesh.pull_back(x, &PullBackOptions::default()).unwrap();
        let steps = blocks_f64(&pb.last_step);
        let converged = if size_of::<F>() == 8 { 1e-13 } else { 1e-5 };
        assert!(steps.iter().all(|&s| s <= converged), "{steps:?}");
        blocks_f64(&pb.reference)
    }
    fn volume<F: Real>(mesh: &Mesh<F, D3, D3>) -> Quantities {
        let rule = QuadRule::for_grid(mesh, 6).unwrap();
        let facets = FacetQuadRule::for_grid(mesh, 6).unwrap();
        let x = mesh.physical_points(&rule).unwrap();
        vec![
            ("X", blocks_f64(&x)),
            ("J", blocks_f64(&mesh.jacobians(&rule).unwrap())),
            ("det J", blocks_f64(&mesh.detj(&rule).unwrap())),
            (
                "K",
                blocks_f64(&mesh.pseudo_inverse_jacobians(&rule).unwrap()),
            ),
            (
                "facet normals",
                blocks_f64(&mesh.facet_normals(&facets).unwrap()),
            ),
            ("ξ", reference(mesh, &x)),
        ]
    }
    fn surface<F: Real>(mesh: &Mesh<F, D2, D3>) -> Quantities {
        let rule = QuadRule::for_grid(mesh, 6).unwrap();
        let x = mesh.physical_points(&rule).unwrap();
        vec![
            ("X", blocks_f64(&x)),
            ("J", blocks_f64(&mesh.jacobians(&rule).unwrap())),
            ("det J", blocks_f64(&mesh.detj(&rule).unwrap())),
            (
                "K",
                blocks_f64(&mesh.pseudo_inverse_jacobians(&rule).unwrap()),
            ),
            ("normals", blocks_f64(&mesh.normals(&rule).unwrap())),
            ("ξ", reference(mesh, &x)),
        ]
    }
    let volume_mesh = |cell, family| {
        tetraloma_testing::cube_box(cell, 2, 3)
            .perturbed(0.05)
            .with_node_family(family)
            .build::<F, D3, D3>(client)
            .unwrap()
    };
    let name = std::any::type_name::<F>();
    for (cell, family, leaves) in [
        (Cell3::Hexahedron, NodeFamily::Equispaced, 32),
        (Cell3::Hexahedron, NodeFamily::Gll, 32),
        (Cell3::Tetrahedron, NodeFamily::Equispaced, 16),
    ] {
        let what = format!("{name} {cell:?} {family:?}");
        let mesh = volume_mesh(cell, family);
        units_against_one(client, &what, &mesh, leaves, tol, volume);
    }
    let sphere = tetraloma_testing::sphere(1, 3)
        .build::<F, D2, D3>(client)
        .unwrap();
    units_against_one(client, &format!("{name} sphere"), &sphere, 8, tol, surface);
}

/// The quantities of `f` under `cooperative` with 1, 2 and `leaves` units per group (at most
/// the device's own) at vector sizes 1 and the widest against one unit at vector size 1, and
/// against `loops` (see [`cooperative_units`]).
fn units_against_one<F, TD, GD>(
    client: &tetraloma_device::Client,
    what: &str,
    mesh: &Mesh<F, TD, GD>,
    leaves: u32,
    tol: f64,
    f: impl Fn(&Mesh<F, TD, GD>) -> Quantities,
) where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    use StrategyFamily::*;
    use tetraloma_device::testing::{record_plans, with_properties, with_vector_size};
    use tetraloma_device::{KernelKind, VectorSizeOverride};
    let run = |units: u32, vector: VectorSizeOverride| {
        let mut props = (*tetraloma_device::device_properties(client)).clone();
        // Cubes of `units` units.
        props.hardware.max_units_per_cube = units;
        props.hardware.max_cube_dim.0 = units;
        let ((got, ran), plans) = with_properties(props, || {
            with_vector_size(vector, || {
                record_plans(|| forced(mesh, Strategy::Cooperative, &f))
            })
        });
        assert!(
            ran.iter()
                .all(|r| *r == (EVector, Strategy::Loops) || r.1 == Strategy::Cooperative),
            "{what}: {ran:?}"
        );
        let upg = |kind| -> Vec<u32> {
            plans
                .iter()
                .filter(|(k, _)| *k == kind)
                .map(|(_, p)| p.units_per_group)
                .collect()
        };
        let want = units.min(leaves);
        let factors = upg(KernelKind::GeomFactors);
        assert!(!factors.is_empty(), "{what}: no factor plan");
        assert!(
            factors.iter().all(|&u| u == want),
            "{what}, {units} units: {factors:?}"
        );
        // The pull-back's set-up is `loops`' (one unit per group), its Newton steps cooperate.
        let pull_back = upg(KernelKind::PullBack);
        assert!(
            pull_back.contains(&want) && pull_back.iter().all(|&u| u == 1 || u == want),
            "{what}, {units} units: pull-back {pull_back:?}"
        );
        got
    };
    let compare = |at: &str, got: &Quantities, want: &Quantities| {
        for ((name, got), (_, want)) in got.iter().zip(want) {
            assert_eq!(got.len(), want.len(), "{name} of {at}");
            let scale = finite_scale(want);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= tol * scale, "{name} of {at}: {g} vs {w}");
            }
        }
    };
    // At most the units the device runs in one cube, a power of two.
    let own = {
        let hw = &tetraloma_device::device_properties(client).hardware;
        1 << hw.max_units_per_cube.min(hw.max_cube_dim.0).ilog2()
    };
    let one = run(1, VectorSizeOverride::Scalar);
    for units in [1, 2, leaves.min(own)] {
        for vector in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
            let at = format!("{what}, {units} units per group, {vector:?}");
            compare(&at, &run(units, vector), &one);
        }
    }
    let (loops, _) = forced(mesh, Strategy::Loops, &f);
    compare(&format!("{what} against loops"), &one, &loops);
}
