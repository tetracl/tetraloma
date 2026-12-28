//! M26 acceptance A1 (docs/plans/M26.md; ADR-0092): function spaces and evaluation on the native
//! CPU backend, without a CubeCL launch.
//!
//! Every test opens `Client::cpu()` whatever `TETRALOMA_TEST_DEVICE` says and does its native work
//! inside [`on_native`]. The comparisons with the CubeCL reference client (the CPU runtime, or the
//! GPU the run selects) lie outside that scope. The tests are named by family and precision, so
//! that none takes long on any backend (ADR-0102). Parity runs at degree 2, and in release builds at
//! degrees 1, 3 and 5 too; determinism runs at degree 2.

use num_complex::Complex;
use tetraloma::{
    Cell2, Cell3, CellPoints, Continuity, D1, D2, D3, DeviceBuffer, DeviceGrid, Dim, EmbeddedIn,
    FacetQuadRule, Family, FieldScalar, FunctionFields, FunctionSpace, GridFunction, MapType, Mesh,
    NodeFamily, Op, QuadRule, QuadratureType, Real, TopoDim, Variant,
};
use tetraloma_device::testing::{
    record_backend_launches, record_plans, with_cpu_block_bytes, with_properties, with_quad_tile,
    with_vector_size,
};
use tetraloma_device::{Client, KernelKind, VectorSizeOverride, simd_test};
use tetraloma_function::ElementFamily;
use tetraloma_function::testing::{
    FunctionStrategyFamily, Strategy, StrategyOverride, record_strategies, with_strategy,
};
use tetraloma_testing::{
    HostMesh, cube_box, function_eval, interval_box, mixed_box, mixed_surface, square_box,
    supports, with_permuted_vertices,
};

use crate::{assert_close, bits, build_with_entities, ef, make_gf, synth, widen};

fn native() -> Client {
    Client::cpu().expect("native CPU client")
}

/// Runs `f`, which must launch native kernels and no CubeCL kernel on this thread.
#[track_caller]
fn on_native<R>(what: &str, f: impl FnOnce() -> R) -> R {
    let (result, counts) = record_backend_launches(f);
    assert!(
        counts.native > 0 && counts.cubecl == 0,
        "{what}: {counts:?}"
    );
    result
}

/// The CubeCL client the native results are compared with: the selected backend, or the CPU
/// runtime where that lacks `F`.
fn cubecl_reference<F: Real>() -> Client {
    let candidate = tetraloma_testing::cubecl_reference_client();
    if supports::<F>(&candidate) {
        candidate
    } else {
        tetraloma_testing::cubecl_cpu_client()
    }
}

/// The kernel families of spaces and evaluation.
const FAMILIES: [FunctionStrategyFamily; 5] = [
    FunctionStrategyFamily::FunctionGather,
    FunctionStrategyFamily::DofTransform,
    FunctionStrategyFamily::FunctionEval,
    FunctionStrategyFamily::FunctionEvalComplex,
    FunctionStrategyFamily::FunctionAccumulate,
];

/// Runs `f` with the strategy `s` for every family of [`FAMILIES`].
fn with_strategies<R>(s: StrategyOverride, f: impl FnOnce() -> R) -> R {
    let [gather, transform, real, complex, accumulate] = FAMILIES;
    with_strategy(gather, s, || {
        with_strategy(transform, s, || {
            with_strategy(real, s, || {
                with_strategy(complex, s, || with_strategy(accumulate, s, f))
            })
        })
    })
}

/// The element families of the tests, by the names of the tests.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Lagrange,
    Discontinuous,
    N1curl,
    RaviartThomas,
}

/// One space on one mesh.
struct Case {
    what: String,
    host: HostMesh,
    family: ElementFamily,
    continuity: Continuity,
    shape: &'static [usize],
    ops: Vec<Op>,
}

/// The spaces of `kind` at degree `p` on `host`.
fn cases_on(kind: Kind, p: u32, name: &str, host: &HostMesh) -> Vec<Case> {
    let nodal = Variant::Nodal(NodeFamily::Equispaced);
    let gll = Variant::Nodal(NodeFamily::Gll);
    let pyramid = |b: &tetraloma_testing::HostBlock| b.cell == tetraloma::CellType::Pyramid;
    let has_gll = !host.blocks.iter().any(pyramid);
    let l2 = Some(MapType::L2Piola);
    let (cont, disc) = (Continuity::Continuous, Continuity::Discontinuous);
    let (value, grad) = (Op::Value, Op::Grad);
    let spaces: Vec<(ElementFamily, Continuity, &'static [usize], Vec<Op>)> = match kind {
        Kind::Lagrange => {
            let variant = if has_gll { gll } else { nodal };
            vec![
                (
                    ef(Family::Lagrange, p, variant, None),
                    cont,
                    &[],
                    vec![value, grad],
                ),
                (
                    ef(Family::Lagrange, p, nodal, None),
                    cont,
                    &[2],
                    vec![value, grad],
                ),
            ]
        }
        Kind::Discontinuous => vec![
            (
                ef(Family::Lagrange, p, Variant::Legendre, None),
                disc,
                &[],
                vec![value, grad],
            ),
            (ef(Family::Lagrange, p, nodal, l2), disc, &[3], vec![value]),
            (
                ef(Family::Lagrange, 0, nodal, None),
                disc,
                &[],
                vec![value, grad],
            ),
        ],
        Kind::N1curl => [cont, disc]
            .map(|c| {
                (
                    ef(Family::N1curl, p, Variant::Legendre, None),
                    c,
                    &[][..],
                    vec![value, Op::Curl],
                )
            })
            .into(),
        Kind::RaviartThomas => [cont, disc]
            .map(|c| {
                let rt = ef(Family::RaviartThomas, p, Variant::Legendre, None);
                (rt, c, &[][..], vec![value, Op::Div])
            })
            .into(),
    };
    spaces
        .into_iter()
        .map(|(family, continuity, shape, ops)| Case {
            what: format!("{family:?} {continuity:?} {shape:?} on {name}"),
            host: host.clone(),
            family,
            continuity,
            shape,
            ops,
        })
        .collect()
}

/// Whether `kind` exists on every cell of `host`.
fn exists(kind: Kind, host: &HostMesh) -> bool {
    use tetraloma::CellType::{Interval, Prism, Pyramid};
    let scalar = matches!(kind, Kind::Lagrange | Kind::Discontinuous);
    let no_vector = |c| matches!(c, Interval | Prism | Pyramid);
    scalar || !host.blocks.iter().any(|b| no_vector(b.cell))
}

/// Calls `$f::<F, TD, GD>($args)` with the dimensions of `$host`.
macro_rules! with_dims {
    ($host:expr, $f:ident::<$real:ty>($($arg:expr),*)) => {{
        let tdim = tetraloma_refcell::tdim($host.blocks[0].cell);
        match (tdim, $host.gdim) {
            (1, 1) => $f::<$real, D1, D1>($($arg),*),
            (1, 2) => $f::<$real, D1, D2>($($arg),*),
            (1, _) => $f::<$real, D1, D3>($($arg),*),
            (2, 2) => $f::<$real, D2, D2>($($arg),*),
            (2, _) => $f::<$real, D2, D3>($($arg),*),
            _ => $f::<$real, D3, D3>($($arg),*),
        }
    }};
}

/// The mesh of `h` with its entities; surfaces and curves with both orientations of cells.
fn build<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    h: &HostMesh,
    client: &Client,
) -> Mesh<F, TD, GD> {
    let mesh = build_with_entities::<F, TD, GD>(h.clone(), client);
    if TD::N < GD::N {
        for block in mesh.cell_blocks() {
            let cells = block.index_map.num_local() as u32;
            let flags: Vec<u32> = (0..cells).map(|c| c & 1).collect();
            block.flags.share().write_host(&flags).expect("flags");
        }
    }
    mesh
}

/// The integer tables of a space, in plain layout: exact on every backend.
fn tables<G: DeviceGrid>(space: &FunctionSpace<'_, G>) -> Vec<(String, Vec<u64>)> {
    let mut out = vec![(
        "sizes".to_owned(),
        vec![
            space.num_global_dofs(),
            space.index_map().num_owned() as u64,
            space.index_map().num_local() as u64,
        ],
    )];
    for b in 0..space.grid().cell_blocks().len() {
        let map = space.dofmap(b);
        let words = |s: &tetraloma::DeviceStrided<u32>| -> Vec<u64> {
            let data = s.data.to_host().expect("table");
            data.into_iter()
                .map(u64::from)
                .chain([u64::from(s.stride)])
                .collect()
        };
        out.push((format!("dofs, block {b}"), words(&map.dofs)));
        out.push((
            format!("signs, block {b}"),
            map.signs.as_ref().map(words).unwrap_or_default(),
        ));
        out.push((format!("writers, block {b}"), words(&map.writers)));
        out.push((
            format!("dense transforms, block {b}"),
            vec![u64::from(map.dense_transforms)],
        ));
    }
    out
}

/// `per_cell` points of `rule` in every cell of block `b`, shuffled so that neighbouring points lie
/// in different cells, cut to `limit` points.
fn cell_points<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    mesh: &Mesh<F, TD, GD>,
    points: &[f64],
    b: usize,
    limit: usize,
) -> (CellPoints<F, TD>, Vec<usize>) {
    let cells = mesh.cell_blocks()[b].index_map.num_local();
    let nq = points.len() / TD::N;
    // (cell, point) of entry i: every pair once, since the step is coprime to the count.
    let total = cells * nq;
    let step = [7919, 7907, 1].into_iter().find(|s| gcd(*s, total) == 1);
    let picked: Vec<usize> = (0..total.min(limit))
        .map(|i| i * step.unwrap() % total)
        .collect();
    let ids: Vec<u32> = picked.iter().map(|i| (i / nq) as u32).collect();
    let xi: Vec<F> = picked
        .iter()
        .flat_map(|i| {
            points[i % nq * TD::N..][..TD::N]
                .iter()
                .map(|&x| F::narrow(x))
        })
        .collect();
    let client = mesh.client();
    let points = CellPoints::new(
        client,
        b,
        DeviceBuffer::from_host(client, &ids).expect("cells"),
        DeviceBuffer::from_host(client, &xi).expect("points"),
    );
    (points.expect("cell points"), picked)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Values of `fields` that depend on (block, cell, point, component) alone, whatever its chunks.
fn fill<F: Real>(fields: &mut FunctionFields<F>, seed: u64) {
    let (comps, tile) = (fields.components(), fields.tile());
    for b in 0..fields.num_blocks() {
        let (cells, nq) = (fields.num_cells(b), fields.num_points(b));
        let values = synth::<F>(cells * nq * comps, seed + b as u64);
        for chunk in fields.block_mut(b) {
            let mut tiled = vec![F::narrow(0.0); chunk.data.len()];
            for lane in 0..chunk.num_cells {
                for r in 0..nq * comps {
                    tiled[(lane / tile * nq * comps + r) * tile + lane % tile] =
                        values[(chunk.first_cell + lane) * nq * comps + r];
                }
            }
            chunk.data.write_host(&tiled).expect("fields");
        }
    }
}

/// `Bᵀ v` of a real or complex `v` with the values of [`fill`].
fn integrate<F, TD, GD>(
    space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
    rule: &QuadRule<F, TD>,
    op: Op,
    parts: usize,
    scope: impl Fn(usize, &mut dyn FnMut()),
) -> Vec<F>
where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let map = space.dofmap(0).element.map_type();
    let map = space.family().map.unwrap_or(map);
    let size = function_eval::op_value_size(map, op, TD::N, GD::N).expect("operator");
    let comps = size * space.block_size() * parts;
    let mut fields = None;
    scope(comps, &mut || {
        fields = Some(FunctionFields::uninit(space.grid(), rule, comps).expect("fields"));
    });
    let mut fields = fields.expect("fields");
    fill(&mut fields, 97 + comps as u64);
    let out = space.integrate_basis(rule, &fields, op).expect("integrate");
    out.to_host().expect("integrals")
}

mod parity {
    //! Native results against the host reference and the CubeCL reference client.

    use super::*;

    /// One quantity: its values and the relative tolerance of section 16.
    struct Quantity<F> {
        name: String,
        values: Vec<F>,
        tolerance: f64,
    }

    /// Everything a space computes, real and complex. `check` compares `evaluate`,
    /// `evaluate_facets` and `evaluate_at` with the host reference.
    fn quantities<F, T, TD, GD>(
        mesh: &Mesh<F, TD, GD>,
        case: &Case,
        check: bool,
    ) -> Vec<Quantity<F>>
    where
        F: Real + FieldScalar<Real = F>,
        T: FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let mut out = Vec::new();
        let space = FunctionSpace::new(mesh, case.family, case.continuity, case.shape)
            .unwrap_or_else(|e| panic!("{}: {e}", case.what));
        let u = make_gf::<_, T>(&space, 41);
        let rule = QuadRule::for_grid(mesh, 3).expect("rule");
        let cells: Vec<_> = mesh.cell_blocks().iter().map(|b| b.cell).collect();
        let facets = FacetQuadRule::new(mesh.client(), &cells, 2, QuadratureType::Default);
        let facets = facets.expect("facet rule");
        for &op in &case.ops {
            let volume = u.evaluate(&rule, op).expect("evaluate");
            let facet = u.evaluate_facets(&facets, op).expect("evaluate_facets");
            let mut largest = 0f64;
            for (b, &cell) in cells.iter().enumerate() {
                let at = |name: &str| {
                    format!(
                        "{name} {op:?}, {} parts, block {b}, {}",
                        T::PARTS,
                        case.what
                    )
                };
                let mut push =
                    |name: &str, values: Vec<F>, points: &[f64], pick: Option<&[usize]>| {
                        let tolerance = function_eval::function_tolerance(&space, b, points, op);
                        let tolerance = tolerance.expect("tolerance");
                        if check {
                            let want = function_eval::reference_evaluate(&u, b, points, op);
                            let mut want = want.expect("host reference");
                            if let Some(pick) = pick {
                                let n = want.len()
                                    / (mesh.cell_blocks()[b].index_map.num_local() * points.len()
                                        / TD::N);
                                want = pick
                                    .iter()
                                    .flat_map(|i| want[i * n..][..n].to_vec())
                                    .collect();
                            }
                            assert_close(&at(name), &widen(&values), &want, tolerance);
                        }
                        largest = largest.max(tolerance);
                        out.push(Quantity {
                            name: at(name),
                            values,
                            tolerance,
                        });
                    };
                let points = rule.get(cell).expect("points").points();
                let values = volume.to_host_cell_major(b).expect("fields");
                push("evaluate", values, points, None);
                let on_facets = facets.get(cell).expect("facet points").points().points();
                let values = facet.to_host_cell_major(b).expect("facet fields");
                push("evaluate_facets", values, on_facets, None);
                let (at_points, picked) = cell_points(mesh, points, b, usize::MAX);
                let values = u.evaluate_at(&at_points, op).expect("evaluate_at");
                let values = values.to_host_cell_major(b).expect("point values");
                push("evaluate_at", values, points, Some(&picked));
            }
            out.push(Quantity {
                name: format!("integrate_basis {op:?}, {} parts, {}", T::PARTS, case.what),
                values: integrate(&space, &rule, op, T::PARTS, |_, f| f()),
                tolerance: largest,
            });
        }
        out
    }

    fn check_case<F, TD, GD>(case: &Case)
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let compute = |client: &Client, check: bool| {
            let mesh = build::<F, TD, GD>(&case.host, client);
            let tables = tables(
                &FunctionSpace::new(&mesh, case.family, case.continuity, case.shape).unwrap(),
            );
            let mut values = quantities::<F, F, TD, GD>(&mesh, case, check);
            values.extend(quantities::<F, Complex<F>, TD, GD>(&mesh, case, check));
            (tables, values)
        };
        let (native_tables, got) = on_native(&case.what, || compute(&native(), true));
        // `loops` compiles few kernels; the other strategies have tests of their own. One test at a
        // time: launches from several threads oversubscribe CubeCL's CPU runtime.
        static REFERENCE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _alone = REFERENCE.lock().unwrap_or_else(|e| e.into_inner());
        let (cubecl_tables, want) =
            with_strategies(StrategyOverride::Fixed(Strategy::Loops), || {
                compute(&cubecl_reference::<F>(), false)
            });
        assert_eq!(native_tables, cubecl_tables, "{}", case.what);
        for (got, want) in got.iter().zip(&want) {
            assert_eq!(got.name, want.name);
            let at = format!("{}, native against CubeCL", got.name);
            assert_close(
                &at,
                &widen(&got.values),
                &widen(&want.values),
                got.tolerance,
            );
        }
    }

    /// Small meshes of every cell, with both orientations of the surfaces and curves.
    fn meshes() -> Vec<(&'static str, HostMesh)> {
        let curve = |gd: usize| {
            interval_box(5, 2).mapped(gd, |x| {
                let mut out = vec![x[0], 0.2 * (3.0 * x[0]).sin()];
                out.extend((gd == 3).then(|| 0.1 * x[0] * x[0]));
                out
            })
        };
        vec![
            ("intervals", interval_box(5, 2)),
            ("intervals in 2D", curve(2)),
            ("intervals in 3D", curve(3)),
            (
                "triangles",
                square_box(Cell2::Triangle, 3, 2).perturbed(0.03),
            ),
            (
                "quadrilaterals",
                square_box(Cell2::Quadrilateral, 3, 2).perturbed(0.03),
            ),
            ("a mixed surface", mixed_surface(0, 2)),
            (
                "tetrahedra",
                with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 1, 2), 5),
            ),
            (
                "hexahedra",
                with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 3),
            ),
            ("prisms", cube_box(Cell3::Prism, 1, 2).perturbed(0.03)),
            ("pyramids", cube_box(Cell3::Pyramid, 1, 1)),
            ("a mixed box", mixed_box(1, 1)),
        ]
    }

    fn check<F>(kind: Kind)
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
    {
        let degrees: &[u32] = if cfg!(debug_assertions) {
            &[2]
        } else {
            &[1, 2, 3, 5]
        };
        for (name, host) in meshes() {
            if !exists(kind, &host) {
                continue;
            }
            let pyramids = host
                .blocks
                .iter()
                .any(|b| b.cell == tetraloma::CellType::Pyramid);
            for &p in degrees.iter().filter(|p| **p <= 3 || !pyramids) {
                for case in cases_on(kind, p, name, &host) {
                    with_dims!(case.host, check_case::<F>(&case));
                }
            }
        }
    }

    macro_rules! families {
        ($($name:ident: $kind:ident, $real:ty;)*) => {$(
            #[test]
            fn $name() {
                check::<$real>(Kind::$kind);
            }
        )*};
    }
    families! {
        lagrange_f32: Lagrange, f32;
        lagrange_f64: Lagrange, f64;
        discontinuous_f32: Discontinuous, f32;
        discontinuous_f64: Discontinuous, f64;
        n1curl_f32: N1curl, f32;
        n1curl_f64: N1curl, f64;
        raviart_thomas_f32: RaviartThomas, f32;
        raviart_thomas_f64: RaviartThomas, f64;
    }

    /// The geometry space and its view evaluate to the physical points, relative to the origin.
    #[test]
    fn geometry_view() {
        fn run<F: Real + FieldScalar<Real = F>>() {
            let h = square_box(Cell2::Quadrilateral, 5, 3).perturbed(0.02);
            let (got, points) = on_native("geometry view", || {
                let mesh = build::<F, D2, D2>(&h, &native());
                let rule = QuadRule::for_grid(&mesh, 3).unwrap();
                let space = FunctionSpace::geometry(&mesh).unwrap();
                let view = tetraloma::GridFunctionRef::geometry(&space).unwrap();
                let got = view.evaluate(&rule, Op::Value).unwrap();
                let x = mesh.physical_points(&rule).unwrap();
                let origin = mesh.origin();
                let x: Vec<f64> = tetraloma_testing::reference::field_f64(&x.blocks[0])
                    .unwrap()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|x| [x[0] - origin.as_ref()[0], x[1] - origin.as_ref()[1]])
                    .collect();
                (got.to_host_cell_major(0).unwrap(), x)
            });
            let tolerance = tetraloma_testing::reference::tolerance::<F>(1.0);
            assert_close("geometry view", &widen(&got), &points, tolerance);
        }
        run::<f32>();
        run::<f64>();
    }

    /// A forced GPU strategy falls back to `Loops`, which alone is recorded (ADR-0092, contract 8).
    #[test]
    fn forced_gpu_strategies_run_loops() {
        let h = cube_box(Cell3::Tetrahedron, 2, 1);
        let mesh = build::<f64, D3, D3>(&h, &native());
        let n1curl = ef(Family::N1curl, 2, Variant::Legendre, None);
        let space = FunctionSpace::new(&mesh, n1curl, Continuity::Continuous, &[]).unwrap();
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let compute = || {
            let real = make_gf::<_, f64>(&space, 5).evaluate(&rule, Op::Value);
            let complex = make_gf::<_, Complex<f64>>(&space, 6).evaluate(&rule, Op::Curl);
            let values = [real, complex].map(|f| bits(&f.unwrap().to_host_cell_major(0).unwrap()));
            (
                values,
                bits(&integrate(&space, &rule, Op::Value, 1, |_, f| f())),
            )
        };
        let under = |s: StrategyOverride| {
            on_native("forced strategies", || {
                record_strategies(|| with_strategies(s, compute))
            })
        };
        let (want, ran) = under(StrategyOverride::Policy);
        for family in FAMILIES {
            assert!(ran.iter().any(|r| r.0 == family), "{family:?}: {ran:?}");
        }
        assert!(ran.iter().all(|r| r.1 == Strategy::Loops), "{ran:?}");
        for s in [
            Strategy::Direct,
            Strategy::Loops,
            Strategy::Shared,
            Strategy::Cooperative,
        ] {
            let (got, forced) = under(StrategyOverride::Fixed(s));
            assert_eq!(forced, ran, "{s:?}");
            assert_eq!(got, want, "{s:?}");
        }
    }

    /// Spaces on blocks without cells, and evaluation at no points.
    #[test]
    fn empty_blocks_and_no_points() {
        let client = native();
        let h = square_box(Cell2::Triangle, 1, 1).first_cells(0);
        let mesh = build::<f32, D2, D2>(&h, &client);
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        for continuity in [Continuity::Continuous, Continuity::Discontinuous] {
            let family = ef(Family::RaviartThomas, 2, Variant::Legendre, None);
            let space = FunctionSpace::new(&mesh, family, continuity, &[]).unwrap();
            let u = make_gf::<_, f32>(&space, 3);
            let fields = u.evaluate(&rule, Op::Div).unwrap();
            assert_eq!(fields.to_host_cell_major(0).unwrap(), Vec::<f32>::new());
            let points = CellPoints::new(
                &client,
                0,
                DeviceBuffer::from_host(&client, &[]).unwrap(),
                DeviceBuffer::from_host(&client, &[]).unwrap(),
            );
            let fields = u.evaluate_at(&points.unwrap(), Op::Value).unwrap();
            assert_eq!(fields.num_cells(0), 0);
            assert_eq!(
                integrate(&space, &rule, Op::Div, 1, |_, f| f()),
                Vec::<f32>::new()
            );
        }
    }
}

mod determinism {
    //! Bitwise equality over vector sizes, tiles, chunks, block sizes, runs and thread counts.

    use super::*;

    const CHUNK_CELLS: usize = 96;
    /// The cells of the meshes: seven chunks of [`CHUNK_CELLS`], the last one short.
    const CELLS: usize = 7 * CHUNK_CELLS - 5;

    /// How [`case_bits`] runs the kernels.
    #[derive(Clone, Copy, Debug)]
    struct Run {
        vector: VectorSizeOverride,
        tile: usize,
        /// Seven chunks per field instead of one.
        chunked: bool,
        /// Bytes per worker block, instead of the policy's.
        block_bytes: Option<usize>,
    }

    const WIDEST: Run = Run {
        vector: VectorSizeOverride::Widest,
        tile: 16,
        chunked: false,
        block_bytes: None,
    };

    impl Run {
        fn scoped<R>(self, f: impl FnOnce() -> R) -> R {
            with_quad_tile(self.tile, || {
                with_vector_size(self.vector, || match self.block_bytes {
                    Some(bytes) => with_cpu_block_bytes(bytes, f),
                    None => f(),
                })
            })
        }

        /// Runs `f` with allocations limited to `values` reals if the run is chunked.
        fn limited<F: Real, R>(self, client: &Client, values: usize, f: impl FnOnce() -> R) -> R {
            if !self.chunked {
                return f();
            }
            let mut limits = client.properties().clone();
            limits.memory.max_page_size = (values * size_of::<F>()) as u64;
            with_properties(limits, f)
        }

        fn field_bits<F: Real>(self, fields: &FunctionFields<F>, what: &str) -> Vec<u64> {
            let chunks = fields.block(0).len();
            assert_eq!(chunks, if self.chunked { 7 } else { 1 }, "{what}: chunks");
            bits(&fields.to_host_cell_major(0).expect("fields"))
        }
    }

    type Bits = Vec<(String, Vec<u64>)>;

    fn scalar_bits<F, T, TD, GD>(
        mesh: &Mesh<F, TD, GD>,
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        run: Run,
        case: &Case,
    ) -> Bits
    where
        F: Real + FieldScalar<Real = F>,
        T: FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let client = mesh.client();
        let mut out = Bits::new();
        let u = make_gf::<_, T>(space, 71);
        let rule = QuadRule::for_grid(mesh, 6).expect("rule");
        let cell = mesh.cell_blocks()[0].cell;
        let points = rule.get(cell).expect("points");
        let facets = FacetQuadRule::new(client, &[cell], 7, QuadratureType::Default);
        let facets = facets.expect("facet rule");
        let on_facets = facets.get(cell).expect("facet points").points().len();
        let element = &space.dofmap(0).element;
        let map = case.family.map.unwrap_or(element.map_type());
        let scalars = space.block_size() * T::PARTS;
        for &op in &case.ops {
            let what = format!("{op:?}, {} parts, {}", T::PARTS, case.what);
            let size = function_eval::op_value_size(map, op, TD::N, GD::N).expect("operator");
            let comps = size * scalars;
            if run.chunked {
                // The tabulations, which the rules keep, are larger than the limits below.
                u.evaluate(&rule, op).expect("evaluate");
                u.evaluate_facets(&facets, op).expect("evaluate_facets");
                integrate(space, &rule, op, T::PARTS, |_, f| f());
            }
            let fields = run.limited::<F, _>(client, CHUNK_CELLS * points.len() * comps, || {
                u.evaluate(&rule, op).expect("evaluate")
            });
            out.push((format!("evaluate {what}"), run.field_bits(&fields, &what)));
            let fields = run.limited::<F, _>(client, CHUNK_CELLS * on_facets * comps, || {
                u.evaluate_facets(&facets, op).expect("evaluate_facets")
            });
            let name = format!("evaluate_facets {what}");
            out.push((name, run.field_bits(&fields, &what)));

            // Chunks of `CHUNK_CELLS` points for the widest row of the point kernels.
            let coordinates = mesh.geometry_block(0).dofmap.stride as usize * GD::N;
            let rows = comps.max(element.dim() * scalars).max(coordinates).max(9);
            let values = CHUNK_CELLS * rows;
            let per_chunk = values / comps / 16 * 16;
            let (at, _) = cell_points(mesh, points.points(), 0, 7 * per_chunk - 3);
            let fields = run.limited::<F, _>(client, values, || {
                u.evaluate_at(&at, op).expect("evaluate_at")
            });
            let chunks = fields.block(0).len();
            assert_eq!(
                chunks,
                if run.chunked {
                    at.len().div_ceil(per_chunk)
                } else {
                    1
                }
            );
            let values = fields.to_host_cell_major(0).expect("point values");
            out.push((format!("evaluate_at {what}"), bits(&values)));

            let integrals = integrate(space, &rule, op, T::PARTS, |comps, f| {
                run.limited::<F, _>(client, CHUNK_CELLS * points.len() * comps, f);
            });
            out.push((format!("integrate_basis {what}"), bits(&integrals)));
            e_vector_chunks::<F, T, TD, GD>(space, &u, run, op, comps, &what, &mut out);
        }
        out
    }

    /// `evaluate` and `integrate_basis` with several E-vector chunks if the run is chunked. A rule of
    /// few points makes the E-vector the largest allocation.
    fn e_vector_chunks<F, T, TD, GD>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        u: &GridFunction<'_, Mesh<F, TD, GD>, T>,
        run: Run,
        op: Op,
        comps: usize,
        what: &str,
        out: &mut Bits,
    ) where
        F: Real + FieldScalar<Real = F>,
        T: FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let mesh = space.grid();
        let client = mesh.client();
        let rule = QuadRule::for_grid(mesh, 1).expect("rule");
        let points = rule.get(mesh.cell_blocks()[0].cell).expect("points");
        let width = space.block_size() * T::PARTS;
        let per_cell = space.dofmap(0).element.dim() * width;
        // A tile of the widest field, and `CHUNK_CELLS` cells of the E-vector.
        let values = (16 * points.len() * comps.max(9)).max(CHUNK_CELLS * per_cell);
        let expected = |values: usize| {
            if run.chunked {
                CELLS.div_ceil(values / per_cell / 16 * 16)
            } else {
                1
            }
        };
        let launches = |plans: &[(KernelKind, tetraloma_device::LaunchPlan)], kind| {
            plans.iter().filter(|p| p.0 == kind).count()
        };
        if run.chunked {
            // The tabulations, as above.
            u.evaluate(&rule, op).expect("evaluate");
            integrate(space, &rule, op, T::PARTS, |_, f| f());
        }
        let (fields, plans) = record_plans(|| {
            run.limited::<F, _>(client, values, || u.evaluate(&rule, op).expect("evaluate"))
        });
        let gathers = launches(&plans, KernelKind::FunctionGather);
        assert_eq!(gathers, expected(values), "{what}: gather launches");
        let fields = fields.to_host_cell_major(0).expect("fields");
        out.push((format!("evaluate, E-vector chunks, {what}"), bits(&fields)));

        // The L-vector of the integrals is one padded allocation.
        let l_vector = (space.index_map().num_local() * width).next_multiple_of(16);
        let values = values.max(l_vector);
        let mut fields = FunctionFields::uninit(mesh, &rule, comps).expect("fields");
        fill(&mut fields, 113);
        let (integrals, plans) = record_plans(|| {
            run.limited::<F, _>(client, values, || {
                space
                    .integrate_basis(&rule, &fields, op)
                    .expect("integrate")
            })
        });
        let sums = launches(&plans, KernelKind::FunctionAccumulate);
        assert_eq!(sums, expected(values), "{what}: accumulate launches");
        // Cells of a continuous space share DOFs, so the E-vector is longer than the L-vector.
        if run.chunked && num_entries(space) > space.index_map().num_local() {
            assert!(sums > 1, "{what}: one E-vector chunk");
        }
        let integrals = integrals.to_host().expect("integrals");
        let name = format!("integrate_basis, E-vector chunks, {what}");
        out.push((name, bits(&integrals)));
    }

    /// The entries of the dofmap.
    fn num_entries<G: DeviceGrid>(space: &FunctionSpace<'_, G>) -> usize {
        CELLS * space.dofmap(0).element.dim()
    }

    fn case_bits<F, TD, GD>(client: &Client, run: Run, case: &Case) -> Bits
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        assert_eq!(case.host.num_cells(), CELLS, "{}: cells", case.what);
        run.scoped(|| {
            let mesh = build::<F, TD, GD>(&case.host, client);
            let space = FunctionSpace::new(&mesh, case.family, case.continuity, case.shape);
            let space = space.unwrap_or_else(|e| panic!("{}: {e}", case.what));
            // The grid keeps its coordinates' chunks: make them under a limit of their own.
            let coordinates = mesh.geometry_block(0).dofmap.stride as usize * GD::N;
            run.limited::<F, _>(client, CHUNK_CELLS * coordinates, || {
                mesh.evector(0).map(|_| ()).expect("coordinates")
            });
            let mut out = tables(&space);
            out.extend(scalar_bits::<F, F, TD, GD>(&mesh, &space, run, case));
            out.extend(scalar_bits::<F, Complex<F>, TD, GD>(
                &mesh, &space, run, case,
            ));
            out
        })
    }

    /// Meshes of [`CELLS`] cells.
    fn meshes(kind: Kind) -> Vec<(&'static str, HostMesh)> {
        let square = |cell, n| square_box(cell, n, 1).perturbed(0.2 / n as f64);
        let cube = |cell, n| cube_box(cell, n, 1).perturbed(0.1 / n as f64);
        let lifted = |h: HostMesh| h.mapped(3, |x| vec![x[0], x[1], 0.2 * x[0] * x[1]]);
        let meshes = [
            ("intervals in 3D", {
                interval_box(CELLS, 1).mapped(3, |x| vec![x[0], x[0] * x[0], 0.5 * x[0]])
            }),
            ("triangles", square(Cell2::Triangle, 19)),
            (
                "quadrilaterals in 3D",
                lifted(square(Cell2::Quadrilateral, 26)),
            ),
            (
                "tetrahedra",
                with_permuted_vertices(&cube(Cell3::Tetrahedron, 5), 7),
            ),
            ("hexahedra", cube(Cell3::Hexahedron, 9)),
            ("prisms", cube(Cell3::Prism, 7)),
            ("pyramids", cube(Cell3::Pyramid, 5)),
        ];
        meshes
            .into_iter()
            .filter(|(_, h)| exists(kind, h))
            .map(|(what, h)| (what, h.first_cells(CELLS)))
            .collect()
    }

    /// The vector sizes of the plans of the function kinds that `f` makes.
    fn planned_sizes<R>(f: impl FnOnce() -> R) -> (R, Vec<(KernelKind, usize)>) {
        let (result, plans) = record_plans(f);
        let sizes = plans.iter().filter_map(|(kind, plan)| {
            use KernelKind::{
                DofTransform, FunctionAccumulate, FunctionEval, FunctionEvalComplex, FunctionGather,
            };
            let function = matches!(
                kind,
                FunctionGather
                    | DofTransform
                    | FunctionEval
                    | FunctionEvalComplex
                    | FunctionAccumulate
            );
            function.then_some((*kind, plan.vector_size))
        });
        let sizes = sizes.collect();
        (result, sizes)
    }

    fn check_case<F, TD, GD>(case: &Case)
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let client = native();
        let bits_of = |client: &Client, run: Run| {
            on_native(&format!("{run:?}"), || {
                case_bits::<F, TD, GD>(client, run, case)
            })
        };
        let scalar = Run {
            vector: VectorSizeOverride::Scalar,
            ..WIDEST
        };
        let (want, sizes) = planned_sizes(|| bits_of(&client, scalar));
        assert!(
            !sizes.is_empty() && sizes.iter().all(|s| s.1 == 1),
            "scalar plans: {sizes:?}"
        );
        let check = |got: Bits, what: &str| {
            assert_eq!(got.len(), want.len(), "{what}: quantities");
            for ((name, got), (_, want)) in got.iter().zip(&want) {
                let differs = got.iter().zip(want).position(|(a, b)| a != b);
                assert!(
                    got.len() == want.len() && differs.is_none(),
                    "{name}, {what}: {} values against {}, first difference at {differs:?}",
                    got.len(),
                    want.len()
                );
            }
        };
        let (got, sizes) = planned_sizes(|| bits_of(&client, WIDEST));
        check(got, "native SIMD against scalar");
        let lanes = simd_test::lanes(size_of::<F>());
        assert!(
            !sizes.is_empty() && sizes.iter().all(|s| s.1 >= lanes),
            "widest plans, {lanes} lanes: {sizes:?}"
        );
        let chunked = Run {
            chunked: true,
            ..WIDEST
        };
        for (what, run) in [
            ("a second run", WIDEST),
            ("tile 1", Run { tile: 1, ..WIDEST }),
            ("seven chunks", chunked),
            (
                "scalar, seven chunks",
                Run {
                    chunked: true,
                    ..scalar
                },
            ),
            (
                "4 KiB blocks",
                Run {
                    block_bytes: Some(4 << 10),
                    ..WIDEST
                },
            ),
        ] {
            check(bits_of(&client, run), what);
        }
        let all = std::thread::available_parallelism().map_or(1, usize::from);
        for threads in [1, 2, 4, all] {
            let client = Client::cpu_with_threads(threads).expect("native CPU client");
            check(bits_of(&client, WIDEST), &format!("{threads} threads"));
        }
    }

    fn check<F>(kind: Kind)
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
    {
        if let Ok(expected) = std::env::var("TETRALOMA_EXPECT_SIMD_TIER") {
            assert_eq!(simd_test::active_tier(), expected);
        }
        for (name, host) in meshes(kind) {
            for case in cases_on(kind, 2, name, &host) {
                with_dims!(case.host, check_case::<F>(&case));
            }
        }
    }

    macro_rules! families {
        ($($name:ident: $kind:ident, $real:ty;)*) => {$(
            #[test]
            fn $name() {
                check::<$real>(Kind::$kind);
            }
        )*};
    }
    families! {
        lagrange_f32: Lagrange, f32;
        lagrange_f64: Lagrange, f64;
        discontinuous_f32: Discontinuous, f32;
        discontinuous_f64: Discontinuous, f64;
        n1curl_f32: N1curl, f32;
        n1curl_f64: N1curl, f64;
        raviart_thomas_f32: RaviartThomas, f32;
        raviart_thomas_f64: RaviartThomas, f64;
    }
}
