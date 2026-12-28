//! M15 single-rank evaluation acceptance tests A1, A2, A3, A7, A10 and A11
//! (docs/plans/M15.md; docs/design.md, section 29; ADR-0087).

use std::f64::consts::PI;

use num_complex::Complex;
use tetraloma::{
    Cell2, Cell3, CellPoints, Continuity, D1, D2, D3, DeviceBuffer, DeviceGrid, Dim, EmbeddedIn,
    FacetQuadRule, Family, FieldScalar, FunctionFields, FunctionSpace, GridError, GridFunctionRef,
    MapType, Mesh, NodeFamily, Op, OrientationRule, QuadRule, QuadratureType, Real, TopoDim,
    Variant,
};
use tetraloma_device::Client;
use tetraloma_device::testing::with_vector_size;
use tetraloma_device::{DeviceClass, VectorSizeOverride};
use tetraloma_function::testing::{
    FunctionStrategyFamily, Strategy, StrategyOverride, record_strategies, with_strategy,
};
use tetraloma_testing::{
    ball, bitwise_device, circle, cube_box, function_eval, interval_box, mixed_box, mixed_surface,
    reference, sphere, square_box,
};

use crate::{
    assert_close, bits, build_with_entities, ef, make_complex_and_parts, make_gf, run_real,
    runs_as, widen,
};

fn check_eval_vs_ref<F, TD, GD>(
    mesh: &Mesh<F, TD, GD>,
    rule: &QuadRule<F, TD>,
    fam: tetraloma_function::ElementFamily,
    cont: Continuity,
    bshape: &[usize],
    op: Op,
    seed: u64,
) where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let space = FunctionSpace::new(mesh, fam, cont, bshape).unwrap();
    let u = make_gf::<_, F>(&space, seed);
    let fields = u.evaluate(rule, op).unwrap();
    for (b, cb) in mesh.cell_blocks().iter().enumerate() {
        let pts = rule.get(cb.cell).unwrap().points();
        let got: Vec<f64> = fields
            .to_host_cell_major(b)
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        let want = function_eval::reference_evaluate(&u, b, pts, op).unwrap();
        let tol = function_eval::function_tolerance(&space, b, pts, op).unwrap();
        assert_close(
            &format!("{fam:?} {cont:?} {bshape:?} {op:?} b={b}"),
            &got,
            &want,
            tol,
        );
    }
}

fn check_mesh_families<F, TD, GD>(
    mesh: &Mesh<F, TD, GD>,
    max_p: u32,
    has_gll: bool,
    has_vec: bool,
    deriv: bool,
) where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let rule = QuadRule::for_grid(mesh, 2).unwrap();
    let lag_op = if deriv { Op::Grad } else { Op::Value };
    for p in 0..=max_p {
        if p >= 1 {
            for bs in [&[][..], &[2][..]] {
                check_eval_vs_ref(
                    mesh,
                    &rule,
                    ef(
                        Family::Lagrange,
                        p,
                        Variant::Nodal(NodeFamily::Equispaced),
                        None,
                    ),
                    Continuity::Continuous,
                    bs,
                    lag_op,
                    11 + u64::from(p),
                );
            }
            if has_gll {
                check_eval_vs_ref(
                    mesh,
                    &rule,
                    ef(Family::Lagrange, p, Variant::Nodal(NodeFamily::Gll), None),
                    Continuity::Continuous,
                    &[],
                    lag_op,
                    23 + u64::from(p),
                );
            }
        }
        for (v, map) in [
            (Variant::Nodal(NodeFamily::Equispaced), None),
            (
                Variant::Nodal(NodeFamily::Equispaced),
                Some(MapType::L2Piola),
            ),
            (Variant::Nodal(NodeFamily::Gll), None),
            (Variant::Nodal(NodeFamily::Gll), Some(MapType::L2Piola)),
            (Variant::Legendre, None),
            (Variant::Legendre, Some(MapType::L2Piola)),
        ] {
            if (v == Variant::Nodal(NodeFamily::Gll) && !has_gll)
                || (map == Some(MapType::L2Piola) && deriv)
            {
                continue;
            }
            let shapes: &[&[usize]] = if map == Some(MapType::L2Piola) {
                &[&[], &[2]]
            } else {
                &[&[]]
            };
            for bs in shapes {
                check_eval_vs_ref(
                    mesh,
                    &rule,
                    ef(Family::Lagrange, p, v, map),
                    Continuity::Discontinuous,
                    bs,
                    lag_op,
                    37 + u64::from(p),
                );
            }
        }
        if has_vec && p >= 1 {
            for (fam, op) in [
                (Family::N1curl, if deriv { Op::Curl } else { Op::Value }),
                (
                    Family::RaviartThomas,
                    if deriv { Op::Div } else { Op::Value },
                ),
            ] {
                for cont in [Continuity::Continuous, Continuity::Discontinuous] {
                    check_eval_vs_ref(
                        mesh,
                        &rule,
                        ef(fam, p, Variant::Legendre, None),
                        cont,
                        &[],
                        op,
                        53 + u64::from(p),
                    );
                }
            }
        }
    }
}

fn check_codim0_suite<F: Real + FieldScalar<Real = F>>(client: &Client, deriv: bool) {
    let warp3 = |h: tetraloma_testing::HostMesh| {
        h.mapped(3, |x| {
            vec![
                x[0] + 0.04 * x[1] * x[2],
                x[1] + 0.03 * x[0] * x[2],
                x[2] + 0.02 * x[0] * x[1],
            ]
        })
    };
    for g in 1..=3 {
        let curve = |h: tetraloma_testing::HostMesh| if g > 1 { h.perturbed(0.05) } else { h };
        let m1 = build_with_entities::<F, D1, D1>(curve(interval_box(2, g)), client);
        check_mesh_families(&m1, 6, true, false, deriv);
        for c2 in [Cell2::Triangle, Cell2::Quadrilateral] {
            let m2 = build_with_entities::<F, D2, D2>(curve(square_box(c2, 2, g)), client);
            check_mesh_families(&m2, 6, true, true, deriv);
        }
        for (c3, max_p, has_gll, has_vec) in [
            (Cell3::Tetrahedron, 6, true, true),
            (Cell3::Hexahedron, 6, true, true),
            (Cell3::Prism, 6, true, false),
            (Cell3::Pyramid, 3, false, false),
        ] {
            let base = if c3 == Cell3::Hexahedron && g == 1 {
                cube_box(c3, 2, g).first_cells(2)
            } else {
                cube_box(c3, 1, g)
            };
            let host = if g > 1 && c3 == Cell3::Pyramid {
                warp3(base)
            } else {
                curve(base)
            };
            let m3 = build_with_entities::<F, D3, D3>(host, client);
            check_mesh_families(&m3, max_p, has_gll, has_vec, deriv);
        }
        let mix = build_with_entities::<F, D3, D3>(curve(mixed_box(1, g)), client);
        check_mesh_families(&mix, 3, false, false, deriv);
        if g >= 2 {
            let b3 = build_with_entities::<F, D3, D3>(ball(0, g).first_cells(4), client);
            check_mesh_families(&b3, 6, true, true, deriv);
        }
    }
}

/// M15 A1: `evaluate` with `Op::Value` matches the host `f64` reference across all families,
/// cells, variants and maps (`p <= 6`, pyramids `p <= 3`) on affine and curved (`g = 2, 3`) meshes.
#[test]
fn evaluate_value_matches_host_reference() {
    fn run<F: Real + FieldScalar<Real = F>>(c: &Client) {
        check_codim0_suite::<F>(c, false);
    }
    run_real!(run);
}

/// M15 A2: `evaluate` with each family's derivative (`Grad`, `Curl`, `Div`) matches the host `f64`
/// reference under the same conditions as A1.
#[test]
fn evaluate_derivative_matches_host_reference() {
    fn run<F: Real + FieldScalar<Real = F>>(c: &Client) {
        check_codim0_suite::<F>(c, true);
    }
    run_real!(run);
}

/// M15 A3: `evaluate` (`Value` and derivative) matches the host `f64` reference on embedded 3D
/// surfaces (oriented with flipped cells exercising `det_s J`) and 2D/3D curves for `p <= 6`.
#[test]
fn evaluate_embedded_manifolds_matches_host_reference() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client) {
        for (host, orient) in [
            (
                sphere(0, 2).with_flipped_cells(7, 0.5),
                OrientationRule::Outward,
            ),
            (
                mixed_surface(0, 2).with_flipped_cells(11, 0.5),
                OrientationRule::AwayFrom([0.5, 0.5, -2.0]),
            ),
        ] {
            let mut surf = build_with_entities::<F, D2, D3>(host, client);
            surf.orient(orient).unwrap();
            assert!(
                surf.cell_blocks().iter().any(|cb| cb
                    .flags
                    .to_host()
                    .unwrap()
                    .iter()
                    .any(|&f| (f & 1) != 0)),
                "expected flipped surface cells to exercise signed det_s J"
            );
            for deriv in [false, true] {
                check_mesh_families(&surf, 6, true, true, deriv);
            }
        }
        let c2 = build_with_entities::<F, D1, D2>(circle(4, 2), client);
        let helix = interval_box(4, 2).mapped(3, |x| {
            let t = 2.0 * PI * x[0];
            vec![t.cos(), t.sin(), 0.5 * x[0]]
        });
        let c3 = build_with_entities::<F, D1, D3>(helix, client);
        for deriv in [false, true] {
            check_mesh_families(&c2, 6, true, false, deriv);
            check_mesh_families(&c3, 6, true, false, deriv);
        }
    }
    run_real!(run);
}

fn check_geom_view<F, TD, GD>(mesh: &Mesh<F, TD, GD>, label: &str)
where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let rule = QuadRule::for_grid(mesh, 2).unwrap();
    let space = FunctionSpace::geometry(mesh).unwrap();
    let view = GridFunctionRef::geometry(&space).unwrap();
    let got_f = view.evaluate(&rule, Op::Value).unwrap();
    let phys = mesh.physical_points(&rule).unwrap();
    let origin = mesh.origin();
    let origin_slice: &[f64] = origin.as_ref();
    let tol = reference::tolerance::<F>(1.0);
    for b in 0..mesh.cell_blocks().len() {
        let got: Vec<f64> = got_f
            .to_host_cell_major(b)
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        let want: Vec<f64> = reference::field_f64(&phys.blocks[b])
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(i, x)| x - origin_slice[i % GD::N])
            .collect();
        assert_close(&format!("{label} b={b}"), &got, &want, tol);
    }
}

/// M15 A7: `GridFunctionRef::geometry` evaluated at a rule matches `physical_points - origin()`
/// for geometry degrees `1..=4`, and rejects non-geometry spaces with `SpaceMismatch`.
#[test]
fn geometry_view_matches_physical_points_minus_origin() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client) {
        let shift = [10.0, -5.0, 2.5];
        let shifted = |h: tetraloma_testing::HostMesh| {
            let gd = h.gdim;
            h.mapped(gd, |x| (0..gd).map(|i| x[i] + shift[i]).collect())
        };
        for g in 1..=4 {
            for nf in [NodeFamily::Equispaced, NodeFamily::Gll] {
                let m1 = shifted(interval_box(2, g).with_node_family(nf))
                    .build::<F, D1, D1>(client)
                    .unwrap();
                check_geom_view(&m1, &format!("1D g={g} {nf:?}"));
                let h2 = square_box(Cell2::Quadrilateral, 2, g).with_node_family(nf);
                let h2 = if g > 1 { h2.perturbed(0.04) } else { h2 };
                let m2 = shifted(h2).build::<F, D2, D2>(client).unwrap();
                check_geom_view(&m2, &format!("2D g={g} {nf:?}"));
                let h3 = cube_box(Cell3::Tetrahedron, 1, g).with_node_family(nf);
                let h3 = if g > 1 { h3.perturbed(0.03) } else { h3 };
                let m3 = shifted(h3).build::<F, D3, D3>(client).unwrap();
                check_geom_view(&m3, &format!("3D tet g={g} {nf:?}"));
            }
            let s3 = shifted(sphere(0, g)).build::<F, D2, D3>(client).unwrap();
            check_geom_view(&s3, &format!("sphere g={g}"));
            if g <= 3 {
                let hm = mixed_box(1, g);
                let hm = if g > 1 { hm.perturbed(0.03) } else { hm };
                let mix = shifted(hm).build::<F, D3, D3>(client).unwrap();
                check_geom_view(&mix, &format!("mixed g={g}"));
            }
        }
        let m = square_box(Cell2::Triangle, 1, 1)
            .build::<F, D2, D2>(client)
            .unwrap();
        let non_geom = FunctionSpace::new(
            &m,
            ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            ),
            Continuity::Continuous,
            &[2],
        )
        .unwrap();
        assert!(matches!(
            GridFunctionRef::geometry(&non_geom),
            Err(GridError::SpaceMismatch(_))
        ));
    }
    run_real!(run);
}

fn pack_cell_points<F: Real, TD: TopoDim, G: DeviceGrid<F = F, TD = TD>>(
    grid: &G,
    rule: &QuadRule<F, TD>,
    b: usize,
) -> CellPoints<F, TD> {
    let cb = &grid.cell_blocks()[b];
    let nc = cb.index_map.num_local();
    let ps = rule.get(cb.cell).unwrap();
    let (nq, pts) = (ps.len(), ps.points());
    let mut cells = Vec::with_capacity(nc * nq);
    let mut coords = Vec::with_capacity(nc * pts.len());
    for c in 0..nc {
        cells.extend(std::iter::repeat_n(c as u32, nq));
        coords.extend(pts.iter().copied().map(F::narrow));
    }
    let c = grid.client();
    CellPoints::new(
        c,
        b,
        DeviceBuffer::from_host(c, &cells).unwrap(),
        DeviceBuffer::from_host(c, &coords).unwrap(),
    )
    .unwrap()
}

fn check_eval_at_case<F, TD, GD>(
    mesh: &Mesh<F, TD, GD>,
    fam: tetraloma_function::ElementFamily,
    cont: Continuity,
    op: Op,
    seed: u64,
) where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let rule = QuadRule::for_grid(mesh, 2).unwrap();
    let space = FunctionSpace::new(mesh, fam, cont, &[]).unwrap();
    let u = make_gf::<_, F>(&space, seed);
    let n_blocks = mesh.cell_blocks().len();
    let bw = bitwise_device();
    for b in 0..n_blocks {
        let cp = pack_cell_points(mesh, &rule, b);
        let at1 = u.evaluate_at(&cp, op).unwrap();
        assert_eq!(at1.num_blocks(), n_blocks);
        assert_eq!((at1.num_cells(b), at1.num_points(b)), (cp.len(), 1));
        for b2 in 0..n_blocks {
            if b2 != b {
                assert_eq!(at1.num_cells(b2), 0);
            }
        }
        let at2 = u.evaluate_at(&cp, op).unwrap();
        let sc = with_vector_size(VectorSizeOverride::Scalar, || {
            u.evaluate_at(&cp, op).unwrap()
        });
        let wi = with_vector_size(VectorSizeOverride::Widest, || {
            u.evaluate_at(&cp, op).unwrap()
        });
        let ev = u.evaluate(&rule, op).unwrap();
        let pts = rule.get(mesh.cell_blocks()[b].cell).unwrap().points();
        let tol = function_eval::function_tolerance(&space, b, pts, op).unwrap();
        let h = |f: &FunctionFields<F>| f.to_host_cell_major(b).unwrap();
        let (v1, v2, vsc, vwi, vev) = (h(&at1), h(&at2), h(&sc), h(&wi), h(&ev));
        assert_close(
            &format!("A10 {fam:?} {op:?} b={b}"),
            &widen(&v1),
            &widen(&vev),
            tol,
        );
        assert_eq!(bits(&v1), bits(&v2), "A10 determinism {fam:?} {op:?}");
        if bw {
            assert_eq!(
                bits(&vsc),
                bits(&vwi),
                "A10 vector invariance {fam:?} {op:?}"
            );
        } else {
            assert_close("A10 vec", &widen(&vsc), &widen(&vwi), tol);
        }
        // Complex `evaluate_at`: rule comparison, repeatability, `Scalar`/`Widest` vector-width
        // invariance, and real/imag split comparison (bitwise on CPU).
        let (uc, ur, ui) = make_complex_and_parts(&space, seed + 100);
        let atc1 = uc.evaluate_at(&cp, op).unwrap();
        assert_eq!(atc1.num_blocks(), n_blocks);
        assert_eq!((atc1.num_cells(b), atc1.num_points(b)), (cp.len(), 1));
        for b2 in 0..n_blocks {
            if b2 != b {
                assert_eq!(atc1.num_cells(b2), 0);
            }
        }
        let atc2 = uc.evaluate_at(&cp, op).unwrap();
        let scc = with_vector_size(VectorSizeOverride::Scalar, || {
            uc.evaluate_at(&cp, op).unwrap()
        });
        let wic = with_vector_size(VectorSizeOverride::Widest, || {
            uc.evaluate_at(&cp, op).unwrap()
        });
        let evc = uc.evaluate(&rule, op).unwrap();
        let (fc, fc2, fscc, fwic, fevc, fr, fi) = (
            h(&atc1),
            h(&atc2),
            h(&scc),
            h(&wic),
            h(&evc),
            h(&ur.evaluate_at(&cp, op).unwrap()),
            h(&ui.evaluate_at(&cp, op).unwrap()),
        );
        assert_close(
            &format!("A10 complex {fam:?} {op:?} b={b}"),
            &widen(&fc),
            &widen(&fevc),
            tol,
        );
        assert_eq!(
            bits(&fc),
            bits(&fc2),
            "A10 complex determinism {fam:?} {op:?}"
        );
        if bw {
            assert_eq!(
                bits(&fscc),
                bits(&fwic),
                "A10 complex vector invariance {fam:?} {op:?}"
            );
        } else {
            assert_close("A10 complex vec", &widen(&fscc), &widen(&fwic), tol);
        }
        let joined: Vec<F> = fr.iter().zip(&fi).flat_map(|(&r, &i)| [r, i]).collect();
        if bw {
            assert_eq!(
                bits(&fc),
                bits(&joined),
                "A10 complex bitwise {fam:?} {op:?}"
            );
        } else {
            assert_close("A10 complex", &widen(&fc), &widen(&joined), tol);
        }
    }
}

/// M15 A10 (ADR-0087): `evaluate_at` agrees with `evaluate` within section 16 tolerances on every
/// backend, is bitwise deterministic across runs and `Scalar`/`Widest` on CPU, and matches
/// separate real/imaginary evaluations for complex functions.
#[test]
fn evaluate_at_matches_evaluate_and_is_deterministic() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let aff = build_with_entities::<F, D2, D2>(square_box(Cell2::Triangle, 2, 1), client);
        check_eval_at_case(
            &aff,
            ef(
                Family::Lagrange,
                2,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            ),
            Continuity::Continuous,
            Op::Grad,
            5,
        );
        let q2 = build_with_entities::<F, D2, D2>(
            square_box(Cell2::Quadrilateral, 2, 2).perturbed(0.04),
            client,
        );
        for (fam, cont, op) in [
            (
                ef(
                    Family::Lagrange,
                    2,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                ),
                Continuity::Continuous,
                Op::Value,
            ),
            (
                ef(Family::Lagrange, 3, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                Op::Grad,
            ),
            (
                ef(Family::Lagrange, 5, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                Op::Value,
            ),
            (
                ef(Family::Lagrange, 5, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                Op::Grad,
            ),
            (
                ef(Family::Lagrange, 2, Variant::Legendre, None),
                Continuity::Discontinuous,
                Op::Grad,
            ),
            (
                ef(
                    Family::Lagrange,
                    2,
                    Variant::Legendre,
                    Some(MapType::L2Piola),
                ),
                Continuity::Discontinuous,
                Op::Value,
            ),
            (
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                Op::Value,
            ),
            (
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                Op::Div,
            ),
        ] {
            check_eval_at_case(&q2, fam, cont, op, 7);
        }
        let tet = build_with_entities::<F, D3, D3>(
            cube_box(Cell3::Tetrahedron, 1, 3).perturbed(0.03),
            client,
        );
        for p in 2..=4 {
            for op in [Op::Value, Op::Curl] {
                check_eval_at_case(
                    &tet,
                    ef(Family::N1curl, p, Variant::Legendre, None),
                    Continuity::Continuous,
                    op,
                    19 + u64::from(p),
                );
            }
        }
        let mut surf = build_with_entities::<F, D2, D3>(
            mixed_surface(0, 2).with_flipped_cells(9, 0.5),
            client,
        );
        surf.orient(OrientationRule::AwayFrom([0.5, 0.5, -2.0]))
            .unwrap();
        check_eval_at_case(
            &surf,
            ef(Family::RaviartThomas, 2, Variant::Legendre, None),
            Continuity::Continuous,
            Op::Value,
            31,
        );
        check_eval_at_case(
            &surf,
            ef(Family::N1curl, 2, Variant::Legendre, None),
            Continuity::Continuous,
            Op::Curl,
            33,
        );
        let helix = interval_box(3, 2).mapped(3, |x| {
            let t = 2.0 * PI * x[0];
            vec![t.cos(), t.sin(), 0.5 * x[0]]
        });
        let c3 = build_with_entities::<F, D1, D3>(helix, client);
        check_eval_at_case(
            &c3,
            ef(Family::Lagrange, 3, Variant::Nodal(NodeFamily::Gll), None),
            Continuity::Continuous,
            Op::Grad,
            41,
        );
    }
    run_real!(run);
}

fn check_complex_case<F, TD, GD>(
    mesh: &Mesh<F, TD, GD>,
    fam: tetraloma_function::ElementFamily,
    bshape: &[usize],
    op: Op,
    strategy: Strategy,
    seed: u64,
) where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let rule = QuadRule::for_grid(mesh, 2).unwrap();
    let space = FunctionSpace::new(mesh, fam, Continuity::Continuous, bshape).unwrap();
    let (uc, ur, ui) = make_complex_and_parts(&space, seed);
    let ov = StrategyOverride::Fixed(strategy);
    let ((fc, fr, fi), ran) = record_strategies(|| {
        with_strategy(FunctionStrategyFamily::FunctionEval, ov, || {
            with_strategy(FunctionStrategyFamily::FunctionEvalComplex, ov, || {
                (
                    uc.evaluate(&rule, op).unwrap(),
                    ur.evaluate(&rule, op).unwrap(),
                    ui.evaluate(&rule, op).unwrap(),
                )
            })
        })
    });
    let strategy = runs_as(mesh.client(), strategy);
    assert!(
        ran.contains(&(FunctionStrategyFamily::FunctionEval, strategy)),
        "{ran:?}"
    );
    assert!(
        ran.contains(&(FunctionStrategyFamily::FunctionEvalComplex, strategy)),
        "{ran:?}"
    );
    let bw = bitwise_device();
    for (b, cb) in mesh.cell_blocks().iter().enumerate() {
        let (hc, hr, hi) = (
            fc.to_host_cell_major(b).unwrap(),
            fr.to_host_cell_major(b).unwrap(),
            fi.to_host_cell_major(b).unwrap(),
        );
        let joined: Vec<F> = hr.iter().zip(&hi).flat_map(|(&r, &i)| [r, i]).collect();
        if bw {
            assert_eq!(
                bits(&hc),
                bits(&joined),
                "A11 {fam:?} {bshape:?} {op:?} {strategy:?}"
            );
        } else {
            let pts = rule.get(cb.cell).unwrap().points();
            let tol = function_eval::function_tolerance(&space, b, pts, op).unwrap();
            assert_close(
                &format!("A11 {fam:?} {op:?}"),
                &widen(&hc),
                &widen(&joined),
                tol,
            );
        }
    }
}

/// M15 A11: a complex function evaluates to its real and imaginary parts evaluated separately,
/// bitwise on the CPU runtime, forcing identical strategies on real and complex evaluation.
#[test]
fn complex_evaluate_matches_real_and_imag_bitwise() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let m2 = build_with_entities::<F, D2, D2>(
            square_box(Cell2::Quadrilateral, 2, 2).perturbed(0.04),
            client,
        );
        let tet = build_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 1, 1), client);
        for s in [
            Strategy::Direct,
            Strategy::Loops,
            Strategy::Shared,
            Strategy::Cooperative,
        ] {
            for bs in [&[][..], &[2][..]] {
                for op in [Op::Value, Op::Grad] {
                    check_complex_case(
                        &m2,
                        ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                        bs,
                        op,
                        s,
                        61,
                    );
                }
            }
            for op in [Op::Value, Op::Curl] {
                check_complex_case(
                    &tet,
                    ef(Family::N1curl, 2, Variant::Legendre, None),
                    &[],
                    op,
                    s,
                    67,
                );
            }
            for op in [Op::Value, Op::Div] {
                check_complex_case(
                    &m2,
                    ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                    &[],
                    op,
                    s,
                    71,
                );
                check_complex_case(
                    &tet,
                    ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                    &[],
                    op,
                    s,
                    73,
                );
            }
        }
        // M15 gate G12: check default policy on Prism p = 4, where shipped CPU f32 policy selects
        // `direct` for real `FunctionEval` and `loops` for `FunctionEvalComplex`. Both share the
        // identical sequential contraction order (`k = 0..dim`), so they agree bitwise on CPU, as
        // do the `loops` of the native backend
        // (and within §16 tolerance on GPUs).
        let prism = build_with_entities::<F, D3, D3>(cube_box(Cell3::Prism, 1, 1), client);
        let r_prism = QuadRule::for_grid(&prism, 2).unwrap();
        let sp_prism = FunctionSpace::new(
            &prism,
            ef(Family::Lagrange, 4, Variant::Nodal(NodeFamily::Gll), None),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let (uc, ur, ui) = make_complex_and_parts(&sp_prism, 79);
        let ((fc, fr, fi), ran) = record_strategies(|| {
            with_strategy(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Policy,
                || {
                    with_strategy(
                        FunctionStrategyFamily::FunctionEvalComplex,
                        StrategyOverride::Policy,
                        || {
                            (
                                uc.evaluate(&r_prism, Op::Value).unwrap(),
                                ur.evaluate(&r_prism, Op::Value).unwrap(),
                                ui.evaluate(&r_prism, Op::Value).unwrap(),
                            )
                        },
                    )
                },
            )
        });
        if DeviceClass::for_client(client) == DeviceClass::Cpu && size_of::<F>() == 4 {
            assert!(
                ran.contains(&(
                    FunctionStrategyFamily::FunctionEval,
                    runs_as(client, Strategy::Direct)
                )) && ran.contains(&(FunctionStrategyFamily::FunctionEvalComplex, Strategy::Loops)),
                "G12 Prism p=4 CPU f32 must exercise shipped divergent policy (Direct vs Loops), got {ran:?}"
            );
        }
        let (hc, hr, hi) = (
            fc.to_host_cell_major(0).unwrap(),
            fr.to_host_cell_major(0).unwrap(),
            fi.to_host_cell_major(0).unwrap(),
        );
        let joined: Vec<F> = hr.iter().zip(&hi).flat_map(|(&r, &i)| [r, i]).collect();
        if bitwise_device() {
            assert_eq!(
                bits(&hc),
                bits(&joined),
                "A11 default-policy Prism p=4 (G12)"
            );
        } else {
            let pts = r_prism.get(Cell3::Prism).unwrap().points();
            let tol = function_eval::function_tolerance(&sp_prism, 0, pts, Op::Value).unwrap();
            assert_close(
                "A11 default-policy Prism p=4 (G12)",
                &widen(&hc),
                &widen(&joined),
                tol,
            );
        }
    }
    run_real!(run);
}

/// M15.T2 (ADR-0089): `GridFunction::evaluate_facets` and `GridFunctionRef::evaluate_facets`
/// match the host `f64` reference across 2D blocked Lagrange, 3D tetrahedral `N1curl` (dense
/// transforms, real + complex bitwise on CPU), and oriented 3D surfaces (`RT` with flipped cells),
/// and reject facet rules missing a cell type with `CellNotInRule`.
#[test]
fn evaluate_facets_matches_host_reference_and_rejects_missing_cell() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let m2 = build_with_entities::<F, D2, D2>(
            square_box(Cell2::Triangle, 2, 2).perturbed(0.03),
            client,
        );
        let frule2 =
            FacetQuadRule::new(client, &[Cell2::Triangle], 2, QuadratureType::Default).unwrap();
        let sp2 = FunctionSpace::new(
            &m2,
            ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
            Continuity::Continuous,
            &[2],
        )
        .unwrap();
        let u2 = make_gf::<_, F>(&sp2, 11);
        let pts2 = frule2.get(Cell2::Triangle).unwrap().points().points();
        for op in [Op::Value, Op::Grad] {
            let fields = u2.evaluate_facets(&frule2, op).unwrap();
            assert_eq!(
                fields.num_points(0),
                frule2.get(Cell2::Triangle).unwrap().points().len()
            );
            let got = widen(&fields.to_host_cell_major(0).unwrap());
            let want = function_eval::reference_evaluate(&u2, 0, pts2, op).unwrap();
            let tol = function_eval::function_tolerance(&sp2, 0, pts2, op).unwrap();
            assert_close(&format!("facets 2D {op:?}"), &got, &want, tol);
        }

        let gsp = FunctionSpace::geometry(&m2).unwrap();
        let gview = GridFunctionRef::geometry(&gsp).unwrap();
        let ggot = widen(
            &gview
                .evaluate_facets(&frule2, Op::Value)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap(),
        );
        let gwant = function_eval::reference_evaluate_coefficients(
            &gsp,
            gview.coefficients(),
            1,
            0,
            pts2,
            Op::Value,
        )
        .unwrap();
        assert_close(
            "facets geom view",
            &ggot,
            &gwant,
            reference::tolerance::<F>(1.0),
        );

        // 3D tetrahedral N1curl p = 2 (dense transforms + complex bitwise on CPU).
        let tet = build_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 1, 1), client);
        let frule3 =
            FacetQuadRule::new(client, &[Cell3::Tetrahedron], 2, QuadratureType::Default).unwrap();
        let sp3 = FunctionSpace::new(
            &tet,
            ef(Family::N1curl, 2, Variant::Legendre, None),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let (uc, ur, ui) = make_complex_and_parts(&sp3, 21);
        let pts3 = frule3.get(Cell3::Tetrahedron).unwrap().points().points();
        let bw = bitwise_device();
        for op in [Op::Value, Op::Curl] {
            let fr = ur
                .evaluate_facets(&frule3, op)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            let fi = ui
                .evaluate_facets(&frule3, op)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            let fc = uc
                .evaluate_facets(&frule3, op)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            let want = function_eval::reference_evaluate(&ur, 0, pts3, op).unwrap();
            let tol = function_eval::function_tolerance(&sp3, 0, pts3, op).unwrap();
            assert_close(
                &format!("facets tet N1curl {op:?}"),
                &widen(&fr),
                &want,
                tol,
            );
            let joined: Vec<F> = fr.iter().zip(&fi).flat_map(|(&r, &i)| [r, i]).collect();
            if bw {
                assert_eq!(bits(&fc), bits(&joined), "facets tet complex {op:?}");
            } else {
                assert_close(
                    &format!("facets tet complex {op:?}"),
                    &widen(&fc),
                    &widen(&joined),
                    tol,
                );
            }
        }

        // 3D oriented surface RT p = 2 (flipped cells exercising signed det_s J).
        let mut surf =
            build_with_entities::<F, D2, D3>(sphere(0, 2).with_flipped_cells(7, 0.5), client);
        surf.orient(OrientationRule::Outward).unwrap();
        let sp_rt = FunctionSpace::new(
            &surf,
            ef(Family::RaviartThomas, 2, Variant::Legendre, None),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let u_rt = make_gf::<_, F>(&sp_rt, 37);
        for op in [Op::Value, Op::Div] {
            let got = widen(
                &u_rt
                    .evaluate_facets(&frule2, op)
                    .unwrap()
                    .to_host_cell_major(0)
                    .unwrap(),
            );
            let want = function_eval::reference_evaluate(&u_rt, 0, pts2, op).unwrap();
            let tol = function_eval::function_tolerance(&sp_rt, 0, pts2, op).unwrap();
            assert_close(&format!("facets surface RT {op:?}"), &got, &want, tol);
        }

        let quad_frule = FacetQuadRule::<F, D2>::new(
            client,
            &[Cell2::Quadrilateral],
            1,
            QuadratureType::Default,
        )
        .unwrap();
        assert!(matches!(
            u2.evaluate_facets(&quad_frule, Op::Value),
            Err(GridError::CellNotInRule(_))
        ));
    }
    run_real!(run);
}
