//! `PointSet`, `QuadRule` and `FacetQuadRule` (M3 T11): reference volumes, mixed meshes, errors,
//! the tabulation cache and layouts, and agreement of the facet rules with tetraloma-refcell.

use tetraloma::DeviceGrid;
use tetraloma_device::Client;
use tetraloma_device::{DeviceScalar, Real};
use tetraloma_dims::{Cell1, Cell2, Cell3, CellType, D1, D2, D3, TopoDim};
use tetraloma_element::{Element, ElementError, ElementKey, Family, Variant};
use tetraloma_geometry::{
    CoordinateElement, FacetQuadRule, NodeFamily, PointSet, QuadRule, QuadratureType, detj_block,
    facet_normals_block, jacobians_block, physical_points_block,
};
use tetraloma_refcell::{
    LagrangeElement, facet_points_to_cell, gauss_rule, quadrature_rule, reference_facet_normals,
    sub_entity_types,
};
use tetraloma_testing::{TOL_F32, TOL_F64, supports, test_client};
use tetraloma_topology::GridError;

/// The relative tolerance of `F`.
fn tol<F: Real>() -> f64 {
    if size_of::<F>() == 4 {
        TOL_F32
    } else {
        TOL_F64
    }
}

/// Runs `check::<f32>` and, where the device supports it, `check::<f64>`.
macro_rules! both_precisions {
    ($check:ident) => {{
        let client = test_client();
        $check::<f32>(&client);
        if supports::<f64>(&client) {
            $check::<f64>(&client);
        }
    }};
}

/// The volume of a reference cell.
fn reference_volume(cell: CellType) -> f64 {
    match cell {
        CellType::Point => 1.0,
        CellType::Interval | CellType::Quadrilateral | CellType::Hexahedron => 1.0,
        CellType::Triangle | CellType::Prism => 0.5,
        CellType::Tetrahedron => 1.0 / 6.0,
        CellType::Pyramid => 1.0 / 3.0,
    }
}

const CELLS1: [Cell1; 1] = [Cell1::Interval];
const CELLS2: [Cell2; 2] = [Cell2::Triangle, Cell2::Quadrilateral];
const CELLS3: [Cell3; 4] = [
    Cell3::Tetrahedron,
    Cell3::Hexahedron,
    Cell3::Prism,
    Cell3::Pyramid,
];

fn volumes_of<F: Real, TD: TopoDim>(client: &Client, cells: &[TD::Cell]) {
    for degree in 0..=8 {
        let rule = QuadRule::<F, TD>::gauss(client, cells, degree).unwrap();
        for &cell in cells {
            let ps = rule.get(cell).unwrap();
            assert_eq!(ps.cell(), cell);
            assert_eq!(ps.points().len(), ps.len() * TD::N);
            assert!(!ps.is_empty());
            let sum: f64 = ps.weights().iter().sum();
            let volume = reference_volume(cell.into());
            assert!(
                (sum - volume).abs() < 1e-14,
                "{cell:?}, degree {degree}: weights sum to {sum}, not {volume}"
            );
        }
    }
}

fn volumes<F: Real>(client: &Client) {
    volumes_of::<F, D1>(client, &CELLS1);
    volumes_of::<F, D2>(client, &CELLS2);
    volumes_of::<F, D3>(client, &CELLS3);
}

#[test]
fn weights_sum_to_the_reference_volume() {
    both_precisions!(volumes);
}

#[test]
fn repeated_cells_get_one_point_set_in_order_of_first_appearance() {
    let client = test_client();
    let cells = [Cell3::Prism, Cell3::Hexahedron, Cell3::Prism];
    let rule = QuadRule::<f32, D3>::gauss(&client, &cells, 2).unwrap();
    assert_eq!(rule.get(Cell3::Prism).unwrap().cell(), Cell3::Prism);
    assert_eq!(
        rule.get(Cell3::Hexahedron).unwrap().cell(),
        Cell3::Hexahedron
    );
    let facet = FacetQuadRule::<f32, D3>::gauss(&client, &cells, 2).unwrap();
    assert_eq!(facet.get(Cell3::Prism).unwrap().facet_offsets().len(), 6);
}

#[test]
fn one_rule_serves_a_mixed_mesh() {
    let client = test_client();
    let mesh = tetraloma_testing::mixed_box(2, 1)
        .build::<f32, D3, D3>(&client)
        .unwrap();
    let rule = QuadRule::for_grid(&mesh, 3).unwrap();
    let facet_rule = FacetQuadRule::for_grid(&mesh, 3).unwrap();
    assert!(mesh.cell_blocks().len() > 1);
    for block in mesh.cell_blocks() {
        let ps = rule.get(block.cell).unwrap();
        assert_eq!(ps.cell(), block.cell);
        assert_eq!(ps.client().name(), client.name());
        assert_eq!(
            facet_rule.get(block.cell).unwrap().points().cell(),
            block.cell
        );
    }
}

#[test]
fn a_missing_cell_type_is_cell_not_in_rule() {
    let client = test_client();
    let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Hexahedron], 2).unwrap();
    assert!(matches!(
        rule.get(Cell3::Tetrahedron),
        Err(GridError::CellNotInRule("Tetrahedron"))
    ));
    let facet = FacetQuadRule::<f32, D3>::gauss(&client, &[Cell3::Hexahedron], 2).unwrap();
    assert!(matches!(
        facet.get(Cell3::Tetrahedron),
        Err(GridError::CellNotInRule("Tetrahedron"))
    ));
}

#[test]
fn a_gll_pyramid_is_an_unsupported_node_family() {
    let client = test_client();
    let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Pyramid], 2).unwrap();
    let ps = rule.get(Cell3::Pyramid).unwrap();
    let e = CoordinateElement::<D3> {
        cell: Cell3::Pyramid,
        degree: 2,
        family: NodeFamily::Gll,
    };
    assert!(matches!(
        ps.tabulate(&e),
        Err(GridError::UnsupportedNodeFamily {
            cell: "Pyramid",
            family: "Gll"
        })
    ));
    assert!(matches!(
        ps.tabulate_derivatives(&e),
        Err(GridError::UnsupportedNodeFamily {
            cell: "Pyramid",
            family: "Gll"
        })
    ));
}

#[test]
fn degree_zero_is_an_unsupported_degree() {
    let client = test_client();
    let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Prism], 2).unwrap();
    let e = CoordinateElement::<D3> {
        cell: Cell3::Prism,
        degree: 0,
        family: NodeFamily::Equispaced,
    };
    assert!(matches!(
        rule.get(Cell3::Prism).unwrap().tabulate(&e),
        Err(GridError::UnsupportedDegree {
            cell: "Prism",
            degree: 0
        })
    ));
}

/// The coordinate elements of `cells` checked against tetraloma-refcell.
fn elements<TD: TopoDim>(cells: &[TD::Cell]) -> Vec<CoordinateElement<TD>> {
    let mut out = Vec::new();
    for &cell in cells {
        for degree in 1..=3 {
            out.push(CoordinateElement {
                cell,
                degree,
                family: NodeFamily::Equispaced,
            });
            let c: CellType = cell.into();
            if matches!(
                c,
                CellType::Interval
                    | CellType::Triangle
                    | CellType::Quadrilateral
                    | CellType::Tetrahedron
                    | CellType::Hexahedron
                    | CellType::Prism
            ) {
                out.push(CoordinateElement {
                    cell,
                    degree,
                    family: NodeFamily::Gll,
                });
            }
        }
    }
    out
}

/// `|a - b| <= tol * max(1, |b|)`.
fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

fn tabulations_of<F: Real + DeviceScalar, TD: TopoDim>(client: &Client, cells: &[TD::Cell]) {
    let rule = QuadRule::<F, TD>::gauss(client, cells, 4).unwrap();
    let td = TD::N;
    for e in elements::<TD>(cells) {
        let ps = rule.get(e.cell).unwrap();
        let reference = LagrangeElement::new(e.cell.into(), e.degree, e.family)
            .unwrap()
            .tabulate(ps.points(), 1)
            .unwrap();
        let (nq, nk) = (ps.len(), reference.num_basis);

        let values: Vec<f64> = ps
            .tabulate(&e)
            .unwrap()
            .to_host()
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        assert_eq!(values.len(), nq * nk);
        for q in 0..nq {
            for k in 0..nk {
                let (got, want) = (values[q * nk + k], reference.get(0, q, k));
                assert!(
                    close(got, want, tol::<F>()),
                    "{e:?} phi[{q}][{k}]: {got} vs {want}"
                );
            }
        }

        let derivatives: Vec<f64> = ps
            .tabulate_derivatives(&e)
            .unwrap()
            .to_host()
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        assert_eq!(derivatives.len(), nq * nk * td);
        for q in 0..nq {
            for k in 0..nk {
                for d in 0..td {
                    let got = derivatives[(q * nk + k) * td + d];
                    let want = reference.get(1 + d, q, k);
                    assert!(
                        close(got, want, tol::<F>()),
                        "{e:?} dphi[{q}][{k}][{d}]: {got} vs {want}"
                    );
                }
            }
        }

        // The cache: overwrite the shared allocation, then read it back through a new call.
        let seven = F::narrow(7.0);
        let mut a = ps.tabulate(&e).unwrap();
        tetraloma_device::fill(&mut a, seven).unwrap();
        let again = ps.tabulate(&e).unwrap().to_host().unwrap();
        assert!(
            again.iter().all(|&x| x == seven),
            "{e:?}: values not cached"
        );
        let mut b = ps.tabulate_derivatives(&e).unwrap();
        tetraloma_device::fill(&mut b, seven).unwrap();
        let again = ps.tabulate_derivatives(&e).unwrap().to_host().unwrap();
        assert!(
            again.iter().all(|&x| x == seven),
            "{e:?}: derivatives not cached"
        );
    }
}

fn tabulations<F: Real + DeviceScalar>(client: &Client) {
    tabulations_of::<F, D1>(client, &CELLS1);
    tabulations_of::<F, D2>(client, &CELLS2);
    tabulations_of::<F, D3>(client, &CELLS3);
}

#[test]
fn tabulations_match_tetraloma_refcell_and_are_uploaded_once() {
    both_precisions!(tabulations);
}

fn facets_of<F: Real, TD: TopoDim>(client: &Client, cells: &[TD::Cell]) {
    let td = TD::N;
    for degree in 0..=5 {
        let rule = FacetQuadRule::<F, TD>::gauss(client, cells, degree).unwrap();
        for &cell in cells {
            let c: CellType = cell.into();
            let fps = rule.get(cell).unwrap();
            let ps = fps.points();
            assert_eq!(ps.cell(), cell);
            let facet_types = sub_entity_types(c, td - 1);
            let normals = reference_facet_normals(c);
            let offsets = fps.facet_offsets();
            assert_eq!(offsets.len(), facet_types.len() + 1);
            assert_eq!(offsets[0], 0);
            assert_eq!(offsets[facet_types.len()], ps.len());
            assert_eq!(ps.points().len(), ps.len() * td);
            for (f, &facet_type) in facet_types.iter().enumerate() {
                let facet_rule = gauss_rule(facet_type, degree);
                let (start, end) = (offsets[f], offsets[f + 1]);
                assert_eq!(end - start, facet_rule.weights.len(), "{c:?} facet {f}");
                assert_eq!(&ps.weights()[start..end], &facet_rule.weights[..]);
                assert_eq!(
                    &ps.points()[start * td..end * td],
                    &facet_points_to_cell(c, f, &facet_rule.points)[..],
                    "{c:?} facet {f}"
                );
                let volume: f64 = ps.weights()[start..end].iter().sum();
                assert!((volume - reference_volume(facet_type)).abs() < 1e-14);
                for q in start..end {
                    assert_eq!(fps.reference_normal(q), &normals[f * td..(f + 1) * td]);
                }
            }
        }
    }
}

fn facets<F: Real>(client: &Client) {
    facets_of::<F, D1>(client, &CELLS1);
    facets_of::<F, D2>(client, &CELLS2);
    facets_of::<F, D3>(client, &CELLS3);
}

#[test]
fn facet_points_and_normals_agree_with_tetraloma_refcell() {
    both_precisions!(facets);
}

#[test]
fn facet_point_sets_tabulate_like_any_point_set() {
    let client = test_client();
    let rule = FacetQuadRule::<f32, D3>::gauss(&client, &[Cell3::Pyramid], 2).unwrap();
    let ps = rule.get(Cell3::Pyramid).unwrap().points();
    let e = CoordinateElement::<D3> {
        cell: Cell3::Pyramid,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let phi = ps.tabulate(&e).unwrap().to_host().unwrap();
    assert_eq!(phi.len(), ps.len() * 5);
    for row in phi.chunks(5) {
        let sum: f32 = row.iter().sum();
        assert!((f64::from(sum) - 1.0).abs() < TOL_F32);
    }
}

fn check_element_tab<F: Real + DeviceScalar, TD: TopoDim>(
    ps: &PointSet<F, TD>,
    el: &Element,
    nderivs: u32,
    check_cache: bool,
) {
    let want = el.tabulate(ps.points(), nderivs).unwrap();
    let got: Vec<f64> = ps
        .tabulate_element(el, nderivs)
        .unwrap()
        .to_host()
        .unwrap()
        .into_iter()
        .map(Real::widen)
        .collect();
    assert_eq!(got.len(), want.values.len(), "{:?} nd={nderivs}", el.key());
    for (i, (&g, &w)) in got.iter().zip(&want.values).enumerate() {
        assert!(close(g, w, tol::<F>()), "{:?} [{i}]: {g} vs {w}", el.key());
    }
    if check_cache {
        let seven = F::narrow(7.0);
        let mut buf = ps.tabulate_element(el, nderivs).unwrap();
        tetraloma_device::fill(&mut buf, seven).unwrap();
        let again = ps.tabulate_element(el, nderivs).unwrap().to_host().unwrap();
        assert!(
            again.iter().all(|&x| x == seven),
            "{:?}: not cached",
            el.key()
        );
    }
}

#[derive(Default)]
struct FamilyCounts {
    lagrange: usize,
    n1curl: usize,
    raviart_thomas: usize,
}

fn tabulate_element_for<F: Real + DeviceScalar, TD: TopoDim>(
    client: &Client,
    cells: &[TD::Cell],
    counts: &mut FamilyCounts,
) {
    const FAMILIES: [Family; 3] = [Family::Lagrange, Family::N1curl, Family::RaviartThomas];
    const VARIANTS: [Variant; 3] = [
        Variant::Nodal(NodeFamily::Equispaced),
        Variant::Nodal(NodeFamily::Gll),
        Variant::Legendre,
    ];
    let rule = QuadRule::<F, TD>::gauss(client, cells, 3).unwrap();
    for &cell in cells {
        let c: CellType = cell.into();
        let pts = tetraloma_testing::facet_rule::interior_points(c);
        let custom = PointSet::<F, TD>::from_points(client, cell, pts, Vec::new()).unwrap();
        for family in FAMILIES {
            for variant in VARIANTS {
                for degree in 0..=6 {
                    let key = ElementKey {
                        family,
                        cell: c,
                        degree,
                        variant,
                    };
                    let Ok(el) = Element::get(key) else {
                        assert!(matches!(
                            Element::get(key),
                            Err(ElementError::Unsupported { .. })
                        ));
                        continue;
                    };
                    match family {
                        Family::Lagrange => counts.lagrange += 1,
                        Family::N1curl => counts.n1curl += 1,
                        Family::RaviartThomas => counts.raviart_thomas += 1,
                        other => unreachable!("unexpected element family {other:?}"),
                    }
                    for ps in [rule.get(cell).unwrap(), &custom] {
                        for nderivs in [0u32, 1] {
                            check_element_tab(ps, &el, nderivs, degree == 2);
                        }
                    }
                }
            }
        }
    }
}

fn tabulate_element_check<F: Real + DeviceScalar>(client: &Client) {
    let mut counts = FamilyCounts::default();
    tabulate_element_for::<F, D1>(client, &CELLS1, &mut counts);
    tabulate_element_for::<F, D2>(client, &CELLS2, &mut counts);
    tabulate_element_for::<F, D3>(client, &CELLS3, &mut counts);
    // All 140 M11 Lagrange elements (7 cells x 7 degrees for Equispaced and Legendre + 6 x 7 for
    // GLL) plus 24 N1curl and 24 RaviartThomas M12 elements (4 cells x 6 degrees each) for p <= 6
    // (ADR-0081).
    assert_eq!(
        counts.lagrange, 140,
        "expected 140 supported Lagrange elements for p <= 6, tested {}",
        counts.lagrange
    );
    assert_eq!(
        counts.n1curl, 24,
        "expected 24 supported N1curl elements for p <= 6, tested {}",
        counts.n1curl
    );
    assert_eq!(
        counts.raviart_thomas, 24,
        "expected 24 supported RaviartThomas elements for p <= 6, tested {}",
        counts.raviart_thomas
    );
}

#[test]
fn tabulate_element_matches_host_tabulation() {
    both_precisions!(tabulate_element_check);
}

fn check_quad_new<F: Real, TD: TopoDim>(
    client: &Client,
    cells: &[TD::Cell],
    degree: u32,
    kind: QuadratureType,
) {
    let rule = QuadRule::<F, TD>::new(client, cells, degree, kind).unwrap();
    for &cell in cells {
        let ps = rule.get(cell).unwrap();
        let want = quadrature_rule(cell.into(), degree, kind).unwrap();
        assert_eq!(
            (ps.cell(), ps.points(), ps.weights()),
            (cell, &want.points[..], &want.weights[..])
        );
        if kind == QuadratureType::Gauss {
            let g = QuadRule::<F, TD>::gauss(client, &[cell], degree).unwrap();
            let gps = g.get(cell).unwrap();
            let raw = gauss_rule(cell.into(), degree);
            assert_eq!(gps.points(), &raw.points[..]);
            assert_eq!(gps.weights(), &raw.weights[..]);
        }
    }
}

fn check_facet_new<F: Real, TD: TopoDim>(
    client: &Client,
    cells: &[TD::Cell],
    degree: u32,
    kind: QuadratureType,
) {
    let td = TD::N;
    let rule = FacetQuadRule::<F, TD>::new(client, cells, degree, kind).unwrap();
    for &cell in cells {
        let c: CellType = cell.into();
        let fps = rule.get(cell).unwrap();
        let (ps, offsets) = (fps.points(), fps.facet_offsets());
        let (ftypes, normals) = (sub_entity_types(c, td - 1), reference_facet_normals(c));
        assert_eq!(offsets.len(), ftypes.len() + 1);
        for (f, &ft) in ftypes.iter().enumerate() {
            let want = quadrature_rule(ft, degree, kind).unwrap();
            let (s, e) = (offsets[f], offsets[f + 1]);
            assert_eq!(&ps.weights()[s..e], &want.weights[..]);
            assert_eq!(
                &ps.points()[s * td..e * td],
                &facet_points_to_cell(c, f, &want.points)[..]
            );
            for q in s..e {
                assert_eq!(fps.reference_normal(q), &normals[f * td..(f + 1) * td]);
            }
        }
        if kind == QuadratureType::Gauss {
            let g = FacetQuadRule::<F, TD>::gauss(client, &[cell], degree).unwrap();
            let gps = g.get(cell).unwrap().points();
            let raw_pts: Vec<f64> = ftypes
                .iter()
                .enumerate()
                .flat_map(|(f, &ft)| facet_points_to_cell(c, f, &gauss_rule(ft, degree).points))
                .collect();
            let raw_w: Vec<f64> = ftypes
                .iter()
                .flat_map(|&ft| gauss_rule(ft, degree).weights)
                .collect();
            assert_eq!(gps.points(), &raw_pts[..]);
            assert_eq!(gps.weights(), &raw_w[..]);
        }
    }
}

fn new_rules_check<F: Real>(client: &Client) {
    for degree in [0, 3, 5, 31] {
        for kind in [QuadratureType::Default, QuadratureType::Gauss] {
            check_quad_new::<F, D1>(client, &CELLS1, degree, kind);
            check_quad_new::<F, D2>(client, &CELLS2, degree, kind);
            check_quad_new::<F, D3>(client, &CELLS3, degree, kind);
            check_facet_new::<F, D1>(client, &CELLS1, degree, kind);
            check_facet_new::<F, D2>(client, &CELLS2, degree, kind);
            check_facet_new::<F, D3>(client, &CELLS3, degree, kind);
        }
    }
    for degree in [1, 4, 10] {
        check_quad_new::<F, D2>(
            client,
            &[Cell2::Triangle],
            degree,
            QuadratureType::Symmetric,
        );
        check_quad_new::<F, D3>(
            client,
            &[Cell3::Tetrahedron],
            degree,
            QuadratureType::Symmetric,
        );
    }
    check_facet_new::<F, D1>(client, &CELLS1, 5, QuadratureType::Symmetric);
    check_facet_new::<F, D1>(client, &CELLS1, 79, QuadratureType::GaussLobatto);
    check_facet_new::<F, D3>(client, &[Cell3::Tetrahedron], 5, QuadratureType::Symmetric);
    for degree in [0, 3, 5] {
        check_quad_new::<F, D1>(client, &CELLS1, degree, QuadratureType::GaussLobatto);
        check_quad_new::<F, D2>(
            client,
            &[Cell2::Quadrilateral],
            degree,
            QuadratureType::GaussLobatto,
        );
        check_quad_new::<F, D3>(
            client,
            &[Cell3::Hexahedron],
            degree,
            QuadratureType::GaussLobatto,
        );
        check_facet_new::<F, D1>(client, &CELLS1, degree, QuadratureType::GaussLobatto);
        check_facet_new::<F, D2>(client, &CELLS2, degree, QuadratureType::GaussLobatto);
        check_facet_new::<F, D3>(
            client,
            &[Cell3::Hexahedron],
            degree,
            QuadratureType::GaussLobatto,
        );
    }
}

#[test]
fn quad_and_facet_rules_new_support_all_quadrature_types() {
    both_precisions!(new_rules_check);
}

#[test]
fn quad_and_facet_rules_new_reject_unsupported_type_and_degree() {
    use QuadratureType::{GaussLobatto, Symmetric};
    fn bad_type<T>(res: Result<T, GridError>, c: &str, k: &str) {
        assert!(matches!(
            res,
            Err(GridError::UnsupportedQuadratureType { cell, kind }) if cell == c && kind == k
        ));
    }
    fn bad_deg<T>(res: Result<T, GridError>, c: &str, d: u32) {
        assert!(matches!(
            res,
            Err(GridError::UnsupportedDegree { cell, degree }) if cell == c && degree == d
        ));
    }
    let client = test_client();
    bad_type(
        QuadRule::<f32, D2>::new(
            &client,
            &[Cell2::Triangle, Cell2::Quadrilateral],
            4,
            Symmetric,
        ),
        "Quadrilateral",
        "Symmetric",
    );
    bad_type(
        QuadRule::<f32, D3>::new(&client, &[Cell3::Prism], 3, GaussLobatto),
        "Prism",
        "GaussLobatto",
    );
    bad_deg(
        QuadRule::<f32, D2>::new(&client, &[Cell2::Triangle], 0, Symmetric),
        "Triangle",
        0,
    );
    bad_deg(
        QuadRule::<f32, D2>::new(&client, &[Cell2::Triangle], 31, Symmetric),
        "Triangle",
        31,
    );
    bad_deg(
        QuadRule::<f32, D1>::new(&client, &[Cell1::Interval], 80, GaussLobatto),
        "Interval",
        80,
    );
    bad_deg(
        QuadRule::<f32, D3>::gauss(&client, &[Cell3::Hexahedron], 61),
        "Hexahedron",
        61,
    );
    bad_type(
        FacetQuadRule::<f32, D2>::new(&client, &[Cell2::Triangle], 3, Symmetric),
        "Interval",
        "Symmetric",
    );
    bad_type(
        FacetQuadRule::<f32, D3>::new(&client, &[Cell3::Prism], 3, Symmetric),
        "Quadrilateral",
        "Symmetric",
    );
    bad_type(
        FacetQuadRule::<f32, D3>::new(&client, &[Cell3::Tetrahedron], 3, GaussLobatto),
        "Triangle",
        "GaussLobatto",
    );
    bad_deg(
        FacetQuadRule::<f32, D1>::new(&client, &[Cell1::Interval], 0, Symmetric),
        "Point",
        0,
    );
    bad_deg(
        FacetQuadRule::<f32, D3>::gauss(&client, &[Cell3::Hexahedron], 61),
        "Quadrilateral",
        61,
    );
    if !supports::<f64>(&client) {
        assert!(matches!(
            QuadRule::<f64, D2>::new(&client, &[Cell2::Triangle], 2, QuadratureType::Default),
            Err(GridError::UnsupportedPrecision { .. })
        ));
        assert!(matches!(
            FacetQuadRule::<f64, D2>::new(&client, &[Cell2::Triangle], 2, QuadratureType::Default),
            Err(GridError::UnsupportedPrecision { .. })
        ));
    }
}

fn close_slice<F: Real>(got: &[F], want: &[F], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            close(g.widen(), w.widen(), tol::<F>()),
            "{label}[{i}]: {} vs {}",
            g.widen(),
            w.widen()
        );
    }
}

fn check_sumfact_vs_loops<F: Real, TD: TopoDim + tetraloma_dims::Codim0<TD>>(
    mesh: &tetraloma::Mesh<F, TD, TD>,
    pts: &PointSet<F, TD>,
    fps: Option<&tetraloma_geometry::FacetPointSet<F, TD>>,
    label: &str,
) where
    <TD as tetraloma_dims::EmbeddedIn<TD>>::Jacobian<F>: AsRef<[TD::Array<F>]>,
{
    use tetraloma_geometry::testing::{
        Strategy, StrategyFamily, StrategyOverride, record_strategies, with_strategy,
    };

    let run = |s: Strategy| {
        let ov = StrategyOverride::Fixed(s);
        record_strategies(|| {
            with_strategy(StrategyFamily::Points, ov, || {
                with_strategy(StrategyFamily::Jacobian, ov, || {
                    with_strategy(StrategyFamily::FacetNormals, ov, || {
                        let x = physical_points_block(mesh, 0, pts)
                            .unwrap()
                            .to_host_cell_major()
                            .unwrap();
                        let j = jacobians_block(mesh, 0, pts)
                            .unwrap()
                            .to_host_cell_major()
                            .unwrap();
                        let d = detj_block(mesh, 0, pts)
                            .unwrap()
                            .to_host_cell_major()
                            .unwrap();
                        let n = fps.map(|f| {
                            facet_normals_block(mesh, 0, f)
                                .unwrap()
                                .to_host_cell_major()
                                .unwrap()
                        });
                        (x, j, d, n)
                    })
                })
            })
        })
    };

    let ((sx, sj, sd, sn), used) = run(Strategy::SumFactorised);
    let factors: Vec<_> = used
        .into_iter()
        .filter(|&(f, _)| f != StrategyFamily::EVector)
        .collect();
    assert!(
        !factors.is_empty() && factors.iter().all(|&(_, s)| s == Strategy::SumFactorised),
        "{label}: expected SumFactorised, got {factors:?}"
    );
    let ((lx, lj, ld, ln), _) = run(Strategy::Loops);
    assert_eq!(sx.len(), lx.len(), "{label} x len");
    for (i, (a, b)) in sx.iter().zip(&lx).enumerate() {
        close_slice(a.as_ref(), b.as_ref(), &format!("{label} x[{i}]"));
    }
    assert_eq!(sj.len(), lj.len(), "{label} J len");
    for (i, (a, b)) in sj.iter().zip(&lj).enumerate() {
        for (c, (ca, cb)) in a.as_ref().iter().zip(b.as_ref()).enumerate() {
            close_slice(ca.as_ref(), cb.as_ref(), &format!("{label} J[{i}][{c}]"));
        }
    }
    close_slice(&sd, &ld, &format!("{label} detJ"));
    if let (Some(sn), Some(ln)) = (sn, ln) {
        assert_eq!(sn.len(), ln.len(), "{label} n len");
        for (i, (a, b)) in sn.iter().zip(&ln).enumerate() {
            close_slice(a.as_ref(), b.as_ref(), &format!("{label} n[{i}]"));
        }
    }
}

fn sumfact_new_rules<F: Real>(client: &Client) {
    let qm = tetraloma_testing::square_box(Cell2::Quadrilateral, 2, 3)
        .with_node_family(NodeFamily::Gll)
        .perturbed(0.05)
        .build::<F, D2, D2>(client)
        .unwrap();
    let qr = QuadRule::<F, D2>::new(
        client,
        &[Cell2::Quadrilateral],
        5,
        QuadratureType::GaussLobatto,
    )
    .unwrap();
    check_sumfact_vs_loops(
        &qm,
        qr.get(Cell2::Quadrilateral).unwrap(),
        None,
        "quad cell GLL",
    );
    let qfr = FacetQuadRule::<F, D2>::new(
        client,
        &[Cell2::Quadrilateral],
        5,
        QuadratureType::GaussLobatto,
    )
    .unwrap();
    let qfps = qfr.get(Cell2::Quadrilateral).unwrap();
    check_sumfact_vs_loops(&qm, qfps.points(), Some(qfps), "quad facet GLL");

    for (cell, kind, name) in [
        (Cell3::Hexahedron, QuadratureType::GaussLobatto, "hex GLL"),
        (Cell3::Prism, QuadratureType::Default, "prism Default"),
    ] {
        let m = tetraloma_testing::cube_box(cell, 1, 3)
            .with_node_family(NodeFamily::Gll)
            .perturbed(0.05)
            .build::<F, D3, D3>(client)
            .unwrap();
        let r = QuadRule::<F, D3>::new(client, &[cell], 5, kind).unwrap();
        check_sumfact_vs_loops(&m, r.get(cell).unwrap(), None, &format!("{name} cell"));
        let fr = FacetQuadRule::<F, D3>::new(client, &[cell], 5, kind).unwrap();
        let fps = fr.get(cell).unwrap();
        check_sumfact_vs_loops(&m, fps.points(), Some(fps), &format!("{name} facet"));
    }
}

#[test]
fn sumfact_matches_loops_for_gauss_lobatto_and_default_rules() {
    both_precisions!(sumfact_new_rules);
}

fn degree_above_tensor_element_cap<F: Real>(client: &Client) {
    use tetraloma_geometry::testing::{
        Strategy, StrategyFamily, StrategyOverride, record_strategies, with_strategy,
    };
    use tetraloma_geometry::{OrientationRule, PullBackOptions, measure_block, pull_back_block};

    let t = tol::<F>();
    // Construct the GLL unit square directly (without passing through an equispaced degree-21
    // lattice, whose Lebesgue constant would lose ~8 digits in f64).
    let nodes_2d =
        tetraloma_refcell::lagrange_points(CellType::Quadrilateral, 21, NodeFamily::Gll).unwrap();
    let cells: Vec<u32> = (0..(nodes_2d.len() / 2) as u32).collect();
    let elem = CoordinateElement {
        cell: Cell2::Quadrilateral,
        degree: 21,
        family: NodeFamily::Gll,
    };
    let mesh = tetraloma::MeshBuilder::<F, D2, D2>::new(client)
        .nodes(&nodes_2d, None)
        .cell_block(elem, &cells, None)
        .build()
        .unwrap();
    let rule = QuadRule::<F, D2>::new(client, &[Cell2::Quadrilateral], 3, QuadratureType::Default)
        .unwrap();
    let pts = rule.get(Cell2::Quadrilateral).unwrap();

    // Default policy succeeds on both CPU (SumFactorised -> Loops) and GPU (Shared over Loops).
    let ((x, area), used) = record_strategies(|| {
        let x = physical_points_block(&mesh, 0, pts).unwrap();
        let area = measure_block(&mesh, 0, pts).unwrap();
        (x, area)
    });
    assert!((area - 1.0).abs() < t, "p=21 area={area}");
    assert!(
        used.iter().all(|&(_, s)| s != Strategy::SumFactorised),
        "p=21 must not run SumFactorised, got {used:?}"
    );

    // Explicitly requesting SumFactorised at p = 21 falls back to Loops for factors and pull-back.
    let ov = StrategyOverride::Fixed(Strategy::SumFactorised);
    let ((area_forced, pb), used_forced) = record_strategies(|| {
        with_strategy(StrategyFamily::Points, ov, || {
            with_strategy(StrategyFamily::Jacobian, ov, || {
                with_strategy(StrategyFamily::PullBack, ov, || {
                    let _ = physical_points_block(&mesh, 0, pts).unwrap();
                    let area = measure_block(&mesh, 0, pts).unwrap();
                    let pb = pull_back_block(&mesh, 0, &x, &PullBackOptions::default()).unwrap();
                    (area, pb)
                })
            })
        })
    });
    assert!(
        (area_forced - 1.0).abs() < t,
        "p=21 forced area={area_forced}"
    );
    let xi = pb.0.to_host_cell_major().unwrap();
    assert_eq!(xi.len(), pts.len());
    for (q, got) in xi.iter().enumerate() {
        for (d, &val) in got.iter().enumerate() {
            assert!(
                close(val.widen(), pts.points()[2 * q + d], t),
                "p=21 pull_back[{q}][{d}]: {} vs {}",
                val.widen(),
                pts.points()[2 * q + d]
            );
        }
    }
    let factor_used: Vec<_> = used_forced
        .into_iter()
        .filter(|&(f, _)| f != StrategyFamily::EVector)
        .collect();
    assert!(
        !factor_used.is_empty() && factor_used.iter().all(|&(_, s)| s == Strategy::Loops),
        "forced SumFactorised at p=21 must fall back to Loops, got {factor_used:?}"
    );

    // Surface mesh of geometry degree 21: initial normal is +z, so Towards(0.5, 0.5, -1) requires
    // orient (integrating at Gauss degree 3p = 63 > 60) to flip the cell to n_z = -1.
    let nodes_3d: Vec<f64> = nodes_2d
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], 0.0])
        .collect();
    let mut surf = tetraloma::MeshBuilder::<F, D2, D3>::new(client)
        .nodes(&nodes_3d, None)
        .cell_block(elem, &cells, None)
        .build()
        .unwrap();
    surf.orient(OrientationRule::Towards([0.5, 0.5, -1.0]))
        .unwrap();
    let n = surf.normals(&rule).unwrap().blocks[0]
        .to_host_cell_major()
        .unwrap();
    assert!(!n.is_empty());
    assert!(n.iter().all(|v| (v[2].widen() + 1.0).abs() < t));

    // Curve mesh in 2D of geometry degree 40 (GLL nodes): orient integrates at Gauss degree
    // 3p = 120 (m = 61 > 60 points per direction). Initial normal of [0, 1] × {0} is (0, -1),
    // so Towards(0.5, 1.0) must flip it to (0, +1).
    let curve_elem = CoordinateElement::<D1> {
        cell: Cell1::Interval,
        degree: 40,
        family: NodeFamily::Gll,
    };
    let nodes_1d =
        tetraloma_refcell::lagrange_points(CellType::Interval, 40, NodeFamily::Gll).unwrap();
    let curve_nodes: Vec<f64> = nodes_1d.iter().flat_map(|&x| [x, 0.0]).collect();
    let curve_cells: Vec<u32> = (0..nodes_1d.len() as u32).collect();
    let mut curve = tetraloma::MeshBuilder::<F, D1, D2>::new(client)
        .nodes(&curve_nodes, None)
        .cell_block(curve_elem, &curve_cells, None)
        .build()
        .unwrap();
    curve
        .orient(OrientationRule::Towards([0.5, 1.0, 0.0]))
        .unwrap();
    let curve_rule = QuadRule::<F, D1>::gauss(client, &[Cell1::Interval], 2).unwrap();
    let cn = curve.normals(&curve_rule).unwrap().blocks[0]
        .to_host_cell_major()
        .unwrap();
    assert!(!cn.is_empty());
    assert!(
        cn.iter()
            .all(|v| v[0].widen().abs() < t && (v[1].widen() - 1.0).abs() < t)
    );
}

#[test]
fn degree_above_tensor_element_cap_falls_back_to_loops_and_orients() {
    both_precisions!(degree_above_tensor_element_cap);
}

fn custom_point_set_and_cell_points<F: Real + DeviceScalar>(client: &Client) {
    use tetraloma::prelude::CellPoints;
    use tetraloma_device::DeviceBuffer;
    use tetraloma_geometry::{measure_block, pseudo_inverse_block};

    let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 2)
        .perturbed(0.05)
        .build::<F, D2, D2>(client)
        .unwrap();
    let rule =
        QuadRule::<F, D2>::new(client, &[Cell2::Triangle], 3, QuadratureType::Default).unwrap();
    let built_in = rule.get(Cell2::Triangle).unwrap();

    // Weightless custom point set: geometric factors match the built-in rule, measure_block fails.
    let weightless = PointSet::<F, D2>::from_points(
        client,
        Cell2::Triangle,
        built_in.points().to_vec(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(weightless.len(), built_in.len());
    assert!(weightless.weights().is_empty());

    let x_got = physical_points_block(&mesh, 0, &weightless)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    let x_want = physical_points_block(&mesh, 0, built_in)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    assert_eq!(x_got.len(), x_want.len());
    for (i, (a, b)) in x_got.iter().zip(&x_want).enumerate() {
        close_slice(a.as_ref(), b.as_ref(), &format!("custom x[{i}]"));
    }

    let j_got = jacobians_block(&mesh, 0, &weightless)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    let j_want = jacobians_block(&mesh, 0, built_in)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    assert_eq!(j_got.len(), j_want.len());
    for (i, (a, b)) in j_got.iter().zip(&j_want).enumerate() {
        for (c, (ca, cb)) in a.iter().zip(b).enumerate() {
            close_slice(ca.as_ref(), cb.as_ref(), &format!("custom J[{i}][{c}]"));
        }
    }

    let d_got = detj_block(&mesh, 0, &weightless)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    let d_want = detj_block(&mesh, 0, built_in)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    close_slice(&d_got, &d_want, "custom detJ");

    let k_got = pseudo_inverse_block(&mesh, 0, &weightless)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    let k_want = pseudo_inverse_block(&mesh, 0, built_in)
        .unwrap()
        .to_host_cell_major()
        .unwrap();
    assert_eq!(k_got.len(), k_want.len());
    for (i, (a, b)) in k_got.iter().zip(&k_want).enumerate() {
        for (c, (ca, cb)) in a.iter().zip(b).enumerate() {
            close_slice(ca.as_ref(), cb.as_ref(), &format!("custom K[{i}][{c}]"));
        }
    }

    assert!(matches!(
        measure_block(&mesh, 0, &weightless),
        Err(GridError::LengthMismatch { expected, found: 0 }) if expected == weightless.len()
    ));

    // Empty weightless point set has zero measure.
    let empty =
        PointSet::<F, D2>::from_points(client, Cell2::Triangle, Vec::new(), Vec::new()).unwrap();
    assert_eq!(measure_block(&mesh, 0, &empty).unwrap(), 0.0);

    // Weighted custom point set reproduces the built-in measure.
    let weighted = PointSet::<F, D2>::from_points(
        client,
        Cell2::Triangle,
        built_in.points().to_vec(),
        built_in.weights().to_vec(),
    )
    .unwrap();
    let m_got = measure_block(&mesh, 0, &weighted).unwrap();
    let m_want = measure_block(&mesh, 0, built_in).unwrap();
    assert!(close(m_got, m_want, tol::<F>()), "{m_got} vs {m_want}");

    // CellPoints via the facade prelude re-export in the active precision.
    let cells = DeviceBuffer::from_host(client, &[0u32, 2]).unwrap();
    let pts: Vec<F> = [0.25, 0.25, 0.5, 0.25].into_iter().map(F::narrow).collect();
    let pts_buf = DeviceBuffer::from_host(client, &pts).unwrap();
    let cp = CellPoints::<F, D2>::new(client, 0, cells, pts_buf).unwrap();
    assert_eq!((cp.block(), cp.len(), cp.is_empty()), (0, 2, false));
    assert_eq!(cp.cells().to_host().unwrap(), vec![0, 2]);
    close_slice(&cp.points().to_host().unwrap(), &pts, "CellPoints points");
}

#[test]
fn custom_point_sets_support_factors_guard_measure_and_cell_points_work() {
    both_precisions!(custom_point_set_and_cell_points);
}
