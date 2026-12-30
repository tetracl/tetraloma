//! M25 acceptance (docs/plans/M25.md, A1–A5; ADR-0092): geometry, orientation, submeshes and
//! distributed I/O on the native CPU backend, without a CubeCL launch.
//!
//! Every test opens `Client::cpu()` whatever `TETRALOMA_TEST_DEVICE` says and does its native work
//! inside [`on_native`]. The reference is computed on the host; a run that selects a GPU also
//! compares with that GPU, outside that scope. Degrees 5–8, and every degree of the high-order
//! `sumfact` sweep, run in release builds only.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;

use crate::common;

use common::*;
use tetraloma::prelude::*;
use tetraloma::{
    DeviceBuffer, FacetQuadRule, QuadChunk, QuadratureType, detj_block, facet_normals_block, gmsh,
    jacobians_block, measure_block, normals_block, physical_points_block, pseudo_inverse_block,
    pull_back_block,
};
use tetraloma_device::testing::{
    record_backend_launches, record_plans, with_cpu_block_bytes, with_properties, with_quad_tile,
    with_vector_size,
};
use tetraloma_device::{KernelKind, VECTOR_PAD, VectorSizeOverride, simd_test};
use tetraloma_geometry::testing::record_strategies;
use tetraloma_geometry::{cell_points_factors, equispaced_nodes, gather_cell_a_to_points};
use tetraloma_refcell::lagrange_points;
use tetraloma_testing::reference::{self, field_f64};
use tetraloma_testing::{
    HostBlock, HostMesh, cube_box, interval_box, io_parallel, native_m25_mpi, run_thread_ranks,
    square_box, supports,
};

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

/// The GPU the native results are also compared with: the one the run selects, if it has `F`.
fn gpu<F: Real>() -> Option<Client> {
    tetraloma_testing::selected_gpu().filter(supports::<F>)
}

const LOOPS: StrategyOverride = StrategyOverride::Fixed(Strategy::Loops);
const SUMFACT: StrategyOverride = StrategyOverride::Fixed(Strategy::SumFactorised);

/// Runs `f` with every family under `s` and checks what ran: `Loops` and `SumFactorised` are the
/// only native strategies, `Loops` runs alone when forced, and a forced `SumFactorised` runs for
/// each of `families` if `tensor`.
fn strategies<R>(
    s: StrategyOverride,
    families: &[StrategyFamily],
    tensor: bool,
    what: &str,
    f: impl FnOnce() -> R,
) -> R {
    let (result, ran) = record_strategies(|| with_every_family(s, f));
    for &(family, got) in &ran {
        let sumfact = got == Strategy::SumFactorised && s != LOOPS;
        assert!(
            got == Strategy::Loops || sumfact,
            "{what}: {family:?} ran {got:?} under {s:?}"
        );
    }
    for &family in families {
        assert!(
            ran.iter().any(|r| r.0 == family),
            "{what}: {family:?} recorded no strategy: {ran:?}"
        );
        assert!(
            s != SUMFACT || !tensor || ran.contains(&(family, Strategy::SumFactorised)),
            "{what}: {family:?} did not run SumFactorised: {ran:?}"
        );
    }
    result
}

/// One quantity of one block, `[cell][point][component]`.
type Values = Vec<(String, Vec<f64>)>;

/// The host reference of [`Values`]: values and tolerance scales, in the same order.
type Wanted = Vec<(Vec<f64>, f64)>;

fn assert_values<F: Real>(got: &Values, want: &Wanted, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: quantities");
    for ((name, got), (want, scale)) in got.iter().zip(want) {
        assert_scaled::<F>(got, want, *scale, &format!("{name} of {what}"));
    }
}

/// `compute` on the native mesh of `h`, under the policy, `Loops` and `SumFactorised`, and on the
/// mesh of the GPU, if any, against the host reference `want` and against each other.
fn check_parity<F, TD, GD>(
    what: &str,
    h: &HostMesh,
    families: &[StrategyFamily],
    want: impl Fn(&Mesh<F, TD, GD>) -> Wanted,
    compute: impl Fn(&Mesh<F, TD, GD>) -> Values,
) where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let mesh = on_native(what, || build::<F, TD, GD>(h, &native()));
    let want = want(&mesh);
    let tensor = has_tensor_cell(h.blocks.iter().map(|b| b.cell));
    let mut loops = None;
    for s in [StrategyOverride::Policy, LOOPS, SUMFACT] {
        let at = format!("{what}, native, {s:?}");
        // A fresh E-vector cache, so that every strategy builds its own.
        let mesh = mesh.try_clone().expect("try_clone");
        let got = strategies(s, families, tensor, &at, || {
            on_native(&at, || compute(&mesh))
        });
        assert_values::<F>(&got, &want, &at);
        if s == LOOPS {
            loops = Some(got);
        }
    }
    let Some(gpu) = gpu::<F>() else { return };
    let mesh = build::<F, TD, GD>(h, &gpu);
    let other = with_every_family(LOOPS, || compute(&mesh));
    for (((name, got), (_, other)), (_, scale)) in loops.unwrap().iter().zip(&other).zip(&want) {
        let at = format!("{name} of {what}, native against the GPU");
        assert_scaled::<F>(got, other, *scale, &at);
    }
}

// ---------------------------------------------------------------------------------------------
// A1: E-vectors, factors, sumfact, equispaced nodes and the measure.

/// The rule degree of `h`: two above its highest geometry degree.
fn rule_degree(h: &HostMesh) -> u32 {
    2 + h.blocks.iter().map(|b| b.degree).max().unwrap_or(1)
}

/// The E-vector of block `b` as `[cell][node][component]`, from its chunks of rows
/// `[node][component][cell]`, each row padded.
fn evector_values<G: DeviceGrid>(mesh: &G, b: usize) -> Vec<G::F> {
    let rows = mesh.geometry_block(b).nodes_per_cell() * <G::GD as Dim>::N;
    let mut out = Vec::new();
    for chunk in mesh.evector(b).expect("E-vector").chunks() {
        let data = chunk.data.to_host().expect("E-vector data");
        let stride = chunk.num_cells.next_multiple_of(VECTOR_PAD);
        for c in 0..chunk.num_cells {
            out.extend((0..rows).map(|r| data[r * stride + c]));
        }
    }
    out
}

/// The E-vector is a copy: every entry is the node its dofmap names, bitwise.
fn check_evector<F, TD, GD>(what: &str, h: &HostMesh)
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let mesh = on_native(what, || build::<F, TD, GD>(h, &native()));
    let nodes = mesh.nodes().to_host().expect("nodes");
    for b in 0..mesh.cell_blocks().len() {
        let got = on_native(what, || evector_values(&mesh, b));
        let dofmap = mesh.geometry_block(b).dofmap.data.to_host().unwrap();
        let want: Vec<F> = dofmap
            .iter()
            .flat_map(|&n| nodes[n as usize * GD::N..][..GD::N].to_vec())
            .collect();
        assert_bits(&got, &want, &format!("E-vector of {what}, block {b}"));
    }
}

/// The tolerance scale of X at `points` of a cell of `block`.
fn value_scale(block: &HostBlock, points: &[f64]) -> f64 {
    let values = Amplification::Values;
    reference::tolerance_scale(block.cell, block.degree, block.family, points, values)
}

/// `equispaced_nodes` of `mesh`: on GLL blocks X at the equispaced lattice (f64 reference), and
/// the unchanged nodes where every block is equispaced.
fn check_equispaced<F, TD, GD>(what: &str, h: &HostMesh)
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let mesh = on_native(what, || build::<F, TD, GD>(h, &native()));
    if h.blocks.iter().all(|b| b.family == NodeFamily::Equispaced) {
        let got = on_native(what, || equispaced_nodes(&mesh).expect("equispaced nodes"));
        let got = got.to_host();
        let nodes = mesh.nodes().to_host().expect("nodes");
        return assert_bits(
            &got.unwrap(),
            &nodes,
            &format!("equispaced nodes of {what}"),
        );
    }
    let values = |mesh: &Mesh<F, TD, GD>| -> Vec<Vec<f64>> {
        let nodes = equispaced_nodes(mesh).expect("equispaced nodes").to_host();
        let (nodes, origin) = (nodes.unwrap(), mesh.origin());
        (0..mesh.cell_blocks().len())
            .map(|b| {
                let dofmap = mesh.geometry_block(b).dofmap.data.to_host().unwrap();
                dofmap
                    .iter()
                    .flat_map(|&n| (0..GD::N).map(move |g| (n as usize * GD::N + g, g)))
                    .map(|(i, g)| nodes[i].widen() + origin.as_ref()[g])
                    .collect()
            })
            .collect()
    };
    let got = on_native(what, || values(&mesh));
    let other = gpu::<F>().map(|gpu| values(&build::<F, TD, GD>(h, &gpu)));
    for (b, block) in h.blocks.iter().enumerate() {
        let lattice = lagrange_points(block.cell, block.degree, NodeFamily::Equispaced).unwrap();
        let want = reference::points(&mesh, b, &lattice).expect("X");
        let scale = value_scale(block, &lattice);
        let at = format!("equispaced nodes of {what}, block {b}");
        assert_scaled::<F>(&got[b], &want, scale, &at);
        if let Some(other) = &other {
            assert_scaled::<F>(&got[b], &other[b], scale, &format!("{at}, against the GPU"));
        }
    }
}

/// `Mesh::measure` and the sum of `measure_block` against Σ w |det J| of the host.
fn check_measure<F, TD, GD>(what: &str, h: &HostMesh)
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let degree = rule_degree(h);
    let measures = |mesh: &Mesh<F, TD, GD>| {
        let rule = QuadRule::for_grid(mesh, degree).expect("rule");
        let blocks = mesh.cell_blocks().iter().enumerate().map(|(b, block)| {
            measure_block(mesh, b, rule.get(block.cell).unwrap()).expect("measure_block")
        });
        [blocks.sum::<f64>(), mesh.measure(degree).expect("measure")]
    };
    let mesh = on_native(what, || build::<F, TD, GD>(h, &native()));
    let got = on_native(what, || measures(&mesh));
    let rule = QuadRule::for_grid(&mesh, degree).expect("rule");
    let (mut want, mut scale) = (0.0, 1.0f64);
    for (b, block) in mesh.cell_blocks().iter().enumerate() {
        let pts = rule.get(block.cell).expect("point set");
        let detj = reference::detj(&mesh, b, pts.points()).expect("det J");
        want += detj
            .chunks_exact(pts.len())
            .flat_map(|d| d.iter().zip(pts.weights()).map(|(d, w)| d.abs() * w))
            .sum::<f64>();
        scale = scale.max(reference::jacobian_scale(&mesh, b, pts.points()).expect("scale"));
    }
    assert_scaled::<F>(&got, &[want; 2], scale, &format!("measure of {what}"));
    if let Some(gpu) = gpu::<F>() {
        let other = measures(&build::<F, TD, GD>(h, &gpu));
        assert_scaled::<F>(&got, &other, scale, &format!("measure of {what}, the GPU"));
    }
}

/// Every factor of A1 on the meshes of [`visit_high_order_meshes`].
struct FactorParity;

impl MeshVisitor for FactorParity {
    fn common<F, TD, GD>(&mut self, what: &str, h: &HostMesh)
    where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let degree = rule_degree(h);
        let want = |mesh: &Mesh<F, TD, GD>| {
            let rule = QuadRule::for_grid(mesh, degree).expect("rule");
            let mut out = Wanted::new();
            for (b, block) in mesh.cell_blocks().iter().enumerate() {
                let p = rule.get(block.cell).expect("point set").points();
                let element = &mesh.geometry_block(b).element;
                let (cell, values) = (element.cell.into(), Amplification::Values);
                let sx =
                    reference::tolerance_scale(cell, element.degree, element.family, p, values);
                let sj = reference::jacobian_scale(mesh, b, p).expect("J scale");
                let sk = reference::pinv_scale(mesh, b, p).expect("K scale");
                out.push((reference::points(mesh, b, p).expect("X"), sx));
                out.push((reference::jacobians(mesh, b, p).expect("J"), sj));
                out.push((reference::detj(mesh, b, p).expect("det J"), sj));
                out.push((reference::pseudo_inverses(mesh, b, p).expect("K"), sk));
            }
            out
        };
        let compute = |mesh: &Mesh<F, TD, GD>| {
            let rule = QuadRule::for_grid(mesh, degree).expect("rule");
            let mut out = Values::new();
            for (b, block) in mesh.cell_blocks().iter().enumerate() {
                let pts = rule.get(block.cell).expect("point set");
                let x = field_f64(&physical_points_block(mesh, b, pts).expect("X"));
                let j = field_f64(&jacobians_block(mesh, b, pts).expect("J"));
                let d = field_f64(&detj_block(mesh, b, pts).expect("det J"));
                let k = field_f64(&pseudo_inverse_block(mesh, b, pts).expect("K"));
                for (name, values) in [("X", x), ("J", j), ("det J", d), ("K", k)] {
                    out.push((format!("{name}, block {b}"), values.unwrap()));
                }
            }
            out
        };
        let families = [StrategyFamily::Points, StrategyFamily::Jacobian];
        check_parity::<F, TD, GD>(what, h, &families, want, compute);
        check_evector::<F, TD, GD>(what, h);
        check_equispaced::<F, TD, GD>(what, h);
        check_measure::<F, TD, GD>(what, h);
    }

    fn facets<F: Real, TD: TopoDim + Codim0<TD>>(&mut self, what: &str, h: &HostMesh) {
        let degree = rule_degree(h);
        // The default facet rule of a prism has symmetric points on its triangles.
        let prisms = h.blocks.iter().any(|b| b.cell == CellType::Prism);
        let kinds = [QuadratureType::Gauss, QuadratureType::Default];
        for kind in &kinds[..if prisms { 2 } else { 1 }] {
            let rule = |mesh: &Mesh<F, TD, TD>| {
                let cells: Vec<_> = mesh.cell_blocks().iter().map(|b| b.cell).collect();
                FacetQuadRule::<F, TD>::new(mesh.client(), &cells, degree, *kind)
                    .expect("facet rule")
            };
            let want = |mesh: &Mesh<F, TD, TD>| {
                let rule = rule(mesh);
                let block = |(b, block): (usize, &CellBlock<TD>)| {
                    let fps = rule.get(block.cell).expect("facet points");
                    (
                        reference::facet_normals(mesh, b, fps).expect("facet normals"),
                        reference::jacobian_scale(mesh, b, fps.points().points()).expect("scale"),
                    )
                };
                mesh.cell_blocks().iter().enumerate().map(block).collect()
            };
            let compute = |mesh: &Mesh<F, TD, TD>| {
                let rule = rule(mesh);
                let block = |(b, block): (usize, &CellBlock<TD>)| {
                    let n = facet_normals_block(mesh, b, rule.get(block.cell).unwrap());
                    let values = field_f64(&n.expect("facet normals")).unwrap();
                    (format!("facet normals, block {b}"), values)
                };
                mesh.cell_blocks().iter().enumerate().map(block).collect()
            };
            let families = [StrategyFamily::FacetNormals];
            check_parity::<F, TD, TD>(
                &format!("{what}, {kind:?} facets"),
                h,
                &families,
                want,
                compute,
            );
        }
    }

    fn normals<F, TD, GD>(&mut self, what: &str, h: &HostMesh)
    where
        F: Real,
        TD: TopoDim + Codim1<GD>,
        GD: Dim,
    {
        let degree = rule_degree(h);
        // Bit 0 set on every other cell: the kernel must flip those normals.
        let set_flags = |mesh: &Mesh<F, TD, GD>| {
            for block in mesh.cell_blocks() {
                let cells = block.index_map.num_local() as u32;
                let flags: Vec<u32> = (0..cells).map(|c| c & 1).collect();
                block.flags.share().write_host(&flags).expect("flags");
            }
        };
        let want = |mesh: &Mesh<F, TD, GD>| {
            set_flags(mesh);
            let rule = QuadRule::for_grid(mesh, degree).expect("rule");
            let block = |(b, block): (usize, &CellBlock<TD>)| {
                let p = rule.get(block.cell).expect("point set").points();
                (
                    reference::normals(mesh, b, p).expect("normals"),
                    reference::jacobian_scale(mesh, b, p).expect("scale"),
                )
            };
            mesh.cell_blocks().iter().enumerate().map(block).collect()
        };
        let compute = |mesh: &Mesh<F, TD, GD>| {
            set_flags(mesh);
            let rule = QuadRule::for_grid(mesh, degree).expect("rule");
            let block = |(b, block): (usize, &CellBlock<TD>)| {
                let n = normals_block(mesh, b, rule.get(block.cell).unwrap());
                let values = field_f64(&n.expect("normals")).unwrap();
                (format!("normals, block {b}"), values)
            };
            mesh.cell_blocks().iter().enumerate().map(block).collect()
        };
        let families = [StrategyFamily::Normals];
        check_parity::<F, TD, GD>(what, h, &families, want, compute);
    }
}

/// The cells of [`warped`]: more than one tile of 16.
const WARPED_CELLS: usize = 17;

/// The warp of cell `c` of [`warped`]: x_g(ξ) = o_g + ξ_g + a_g Π_d ξ_d. Its X and J (column-major)
/// at `xi`.
fn warp(c: usize, xi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let td = xi.len();
    let a = |g: usize| (0.1 + 0.01 * c as f64) * (1.0 - 0.4 * g as f64);
    let origin = [(c % 5) as f64 * 1.5, (c / 5) as f64 * 1.5, 0.0];
    let product: f64 = xi.iter().product();
    let x = (0..td)
        .map(|g| origin[g] + xi[g] + a(g) * product)
        .collect();
    let mut j = Vec::with_capacity(td * td);
    for d in 0..td {
        let others: f64 = (0..td).filter(|&e| e != d).map(|e| xi[e]).product();
        j.extend((0..td).map(|g| f64::from(g == d) + a(g) * others));
    }
    (x, j)
}

/// Disjoint GLL cells of degree `p` whose geometry is [`warp`], multilinear and so exact at every
/// p ≥ 1. The reference is therefore analytic: a dense host tabulation of a hexahedron of degree 20
/// would need a 9261 × 9261 matrix.
fn warped(cell: CellType, p: u32) -> HostMesh {
    let td = tetraloma_refcell::tdim(cell);
    let lattice = lagrange_points(cell, p, NodeFamily::Gll).expect("GLL points");
    let nodes = (0..WARPED_CELLS)
        .flat_map(|c| lattice.chunks_exact(td).flat_map(move |xi| warp(c, xi).0))
        .collect();
    HostMesh {
        gdim: td,
        nodes,
        node_ids: None,
        blocks: vec![HostBlock {
            cell,
            degree: p,
            family: NodeFamily::Gll,
            cells: (0..(WARPED_CELLS * lattice.len() / td) as u32).collect(),
            cell_ids: None,
        }],
    }
}

/// X, J, det J and K of the [`warped`] mesh `h` at `points`, with their tolerance scales: those of
/// `tetraloma_testing::reference`, with the amplification of a tensor element taken as the product
/// of its interval factors. `origin` is the origin of the built mesh.
fn warped_reference(h: &HostMesh, origin: &[f64], points: &[f64]) -> Wanted {
    let (cell, p) = (h.blocks[0].cell, h.blocks[0].degree);
    let td = tetraloma_refcell::tdim(cell);
    let factor = |p: u32, family: NodeFamily, kind: Amplification| {
        reference::amplification(CellType::Interval, p, family, points, kind)
            .into_iter()
            .fold(0.0, f64::max)
    };
    let amplified = |p: u32, family: NodeFamily, derivative: bool| {
        let values = factor(p, family, Amplification::Values);
        if derivative {
            factor(p, family, Amplification::Derivatives) * values.powi(td as i32 - 1)
        } else {
            values.powi(td as i32)
        }
    };
    let scale = |derivative: bool| {
        let reference = reference::reference_degree(cell);
        let a = amplified(p, NodeFamily::Gll, derivative);
        (a / amplified(reference, NodeFamily::Equispaced, derivative)).max(1.0)
    };
    let (mut x, mut j) = (Vec::new(), Vec::new());
    for c in 0..WARPED_CELLS {
        for xi in points.chunks_exact(td) {
            let (at_x, at_j) = warp(c, xi);
            x.extend(at_x);
            j.extend(at_j);
        }
    }
    let each = |f: &dyn Fn(&[f64]) -> Vec<f64>| j.chunks_exact(td * td).flat_map(f).collect();
    let detj: Vec<f64> = each(&|j| vec![reference::detj_of(j, td, td)]);
    let pinv: Vec<f64> = each(&|j| reference::pinv_of(j, td, td));
    let kappa = j
        .chunks_exact(td * td)
        .map(|j| reference::condition_of(j, td, td) / td as f64)
        .fold(1.0, f64::max);
    let origin_ratio = reference::origin_ratio(&h.nodes, td, origin, &j);
    let sj = scale(true) * reference::node_ratio(cell, p) * origin_ratio;
    vec![(x, scale(false)), (j, sj), (detj, sj), (pinv, sj * kappa)]
}

/// The name of a quantity, its strategy family and its values.
type Quantity<'a> = (&'a str, StrategyFamily, &'a dyn Fn() -> Vec<f64>);

/// The quantities of the `sumfact` sweep. Each has a kernel of its own, which the CUDA driver
/// compiles for minutes at high degree, so each has its own tests (#440).
const X: usize = 0;
const J: usize = 1;
const DET_J: usize = 2;
const K: usize = 3;
const FACET_NORMALS: usize = 4;

/// The quantity `only` of `mesh` with one volume and one facet rule, computed through `run`.
fn sumfact_values<F: Real, TD: TopoDim + Codim0<TD>>(
    mesh: &Mesh<F, TD, TD>,
    (pts, fps): (&PointSet<F, TD>, &FacetPointSet<F, TD>),
    only: usize,
    run: impl Fn(&str, StrategyFamily, &dyn Fn() -> Vec<f64>) -> Vec<f64>,
) -> Values {
    use StrategyFamily::{FacetNormals, Jacobian, Points};
    let quantities: [Quantity; 5] = [
        ("X", Points, &|| {
            field_f64(&physical_points_block(mesh, 0, pts).unwrap()).unwrap()
        }),
        ("J", Jacobian, &|| {
            field_f64(&jacobians_block(mesh, 0, pts).unwrap()).unwrap()
        }),
        ("det J", Jacobian, &|| {
            field_f64(&detj_block(mesh, 0, pts).unwrap()).unwrap()
        }),
        ("K", Jacobian, &|| {
            field_f64(&pseudo_inverse_block(mesh, 0, pts).unwrap()).unwrap()
        }),
        ("facet normals", FacetNormals, &|| {
            field_f64(&facet_normals_block(mesh, 0, fps).unwrap()).unwrap()
        }),
    ];
    let (name, family, f) = quantities[only];
    vec![(name.to_owned(), run(name, family, f))]
}

/// The quantity `only` by `sumfact` at degree `p` on one tensor cell type, for every tensor volume
/// and facet rule, against the analytic reference and `sumfact` on the GPU, if any.
fn sumfact_at<F: Real, TD: TopoDim + Codim0<TD>>(cell: TD::Cell, p: u32, only: usize) {
    let host = warped(cell.into(), p);
    let what = format!("{cell:?} p={p}");
    let mesh = on_native(&what, || build::<F, TD, TD>(&host, &native()));
    let other = gpu::<F>().map(|gpu| build::<F, TD, TD>(&host, &gpu));
    // The Gauss–Lobatto points of degree 3 would be nodes at every even p.
    for (kind, degree) in [
        (QuadratureType::Gauss, 3),
        (QuadratureType::GaussLobatto, 5),
    ] {
        let what = format!("{what}, {kind:?}, sumfact");
        let rules = |client: &Client| {
            (
                QuadRule::<F, TD>::new(client, &[cell], degree, kind).expect("rule"),
                FacetQuadRule::<F, TD>::new(client, &[cell], degree, kind).expect("facet rule"),
            )
        };
        let (rule, facet_rule) = rules(mesh.client());
        let pts = rule.get(cell).expect("point set");
        let fps = facet_rule.get(cell).expect("facet points");
        let got = sumfact_values(&mesh, (pts, fps), only, |name, family, f| {
            let at = format!("{name} of {what}");
            let (got, ran) = record_strategies(|| {
                strategies(SUMFACT, &[family], true, &at, || on_native(&at, f))
            });
            assert!(
                ran.iter()
                    .all(|r| r.0 == StrategyFamily::EVector || r.1 == Strategy::SumFactorised),
                "{at}: ran {ran:?}"
            );
            got
        });

        let origin = mesh.origin();
        let mut want = warped_reference(&host, origin.as_ref(), pts.points());
        let mut at_facets = warped_reference(&host, origin.as_ref(), fps.points().points());
        let ((pinv, _), (_, scale)) = (at_facets.remove(3), at_facets.remove(1));
        let td = TD::N;
        let normals = pinv.chunks_exact(td * td).enumerate().flat_map(|(i, k)| {
            let n = fps.reference_normal(i % fps.points().len());
            let m: Vec<f64> = (0..td)
                .map(|g| (0..td).map(|t| k[g * td + t] * n[t]).sum())
                .collect();
            let norm = m.iter().map(|x| x * x).sum::<f64>().sqrt();
            m.into_iter().map(move |x| x / norm)
        });
        want.push((normals.collect(), scale));
        let want = vec![want.swap_remove(only)];
        assert_values::<F>(&got, &want, &what);

        let Some(other) = &other else { continue };
        let (rule, facet_rule) = rules(other.client());
        let sets = (rule.get(cell).unwrap(), facet_rule.get(cell).unwrap());
        let other = sumfact_values(other, sets, only, |_, _, f| with_every_family(SUMFACT, f));
        for (((name, got), (_, other)), (_, scale)) in got.iter().zip(&other).zip(&want) {
            assert_scaled::<F>(got, other, *scale, &format!("{name} of {what}, the GPU"));
        }
    }
}

/// Every quantity of A1 at degree `p` on the M9h meshes.
fn factors_at<F: Real>(p: u32) {
    visit_high_order_meshes::<F>(MeshSet::Accuracy, p, &mut FactorParity);
    // The sweep takes GLL nodes on the tensor cells only.
    let gll = |h: HostMesh| h.perturbed(0.05).with_node_family(NodeFamily::Gll);
    let triangles = gll(square_box(Cell2::Triangle, 3, p));
    check_equispaced::<F, D2, D2>(&format!("GLL triangles p={p}"), &triangles);
    for cell in [Cell3::Tetrahedron, Cell3::Prism] {
        let h = gll(cube_box(cell, 2, p));
        check_equispaced::<F, D3, D3>(&format!("GLL {cell:?} p={p}"), &h);
    }
}

/// The quantity `only` by `sumfact` at degree `p` on both tensor cell types.
fn sumfact_cells_at<F: Real>(p: u32, only: usize) {
    sumfact_at::<F, D2>(Cell2::Quadrilateral, p, only);
    sumfact_at::<F, D3>(Cell3::Hexahedron, p, only);
}

/// `mod $name` with the check `$run`, a function of the degree, at each degree: the first list in every build, the
/// second in release only. A run can spread the tests over processes; the kernels of one process are
/// compiled one at a time.
macro_rules! degrees {
    ($name:ident, $run:expr; $($low:ident $pl:literal),*; $($high:ident $ph:literal),*) => {
        mod $name {
            use crate::native_geometry::*;
            $(
                #[test]
                fn $low() {
                    ($run)($pl);
                }
            )*
            $(
                #[test]
                #[cfg_attr(debug_assertions, ignore = "runs in release builds only")]
                fn $high() {
                    ($run)($ph);
                }
            )*
        }
    };
}

/// A1: a test per part, precision and degree, for `sumfact` also per quantity.
mod native_evector_factors_sumfact_equispaced_and_measure_parity {
    macro_rules! factors {
        ($name:ident, $f:ty) => {
            degrees!($name, |p| factors_at::<$f>(p); p1 1, p2 2, p3 3, p4 4; p5 5, p6 6, p7 7, p8 8);
        };
    }
    macro_rules! sumfact {
        ($name:ident, $f:ty) => {
            mod $name {
                sumfact!(x, $f, X);
                sumfact!(j, $f, J);
                sumfact!(det_j, $f, DET_J);
                sumfact!(k, $f, K);
                sumfact!(facet_normals, $f, FACET_NORMALS);
            }
        };
        ($quantity:ident, $f:ty, $only:ident) => {
            degrees!($quantity, |p| sumfact_cells_at::<$f>(p, $only);
                p1 1, p4 4, p8 8, p12 12, p16 16, p20 20;
                p2 2, p3 3, p5 5, p6 6, p7 7, p9 9, p10 10, p11 11, p13 13, p14 14, p15 15,
                p17 17, p18 18, p19 19);
        };
    }
    factors!(factors_f32, f32);
    factors!(factors_f64, f64);
    sumfact!(sumfact_f32, f32);
    sumfact!(sumfact_f64, f64);
}

// ---------------------------------------------------------------------------------------------
// A2: basis evaluation, the pull-back and factors at per-cell points.
//
// The basis evaluator has no public entry of its own: `cell_points_factors` shows its derivatives
// at arbitrary points, and a converged pull-back its values. tetraloma-geometry's unit tests of
// `basis_eval` evaluate it directly.

/// The default tolerance of the pull-back in `F` (ADR-0039, item 13).
fn step_tolerance<F: Real>() -> f64 {
    if size_of::<F>() == 8 { 1e-13 } else { 1e-5 }
}

/// The components of per-point factor chunks, `[point][component]`, from tiles
/// `[tile][component][lane]`.
fn point_values<F: Real>(chunks: &[QuadChunk<F>], components: usize, tile: usize) -> Vec<F> {
    let mut out = Vec::new();
    for chunk in chunks {
        let data = chunk.data.to_host().expect("factors");
        for i in 0..chunk.num_cells {
            let entry = |k| data[((i / tile) * components + k) * tile + i % tile];
            out.extend((0..components).map(entry));
        }
    }
    out
}

/// J, K and signed det J at `points`, flattened and widened.
fn cell_point_values<F, TD, GD>(mesh: &Mesh<F, TD, GD>, points: &CellPoints<F, TD>) -> [Vec<F>; 3]
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let f = cell_points_factors(mesh, points, true, true, true).expect("cell_points_factors");
    let matrix = TD::N * GD::N;
    [
        point_values(&f.jac.expect("J"), matrix, f.tile),
        point_values(&f.pinv.expect("K"), matrix, f.tile),
        point_values(&f.det_s.expect("det J"), 1, f.tile),
    ]
}

/// Reference points inside `cell`, `[q][tdim]`, none of them a quadrature point. A pyramid also has
/// a point at the height 1 − 2⁻¹⁰, where the basis is clamped.
///
/// No vertices: their tolerance is another one ([`cell_vertices`]).
fn scattered_points(cell: CellType) -> Vec<f64> {
    let td = tetraloma_refcell::tdim(cell);
    let mut rng = SplitMix::new(41);
    let vertices = tetraloma_refcell::vertices(cell);
    let mut out: Vec<f64> = (0..6)
        .flat_map(|_| {
            // A random convex combination of the vertices.
            let w: Vec<f64> = vertices
                .iter()
                .map(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
                .collect();
            let sum: f64 = w.iter().sum();
            (0..td)
                .map(|d| w.iter().zip(vertices).map(|(w, v)| w * v[d]).sum::<f64>() / sum)
                .collect::<Vec<_>>()
        })
        .collect();
    if cell == CellType::Pyramid {
        out.extend([2f64.powi(-12), 2f64.powi(-12), PYRAMID_CLAMP]);
    }
    out
}

/// The vertices of `cell`, `[q][tdim]`, without the pyramid's apex, where J is singular.
fn cell_vertices(cell: CellType) -> Vec<f64> {
    let td = tetraloma_refcell::tdim(cell);
    tetraloma_refcell::vertices(cell)
        .iter()
        .filter(|v| cell != CellType::Pyramid || v[2] < 0.5)
        .flat_map(|v| v[..td].to_vec())
        .collect()
}

/// The largest height at which the pyramid's basis is evaluated.
const PYRAMID_CLAMP: f64 = 1.0 - 1.0 / 1024.0;

fn cell_points<F: Real, TD: TopoDim>(
    client: &Client,
    block: usize,
    cells: &[u32],
    points: &[f64],
) -> CellPoints<F, TD> {
    let points: Vec<F> = points.iter().map(|&x| F::narrow(x)).collect();
    let cells = DeviceBuffer::from_host(client, cells).expect("cells");
    let points = DeviceBuffer::from_host(client, &points).expect("points");
    CellPoints::new(client, block, cells, points).expect("cell points")
}

/// The pull-back and `cell_points_factors` on the meshes of [`visit_high_order_meshes`].
struct PullBackParity;

impl MeshVisitor for PullBackParity {
    fn common<F, TD, GD>(&mut self, what: &str, h: &HostMesh)
    where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let degree = rule_degree(h);
        // The bound on the last step of each block, set by `want`: the pull-back's own tolerance,
        // and above degree 4 that of ξ, because rounding keeps the steps of distorted cells above
        // the former.
        let bounds = RefCell::new(Vec::new());
        let want = |mesh: &Mesh<F, TD, GD>| {
            let rule = QuadRule::for_grid(mesh, degree).expect("rule");
            let block = |(b, block): (usize, &CellBlock<TD>)| {
                let p = rule.get(block.cell).expect("point set").points();
                let scale = reference::pull_back_scale(mesh, b, p).expect("ξ scale");
                bounds.borrow_mut().push(if h.blocks[b].degree <= 4 {
                    step_tolerance::<F>()
                } else {
                    reference::tolerance::<F>(scale)
                });
                (p.repeat(block.index_map.num_local()), scale)
            };
            mesh.cell_blocks().iter().enumerate().map(block).collect()
        };
        let compute = |mesh: &Mesh<F, TD, GD>| {
            let rule = QuadRule::for_grid(mesh, degree).expect("rule");
            let x = mesh.physical_points(&rule).expect("X");
            let pb = mesh.pull_back(&x, &PullBackOptions::default());
            let pb = pb.expect("pull-back");
            for (steps, bound) in flat_f64(&pb.last_step).iter().zip(bounds.borrow().iter()) {
                let largest = steps.iter().copied().fold(0.0, f64::max);
                assert!(
                    steps.iter().all(|step| step <= bound),
                    "{what}: last step {largest:e} > {bound:e}"
                );
            }
            let xi = flat_f64(&pb.reference);
            let named = |(b, xi)| (format!("ξ, block {b}"), xi);
            xi.into_iter().enumerate().map(named).collect()
        };
        let families = [StrategyFamily::PullBack];
        check_parity::<F, TD, GD>(what, h, &families, want, compute);
        check_cell_points::<F, TD, GD>(what, h);
    }

    fn facets<F: Real, TD: TopoDim + Codim0<TD>>(&mut self, _: &str, _: &HostMesh) {}

    fn normals<F, TD, GD>(&mut self, _: &str, _: &HostMesh)
    where
        F: Real,
        TD: TopoDim + Codim1<GD>,
        GD: Dim,
    {
    }
}

/// `cell_points_factors` with a different point in each cell, cells descending and repeated,
/// against the host reference and the GPU, if any: at points inside the cells, and at their vertices with
/// the tolerance of ADR-0101.
fn check_cell_points<F, TD, GD>(what: &str, h: &HostMesh)
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let mesh = on_native(what, || build::<F, TD, GD>(h, &native()));
    let other = gpu::<F>().map(|gpu| build::<F, TD, GD>(h, &gpu));
    let other = other.as_ref();
    for b in 0..h.blocks.len() {
        let (cell, nc) = (h.blocks[b].cell, h.blocks[b].num_cells());
        // Bit 0 of the flags negates det J on surfaces.
        let flags: Vec<u32> = (0..nc as u32).map(|c| c % 2).collect();
        for m in [Some(&mesh), other].into_iter().flatten() {
            m.cell_blocks()[b].flags.share().write_host(&flags).unwrap();
        }
        let at = format!("{what}, block {b}, at per-cell points");
        // The host evaluates at the points as `F` holds them.
        let [inside, vertices] = [scattered_points(cell), cell_vertices(cell)]
            .map(|set| -> Vec<f64> { set.iter().map(|&x| F::narrow(x).widen()).collect() });
        let sj = reference::jacobian_scale(&mesh, b, &inside).expect("J scale");
        let sk = reference::pinv_scale(&mesh, b, &inside).expect("K scale");
        check_factors_at(&mesh, other, b, &inside, [sj, sk], false, &at);
        let sj = reference::vertex_jacobian_scale(&mesh, b, &vertices).expect("J scale");
        let sk = reference::vertex_pinv_scale(&mesh, b, &vertices).expect("K scale");
        let at_vertices = format!("{at}, vertices");
        check_factors_at(&mesh, other, b, &vertices, [sj, sk], true, &at_vertices);

        // Above the clamp the basis is that at the clamp, so J does not change by a bit.
        if cell == CellType::Pyramid {
            let low = [0.0, 0.0, PYRAMID_CLAMP].repeat(nc);
            let high = [0.0, 0.0, 1.0].repeat(nc);
            let all: Vec<u32> = (0..nc as u32).collect();
            let [low, high] = [low, high].map(|p| {
                on_native(&at, || {
                    cell_point_values(&mesh, &cell_points(mesh.client(), b, &all, &p))
                })
            });
            assert!(low[0].iter().all(|x| x.widen().is_finite()), "{at}: apex");
            assert_bits(&high[0], &low[0], &format!("J at the apex of {at}"));
        }
    }
}

/// J, K and signed det J of block `b` at the reference points `set` (`[q][tdim]`), each in many
/// cells, with the tolerance scales `sj` of J and det J and `sk` of K. Only at `vertices` in f32 may the
/// tolerance of K reach 1, which leaves K out (ADR-0101).
fn check_factors_at<F, TD, GD>(
    mesh: &Mesh<F, TD, GD>,
    other: Option<&Mesh<F, TD, GD>>,
    b: usize,
    set: &[f64],
    [sj, sk]: [f64; 2],
    vertices: bool,
    at: &str,
) where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let (td, matrix) = (TD::N, TD::N * GD::N);
    let surface = (td, GD::N) == (2, 3);
    let nc = mesh.cell_blocks()[b].index_map.num_local();
    let nq = set.len() / td;
    // Every (cell, point) pair, then a few again.
    let pairs: Vec<(usize, usize)> = (0..2 * nc * nq + 3)
        .map(|i| (nc - 1 - i % nc, (i / nc + i) % nq))
        .collect();
    let cells: Vec<u32> = pairs.iter().map(|&(c, _)| c as u32).collect();
    let points: Vec<f64> = pairs
        .iter()
        .flat_map(|&(_, q)| set[q * td..][..td].to_vec())
        .collect();
    let got = on_native(at, || {
        cell_point_values(mesh, &cell_points(mesh.client(), b, &cells, &points))
    });
    let other = other.map(|m| cell_point_values(m, &cell_points(m.client(), b, &cells, &points)));

    let j = reference::jacobians(mesh, b, set).expect("J");
    let k = reference::pseudo_inverses(mesh, b, set).expect("K");
    let d = reference::detj(mesh, b, set).expect("det J");
    let pick = |v: &[f64], n: usize| -> Vec<f64> {
        pairs
            .iter()
            .flat_map(|&(c, q)| v[(c * nq + q) * n..][..n].to_vec())
            .collect()
    };
    let signed = pick(&d, 1)
        .into_iter()
        .zip(&cells)
        .map(|(d, c)| if surface && c % 2 == 1 { -d } else { d })
        .collect();
    let wants = [(pick(&j, matrix), sj), (pick(&k, matrix), sk), (signed, sj)];
    for (i, ((got, (want, scale)), name)) in
        got.iter().zip(&wants).zip(["J", "K", "det J"]).enumerate()
    {
        // A tolerance of 1 or more would accept K = 0 (ADR-0101: the ball at high degree).
        if reference::tolerance::<F>(*scale) >= 1.0 {
            let left_out = name == "K" && vertices && size_of::<F>() == 4;
            assert!(left_out, "{name} of {at}: the tolerance reaches 1");
            continue;
        }
        let wide = |v: &[F]| -> Vec<f64> { v.iter().map(|x| x.widen()).collect() };
        assert_scaled::<F>(&wide(got), want, *scale, &format!("{name} of {at}"));
        if let Some(other) = &other {
            let at = format!("{name} of {at}, against the GPU");
            assert_scaled::<F>(&wide(got), &wide(&other[i]), *scale, &at);
        }
    }
}

/// `gather_cell_a_to_points` copies row `[column][cell]` of the chunk that holds each point's cell
/// to `[column][point]`.
fn check_gather<F: Real>() {
    const COLUMNS: usize = 3;
    let client = native();
    let value = |column: usize, cell: usize| F::narrow((100 * column + cell) as f64);
    // 40 cells in chunks of 16, 16 and 8 cells, padded to 16.
    let chunks: Vec<_> = [(0, 16), (16, 16), (32, 8)]
        .into_iter()
        .map(|(first, cells)| {
            let mut data = vec![F::narrow(-1.0); COLUMNS * 16];
            for column in 0..COLUMNS {
                for c in 0..cells {
                    data[column * 16 + c] = value(column, first + c);
                }
            }
            let data = DeviceBuffer::from_host(&client, &data).expect("coefficients");
            (first, cells, 16, data)
        })
        .collect();
    let cells: Vec<u32> = (0..50).map(|i| (i * 17 + 5) % 40).collect();
    let buffer = DeviceBuffer::from_host(&client, &cells).expect("cells");
    for (first, count) in [(0, 50), (7, 33), (49, 1)] {
        let stride = usize::next_multiple_of(count, VECTOR_PAD);
        let out = DeviceBuffer::<F>::zeros(&client, COLUMNS * stride).expect("output");
        on_native("gather_cell_a_to_points", || {
            gather_cell_a_to_points(
                &client, &chunks, &buffer, &out, first, count, stride, 40, COLUMNS,
            )
            .expect("gather_cell_a_to_points")
        });
        let out = out.to_host().expect("gathered");
        for column in 0..COLUMNS {
            let want: Vec<F> = cells[first..first + count]
                .iter()
                .map(|&c| value(column, c as usize))
                .collect();
            let got = &out[column * stride..][..count];
            assert_bits(got, &want, &format!("column {column} of points {first}.."));
        }
    }
}

/// The SIMD lanes of `F` on this machine.
fn lanes<F: Real>() -> usize {
    simd_test::lanes(size_of::<F>())
}

/// 32 disjoint cells of degree 2, affine and curved in turn, so that every SIMD register holds
/// points that converge at once beside points that need more iterations.
fn alternating(cell: CellType) -> HostMesh {
    const NUM_CELLS: usize = 32;
    let td = tetraloma_refcell::tdim(cell);
    let lattice = lagrange_points(cell, 2, NodeFamily::Equispaced).expect("lattice");
    let node = |c: usize, xi: &[f64]| -> Vec<f64> {
        let mut x = xi.to_vec();
        if c % 2 == 1 {
            x[1] += 0.3 * xi[0] * xi[0];
            x[0] += 0.2 * xi[1] * xi[1];
        }
        x[0] += 1.5 * (c % 8) as f64;
        x[1] += 1.5 * (c / 8) as f64;
        x
    };
    HostMesh {
        gdim: td,
        nodes: (0..NUM_CELLS)
            .flat_map(|c| lattice.chunks_exact(td).flat_map(move |xi| node(c, xi)))
            .collect(),
        node_ids: None,
        blocks: vec![HostBlock {
            cell,
            degree: 2,
            family: NodeFamily::Equispaced,
            cells: (0..(NUM_CELLS * lattice.len() / td) as u32).collect(),
            cell_ids: None,
        }],
    }
}

/// A converged point keeps its ξ and last step in every bit, however many iterations its slower
/// neighbours in the tile still make.
fn check_frozen<F, TD>(what: &str, h: &HostMesh, s: StrategyOverride)
where
    F: Real,
    TD: TopoDim + EmbeddedIn<TD>,
{
    const ITERATIONS: u32 = 8;
    let td = TD::N;
    let tensor = has_tensor_cell(h.blocks.iter().map(|b| b.cell));
    let mesh = on_native(what, || build::<F, TD, TD>(h, &native()));
    let rule = QuadRule::for_grid(&mesh, 4).expect("rule");
    let pts = rule.get(mesh.cell_blocks()[0].cell).expect("point set");
    let nq = pts.len();
    let at = format!("{what} ({}), {s:?}", name::<F>());
    // (ξ, last step) after 1, 2, ... iterations.
    let (runs, sizes) = planned_sizes(|| {
        WIDEST.scoped(|| -> Vec<(Vec<F>, Vec<F>)> {
            let x = on_native(&at, || physical_points_block(&mesh, 0, pts).expect("X"));
            (1..=ITERATIONS)
                .map(|max_iterations| {
                    let options = PullBackOptions {
                        max_iterations,
                        ..PullBackOptions::default()
                    };
                    let families = [StrategyFamily::PullBack];
                    let (xi, step) = strategies(s, &families, tensor, &at, || {
                        on_native(&at, || pull_back_block(&mesh, 0, &x, &options).unwrap())
                    });
                    (flat(&xi), flat(&step))
                })
                .collect()
        })
    });
    let lanes = lanes::<F>();
    assert_sizes(&sizes, |n| n >= lanes, &format!("{at}, {lanes} lanes"));
    let converged = |step: F| step.widen() <= step_tolerance::<F>();
    let mut mixed = false;
    for w in runs.windows(2) {
        let ((xi, step), (next_xi, next_step)) = (&w[0], &w[1]);
        for i in (0..step.len()).filter(|&i| converged(step[i])) {
            let range = i * td..(i + 1) * td;
            assert_bits(&next_xi[range.clone()], &xi[range], &format!("ξ of {at}"));
            assert_bits(&next_step[i..=i], &step[i..=i], &format!("step of {at}"));
        }
        // A register holds one point of `lanes` consecutive cells.
        let register = lanes.max(2);
        mixed |= (0..step.len() / nq / register).any(|r| {
            (0..nq).any(|q| {
                let frozen = (0..register).filter(|l| converged(step[(r * register + l) * nq + q]));
                (1..register).contains(&frozen.count())
            })
        });
    }
    assert!(
        mixed,
        "{at}: no register had frozen and moving lanes together"
    );
    let (xi, step) = runs.last().unwrap();
    assert!(step.iter().all(|&s| converged(s)), "{at}: not converged");
    let xi: Vec<f64> = xi.iter().map(|x| x.widen()).collect();
    let want = pts.points().repeat(h.num_cells());
    let scale = reference::pull_back_scale(&mesh, 0, pts.points()).expect("scale");
    assert_scaled::<F>(&xi, &want, scale, &format!("ξ of {at}"));
}

/// The pull-back of the mapped points of a cell whose last coordinate spans only 10^−31 (f32) or
/// 10^−301 (f64). All its coefficients are normal numbers, however small beside the others.
fn check_thin<F, TD>(what: &str, h: &HostMesh, s: StrategyOverride)
where
    F: Real,
    TD: TopoDim + EmbeddedIn<TD>,
{
    let mut h = h.clone();
    let span = if size_of::<F>() == 8 { 1e-301 } else { 1e-31 };
    for x in h.nodes.chunks_exact_mut(TD::N) {
        x[TD::N - 1] *= span;
    }
    let what = format!("thin {what} ({}), {s:?}", name::<F>());
    let mesh = build::<F, TD, TD>(&h, &native());
    let rule = QuadRule::for_grid(&mesh, 4).expect("rule");
    let pts = rule.get(mesh.cell_blocks()[0].cell).expect("point set");
    let (xi, step) = with_every_family(s, || {
        on_native(&what, || {
            let x = physical_points_block(&mesh, 0, pts).expect("X");
            pull_back_block(&mesh, 0, &x, &PullBackOptions::default()).expect("pull-back")
        })
    });
    let steps = flat(&step);
    assert!(
        steps.iter().all(|s| s.widen() <= step_tolerance::<F>()),
        "{what}: not converged"
    );
    let xi: Vec<f64> = flat(&xi).iter().map(|x| x.widen()).collect();
    let want = pts.points().repeat(h.num_cells());
    assert_scaled::<F>(&xi, &want, 1.0, &format!("ξ of {what}"));
}

/// The pull-back and `cell_points_factors` at degree `p` on the M9h meshes.
fn pull_backs_at<F: Real>(p: u32) {
    visit_high_order_meshes::<F>(MeshSet::Accuracy, p, &mut PullBackParity);
}

/// The parts of A2 that do not sweep the degree.
fn pull_back_cases<F: Real>() {
    check_gather::<F>();
    let client = native();
    for s in [LOOPS, SUMFACT] {
        for cell in [Cell2::Triangle, Cell2::Quadrilateral] {
            check_frozen::<F, D2>(&format!("{cell:?}"), &alternating(cell.into()), s);
        }
        for cell in [Cell3::Tetrahedron, Cell3::Hexahedron, Cell3::Prism] {
            check_frozen::<F, D3>(&format!("{cell:?}"), &alternating(cell.into()), s);
        }
        check_thin::<F, D1>("interval", &interval_box(3, 2), s);
        check_thin::<F, D2>("triangle", &square_box(Cell2::Triangle, 2, 2), s);
        check_thin::<F, D2>("quadrilateral", &square_box(Cell2::Quadrilateral, 2, 2), s);
        check_thin::<F, D3>("hexahedron", &cube_box(Cell3::Hexahedron, 2, 2), s);
        check_thin::<F, D3>("prism", &cube_box(Cell3::Prism, 2, 2), s);
        // Points outside the reference cell converge inside the box [−0.1, 1.1]^TD; those beyond it
        // stop on its boundary with a last step above the tolerance. Too few iterations and none
        // at all leave such a last step too.
        with_every_family(s, || {
            on_native("exterior points", || {
                crate::pull_back::outside_all::<F>(&client)
            });
            on_native("few iterations", || {
                crate::pull_back::few_iterations::<F>(&client)
            });
        });
    }
}

/// A2: the degree sweep, a test per precision and degree, and the cases without one.
mod native_basis_eval_pull_back_and_cell_points_factors_parity {
    degrees!(sweep_f32, pull_backs_at::<f32>; p1 1, p2 2, p3 3, p4 4; p5 5, p6 6, p7 7, p8 8);
    degrees!(sweep_f64, pull_backs_at::<f64>; p1 1, p2 2, p3 3, p4 4; p5 5, p6 6, p7 7, p8 8);

    #[test]
    fn gather_and_convergence() {
        super::pull_back_cases::<f32>();
        super::pull_back_cases::<f64>();
    }
}

// ---------------------------------------------------------------------------------------------
// A3: orientation and submeshes.

/// A3, without MPI: the check of the MPI target `native_m25_mpi` on one rank and on 1–4 threads.
#[test]
fn native_orient_and_submeshes_serial_and_threads() {
    native_m25_mpi::check_orient_and_submeshes(&Serial);
    for ranks in 1..=4 {
        run_thread_ranks(ranks, |comm| {
            native_m25_mpi::check_orient_and_submeshes(&comm);
        });
    }
}

// ---------------------------------------------------------------------------------------------
// A4: bitwise determinism.

/// The cells of the determinism meshes: seven chunks of [`CHUNK_CELLS`], the last one short.
const CELLS: usize = 7 * CHUNK_CELLS - 5;
const CHUNK_CELLS: usize = 96;

/// How [`all_bits`] runs the kernels.
#[derive(Clone, Copy, Debug)]
struct Run {
    vector: VectorSizeOverride,
    tile: usize,
    /// Seven chunks of [`CHUNK_CELLS`] cells per field instead of one.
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

    /// Runs `f` with allocations limited to [`CHUNK_CELLS`] cells of `per_cell` values if the run
    /// is chunked.
    fn limited<F: Real, R>(self, client: &Client, per_cell: usize, f: impl FnOnce() -> R) -> R {
        if !self.chunked {
            return f();
        }
        let mut limits = client.properties().clone();
        limits.memory.max_page_size = (CHUNK_CELLS * per_cell * size_of::<F>()) as u64;
        with_properties(limits, f)
    }

    /// The bits of a field, after checking its chunk count.
    fn field<F: Real, S: tetraloma::FieldShape>(self, field: &QuadField<F, S>) -> Vec<u64> {
        assert_eq!(field.chunks().len(), if self.chunked { 7 } else { 1 });
        bits(&flat(field))
    }
}

fn bits<F: Real>(values: &[F]) -> Vec<u64> {
    values.iter().map(|x| x.widen().to_bits()).collect()
}

type Bits = Vec<(String, Vec<u64>)>;

/// The bits of every lane-independent kernel of a mesh, under `Loops` and, on tensor cells,
/// `SumFactorised`. `extra` computes one more quantity, of the strategy family `factor`.
fn mesh_bits<F, TD, GD>(
    client: &Client,
    run: Run,
    what: &str,
    h: &HostMesh,
    factor: Option<StrategyFamily>,
    extra: impl Fn(&Mesh<F, TD, GD>) -> (&'static str, Vec<u64>),
) -> Bits
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    assert_eq!(h.num_cells(), CELLS, "{what}: cells");
    let (td, gd) = (TD::N, GD::N);
    let tensor = has_tensor_cell(h.blocks.iter().map(|b| b.cell));
    let cell = h.blocks[0].cell;
    let nodes = h.blocks[0].nodes_per_cell();
    let mut out = Bits::new();
    let base = build::<F, TD, GD>(h, client);
    // Normals and det J on surfaces take their sign from bit 0: both signs in every register.
    let flags: Vec<u32> = (0..CELLS as u32).map(|c| c & 1).collect();
    let written = base.cell_blocks()[0].flags.share().write_host(&flags);
    written.expect("flags");
    // Enough points that the pull-back's scratch rows, one per node, fit the limit of ξ.
    let degree = if td < gd && td == 1 { 17 } else { 7 };
    let rule = QuadRule::for_grid(&base, degree).expect("rule");
    let pts = rule.get(base.cell_blocks()[0].cell).expect("point set");
    let nq = pts.len();
    assert!(nq * td >= nodes * gd, "{what}: {nq} points");
    // The physical points of the pull-back, half of them moved out of their cells.
    let stretched = h.mapped(gd, |x| x.iter().map(|x| 1.4 * x).collect());
    let outside = build::<F, TD, GD>(&stretched, client);

    use StrategyFamily::{Jacobian, Points, PullBack};
    let mut families = vec![Points, Jacobian, PullBack];
    families.extend(factor);
    for s in [LOOPS, SUMFACT] {
        if s == SUMFACT && !tensor {
            continue;
        }
        let mut push = |name: &str, values: Vec<u64>| {
            out.push((format!("{name} of {what} under {s:?}"), values));
        };
        strategies(s, &families, tensor, what, || {
            let mesh = base.try_clone().expect("try_clone");
            let gather = |mesh: &Mesh<F, TD, GD>| {
                run.limited::<F, _>(client, nodes * gd, || {
                    let xe = mesh.evector(0).expect("E-vector");
                    assert_eq!(xe.chunks().len(), if run.chunked { 7 } else { 1 });
                    evector_values(mesh, 0)
                })
            };
            push("E-vector", bits(&gather(&mesh)));
            gather(&outside);
            let limited = |components: usize| {
                move |f: &dyn Fn() -> Vec<u64>| run.limited::<F, _>(client, nq * components, f)
            };
            let x = |mesh: &Mesh<F, TD, GD>| {
                run.limited::<F, _>(client, nq * gd, || {
                    physical_points_block(mesh, 0, pts).expect("X")
                })
            };
            push("X", run.field(&x(&mesh)));
            push(
                "J",
                limited(td * gd)(&|| run.field(&jacobians_block(&mesh, 0, pts).expect("J"))),
            );
            push(
                "det J",
                limited(1)(&|| run.field(&detj_block(&mesh, 0, pts).expect("det J"))),
            );
            push(
                "K",
                limited(td * gd)(&|| run.field(&pseudo_inverse_block(&mesh, 0, pts).expect("K"))),
            );
            let (name, values) = extra(&mesh);
            push(name, values);
            for (name, source) in [("inside", &mesh), ("outside", &outside)] {
                let x = x(source);
                let options = PullBackOptions::default();
                let (xi, step) = run.limited::<F, _>(client, nq * td, || {
                    pull_back_block(&mesh, 0, &x, &options).expect("pull-back")
                });
                push(&format!("ξ, {name},"), run.field(&xi));
                let step = flat(&step);
                assert!(step.iter().all(|s| s.widen().is_finite()), "{what}: {name}");
                let diverged = step.iter().any(|s| s.widen() > step_tolerance::<F>());
                assert_eq!(diverged, name == "outside", "{what}: divergence {name}");
                push(&format!("last step, {name},"), bits(&step));
            }
        });
    }

    // Factors at per-cell points: J in seven chunks of points where chunked.
    let mesh = base.try_clone().expect("try_clone");
    let mut set = scattered_points(cell);
    set.extend(cell_vertices(cell));
    let per_chunk = CHUNK_CELLS * nodes / td / 16 * 16;
    let pairs = (0..7 * per_chunk - 5).map(|i| (CELLS - 1 - i % CELLS, i % (set.len() / td)));
    let (cells, points): (Vec<u32>, Vec<Vec<f64>>) = pairs
        .map(|(c, q)| (c as u32, set[q * td..][..td].to_vec()))
        .unzip();
    let points = cell_points::<F, TD>(client, 0, &cells, &points.concat());
    let values = run.limited::<F, _>(client, nodes * gd, || {
        let f = cell_points_factors(&mesh, &points, true, false, false).expect("J at points");
        assert_eq!(f.jac.unwrap().len(), if run.chunked { 7 } else { 1 });
        cell_point_values(&mesh, &points)
    });
    for (name, values) in ["J", "K", "det J"].iter().zip(values) {
        out.push((
            format!("{name} at per-cell points of {what}"),
            bits(&values),
        ));
    }
    out
}

/// [`mesh_bits`] on every cell type and (TD, GD) pair, with `equispaced_nodes` on GLL cells.
fn all_bits<F: Real>(client: &Client, run: Run, meshes: &BitMeshes) -> Bits {
    let mut out = Bits::new();
    run.scoped(|| {
        fn facets<F: Real, TD: TopoDim + Codim0<TD>>(
            client: &Client,
            run: Run,
            what: &str,
            h: &HostMesh,
        ) -> Bits {
            mesh_bits::<F, TD, TD>(
                client,
                run,
                what,
                h,
                Some(StrategyFamily::FacetNormals),
                |mesh| {
                    let rule = FacetQuadRule::for_grid(mesh, 7).expect("facet rule");
                    let fps = rule.get(mesh.cell_blocks()[0].cell).expect("facet points");
                    let per_cell = fps.points().len() * TD::N;
                    let values = run.limited::<F, _>(client, per_cell, || {
                        run.field(&facet_normals_block(mesh, 0, fps).expect("facet normals"))
                    });
                    ("facet normals", values)
                },
            )
        }
        fn normals<F: Real, TD: TopoDim + Codim1<GD>, GD: Dim>(
            client: &Client,
            run: Run,
            what: &str,
            h: &HostMesh,
        ) -> Bits {
            mesh_bits::<F, TD, GD>(
                client,
                run,
                what,
                h,
                Some(StrategyFamily::Normals),
                |mesh| {
                    let rule = QuadRule::for_grid(mesh, 7).expect("rule");
                    let pts = rule.get(mesh.cell_blocks()[0].cell).expect("point set");
                    let values = run.limited::<F, _>(client, pts.len() * GD::N, || {
                        run.field(&normals_block(mesh, 0, pts).expect("normals"))
                    });
                    ("normals", values)
                },
            )
        }
        for (what, h) in &meshes.0 {
            let tdim = tetraloma_refcell::tdim(h.blocks[0].cell);
            out.extend(match (tdim, h.gdim) {
                (1, 1) => facets::<F, D1>(client, run, what, h),
                (1, 2) => normals::<F, D1, D2>(client, run, what, h),
                (1, _) => mesh_bits::<F, D1, D3>(client, run, what, h, None, |mesh| {
                    let flags = mesh.cell_blocks()[0].flags.to_host().expect("flags");
                    ("flags", flags.into_iter().map(u64::from).collect())
                }),
                (2, 2) => facets::<F, D2>(client, run, what, h),
                (2, _) => normals::<F, D2, D3>(client, run, what, h),
                _ => facets::<F, D3>(client, run, what, h),
            });
        }
        // The nodes are one allocation, so a chunk limit would reject them: the block size alone
        // splits this work.
        for (what, h) in &meshes.1 {
            let nodes = match h.gdim {
                2 => equispaced_nodes(&build::<F, D2, D2>(h, client)),
                _ => equispaced_nodes(&build::<F, D3, D3>(h, client)),
            };
            let nodes = nodes.expect("equispaced nodes").to_host().unwrap();
            out.push((format!("equispaced nodes of {what}"), bits(&nodes)));
        }
    });
    out
}

/// The meshes of [`all_bits`]: those of the factors, and GLL meshes for `equispaced_nodes`.
struct BitMeshes(Vec<(String, HostMesh)>, Vec<(String, HostMesh)>);

impl BitMeshes {
    fn new() -> Self {
        let interval = interval_box(CELLS, 2);
        let square = |cell, n| square_box(cell, n, 2).perturbed(0.2 / n as f64);
        let cube = |cell, n| cube_box(cell, n, 2).perturbed(0.1 / n as f64);
        let lifted = |h: &HostMesh| h.mapped(3, |x| vec![x[0], x[1], 0.2 * x[0] * x[1]]);
        let triangles = square(Cell2::Triangle, 19);
        let quadrilaterals = square(Cell2::Quadrilateral, 26);
        let mut meshes = vec![
            ("intervals in 2D", lift_curve(&interval, 2)),
            ("intervals in 3D", lift_curve(&interval, 3)),
            ("triangles in 3D", lifted(&triangles)),
            ("quadrilaterals in 3D", lifted(&quadrilaterals)),
            ("intervals", interval),
            ("triangles", triangles),
            ("quadrilaterals", quadrilaterals),
        ];
        meshes.extend([
            ("tetrahedra", cube(Cell3::Tetrahedron, 5)),
            ("hexahedra", cube(Cell3::Hexahedron, 9)),
            ("prisms", cube(Cell3::Prism, 7)),
            ("pyramids", cube(Cell3::Pyramid, 5)),
        ]);
        let gll = [
            ("GLL quadrilaterals", square_box(Cell2::Quadrilateral, 8, 4)),
            ("GLL prisms", cube_box(Cell3::Prism, 3, 3)),
        ];
        BitMeshes(
            meshes
                .into_iter()
                .map(|(what, h)| (what.to_owned(), h.first_cells(CELLS)))
                .collect(),
            gll.into_iter()
                .map(|(what, h)| (what.to_owned(), h.with_node_family(NodeFamily::Gll)))
                .collect(),
        )
    }
}

/// The vector sizes of the factor plans and of the pull-back plans that `f` makes.
fn planned_sizes<R>(f: impl FnOnce() -> R) -> (R, [Vec<usize>; 2]) {
    let (result, plans) = record_plans(f);
    let sizes = |kind: KernelKind| {
        let of_kind = plans.iter().filter(|(k, _)| *k == kind);
        of_kind.map(|(_, plan)| plan.vector_size).collect()
    };
    let sizes = [KernelKind::GeomFactors, KernelKind::PullBack].map(sizes);
    (result, sizes)
}

/// Both kernel kinds made plans, and every vector size satisfies `ok`.
#[track_caller]
fn assert_sizes(sizes: &[Vec<usize>; 2], ok: impl Fn(usize) -> bool, what: &str) {
    for (kind, sizes) in ["factor", "pull-back"].iter().zip(sizes) {
        assert!(
            !sizes.is_empty() && sizes.iter().all(|&n| ok(n)),
            "{what}: vector sizes of the {kind} plans: {sizes:?}"
        );
    }
}

fn native_bits<F: Real>(meshes: &BitMeshes) {
    let client = native();
    let bits_of = |client: &Client, run: Run| {
        on_native(&format!("{run:?}"), || all_bits::<F>(client, run, meshes))
    };
    let scalar = Run {
        vector: VectorSizeOverride::Scalar,
        ..WIDEST
    };
    let (want, sizes) = planned_sizes(|| bits_of(&client, scalar));
    assert_sizes(&sizes, |n| n == 1, "scalar");
    let check = |got: Bits, what: &str| {
        assert_eq!(got.len(), want.len(), "{what}: quantities");
        for ((name, got), (_, want)) in got.iter().zip(&want) {
            let differs = got.iter().zip(want).position(|(a, b)| a != b);
            assert!(
                got.len() == want.len() && differs.is_none(),
                "{name} ({}), {what}: {} values against {}, first difference at {differs:?}",
                common::name::<F>(),
                got.len(),
                want.len()
            );
        }
    };
    let (got, sizes) = planned_sizes(|| bits_of(&client, WIDEST));
    check(got, "native SIMD against scalar");
    let lanes = lanes::<F>();
    assert_sizes(&sizes, |n| n >= lanes, &format!("widest, {lanes} lanes"));
    check(bits_of(&client, WIDEST), "a second run");
    let runs = [
        ("tile 1", Run { tile: 1, ..WIDEST }),
        (
            "scalar, seven chunks",
            Run {
                chunked: true,
                ..scalar
            },
        ),
        (
            "seven chunks",
            Run {
                chunked: true,
                ..WIDEST
            },
        ),
        (
            "4 KiB blocks",
            Run {
                block_bytes: Some(4 << 10),
                ..WIDEST
            },
        ),
        (
            "64 KiB blocks",
            Run {
                block_bytes: Some(64 << 10),
                ..WIDEST
            },
        ),
    ];
    for (what, run) in runs {
        check(bits_of(&client, run), what);
    }
    let all = std::thread::available_parallelism().map_or(1, usize::from);
    for threads in [1, 2, 4, all] {
        let client = with_threads(threads);
        check(bits_of(&client, WIDEST), &format!("{threads} threads"));
    }

    // The measure is a sum over cells: the same in every run and at every thread count.
    let measure = |client: &Client| {
        on_native("measure", || {
            let h = &meshes.0.iter().find(|m| m.0 == "hexahedra").unwrap().1;
            let mesh = build::<F, D3, D3>(h, client);
            mesh.measure(4).expect("measure").to_bits()
        })
    };
    let want = measure(&client);
    assert_eq!(measure(&client), want, "measure, a second run");
    for threads in [1, 2, 4, all] {
        let got = measure(&with_threads(threads));
        assert_eq!(got, want, "measure on {threads} threads");
    }
}

fn with_threads(threads: usize) -> Client {
    Client::cpu_with_threads(threads).expect("native CPU client")
}

/// A4.
#[test]
fn native_geometry_determinism_and_simd_invariance() {
    if let Ok(expected) = std::env::var("TETRALOMA_EXPECT_SIMD_TIER") {
        assert_eq!(simd_test::active_tier(), expected);
    }
    let meshes = BitMeshes::new();
    native_bits::<f32>(&meshes);
    native_bits::<f64>(&meshes);
}

// ---------------------------------------------------------------------------------------------
// A5: distributed I/O.

/// The node coordinates of every owned cell of the VTU files `paths`, by cell origin id.
fn vtu_cells(paths: &[std::path::PathBuf]) -> BTreeMap<i64, Vec<f64>> {
    let mut out = BTreeMap::new();
    for path in paths {
        let file = common::vtk::parse_file(path);
        let points = common::vtk::as_f64(&file.points);
        let data = |name: &str| {
            let array = file.cell_data.iter().find(|a| a.name == name);
            array.map(|a| common::vtk::as_f64(&a.values))
        };
        let ids = data("OriginId").expect("origin ids");
        let ghosts = data("vtkGhostType").unwrap_or_else(|| vec![0.0; ids.len()]);
        let mut start = 0;
        for ((id, ghost), &end) in ids.iter().zip(&ghosts).zip(&file.offsets) {
            let nodes = &file.connectivity[start..end as usize];
            start = end as usize;
            if *ghost == 0.0 {
                let coords = nodes
                    .iter()
                    .flat_map(|&n| points[3 * n as usize..][..3].to_vec())
                    .collect();
                let twice = out.insert(*id as i64, coords);
                assert!(twice.is_none(), "{}: cell {id} twice", path.display());
            }
        }
    }
    out
}

fn assert_same_cells<F: Real>(
    got: &BTreeMap<i64, Vec<f64>>,
    want: &BTreeMap<i64, Vec<f64>>,
    scale: f64,
    what: &str,
) {
    assert!(got.keys().eq(want.keys()), "{what}: cell ids");
    for (id, want) in want {
        assert_scaled::<F>(&got[id], want, scale, &format!("{what}, cell {id}"));
    }
}

/// The measure of `mesh` and its physical points against `volume` and the host reference.
fn check_read<F: Real, C: Comm>(mesh: &Mesh<F, D3, D3, C>, volume: f64, what: &str) {
    let rule = QuadRule::for_grid(mesh, 9).expect("rule");
    let x = mesh.physical_points(&rule).expect("X");
    let mut scale = 1.0f64;
    for (b, block) in mesh.cell_blocks().iter().enumerate() {
        let points = rule.get(block.cell).expect("point set").points();
        scale = scale.max(reference::jacobian_scale(mesh, b, points).expect("scale"));
        let element = &mesh.geometry_block(b).element;
        let (cell, values) = (element.cell.into(), Amplification::Values);
        let sx = reference::tolerance_scale(cell, element.degree, element.family, points, values);
        let want = reference::points(mesh, b, points).expect("X");
        let got = field_f64(&x.blocks[b]).expect("X");
        assert_scaled::<F>(&got, &want, sx, &format!("X of {what}"));
    }
    let measure = mesh.measure(9).expect("measure");
    assert_scaled::<F>(&[measure], &[volume], scale, &format!("measure of {what}"));
}

/// `host`, equispaced or GLL, written on `comm` as Gmsh and VTK files and read back. The files
/// hold equispaced nodes, so they must describe the cells of the equispaced `host` on one rank.
fn io_roundtrip<F: Real, C: Comm>(comm: &C, dir: &Path, host: &HostMesh, family: NodeFamily) {
    let client = native();
    let stem = format!("{:?}-{family:?}-{}", host.blocks[0].cell, name::<F>());
    let at = format!("{stem}, rank {} of {}", comm.rank(), comm.size());
    let path = |suffix: &str| dir.join(format!("{stem}{suffix}"));
    let mesh = host
        .with_node_family(family)
        .chunk(comm.rank(), comm.size())
        .builder::<F, D3, D3>(&client)
        .unwrap_or_else(|e| panic!("{at}: builder: {e}"))
        .ghosts(GhostMode::SharedFacet)
        .build_on(comm.clone())
        .unwrap_or_else(|e| panic!("{at}: build: {e}"));
    // The perturbation moves interior nodes only, so the box keeps its volume.
    check_read(&mesh, 1.0, &at);

    let gathered = path(".msh");
    gmsh::GmshWriter::new(&gathered)
        .write(&mesh)
        .unwrap_or_else(|e| panic!("{at}: Gmsh write: {e}"));
    VtkWriter::vtu(path(".vtu"))
        .origin_ids(true)
        .write(&mesh)
        .unwrap_or_else(|e| panic!("{at}: VTU write: {e}"));
    VtkWriter::pvtu(path("-parts.pvtu"))
        .origin_ids(true)
        .write(&mesh)
        .unwrap_or_else(|e| panic!("{at}: PVTU write: {e}"));
    comm.barrier();

    let options = GmshOptions::default().ghosts(GhostMode::SharedFacet);
    let read = gmsh::read::<F, C>(&client, comm.clone(), &gathered, options)
        .unwrap_or_else(|e| panic!("{at}: Gmsh read: {e}"));
    let read = VolumeMesh::<F, C>::try_from(read).expect("a volume mesh");
    check_read(&read, 1.0, &format!("{at}, read back"));
    if comm.rank() > 0 {
        return;
    }

    let serial: VolumeMesh<F> = host
        .chunk(0, 1)
        .builder(&client)
        .and_then(|b| b.build())
        .expect("one-rank build");
    let one_rank = path("-serial.msh");
    gmsh::GmshWriter::new(&one_rank).write(&serial).unwrap();
    VtkWriter::vtu(path("-serial.vtu"))
        .origin_ids(true)
        .write(&serial)
        .unwrap();
    let snapshot = |path: &Path| {
        let any = gmsh::read::<F, Serial>(&client, Serial, path, GmshOptions::default());
        io_parallel::snapshot_any(&any.expect("one-rank read"), true).expect("snapshot")
    };
    // Equispaced nodes are written as they are; GLL nodes are interpolated at the lattice.
    let nodal = &host.with_node_family(family).blocks[0];
    let lattice = lagrange_points(nodal.cell, nodal.degree, NodeFamily::Equispaced).unwrap();
    let scale = value_scale(nodal, &lattice);
    let gll = family == NodeFamily::Gll;
    io_parallel::assert_snapshot_within(
        &snapshot(&gathered),
        &snapshot(&one_rank),
        gll.then(|| reference::tolerance::<F>(scale)),
        &format!("{at}: the Gmsh file against the one-rank file"),
    );
    let want = vtu_cells(&[path("-serial.vtu")]);
    assert_eq!(want.len(), host.num_cells(), "{at}: cells");
    assert_same_cells::<F>(
        &vtu_cells(&[path(".vtu")]),
        &want,
        scale,
        &format!("{at}: VTU"),
    );
    let parts: Vec<_> = (0..comm.size())
        .map(|r| path(&format!("-parts_{r}.vtu")))
        .collect();
    assert_same_cells::<F>(&vtu_cells(&parts), &want, scale, &format!("{at}: PVTU"));
}

/// Every round trip on `comm`, with native launches only on every rank.
fn io_roundtrips<C: Comm>(comm: &C) {
    let dir = io_parallel::shared_dir(comm, "m25-round-trip");
    on_native(&format!("I/O on rank {}", comm.rank()), || {
        for cell in [Cell3::Tetrahedron, Cell3::Hexahedron] {
            let host = cube_box(cell, 2, 3).perturbed(0.03);
            for family in [NodeFamily::Equispaced, NodeFamily::Gll] {
                io_roundtrip::<f32, C>(comm, &dir, &host, family);
                io_roundtrip::<f64, C>(comm, &dir, &host, family);
            }
        }
        // Partitioned Gmsh files of the fixtures.
        io_parallel::partitioned_round_trip(comm, &native(), &dir);
    });
    io_parallel::remove_shared_dir(comm, &dir);
}

/// A5, without MPI. The bound on the peak memory needs one process per rank: the MPI target
/// `read_memory` checks it.
#[test]
fn native_distributed_io_roundtrip() {
    io_roundtrips(&Serial);
    for ranks in 1..=4 {
        run_thread_ranks(ranks, |comm| io_roundtrips(&comm));
    }
}
