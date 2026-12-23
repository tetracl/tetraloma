//! Geometric factors (M3 T14–T15): K·J = I for all six (TD, GD) pairs, det J of affine cells
//! is constant and matches the host, and the facet normals of affine cells are their
//! transformed reference normals.

use tetraloma::prelude::*;
use tetraloma::{FieldShape, QuadField};
use tetraloma_device::Client;
use tetraloma_device::KernelKind;
use tetraloma_testing::{HostMesh, TOL_F32, TOL_F64};

fn tol<F: Real>() -> f64 {
    if size_of::<F>() == 4 {
        TOL_F32
    } else {
        TOL_F64
    }
}

/// A field read back as flat f64 values, [cell][point][component].
fn flat<F: Real, S: FieldShape>(field: &QuadField<F, S>) -> Vec<f64> {
    let host = field.to_host_cell_major().unwrap();
    assert_eq!(size_of::<S::Host<F>>(), S::LEN * size_of::<F>());
    // SAFETY: the host value of every tetraloma shape is an array of exactly S::LEN values of F
    // (checked by size), so the vector holds host.len() · LEN initialised values of F.
    let values =
        unsafe { core::slice::from_raw_parts(host.as_ptr().cast::<F>(), host.len() * S::LEN) };
    values.iter().map(|x| x.widen()).collect()
}

/// `h` (gdim 1) lifted onto a smooth curve in `gdim` dimensions.
fn lift(h: &HostMesh, gdim: usize) -> HostMesh {
    let pi = std::f64::consts::PI;
    let nodes = h
        .nodes
        .iter()
        .flat_map(|&x| {
            let mut p = vec![x, 0.2 * (pi * x).sin()];
            if gdim == 3 {
                p.push(0.1 * (pi * x).cos());
            }
            p
        })
        .collect();
    HostMesh {
        gdim,
        nodes,
        ..h.clone()
    }
}

/// K·J = I (TD × TD) at every point of every block, and the det J field equals the host
/// pseudo-determinant of the J field.
fn check_kj<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    client: &Client,
    h: &HostMesh,
    what: &str,
) {
    let mesh = h.build::<F, TD, GD>(client).unwrap();
    let rule = QuadRule::for_grid(&mesh, 4).unwrap();
    let (td, gd) = (TD::N, GD::N);
    let j = mesh.jacobians(&rule).unwrap();
    let k = mesh.pseudo_inverse_jacobians(&rule).unwrap();
    let d = mesh.detj(&rule).unwrap();
    for b in 0..mesh.cell_blocks().len() {
        let (jv, kv, dv) = (flat(&j.blocks[b]), flat(&k.blocks[b]), flat(&d.blocks[b]));
        let n = td * gd;
        assert_eq!(jv.len(), kv.len());
        for (p, (jp, kp)) in jv.chunks_exact(n).zip(kv.chunks_exact(n)).enumerate() {
            for t in 0..td {
                for s in 0..td {
                    // (K J)(t, s) = Σ_g K(t, g) J(g, s); K(t, g) at g·TD + t, J(g, s) at s·GD + g.
                    let x: f64 = (0..gd).map(|g| kp[g * td + t] * jp[s * gd + g]).sum();
                    let want = if t == s { 1.0 } else { 0.0 };
                    assert!(
                        (x - want).abs() <= tol::<F>(),
                        "{what}: (KJ)({t},{s}) = {x} at point {p}"
                    );
                }
            }
            let host = host_detj(jp, td, gd);
            assert!(
                (dv[p] - host).abs() <= tol::<F>() * host.abs(),
                "{what}: det J {} vs {host} at point {p}",
                dv[p]
            );
        }
    }
}

/// det J, or the pseudo-determinant, of a column-major gdim × tdim matrix in f64.
fn host_detj(j: &[f64], td: usize, gd: usize) -> f64 {
    let col = |d: usize| &j[d * gd..(d + 1) * gd];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    match (td, gd) {
        (1, 1) => j[0],
        (2, 2) => j[0] * j[3] - j[2] * j[1],
        (3, 3) => {
            let m = |g: usize, d: usize| j[d * 3 + g];
            m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
                - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
                + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0))
        }
        (1, _) => dot(col(0), col(0)).sqrt(),
        _ => {
            let (a, b, c) = (
                dot(col(0), col(0)),
                dot(col(0), col(1)),
                dot(col(1), col(1)),
            );
            (a * c - b * b).sqrt()
        }
    }
}

fn kj_all<F: Real>(client: &Client) {
    use tetraloma_testing::*;
    let curve = interval_box(5, 3).perturbed(0.05);
    check_kj::<F, D1, D1>(client, &curve, "interval");
    check_kj::<F, D1, D2>(client, &lift(&curve, 2), "curve in 2D");
    check_kj::<F, D1, D3>(client, &lift(&curve, 3), "curve in 3D");
    check_kj::<F, D2, D2>(
        client,
        &square_box(Cell2::Quadrilateral, 3, 2).perturbed(0.05),
        "quadrilaterals",
    );
    check_kj::<F, D2, D2>(
        client,
        &square_box(Cell2::Triangle, 3, 3).perturbed(0.05),
        "triangles",
    );
    check_kj::<F, D2, D3>(client, &mixed_surface(1, 2), "mixed surface");
    check_kj::<F, D3, D3>(client, &mixed_box(2, 2).perturbed(0.05), "mixed box");
    check_kj::<F, D3, D3>(
        client,
        &cube_box(Cell3::Prism, 2, 2).perturbed(0.05),
        "prisms",
    );
}

#[test]
fn k_times_j_is_the_identity_for_all_six_pairs() {
    let client = tetraloma_testing::test_client();
    kj_all::<f32>(&client);
    if tetraloma_testing::supports::<f64>(&client) {
        kj_all::<f64>(&client);
    }
}

/// On affine (P1, unperturbed) cells, det J is the same at every point of a cell, bitwise:
/// the derivative tabulation of P1 elements does not depend on the point.
#[test]
fn detj_of_affine_cells_is_constant() {
    use tetraloma_testing::*;
    let client = tetraloma_testing::test_client();
    let check = |values: Vec<f64>, q: usize, what: &str| {
        for (c, cell) in values.chunks_exact(q).enumerate() {
            assert!(
                cell.iter().all(|&x| x == cell[0] && x > 0.0),
                "{what}: cell {c}: {cell:?}"
            );
        }
    };
    let mesh = mixed_box(2, 1).build::<f32, D3, D3>(&client).unwrap();
    let rule = QuadRule::for_grid(&mesh, 3).unwrap();
    let d = mesh.detj(&rule).unwrap();
    for (b, block) in mesh.cell_blocks().iter().enumerate() {
        if block.cell == Cell3::Pyramid {
            continue; // the P1 pyramid basis is rational; its affine cells still have constant det J
        }
        check(
            flat(&d.blocks[b]),
            rule.get(block.cell).unwrap().len(),
            "mixed box",
        );
    }
    let mesh = square_box(Cell2::Triangle, 3, 1)
        .build::<f32, D2, D2>(&client)
        .unwrap();
    let rule = QuadRule::for_grid(&mesh, 4).unwrap();
    check(
        flat(&mesh.detj(&rule).unwrap().blocks[0]),
        rule.get(Cell2::Triangle).unwrap().len(),
        "triangles",
    );
}

/// Facet normals of affine cells are their transformed reference normals: Kᵀ n_ref / |Kᵀ n_ref|
/// with K constant on the cell. On axis-aligned boxes they are the reference normals; on the
/// mixed box they equal Kᵀ n_ref / |Kᵀ n_ref| with K from the pseudo-inverse field.
#[test]
fn facet_normals_of_affine_cells_are_transformed_reference_normals() {
    use tetraloma_testing::*;
    let client = tetraloma_testing::test_client();
    // Axis-aligned hexahedra and quadrilaterals: n = n_ref.
    let mesh = cube_box(Cell3::Hexahedron, 2, 1)
        .build::<f32, D3, D3>(&client)
        .unwrap();
    let rule = FacetQuadRule::for_grid(&mesh, 2).unwrap();
    let fps = rule.get(Cell3::Hexahedron).unwrap();
    let n = flat(&mesh.facet_normals(&rule).unwrap().blocks[0]);
    let q = fps.points().len();
    for (c, cell) in n.chunks_exact(q * 3).enumerate() {
        for p in 0..q {
            for (g, &want) in fps.reference_normal(p).iter().enumerate() {
                assert!(
                    (cell[p * 3 + g] - want).abs() < 1e-6,
                    "hexahedron {c}, point {p}"
                );
            }
        }
    }
    // The mixed box: K from the pseudo-inverse field at the facet points.
    let h = mixed_box(2, 1);
    let mesh = h
        .build::<f64, D3, D3>(&tetraloma_testing::cpu_client())
        .unwrap();
    let rule = FacetQuadRule::for_grid(&mesh, 2).unwrap();
    let normals = mesh.facet_normals(&rule).unwrap();
    for (b, block) in mesh.cell_blocks().iter().enumerate() {
        let fps = rule.get(block.cell).unwrap();
        let q = fps.points().len();
        let k = flat(&tetraloma::pseudo_inverse_block(&mesh, b, fps.points()).unwrap());
        let n = flat(&normals.blocks[b]);
        for (c, (nc, kc)) in n.chunks_exact(q * 3).zip(k.chunks_exact(q * 9)).enumerate() {
            for p in 0..q {
                let r = fps.reference_normal(p);
                let m: Vec<f64> = (0..3)
                    .map(|g| (0..3).map(|t| kc[p * 9 + g * 3 + t] * r[t]).sum())
                    .collect();
                let len = m.iter().map(|x| x * x).sum::<f64>().sqrt();
                for g in 0..3 {
                    assert!(
                        (nc[p * 3 + g] - m[g] / len).abs() < 1e-12,
                        "{:?} {c}, point {p}",
                        block.cell
                    );
                }
                let unit: f64 = (0..3).map(|g| nc[p * 3 + g] * nc[p * 3 + g]).sum();
                assert!((unit - 1.0).abs() < 1e-12);
            }
        }
    }
}

/// `measure` plans its per-cell and per-block sums as `Scalar` (m8); only the E-vector and the
/// factor kernels plan under candidate families.
#[test]
fn measure_plans_its_sums_as_scalar() {
    let client = tetraloma_testing::test_client();
    let mesh = tetraloma_testing::square_box(Cell2::Triangle, 3, 2)
        .build::<f32, D2, D2>(&client)
        .unwrap();
    let (area, plans) = tetraloma_device::testing::record_plans(|| mesh.measure(4).unwrap());
    assert!((area - 1.0).abs() < 1e-5);
    let mut kinds = Vec::new();
    for (k, _) in &plans {
        if !kinds.contains(k) {
            kinds.push(*k);
        }
    }
    assert_eq!(
        kinds,
        [
            KernelKind::EVector,
            KernelKind::GeomFactors,
            KernelKind::Scalar
        ]
    );
}

/// The raw buffers of a quantity, as bits.
type Bits = Vec<(String, Vec<u64>)>;

/// Every native result of T1 on `client`: the E-vector, the factors under `loops` and `sumfact`,
/// the equispaced nodes and the measure of `boxes[i]`³ boxes of each cell type. The unperturbed boxes have exact zeros in
/// J, so the signs of zero count too.
fn native_bits<F: Real>(client: &Client, boxes: [usize; 3]) -> Bits {
    use tetraloma_geometry::testing::{Strategy, StrategyFamily, StrategyOverride, with_strategy};

    fn bits<F: Real>(values: &[F]) -> Vec<u64> {
        values.iter().map(|v| v.widen().to_bits()).collect()
    }
    fn field<F: Real, S: FieldShape>(f: &BlockFields<F, S>) -> Vec<u64> {
        f.blocks
            .iter()
            .flat_map(|b| flat(b))
            .map(f64::to_bits)
            .collect()
    }
    fn factors<R>(s: Strategy, f: impl FnOnce() -> R) -> R {
        use StrategyFamily::*;
        let s = StrategyOverride::Fixed(s);
        with_strategy(Points, s, || {
            with_strategy(Jacobian, s, || {
                with_strategy(FacetNormals, s, || with_strategy(Normals, s, f))
            })
        })
    }

    let mut out = Bits::new();
    let cells = [Cell3::Tetrahedron, Cell3::Hexahedron, Cell3::Prism];
    for (cell, n) in cells.into_iter().zip(boxes) {
        for shift in [0.0, 0.05] {
            let mesh = tetraloma_testing::cube_box(cell, n, 2)
                .perturbed(shift)
                .with_node_family(NodeFamily::Gll)
                .build::<F, D3, D3>(client)
                .unwrap();
            let rule = QuadRule::for_grid(&mesh, 3).unwrap();
            let facets = tetraloma::FacetQuadRule::for_grid(&mesh, 3).unwrap();
            let what = format!("{cell:?} {shift}");
            for chunk in mesh.evector(0).unwrap().chunks() {
                let cells = chunk.data.to_host().unwrap();
                let stride = chunk
                    .num_cells
                    .next_multiple_of(tetraloma_device::VECTOR_PAD);
                for c in 0..chunk.num_cells {
                    let row: Vec<F> = cells[c..].iter().step_by(stride).copied().collect();
                    out.push((
                        format!("E-vector of {what}, {}", chunk.first_cell + c),
                        bits(&row),
                    ));
                }
            }
            for s in [Strategy::Loops, Strategy::SumFactorised] {
                factors(s, || {
                    let mut put = |name: &str, v| out.push((format!("{name} of {what}, {s:?}"), v));
                    put("X", field(&mesh.physical_points(&rule).unwrap()));
                    put("J", field(&mesh.jacobians(&rule).unwrap()));
                    put("det J", field(&mesh.detj(&rule).unwrap()));
                    put("K", field(&mesh.pseudo_inverse_jacobians(&rule).unwrap()));
                    put(
                        "facet normals",
                        field(&mesh.facet_normals(&facets).unwrap()),
                    );
                    put("measure", vec![mesh.measure(3).unwrap().to_bits()]);
                });
            }
            let nodes = tetraloma_geometry::equispaced_nodes(&mesh).unwrap();
            out.push((
                format!("equispaced nodes of {what}"),
                bits(&nodes.to_host().unwrap()),
            ));
        }
    }
    let mesh = tetraloma_testing::mixed_surface(1, 2)
        .build::<F, D2, D3>(client)
        .unwrap();
    for block in mesh.cell_blocks() {
        let flags: Vec<u32> = (0..block.index_map.num_local() as u32).collect();
        block.flags.share().write_host(&flags).unwrap();
    }
    let rule = QuadRule::for_grid(&mesh, 3).unwrap();
    for s in [Strategy::Loops, Strategy::SumFactorised] {
        let n = factors(s, || mesh.normals(&rule).unwrap());
        out.push((format!("normals of a surface, {s:?}"), field(&n)));
    }
    let curve = tetraloma_testing::interval_box(20, 2);
    let mesh = lift(&curve, 2).build::<F, D1, D2>(client).unwrap();
    let rule = QuadRule::for_grid(&mesh, 3).unwrap();
    out.push((
        "normals of a curve".into(),
        field(&mesh.normals(&rule).unwrap()),
    ));
    out
}

/// Native results are bitwise equal at one lane and the widest registers, in tiles of 1 and 16, on
/// 1, 2, 4 and all threads, and with fields and E-vectors in several chunks.
#[test]
fn native_results_do_not_depend_on_width_threads_or_chunks() {
    native_results_are_invariant::<f32>();
    native_results_are_invariant::<f64>();
}

fn native_results_are_invariant<F: Real>() {
    use tetraloma_device::VectorSizeOverride::{Scalar, Widest};
    use tetraloma_device::testing::{
        record_backend_launches, with_cpu_block_bytes, with_properties, with_quad_tile,
        with_vector_size,
    };

    let run = |client: &Client, boxes, vector, tile| {
        let (bits, counts) = record_backend_launches(|| {
            with_cpu_block_bytes(4096, || {
                with_vector_size(vector, || {
                    with_quad_tile(tile, || native_bits::<F>(client, boxes))
                })
            })
        });
        assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");
        bits
    };
    let compare = |got: &Bits, want: &Bits, what: &str| {
        assert_eq!(got.len(), want.len(), "{what}");
        for ((name, got), (_, want)) in got.iter().zip(want) {
            let scalar = std::any::type_name::<F>();
            assert!(got == want, "{name} differs: {what}, {scalar}");
        }
    };
    // Tiles, registers and their tails: 48, 27 and 54 cells.
    let few = [2, 3, 3];
    let one = Client::cpu_with_threads(1).unwrap();
    let want = run(&one, few, Scalar, 1);
    for (vector, tile) in [(Scalar, 16), (Widest, 1), (Widest, 4), (Widest, 16)] {
        let what = format!("{vector:?}, tile {tile}");
        compare(&run(&one, few, vector, tile), &want, &what);
    }
    // Just too small for the E-vector of 27 hexahedra, padded to 32.
    let mut props = (*tetraloma_device::device_properties(&one)).clone();
    props.memory.max_page_size = (27 * 3 * 32 * size_of::<F>() - 1) as u64;
    let chunked = with_properties(props, || {
        let mesh = tetraloma_testing::cube_box(Cell3::Hexahedron, 3, 2)
            .build::<F, D3, D3>(&one)
            .unwrap();
        assert!(mesh.evector(0).unwrap().chunks().len() > 1);
        run(&one, few, Widest, 16)
    });
    compare(&chunked, &want, "several chunks");
    // More cells than the 1024 (f32) or 512 (f64) of one worker block.
    let many = [6, 11, 9];
    let want = run(&one, many, Widest, 16);
    let all = Client::cpu().unwrap();
    let some = [2, 4].map(|t| Client::cpu_with_threads(t).unwrap());
    for client in some.iter().chain([&all]) {
        compare(&run(client, many, Widest, 16), &want, "threads");
    }
}
