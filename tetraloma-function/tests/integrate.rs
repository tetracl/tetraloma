//! M15 basis-integration acceptance tests A8 and A9
//! (docs/plans/M15.md; docs/design.md, section 29; ADR-0087).

use num_complex::Complex;
use tetraloma::{
    Cell2, Cell3, Continuity, D1, D2, D3, DeviceGrid, Dim, EmbeddedIn, Family, FieldScalar,
    FunctionFields, FunctionSpace, GhostMode, MapType, Mesh, NodeFamily, Op, OrientationRule,
    QuadRule, Real, TopoDim, Variant,
};
use tetraloma_device::Client;
use tetraloma_parallel::{CommDyn, CommExt};
use tetraloma_testing::{
    ThreadComm, cube_box, function_eval, interval_box, mixed_box, reference, sphere, square_box,
    test_client,
};

use crate::{bits, build_with_entities, ef, make_gf, run_real, synth};

/// Populates every chunk of `fields` with deterministic non-trivial values in tiled layout and
/// returns the plain `[block][cell][point][comp]` host copy in `f64`.
fn fill_fields<F: Real>(fields: &mut FunctionFields<F>, seed: u64) -> Vec<Vec<f64>> {
    let (comps, tile) = (fields.components(), fields.tile());
    let mut host_blocks = Vec::with_capacity(fields.num_blocks());
    for b in 0..fields.num_blocks() {
        let (nc, nq) = (fields.num_cells(b), fields.num_points(b));
        let vals = synth::<F>(nc * nq * comps, seed + (b as u64) * 97);
        for chunk in fields.block_mut(b) {
            let mut tiled = vec![F::narrow(0.0); chunk.data.len()];
            for lc in 0..chunk.num_cells {
                let gc = chunk.first_cell + lc;
                for q in 0..nq {
                    for k in 0..comps {
                        let dst = ((lc / tile) * nq * comps + q * comps + k) * tile + lc % tile;
                        tiled[dst] = vals[(gc * nq + q) * comps + k];
                    }
                }
            }
            chunk.data.write_host(&tiled).unwrap();
        }
        host_blocks.push(vals.into_iter().map(Real::widen).collect());
    }
    host_blocks
}

fn check_adjoint<F, T, TD, GD>(
    mesh: &Mesh<F, TD, GD>,
    rule: &QuadRule<F, TD>,
    fam: tetraloma_function::ElementFamily,
    cont: Continuity,
    bshape: &[usize],
    op: Op,
    seed: u64,
) where
    F: Real + FieldScalar<Real = F>,
    T: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let space = FunctionSpace::new(mesh, fam, cont, bshape).unwrap();
    let u = make_gf::<_, T>(&space, seed);
    let bu = u.evaluate(rule, op).unwrap();
    let comps = bu.components();
    let mut v = FunctionFields::uninit(mesh, rule, comps).unwrap();
    let v_host = fill_fields(&mut v, seed + 503);
    let btv = space
        .integrate_basis(rule, &v, op)
        .unwrap()
        .to_host()
        .unwrap();
    let u_host = u.coefficients().to_host().unwrap();
    let owned_len = space.index_map().num_owned() * space.block_size() * T::PARTS;

    let (mut lhs_re, mut lhs_im, mut bu_n2, mut v_n2, mut max_tol) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (b, cb) in mesh.cell_blocks().iter().enumerate() {
        let ps = rule.get(cb.cell).unwrap();
        let (nq, weights) = (ps.len(), ps.weights());
        let detj = reference::detj(mesh, b, ps.points()).unwrap();
        let bu_b = bu.to_host_cell_major(b).unwrap();
        max_tol =
            max_tol.max(function_eval::function_tolerance(&space, b, ps.points(), op).unwrap());
        for c in 0..cb.index_map.num_owned() {
            for q in 0..nq {
                let wj = weights[q] * detj[c * nq + q].abs();
                let base = (c * nq + q) * comps;
                if T::PARTS == 1 {
                    for k in 0..comps {
                        let (a, bv) = (bu_b[base + k].widen(), v_host[b][base + k]);
                        lhs_re += wj * a * bv;
                        bu_n2 += wj * a * a;
                        v_n2 += wj * bv * bv;
                    }
                } else {
                    debug_assert_eq!(T::PARTS, 2);
                    debug_assert_eq!(comps % 2, 0);
                    for k in (0..comps).step_by(2) {
                        let (ar, ai) = (bu_b[base + k].widen(), bu_b[base + k + 1].widen());
                        let (vr, vi) = (v_host[b][base + k], v_host[b][base + k + 1]);
                        // Hermitian inner product ⟨Bu, v⟩ = ∑ w_q |det J| (Bu)_k conj(v_k).
                        lhs_re += wj * (ar * vr + ai * vi);
                        lhs_im += wj * (ai * vr - ar * vi);
                        bu_n2 += wj * (ar * ar + ai * ai);
                        v_n2 += wj * (vr * vr + vi * vi);
                    }
                }
            }
        }
    }
    let (mut rhs_re, mut rhs_im, mut u_n2, mut btv_n2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    if T::PARTS == 1 {
        for i in 0..owned_len {
            let (ui, bi) = (u_host[i].widen(), btv[i].widen());
            rhs_re += ui * bi;
            u_n2 += ui * ui;
            btv_n2 += bi * bi;
        }
    } else {
        debug_assert_eq!(owned_len % 2, 0);
        for i in (0..owned_len).step_by(2) {
            let (ur, ui) = (u_host[i].widen(), u_host[i + 1].widen());
            let (br, bi) = (btv[i].widen(), btv[i + 1].widen());
            // Hermitian inner product ⟨u, Bᵀv⟩ = ∑ u_i conj((Bᵀv)_i).
            rhs_re += ur * br + ui * bi;
            rhs_im += ui * br - ur * bi;
            u_n2 += ur * ur + ui * ui;
            btv_n2 += br * br + bi * bi;
        }
    }
    let scale = lhs_re.hypot(lhs_im) + bu_n2.sqrt() * v_n2.sqrt() + u_n2.sqrt() * btv_n2.sqrt();
    let diff = (lhs_re - rhs_re).hypot(lhs_im - rhs_im);
    let tol = if size_of::<F>() == 8 { 1e-12 } else { max_tol };
    if fam.degree == 0 && op == Op::Grad {
        // Constant DG0 basis functions have identically zero gradient: B = 0 and Bᵀ = 0.
        assert_eq!(
            (lhs_re, lhs_im, rhs_re, rhs_im, bu_n2, btv_n2),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "A8 {fam:?} {cont:?} {bshape:?} {op:?} parts={}: DG0 Grad must vanish identically",
            T::PARTS
        );
    } else {
        if T::PARTS == 2 {
            assert!(
                lhs_im.abs() > 0.0,
                "A8 {fam:?} {cont:?} {bshape:?} {op:?}: expected non-zero complex imaginary part"
            );
        }
        assert!(
            lhs_re.is_finite()
                && lhs_im.is_finite()
                && rhs_re.is_finite()
                && rhs_im.is_finite()
                && scale.is_finite()
                && scale > 0.0
                && diff <= tol * scale,
            "A8 {fam:?} {cont:?} {bshape:?} {op:?} parts={}: lhs=({lhs_re:e},{lhs_im:e}) rhs=({rhs_re:e},{rhs_im:e}) diff={diff:e} scale={scale:e} tol={tol:e}",
            T::PARTS
        );
    }
}

/// M15 A8: `evaluate` and `integrate_basis` satisfy `⟨Bu, v⟩ = ⟨u, Bᵀv⟩` to section 16 tolerances
/// across all families (`p <= 6`, pyramids `p <= 3`), real and complex, `block_shape` `&[]`/`&[3]`,
/// on affine, curved and oriented surface meshes.
#[test]
fn evaluate_and_integrate_basis_adjoint_identity() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let q2 = build_with_entities::<F, D2, D2>(square_box(Cell2::Quadrilateral, 2, 1), client);
        let t2 = build_with_entities::<F, D2, D2>(
            square_box(Cell2::Triangle, 2, 2).perturbed(0.05),
            client,
        );
        let tet = build_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 1, 1), client);
        let hex = build_with_entities::<F, D3, D3>(
            cube_box(Cell3::Hexahedron, 1, 2).perturbed(0.04),
            client,
        );
        let pyr = build_with_entities::<F, D3, D3>(cube_box(Cell3::Pyramid, 1, 1), client);
        let mut surf =
            build_with_entities::<F, D2, D3>(sphere(0, 2).with_flipped_cells(7, 0.5), client);
        surf.orient(OrientationRule::Outward).unwrap();

        let (rq2, rt2, rtet, rhex, rpyr, rsurf) = (
            QuadRule::for_grid(&q2, 2).unwrap(),
            QuadRule::for_grid(&t2, 2).unwrap(),
            QuadRule::for_grid(&tet, 2).unwrap(),
            QuadRule::for_grid(&hex, 2).unwrap(),
            QuadRule::for_grid(&pyr, 2).unwrap(),
            QuadRule::for_grid(&surf, 2).unwrap(),
        );
        for p in 0..=6 {
            let lag_gll = ef(Family::Lagrange, p, Variant::Nodal(NodeFamily::Gll), None);
            let lag_l2 = ef(
                Family::Lagrange,
                p,
                Variant::Legendre,
                Some(MapType::L2Piola),
            );
            for op in [Op::Value, Op::Grad] {
                if p >= 1 {
                    check_adjoint::<F, F, _, _>(
                        &q2,
                        &rq2,
                        lag_gll,
                        Continuity::Continuous,
                        &[],
                        op,
                        10 + u64::from(p),
                    );
                    check_adjoint::<F, Complex<F>, _, _>(
                        &t2,
                        &rt2,
                        lag_gll,
                        Continuity::Continuous,
                        &[3],
                        op,
                        20 + u64::from(p),
                    );
                    check_adjoint::<F, F, _, _>(
                        &surf,
                        &rsurf,
                        lag_gll,
                        Continuity::Continuous,
                        &[],
                        op,
                        40 + u64::from(p),
                    );
                }
                check_adjoint::<F, F, _, _>(
                    &hex,
                    &rhex,
                    lag_gll,
                    Continuity::Discontinuous,
                    &[],
                    op,
                    30 + u64::from(p),
                );
            }
            check_adjoint::<F, F, _, _>(
                &t2,
                &rt2,
                lag_l2,
                Continuity::Discontinuous,
                &[],
                Op::Value,
                50 + u64::from(p),
            );
            check_adjoint::<F, Complex<F>, _, _>(
                &surf,
                &rsurf,
                lag_l2,
                Continuity::Discontinuous,
                &[],
                Op::Value,
                60 + u64::from(p),
            );
            if p >= 1 {
                let n1 = ef(Family::N1curl, p, Variant::Legendre, None);
                let rt = ef(Family::RaviartThomas, p, Variant::Legendre, None);
                for op in [Op::Value, Op::Curl] {
                    check_adjoint::<F, F, _, _>(
                        &q2,
                        &rq2,
                        n1,
                        Continuity::Continuous,
                        &[],
                        op,
                        65 + u64::from(p),
                    );
                    check_adjoint::<F, F, _, _>(
                        &tet,
                        &rtet,
                        n1,
                        Continuity::Continuous,
                        &[],
                        op,
                        70 + u64::from(p),
                    );
                    check_adjoint::<F, Complex<F>, _, _>(
                        &hex,
                        &rhex,
                        n1,
                        Continuity::Continuous,
                        &[],
                        op,
                        75 + u64::from(p),
                    );
                    check_adjoint::<F, Complex<F>, _, _>(
                        &surf,
                        &rsurf,
                        n1,
                        Continuity::Continuous,
                        &[],
                        op,
                        80 + u64::from(p),
                    );
                }
                for op in [Op::Value, Op::Div] {
                    check_adjoint::<F, F, _, _>(
                        &q2,
                        &rq2,
                        rt,
                        Continuity::Continuous,
                        &[],
                        op,
                        85 + u64::from(p),
                    );
                    check_adjoint::<F, F, _, _>(
                        &tet,
                        &rtet,
                        rt,
                        Continuity::Continuous,
                        &[],
                        op,
                        90 + u64::from(p),
                    );
                    check_adjoint::<F, Complex<F>, _, _>(
                        &hex,
                        &rhex,
                        rt,
                        Continuity::Continuous,
                        &[],
                        op,
                        95 + u64::from(p),
                    );
                    check_adjoint::<F, Complex<F>, _, _>(
                        &surf,
                        &rsurf,
                        rt,
                        Continuity::Continuous,
                        &[],
                        op,
                        100 + u64::from(p),
                    );
                }
            }
            if p <= 3 {
                let lag_eq = ef(
                    Family::Lagrange,
                    p,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                );
                let cont = if p == 0 {
                    Continuity::Discontinuous
                } else {
                    Continuity::Continuous
                };
                for op in [Op::Value, Op::Grad] {
                    check_adjoint::<F, F, _, _>(
                        &pyr,
                        &rpyr,
                        lag_eq,
                        cont,
                        &[],
                        op,
                        110 + u64::from(p),
                    );
                }
            }
        }
    }
    run_real!(run);
}

fn ones_fields<G: DeviceGrid>(grid: &G, rule: &QuadRule<G::F, G::TD>) -> FunctionFields<G::F> {
    let mut ones = FunctionFields::uninit(grid, rule, 1).unwrap();
    for b in 0..ones.num_blocks() {
        for chunk in ones.block_mut(b) {
            chunk
                .data
                .write_host(&vec![G::F::narrow(1.0); chunk.data.len()])
                .unwrap();
        }
    }
    ones
}

fn check_measure_sum<F, TD, GD>(mesh: &Mesh<F, TD, GD>, max_p: u32, has_gll: bool, q_deg: u32)
where
    F: Real + FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let rule = QuadRule::for_grid(mesh, q_deg).unwrap();
    let want = mesh.measure(q_deg).unwrap();
    let tol = reference::tolerance::<F>(1.0);
    let ones = ones_fields(mesh, &rule);
    for p in 1..=max_p {
        for nf in [NodeFamily::Equispaced, NodeFamily::Gll] {
            if nf == NodeFamily::Gll && !has_gll {
                continue;
            }
            for cont in [Continuity::Continuous, Continuity::Discontinuous] {
                let sp = FunctionSpace::new(
                    mesh,
                    ef(Family::Lagrange, p, Variant::Nodal(nf), None),
                    cont,
                    &[],
                )
                .unwrap();
                let b = sp
                    .integrate_basis(&rule, &ones, Op::Value)
                    .unwrap()
                    .to_host()
                    .unwrap();
                let owned = sp.index_map().num_owned();
                let sum: f64 = b[..owned].iter().copied().map(Real::widen).sum();
                assert!(
                    (sum - want).abs() <= tol * want.max(1.0),
                    "A9 p={p} {nf:?} {cont:?}: sum={sum:.15e} measure={want:.15e}"
                );
            }
        }
    }
}

/// M15 A9: the sum over all owned DOFs of `integrate_basis` of constant `1` with `Op::Value` and
/// nodal `Lagrange_p` equals `mesh.measure` to `10^-12` in `f64` (`10^-5` in `f32`) for `p = 1..=4`,
/// on serial and `ThreadComm` 1–4 rank meshes.
#[test]
fn integrate_basis_of_one_equals_measure() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client) {
        let m1 = build_with_entities::<F, D1, D1>(interval_box(3, 2).perturbed(0.05), client);
        let m2 = build_with_entities::<F, D2, D2>(
            square_box(Cell2::Quadrilateral, 2, 2).perturbed(0.05),
            client,
        );
        let m3 = build_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 2, 1), client);
        let mix = build_with_entities::<F, D3, D3>(mixed_box(1, 1), client);
        let surf = build_with_entities::<F, D2, D3>(sphere(0, 2), client);
        check_measure_sum(&m1, 4, true, 4);
        check_measure_sum(&m2, 4, true, 4);
        check_measure_sum(&m3, 4, true, 4);
        check_measure_sum(&mix, 3, false, 4);
        check_measure_sum(&surf, 4, true, 4);

        let host = square_box(Cell2::Triangle, 3, 1);
        let tol = reference::tolerance::<F>(1.0);
        for ranks in 1..=4 {
            ThreadComm::run(ranks, |comm| {
                let c = test_client();
                let mut chunk = host.chunk(comm.rank(), comm.size());
                chunk.tags.clear();
                chunk.tag_names.clear();
                let mut mesh = chunk
                    .builder::<F, D2, D2>(&c)
                    .unwrap()
                    .ghosts(GhostMode::SharedFacet)
                    .build_on(comm.clone())
                    .unwrap();
                mesh.create_entities(1).unwrap();
                let rule = QuadRule::for_grid(&mesh, 4).unwrap();
                let want = mesh.measure(4).unwrap();
                let ones = ones_fields(&mesh, &rule);
                let sp = FunctionSpace::new(
                    &mesh,
                    ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                    Continuity::Continuous,
                    &[],
                )
                .unwrap();
                let out = sp
                    .integrate_basis(&rule, &ones, Op::Value)
                    .unwrap()
                    .to_host()
                    .unwrap();
                let owned = sp.index_map().num_owned();
                assert!(
                    bits(&out[owned..]).iter().all(|&w| w == 0),
                    "ghosts not zeroed"
                );
                let local: f64 = out[..owned].iter().copied().map(Real::widen).sum();
                let global = comm.sum(local);
                assert!(
                    (global - want).abs() <= tol * want.max(1.0),
                    "A9 ranks={ranks}: {global} vs {want}"
                );
            });
        }
    }
    run_real!(run);
}
