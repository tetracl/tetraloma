//! M15 strategy acceptance tests A12 and A13
//! (docs/plans/M15.md; docs/design.md, section 29; ADR-0087).

use num_complex::Complex;
use tetraloma::{
    Cell2, Cell3, Continuity, D1, D2, D3, DeviceGrid, Dim, EmbeddedIn, Family, FieldScalar,
    FunctionSpace, Mesh, NodeFamily, Op, QuadRule, Real, TopoDim, Variant,
};
use tetraloma_device::Client;
use tetraloma_device::testing::{with_properties, with_vector_size};
use tetraloma_device::{VECTOR_PAD, VectorPolicy, VectorSizeOverride};
use tetraloma_function::testing::{
    FunctionStrategyFamily, Strategy, StrategyOverride, record_strategies, with_strategy,
};
use tetraloma_testing::{bitwise_device, cube_box, function_eval, interval_box, square_box};

use crate::{assert_close, bits, build_with_entities, ef, make_gf, run_real, runs_as, widen};

const M15_STRATEGIES: [Strategy; 4] = [
    Strategy::Direct,
    Strategy::Loops,
    Strategy::Shared,
    Strategy::Cooperative,
];

fn eval_with_strategy<F, T, TD, GD>(
    u: &tetraloma_function::GridFunction<'_, Mesh<F, TD, GD>, T>,
    rule: &QuadRule<F, TD>,
    op: Op,
    s: Strategy,
) -> (
    tetraloma_function::FunctionFields<F>,
    Vec<(FunctionStrategyFamily, Strategy)>,
)
where
    F: Real + FieldScalar<Real = F>,
    T: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let fam = if T::PARTS == 1 {
        FunctionStrategyFamily::FunctionEval
    } else {
        FunctionStrategyFamily::FunctionEvalComplex
    };
    record_strategies(|| {
        with_strategy(fam, StrategyOverride::Fixed(s), || {
            u.evaluate(rule, op).unwrap()
        })
    })
}

fn check_a12_case<F, T>(
    client: &Client,
    fam: tetraloma_function::ElementFamily,
    op: Op,
    q_deg: u32,
    max_geom_comps: usize,
) where
    F: Real + FieldScalar<Real = F>,
    T: FieldScalar<Real = F>,
{
    let tile = VectorPolicy::for_client(client).quad_tile(size_of::<F>());
    let tmp = build_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 1, 1), client);
    let tmp_sp = FunctionSpace::new(&tmp, fam, Continuity::Continuous, &[]).unwrap();
    let dim = tmp_sp.dofmap(0).element.dim();
    let nq = QuadRule::for_grid(&tmp, q_deg)
        .unwrap()
        .get(Cell3::Tetrahedron)
        .unwrap()
        .len();
    let mt = fam
        .map
        .unwrap_or_else(|| tmp_sp.dofmap(0).element.map_type());
    let out_comps = function_eval::op_value_size(mt, op, 3, 3).unwrap() * T::PARTS;
    let out_per_cell = nq * out_comps;
    // `FunctionGather` aligns `FunctionEVector` chunks to `VECTOR_PAD` (16 cells), while
    // `QuadField`/`FunctionFields` align to `tile` (4 on CPU, 16 on GPU). Size the page to hold at
    // least one whole aligned chunk of every buffer.
    let e_elems = VECTOR_PAD * dim * T::PARTS;
    let field_elems = tile * out_per_cell.max(nq * max_geom_comps);
    let elems = e_elems.max(field_elems).next_multiple_of(VECTOR_PAD);
    let out_per_chunk = (elems / out_per_cell / tile) * tile;
    assert!(out_per_chunk >= tile, "A12 chunk size underflow");
    assert!(
        elems / (dim * T::PARTS) / VECTOR_PAD >= 1,
        "A12 page too small for one FunctionEVector chunk"
    );
    let need_cells = 6 * out_per_chunk + 1;
    let n_box = (1usize..).find(|&n| 6 * n * n * n >= need_cells).unwrap();
    let mesh = build_with_entities::<F, D3, D3>(
        cube_box(Cell3::Tetrahedron, n_box, 1).first_cells(need_cells),
        client,
    );
    let rule = QuadRule::for_grid(&mesh, q_deg).unwrap();
    let space = FunctionSpace::new(&mesh, fam, Continuity::Continuous, &[]).unwrap();
    let u = make_gf::<_, T>(&space, 131 + T::PARTS as u64);
    let pts = rule.get(Cell3::Tetrahedron).unwrap().points();
    let tol = function_eval::function_tolerance(&space, 0, pts, op).unwrap();
    let mut props7 = (*tetraloma_device::device_properties(client)).clone();
    props7.memory.max_page_size = (elems * size_of::<F>()) as u64;
    let eval_fam = if T::PARTS == 1 {
        FunctionStrategyFamily::FunctionEval
    } else {
        FunctionStrategyFamily::FunctionEvalComplex
    };
    let bw = bitwise_device();
    for s in M15_STRATEGIES {
        let (f1, ran1) = with_vector_size(VectorSizeOverride::Scalar, || {
            eval_with_strategy(&u, &rule, op, s)
        });
        assert_eq!(f1.block(0).len(), 1, "expected 1 chunk");
        assert!(
            ran1.contains(&(eval_fam, runs_as(client, s))),
            "{s:?}: {ran1:?}"
        );
        let (fw, _) = with_vector_size(VectorSizeOverride::Widest, || {
            eval_with_strategy(&u, &rule, op, s)
        });
        let (f7, ran7) = with_properties(props7.clone(), || {
            with_vector_size(VectorSizeOverride::Widest, || {
                eval_with_strategy(&u, &rule, op, s)
            })
        });
        assert_eq!(f7.block(0).len(), 7, "expected 7 chunks for {s:?}");
        assert!(
            ran7.contains(&(eval_fam, runs_as(client, s))),
            "7-chunk {s:?}: {ran7:?}"
        );
        let (h1, hw, h7) = (
            f1.to_host_cell_major(0).unwrap(),
            fw.to_host_cell_major(0).unwrap(),
            f7.to_host_cell_major(0).unwrap(),
        );
        if bw {
            assert_eq!(bits(&h1), bits(&hw), "A12 scalar vs widest {s:?} {fam:?}");
            assert_eq!(bits(&h1), bits(&h7), "A12 1 vs 7 chunks {s:?} {fam:?}");
        } else {
            assert_close(&format!("A12 vec {s:?}"), &widen(&h1), &widen(&hw), tol);
            assert_close(&format!("A12 chunks {s:?}"), &widen(&h1), &widen(&h7), tol);
        }
    }
}

/// M15 A12: evaluation is bitwise identical with 1 and 7 chunks and at vector sizes `Scalar` and
/// `Widest` on the CPU backend (and within section 16 tolerances on GPUs) for every M15 strategy,
/// real and complex, including tetrahedral dense transforms.
#[test]
fn evaluation_bitwise_across_chunks_and_vector_sizes() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let lag2 = ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None);
        let lag3 = ef(Family::Lagrange, 3, Variant::Nodal(NodeFamily::Gll), None);
        let n1_2 = ef(Family::N1curl, 2, Variant::Legendre, None);
        check_a12_case::<F, F>(client, lag2, Op::Value, 4, 0);
        check_a12_case::<F, Complex<F>>(client, lag3, Op::Value, 4, 0);
        check_a12_case::<F, F>(client, n1_2, Op::Value, 2, 9);
        check_a12_case::<F, Complex<F>>(client, n1_2, Op::Value, 2, 9);
    }
    run_real!(run);
}

fn check_a13_mesh<F, TD, GD>(mesh: &Mesh<F, TD, GD>, max_p: u32, gll: bool, has_vec: bool)
where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
{
    let rule = QuadRule::for_grid(mesh, 2).unwrap();
    let var = if gll {
        Variant::Nodal(NodeFamily::Gll)
    } else {
        Variant::Nodal(NodeFamily::Equispaced)
    };
    let mut specs: Vec<(Family, Variant, [Op; 2])> =
        vec![(Family::Lagrange, var, [Op::Value, Op::Grad])];
    if has_vec {
        specs.push((Family::N1curl, Variant::Legendre, [Op::Value, Op::Curl]));
        specs.push((
            Family::RaviartThomas,
            Variant::Legendre,
            [Op::Value, Op::Div],
        ));
    }
    for p in 1..=max_p {
        let strats: &[Strategy] = if p <= 4 {
            &M15_STRATEGIES
        } else {
            &M15_STRATEGIES[1..]
        };
        for &(family, variant, ops) in &specs {
            let sp = FunctionSpace::new(
                mesh,
                ef(family, p, variant, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let ur = make_gf::<_, F>(&sp, 200 + u64::from(p));
            let uc = make_gf::<_, Complex<F>>(&sp, 300 + u64::from(p));
            let ps = rule.get(mesh.cell_blocks()[0].cell).unwrap();
            let pts = ps.points();
            let (dim, vs) = (
                sp.dofmap(0).element.dim(),
                sp.dofmap(0).element.reference_value_size(),
            );
            for op in ops {
                let tol = function_eval::function_tolerance(&sp, 0, pts, op).unwrap();
                let tab_len = (1 + usize::from(op != Op::Value) * TD::N) * ps.len() * dim * vs;
                let want_r: Vec<f64> = eval_with_strategy(&ur, &rule, op, Strategy::Loops)
                    .0
                    .to_host_cell_major(0)
                    .unwrap()
                    .into_iter()
                    .map(Real::widen)
                    .collect();
                let want_c: Vec<f64> = eval_with_strategy(&uc, &rule, op, Strategy::Loops)
                    .0
                    .to_host_cell_major(0)
                    .unwrap()
                    .into_iter()
                    .map(Real::widen)
                    .collect();
                for &s in strats {
                    if s == Strategy::Loops {
                        continue;
                    }
                    let (fr, ran_r) = eval_with_strategy(&ur, &rule, op, s);
                    let (fc, ran_c) = eval_with_strategy(&uc, &rule, op, s);
                    let must_run = match s {
                        Strategy::Direct => true,
                        Strategy::Cooperative => {
                            tetraloma_geometry::coop::fits(mesh.client(), size_of::<F>())
                        }
                        Strategy::Shared => tetraloma_geometry::shared_mem::fits(
                            mesh.client(),
                            tab_len,
                            size_of::<F>(),
                        ),
                        _ => unreachable!(),
                    };
                    if must_run {
                        let s = runs_as(mesh.client(), s);
                        assert!(
                            ran_r.contains(&(FunctionStrategyFamily::FunctionEval, s)),
                            "p={p} {family:?} {op:?} {s:?}: {ran_r:?}"
                        );
                        assert!(
                            ran_c.contains(&(FunctionStrategyFamily::FunctionEvalComplex, s)),
                            "p={p} {family:?} {op:?} {s:?}: {ran_c:?}"
                        );
                    } else {
                        assert!(
                            ran_r.contains(&(FunctionStrategyFamily::FunctionEval, s))
                                || ran_r.contains(&(
                                    FunctionStrategyFamily::FunctionEval,
                                    Strategy::Loops
                                )),
                            "p={p} {family:?} {op:?} {s:?}: {ran_r:?}"
                        );
                        assert!(
                            ran_c.contains(&(FunctionStrategyFamily::FunctionEvalComplex, s))
                                || ran_c.contains(&(
                                    FunctionStrategyFamily::FunctionEvalComplex,
                                    Strategy::Loops
                                )),
                            "p={p} {family:?} {op:?} {s:?}: {ran_c:?}"
                        );
                    }
                    let got_r: Vec<f64> = fr
                        .to_host_cell_major(0)
                        .unwrap()
                        .into_iter()
                        .map(Real::widen)
                        .collect();
                    let got_c: Vec<f64> = fc
                        .to_host_cell_major(0)
                        .unwrap()
                        .into_iter()
                        .map(Real::widen)
                        .collect();
                    assert_close(
                        &format!("A13 real {family:?} p={p} {op:?} {s:?}"),
                        &got_r,
                        &want_r,
                        tol,
                    );
                    assert_close(
                        &format!("A13 cx {family:?} p={p} {op:?} {s:?}"),
                        &got_c,
                        &want_c,
                        tol,
                    );
                }
            }
        }
    }
}

/// M15 A13: `loops`, `shared` and `cooperative` agree to section 16 tolerances for `p = 1..=8` on
/// every cell type except pyramids (`p = 1..=3`), and with `direct` for `p = 1..=4` (pyramids
/// `1..=3`), across `Lagrange`, `N1curl` and `RaviartThomas`, real and complex.
#[test]
fn strategies_agree_across_degrees_and_cells() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        check_a13_mesh(
            &build_with_entities::<F, D1, D1>(interval_box(2, 1), client),
            8,
            true,
            false,
        );
        for c2 in [Cell2::Triangle, Cell2::Quadrilateral] {
            check_a13_mesh(
                &build_with_entities::<F, D2, D2>(square_box(c2, 2, 1).first_cells(2), client),
                8,
                true,
                true,
            );
        }
        for (c3, max_p, gll, has_vec) in [
            (Cell3::Tetrahedron, 8, true, true),
            (Cell3::Hexahedron, 8, true, true),
            (Cell3::Prism, 8, true, false),
            (Cell3::Pyramid, 3, false, false),
        ] {
            let n = if c3 == Cell3::Hexahedron { 2 } else { 1 };
            check_a13_mesh(
                &build_with_entities::<F, D3, D3>(cube_box(c3, n, 1).first_cells(2), client),
                max_p,
                gll,
                has_vec,
            );
        }
    }
    run_real!(run);
}

/// M15 gate G8: `record_strategies` records every actual function-kernel launch in exact order,
/// matching the recorded `LaunchPlan` trace across `FunctionGather`, `DofTransform`,
/// `FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate`, and both phases of `evaluate_at`
/// (`element_polyset_coeffs_kernel` and `eval_at_kernel`), for single- and multi-chunk real and
/// complex calls.
#[test]
fn record_strategies_tracks_actual_launches() {
    use tetraloma::{CellPoints, DeviceBuffer, FunctionFields};
    use tetraloma_device::testing::record_plans;
    use tetraloma_device::{KernelKind, LaunchPlan};

    fn expected_trace(
        plans: &[(KernelKind, LaunchPlan)],
        gather: Strategy,
        dof: Strategy,
        eval: Strategy,
        eval_cx: Strategy,
    ) -> Vec<(FunctionStrategyFamily, Strategy)> {
        plans
            .iter()
            .filter_map(|(k, _)| match k {
                KernelKind::FunctionGather => {
                    Some((FunctionStrategyFamily::FunctionGather, gather))
                }
                KernelKind::DofTransform => Some((FunctionStrategyFamily::DofTransform, dof)),
                KernelKind::FunctionEval => Some((FunctionStrategyFamily::FunctionEval, eval)),
                KernelKind::FunctionEvalComplex => {
                    Some((FunctionStrategyFamily::FunctionEvalComplex, eval_cx))
                }
                KernelKind::FunctionAccumulate => {
                    Some((FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops))
                }
                _ => None,
            })
            .collect()
    }

    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let tile = VectorPolicy::for_client(client).quad_tile(size_of::<F>());
        // Tetrahedral N1curl p = 2 exercises FunctionGather, DofTransform, FunctionEval/Complex,
        // and FunctionAccumulate; 162 cells with a lowered max_page_size forces >= 3 chunks
        // for E-vectors, output fields, and geometric factors on both CPU (tile = 4) and GPU (tile = 16).
        let mesh = build_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 3, 1), client);
        let nc = mesh.cell_blocks()[0].index_map.num_local();
        assert_eq!(nc, 162);
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let ps = rule.get(Cell3::Tetrahedron).unwrap();
        let nq = ps.len();
        let fam = ef(Family::N1curl, 2, Variant::Legendre, None);
        let space = FunctionSpace::new(&mesh, fam, Continuity::Continuous, &[]).unwrap();
        let dim = space.dofmap(0).element.dim();
        let num_local_dofs = space.index_map().num_local();
        let u_r = make_gf::<_, F>(&space, 901);
        let u_c = make_gf::<_, Complex<F>>(&space, 902);

        // 1) Multi-chunk `evaluate` and `integrate_basis` record the exact ordered sequence of
        //    FunctionGather, DofTransform, FunctionEval, and FunctionAccumulate chunk launches.
        let mut props = (*tetraloma_device::device_properties(client)).clone();
        let min_elems = (VECTOR_PAD * dim)
            .max(tile * nq * 9)
            .max(nq * dim * 3)
            .max(num_local_dofs)
            .next_multiple_of(VECTOR_PAD);
        let expected_e_chunks = nc.div_ceil((min_elems / dim / VECTOR_PAD) * VECTOR_PAD);
        assert!(
            expected_e_chunks >= 3,
            "expected >= 3 E-vector chunks, got {expected_e_chunks}"
        );
        props.memory.max_page_size = (min_elems * size_of::<F>()) as u64;

        let ((f_multi, plans_eval), ran_eval) = with_properties(props.clone(), || {
            record_strategies(|| {
                record_plans(|| {
                    with_strategy(
                        FunctionStrategyFamily::FunctionGather,
                        StrategyOverride::Fixed(Strategy::Direct),
                        || {
                            with_strategy(
                                FunctionStrategyFamily::DofTransform,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || {
                                    with_strategy(
                                        FunctionStrategyFamily::FunctionEval,
                                        StrategyOverride::Fixed(Strategy::Loops),
                                        || u_r.evaluate(&rule, Op::Value).unwrap(),
                                    )
                                },
                            )
                        },
                    )
                })
            })
        });
        let n_out_chunks = f_multi.block(0).len();
        assert!(
            n_out_chunks >= 2,
            "expected >= 2 output chunks, got {n_out_chunks}"
        );
        let want_eval = expected_trace(
            &plans_eval,
            runs_as(client, Strategy::Direct),
            Strategy::Loops,
            Strategy::Loops,
            Strategy::Loops,
        );
        assert_eq!(
            ran_eval, want_eval,
            "evaluate recorded strategy trace must match LaunchPlan trace exactly"
        );
        let n_gather = ran_eval
            .iter()
            .filter(|e| e.0 == FunctionStrategyFamily::FunctionGather)
            .count();
        let n_dof = ran_eval
            .iter()
            .filter(|&&e| e == (FunctionStrategyFamily::DofTransform, Strategy::Loops))
            .count();
        let n_eval = ran_eval
            .iter()
            .filter(|&&e| e == (FunctionStrategyFamily::FunctionEval, Strategy::Loops))
            .count();
        assert_eq!(n_gather, expected_e_chunks);
        assert_eq!(n_dof, expected_e_chunks);
        assert!(n_eval >= expected_e_chunks.max(n_out_chunks));

        let (((), plans_int), ran_int) = with_properties(props.clone(), || {
            record_strategies(|| {
                record_plans(|| {
                    with_strategy(
                        FunctionStrategyFamily::FunctionEval,
                        StrategyOverride::Fixed(Strategy::Loops),
                        || {
                            with_strategy(
                                FunctionStrategyFamily::DofTransform,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || {
                                    let _ =
                                        space.integrate_basis(&rule, &f_multi, Op::Value).unwrap();
                                },
                            )
                        },
                    )
                })
            })
        });
        let want_int = expected_trace(
            &plans_int,
            Strategy::Loops,
            Strategy::Loops,
            Strategy::Loops,
            Strategy::Loops,
        );
        assert_eq!(
            ran_int, want_int,
            "integrate_basis recorded strategy trace must match LaunchPlan trace exactly"
        );
        let n_int_eval = ran_int
            .iter()
            .filter(|&&e| e == (FunctionStrategyFamily::FunctionEval, Strategy::Loops))
            .count();
        let n_int_dof = ran_int
            .iter()
            .filter(|&&e| e == (FunctionStrategyFamily::DofTransform, Strategy::Loops))
            .count();
        let n_acc = ran_int
            .iter()
            .filter(|&&e| e == (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops))
            .count();
        assert!(n_int_eval >= expected_e_chunks.max(n_out_chunks));
        assert_eq!(n_int_dof, expected_e_chunks);
        assert_eq!(n_acc, expected_e_chunks);

        // 2) `evaluate_at` records exact ordered launches for gather, dof_transform,
        //    `element_polyset_coeffs_kernel`, and `eval_at_kernel` (both phases as `Loops`
        //    regardless of FunctionEval policy override), in single-chunk and forced multi-chunk
        //    real and complex calls.
        let pts = ps.points();
        let mut cells_h = Vec::with_capacity(nc * nq);
        let mut coords_h = Vec::with_capacity(nc * pts.len());
        for c in 0..nc {
            cells_h.extend(std::iter::repeat_n(c as u32, nq));
            coords_h.extend(pts.iter().copied().map(F::narrow));
        }
        let cp = CellPoints::new(
            client,
            0,
            DeviceBuffer::from_host(client, &cells_h).unwrap(),
            DeviceBuffer::from_host(client, &coords_h).unwrap(),
        )
        .unwrap();

        let ((at_r, plans_at_r), ran_at_r) = record_strategies(|| {
            record_plans(|| {
                with_strategy(
                    FunctionStrategyFamily::FunctionGather,
                    StrategyOverride::Fixed(Strategy::Direct),
                    || {
                        with_strategy(
                            FunctionStrategyFamily::DofTransform,
                            StrategyOverride::Fixed(Strategy::Loops),
                            || {
                                with_strategy(
                                    FunctionStrategyFamily::FunctionEval,
                                    StrategyOverride::Fixed(Strategy::Direct),
                                    || u_r.evaluate_at(&cp, Op::Value).unwrap(),
                                )
                            },
                        )
                    },
                )
            })
        });
        assert_eq!(
            ran_at_r,
            expected_trace(
                &plans_at_r,
                runs_as(client, Strategy::Direct),
                Strategy::Loops,
                Strategy::Loops,
                Strategy::Loops,
            ),
            "single-chunk real evaluate_at trace must match LaunchPlan trace exactly"
        );
        // 1 coefficient-conversion launch + `at_r.block(0).len()` point-evaluation launches.
        assert_eq!(
            ran_at_r
                .iter()
                .filter(|&&(f, _)| f == FunctionStrategyFamily::FunctionEval)
                .count(),
            1 + at_r.block(0).len()
        );

        let ((at_c, plans_at_c), ran_at_c) = record_strategies(|| {
            record_plans(|| {
                with_strategy(
                    FunctionStrategyFamily::FunctionGather,
                    StrategyOverride::Fixed(Strategy::Direct),
                    || {
                        with_strategy(
                            FunctionStrategyFamily::DofTransform,
                            StrategyOverride::Fixed(Strategy::Loops),
                            || {
                                with_strategy(
                                    FunctionStrategyFamily::FunctionEvalComplex,
                                    StrategyOverride::Fixed(Strategy::Direct),
                                    || u_c.evaluate_at(&cp, Op::Value).unwrap(),
                                )
                            },
                        )
                    },
                )
            })
        });
        assert_eq!(
            ran_at_c,
            expected_trace(
                &plans_at_c,
                runs_as(client, Strategy::Direct),
                Strategy::Loops,
                Strategy::Loops,
                Strategy::Loops,
            ),
            "single-chunk complex evaluate_at trace must match LaunchPlan trace exactly"
        );
        assert_eq!(
            ran_at_c
                .iter()
                .filter(|&&(f, _)| f == FunctionStrategyFamily::FunctionEvalComplex)
                .count(),
            1 + at_c.block(0).len()
        );

        // Multi-chunk real `evaluate_at`: reduced page splits both E-vector/coeff and point phases.
        let ((at_mc_r, plans_mc_r), ran_mc_r) = with_properties(props.clone(), || {
            record_strategies(|| {
                record_plans(|| {
                    with_strategy(
                        FunctionStrategyFamily::FunctionGather,
                        StrategyOverride::Fixed(Strategy::Direct),
                        || {
                            with_strategy(
                                FunctionStrategyFamily::DofTransform,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || u_r.evaluate_at(&cp, Op::Value).unwrap(),
                            )
                        },
                    )
                })
            })
        });
        assert_eq!(
            ran_mc_r,
            expected_trace(
                &plans_mc_r,
                runs_as(client, Strategy::Direct),
                Strategy::Loops,
                Strategy::Loops,
                Strategy::Loops,
            ),
            "multi-chunk real evaluate_at trace must match LaunchPlan trace exactly"
        );
        assert!(
            at_mc_r.block(0).len() >= 2,
            "expected >= 2 output chunks for multi-chunk real evaluate_at"
        );
        assert!(
            ran_mc_r
                .iter()
                .filter(|&&e| e == (FunctionStrategyFamily::FunctionEval, Strategy::Loops))
                .count()
                >= expected_e_chunks + at_mc_r.block(0).len(),
            "expected both coeff and eval_at sub-chunk launches in {ran_mc_r:?}"
        );

        // Multi-chunk complex `evaluate_at`: size page for `parts = 2` (`a_per_cell = 2 * 10 * 3 = 60`).
        let mut props_cx = (*tetraloma_device::device_properties(client)).clone();
        let min_elems_cx = (VECTOR_PAD * dim * 2)
            .max(tile * 60)
            .max(tile * nq * 9)
            .max(num_local_dofs * 2)
            .next_multiple_of(VECTOR_PAD);
        let expected_cx_e_chunks =
            nc.div_ceil((min_elems_cx / (dim * 2) / VECTOR_PAD) * VECTOR_PAD);
        assert!(
            expected_cx_e_chunks >= 2,
            "expected >= 2 complex E-vector chunks, got {expected_cx_e_chunks}"
        );
        props_cx.memory.max_page_size = (min_elems_cx * size_of::<F>()) as u64;
        let ((at_mc_c, plans_mc_c), ran_mc_c) = with_properties(props_cx, || {
            record_strategies(|| {
                record_plans(|| {
                    with_strategy(
                        FunctionStrategyFamily::FunctionGather,
                        StrategyOverride::Fixed(Strategy::Direct),
                        || {
                            with_strategy(
                                FunctionStrategyFamily::DofTransform,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || u_c.evaluate_at(&cp, Op::Value).unwrap(),
                            )
                        },
                    )
                })
            })
        });
        assert_eq!(
            ran_mc_c,
            expected_trace(
                &plans_mc_c,
                runs_as(client, Strategy::Direct),
                Strategy::Loops,
                Strategy::Loops,
                Strategy::Loops,
            ),
            "multi-chunk complex evaluate_at trace must match LaunchPlan trace exactly"
        );
        assert!(
            at_mc_c.block(0).len() >= 2,
            "expected >= 2 output chunks for multi-chunk complex evaluate_at"
        );
        assert!(
            ran_mc_c
                .iter()
                .filter(|&&e| e == (FunctionStrategyFamily::FunctionEvalComplex, Strategy::Loops))
                .count()
                >= expected_cx_e_chunks + at_mc_c.block(0).len(),
            "expected both complex coeff and eval_at sub-chunk launches in {ran_mc_c:?}"
        );

        // 3) Early validation failure before any kernel launch records nothing.
        let bad = FunctionFields::<F>::uninit(&mesh, &rule, 1).unwrap();
        let ((err, plans_err), ran_err) =
            record_strategies(|| record_plans(|| space.integrate_basis(&rule, &bad, Op::Value)));
        assert!(err.is_err());
        assert!(
            ran_err.is_empty()
                && expected_trace(
                    &plans_err,
                    Strategy::Loops,
                    Strategy::Loops,
                    Strategy::Loops,
                    Strategy::Loops,
                )
                .is_empty(),
            "failed integrate_basis before launch recorded {ran_err:?} / {plans_err:?}"
        );
    }
    run_real!(run);
}
