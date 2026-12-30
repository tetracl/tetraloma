//! `cooperative` over several units per group, and deferred errors: native launches are synchronous,
//! so only a CubeCL server defers one.

use tetraloma_testing::{cubecl_reference_client, taint_buffer};

use super::*;
use tetraloma_device::testing::with_vector_size;

/// Transpose `cooperative` invariance across `units_per_group ∈ {1, 2, 4, 8}` (capped by the
/// units of a cube) and multi-slot cubes with inactive trailing slots,
/// real and complex.
#[test]
fn integrate_basis_cooperative_units_per_group_invariance() {
    fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let orig = client.properties();
        let own = 1u32
            << orig
                .hardware
                .max_units_per_cube
                .min(orig.hardware.max_cube_dim.0)
                .ilog2();
        // Curved 3D tetrahedra (17 cells) with Gauss degree 5 (`nq = 27` -> `L = 16` leaves).
        let tet = build_mesh_with_entities::<F, D3, D3>(
            cube_box(Cell3::Tetrahedron, 2, 2)
                .perturbed(0.03)
                .first_cells(17),
            client,
        );
        let rule = QuadRule::for_grid(&tet, 5).unwrap();
        let nq_tet = rule.get(Cell3::Tetrahedron).unwrap().len();
        assert_eq!(
            nq_tet, 27,
            "expected 27 quadrature points for Gauss degree 5 on tetrahedron"
        );
        assert_eq!(
            coop::leaves(nq_tet),
            16,
            "expected L = 16 leaves for nq = 27"
        );
        let sp_lag = FunctionSpace::new(
            &tet,
            ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
            Continuity::Continuous,
            &[2],
        )
        .unwrap();
        let sp_n1 = FunctionSpace::new(
            &tet,
            ef(Family::N1curl, 2, Variant::Legendre, None),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let tile = 16usize;
        let mut v_val_r = with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 2).unwrap());
        let mut v_grad_r = with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 6).unwrap());
        let mut v_grad_c =
            with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 12).unwrap());
        let mut v_curl_c = with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 6).unwrap());
        fill_fields_det(&mut v_val_r, 701);
        fill_fields_det(&mut v_grad_r, 702);
        fill_fields_det(&mut v_grad_c, 703);
        fill_fields_det(&mut v_curl_c, 704);

        let run_cfg = |cube: u32,
                       vec_ov: VectorSizeOverride,
                       want_upg: u32,
                       multi_slot_cells: Option<usize>,
                       kind: KernelKind,
                       f: &dyn Fn() -> Vec<F>| {
            let fam = if kind == KernelKind::FunctionEval {
                FunctionStrategyFamily::FunctionEval
            } else {
                FunctionStrategyFamily::FunctionEvalComplex
            };
            let mut props = orig.clone();
            props.hardware.max_units_per_cube = cube;
            props.hardware.max_cube_dim.0 = cube;
            let ((out, plans), ran) = with_quad_tile(tile, || {
                with_properties(props, || {
                    with_vector_size(vec_ov, || {
                        hook::recording(|| {
                            hook::with(fam, StrategyOverride::Fixed(Strategy::Cooperative), || {
                                record_plans(f)
                            })
                        })
                    })
                })
            });
            assert!(
                ran.contains(&(fam, Strategy::Cooperative)),
                "cube={cube} {vec_ov:?}: {ran:?}"
            );
            let matching: Vec<_> = plans.iter().filter(|(k, _)| *k == kind).collect();
            assert!(!matching.is_empty(), "no {kind:?} plan for cube={cube}");
            for (_, p) in &matching {
                assert_eq!(p.units_per_group, want_upg, "cube={cube} {vec_ov:?}");
                if let Some(active_cells) = multi_slot_cells {
                    let slots = (p.cube_dim.num_elems() / p.units_per_group) as usize;
                    assert!(slots >= 2, "expected multi-slot cube: {p:?}");
                    let actual_vecs = active_cells / p.vector_size;
                    assert_ne!(
                        actual_vecs % slots,
                        0,
                        "expected trailing inactive slot(s) in cube: actual_vecs={actual_vecs}, slots={slots}, {p:?}"
                    );
                }
            }
            out
        };

        type CaseFn<'a, F> = Box<dyn Fn() -> Vec<F> + 'a>;
        let cases: [(&str, KernelKind, CaseFn<'_, F>); 4] = [
            (
                "tet lag2 Value real",
                KernelKind::FunctionEval,
                Box::new(|| {
                    sp_lag
                        .integrate_basis(&rule, &v_val_r, Op::Value)
                        .unwrap()
                        .to_host()
                        .unwrap()
                }),
            ),
            (
                "tet lag2 Grad real",
                KernelKind::FunctionEval,
                Box::new(|| {
                    sp_lag
                        .integrate_basis(&rule, &v_grad_r, Op::Grad)
                        .unwrap()
                        .to_host()
                        .unwrap()
                }),
            ),
            (
                "tet lag2 Grad cx",
                KernelKind::FunctionEvalComplex,
                Box::new(|| {
                    sp_lag
                        .integrate_basis(&rule, &v_grad_c, Op::Grad)
                        .unwrap()
                        .to_host()
                        .unwrap()
                }),
            ),
            (
                "tet n1curl2 Curl cx",
                KernelKind::FunctionEvalComplex,
                Box::new(|| {
                    sp_n1
                        .integrate_basis(&rule, &v_curl_c, Op::Curl)
                        .unwrap()
                        .to_host()
                        .unwrap()
                }),
            ),
        ];
        let unit_list: Vec<u32> = [1u32, 2, 4, 8].into_iter().filter(|&u| u <= own).collect();
        for (tag, kind, int_fn) in &cases {
            let fam = if *kind == KernelKind::FunctionEval {
                FunctionStrategyFamily::FunctionEval
            } else {
                FunctionStrategyFamily::FunctionEvalComplex
            };
            let loops = with_quad_tile(tile, || {
                hook::with(fam, StrategyOverride::Fixed(Strategy::Loops), int_fn)
            });
            let one = run_cfg(1, VectorSizeOverride::Scalar, 1, None, *kind, int_fn);
            assert_slices_close(&format!("{tag} coop u=1 vs Loops"), &one, &loops);
            for &u in &unit_list {
                for vec_ov in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
                    let got = run_cfg(u, vec_ov, u, None, *kind, int_fn);
                    assert_slices_match(&format!("{tag} u={u} {vec_ov:?}"), &got, &one);
                }
            }
        }

        // Multi-slot cube (`g.slots >= 2`) with trailing inactive slots (`5` cells at `tile = 1`
        // and `Scalar` gives kernel `num_vectors = 5`, while `cube_dim = own.min(8) >= 4` and a
        // degree-2 interval Gauss rule with `nq = 2` gives `leaves = 2`, `slots ∈ {2, 4}`,
        // `5 % slots == 1 != 0`).
        assert!(
            own >= 4,
            "expected at least 4 cube units for multi-slot check (own={own})"
        );
        {
            let int5 = build_mesh_with_entities::<F, D1, D1>(interval_box(5, 1), client);
            let r1 = QuadRule::for_grid(&int5, 2).unwrap();
            let nq1 = r1.get(Cell1::Interval).unwrap().len();
            let want_upg = coop::leaves(nq1) as u32;
            assert_eq!(want_upg, 2, "nq1={nq1}");
            let sp1 = FunctionSpace::new(
                &int5,
                ef(
                    Family::Lagrange,
                    1,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                ),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let mut v1 = with_quad_tile(1, || FunctionFields::uninit(&int5, &r1, 1).unwrap());
            fill_fields_det(&mut v1, 711);
            let int1_fn = || {
                with_quad_tile(1, || {
                    sp1.integrate_basis(&r1, &v1, Op::Grad)
                        .unwrap()
                        .to_host()
                        .unwrap()
                })
            };
            let ref1 = run_cfg(
                1,
                VectorSizeOverride::Scalar,
                1,
                None,
                KernelKind::FunctionEval,
                &int1_fn,
            );
            let multi_slot = run_cfg(
                own.min(8),
                VectorSizeOverride::Scalar,
                want_upg,
                Some(5),
                KernelKind::FunctionEval,
                &int1_fn,
            );
            assert_slices_match("integrate multi-slot trailing inactive", &multi_slot, &ref1);
        }
    }
    let client = cubecl_reference_client();
    run::<f32>(&client);
    if supports::<f64>(&client) {
        run::<f64>(&client);
    }
}

#[test]
fn integrate_block_preserves_deferred_failure_across_multi_subrange_writes() {
    fn run<F: Real>(client: &Client) {
        let tile = 4usize;
        let (num_owned, num_local) = (20usize, 20usize);
        let mesh = build_mesh_with_entities::<F, D2, D2>(
            square_box(Cell2::Triangle, 4, 1).first_cells(num_local),
            client,
        );
        let p1 = ef(
            Family::Lagrange,
            1,
            Variant::Nodal(NodeFamily::Equispaced),
            None,
        );
        let sp = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let ps = rule.get(Cell2::Triangle).unwrap();
        let (nq, dim) = (ps.len(), sp.dofmap(0).element.dim());
        let w_tab = ps
            .tabulate_element_weighted(&sp.dofmap(0).element, 0)
            .unwrap();
        let detj = with_quad_tile(tile, || {
            tetraloma_geometry::detj_block(&mesh, 0, ps).unwrap()
        });
        let layout = EvalLayout {
            tdim: 2,
            gdim: 2,
            tile,
            parts: 1,
            mode: EvalMode::IdentityValue,
        };

        let make_split_values = || {
            let mut chunks = alloc_chunks::<F>(client, num_local, nq, tile, 16).unwrap();
            assert_eq!(
                chunks.len(),
                2,
                "expected 2 values chunks [0..16, 16..20] mapping into 1 e_chunk"
            );
            for (ci, ch) in chunks.iter_mut().enumerate() {
                let host = det_vec::<F>(ch.data.len(), 0x3270 + ci as u64);
                ch.data.write_host(&host).unwrap();
            }
            chunks
        };

        let run_coop = |vals: &[QuadChunk<F>],
                        e_chunks: &mut [QuadChunk<F>],
                        expected_launches: usize| {
            let (res, strat) = hook::recording(|| {
                hook::with(
                    FunctionStrategyFamily::FunctionEval,
                    StrategyOverride::Fixed(Strategy::Cooperative),
                    || {
                        integrate_block(
                            client,
                            CellType::Triangle,
                            1,
                            dim,
                            layout,
                            1,
                            num_owned,
                            num_local,
                            nq,
                            vals,
                            &w_tab,
                            None,
                            Some(detj.chunks()),
                            None,
                            e_chunks,
                        )
                    },
                )
            });
            assert_eq!(
                strat,
                vec![
                    (FunctionStrategyFamily::FunctionEval, Strategy::Cooperative);
                    expected_launches
                ],
                "forced Strategy::Cooperative must actually run for every launched subrange (not fall back to Loops)"
            );
            res
        };

        // Reference: single-chunk `values` containing the exact same tile data as the two
        // split chunks `[0..16, 16..20]`, run under `Strategy::Cooperative` (write-only
        // `e_chunk` binding) and verified via `hook::recording`.
        let clean_vals = make_split_values();
        let mut single_vals = alloc_chunks::<F>(client, num_local, nq, tile, 32).unwrap();
        assert_eq!(single_vals.len(), 1);
        let mut single_host = clean_vals[0].data.to_host().unwrap();
        single_host.extend_from_slice(&clean_vals[1].data.to_host().unwrap());
        single_vals[0].data.write_host(&single_host).unwrap();
        let mut ref_e = alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
        run_coop(&single_vals, &mut ref_e, 1).unwrap();

        let mut clean_e = alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
        assert_eq!(clean_e.len(), 1);
        run_coop(&clean_vals, &mut clean_e, 2).unwrap();
        assert_slices_match(
            "split vs single-chunk Cooperative E-vector",
            &clean_e[0].data.to_host().unwrap(),
            &ref_e[0].data.to_host().unwrap(),
        );

        // Case 1: first subrange (`0..16`) carries a deferred failure, second (`16..20`) is
        // clean. The second write-only launch must not clear the first subrange's failure.
        let mut vals_first_bad = make_split_values();
        taint_buffer(&mut vals_first_bad[0].data);
        let mut e_first_bad = alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
        let res_first = run_coop(&vals_first_bad, &mut e_first_bad, 1);
        assert!(
            matches!(res_first, Err(GridError::Server(_))),
            "first subrange deferred failure must surface before second subrange clears e_chunk: {res_first:?}"
        );

        // Case 2: first subrange (`0..16`) is clean, second (`16..20`) carries a deferred
        // failure. `pad_evector_tail_kernel` (read+write, tail = 12) must preserve the failure.
        let mut vals_second_bad = make_split_values();
        taint_buffer(&mut vals_second_bad[1].data);
        let mut e_second_bad = alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
        let res_second = run_coop(&vals_second_bad, &mut e_second_bad, 2);
        assert!(
            matches!(res_second, Err(GridError::Server(_)))
                || e_second_bad[0].data.to_host().is_err(),
            "second subrange deferred failure must not be cleared by pad_evector_tail_kernel"
        );

        // Drain queued device work before returning (C17).
        let _ = client.sync();
    }

    let client = cubecl_reference_client();
    run::<f32>(&client);
    if supports::<f64>(&client) {
        run::<f64>(&client);
    }
}
