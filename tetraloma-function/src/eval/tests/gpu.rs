//! `cooperative` over several units per group.

use tetraloma_testing::cubecl_reference_client;

use super::*;
use tetraloma_device::testing::with_vector_size;

/// Forward `cooperative` invariance across `units_per_group ∈ {1, 2, 4, 8}` (capped by the
/// units of a cube), multi-slot cubes with inactive trailing slots,
/// and multi-round `group_sum` (`g.round == 1 < comps == 3`), real and complex.
#[test]
fn function_eval_cooperative_units_per_group_invariance() {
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
        // Curved 3D tetrahedra (17 cells): Lagrange p = 2 has dim = 10 (L = 8 leaves),
        // N1curl p = 2 has dim = 20 (L = 16 leaves, exercising dense transforms too).
        let tet = build_mesh_with_entities::<F, D3, D3>(
            cube_box(Cell3::Tetrahedron, 2, 2)
                .perturbed(0.03)
                .first_cells(17),
            client,
        );
        let rule = QuadRule::for_grid(&tet, 2).unwrap();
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
        let u_lag_r = GridFunction::<_, F>::from_coefficients(
            &sp_lag,
            DeviceBuffer::from_host(client, &det_vec(sp_lag.index_map().num_local() * 2, 601))
                .unwrap(),
        )
        .unwrap();
        let u_lag_c = GridFunction::<_, Complex<F>>::from_coefficients(
            &sp_lag,
            DeviceBuffer::from_host(client, &det_vec(sp_lag.index_map().num_local() * 4, 602))
                .unwrap(),
        )
        .unwrap();
        let u_n1_c = GridFunction::<_, Complex<F>>::from_coefficients(
            &sp_n1,
            DeviceBuffer::from_host(client, &det_vec(sp_n1.index_map().num_local() * 2, 603))
                .unwrap(),
        )
        .unwrap();

        let run_cfg = |cube: u32,
                       limit_shared: Option<(usize, usize)>,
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
            if let Some((lim, max_vec)) = limit_shared {
                props.hardware.max_vector_size = max_vec.min(orig.hardware.max_vector_size);
                props.hardware.max_shared_memory_size =
                    lim.min(orig.hardware.max_shared_memory_size);
            }
            let ((out, plans), ran) = with_properties(props, || {
                with_vector_size(vec_ov, || {
                    hook::recording(|| {
                        hook::with(fam, StrategyOverride::Fixed(Strategy::Cooperative), || {
                            record_plans(f)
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
                if let Some((lim, _)) = limit_shared {
                    let per_comp =
                        (p.cube_dim.num_elems() as usize) * p.vector_size * size_of::<F>();
                    let round = (lim / per_comp).min(3);
                    assert!(
                        round < 3,
                        "expected multi-round group_sum (round < 3), got round={round} for {p:?}"
                    );
                }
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
                    u_lag_r
                        .evaluate(&rule, Op::Value)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                }),
            ),
            (
                "tet lag2 Grad real",
                KernelKind::FunctionEval,
                Box::new(|| {
                    u_lag_r
                        .evaluate(&rule, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                }),
            ),
            (
                "tet lag2 Grad cx",
                KernelKind::FunctionEvalComplex,
                Box::new(|| {
                    u_lag_c
                        .evaluate(&rule, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                }),
            ),
            (
                "tet n1curl2 Curl cx",
                KernelKind::FunctionEvalComplex,
                Box::new(|| {
                    u_n1_c
                        .evaluate(&rule, Op::Curl)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                }),
            ),
        ];
        let unit_list: Vec<u32> = [1u32, 2, 4, 8].into_iter().filter(|&u| u <= own).collect();
        for (tag, kind, eval_fn) in &cases {
            let fam = if *kind == KernelKind::FunctionEval {
                FunctionStrategyFamily::FunctionEval
            } else {
                FunctionStrategyFamily::FunctionEvalComplex
            };
            let loops = hook::with(fam, StrategyOverride::Fixed(Strategy::Loops), eval_fn);
            let one = run_cfg(1, None, VectorSizeOverride::Scalar, 1, None, *kind, eval_fn);
            assert_slices_close(&format!("{tag} coop u=1 vs Loops"), &one, &loops);
            for &u in &unit_list {
                for vec_ov in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
                    let got = run_cfg(u, None, vec_ov, u, None, *kind, eval_fn);
                    assert_slices_match(&format!("{tag} u={u} {vec_ov:?}"), &got, &one);
                }
            }
        }

        // Multi-round `group_sum` (`g.round == 1 < comps == 3`) on 3D `Op::Grad` when shared
        // memory fits exactly one component per cube unit at the forced vector size `chosen_n`.
        assert!(
            own >= 2,
            "expected at least 2 cube units for multi-round group_sum check (own={own})"
        );
        {
            let cube = own.min(8);
            let chosen_n = (*vector_sizes(client, size_of::<F>()).last().unwrap())
                .min(orig.hardware.max_vector_size);
            let one_comp = (cube as usize) * chosen_n * size_of::<F>();
            assert!(
                one_comp <= orig.hardware.max_shared_memory_size,
                "one_comp={one_comp} exceeds max_shared_memory_size={}",
                orig.hardware.max_shared_memory_size
            );
            let grad_fn = || {
                with_quad_tile(16, || {
                    u_lag_r
                        .evaluate(&rule, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                })
            };
            let ref1 = run_cfg(
                1,
                None,
                VectorSizeOverride::Scalar,
                1,
                None,
                KernelKind::FunctionEval,
                &grad_fn,
            );
            let multi_round = run_cfg(
                cube,
                Some((one_comp, chosen_n)),
                VectorSizeOverride::Fixed(chosen_n),
                cube,
                None,
                KernelKind::FunctionEval,
                &grad_fn,
            );
            assert_slices_match("eval multi-round group_sum", &multi_round, &ref1);
        }

        // Multi-slot cube (`g.slots >= 2`) with trailing inactive slots (`5` cells at `tile = 1`
        // and `Scalar` gives kernel `num_vectors = 5`, while `cube_dim = own.min(8) >= 4` and
        // P1 interval `dim = 2` gives `leaves = 2`, `slots ∈ {2, 4}`, `5 % slots == 1 != 0`).
        assert!(
            own >= 4,
            "expected at least 4 cube units for multi-slot check (own={own})"
        );
        {
            let int5 = build_mesh_with_entities::<F, D1, D1>(interval_box(5, 1), client);
            let r1 = QuadRule::for_grid(&int5, 2).unwrap();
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
            let u1 = GridFunction::<_, F>::from_coefficients(
                &sp1,
                DeviceBuffer::from_host(client, &det_vec(sp1.index_map().num_local(), 611))
                    .unwrap(),
            )
            .unwrap();
            let eval1 = || {
                with_quad_tile(1, || {
                    let fields = u1.evaluate(&r1, Op::Grad).unwrap();
                    assert_eq!(fields.tile(), 1, "expected tile = 1 for multi-slot check");
                    fields.to_host_cell_major(0).unwrap()
                })
            };
            let ref1 = run_cfg(
                1,
                None,
                VectorSizeOverride::Scalar,
                1,
                None,
                KernelKind::FunctionEval,
                &eval1,
            );
            let multi_slot = run_cfg(
                own.min(8),
                None,
                VectorSizeOverride::Scalar,
                2,
                Some(5),
                KernelKind::FunctionEval,
                &eval1,
            );
            assert_slices_match("eval multi-slot trailing inactive", &multi_slot, &ref1);
        }
    }
    let client = cubecl_reference_client();
    run::<f32>(&client);
    if supports::<f64>(&client) {
        run::<f64>(&client);
    }
}
