//! A conversion that fails between the launches of `eval_at_block`.

use tetraloma_testing::cubecl_reference_client;

use super::*;

#[test]
fn eval_at_failed_conversion_records_no_strategy() {
    use crate::policy::{FunctionStrategyFamily, hook};
    use tetraloma_device::testing::{record_backend_launches, record_plans};
    use tetraloma_geometry::testing::Strategy;

    let native = Client::cpu().unwrap();
    let cubecl = cubecl_reference_client();
    let cell = CellType::Triangle;
    let superdeg = 1u32;
    let dim = 3usize;
    let poly_dim = tetraloma_refcell::polyset::dim(cell, superdeg);
    let tile = 4usize;
    let num_cells = 2usize;
    let num_points = 2usize;

    for parts in [1usize, 2] {
        let layout = EvalLayout {
            tdim: 2,
            gdim: 2,
            tile,
            parts,
            mode: EvalMode::IdentityValue,
        };
        let family = if parts == 1 {
            FunctionStrategyFamily::FunctionEval
        } else {
            FunctionStrategyFamily::FunctionEvalComplex
        };

        let mut native_out = vec![QuadChunk {
            first_cell: 0,
            num_cells: num_points,
            data: DeviceBuffer::<f32>::zeros(&native, tile * parts).unwrap(),
        }];

        // Step 2b failed conversion (`eval_at_kernel`): Step 2a launches once and records one
        // strategy; Step 2b builds its plan and then fails `out_ch.data.as_cubecl()?` without
        // adding a second strategy or a third CubeCL launch.
        let cubecl_e = vec![QuadChunk {
            first_cell: 0,
            num_cells,
            data: DeviceBuffer::<f32>::zeros(&cubecl, VECTOR_PAD * dim * parts).unwrap(),
        }];
        let cubecl_c = DeviceBuffer::<f32>::zeros(&cubecl, poly_dim * dim).unwrap();
        let cubecl_cells = DeviceBuffer::<u32>::zeros(&cubecl, num_points).unwrap();
        let cubecl_pts = DeviceBuffer::<f32>::zeros(&cubecl, num_points * 2).unwrap();
        let (((res_2b, plans_2b), counts_2b), ran_2b) = hook::recording(|| {
            record_backend_launches(|| {
                record_plans(|| {
                    eval_at_block(
                        &cubecl,
                        cell,
                        superdeg,
                        dim,
                        layout,
                        1,
                        num_cells,
                        num_points,
                        &cubecl_e,
                        &cubecl_c,
                        &cubecl_cells,
                        &cubecl_pts,
                        None,
                        None,
                        &mut native_out,
                    )
                })
            })
        });
        assert!(
            matches!(res_2b, Err(GridError::UnsupportedBackend("CubeCL"))),
            "step 2b parts={parts}: {res_2b:?}"
        );
        let eval_kind = if parts == 1 {
            KernelKind::FunctionEval
        } else {
            KernelKind::FunctionEvalComplex
        };
        let eval_plans = plans_2b.iter().filter(|(k, _)| *k == eval_kind).count();
        assert_eq!(
            eval_plans, 2,
            "step 2b parts={parts}: expected plans for both Step 2a and Step 2b"
        );
        assert_eq!(
            ran_2b,
            vec![(family, Strategy::Loops)],
            "step 2b parts={parts}: failed Step 2b must not record a second strategy"
        );
        // Step 2a coefficient kernel + gather_cell_a_to_points scalar kernel = 2 CubeCL launches.
        assert_eq!((counts_2b.native, counts_2b.cubecl), (0, 2));
    }
}
