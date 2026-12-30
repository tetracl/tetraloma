//! The segment search of the gather kernels, and conversions that fail between the plan and the
//! launch.

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_testing::cubecl_reference_client;

use super::*;
use crate::kernels::*;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn narrow_segments_probe_kernel<N: Size>(
    offsets: &[u32],
    cells: &[u32],
    out_lo: &mut [Vector<u32, N>],
    out_len: &mut [Vector<u32, N>],
    out_max_len: &mut [u32],
    first_cell: u32,
    end_cell: u32,
    num_dofs: u32,
    last_entry: u32,
    num_vectors: u32,
    items_per_unit: u32,
) {
    let last_dof = num_dofs - 1u32;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            let (sub_lo, sub_len, sub_max_len) = load_chunk_segments::<N>(
                offsets, cells, v, first_cell, end_cell, num_dofs, last_dof, last_entry, true,
            );
            out_lo[v] = sub_lo;
            out_len[v] = sub_len;
            out_max_len[v] = sub_max_len;
        }
    }
}

/// M14 gate G6: verifies `narrow_segments` matches `slice::partition_point` across lengths
/// `0..=65`, duplicate cell indices, chunk-spanning gaps and every vector size `N`.
#[test]
fn narrow_segments_matches_partition_point() {
    let client = cubecl_reference_client();
    let (mut offsets, mut cells) = (vec![0u32], Vec::<u32>::new());
    let mut push = |seg: &[u32]| {
        cells.extend_from_slice(seg);
        offsets.push(cells.len() as u32);
    };
    for seg in [
        &[][..],
        &[0],
        &[5],
        &[12],
        &[1, 10],
        &[4, 4],
        &[4, 7],
        &[0, 1, 10, 11],
        &[0, 2, 2, 2, 5, 5, 8],
        &[2, 2, 2, 2, 2],
    ] {
        push(seg);
    }
    for len in 0..=65usize {
        push(&(0..len).map(|i| ((i * 3) / 4) as u32).collect::<Vec<_>>());
    }
    let (num_dofs, last_entry) = (offsets.len() - 1, (cells.len() - 1) as u32);
    let off_dev = DeviceBuffer::from_host(&client, &offsets).unwrap();
    let cells_dev = DeviceBuffer::from_host(&client, &cells).unwrap();
    let sizes = vector_sizes(&client, size_of::<u32>());

    for (fc, ec) in [(0u32, 1u32), (2, 5), (4, 7), (5, 8), (8, 12), (0, 64)] {
        for &n in &sizes {
            let (out_lo, out_len, out_max) =
                run_at_size(KernelKind::FunctionAccumulate, n, true, || {
                    let plan = tetraloma_device::LaunchPlan::elementwise(
                        &client,
                        KernelKind::FunctionAccumulate,
                        num_dofs,
                        size_of::<u32>(),
                        VECTOR_PAD,
                        2,
                    )
                    .unwrap();
                    let padded = plan.num_vectors as usize * plan.vector_size;
                    let out_lo = DeviceBuffer::<u32>::zeros(&client, padded).unwrap();
                    let out_len = DeviceBuffer::<u32>::zeros(&client, padded).unwrap();
                    let out_max =
                        DeviceBuffer::<u32>::zeros(&client, plan.num_vectors as usize).unwrap();
                    // SAFETY: `out_lo`/`out_len` hold `plan.num_vectors * plan.vector_size`
                    // u32s, `out_max` holds `plan.num_vectors` u32s, `off_dev` holds
                    // `num_dofs + 1` u32s, and `cells_dev` holds `last_entry + 1` u32s.
                    unsafe {
                        narrow_segments_probe_kernel::launch_unchecked(
                            client.as_cubecl().unwrap(),
                            plan.cube_count,
                            plan.cube_dim,
                            plan.vector_size,
                            off_dev.as_cubecl().unwrap().arg(),
                            cells_dev.as_cubecl().unwrap().arg(),
                            out_lo.as_cubecl().unwrap().vector_arg(plan.vector_size),
                            out_len.as_cubecl().unwrap().vector_arg(plan.vector_size),
                            out_max.as_cubecl().unwrap().arg(),
                            fc,
                            ec,
                            num_dofs as u32,
                            last_entry,
                            plan.num_vectors,
                            plan.items_per_unit,
                        );
                        tetraloma_device::native_exec::record_cubecl_launch();
                    }
                    (out_lo, out_len, out_max)
                });
            let (got_lo, got_len, got_max) = (
                out_lo.to_host().unwrap(),
                out_len.to_host().unwrap(),
                out_max.to_host().unwrap(),
            );
            for (v, &got_v_max) in got_max.iter().enumerate() {
                let mut want_max = 0u32;
                for lane in 0..n {
                    let d = v * n + lane;
                    if d >= num_dofs {
                        break;
                    }
                    let (lo, hi) = (offsets[d] as usize, offsets[d + 1] as usize);
                    let seg = &cells[lo..hi];
                    let want_lo = lo + seg.partition_point(|&c| c < fc);
                    let want_len = (lo + seg.partition_point(|&c| c < ec) - want_lo) as u32;
                    assert_eq!(got_len[d], want_len, "[{fc},{ec}) N={n} dof={d}");
                    if want_len > 0 {
                        assert_eq!(got_lo[d], want_lo as u32, "[{fc},{ec}) N={n} dof={d}");
                    }
                    want_max = want_max.max(want_len);
                }
                assert_eq!(got_v_max, want_max, "[{fc},{ec}) N={n} vec={v}");
            }
        }
    }
}

#[test]
fn gather_and_accumulate_failed_conversions_record_no_strategy() {
    use tetraloma_device::testing::{record_backend_launches, record_plans};

    let cubecl = cubecl_reference_client();
    let native = Client::cpu().unwrap();
    let mesh: Mesh<f32, D1, D1> = interval_box(4, 1).build(&cubecl).unwrap();
    let space = FunctionSpace::geometry(&mesh).unwrap();
    let num_cells = mesh.cell_blocks()[0].index_map.num_local();
    let num_dofs = space.index_map().num_local();
    let dim = space.dofmap(0).element.dim();

    // Gather failed conversion after planning (native buffer on CubeCL space).
    let native_lvec = DeviceBuffer::<f32>::zeros(&native, num_dofs).unwrap();
    let mut cubecl_chunks = crate::kernels::alloc_evector_block(&space, 0, 1).unwrap();
    for strat in [Strategy::Direct, Strategy::Loops] {
        let (((res, plans), counts), ran) = hook::recording(|| {
            record_backend_launches(|| {
                record_plans(|| {
                    hook::with(
                        FunctionStrategyFamily::FunctionGather,
                        StrategyOverride::Fixed(strat),
                        || {
                            crate::kernels::launch_gather_block(
                                &space,
                                0,
                                num_cells,
                                &native_lvec,
                                1,
                                (num_dofs - 1) as u32,
                                &mut cubecl_chunks,
                            )
                        },
                    )
                })
            })
        });
        assert!(
            matches!(res, Err(GridError::UnsupportedBackend("CubeCL"))),
            "gather {strat:?}: {res:?}"
        );
        assert!(!plans.is_empty(), "gather {strat:?}: expected LaunchPlan");
        assert!(ran.is_empty(), "gather {strat:?}: recorded {ran:?}");
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }

    // Accumulate failed conversion after planning, both scalar-width (1) and strided (2).
    for width in [1usize, 2] {
        let native_e = vec![QuadChunk {
            first_cell: 0,
            num_cells,
            data: DeviceBuffer::<f32>::zeros(&native, dim * width * VECTOR_PAD).unwrap(),
        }];
        let mut cubecl_lvec = DeviceBuffer::<f32>::zeros(&cubecl, num_dofs * width).unwrap();
        let (((res, plans), counts), ran) = hook::recording(|| {
            record_backend_launches(|| {
                record_plans(|| {
                    crate::kernels::launch_accumulate_block(
                        &space,
                        0,
                        &native_e,
                        width,
                        num_cells,
                        &mut cubecl_lvec,
                    )
                })
            })
        });
        assert!(
            matches!(res, Err(GridError::UnsupportedBackend("CubeCL"))),
            "accumulate width={width}: {res:?}"
        );
        assert!(
            !plans.is_empty(),
            "accumulate width={width}: expected LaunchPlan"
        );
        assert!(ran.is_empty(), "accumulate width={width}: recorded {ran:?}");
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }
}
