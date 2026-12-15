//! Calling-thread overrides must reach native dispatch without leaking into the pool.

use tetraloma_device::{testing::*, *};

fn with_cpu_overrides<R>(f: impl FnOnce() -> R) -> R {
    with_cpu_block_bytes(4096, || {
        with_cpu_units(CpuUnits::Performance, || with_performance_cores(Some(1), f))
    })
}

fn with_vector_overrides<R>(width: VectorSizeOverride, f: impl FnOnce() -> R) -> R {
    with_vector_size(width, || {
        with_kind_vector_size(KernelKind::Copy, VectorSizeOverride::Scalar, || {
            with_quad_tile(8, f)
        })
    })
}

#[test]
fn testing_hooks_resolve_on_calling_thread_for_native_cpu() {
    use VectorSizeOverride::*;
    let client = Client::cpu_with_threads(4).unwrap();
    let caller = std::thread::current().id();
    let mut props = client.properties().clone();
    props.hardware.max_vector_size = 2;
    props.memory.max_page_size = 1 << 20;
    let mut dst = DeviceBuffer::<f32>::uninit(&client, 32768).unwrap();
    let mut out = dst.deep_clone().unwrap();
    for (width, value) in [(Scalar, 1.), (Policy, 2.), (Widest, 3.), (Fixed(4), 4.)] {
        let run = || {
            assert_eq!(device_properties(&client).memory.max_page_size, 1 << 20);
            assert_eq!(VectorPolicy::for_client(&client).quad_tile(4), 8);
            fill(&mut dst, value).unwrap();
            copy(&dst, &mut out).unwrap();
            let observed = std::sync::atomic::AtomicBool::new(false);
            native_exec::par_chunks(&client, &[0u32; 16], 1, |_| {
                assert_ne!(std::thread::current().id(), caller);
                assert!(overrides_are_clear());
                observed.store(true, std::sync::atomic::Ordering::Relaxed);
            });
            assert!(observed.into_inner());
        };
        let (((), plans), counts) = record_backend_launches(|| {
            record_plans(|| {
                with_properties(props.clone(), || {
                    with_vector_overrides(width, || with_cpu_overrides(run))
                })
            })
        });
        assert!(overrides_are_clear());
        assert!(counts.native >= 2);
        assert_eq!(counts.cubecl, 0);
        assert_eq!(out.to_host().unwrap(), vec![value; 32768]);
        for kind in [KernelKind::Fill, KernelKind::Copy] {
            let plan = &plans.iter().find(|(k, _)| *k == kind).unwrap().1;
            assert_eq!(plan.cube_dim.num_elems(), 1);
            assert_eq!(plan.items_per_unit as usize * plan.vector_size * 4, 4096);
            let expected = match (kind, width) {
                (KernelKind::Copy, _) | (_, Scalar) => 1,
                (_, Fixed(_)) => 2,
                (_, Widest) => props
                    .io_optimized_vector_sizes(4)
                    .next()
                    .unwrap_or(1)
                    .min(2),
                (_, Policy) => VectorPolicy::for_client(&client)
                    .vector_size(kind, 4)
                    .min(props.vector_sizes_in_registers(4, 1).next().unwrap_or(1))
                    .min(2),
            };
            assert_eq!(plan.vector_size, expected);
        }
    }
}

#[test]
fn injected_limits_are_independent_of_the_executor() {
    let client = Client::cpu_with_threads(2).unwrap();
    let mut props = client.properties().clone();
    props.hardware.max_units_per_cube = 32;
    props.hardware.max_cube_dim.0 = 32;
    props.hardware.num_cpu_cores = Some(32);
    with_native_thread_cap(1, || {
        with_properties(props, || {
            let hw = &device_properties(&client).hardware;
            assert_eq!(hw.max_units_per_cube, 32);
            assert_eq!(hw.max_cube_dim.0, 32);
            assert_eq!(hw.num_cpu_cores, Some(32));
            let plan =
                native_exec::NativePlan::elementwise(&client, KernelKind::Copy, 4096, 4, 16, 1)
                    .unwrap();
            assert_eq!(plan.threads(), 1);
        })
    });
}

#[test]
fn injected_gpu_limits_do_not_change_the_backend() {
    let client = Client::cpu_with_threads(2).unwrap();
    let mut props = client.properties().clone();
    props.hardware.num_cpu_cores = None;
    let (out, counts) = record_backend_launches(|| {
        with_properties(props, || {
            assert_eq!(DeviceClass::for_client(&client), DeviceClass::Gpu);
            let mut x = DeviceBuffer::<u32>::zeros(&client, 17).unwrap();
            fill(&mut x, 3).unwrap();
            x.deep_clone().unwrap().to_host().unwrap()
        })
    });
    assert_eq!(out, [3; 17]);
    assert_eq!((counts.native, counts.cubecl), (3, 0));
}

#[test]
fn million_bin_histogram_and_sparse_scatter() {
    let client = Client::cpu_with_threads(4).unwrap();
    let n = 1_000_000;
    let mut values: Vec<u32> = (0..n).step_by(7).collect();
    let distinct = DeviceBuffer::from_host(&client, &values).unwrap();
    values.extend([0, 4095, 4096, n - 1, n, u32::MAX]);
    let input = DeviceBuffer::from_host(&client, &values).unwrap();
    let mut expected = vec![0u32; n as usize];
    for &v in &values {
        if v < n {
            expected[v as usize] += 1;
        }
    }
    let (_, counts) = record_backend_launches(|| {
        with_cpu_block_bytes(4096, || {
            let bins = histogram(&input, n).unwrap();
            assert_eq!(bins.to_host().unwrap(), expected);
            let mut dst = DeviceBuffer::zeros(&client, n as usize).unwrap();
            scatter(&distinct, &distinct, &mut dst).unwrap();
            for (i, x) in dst.to_host().unwrap().into_iter().enumerate() {
                assert_eq!(x, if i % 7 == 0 { i as u32 } else { 0 });
            }
        })
    });
    assert!(counts.native > 0);
    assert_eq!(counts.cubecl, 0);
}

#[test]
fn mixed_arguments_fail_before_dispatch_even_when_empty() {
    let native = Client::cpu().unwrap();
    let reference = tetraloma_testing_base::cubecl_cpu_client();
    for (a, b) in [(&native, &reference), (&reference, &native)] {
        for len in [0, 1] {
            let x = DeviceBuffer::<u32>::uninit(a, len).unwrap();
            let other = DeviceBuffer::<u32>::uninit(b, len).unwrap();
            let mut out = DeviceBuffer::<u32>::uninit(a, len).unwrap();
            let keys = SortKeys::uninit(a, len, 1).unwrap();
            let (_, counts) = record_backend_launches(|| {
                macro_rules! mismatch {
                    ($call:expr) => {
                        assert!(
                            matches!($call, Err(DeviceError::BackendMismatch)),
                            stringify!($call)
                        )
                    };
                }
                mismatch!(gather(&x, &other));
                mismatch!(scatter(&x, &other, &mut out));
                mismatch!(scatter(&x, &x, &mut other.share()));
                mismatch!(segmented_reduce(&x, &other, ReduceOp::Sum));
                mismatch!(pack(&x, &other, 1, &mut out));
                mismatch!(unpack(&x, &other, 1, &mut out));
                mismatch!(pack(&x, &x, 1, &mut other.share()));
                mismatch!(unpack(&x, &x, 1, &mut other.share()));
                mismatch!(radix_sort(&keys, &other));
                mismatch!(unique_by_key(&keys, &other));
                mismatch!(unique_by_key_runs(&keys, &other));
                mismatch!(radix_sort_owned(keys, other));
            });
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }
    }
}

#[test]
fn native_integer_arithmetic_wraps_and_segments_clamp_in_order() {
    let c = Client::cpu().unwrap();
    let x = DeviceBuffer::from_host(&c, &[i32::MAX, 1, -2]).unwrap();
    let offsets = DeviceBuffer::from_host(&c, &[0u32, 2, 1, 99, 99]).unwrap();
    assert_eq!(
        inclusive_scan(&x).unwrap().to_host().unwrap(),
        [i32::MAX, i32::MIN, i32::MAX - 1]
    );
    assert_eq!(
        reduce(&x, ReduceOp::Sum).unwrap().to_host().unwrap(),
        [i32::MAX - 1]
    );
    assert_eq!(
        segmented_reduce(&x, &offsets, ReduceOp::Sum)
            .unwrap()
            .to_host()
            .unwrap(),
        [i32::MIN, 0, -1, 0]
    );
    let f = DeviceBuffer::from_host(&c, &[1e20f32, -1e20, 3.]).unwrap();
    let offsets = DeviceBuffer::from_host(&c, &[0u32, 3]).unwrap();
    assert_eq!(
        segmented_reduce(&f, &offsets, ReduceOp::Sum)
            .unwrap()
            .to_host()
            .unwrap(),
        [3.]
    );
}

#[test]
fn native_extrema_break_signed_zero_ties_consistently() {
    let client = Client::cpu().unwrap();
    macro_rules! check {
        ($t:ty) => {
            for (op, expected, other) in [
                (ReduceOp::Min, -0.0 as $t, 1.0 as $t),
                (ReduceOp::Max, 0.0 as $t, -1.0 as $t),
            ] {
                for (a, b) in [(expected, -expected), (-expected, expected)] {
                    // Same lane, different lanes, a short tail and a leaf boundary.
                    for i in [1, 2, 4, 128] {
                        let mut values = vec![other; i + 1];
                        values[0] = a;
                        values[i] = b;
                        let x = DeviceBuffer::from_host(&client, &values).unwrap();
                        for width in [1, 2] {
                            let got = with_vector_size(VectorSizeOverride::Fixed(width), || {
                                reduce(&x, op).unwrap().to_host().unwrap()[0]
                            });
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "{op:?}, width {width}, i {i}"
                            );
                        }
                    }
                }
            }
        };
    }
    check!(f32);
    check!(f64);
}
