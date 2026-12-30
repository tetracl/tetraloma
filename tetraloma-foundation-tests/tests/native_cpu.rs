//! Native primitives and per-rank dispatch against independent host references, and against the
//! GPU the run selects.

use tetraloma_device::{
    testing::{record_backend_launches, with_cpu_block_bytes},
    *,
};
use tetraloma_testing_base::{
    mismatched_clients, primitive_checks::*, run_thread_ranks, scatter_checks, selected_gpu,
    supports,
};

fn native_only<R>(f: impl FnOnce() -> R) -> R {
    let (result, counts) = record_backend_launches(f);
    assert!(counts.native > 0);
    assert_eq!(counts.cubecl, 0);
    result
}

// Exactly seven 4 KiB blocks or one 32 KiB block, including the partial tail.
fn numeric<T: TestScalar>(client: &Client) -> Vec<T> {
    let n = 7 * 4096 / size_of::<T>() - 1;
    let values: Vec<T> = (0..n)
        .map(|i| {
            let x = (i % 13 + 1) as f64;
            T::of_f64(if T::IS_FLOAT { x / 10. } else { x })
        })
        .collect();
    let src = upload(client, &values);
    let mut dst = DeviceBuffer::<T>::uninit(client, n).unwrap();
    fill(&mut dst, values[0]).unwrap();
    assert_bits(&dst.to_host().unwrap(), &vec![values[0]; n], "fill");
    copy(&src, &mut dst).unwrap();
    assert_bits(&dst.to_host().unwrap(), &values, "copy");
    let idx = upload(client, &(0..n as u32).rev().collect::<Vec<_>>());
    let reversed: Vec<_> = values.iter().copied().rev().collect();
    let gathered = gather(&src, &idx).unwrap();
    assert_bits(&gathered.to_host().unwrap(), &reversed, "gather");
    fill(&mut dst, T::of_i64(0)).unwrap();
    scatter(&gathered, &idx, &mut dst).unwrap();
    assert_bits(&dst.to_host().unwrap(), &values, "scatter");
    let mut packed = DeviceBuffer::uninit(client, n).unwrap();
    pack(&src, &idx, 1, &mut packed).unwrap();
    assert_bits(&packed.to_host().unwrap(), &reversed, "pack");
    fill(&mut dst, T::of_i64(0)).unwrap();
    unpack(&packed, &idx, 1, &mut dst).unwrap();
    assert_bits(&dst.to_host().unwrap(), &values, "unpack");

    let (want, scale) = reference_inclusive_scan(&values);
    let mut sums = inclusive_scan(&src).unwrap().to_host().unwrap();
    assert_scan(&sums, &want, &scale, "inclusive");
    let exclusive = exclusive_scan(&src).unwrap().to_host().unwrap();
    assert_eq!(exclusive[0].bits(), T::of_i64(0).bits());
    assert_scan(&exclusive[1..], &want, &scale, "exclusive");
    sums.extend(exclusive);
    let offsets = [0, 17, n as u32];
    let segments = upload(client, &offsets);
    for op in [ReduceOp::Sum, ReduceOp::Min, ReduceOp::Max] {
        let got = reduce(&src, op).unwrap().to_host().unwrap();
        let (value, scale) = reference_reduce(&values, op);
        assert_value(got[0], value, scale, matches!(op, ReduceOp::Sum), "reduce");
        sums.extend(got);
        let got = segmented_reduce(&src, &segments, op)
            .unwrap()
            .to_host()
            .unwrap();
        assert_eq!(got.len(), 2);
        for (v, segment) in got.iter().zip([&values[..17], &values[17..]]) {
            let (value, scale) = reference_reduce(segment, op);
            assert_value(*v, value, scale, matches!(op, ReduceOp::Sum), "segmented");
        }
        sums.extend(got);
    }
    sums
}

fn ordering(client: &Client) {
    let n = 7 * 1024 - 1;
    let words = random_keys(n, 2, 11, &mut SplitMix::new(47));
    let ids: Vec<_> = (0..n as u32).collect();
    let keys = upload_keys(client, &words, 2);
    assert_eq!(keys.to_host().unwrap(), words);
    let payload = upload(client, &ids);
    let mut bins = [0u32; 11];
    for &v in &words {
        bins[v as usize] += 1;
    }
    assert_eq!(
        histogram(&upload(client, &words), 11)
            .unwrap()
            .to_host()
            .unwrap(),
        bins
    );
    let (want, perm) = reference_sort(&words, 2, &ids);
    let (distinct, offsets) = reference_runs(&want, 2);
    let mut groups = vec![0; n];
    let mut first = Vec::new();
    for (group, pair) in offsets.windows(2).enumerate() {
        first.push(perm[pair[0] as usize]);
        groups[pair[0] as usize..pair[1] as usize].fill(group as u32);
    }
    for (sorted, p) in [
        radix_sort(&keys, &payload).unwrap(),
        radix_sort_owned(keys, payload).unwrap(),
    ] {
        assert_eq!(sorted.to_host().unwrap(), want);
        assert_eq!(p.to_host().unwrap(), perm);
        let runs = run_length(&sorted).unwrap();
        assert_eq!(runs.keys.to_host().unwrap(), distinct);
        assert_eq!(runs.offsets.to_host().unwrap(), offsets);
        let (unique, starts) = unique_by_key_runs(&sorted, &p).unwrap();
        assert_eq!(starts.to_host().unwrap(), offsets);
        for u in [unique, unique_by_key(&sorted, &p).unwrap()] {
            assert_eq!(u.keys.to_host().unwrap(), distinct);
            assert_eq!(u.group.to_host().unwrap(), groups);
            assert_eq!(u.first.to_host().unwrap(), first);
        }
    }
}

// Each rank ghosts all of its peer's entries in reverse order. This makes the
// packed halo itself span seven small chunks, without a quadratic reference.
fn large_halo<T: TestScalar + tetraloma_parallel::ScatterNumeric>(
    comm: &dyn tetraloma_parallel::CommDyn,
    client: &Client,
) {
    use tetraloma_parallel::{IndexMap, ReverseOp};
    let n = 7 * 4096 / size_of::<T>() - 1;
    let rank = comm.rank();
    let peer = 1 - rank;
    let map = IndexMap::with_ghosts(
        comm,
        n,
        (0..n).rev().map(|i| (peer * n + i) as i64).collect(),
        vec![peer as i32; n],
    )
    .unwrap();
    let exchange = map.scatterer(client, 1).unwrap();
    let value = |r: usize, i: usize| T::of_i64((r * n + i + 1) as i64);
    let mut want: Vec<_> = (0..n).map(|i| value(rank, i)).collect();
    want.resize(2 * n, T::of_i64(0));
    let mut data = upload(client, &want);
    exchange.forward(&mut data).unwrap();
    for i in 0..n {
        want[n + i] = value(peer, n - 1 - i);
    }
    assert_bits(&data.to_host().unwrap(), &want, "large halo forward");
    exchange.reverse(&mut data, ReverseOp::Add).unwrap();
    for (i, v) in want[..n].iter_mut().enumerate() {
        *v = T::of_i64(2 * (rank * n + i + 1) as i64);
    }
    assert_bits(&data.to_host().unwrap(), &want, "large halo reverse");
}

// Cancellation distinguishes (owner + rank 1) + rank 2 from either
// accumulating the ghosts first or reversing the receive order.
fn cancellation<T: TestScalar + tetraloma_parallel::ScatterNumeric>(
    comm: &dyn tetraloma_parallel::CommDyn,
    client: &Client,
) {
    use tetraloma_parallel::{IndexMap, ReverseOp};
    let owner = comm.rank() == 0;
    let ghosts = usize::from(!owner);
    let map = IndexMap::with_ghosts(comm, 1, vec![0; ghosts], vec![0; ghosts]).unwrap();
    let mut x = if owner {
        upload(client, &[T::of_f64(1e20)])
    } else {
        let contribution = if comm.rank() == 1 { -1e20 } else { 3.0 };
        upload(client, &[T::of_i64(0), T::of_f64(contribution)])
    };
    map.scatterer(client, 1)
        .unwrap()
        .reverse(&mut x, ReverseOp::Add)
        .unwrap();
    if owner {
        assert_bits(
            &x.to_host().unwrap(),
            &[T::of_i64(3)],
            "owner then receive order",
        );
    }
}

fn scatter_ranks(client: &Client, block_bytes: Option<usize>) {
    let double = supports::<f64>(client);
    for n in 1..=4 {
        run_thread_ranks(n, |comm| {
            let layout = scatter_checks::Layout::new(&comm, 17, 48);
            let run = || {
                if n == 1 {
                    // With no peers both exchanges can legitimately be no-ops.
                    check_fill(client, 17);
                }
                if n == 2 {
                    large_halo::<u32>(&comm, client);
                    large_halo::<i32>(&comm, client);
                    large_halo::<f32>(&comm, client);
                    if double {
                        large_halo::<f64>(&comm, client);
                    }
                }
                if n == 3 {
                    cancellation::<f32>(&comm, client);
                    if double {
                        cancellation::<f64>(&comm, client);
                    }
                }
                for block in [1, 3] {
                    scatter_checks::check::<u32>(&comm, client, &layout, block);
                    scatter_checks::check::<i32>(&comm, client, &layout, block);
                    scatter_checks::check::<f32>(&comm, client, &layout, block);
                    if double {
                        scatter_checks::check::<f64>(&comm, client, &layout, block);
                    }
                }
            };
            if let Some(bytes) = block_bytes {
                with_cpu_block_bytes(bytes, || native_only(run));
            } else {
                run();
            }
        });
    }
}

#[test]
fn native_primitives_and_scatterer_parity_and_determinism() {
    let default = Client::cpu().unwrap();
    // The GPU of the run, checked against the same host references.
    let gpu = selected_gpu();
    if let Some(gpu) = &gpu {
        ordering(gpu);
        scatter_ranks(gpu, None);
    }
    let double = gpu.as_ref().filter(|gpu| supports::<f64>(gpu));
    let floats = gpu.as_ref().map(numeric::<f32>);
    let doubles = double.map(numeric::<f64>);
    let signed = gpu.as_ref().map(numeric::<i32>);
    let unsigned = gpu.as_ref().map(numeric::<u32>);
    let mut baseline = None;
    for threads in [
        None,
        Some(1),
        Some(2),
        Some(4),
        Some(std::thread::available_parallelism().unwrap().get()),
    ] {
        let client =
            threads.map_or_else(|| default.clone(), |n| Client::cpu_with_threads(n).unwrap());
        for bytes in [32768, 4096] {
            for _ in 0..2 {
                let bits = with_cpu_block_bytes(bytes, || {
                    native_only(|| {
                        ordering(&client);
                        let mut out = words(&numeric::<i32>(&client), &signed);
                        out.extend(words(&numeric::<u32>(&client), &unsigned));
                        out.extend(words(&numeric::<f32>(&client), &floats));
                        out.extend(words(&numeric::<f64>(&client), &doubles));
                        out
                    })
                });
                assert_eq!(baseline.get_or_insert_with(|| bits.clone()), &bits);
                scatter_ranks(&client, Some(bytes));
            }
        }
    }
}

/// The bits of `actual`, compared with the results of the GPU, if there is one: equal for integers,
/// within the tolerance for floats.
fn words<T: TestScalar>(actual: &[T], gpu: &Option<Vec<T>>) -> Vec<u64> {
    if let Some(gpu) = gpu {
        assert_eq!(actual.len(), gpu.len());
        for (&a, &b) in actual.iter().zip(gpu) {
            assert_value(
                a,
                b.host_f64(),
                b.host_f64().abs(),
                true,
                "parity with the GPU",
            );
        }
    }
    actual.iter().map(|v| v.bits()).collect()
}

#[test]
fn scatterer_rejects_mixed_backends_before_exchange() {
    use tetraloma_parallel::{CommDyn, IndexMap, ParallelError, ReverseOp, Serial};
    for (client, other, servers) in &mismatched_clients() {
        if *servers {
            continue; // two CubeCL servers: `ForeignHandle`, a test of tetraloma-parallel
        }
        let map = IndexMap::new(&Serial, 1).unwrap();
        let exchange = map.scatterer(client, 1).unwrap();
        let mut x = upload(other, &[1u32]);
        assert!(matches!(
            exchange.forward(&mut x),
            Err(ParallelError::BackendMismatch)
        ));
        assert!(matches!(
            exchange.reverse(&mut x, ReverseOp::Add),
            Err(ParallelError::BackendMismatch)
        ));
        assert!(matches!(
            exchange.reverse_agreed(&Serial, &mut x, ReverseOp::Add),
            Err(ParallelError::BackendMismatch)
        ));

        let result = run_thread_ranks(2, |comm| {
            let peer = 1 - comm.rank();
            let map =
                IndexMap::with_ghosts(&comm, 1, vec![peer as i64], vec![peer as i32]).unwrap();
            let sc = map.scatterer(client, 1).unwrap();
            let mut x = upload(if comm.rank() == 1 { other } else { client }, &[1u32, 2]);
            sc.reverse_agreed(&comm, &mut x, ReverseOp::Add)
        });
        assert!(matches!(result[1], Err(ParallelError::BackendMismatch)));
        assert!(matches!(
            result[0],
            Err(ParallelError::RemoteFailure { rank: 1 })
        ));
    }
}
