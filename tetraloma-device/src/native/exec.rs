//! Internal numerical dispatch. Not part of the stable API.

use std::{
    any::Any,
    ops::Range,
    rc::Rc,
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard, atomic::AtomicU32},
};

use rayon::{ThreadPool, prelude::*};

use crate::{
    AllocationId, Client, CubeElement, DeviceBuffer, DeviceClass, DeviceError, KernelKind,
    LaunchPlan, Result, VectorPolicy,
    native::buffer::NativeAllocation,
    simd::{Chunk, SimdTier, active_tier},
    testing,
};

/// Count a successful CubeCL launch, including every pass using a reused plan.
#[inline]
pub fn record_cubecl_launch() {
    testing::dispatched(false);
}

/// Snapshot taken on the caller, before any worker can run.
pub struct NativePlan {
    pool: Arc<ThreadPool>,
    tier: SimdTier,
    launch: LaunchPlan,
    tile: usize,
    block_bytes: usize,
    threads: usize,
}

impl NativePlan {
    /// Resolve policy and caller overrides through the same planner used by
    /// CubeCL, including its overflow checks and plan recorder.
    pub fn elementwise(
        client: &Client,
        kind: KernelKind,
        items: usize,
        elem_bytes: usize,
        max_vector: usize,
        live: usize,
    ) -> Result<Self> {
        let pool = client.native()?.pool.clone();
        let policy = VectorPolicy::for_client(client);
        let tile = policy.quad_tile(elem_bytes);
        // A test may simulate GPU launch limits or a much larger CPU. Keep
        // the user's simulated launch shape separate from executor limits.
        let block_bytes = VectorPolicy::for_class(DeviceClass::Cpu)
            .cpu_block_bytes(kind, elem_bytes)
            .expect("CPU policy always defines block bytes");
        let launch = LaunchPlan::elementwise(client, kind, items, elem_bytes, max_vector, live)?;
        // The pool itself is sized from available parallelism, TETRALOMA_CPU_THREADS,
        // or an explicit client count. Cap each dispatch separately by any scoped
        // thread cap and by the resolved launch shape (including CpuUnits::Performance).
        let threads = pool
            .current_num_threads()
            .min(testing::native_thread_cap())
            .min(launch.cube_dim.num_elems() as usize);
        Ok(Self {
            pool,
            tier: active_tier(),
            launch,
            tile,
            block_bytes,
            threads,
        })
    }

    /// The plan of an integer kernel: `len` items of 4 bytes, one at a time.
    pub fn scalar(client: &Client, len: usize) -> Result<Self> {
        Self::elementwise(client, KernelKind::Scalar, len, 4, 1, 1)
    }

    /// Logical elements in a vector.
    pub fn vector_size(&self) -> usize {
        self.launch.vector_size
    }

    /// Width of a tile of interleaved cells.
    pub fn quad_tile(&self) -> usize {
        self.tile
    }

    /// Physical width in bits on this CPU.
    pub fn register_bits(&self) -> usize {
        self.tier.register_bits()
    }

    /// Requested bytes per worker block before cache-line rounding.
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Maximum simultaneous worker tasks.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Logical items in a full block.
    pub fn chunk_size(&self) -> usize {
        self.launch.items_per_unit as usize * self.vector_size()
    }

    /// Padded logical item count covered by the resolved launch plan.
    pub fn padded_len(&self) -> usize {
        self.launch.num_vectors as usize * self.vector_size()
    }

    /// Logical items per worker job when partitioning `len` items on whole
    /// `grain`-item boundaries, giving at most `self.threads()` jobs.
    pub fn job_size_for(&self, len: usize, grain: usize) -> usize {
        assert!(grain > 0, "grain must be positive");
        job_size(len.max(1), grain, self.threads())
    }

    /// Logical items per worker job when partitioning `len` items on
    /// `self.chunk_size()` boundaries, giving at most `self.threads()` jobs.
    pub fn job_size(&self, len: usize) -> usize {
        self.job_size_for(len, self.chunk_size())
    }

    /// The items of one block for kernels with `values` numbers per item, in whole tiles of `tile`
    /// items: about [`chunk_size`](Self::chunk_size) numbers, so that costly items are shared out
    /// in small blocks. Panics if `tile` is 0.
    pub fn block_items(&self, values: usize, tile: usize) -> usize {
        assert!(tile > 0, "tile must be positive");
        (self.chunk_size() / values.max(1))
            .next_multiple_of(tile)
            .max(tile)
    }

    /// Run `chunk` on the calling thread with the host's widest registers, or one lane at a time
    /// if the plan resolved to vector size 1. A chunk should step by at most `vector_size()`.
    pub fn dispatch_simd<C: Chunk>(&self, chunk: C) -> C::Output {
        let tier = if self.vector_size() == 1 {
            SimdTier::Scalar
        } else {
            self.tier
        };
        tier.dispatch(chunk)
    }

    /// Dispatch the index ranges `(start, end)` of `grain` items (the last may be shorter) that
    /// cover `0..len`. For outputs that no split into slices can express.
    pub fn for_each_range(&self, len: usize, grain: usize, f: impl Fn(usize, usize) + Sync) {
        assert!(grain > 0, "grain must be positive");
        if len == 0 {
            return;
        }
        let job = self.job_size_for(len, grain);
        testing::dispatched(true);
        self.pool.install(|| {
            (0..len.div_ceil(job)).into_par_iter().for_each(|j| {
                let end = len.min((j * job).saturating_add(job));
                for start in (j * job..end).step_by(grain) {
                    f(start, end.min(start.saturating_add(grain)));
                }
            })
        });
    }

    /// Dispatch disjoint output blocks, passing their element offsets.
    pub fn for_each_mut<T: Send>(&self, data: &mut [T], f: impl Fn(usize, &mut [T]) + Sync) {
        self.for_each_grain_mut(data, self.chunk_size(), f)
    }

    /// Dispatch disjoint output blocks of `grain` elements, passing each
    /// block's starting element offset.
    pub fn for_each_grain_mut<T: Send>(
        &self,
        data: &mut [T],
        grain: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        assert!(grain > 0, "grain must be positive");
        dispatch_mut(&self.pool, self.threads(), data, grain, f)
    }

    /// Runs `f(i, row)` for every row `i` of `width` entries of `out`, in blocks of
    /// [`chunk_size`](Self::chunk_size) rows. Panics if `out` does not hold whole rows.
    pub fn for_each_row<T: Send>(
        &self,
        out: &mut [T],
        width: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        if out.is_empty() {
            return;
        }
        assert!(
            width > 0 && out.len().is_multiple_of(width),
            "output of whole rows"
        );
        let rows = out.len() / width;
        let grain = self.chunk_size().min(rows) * width;
        self.for_each_grain_mut(out, grain, |start, block| {
            for (i, row) in block.chunks_exact_mut(width).enumerate() {
                f(start / width + i, row);
            }
        });
    }

    /// [`for_each_row`](Self::for_each_row) for rows of uneven cost: every worker gets one run of
    /// whole blocks, of about the same cost. `cost(i)` is the cost of all rows before row `i`, for
    /// `i` up to the number of rows, and must not decrease.
    pub fn for_each_uneven_row<T: Send>(
        &self,
        out: &mut [T],
        width: usize,
        cost: impl Fn(usize) -> usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        if out.is_empty() {
            return;
        }
        assert!(
            width > 0 && out.len().is_multiple_of(width),
            "output of whole rows"
        );
        let (rows, threads) = (out.len() / width, self.threads());
        let grain = self.chunk_size().min(rows);
        let share = cost(rows).div_ceil(threads);
        let mut jobs = Vec::with_capacity(threads);
        let (mut start, mut rest) = (0, out);
        for job in 1..=threads {
            if start == rows {
                break;
            }
            // The first block with at least `job` shares before it starts the next job.
            let (mut first, mut last) = (start / grain, rows.div_ceil(grain));
            while first < last && job < threads {
                let mid = first.midpoint(last);
                if cost(mid * grain) < job * share {
                    first = mid + 1;
                } else {
                    last = mid;
                }
            }
            let end = (last * grain).min(rows);
            let (part, tail) = rest.split_at_mut((end - start) * width);
            if !part.is_empty() {
                jobs.push((start, part));
            }
            (start, rest) = (end, tail);
        }
        self.for_each_grain_mut(&mut jobs, 1, |_, job| {
            let (start, part) = &mut job[0];
            for (i, row) in part.chunks_exact_mut(width).enumerate() {
                f(*start + i, row);
            }
        });
    }

    /// Runs `f(start, planes)` on ranges of whole `grain`s (the last may be shorter) that cover
    /// `items`, a range within `0..stride`; at most one range per worker, so a kernel can allocate
    /// its scratch once per call. `planes[p]` is the range's part of plane `p`, which is
    /// `data[p * stride..][..stride]`. For kernels that write every plane of an item at once.
    /// Panics if `data` does not hold whole planes, or if `items` is not within a plane.
    pub fn for_each_planes_mut<T: Send>(
        &self,
        data: &mut [T],
        stride: usize,
        items: Range<usize>,
        grain: usize,
        f: impl Fn(usize, &mut [&mut [T]]) + Sync,
    ) {
        assert!(grain > 0, "grain must be positive");
        if data.is_empty() {
            return;
        }
        assert!(
            stride > 0 && data.len().is_multiple_of(stride),
            "output of whole planes"
        );
        assert!(
            items.start <= items.end && items.end <= stride,
            "items within a plane"
        );
        if items.is_empty() {
            return;
        }
        let (planes, first) = (data.len() / stride, items.start);
        let size = self.job_size_for(items.len(), grain);
        let jobs = items.len().div_ceil(size);
        let mut rest: Vec<_> = data
            .chunks_exact_mut(stride)
            .map(|plane| plane[items.clone()].chunks_mut(size))
            .collect();
        // One list for all jobs: the parts of a job's planes stand next to each other.
        let mut parts = Vec::with_capacity(jobs * planes);
        for _ in 0..jobs {
            parts.extend(rest.iter_mut().filter_map(Iterator::next));
        }
        self.for_each_grain_mut(&mut parts, planes, |at, parts| {
            f(first + at / planes * size, parts);
        });
    }

    /// Dispatch `N` equal-length output slices split at the same
    /// [`job_size`](Self::job_size) boundaries, passing each job's starting
    /// element offset and matched slice chunks.
    pub fn for_each_slices_mut<T: Send, const N: usize>(
        &self,
        outputs: [&mut [T]; N],
        f: impl Fn(usize, &mut [&mut [T]; N]) + Sync,
    ) {
        let Some(len) = outputs.first().map(|s| s.len()) else {
            return;
        };
        assert!(
            outputs.iter().all(|s| s.len() == len),
            "output slices must have equal length"
        );
        if len == 0 {
            return;
        }
        let size = self.job_size(len);
        let mut chunks = outputs.map(|out| out.chunks_mut(size));
        let mut jobs: Vec<_> = (0..len)
            .step_by(size)
            .map(|start| (start, chunks.each_mut().map(|c| c.next().unwrap())))
            .collect();
        self.for_each_grain_mut(&mut jobs, 1, |_, job| {
            let (start, streams) = &mut job[0];
            f(*start, streams);
        });
    }
}

/// The words of `slice` as atomics, for flags and bit masks that several workers may set. The
/// result must not depend on the order of the updates.
pub fn atomic_u32_slice(slice: &mut [u32]) -> &[AtomicU32] {
    AtomicU32::from_mut_slice(slice)
}

// Group adjacent chunks into at most 'threads' jobs. This caps actual
// concurrency even when the process pool is larger than the rank's budget.
fn job_size(len: usize, size: usize, threads: usize) -> usize {
    len.div_ceil(size).div_ceil(threads).saturating_mul(size)
}

fn dispatch_mut<T: Send>(
    pool: &ThreadPool,
    threads: usize,
    data: &mut [T],
    size: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if data.is_empty() {
        return;
    }
    let job = job_size(data.len(), size, threads);
    testing::dispatched(true);
    pool.install(|| {
        data.par_chunks_mut(job).enumerate().for_each(|(j, group)| {
            for (i, chunk) in group.chunks_mut(size).enumerate() {
                f(j * job + i * size, chunk);
            }
        })
    });
}

/// Run read-only chunks on pool workers, including with a cap of one.
pub fn par_chunks<T: Sync>(client: &Client, data: &[T], size: usize, f: impl Fn(&[T]) + Sync) {
    let pool = &client.native().expect("native CPU client").pool;
    assert!(size > 0, "chunk size must be positive");
    if data.is_empty() {
        return;
    }
    let job = job_size(
        data.len(),
        size,
        pool.current_num_threads().min(testing::native_thread_cap()),
    );
    testing::dispatched(true);
    pool.install(|| {
        data.par_chunks(job)
            .for_each(|group| group.chunks(size).for_each(&f))
    });
}

/// Run disjoint mutable chunks on the client's bounded pool.
pub fn par_chunks_mut<T: Send>(
    client: &Client,
    data: &mut [T],
    size: usize,
    f: impl Fn(&mut [T]) + Sync,
) {
    let pool = &client.native().expect("native CPU client").pool;
    assert!(size > 0, "chunk size must be positive");
    dispatch_mut(
        pool,
        pool.current_num_threads().min(testing::native_thread_cap()),
        data,
        size,
        |_, xs| f(xs),
    );
}

// Erase only the lock's payload type to sort heterogeneous argument lists.
// Downcasting the guard's referent recovers typed slices without pointer casts.
type Data = dyn Any + Send + Sync;

/// A read or write request for one entire padded buffer.
pub struct Access<'a> {
    id: AllocationId,
    lock: &'a RwLock<Data>,
    write: bool,
}

impl<'a> Access<'a> {
    /// Shared input.
    pub fn read<T: CubeElement>(buffer: &'a DeviceBuffer<T>) -> Result<Self> {
        Ok(Self {
            id: buffer.allocation_id(),
            lock: buffer.native()?,
            write: false,
        })
    }

    /// Exclusive output.
    pub fn write<T: CubeElement>(buffer: &'a mut DeviceBuffer<T>) -> Result<Self> {
        Ok(Self {
            write: true,
            ..Self::read(buffer)?
        })
    }
}

enum Guard<'a> {
    Read(Rc<RwLockReadGuard<'a, Data>>),
    Write(RwLockWriteGuard<'a, Data>),
}

/// Locked kernel argument. Drop on the caller after synchronous dispatch.
pub struct Borrow<'a>(Guard<'a>);

impl Borrow<'_> {
    /// The padded input. T must match the requested buffer.
    pub fn slice<T: CubeElement>(&self) -> &[T] {
        let data: &Data = match &self.0 {
            Guard::Read(g) => &***g,
            Guard::Write(g) => &**g,
        };
        data.downcast_ref::<NativeAllocation<T>>()
            .expect("wrong buffer type")
    }

    /// The padded output. Requires write access and the original element type.
    pub fn slice_mut<T: CubeElement>(&mut self) -> &mut [T] {
        let Guard::Write(g) = &mut self.0 else {
            panic!("read-only argument")
        };
        g.downcast_mut::<NativeAllocation<T>>()
            .expect("wrong buffer type")
    }
}

/// Acquire the whole argument list at once, in allocation order, returning
/// guards in argument order. Repeated reads share one lock. Stage aliased
/// inputs before requesting writes. Never nest calls while holding guards.
pub fn borrow<const N: usize>(args: [Access<'_>; N]) -> Result<[Borrow<'_>; N]> {
    let mut order: [usize; N] = std::array::from_fn(|i| i);
    order.sort_unstable_by_key(|&i| args[i].id);
    for &[i, j] in order.array_windows::<2>() {
        if args[i].id == args[j].id && (args[i].write || args[j].write) {
            return Err(DeviceError::UnsupportedBackend("aliased native output"));
        }
    }
    let mut guards = [const { None }; N];
    let mut previous = None;
    for i in order {
        let arg = &args[i];
        let guard = if let Some((id, j)) = previous
            && arg.id == id
        {
            match &guards[j] {
                Some(Borrow(Guard::Read(g))) => Guard::Read(Rc::clone(g)),
                _ => unreachable!("duplicate writes already rejected"),
            }
        } else if arg.write {
            Guard::Write(crate::native::buffer::write(arg.lock))
        } else {
            Guard::Read(Rc::new(crate::native::buffer::read(arg.lock)))
        };
        guards[i] = Some(Borrow(guard));
        previous = Some((arg.id, i));
    }
    Ok(guards.map(Option::unwrap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{copy, testing::*};

    #[test]
    fn native_exec_borrows_and_dispatches_deterministically() {
        let c = Client::cpu_with_threads(3).unwrap();
        let a = DeviceBuffer::from_host(&c, &[5u32; 17]).unwrap();
        let alias = a.share();
        let mut out = DeviceBuffer::<f64>::uninit(&c, 17).unwrap();
        let [mut dst, src, src2] = borrow([
            Access::write(&mut out).unwrap(),
            Access::read(&a).unwrap(),
            Access::read(&alias).unwrap(),
        ])
        .unwrap();
        let input = src.slice::<u32>();
        assert!(std::ptr::eq(input, src2.slice::<u32>()));
        let plan = with_cpu_block_bytes(4096, || {
            with_quad_tile(8, || {
                NativePlan::elementwise(&c, KernelKind::Copy, 17, 8, 16, 1).unwrap()
            })
        });
        assert_eq!((plan.block_bytes(), plan.quad_tile()), (4096, 8));
        assert_eq!(plan.register_bits(), active_tier().register_bits());
        plan.for_each_mut(dst.slice_mut::<f64>(), |i, chunk| {
            for (x, &y) in chunk.iter_mut().zip(&input[i..]) {
                *x = f64::from(y);
            }
        });
        assert_eq!(&dst.slice::<f64>()[..17], &[5.; 17]);
        assert_eq!(&dst.slice::<f64>()[17..], &[0.; 15]);
    }

    #[test]
    fn scalar_plan_and_for_each_row_visit_every_row_once() {
        for (threads, rows) in [(1, 5), (3, 4097), (4, 0)] {
            let c = Client::cpu_with_threads(threads).unwrap();
            let plan = NativePlan::scalar(&c, rows).unwrap();
            assert_eq!(plan.vector_size(), 1);
            let mut out = vec![0u32; 3 * rows];
            plan.for_each_row(&mut out, 3, |i, row| {
                assert_eq!(row.len(), 3);
                for (k, x) in row.iter_mut().enumerate() {
                    *x += (3 * i + k + 1) as u32;
                }
            });
            assert!(out.iter().enumerate().all(|(i, &x)| x == i as u32 + 1));
        }
        // An empty output has no width to split by.
        let plan = NativePlan::scalar(&Client::cpu().unwrap(), 0).unwrap();
        plan.for_each_row(&mut [0u32; 0], 0, |_, _| unreachable!());
    }

    #[test]
    #[should_panic(expected = "output of whole rows")]
    fn for_each_row_rejects_a_partial_row() {
        let plan = NativePlan::scalar(&Client::cpu().unwrap(), 2).unwrap();
        plan.for_each_row(&mut [0u32; 7], 3, |_, _| {});
    }

    #[test]
    fn uneven_rows_are_shared_out_within_the_thread_cap() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use std::time::{Duration, Instant};
        const ROWS: usize = 100_000;
        let c = Client::cpu_with_threads(4).unwrap();
        let plan = with_performance_cores(Some(2), || {
            with_cpu_units(crate::CpuUnits::Performance, || {
                NativePlan::scalar(&c, ROWS).unwrap()
            })
        });
        assert_eq!(plan.threads(), 2);
        // The first 1000 rows cost as much as all others, so the second job starts near them. Row
        // 0 waits for rows that an equal number of rows a job would give to its own worker.
        let cost = |i: usize| i + 99 * i.min(1000);
        let [done, running, most, seen] = [const { AtomicUsize::new(0) }; 4];
        let mut out = vec![0u32; 2 * ROWS];
        let (_, counts) = record_backend_launches(|| {
            plan.for_each_uneven_row(&mut out, 2, cost, |i, row| {
                most.fetch_max(running.fetch_add(1, SeqCst) + 1, SeqCst);
                if i == 0 {
                    let start = Instant::now();
                    while done.load(SeqCst) < ROWS / 4 && start.elapsed() < Duration::from_secs(20)
                    {
                        std::hint::spin_loop();
                    }
                    seen.store(done.load(SeqCst), SeqCst);
                } else if (ROWS / 4..ROWS / 2).contains(&i) {
                    done.fetch_add(1, SeqCst);
                }
                for (k, x) in row.iter_mut().enumerate() {
                    *x += (2 * i + k + 1) as u32;
                }
                running.fetch_sub(1, SeqCst);
            });
            plan.for_each_uneven_row(&mut [0u32; 0], 0, cost, |_, _| panic!("no rows"));
        });
        assert_eq!((counts.native, counts.cubecl), (1, 0));
        assert!(out.iter().enumerate().all(|(i, &x)| x == i as u32 + 1));
        assert!(most.into_inner() <= 2, "more workers than the plan has");
        // With as many rows a job the wait ends at its deadline and none of these rows is done.
        assert_eq!(seen.into_inner(), ROWS / 4, "row 0 held up its share");
    }

    #[test]
    fn uneven_rows_are_visited_once_for_any_cost() {
        for (threads, rows) in [(1, 5), (3, 1), (3, 4096), (3, 4097), (4, 20_000)] {
            let c = Client::cpu_with_threads(threads).unwrap();
            let plan = with_cpu_units(crate::CpuUnits::All, || {
                with_cpu_block_bytes(4096, || NativePlan::scalar(&c, rows).unwrap())
            });
            assert_eq!((plan.threads(), plan.chunk_size()), (threads, 1024));
            // Even costs, none at all, everything in the first row or in the last one.
            let costs: [fn(usize, usize) -> usize; 4] = [
                |i, _| i,
                |_, _| 0,
                |i, _| usize::MAX * usize::from(i > 0),
                |i, rows| usize::MAX * usize::from(i == rows),
            ];
            for cost in costs {
                let mut out = vec![0u32; 3 * rows];
                plan.for_each_uneven_row(
                    &mut out,
                    3,
                    |i| cost(i, rows),
                    |i, row| {
                        for (k, x) in row.iter_mut().enumerate() {
                            *x += (3 * i + k + 1) as u32;
                        }
                    },
                );
                assert!(out.iter().enumerate().all(|(i, &x)| x == i as u32 + 1));
            }
        }
    }

    #[test]
    #[should_panic(expected = "output of whole rows")]
    fn for_each_uneven_row_rejects_a_partial_row() {
        let plan = NativePlan::scalar(&Client::cpu().unwrap(), 2).unwrap();
        plan.for_each_uneven_row(&mut [0u32; 7], 3, |i| i, |_, _| {});
    }

    #[test]
    fn unsupported_aliases_fail_without_relocking() {
        let c = Client::cpu().unwrap();
        let mut a = DeviceBuffer::<u32>::uninit(&c, 1).unwrap();
        let mut b = a.share();
        assert!(borrow([Access::read(&a).unwrap(), Access::write(&mut b).unwrap()]).is_err());
        assert!(
            borrow([
                Access::write(&mut a).unwrap(),
                Access::write(&mut b).unwrap()
            ])
            .is_err()
        );
        copy(&a, &mut b).unwrap();
    }

    #[test]
    fn for_each_planes_mut_covers_every_plane_once() {
        let client = Client::cpu_with_threads(3).unwrap();
        let plan = NativePlan::scalar(&client, 100).unwrap();
        for (planes, stride, range, grain) in [
            (1, 1, 0..1, 16),
            (3, 16, 0..16, 16),
            (4, 100, 0..100, 16),
            (30, 257, 0..257, 1),
            (3, 100, 16..80, 16),
            (5, 100, 7..100, 16),
        ] {
            let mut data = vec![0usize; planes * stride];
            let jobs = std::sync::atomic::AtomicUsize::new(0);
            plan.for_each_planes_mut(&mut data, stride, range.clone(), grain, |start, parts| {
                jobs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                assert_eq!(parts.len(), planes);
                assert_eq!((start - range.start) % grain, 0);
                for (p, part) in parts.iter_mut().enumerate() {
                    for (i, x) in part.iter_mut().enumerate() {
                        *x += p * stride + start + i + 1;
                    }
                }
            });
            assert!((1..=3).contains(&jobs.into_inner()));
            // Only the items of the range are visited, each once.
            assert!(data.iter().enumerate().all(|(i, &x)| {
                let inside = range.contains(&(i % stride));
                x == if inside { i + 1 } else { 0 }
            }));
        }
        plan.for_each_planes_mut(&mut [0u8; 0], 0, 0..0, 1, |_, _| panic!("no items"));
        plan.for_each_planes_mut(&mut [0u8; 6], 3, 2..2, 1, |_, _| panic!("no items"));
    }

    #[test]
    #[should_panic(expected = "output of whole planes")]
    fn for_each_planes_mut_rejects_a_partial_plane() {
        let client = Client::cpu_with_threads(1).unwrap();
        let plan = NativePlan::scalar(&client, 16).unwrap();
        // Also for an empty range.
        plan.for_each_planes_mut(&mut [0u8; 7], 3, 2..2, 1, |_, _| {});
    }

    #[test]
    #[should_panic(expected = "items within a plane")]
    fn for_each_planes_mut_rejects_items_beyond_a_plane() {
        let client = Client::cpu_with_threads(1).unwrap();
        let plan = NativePlan::scalar(&client, 16).unwrap();
        plan.for_each_planes_mut(&mut [0u8; 6], 3, 5..5, 1, |_, _| {});
    }

    #[test]
    #[should_panic(expected = "tile must be positive")]
    fn block_items_rejects_an_empty_tile() {
        let client = Client::cpu_with_threads(1).unwrap();
        NativePlan::scalar(&client, 16).unwrap().block_items(1, 0);
    }

    #[test]
    fn block_items_are_whole_tiles_of_about_a_block() {
        let c = Client::cpu_with_threads(1).unwrap();
        let plan = with_cpu_block_bytes(4096, || NativePlan::scalar(&c, 1).unwrap());
        assert_eq!(plan.chunk_size(), 1024);
        for (values, tile, want) in [
            (0, 16, 1024),
            (1, 16, 1024),
            (100, 16, 16),
            (30, 16, 48),
            (30, 1, 34),
            (5000, 8, 8),
        ] {
            assert_eq!(plan.block_items(values, tile), want, "{values} {tile}");
        }
    }

    #[test]
    fn opposite_copy_directions_share_one_lock_order() {
        let c = Client::cpu_with_threads(1).unwrap();
        let d = Client::cpu_with_threads(2).unwrap();
        let a = DeviceBuffer::from_host(&c, &[1u32; 8193]).unwrap();
        let b = DeviceBuffer::from_host(&d, &[2u32; 8193]).unwrap();
        let start = std::sync::Barrier::new(2);
        let run = |src: &DeviceBuffer<u32>, mut dst: DeviceBuffer<u32>| {
            start.wait();
            for _ in 0..16 {
                copy(src, &mut dst).unwrap();
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| run(&a, b.share()));
            run(&b, a.share());
        });
        let result = a.to_host().unwrap();
        assert!(matches!(result[0], 1 | 2));
        assert!(result.iter().all(|x| *x == result[0]));
        assert_eq!(b.to_host().unwrap(), result);
    }

    #[test]
    #[should_panic(expected = "chunk size must be positive")]
    fn empty_read_still_checks_chunk_size() {
        par_chunks::<u32>(&Client::cpu().unwrap(), &[], 0, |_| {});
    }

    #[test]
    #[should_panic(expected = "chunk size must be positive")]
    fn empty_write_still_checks_chunk_size() {
        par_chunks_mut::<u32>(&Client::cpu().unwrap(), &mut [], 0, |_| {});
    }

    #[test]
    fn caught_worker_panic_allows_overwriting_output_and_aliases() {
        let c = Client::cpu_with_threads(2).unwrap();
        let mut dst = DeviceBuffer::from_host(&c, &[0u32; 17]).unwrap();
        let mut src = DeviceBuffer::from_host(&c, &[1u32; 17]).unwrap();
        let mut alias = src.share();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let [mut guard] = borrow([Access::write(&mut src).unwrap()]).unwrap();
            par_chunks_mut(&c, guard.slice_mut::<u32>(), 16, |chunk| {
                chunk[0] = 2;
                panic!("aborted output");
            });
        }));
        assert!(panic.is_err());
        // The partial result is unspecified but the allocation must remain usable.
        assert_eq!(src.to_host().unwrap().len(), 17);
        alias.write_host(&[7; 17]).unwrap();
        copy(&src, &mut dst).unwrap();
        assert_eq!(dst.to_host().unwrap(), [7; 17]);
        crate::fill(&mut src, 5).unwrap();
        copy(&src, &mut alias).unwrap();
        assert_eq!(alias.to_host().unwrap(), [5; 17]);
    }

    #[test]
    fn worker_panics_propagate_to_the_caller() {
        let c = Client::cpu_with_threads(1).unwrap();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            par_chunks(&c, &[0], 1, |_| panic!("worker panic"));
        }));
        assert_eq!(
            panic.unwrap_err().downcast_ref::<&str>(),
            Some(&"worker panic")
        );
    }

    #[test]
    fn job_sizing_and_multi_slice_dispatch_match_plan_limits() {
        let c = Client::cpu_with_threads(3).unwrap();
        let plan = with_cpu_units(crate::CpuUnits::All, || {
            with_cpu_block_bytes(4096, || {
                NativePlan::elementwise(&c, KernelKind::Scalar, 5000, 4, 1, 1).unwrap()
            })
        });
        assert_eq!(plan.threads(), 3);
        assert_eq!(plan.padded_len(), crate::pad_len(5000).unwrap());
        assert_eq!(plan.job_size(0), plan.chunk_size());
        assert!(5000usize.div_ceil(plan.job_size(5000)) <= plan.threads());
        assert!(100usize.div_ceil(plan.job_size_for(100, 7)) <= plan.threads());
        assert_eq!(plan.job_size_for(100, 7) % 7, 0);

        // Empty slices must not dispatch.
        let (_, counts) = record_backend_launches(|| {
            plan.for_each_slices_mut::<u32, 2>([&mut [], &mut []], |_, _| panic!("empty dispatch"));
            plan.for_each_slices_mut::<u32, 0>([], |_, _| panic!("zero slices"));
        });
        assert_eq!((counts.native, counts.cubecl), (0, 0));

        // Matched multi-slice dispatch writes every element with exact offsets.
        let mut a = vec![0u32; 5000];
        let mut b = vec![0u32; 5000];
        let (_, counts) = record_backend_launches(|| {
            plan.for_each_slices_mut([&mut a[..], &mut b[..]], |start, [x, y]| {
                for (i, (u, v)) in x.iter_mut().zip(y.iter_mut()).enumerate() {
                    let idx = (start + i) as u32;
                    *u = idx;
                    *v = idx * 3 + 1;
                }
            });
        });
        assert_eq!((counts.native, counts.cubecl), (1, 0));
        assert!(a.iter().enumerate().all(|(i, &v)| v == i as u32));
        assert!(b.iter().enumerate().all(|(i, &v)| v == i as u32 * 3 + 1));
    }

    #[test]
    fn dispatch_simd_honours_scalar_override_and_active_tier() {
        use crate::{
            VectorSizeOverride,
            native_simd::{SimdArch, SimdVec},
        };
        struct Lanes;
        impl Chunk for Lanes {
            type Output = [usize; 2];
            #[inline(always)]
            fn run<A: SimdArch>(self, _: A) -> [usize; 2] {
                [A::F32::LANES, A::F64::LANES]
            }
        }
        let c = Client::cpu_with_threads(1).unwrap();
        let lanes = |v| {
            let plan = with_vector_size(v, || {
                NativePlan::elementwise(&c, KernelKind::GeomFactors, 64, 4, 16, 1).unwrap()
            });
            plan.dispatch_simd(Lanes)
        };
        let active = active_tier();
        assert_eq!(lanes(VectorSizeOverride::Scalar), [1, 1]);
        assert_eq!(
            lanes(VectorSizeOverride::Widest),
            [active.lanes::<f32>(), active.lanes::<f64>()]
        );
    }

    #[test]
    fn for_each_range_and_atomic_u32_slice_run_deterministically() {
        use std::sync::atomic::Ordering::Relaxed;
        for threads in [1, 3] {
            let c = Client::cpu_with_threads(threads).unwrap();
            let plan = NativePlan::elementwise(&c, KernelKind::Scalar, 1000, 4, 1, 1).unwrap();
            let (_, counts) = record_backend_launches(|| {
                plan.for_each_range(0, 7, |_, _| panic!("empty dispatch"));
            });
            assert_eq!((counts.native, counts.cubecl), (0, 0));

            // Item i sets bit i mod 32 of word i mod 10 and counts itself.
            let (mut bits, mut seen) = (vec![0u32; 10], vec![0u32; 1000]);
            let (_, counts) = record_backend_launches(|| {
                let (bits, seen) = (atomic_u32_slice(&mut bits), atomic_u32_slice(&mut seen));
                plan.for_each_range(1000, 7, |start, end| {
                    assert!(start % 7 == 0 && (end - start == 7 || end == 1000));
                    for i in start..end {
                        bits[i % 10].fetch_or(1 << (i % 32), Relaxed);
                        seen[i].fetch_add(1, Relaxed);
                    }
                });
            });
            assert_eq!((counts.native, counts.cubecl), (1, 0));
            assert_eq!(seen, [1; 1000]);
            let want: Vec<u32> = (0..10)
                .map(|w| (w..1000).step_by(10).fold(0, |b, i| b | 1 << (i % 32)))
                .collect();
            assert_eq!(bits, want);
        }
    }

    #[test]
    #[should_panic(expected = "grain must be positive")]
    fn for_each_range_rejects_zero_grain() {
        let c = Client::cpu_with_threads(1).unwrap();
        let plan = NativePlan::elementwise(&c, KernelKind::Scalar, 1, 4, 1, 1).unwrap();
        plan.for_each_range(0, 0, |_, _| {});
    }

    #[test]
    #[should_panic(expected = "grain must be positive")]
    fn job_size_for_rejects_zero_grain() {
        let c = Client::cpu_with_threads(1).unwrap();
        let plan = NativePlan::elementwise(&c, KernelKind::Scalar, 1, 4, 1, 1).unwrap();
        let _ = plan.job_size_for(1, 0);
    }

    #[test]
    #[should_panic(expected = "output slices must have equal length")]
    fn for_each_slices_mut_rejects_unequal_lengths() {
        let c = Client::cpu_with_threads(1).unwrap();
        let plan = NativePlan::elementwise(&c, KernelKind::Scalar, 4, 4, 1, 1).unwrap();
        let mut a = [0u32; 3];
        let mut b = [0u32; 4];
        plan.for_each_slices_mut([&mut a[..], &mut b[..]], |_, _| {});
    }

    #[test]
    fn performance_core_cap_limits_dispatch_without_resizing_pool() {
        let c = Client::cpu_with_threads(4).unwrap();
        assert_eq!(c.native().unwrap().pool.current_num_threads(), 4);
        assert_eq!(c.properties().hardware.num_cpu_cores, Some(4));

        let all_plan = with_cpu_units(crate::CpuUnits::All, || {
            NativePlan::elementwise(&c, KernelKind::Reduce, 100_000, 4, 16, 2).unwrap()
        });
        assert_eq!(all_plan.threads(), 4);

        let perf_plan = with_performance_cores(Some(2), || {
            with_cpu_units(crate::CpuUnits::Performance, || {
                NativePlan::elementwise(&c, KernelKind::Reduce, 100_000, 4, 16, 2).unwrap()
            })
        });
        assert_eq!(perf_plan.threads(), 2);
        assert!(100_000usize.div_ceil(perf_plan.job_size(100_000)) <= 2);
        // The underlying pool and synthesized client properties are unchanged.
        assert_eq!(c.native().unwrap().pool.current_num_threads(), 4);
        assert_eq!(c.properties().hardware.num_cpu_cores, Some(4));
    }
}
