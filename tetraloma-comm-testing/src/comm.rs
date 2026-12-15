//! `ThreadComm`: an in-process communicator with one thread per rank, so that multi-rank code
//! runs in `cargo test` (docs/plans/M6.md, T2).
//!
//! Every collective is built from point-to-point messages through one mailbox per (source,
//! destination) pair. Mailboxes are FIFO, so the messages of successive collectives match up as
//! long as every rank calls the same collectives in the same order, which `CommDyn` requires
//! anyway. Reductions and scans combine the contributions in rank order, so their results are
//! deterministic.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::rc::Rc;
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};

use tetraloma_comm::{CommDyn, CommError, DType, Neighbourhood, ReduceOp};

type Result<T> = core::result::Result<T, CommError>;

/// The state the ranks of one [`ThreadComm::run`] share.
struct Shared {
    size: usize,
    state: Mutex<State>,
    wake: Condvar,
}

struct State {
    /// The messages from `src` to `dst` at `src * size + dst`, oldest first.
    queues: Vec<VecDeque<Vec<u8>>>,
    /// A rank has panicked: every waiting rank gives up.
    poisoned: bool,
}

/// The panic message of a rank that gives up because another rank panicked.
const POISONED: &str = "ThreadComm: another rank panicked";

/// Environment variable overriding the concurrent rank-thread budget of [`ThreadComm::run`].
const THREAD_COMM_BUDGET_VAR: &str = "TETRALOMA_THREAD_COMM_BUDGET";

fn default_budget_for(cores: usize, cpu_backend: bool) -> usize {
    let divisor = if cpu_backend { 4 } else { 2 };
    (cores / divisor).max(1)
}

fn parse_budget(override_val: Option<&str>, cores: usize, cpu_backend: bool) -> usize {
    match override_val {
        Some(raw) if !raw.is_empty() => raw
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                panic!("{THREAD_COMM_BUDGET_VAR}={raw:?}: expected a positive integer")
            }),
        _ => default_budget_for(cores, cpu_backend),
    }
}

struct BudgetState {
    free: usize,
    /// FIFO ticket queue so large requests (e.g. 5–8 ranks) cannot starve behind smaller ones.
    queue: VecDeque<u64>,
    next_ticket: u64,
}

/// The rank threads that the [`ThreadComm::run`] calls of a process may have at once: a quarter
/// of the hardware threads on the CPU runtime and half on GPU backends, at least one (overridden
/// by `TETRALOMA_THREAD_COMM_BUDGET`). The ranks of every test of a test executable submit to
/// one CubeCL device thread, and CubeCL 0.11 spins while that device's queue is full
/// (docs/cubecl-upstream.md, C14). Without a limit `io_threads` on the CPU runtime spent about
/// 70% of its CPU time spinning and ran for over half an hour; in 2026-11-05 measurements
/// (before FIFO) it took 808 s with the hardware threads as the limit, 311 s with half and
/// 287 s with a quarter (M6 Mac mini, 12 cores).
struct RankBudget {
    state: Mutex<BudgetState>,
    wake: Condvar,
    total: usize,
}

impl RankBudget {
    fn new(total: usize) -> Self {
        let total = total.max(1);
        RankBudget {
            state: Mutex::new(BudgetState {
                free: total,
                queue: VecDeque::new(),
                next_ticket: 0,
            }),
            wake: Condvar::new(),
            total,
        }
    }

    fn acquire(&self, n: usize) -> usize {
        let n = n.min(self.total);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.queue.push_back(ticket);
        while state.queue.front() != Some(&ticket) || state.free < n {
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.queue.pop_front();
        state.free -= n;
        // Throughput-only: if permits remain after admission, wake the next queued waiter.
        if state.free > 0 && !state.queue.is_empty() {
            self.wake.notify_all();
        }
        n
    }

    fn release(&self, n: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.free += n;
        self.wake.notify_all();
    }
}

/// Environment variable naming the test device, read here to pick the default rank budget
/// without depending on the device test-support crate.
const TEST_DEVICE_VAR: &str = "TETRALOMA_TEST_DEVICE";

/// Whether `TETRALOMA_TEST_DEVICE` selects either CPU backend, including the default.
fn is_cpu_backend(device_env: Option<&str>) -> bool {
    matches!(
        device_env,
        None | Some("" | "cpu" | "cubecl-cpu" | "native-cpu")
    )
}

static RANK_BUDGET: LazyLock<RankBudget> = LazyLock::new(|| {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let device_env = std::env::var(TEST_DEVICE_VAR).ok();
    let cpu_backend = is_cpu_backend(device_env.as_deref());
    let override_val = std::env::var(THREAD_COMM_BUDGET_VAR).ok();
    RankBudget::new(parse_budget(override_val.as_deref(), cores, cpu_backend))
});

/// Rank threads taken from [`RANK_BUDGET`] until dropped.
struct RankPermit(usize);

impl RankPermit {
    /// Waits in FIFO order for `n` rank threads, at most the whole budget, so that a run with
    /// more ranks than the budget starts once it has the budget to itself and cannot starve.
    fn take(n: usize) -> Self {
        RankPermit(RANK_BUDGET.acquire(n))
    }
}

impl Drop for RankPermit {
    fn drop(&mut self) {
        RANK_BUDGET.release(self.0);
    }
}

type Job = Box<dyn FnOnce() + Send + 'static>;

/// One persistent worker thread in [`WorkerPool`].
struct Worker {
    queue: Mutex<VecDeque<Job>>,
    wake: Condvar,
}

impl Worker {
    fn spawn(id: usize) -> Arc<Self> {
        let worker = Arc::new(Self {
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        });
        let w = Arc::clone(&worker);
        std::thread::Builder::new()
            .name(format!("thread-comm-{id}"))
            .spawn(move || {
                loop {
                    let job = {
                        let mut q = w.queue.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = w.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front().unwrap()
                    };
                    job();
                }
            })
            .expect("spawn a ThreadComm worker thread");
        worker
    }

    fn enqueue(&self, job: Job) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(job);
        self.wake.notify_one();
    }
}

struct PoolState {
    idle: Vec<Arc<Worker>>,
    next_id: usize,
}

/// Process-wide pool of reusable worker threads for [`ThreadComm::run`].
///
/// Reusing persistent OS threads bounds `ThreadComm`'s own share of process threads to
/// `max(budget, max_ranks)` across any number of `ThreadComm::run` calls (instead of spawning `n`
/// fresh threads per call and consuming sequential CubeCL `StreamId`s; `docs/cubecl-upstream.md`,
/// C26). Note that `libtest` still spawns one thread per `#[test]` independently.
struct WorkerPool {
    state: Mutex<PoolState>,
}

impl WorkerPool {
    fn new() -> Self {
        Self {
            state: Mutex::new(PoolState {
                idle: Vec::new(),
                next_id: 0,
            }),
        }
    }

    fn checkout(&self, n: usize) -> PoolReturnGuard<'_> {
        let mut guard = PoolReturnGuard(self, Vec::with_capacity(n));
        let first_new_id = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let reuse = n.min(state.idle.len());
            let split = state.idle.len() - reuse;
            guard.1.extend(state.idle.drain(split..));
            let need = n - reuse;
            let id = state.next_id;
            state.next_id += need;
            id
        };
        let need = n - guard.1.len();
        for offset in 0..need {
            guard.1.push(Worker::spawn(first_new_id + offset));
        }
        guard
    }

    fn checkin(&self, workers: Vec<Arc<Worker>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.idle.extend(workers);
    }

    #[cfg(test)]
    fn spawned(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).next_id
    }
}

static WORKER_POOL: LazyLock<WorkerPool> = LazyLock::new(WorkerPool::new);

struct PoolReturnGuard<'a>(&'a WorkerPool, Vec<Arc<Worker>>);

impl Drop for PoolReturnGuard<'_> {
    fn drop(&mut self) {
        let workers = std::mem::take(&mut self.1);
        self.0.checkin(workers);
    }
}

struct CompletionGuard {
    done: Arc<(Mutex<usize>, Condvar)>,
    dispatched: usize,
}

impl CompletionGuard {
    fn wait(&self) {
        let (lock, cvar) = &*self.done;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count < self.dispatched {
            count = cvar.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for CompletionGuard {
    fn drop(&mut self) {
        self.wait();
    }
}

struct SignalOnDrop(Arc<(Mutex<usize>, Condvar)>);

impl Drop for SignalOnDrop {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
        cvar.notify_one();
    }
}

/// One rank of an in-process group of ranks, each on its own pooled worker thread; made by
/// [`ThreadComm::run`].
///
/// All `CommDyn` operations are supported: `raw()` (feature `mpi`) is `None`, so a
/// [`Neighbourhood`] on a `ThreadComm` keeps its rank lists, and `duplicate()` is a clone
/// that refers to the same group.
///
/// Worker threads are reused across [`ThreadComm::run`] calls, so thread-local and
/// `ThreadId`-keyed state (such as per-thread log buffers or CubeCL streams) carries over between
/// calls, and stdout/stderr printed inside `f` is not captured per test by `libtest`. The
/// `tetraloma_device::testing::with_*` overrides are thread-local and are not propagated to the
/// rank threads: set them inside the closure (their guards restore on drop), or use
/// `TETRALOMA_VECTOR_SIZE`.
///
/// # Example
///
/// ```
/// use tetraloma_comm::{CommDyn, CommExt};
/// use tetraloma_comm_testing::ThreadComm;
///
/// let sums = ThreadComm::run(3, |comm| comm.sum(comm.rank() as u64));
/// assert_eq!(sums, [3, 3, 3]);
/// let before = ThreadComm::run(3, |comm| comm.exscan_sum(1_i32));
/// assert_eq!(before, [0, 1, 2]);
/// ```
#[derive(Clone)]
pub struct ThreadComm {
    rank: usize,
    shared: Arc<Shared>,
}

impl ThreadComm {
    /// Runs `f` on `n` ranks, one pooled worker thread each, and returns the results in rank
    /// order. The calls of one process share a FIFO rank-thread budget (a quarter of the hardware
    /// threads on the CPU runtime, half on GPU backends, at least one, or
    /// `TETRALOMA_THREAD_COMM_BUDGET` if set): a call waits in arrival order until enough earlier
    /// calls finish (a call with more ranks than the budget, until it is the only one). Worker
    /// threads are reused across calls so each test binary creates `O(max(budget, max_ranks))`
    /// threads in total. Do not call it from inside `f`.
    ///
    /// # Panics
    ///
    /// If `n` is 0, or if `f` panics on any rank: the other ranks stop at their next
    /// communication, and the first panic that is not such a stop is resumed here.
    pub fn run<R: Send>(n: usize, f: impl Fn(ThreadComm) -> R + Sync) -> Vec<R> {
        assert!(n > 0, "ThreadComm::run needs at least one rank");
        // Drop order (reverse of declaration): `completion` waits for all workers to finish and
        // drop their borrows of `f` and `slots`, then `slots` is owned exclusively, then `workers`
        // are returned to `WORKER_POOL`, then `_permit` releases the budget so the next waiting
        // caller sees the returned workers already idle.
        let _permit = RankPermit::take(n);
        let workers = WORKER_POOL.checkout(n);
        let shared = Arc::new(Shared {
            size: n,
            state: Mutex::new(State {
                queues: (0..n * n).map(|_| VecDeque::new()).collect(),
                poisoned: false,
            }),
            wake: Condvar::new(),
        });
        let slots: Vec<Mutex<Option<std::thread::Result<R>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        let f = &f;
        {
            let mut completion = CompletionGuard {
                done: Arc::new((Mutex::new(0), Condvar::new())),
                dispatched: 0,
            };
            for (rank, (worker, slot)) in workers.1.iter().zip(slots.iter()).enumerate() {
                let comm = ThreadComm {
                    rank,
                    shared: Arc::clone(&shared),
                };
                let shared = Arc::clone(&shared);
                let signal = SignalOnDrop(Arc::clone(&completion.done));
                let work = move || {
                    let out = catch_unwind(AssertUnwindSafe(|| f(comm)));
                    if out.is_err() {
                        shared.lock().poisoned = true;
                        shared.wake.notify_all();
                    }
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
                };
                let scoped: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
                    let _signal = signal;
                    work();
                });
                // SAFETY: `completion` drops (and blocks in `completion.wait()`) before `f` and
                // `slots` leave scope; neither `enqueue` nor the job wrapper outside `catch_unwind`
                // can panic (all locks recover from poison), so every dispatched worker runs to
                // completion. Inside each job, `work` (which holds the borrows of `f` and `slot`)
                // is moved into `work()` and destroyed before `_signal` drops, acquires `done.0`,
                // and increments the completion count; the matching acquire in `completion.wait()`
                // establishes a happens-before edge guaranteeing no worker still holds a borrowed
                // reference when `f` or `slots` is accessed or dropped.
                let erased: Job =
                    unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + '_>, Job>(scoped) };
                completion.dispatched += 1;
                worker.enqueue(erased);
            }
        }
        let mut results = Vec::with_capacity(n);
        let mut stop: Option<Box<dyn Any + Send>> = None;
        let mut first: Option<(usize, Box<dyn Any + Send>)> = None;
        for (rank, slot) in slots.into_iter().enumerate() {
            let outcome = slot
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .expect("completed rank worker wrote its outcome");
            match outcome {
                Ok(r) => results.push(r),
                Err(p) if is_stop(&p) => stop = stop.or(Some(p)),
                Err(p) => first = first.or(Some((rank, p))),
            }
        }
        if let Some((rank, p)) = first {
            if let Some(msg) = p
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| p.downcast_ref::<String>().map(String::as_str))
            {
                eprintln!("ThreadComm: rank {rank} of {n} panicked: {msg}");
            } else {
                eprintln!("ThreadComm: rank {rank} of {n} panicked");
            }
            resume_unwind(p);
        }
        if let Some(p) = stop {
            resume_unwind(p);
        }
        results
    }

    /// Sends `bytes` to `dst`.
    fn send(&self, dst: usize, bytes: &[u8]) {
        let size = self.shared.size;
        self.shared.lock().queues[self.rank * size + dst].push_back(bytes.to_vec());
        self.shared.wake.notify_all();
    }

    /// The oldest message from `src`; waits for it.
    ///
    /// # Panics
    ///
    /// If another rank has panicked.
    fn recv(&self, src: usize) -> Vec<u8> {
        let size = self.shared.size;
        let mut state = self.shared.lock();
        loop {
            if let Some(m) = state.queues[src * size + self.rank].pop_front() {
                return m;
            }
            if state.poisoned {
                drop(state);
                panic!("{POISONED}");
            }
            state = self
                .shared
                .wake
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Sends `buf` to every rank and returns every rank's buffer, in rank order.
    fn exchange_all(&self, buf: &[u8]) -> Vec<Vec<u8>> {
        for dst in 0..self.shared.size {
            self.send(dst, buf);
        }
        (0..self.shared.size).map(|src| self.recv(src)).collect()
    }
}

/// Whether a panic payload is a rank giving up after another rank's panic.
fn is_stop(payload: &Box<dyn Any + Send>) -> bool {
    payload
        .downcast_ref::<String>()
        .is_some_and(|m| m == POISONED)
        || payload
            .downcast_ref::<&str>()
            .is_some_and(|m| *m == POISONED)
}

impl Shared {
    /// The state, also after a panic on a thread that held the lock.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The size of one element of `dtype` in bytes.
fn dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::I32 | DType::U32 | DType::F32 => 4,
        DType::I64 | DType::U64 | DType::F64 => 8,
    }
}

/// `acc[i] = op(acc[i], x[i])` elementwise over native-order elements of `dtype`.
fn combine(acc: &mut [u8], x: &[u8], dtype: DType, op: ReduceOp) {
    macro_rules! fold {
        ($t:ty, $sum:expr) => {{
            const N: usize = size_of::<$t>();
            for (a, b) in acc.chunks_exact_mut(N).zip(x.chunks_exact(N)) {
                let u = <$t>::from_ne_bytes(a.try_into().unwrap());
                let v = <$t>::from_ne_bytes(b.try_into().unwrap());
                let r: $t = match op {
                    ReduceOp::Sum => $sum(u, v),
                    ReduceOp::Min => u.min(v),
                    ReduceOp::Max => u.max(v),
                };
                a.copy_from_slice(&r.to_ne_bytes());
            }
        }};
    }
    match dtype {
        DType::I32 => fold!(i32, i32::wrapping_add),
        DType::I64 => fold!(i64, i64::wrapping_add),
        DType::U32 => fold!(u32, u32::wrapping_add),
        DType::U64 => fold!(u64, u64::wrapping_add),
        DType::F32 => fold!(f32, |u: f32, v: f32| u + v),
        DType::F64 => fold!(f64, |u: f64, v: f64| u + v),
    }
}

/// Every element of `buf` set to the identity of `op` for `dtype`: 0 for `Sum`, the largest
/// finite value for `Min` and the smallest finite value for `Max` (ADR-0011).
fn fill_identity(buf: &mut [u8], dtype: DType, op: ReduceOp) {
    macro_rules! fill {
        ($t:ty) => {{
            let v: $t = match op {
                ReduceOp::Sum => 0 as $t,
                ReduceOp::Min => <$t>::MAX,
                ReduceOp::Max => <$t>::MIN,
            };
            for e in buf.chunks_exact_mut(size_of::<$t>()) {
                e.copy_from_slice(&v.to_ne_bytes());
            }
        }};
    }
    match dtype {
        DType::I32 => fill!(i32),
        DType::I64 => fill!(i64),
        DType::U32 => fill!(u32),
        DType::U64 => fill!(u64),
        DType::F32 => fill!(f32),
        DType::F64 => fill!(f64),
    }
}

/// `Ok` if `found == expected`, else `LengthMismatch`.
fn check_len(expected: usize, found: usize) -> Result<()> {
    if expected == found {
        Ok(())
    } else {
        Err(CommError::LengthMismatch { expected, found })
    }
}

/// The byte offsets of `counts` elements of `dtype`, and the total; `LengthMismatch` unless
/// the total is `len` bytes, `TooLarge` on overflow.
fn displacements(counts: &[usize], dtype: DType, len: usize) -> Result<Vec<usize>> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut at = 0_usize;
    offsets.push(0);
    for &c in counts {
        let bytes = c
            .checked_mul(dtype_size(dtype))
            .ok_or(CommError::TooLarge)?;
        at = at.checked_add(bytes).ok_or(CommError::TooLarge)?;
        offsets.push(at);
    }
    check_len(at, len)?;
    Ok(offsets)
}

impl ThreadComm {
    /// Sends `send` split by `send_counts` to `dsts` and fills `recv` from `srcs` by
    /// `recv_counts`. The lengths are checked before any message is sent; a received message of
    /// the wrong length gives `LengthMismatch` (in elements).
    #[allow(clippy::too_many_arguments)]
    fn exchange_v(
        &self,
        dsts: &[usize],
        srcs: &[usize],
        send: &[u8],
        send_counts: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        dtype: DType,
    ) -> Result<()> {
        check_len(dsts.len(), send_counts.len())?;
        check_len(srcs.len(), recv_counts.len())?;
        let out = displacements(send_counts, dtype, send.len())?;
        let inn = displacements(recv_counts, dtype, recv.len())?;
        for (k, &dst) in dsts.iter().enumerate() {
            self.send(dst, &send[out[k]..out[k + 1]]);
        }
        let mut result = Ok(());
        for (k, &src) in srcs.iter().enumerate() {
            let m = self.recv(src);
            let slot = &mut recv[inn[k]..inn[k + 1]];
            if m.len() == slot.len() {
                slot.copy_from_slice(&m);
            } else if result.is_ok() {
                result = check_len(recv_counts[k], m.len() / dtype_size(dtype));
            }
        }
        result
    }
}

impl CommDyn for ThreadComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.shared.size
    }
    fn barrier(&self) {
        self.exchange_all(&[]);
    }
    fn all_reduce_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
        debug_assert!(buf.len().is_multiple_of(dtype_size(dtype)));
        let all = self.exchange_all(buf);
        buf.copy_from_slice(&all[0]);
        for x in &all[1..] {
            combine(buf, x, dtype, op);
        }
    }
    fn exscan_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
        debug_assert!(buf.len().is_multiple_of(dtype_size(dtype)));
        let all = self.exchange_all(buf);
        fill_identity(buf, dtype, op);
        if self.rank > 0 {
            buf.copy_from_slice(&all[0]);
            for x in &all[1..self.rank] {
                combine(buf, x, dtype, op);
            }
        }
    }
    fn all_to_all_v_bytes(
        &self,
        send: &[u8],
        send_counts: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        dtype: DType,
    ) -> Result<()> {
        let ranks: Vec<usize> = (0..self.shared.size).collect();
        self.exchange_v(&ranks, &ranks, send, send_counts, recv, recv_counts, dtype)
    }
    fn neighbour_all_to_all_v_bytes(
        &self,
        nb: &Neighbourhood,
        send: &[u8],
        send_counts: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        dtype: DType,
    ) -> Result<()> {
        self.exchange_v(
            nb.destinations(),
            nb.sources(),
            send,
            send_counts,
            recv,
            recv_counts,
            dtype,
        )
    }
    fn duplicate(&self) -> Rc<dyn CommDyn> {
        Rc::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm_checks;
    use proptest::prelude::*;
    use tetraloma_comm::CommExt;

    #[test]
    fn one_rank_matches_serial() {
        ThreadComm::run(1, |comm| comm_checks::matches_serial(&comm));
    }

    #[test]
    fn identities_on_one_to_five_ranks() {
        for n in 1..=5 {
            let out = ThreadComm::run(n, |comm| {
                assert_eq!(comm.size(), n);
                comm_checks::identities(&comm);
                comm_checks::ring(&comm);
                comm.rank()
            });
            assert_eq!(out, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn wrong_counts_are_length_mismatch() {
        ThreadComm::run(2, |comm| comm_checks::wrong_counts(&comm));
    }

    #[test]
    fn a_panic_on_one_rank_ends_every_rank() {
        let result = std::panic::catch_unwind(|| {
            ThreadComm::run(3, |comm| {
                if comm.rank() == 1 {
                    panic!("rank 1 fails");
                }
                // The others wait in a collective that rank 1 never joins.
                comm.barrier();
            })
        });
        let payload = result.expect_err("the panic is resumed");
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned());
        assert_eq!(message.as_deref(), Some("rank 1 fails"));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn neighbour_exchange_on_random_graphs(n in 1..=5_usize, seed in any::<u64>()) {
            ThreadComm::run(n, |comm| comm_checks::neighbour_exchange(&comm, seed));
        }
    }

    #[test]
    fn cpu_backend_detection_matches_unset_empty_and_cpu() {
        assert!(is_cpu_backend(None));
        assert!(is_cpu_backend(Some("")));
        assert!(is_cpu_backend(Some("cpu")));
        assert!(is_cpu_backend(Some("cubecl-cpu")));
        assert!(is_cpu_backend(Some("native-cpu")));
        for non_cpu in [
            "cuda",
            "metal",
            "vulkan",
            "hip",
            "wgpu",
            "metal-native",
            "unknown",
        ] {
            assert!(!is_cpu_backend(Some(non_cpu)), "{non_cpu}");
        }
    }

    #[test]
    fn budget_defaults_and_override() {
        assert_eq!(parse_budget(None, 12, true), 3);
        assert_eq!(parse_budget(None, 12, false), 6);
        assert_eq!(parse_budget(None, 2, true), 1);
        assert_eq!(parse_budget(Some(""), 12, true), 3);
        assert_eq!(parse_budget(Some("5"), 12, true), 5);
    }

    #[test]
    #[should_panic(expected = "TETRALOMA_THREAD_COMM_BUDGET")]
    fn budget_override_rejects_zero() {
        let _ = parse_budget(Some("0"), 12, true);
    }

    #[test]
    #[should_panic(expected = "TETRALOMA_THREAD_COMM_BUDGET")]
    fn budget_override_rejects_non_numeric() {
        let _ = parse_budget(Some("abc"), 12, true);
    }

    #[test]
    fn rank_budget_is_fifo_fair() {
        use std::time::{Duration, Instant};

        let budget = Arc::new(RankBudget::new(4));
        // Hold 2 permits so a 4-permit waiter must block at the head of the queue.
        let held = budget.acquire(2);
        let order = Arc::new(Mutex::new(Vec::new()));

        let b1 = Arc::clone(&budget);
        let o1 = Arc::clone(&order);
        let large = std::thread::spawn(move || {
            let got = b1.acquire(4);
            o1.lock().unwrap().push("large");
            b1.release(got);
        });
        // Wait until `large` is queued at the front (bounded so a regression fails instead of
        // hanging).
        let deadline = Instant::now() + Duration::from_secs(5);
        while budget.state.lock().unwrap().queue.is_empty() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for large waiter to enqueue"
            );
            std::thread::yield_now();
        }

        // A small 1-permit request arrives after `large`: even though 2 permits are free,
        // FIFO admission must let `large` go first instead of starving it.
        let b2 = Arc::clone(&budget);
        let o2 = Arc::clone(&order);
        let small = std::thread::spawn(move || {
            let got = b2.acquire(1);
            o2.lock().unwrap().push("small");
            b2.release(got);
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while budget.state.lock().unwrap().queue.len() < 2 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for small waiter to queue behind large (FIFO violated)"
            );
            std::thread::yield_now();
        }

        budget.release(held);
        large.join().unwrap();
        small.join().unwrap();
        assert_eq!(*order.lock().unwrap(), ["large", "small"]);
    }

    #[test]
    fn worker_pool_reuses_threads_across_runs() {
        use std::collections::HashSet;

        // Isolated pool invariant: checking out `n = 4` workers repeatedly spawns exactly 4 threads.
        let pool = WorkerPool::new();
        for _ in 0..20 {
            let guard = pool.checkout(4);
            assert_eq!(guard.1.len(), 4);
        }
        assert_eq!(pool.spawned(), 4);

        // Process-wide pool invariant: across 50 calls × 4 ranks = 200 rank runs (even concurrently
        // with other tests in this binary running up to 5 ranks), total spawned workers stay
        // bounded by `RANK_BUDGET.total.max(5)`.
        let mut seen = HashSet::new();
        for _ in 0..50 {
            for id in ThreadComm::run(4, |_| std::thread::current().id()) {
                seen.insert(id);
            }
        }
        let max_pool = RANK_BUDGET.total.max(5);
        assert!(
            seen.len() <= max_pool && WORKER_POOL.spawned() <= max_pool,
            "expected worker pool bound <= {max_pool}, saw {} distinct threads ({} spawned)",
            seen.len(),
            WORKER_POOL.spawned()
        );
    }

    #[test]
    fn worker_pool_supports_borrowed_data_and_recovers_after_panic() {
        let local = [10usize, 20, 30];
        let got = ThreadComm::run(3, |comm| {
            let v = local[comm.rank()];
            comm.sum(v as u64)
        });
        assert_eq!(got, [60, 60, 60]);

        let panicked = std::panic::catch_unwind(|| {
            ThreadComm::run(3, |comm| {
                if comm.rank() == 2 {
                    panic!("worker panic recovery");
                }
                comm.barrier();
            })
        });
        assert!(panicked.is_err());

        // Pool workers remain healthy and reusable after catching a panic.
        let after = ThreadComm::run(3, |comm| comm.sum((comm.rank() + 1) as u64));
        assert_eq!(after, [6, 6, 6]);
    }
}
