//! Errors that a GPU reports only when a buffer is next read (`taint_buffer`): the exchange must
//! find them before the ranks agree, and must not keep the failed buffers.

use tetraloma_device::Real;
use tetraloma_testing_base::{cubecl_reference_client, supports, taint_buffer};

use super::*;

#[derive(Clone)]
struct HookComm {
    inner: ThreadComm,
    on_exchange: Rc<dyn Fn(usize)>,
}

impl CommDyn for HookComm {
    fn rank(&self) -> usize {
        self.inner.rank()
    }
    fn size(&self) -> usize {
        self.inner.size()
    }
    fn barrier(&self) {
        self.inner.barrier();
    }
    fn all_reduce_bytes(&self, buf: &mut [u8], dtype: DType, op: CommReduceOp) {
        self.inner.all_reduce_bytes(buf, dtype, op);
    }
    fn exscan_bytes(&self, buf: &mut [u8], dtype: DType, op: CommReduceOp) {
        self.inner.exscan_bytes(buf, dtype, op);
    }
    fn all_to_all_v_bytes(
        &self,
        send: &[u8],
        send_counts: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        dtype: DType,
    ) -> tetraloma_comm::Result<()> {
        self.inner
            .all_to_all_v_bytes(send, send_counts, recv, recv_counts, dtype)
    }
    fn neighbour_all_to_all_v_bytes(
        &self,
        nb: &Neighbourhood,
        send: &[u8],
        send_counts: &[usize],
        recv: &mut [u8],
        recv_counts: &[usize],
        dtype: DType,
    ) -> tetraloma_comm::Result<()> {
        self.inner
            .neighbour_all_to_all_v_bytes(nb, send, send_counts, recv, recv_counts, dtype)?;
        (self.on_exchange)(self.inner.rank());
        Ok(())
    }
    fn duplicate(&self) -> Rc<dyn CommDyn> {
        Rc::new(self.clone())
    }
}

#[test]
fn reverse_agreed_syncs_owned_buffer_before_exchange_and_discards_failed_cache() {
    fn run<F: ScatterNumeric + Real>() {
        let results = run_thread_ranks(2, |inner| {
            let client = cubecl_reference_client();
            let exchanges = Rc::new(Cell::new(0usize));
            let ex_hook = exchanges.clone();
            let comm = HookComm {
                inner,
                on_exchange: Rc::new(move |_| ex_hook.set(ex_hook.get() + 1)),
            };
            let other = 1 - comm.rank();
            let map =
                IndexMap::with_ghosts(&comm, 1, vec![other as i64], vec![other as i32]).unwrap();
            let sc = map.scatterer(&client, 1).unwrap();
            if comm.rank() == 1 {
                let mut b = sc.take_buffers::<F>(&client).unwrap();
                taint_buffer(&mut b.owned);
                sc.put_buffers(b);
            }
            let mut x =
                DeviceBuffer::<F>::from_host(&client, &[F::narrow(1.0), F::narrow(2.0)]).unwrap();
            let err = sc.reverse_agreed(&comm, &mut x, ReverseOp::Add).err();
            let exchanges_after_err = exchanges.get();
            let cached_after_err = sc.buffers.borrow().len();

            // Retry after failure must succeed: rank 1 allocates fresh buffers rather than
            // reusing the discarded failed `Buffers<F>`, while rank 0 reuses its healthy cache.
            let mut ok_x =
                DeviceBuffer::<F>::from_host(&client, &[F::narrow(1.0), F::narrow(2.0)]).unwrap();
            sc.reverse_agreed(&comm, &mut ok_x, ReverseOp::Add).unwrap();
            let retry_vals = ok_x.to_host().unwrap();
            let _ = sync(&client);
            (err, exchanges_after_err, cached_after_err, retry_vals)
        });
        assert!(matches!(
            results[0].0,
            Some(ParallelError::RemoteFailure { rank: 1 })
        ));
        assert!(matches!(results[1].0, Some(ParallelError::Server(_))));
        assert_eq!(
            (results[0].1, results[1].1),
            (0, 0),
            "deferred b.owned failure must agree before neighbour_all_to_all_v_bytes"
        );
        assert_eq!(
            results[0].2, 1,
            "healthy peer must retain its cached Buffers<F> on RemoteFailure"
        );
        assert_eq!(
            results[1].2, 0,
            "locally failing rank must discard failed Buffers<F> from cache"
        );
        let want = vec![F::narrow(3.0), F::narrow(2.0)];
        assert_eq!(results[0].3, want);
        assert_eq!(results[1].3, want);
    }

    let client = cubecl_reference_client();
    run::<f32>();
    if supports::<f64>(&client) {
        run::<f64>();
    }
}

#[test]
fn forward_discards_failed_buffers_and_recovers_on_retry() {
    // `forward` moves `u32` words, so both `f32` (1 word) and `f64` (2 words) work on every
    // device, including devices without native `f64` arithmetic.
    fn run<F: CubeElement + Real>() {
        let results = run_thread_ranks(2, |comm| {
            let client = cubecl_reference_client();
            let other = 1 - comm.rank();
            let map =
                IndexMap::with_ghosts(&comm, 1, vec![other as i64], vec![other as i32]).unwrap();
            let sc = map.scatterer(&client, 1).unwrap();
            let mut x =
                DeviceBuffer::<F>::from_host(&client, &[F::narrow(1.0), F::narrow(0.0)]).unwrap();
            if comm.rank() == 1 {
                taint_buffer(&mut x);
            }
            // Wait at a barrier so rank 1 fails before exchange while rank 0 only calls forward
            // on the clean retry (ordinary `forward` is non-agreed).
            let err_r1 = if comm.rank() == 1 {
                let err = sc.forward(&mut x).err();
                let cached = sc.buffers.borrow().len();
                Some((err, cached))
            } else {
                None
            };
            comm.barrier();
            let v = F::narrow(comm.rank() as f64 + 1.0);
            let mut ok_x = DeviceBuffer::<F>::from_host(&client, &[v, F::narrow(0.0)]).unwrap();
            sc.forward(&mut ok_x).unwrap();
            let retry_vals = ok_x.to_host().unwrap();
            let _ = sync(&client);
            (err_r1, retry_vals)
        });
        let (err, cached) = results[1].0.as_ref().unwrap();
        assert!(matches!(err, Some(ParallelError::Server(_))));
        assert_eq!(
            *cached, 0,
            "failed forward must discard poisoned Buffers<F>"
        );
        assert_eq!(results[0].1, vec![F::narrow(1.0), F::narrow(2.0)]);
        assert_eq!(results[1].1, vec![F::narrow(2.0), F::narrow(1.0)]);
    }

    run::<f32>();
    run::<f64>();
}
