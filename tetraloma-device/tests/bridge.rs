//! M27 A2 to A4: `Client::from_bridge` attaches the contexts of CUDA and Metal and refuses every
//! other, and the buffers of such a client can be lent as checked views.

use std::fmt::Debug;
use std::thread;

use cubecl::prelude::{Client as CubeClient, CubeElement};
use cubecl_environment::stream::Stream;
use tetrabridge::{Context, Scalar};
use tetraloma_device::testing::{foreign_client_named, with_failing_foreign_syncs};
use tetraloma_device::{Client, DeviceBuffer, DeviceError};
use tetraloma_testing_base::{selected_gpu, supports};

const ATTACHED: [&str; 2] = ["cuda", "metal"];
const REFUSED: [&str; 5] = ["cpu", "hip", "wgpu<spirv>", "wgpu<msl>", "wgpu<wgsl>"];

fn raw(client: &Client) -> CubeClient {
    client.as_cubecl().unwrap().clone()
}

/// Runs `f` on another thread, which has a CubeCL stream of its own.
fn elsewhere<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    thread::scope(|s| s.spawn(f).join().unwrap())
}

/// The raw clients that `from_bridge` attaches: test servers with the right name, and the selected
/// GPU if it is a CUDA or native Metal one.
fn attached() -> Vec<CubeClient> {
    let servers = ATTACHED.map(foreign_client_named);
    let gpu = selected_gpu().filter(|gpu| ATTACHED.contains(&gpu.name()));
    servers.iter().chain(&gpu).map(raw).collect()
}

fn assert_unsupported<V: Debug>(view: Result<V, DeviceError>) {
    let err = view.unwrap_err();
    assert!(
        matches!(err, DeviceError::UnsupportedBackend("Tetrabridge")),
        "{err}"
    );
}

fn assert_conflict<V: Debug>(view: Result<V, DeviceError>) {
    let err = view.unwrap_err();
    assert!(matches!(err, DeviceError::ConflictingAccess), "{err}");
}

/// Runs `$check::<T>(&context, &client)` with every `T` that a view can have, on each of the
/// servers of `attached`. On a GPU, `T` is left out if the device lacks it.
macro_rules! on_attached {
    ($check:ident) => {
        for server in attached() {
            let context = Context::from_cubecl(server);
            let client = Client::from_bridge(&context).unwrap();
            $check::<u32>(&context, &client);
            $check::<f32>(&context, &client);
            if !is_gpu(&client) || supports::<f64>(&client) {
                $check::<f64>(&context, &client);
            }
        }
    };
}

/// Whether `client` is one of the selected GPU, and not of a test server, which runs no kernel.
fn is_gpu(client: &Client) -> bool {
    selected_gpu().is_some_and(|gpu| gpu.same_backend_domain(client))
}

/// `client` works on the stream that `context` covers, from every thread.
fn check_attached(context: &Context, client: &Client) {
    assert_eq!(client.name(), context.client().name());
    assert!(!client.is_native_cpu());
    let stream = context.client().empty(4).stream;
    let alloc = |client: &Client| DeviceBuffer::<u32>::uninit(client, 5).unwrap();
    let plain = Client::from_cubecl(raw(client));
    for buf in [
        alloc(client),
        elsewhere(|| alloc(client)),
        elsewhere(|| alloc(&client.clone())),
        elsewhere(|| alloc(&plain)),
    ] {
        assert_eq!(buf.as_cubecl().unwrap().handle().stream, stream);
    }
}

#[test]
fn from_bridge_accepts_cuda_and_metal_only() {
    for server in attached() {
        let context = Context::from_cubecl(server.clone());
        check_attached(&context, &Client::from_bridge(&context).unwrap());

        // The context's own client is untouched: on another thread it is on another stream.
        let stream = server.empty(4).stream;
        assert_ne!(elsewhere(|| context.client().empty(4).stream), stream);

        let err = elsewhere(|| Client::from_bridge(&context)).unwrap_err();
        let reason = tetrabridge::Error::WrongThread.to_string();
        assert!(
            matches!(&err, DeviceError::Bridge(r) if *r == reason),
            "{err}"
        );
        let err = Stream::new().enter(|| Client::from_bridge(&context).unwrap_err());
        let reason = tetrabridge::Error::WrongStream.to_string();
        assert!(
            matches!(&err, DeviceError::Bridge(r) if *r == reason),
            "{err}"
        );
        Client::from_bridge(&context).expect("the context stays usable where it was made");
    }

    let servers = REFUSED.map(foreign_client_named);
    let gpu = selected_gpu().filter(|gpu| !ATTACHED.contains(&gpu.name()));
    for client in servers.iter().chain(&gpu) {
        let err = Client::from_bridge(&Context::from_cubecl(raw(client))).unwrap_err();
        assert!(
            matches!(err, DeviceError::UnsupportedBackend("Tetrabridge")),
            "{}: {err}",
            client.name()
        );
    }
}

/// `Context::sync` covers the fixed stream of its client, which is not the current one here
/// (ADR-0110, point 1).
#[test]
fn from_bridge_takes_the_stream_of_a_client_that_has_a_fixed_one() {
    for mut server in attached() {
        let current = server.empty(4).stream;
        let fixed = elsewhere(|| server.empty(4).stream);
        assert_ne!(fixed, current);
        // SAFETY: nothing else uses this stream: its thread has ended, and its one buffer is gone.
        unsafe { server.set_stream(fixed) };
        let context = Context::from_cubecl(server);
        let client = Client::from_bridge(&context).unwrap();
        check_attached(&context, &client);
        let buf = DeviceBuffer::<u32>::uninit(&client, 1).unwrap();
        assert_eq!(buf.as_cubecl().unwrap().handle().stream, fixed);
    }
}

/// Both views of a buffer of `client` are refused, which is not one of `Client::from_bridge`.
fn check_unsupported<T: CubeElement + Scalar>(client: &Client) {
    let mut buf = DeviceBuffer::<T>::uninit(client, 101).unwrap();
    assert_unsupported(buf.bridge_view());
    assert_unsupported(buf.bridge_view_mut());
}

fn check_identity_and_lengths<T: CubeElement + Scalar>(context: &Context, client: &Client) {
    let mut buf = DeviceBuffer::<T>::uninit(client, 101).unwrap();
    let id = buf.bridge_view().unwrap().allocation_id();
    assert_eq!(buf.bridge_view().unwrap().allocation_id(), id);
    assert_eq!(buf.bridge_view_mut().unwrap().allocation_id(), id);
    assert_eq!(buf.share().bridge_view().unwrap().allocation_id(), id);
    assert_eq!(buf.share().allocation_id(), buf.allocation_id());
    let other = match is_gpu(client) {
        true => buf.deep_clone().unwrap(),
        false => DeviceBuffer::uninit(client, 101).unwrap(),
    };
    assert_ne!(other.bridge_view().unwrap().allocation_id(), id);
    assert_ne!(other.allocation_id(), buf.allocation_id());

    for (len, padded) in [(101, 112), (16, 16), (0, 16)] {
        let mut buf = DeviceBuffer::<T>::uninit(client, len).unwrap();
        assert_eq!(buf.padded_len(), padded);
        let bytes = (padded * size_of::<T>()) as u64;
        // Tetrabridge shows the capacity of a view in its debug output only.
        let capacity = format!("capacity: {padded}");

        let view = buf.bridge_view().unwrap();
        assert!(view.context().compatible_with(context));
        assert_eq!((view.len(), view.offset()), (len, 0));
        assert!(format!("{view:?}").contains(&capacity), "{view:?}");
        view.slice(0..len).unwrap();
        view.slice(0..len + 1).expect_err("the padding is not lent");
        let binding = view.binding().unwrap();
        assert_eq!((binding.len(), binding.binding_len()), (len, len.max(1)));
        assert_eq!(binding.handle().size_in_used(), bytes);

        let mut view = buf.bridge_view_mut().unwrap();
        assert!(view.context().compatible_with(context));
        assert_eq!((view.len(), view.offset()), (len, 0));
        assert!(format!("{view:?}").contains(&capacity), "{view:?}");
        view.slice_mut(0..len + 1)
            .expect_err("the padding is not lent");
        let binding = view.binding_mut().unwrap();
        assert_eq!((binding.len(), binding.binding_len()), (len, len.max(1)));
        assert_eq!(binding.handle().size_in_used(), bytes);
    }
}

/// M27 A3.
#[test]
fn bridge_view_keeps_identity_and_lengths() {
    // A client that is not one of `from_bridge` is refused on every backend, as the native CPU is.
    let plain = attached().into_iter().map(Client::from_cubecl);
    for client in [Client::cpu().unwrap()]
        .into_iter()
        .chain(selected_gpu())
        .chain(plain)
    {
        check_unsupported::<u32>(&client);
        check_unsupported::<f32>(&client);
        if !is_gpu(&client) || supports::<f64>(&client) {
            check_unsupported::<f64>(&client);
        }
    }
    on_attached!(check_identity_and_lengths);
}

fn check_exclusive<T: CubeElement + Scalar>(context: &Context, client: &Client) {
    let here = DeviceBuffer::<T>::uninit(client, 101).unwrap();
    let there = elsewhere(|| DeviceBuffer::<T>::uninit(client, 101).unwrap());
    let stream = context.client().empty(4).stream;
    for mut buf in [here, there] {
        assert_eq!(buf.as_cubecl().unwrap().handle().stream, stream);
        for _ in 0..2 {
            buf.bridge_view_mut().unwrap();

            let mut alias = buf.share();
            assert_conflict(buf.bridge_view_mut());
            assert_conflict(alias.bridge_view_mut());
            buf.bridge_view().expect("an alias may be read");
            elsewhere(|| drop(alias));
            buf.bridge_view_mut().unwrap();

            let raw = buf.as_cubecl().unwrap().handle().clone();
            assert_conflict(buf.bridge_view_mut());
            drop(raw);
            buf.bridge_view_mut().unwrap();

            context.sync().unwrap();
        }
    }
}

/// M27 A4.
#[test]
fn bridge_view_mut_needs_exclusive_access() {
    on_attached!(check_exclusive);
    tetraloma_testing_base::gpu_tests! {
        gpu::sync_covers_a_launch_from_another_thread();
    }
}

/// After a failed completion the context refuses all views (ADR-0109, rule 11). The test server
/// fails here; no test provokes a device fault.
#[test]
fn a_failed_context_lends_no_views() {
    let context = Context::from_cubecl(raw(&foreign_client_named("cuda")));
    let client = Client::from_bridge(&context).unwrap();
    let mut buf = DeviceBuffer::<u32>::uninit(&client, 5).unwrap();
    buf.bridge_view().unwrap();
    with_failing_foreign_syncs(|| context.sync().unwrap_err());
    // An alias does not hide the failure.
    let _alias = buf.share();
    for err in [
        buf.bridge_view().unwrap_err(),
        buf.bridge_view_mut().unwrap_err(),
        Client::from_bridge(&context).unwrap_err(),
    ] {
        assert!(
            matches!(&err, DeviceError::Bridge(reason) if reason.contains("test failure")),
            "{err}"
        );
    }
}

tetraloma_testing_base::gpu_tests! {
    mod gpu {
        use std::time::{Duration, Instant};

        use cubecl::prelude::*;
        use tetrabridge::validate_pair;

        // Named, because the prelude has a `Client` and a `Scalar` too.
        use super::{Client, Scalar, *};

        /// The selected GPU, attached, or `None` after a check of the refusal.
        fn attached_gpu() -> Option<(Context, Client)> {
            let gpu = selected_gpu().unwrap();
            let context = Context::from_cubecl(raw(&gpu));
            if ATTACHED.contains(&gpu.name()) {
                let client = Client::from_bridge(&context).unwrap();
                return Some((context, client));
            }
            assert_unsupported(Client::from_bridge(&context).map(|client| client.name()));
            None
        }

        /// One step of the sequence that `slow_kernel` computes.
        const FACTOR: u32 = 1_664_525;
        const STEPS: u32 = 1 << 26;

        #[cube(launch_unchecked)]
        fn slow_kernel(out: &mut [u32], steps: u32) {
            let mut x = ABSOLUTE_POS as u32;
            for _ in 0..steps {
                x = x * FACTOR + 1;
            }
            out[ABSOLUTE_POS] = x;
        }

        /// Writes `dst[dst_start + i] = src[src_start + i]`, one element per unit.
        #[cube(launch_unchecked)]
        fn copy_kernel<T: Numeric>(src: &[T], dst: &mut [T], src_start: u32, dst_start: u32) {
            dst[dst_start as usize + ABSOLUTE_POS] = src[src_start as usize + ABSOLUTE_POS];
        }

        /// A part of `bridge_view_mut_needs_exclusive_access`: `Context::sync` waits for a kernel
        /// that another thread launched through the attached client.
        pub(super) fn sync_covers_a_launch_from_another_thread() {
            let Some((context, client)) = attached_gpu() else {
                return;
            };
            let len = 5;
            let mut buf = DeviceBuffer::from_host(&client, &[7u32; 5]).unwrap();
            elsewhere(|| {
                // SAFETY: there is one unit per element of `buf`.
                unsafe {
                    slow_kernel::launch_unchecked(
                        client.as_cubecl().unwrap(),
                        CubeCount::new_1d(len),
                        CubeDim::new_1d(1),
                        buf.as_cubecl().unwrap().arg(),
                        STEPS,
                    );
                }
            });
            buf.bridge_view_mut().expect("earlier work on the stream needs no wait");
            context.sync().unwrap();
            let handle = buf.as_cubecl().unwrap().handle().clone();
            let bytes = context.client().read_one(handle).unwrap();
            let expected: Vec<u32> = (0..len)
                .map(|i| (0..STEPS).fold(i, |x, _| x.wrapping_mul(FACTOR).wrapping_add(1)))
                .collect();
            assert_eq!(u32::from_bytes(&bytes)[..len as usize], expected);
        }

        fn check_range<T: CubeElement + Scalar + Numeric>(context: &Context, client: &Client) {
            let data: Vec<T> = (1..=101).map(|i| T::from_int(i)).collect();
            let src = DeviceBuffer::from_host(client, &data).unwrap();
            let mut dst = DeviceBuffer::from_host(client, &vec![T::from_int(0); 50]).unwrap();
            let view = src.bridge_view().unwrap();
            let view = view.slice(84..101).unwrap();
            let mut out = dst.bridge_view_mut().unwrap();
            let mut out = out.slice_mut(3..20).unwrap();
            validate_pair(context, &view, &out).unwrap();
            let (from, to) = (view.binding().unwrap(), out.binding_mut().unwrap());
            // SAFETY: there is one unit per element of the two ranges, which have one length, and
            // both bindings end where their range ends.
            unsafe {
                copy_kernel::launch_unchecked::<T>(
                    context.client(),
                    CubeCount::new_1d(from.len() as u32),
                    CubeDim::new_1d(1),
                    BufferArg::from_raw_parts(from.kernel_handle(), from.binding_len()),
                    BufferArg::from_raw_parts(to.kernel_handle(), to.binding_len()),
                    from.offset_as().unwrap(),
                    to.offset_as().unwrap(),
                );
            }
            let mut expected = vec![T::from_int(0); 50];
            expected[3..20].copy_from_slice(&data[84..]);
            assert_eq!(dst.to_host().unwrap(), expected);
        }

        /// A kernel of another library binds a range of a buffer, reads it or writes it, and
        /// leaves the rest alone.
        #[test]
        fn a_kernel_binds_a_range_of_a_view() {
            let Some((context, client)) = attached_gpu() else {
                return;
            };
            check_range::<u32>(&context, &client);
            check_range::<f32>(&context, &client);
            if supports::<f64>(&client) {
                check_range::<f64>(&context, &client);
            }
        }

        /// While CubeCL stores a new allocation, it has one more handle for a moment (C30). That
        /// does not count as an alias.
        #[test]
        fn a_new_buffer_is_writable_at_once() {
            let Some((_, client)) = attached_gpu() else {
                return;
            };
            for _ in 0..3000 {
                let mut buf = DeviceBuffer::<u32>::uninit(&client, 101).unwrap();
                let start = Instant::now();
                while start.elapsed() < Duration::from_micros(50) {
                    buf.bridge_view_mut().unwrap();
                }
            }
        }
    }

    /// Data that one thread uploads through the attached client is what another reads back.
    #[test]
    fn a_bridged_client_moves_data_between_threads() {
        let gpu = selected_gpu().unwrap();
        let context = Context::from_cubecl(raw(&gpu));
        let client = match Client::from_bridge(&context) {
            Ok(client) => client,
            Err(err) => {
                let refused = matches!(err, DeviceError::UnsupportedBackend("Tetrabridge"));
                assert!(refused && !ATTACHED.contains(&gpu.name()), "{err}");
                return;
            }
        };
        let data: Vec<u32> = (0..101).collect();
        let buf = elsewhere(|| DeviceBuffer::from_host(&client, &data).unwrap());
        assert_eq!(
            buf.as_cubecl().unwrap().handle().stream,
            context.client().empty(4).stream
        );
        context.sync().unwrap();
        assert_eq!(buf.to_host().unwrap(), data);
    }
}
