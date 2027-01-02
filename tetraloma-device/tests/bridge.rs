//! M27 A2: `Client::from_bridge` attaches the contexts of CUDA and Metal and refuses every other.

use std::thread;

use cubecl::prelude::Client as CubeClient;
use cubecl_environment::stream::Stream;
use tetrabridge::Context;
use tetraloma_device::{Client, DeviceBuffer, DeviceError, testing::foreign_client_named};
use tetraloma_testing_base::selected_gpu;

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

tetraloma_testing_base::gpu_tests! {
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
