// Design: "Device model and backends", Checked Tetrabridge GPU views; ADR-0099, ADR-0109, ADR-0110.
//! The checked Tetrabridge adapter (feature `tetrabridge`).

use cubecl::prelude::CubeElement;
use tetrabridge::{BufferView, BufferViewMut, Context, Scalar};

use crate::{Client, DeviceBuffer, DeviceError, Result};

/// The CubeCL runtimes on which Tetrabridge is tested, by `Client::name`. The type of the server is
/// not checked, so that a server which wraps one of them is accepted too.
const RUNTIMES: [&str; 2] = ["cuda", "metal"];

fn refused(error: tetrabridge::Error) -> DeviceError {
    DeviceError::Bridge(error.to_string())
}

impl Client {
    /// Attaches to the GPU context of a program that
    /// [shares buffers between libraries](https://tetracl.github.io/tetraloma/features.html#tetrabridge)
    /// through Tetrabridge.
    ///
    /// All work of this client and its clones goes to the context's stream, whatever thread submits
    /// it. It is therefore in order with the work of the other libraries, and `Context::sync` waits
    /// for all of it that was submitted before. The client keeps a clone of the context. The
    /// context's own client does not change.
    ///
    /// Call this on the thread that made the context. The call waits for the work submitted so far.
    ///
    /// # What is not checked
    ///
    /// Work through any other CubeCL client, for instance a clone of the context's client that
    /// another thread uses, or a client from [`Client::from_cubecl`]. Such work can be on another
    /// stream. `Context::sync` then succeeds without waiting for it, and a later read can return old
    /// data. Create every buffer that is to be shared with the client returned here.
    ///
    /// # Errors
    ///
    /// - [`DeviceError::UnsupportedBackend`] if the context is not one of CUDA or of CubeCL's own
    ///   Metal runtime. Metal through wgpu is refused.
    /// - [`DeviceError::Bridge`] with Tetrabridge's message if the context has failed, or if the
    ///   current thread or CubeCL stream is not the one on which the context was made.
    ///
    /// # Example
    ///
    /// ```
    /// use tetrabridge::Context;
    /// use tetraloma_device::{Client, DeviceBuffer};
    ///
    /// // The CubeCL client of a GPU, from `cubecl::Device::cuda(0)?.client()`.
    /// # let gpu = tetraloma_device::testing::foreign_client_named("cuda");
    /// # let gpu = gpu.as_cubecl().unwrap().clone();
    /// let context = Context::from_cubecl(gpu);
    /// let client = Client::from_bridge(&context).unwrap();
    /// let buffer = DeviceBuffer::<f32>::uninit(&client, 100).unwrap();
    /// assert_eq!(client.name(), "cuda");
    /// # assert_eq!(buffer.len(), 100);
    /// ```
    pub fn from_bridge(context: &Context) -> Result<Self> {
        if !RUNTIMES.contains(&context.client().name()) {
            return Err(DeviceError::UnsupportedBackend("Tetrabridge"));
        }
        context.sync().map_err(refused)?;
        let mut client = context.client().clone();
        // Not the current stream: the context's client may have a fixed one (ADR-0110, point 1).
        let stream = client.empty(size_of::<u32>()).stream;
        // SAFETY: a fixed stream takes the work of several threads, so it must be the one on which
        // the program orders the use of its buffers, the stream that `Context::sync` covers.
        // - CubeCL stamps a new handle with the stream to which its client submits: the client's
        //   fixed stream, or else the current one. `sync` waits for that same stream.
        // - `sync` has just succeeded, so the current thread and the current stream are those on
        //   which the context was made. Nothing here changes the current stream between the two
        //   calls. Another thread could, with CubeCL's process-wide stream policy; CubeCL asks
        //   programs to set the policy before they submit work, and we rely on that.
        // - CubeCL runs the work of one stream in the order of submission, from any thread.
        // Only our clone of the client changes.
        unsafe { client.set_stream(stream) };
        Ok(Self::with_bridge(client, context.clone()))
    }
}

#[allow(missing_docs)]
impl<T: CubeElement + Scalar> DeviceBuffer<T> {
    pub fn bridge_view(&self) -> Result<BufferView<'_, T>> {
        Err(DeviceError::TooLarge)
    }

    pub fn bridge_view_mut(&mut self) -> Result<BufferViewMut<'_, T>> {
        Err(DeviceError::TooLarge)
    }
}
