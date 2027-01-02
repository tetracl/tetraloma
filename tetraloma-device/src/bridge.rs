// Design: "Device model and backends", Checked Tetrabridge GPU views; ADR-0099, ADR-0109, ADR-0110.
//! The checked Tetrabridge adapter (feature `tetrabridge`).

use std::sync::atomic::{Ordering, fence};

use cubecl::prelude::CubeElement;
use tetrabridge::{BufferView, BufferViewMut, Context, Scalar};

use crate::buffer::Storage;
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

impl<T: CubeElement + Scalar> DeviceBuffer<T> {
    /// Lends the buffer for reading to
    /// [another library](https://tetracl.github.io/tetraloma/devices.html#lending-buffers-to-another-library)
    /// through Tetrabridge, without a copy.
    ///
    /// The view has the [`len`](Self::len) elements of the buffer; the padding is not lent. Every
    /// [`share`](Self::share) of the buffer has the same `tetrabridge::AllocationId`, by which
    /// Tetrabridge finds overlaps, and a [`deep_clone`](Self::deep_clone) has another one.
    ///
    /// The view can be made on any thread, but it can be bound in a kernel only on the thread of
    /// the context. Kernels run in the order in which they are launched, so one that reads the view
    /// sees all work that was submitted to the buffer before, and none that comes later.
    ///
    /// # Errors
    ///
    /// - [`DeviceError::UnsupportedBackend`] unless the client of the buffer comes from
    ///   [`Client::from_bridge`]. A buffer of the native CPU backend is always refused.
    /// - [`DeviceError::Bridge`] with Tetrabridge's message if the context has failed.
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
    /// let x = DeviceBuffer::from_host(&client, &[1.0f32; 101]).unwrap();
    /// let view = x.bridge_view().unwrap();
    /// assert_eq!(view.len(), 101);
    /// // What a library launches its kernel with.
    /// let binding = view.binding().unwrap();
    /// assert_eq!(binding.len(), 101);
    /// ```
    pub fn bridge_view(&self) -> Result<BufferView<'_, T>> {
        let (Some(context), Storage::CubeCl(handle)) = (self.client().bridge(), &self.storage)
        else {
            return Err(DeviceError::UnsupportedBackend("Tetrabridge"));
        };
        // SAFETY:
        // - `handle` is the root handle of the allocation, and the borrow of `self` keeps it.
        // - The client comes from `from_bridge`, so the allocation and all work that goes through
        //   this client are on the one ordered stream of `context`. `from_bridge` documents that
        //   its caller sends no work on the buffer through another client.
        // - `bridge_id` is made with the allocation, and only `share` copies it.
        // - Every bit pattern is a valid `T`, which is `f32`, `f64` or `u32`.
        // - A writer, through any alias, is ordered before or after a read on that stream, so none
        //   changes an element while it is read.
        unsafe {
            BufferView::from_handle(
                context,
                handle,
                self.bridge_id,
                self.len(),
                self.padded_len(),
            )
        }
        .map_err(refused)
    }

    /// Lends the buffer for writing to
    /// [another library](https://tetracl.github.io/tetraloma/devices.html#lending-buffers-to-another-library)
    /// through Tetrabridge, without a copy. As for [`bridge_view`](Self::bridge_view), except that
    /// the buffer must have no alias.
    ///
    /// An alias is a [`share`](Self::share) of the buffer or a clone of its CubeCL handle. Drop
    /// them first; work that they have submitted may still be pending, because the kernels of the
    /// other library run after it.
    ///
    /// # What is not checked
    ///
    /// Kernel arguments, from [`arg`](crate::CubeclBufferView::arg) and
    /// [`vector_arg`](crate::CubeclBufferView::vector_arg), and bindings that you make from the CubeCL
    /// handle yourself are not counted as aliases. Do not use one while the view exists. Through the
    /// client of [`Client::from_bridge`] such work would still run in order with the other library's,
    /// but it would change or see data in the middle of that library's work. Through another CubeCL
    /// client it could run at the same time.
    ///
    /// # Errors
    ///
    /// - As for [`bridge_view`](Self::bridge_view).
    /// - [`DeviceError::ConflictingAccess`] if the buffer has an alias.
    ///
    /// # Example
    ///
    /// ```
    /// use tetrabridge::Context;
    /// use tetraloma_device::{Client, DeviceBuffer, DeviceError};
    ///
    /// // The CubeCL client of a GPU, from `cubecl::Device::cuda(0)?.client()`.
    /// # let gpu = tetraloma_device::testing::foreign_client_named("cuda");
    /// # let gpu = gpu.as_cubecl().unwrap().clone();
    /// let context = Context::from_cubecl(gpu);
    /// let client = Client::from_bridge(&context).unwrap();
    /// let mut y = DeviceBuffer::<f32>::uninit(&client, 101).unwrap();
    /// let alias = y.share();
    /// assert!(matches!(y.bridge_view_mut(), Err(DeviceError::ConflictingAccess)));
    /// drop(alias);
    /// assert_eq!(y.bridge_view_mut().unwrap().len(), 101);
    /// ```
    pub fn bridge_view_mut(&mut self) -> Result<BufferViewMut<'_, T>> {
        // Everything but an alias is refused as for reading.
        self.bridge_view()?;
        let (len, padded) = (self.len(), self.padded_len());
        let (Some(context), Storage::CubeCl(handle)) = (self.client.bridge(), &mut self.storage)
        else {
            return Err(DeviceError::UnsupportedBackend("Tetrabridge"));
        };
        if !handle.can_mut() {
            // CubeCL's device thread has one more handle for a moment while it stores or moves an
            // allocation (C30). So ask on that thread, between its tasks; this does not wait for
            // the GPU.
            let handle = &*handle;
            if !self.client.cubecl()?.exclusive(|| handle.can_mut())? {
                return Err(DeviceError::ConflictingAccess);
            }
        }
        // `can_mut` reads the count without an ordering. An alias dropped on another thread has
        // submitted its work before; see it, as `Arc::get_mut` does.
        fence(Ordering::Acquire);
        // SAFETY: as in `bridge_view`, and for the exclusive access:
        // - `can_mut` holds if there are at most two handles: this one and the one that CubeCL
        //   keeps from the creation on. So no other `DeviceBuffer` and no clone of the raw handle
        //   exists, and the borrow of `self` lets nobody make one while the view lives. CubeCL
        //   keeps none if the allocation failed, but then there is no memory to write either.
        // - Work that an alias submitted before it was dropped is on the same ordered stream, so it
        //   has completed when an access through the view starts.
        // - Launch arguments and raw bindings are not counted (ADR-0109, rule 8). Work with one
        //   through this client is on the same ordered stream, so it never runs during an access
        //   through the view. Work through a client on another stream could; the safety sections of
        //   `arg` and `vector_arg`, and the documentation of this function and of `from_bridge`,
        //   exclude it.
        unsafe { BufferViewMut::from_handle(context, handle, self.bridge_id, len, padded) }
            .map_err(refused)
    }
}
