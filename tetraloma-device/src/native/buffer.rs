//! The only raw pointers in the host storage path. A shared allocation lives
//! behind an RwLock, so slice lifetimes are bounded by its guards.
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    ops::{Deref, DerefMut},
    ptr::NonNull,
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicUsize, Ordering},
    },
};

use crate::{Client, CubeElement, DeviceError, Result};

// A failed kernel may have written only part of the output. All elements
// remain initialized Pod values and kernels cannot modify allocation metadata.
// Recovering the guard lets callers overwrite the output and prevents a
// second panic from poisoning other locks acquired for the same dispatch.
pub(crate) fn read<T: ?Sized>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn write<T: ?Sized>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) struct NativeAllocation<T> {
    /// The first element, at a multiple of [`Self::ALIGN`] inside the allocation.
    ptr: NonNull<T>,
    /// What the allocator returned for `layout`; null if `layout` has no bytes.
    base: *mut u8,
    layout: Layout,
    len: usize,
    bytes: Arc<AtomicUsize>,
}

// SAFETY: this owns its elements like a Vec. Moving it transfers ownership,
// and a shared reference exposes only shared slices. CubeElement is Send + Sync.
unsafe impl<T: CubeElement> Send for NativeAllocation<T> {}
// SAFETY: mutation requires exclusive access, including through shared handles.
unsafe impl<T: CubeElement> Sync for NativeAllocation<T> {}

/// The largest alignment for which the system allocator takes zeroed blocks from `calloc`.
const CALLOC_ALIGN: usize = 16;

impl<T: CubeElement> NativeAllocation<T> {
    /// The alignment of the first element: a cache line, or more if `T` needs it.
    const ALIGN: usize = if align_of::<T>() > 64 {
        align_of::<T>()
    } else {
        64
    };

    pub fn new(client: &Client, len: usize) -> Result<Self> {
        let bytes = client.native()?.bytes.clone();
        let size = Layout::array::<T>(len)
            .map_err(|_| DeviceError::TooLarge)?
            .size();
        let (ptr, base, layout) = if size == 0 {
            let layout =
                Layout::from_size_align(0, Self::ALIGN).map_err(|_| DeviceError::TooLarge)?;
            (layout.dangling_ptr().cast(), std::ptr::null_mut(), layout)
        } else {
            // The system allocator clears a block aligned beyond `CALLOC_ALIGN` itself, on this
            // thread, before a kernel starts. A larger block of that alignment comes from
            // `calloc`: the pages of a large one are zero already, and the workers touch them.
            let padded = size.checked_add(Self::ALIGN).ok_or(DeviceError::TooLarge)?;
            let layout =
                Layout::from_size_align(padded, CALLOC_ALIGN).map_err(|_| DeviceError::TooLarge)?;
            // SAFETY: the layout has nonzero size.
            let base = unsafe { alloc_zeroed(layout) };
            if base.is_null() {
                return Err(DeviceError::TooLarge);
            }
            // SAFETY: the offset to the next multiple of ALIGN, a power of two, is below ALIGN,
            // so `size` bytes from there stay inside the block. The pointer is aligned for T,
            // and zero is valid for every CubeElement (Pod), including the padded tail.
            let first = unsafe { base.add(base.addr().wrapping_neg() & (Self::ALIGN - 1)) };
            (
                NonNull::new(first.cast()).ok_or(DeviceError::TooLarge)?,
                base,
                layout,
            )
        };
        bytes.fetch_add(size, Ordering::Relaxed);
        Ok(Self {
            ptr,
            base,
            layout,
            len,
            bytes,
        })
    }

    #[cfg(feature = "testing")]
    pub fn alignment(&self) -> usize {
        1 << self.ptr.addr().get().trailing_zeros()
    }
}

impl<T: CubeElement> Deref for NativeAllocation<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: new initialized len elements in a single allocation (or
        // aligned dangling pointer for ZSTs). The borrow keeps it alive.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: CubeElement> DerefMut for NativeAllocation<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as for deref, with exclusive access for the slice lifetime.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for NativeAllocation<T> {
    fn drop(&mut self) {
        if !self.base.is_null() {
            // SAFETY: this is the unique owner of the block that alloc_zeroed
            // returned for exactly this layout. Pod needs no drop glue.
            unsafe { dealloc(self.base, self.layout) };
            self.bytes
                .fetch_sub(self.len * size_of::<T>(), Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceBuffer;

    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(C, align(128))]
    struct Aligned([u64; 16]);

    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(C)]
    struct Empty;

    macro_rules! element {
        ($t:ty) => {
            // SAFETY: both test types consist entirely of zeroable fields.
            unsafe impl bytemuck::Zeroable for $t {}
            // SAFETY: the u64 array fills all 128 bytes, and the empty type
            // occupies none. No padding or invalid bit patterns in either.
            unsafe impl bytemuck::Pod for $t {}
            impl CubeElement for $t {
                fn type_name() -> &'static str {
                    stringify!($t)
                }
                fn as_bytes(slice: &[Self]) -> &[u8] {
                    bytemuck::cast_slice(slice)
                }
                fn from_bytes(bytes: &[u8]) -> &[Self] {
                    bytemuck::cast_slice(bytes)
                }
                fn cube_type() -> cubecl::ir::ElemType {
                    u32::cube_type()
                }
                fn maximum_value() -> Self {
                    bytemuck::Zeroable::zeroed()
                }
                fn minimum_value() -> Self {
                    bytemuck::Zeroable::zeroed()
                }
            }
        };
    }
    element!(Aligned);
    element!(Empty);

    #[test]
    fn over_aligned_and_zero_sized_storage() {
        let c = Client::cpu_with_threads(1).unwrap();
        let x = DeviceBuffer::from_host(&c, &[Aligned([7; 16])]).unwrap();
        assert!(x.native_data_ptr_align().unwrap() >= 128);
        assert_eq!(
            x.deep_clone().unwrap().to_host().unwrap(),
            [Aligned([7; 16])]
        );
        assert_eq!(x.read_padded_host().unwrap()[1..], [Aligned([0; 16]); 15]);
        let mut z = DeviceBuffer::<Empty>::zeros(&c, 17).unwrap();
        z.write_host(&[Empty; 17]).unwrap();
        assert!(z.native_data_ptr_align().unwrap() >= 64);
        assert_eq!(z.footprint_bytes(), 0);
        assert_eq!(z.deep_clone().unwrap().to_host().unwrap().len(), 17);
        assert_eq!(z.read_padded_host().unwrap().len(), 32);
    }

    /// Small blocks and blocks the allocator maps on their own (over 64 MiB), some of them reused
    /// after a drop: every buffer is zero to the end of its padding and aligned to 64 bytes.
    #[test]
    fn new_buffers_are_aligned_and_zero() {
        let c = Client::cpu_with_threads(2).unwrap();
        for len in [1, 17, 4096, 100_003, (64 << 20) / 8 + 5] {
            for _ in 0..3 {
                let mut x = DeviceBuffer::<f64>::uninit(&c, len).unwrap();
                assert!(x.native_data_ptr_align().unwrap() >= 64);
                let host = x.read_padded_host().unwrap();
                assert_eq!(host.len(), x.padded_len());
                assert!(host.iter().all(|&v| v.to_bits() == 0), "{len}");
                x.write_host(&vec![1.5; len]).unwrap();
            }
        }
        assert_eq!(c.memory_usage_bytes(), (0, 0));
    }

    #[test]
    fn accounting_tracks_live_allocations_once() {
        let c = Client::cpu_with_threads(1).unwrap();
        let mut x = DeviceBuffer::from_host(&c, &[2u32; 17]).unwrap();
        let a = x.share();
        let b = x.deep_clone().unwrap();
        assert_eq!(c.memory_usage_bytes(), (256, 256));
        x.write_host(&[3; 17]).unwrap();
        assert_eq!(a.to_host().unwrap(), [3; 17]);
        assert_eq!(b.to_host().unwrap(), [2; 17]);
        drop(x);
        assert_eq!(c.memory_usage_bytes().0, 256);
        drop(a);
        c.memory_cleanup();
        assert_eq!(c.memory_usage_bytes().0, 128);
        drop(b);
        assert_eq!(c.memory_usage_bytes(), (0, 0));
    }
}
