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
    ptr: NonNull<T>,
    layout: Layout,
    len: usize,
    bytes: Arc<AtomicUsize>,
}

// SAFETY: this owns its elements like a Vec. Moving it transfers ownership,
// and a shared reference exposes only shared slices. CubeElement is Send + Sync.
unsafe impl<T: CubeElement> Send for NativeAllocation<T> {}
// SAFETY: mutation requires exclusive access, including through shared handles.
unsafe impl<T: CubeElement> Sync for NativeAllocation<T> {}

impl<T: CubeElement> NativeAllocation<T> {
    pub fn new(client: &Client, len: usize) -> Result<Self> {
        let bytes = client.native()?.bytes.clone();
        let layout = Layout::array::<T>(len)
            .and_then(|layout| layout.align_to(64))
            .map_err(|_| DeviceError::TooLarge)?;
        let ptr = if layout.size() == 0 {
            layout.dangling_ptr().cast()
        } else {
            // SAFETY: nonzero checked layout aligned for T. Zero is valid for
            // every CubeElement (Pod), including the entire padded tail.
            NonNull::new(unsafe { alloc_zeroed(layout) })
                .ok_or(DeviceError::TooLarge)?
                .cast()
        };
        bytes.fetch_add(layout.size(), Ordering::Relaxed);
        Ok(Self {
            ptr,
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
        if self.layout.size() != 0 {
            // SAFETY: this is the unique owner of the pointer returned by
            // alloc_zeroed with exactly this layout. Pod needs no drop glue.
            unsafe { dealloc(self.ptr.as_ptr().cast(), self.layout) };
            self.bytes.fetch_sub(self.layout.size(), Ordering::Relaxed);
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
