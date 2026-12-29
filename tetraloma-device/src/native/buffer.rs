//! The only raw pointers in the host storage path. A shared allocation lives
//! behind an RwLock, so slice lifetimes are bounded by its guards.
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    ops::{Deref, DerefMut},
    ptr::NonNull,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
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

/// A block of the system allocator, zeroed when it was allocated. Owned like a Box.
struct Block {
    base: NonNull<u8>,
    layout: Layout,
}

// SAFETY: this owns its memory and gives no access to it, so any thread may free it.
unsafe impl Send for Block {}

impl Block {
    /// The alignment of every block: the largest for which the system allocator takes zeroed
    /// memory from `calloc`. It clears a block of a larger alignment itself, on this thread,
    /// before a kernel starts. The pages of a large block from `calloc` are zero already, and
    /// the workers touch them.
    const ALIGN: usize = 16;

    fn new(size: usize) -> Option<Self> {
        let layout = Layout::from_size_align(size, Self::ALIGN).ok()?;
        assert!(size > 0, "a block has bytes");
        // SAFETY: the layout has nonzero size.
        let base = NonNull::new(unsafe { alloc_zeroed(layout) })?;
        Some(Self { base, layout })
    }

    fn size(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the block that alloc_zeroed returned for exactly
        // this layout. Pod needs no drop glue.
        unsafe { dealloc(self.base.as_ptr(), self.layout) };
    }
}

/// The memory of a native client and its clones: the bytes of its buffers, and the blocks kept
/// for reuse (ADR-0107).
#[derive(Default)]
pub(crate) struct NativeMemory {
    /// Bytes of live buffers, padding included.
    bytes: AtomicUsize,
    pool: Mutex<Pool>,
}

/// Blocks of [`Pool::MIN`] bytes or more.
#[derive(Default)]
struct Pool {
    /// Free blocks, the oldest first.
    kept: Vec<Block>,
    kept_bytes: usize,
    /// Bytes of the blocks in use, each in full.
    used_bytes: usize,
    /// The largest `used_bytes` so far, and the bound of `used_bytes + kept_bytes`.
    peak_bytes: usize,
}

impl Pool {
    /// The smallest block worth keeping. The allocator reuses smaller ones itself.
    const MIN: usize = 1 << 20;
    /// A kept block serves requests down to this fraction of its size.
    const MAX_RATIO: usize = 64;

    /// Counts a block for `size` bytes as used: the best kept one, or none if the caller has to
    /// allocate it. Then the second value holds the blocks that must be freed for it.
    fn take(&mut self, size: usize) -> (Option<Block>, Vec<Block>) {
        let fits = size..=size.saturating_mul(Self::MAX_RATIO);
        let best = (0..self.kept.len())
            .filter(|&i| fits.contains(&self.kept[i].size()))
            .min_by_key(|&i| self.kept[i].size());
        let block = best.map(|i| self.kept.remove(i));
        self.kept_bytes -= block.as_ref().map_or(0, Block::size);
        self.used_bytes += block.as_ref().map_or(size, Block::size);
        self.peak_bytes = self.peak_bytes.max(self.used_bytes);
        let mut excess = (self.used_bytes + self.kept_bytes).saturating_sub(self.peak_bytes);
        let mut freed = 0;
        while excess > 0 {
            let size = self.kept[freed].size();
            self.kept_bytes -= size;
            excess = excess.saturating_sub(size);
            freed += 1;
        }
        (block, self.kept.drain(..freed).collect())
    }

    /// Keeps a block that was in use.
    fn give(&mut self, block: Block) {
        self.used_bytes -= block.size();
        self.kept_bytes += block.size();
        self.kept.push(block);
    }

    fn clear(&mut self) -> Vec<Block> {
        self.kept_bytes = 0;
        std::mem::take(&mut self.kept)
    }
}

impl NativeMemory {
    // Nothing panics while the lock is held, except on a broken count. Blocks are freed after
    // the lock is released, because unmapping a large one takes milliseconds.
    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A block of at least `size` bytes, and whether it is new and therefore zero.
    fn take(&self, size: usize) -> Option<(Block, bool)> {
        if size < Pool::MIN {
            return Some((Block::new(size)?, true));
        }
        let (block, excess) = self.pool().take(size);
        drop(excess);
        if let Some(block) = block {
            return Some((block, false));
        }
        let block = Block::new(size).or_else(|| {
            self.cleanup();
            Block::new(size)
        });
        if block.is_none() {
            self.pool().used_bytes -= size;
        }
        Some((block?, true))
    }

    fn give(&self, block: Block) {
        if block.size() >= Pool::MIN {
            self.pool().give(block);
        }
    }

    /// Frees the kept blocks.
    pub fn cleanup(&self) {
        let kept = self.pool().clear();
        drop(kept);
    }

    /// Bytes of live buffers, and these with the kept blocks.
    pub fn usage(&self) -> (usize, usize) {
        let bytes = self.bytes.load(Ordering::Relaxed);
        (bytes, bytes + self.pool().kept_bytes)
    }
}

pub(crate) struct NativeAllocation<T> {
    /// The first element, at a multiple of [`Self::ALIGN`] inside the block.
    ptr: NonNull<T>,
    /// None if the elements have no bytes.
    block: Option<Block>,
    len: usize,
    memory: Arc<NativeMemory>,
}

// SAFETY: this owns its elements like a Vec. Moving it transfers ownership,
// and a shared reference exposes only shared slices. CubeElement is Send + Sync.
unsafe impl<T: CubeElement> Send for NativeAllocation<T> {}
// SAFETY: mutation requires exclusive access, including through shared handles.
unsafe impl<T: CubeElement> Sync for NativeAllocation<T> {}

impl<T: CubeElement> NativeAllocation<T> {
    /// The alignment of the first element: a cache line, or more if `T` needs it.
    const ALIGN: usize = if align_of::<T>() > 64 {
        align_of::<T>()
    } else {
        64
    };

    /// `padded` elements, zero from `len` on. The first `len` are unspecified.
    pub fn new(client: &Client, len: usize, padded: usize) -> Result<Self> {
        let memory = client.native()?.memory.clone();
        let size = Layout::array::<T>(padded)
            .map_err(|_| DeviceError::TooLarge)?
            .size();
        let mut new = if size == 0 {
            let layout =
                Layout::from_size_align(0, Self::ALIGN).map_err(|_| DeviceError::TooLarge)?;
            Self {
                ptr: layout.dangling_ptr().cast(),
                block: None,
                len: padded,
                memory,
            }
        } else {
            let bytes = size.checked_add(Self::ALIGN).ok_or(DeviceError::TooLarge)?;
            let (block, zero) = memory.take(bytes).ok_or(DeviceError::TooLarge)?;
            let base = block.base;
            // SAFETY: the offset to the next multiple of ALIGN, a power of two, is below ALIGN,
            // so `size` bytes from there stay inside the block of at least `bytes`. The pointer
            // is aligned for T. The block was zeroed when it was allocated, and only Pod values
            // have been written to it since, so all of it is initialised, and any bytes are
            // valid for every CubeElement (Pod).
            let ptr = unsafe { base.add(base.addr().get().wrapping_neg() & (Self::ALIGN - 1)) };
            memory.bytes.fetch_add(size, Ordering::Relaxed);
            let mut new = Self {
                ptr: ptr.cast(),
                block: Some(block),
                len: padded,
                memory,
            };
            if !zero {
                new[len..].fill(T::zeroed());
            }
            new
        };
        if cfg!(debug_assertions) {
            poison(&mut new[..len]);
        }
        Ok(new)
    }

    #[cfg(feature = "testing")]
    pub fn alignment(&self) -> usize {
        1 << self.ptr.addr().get().trailing_zeros()
    }
}

impl<T: CubeElement> Deref for NativeAllocation<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: new made len initialized elements in a single allocation (or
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
        if let Some(block) = self.block.take() {
            self.memory
                .bytes
                .fetch_sub(self.len * size_of::<T>(), Ordering::Relaxed);
            self.memory.give(block);
        }
    }
}

/// NaN in f32 and f64, and an index out of range in u32: a kernel that relies on the contents of
/// a new buffer then fails its tests (ADR-0107).
const POISON: u32 = 0x7FF8_A5A5;

fn poison<T: CubeElement>(data: &mut [T]) {
    if size_of::<T>() > 0 {
        for word in bytemuck::cast_slice_mut::<T, u8>(data).chunks_mut(4) {
            word.copy_from_slice(&POISON.to_ne_bytes()[..word.len()]);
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
    /// after a drop: every buffer is aligned to 64 bytes and has zero padding, and its elements
    /// hold no zeros that a kernel could rely on.
    #[test]
    fn new_buffers_are_aligned_with_zero_padding() {
        let c = Client::cpu_with_threads(2).unwrap();
        for len in [1, 17, 4096, 200_003, (64 << 20) / 8 + 5] {
            for _ in 0..3 {
                let mut x = DeviceBuffer::<f64>::uninit(&c, len).unwrap();
                assert!(x.native_data_ptr_align().unwrap() >= 64);
                let host = x.read_padded_host().unwrap();
                assert_eq!(host.len(), x.padded_len());
                assert!(host[len..].iter().all(|v| v.to_bits() == 0), "{len}");
                if cfg!(debug_assertions) {
                    assert!(host[..len].iter().all(|v| v.is_nan()), "{len}");
                }
                x.write_host(&vec![1.5; len]).unwrap();
            }
        }
        c.memory_cleanup();
        assert_eq!(c.memory_usage_bytes(), (0, 0));
    }

    fn address<T: CubeElement>(x: &DeviceBuffer<T>) -> usize {
        read(x.native().unwrap()).as_ptr().addr()
    }

    #[test]
    fn a_dropped_block_serves_the_next_request_that_fits() {
        const MIB: usize = 1 << 20;
        let c = Client::cpu_with_threads(1).unwrap();
        let bytes = |n| DeviceBuffer::<u32>::uninit(&c, n / 4).unwrap();
        let large = bytes(128 * MIB);
        let at = address(&large);
        drop(large);
        let (used, reserved) = c.memory_usage_bytes();
        assert_eq!(used, 0);
        assert!(reserved >= 128 * MIB);
        // A small buffer leaves the block alone.
        let x = bytes(MIB / 2);
        assert!(!(at..at + 128 * MIB).contains(&address(&x)));
        assert!(c.memory_usage_bytes().1 >= 128 * MIB);
        // This one is too small for the block, and needs room below the peak: the block goes.
        let y = bytes(MIB + 64);
        assert!(c.memory_usage_bytes().1 < 2 * MIB);
        drop((x, y));

        let large = bytes(128 * MIB);
        let at = address(&large);
        drop(large);
        // Another type with a larger alignment, in the same block.
        let x = DeviceBuffer::<Aligned>::uninit(&c, 16 * MIB / 128).unwrap();
        assert!((at..at + 128 * MIB).contains(&address(&x)));
        assert_eq!(address(&x) % 128, 0);
        // The block is in use once only.
        let y = bytes(16 * MIB);
        assert!(!(at..at + 128 * MIB).contains(&address(&y)));
        drop((x, y));
        c.memory_cleanup();
        assert_eq!(c.memory_usage_bytes(), (0, 0));
    }

    #[test]
    fn a_buffer_returns_its_block_to_the_client_that_made_it() {
        let (c, other) = (
            Client::cpu_with_threads(1).unwrap(),
            Client::cpu_with_threads(1).unwrap(),
        );
        let x = DeviceBuffer::<u32>::uninit(&c.clone(), 1 << 20).unwrap();
        let memory = Arc::downgrade(&c.native().unwrap().memory);
        let alias = x.share();
        drop(x);
        assert_eq!(c.memory_usage_bytes().0, 4 << 20);
        drop(alias);
        assert_eq!(c.memory_usage_bytes().0, 0);
        assert!(c.memory_usage_bytes().1 >= 4 << 20);
        assert_eq!(other.memory_usage_bytes(), (0, 0));
        // The last buffer frees the blocks of a client that is gone.
        let y = DeviceBuffer::<u32>::uninit(&c, 1 << 20).unwrap();
        drop(c);
        assert!(memory.upgrade().is_some());
        drop(y);
        assert!(memory.upgrade().is_none());
    }

    proptest::proptest! {
        /// Whatever the order of requests: the counts are those of the blocks, blocks in use and
        /// kept stay within the peak, and a block fits its request.
        #[test]
        fn the_pool_stays_within_the_peak(
            steps in proptest::collection::vec((0..3u8, 0..8usize, 1..200usize), 1..200)
        ) {
            const UNIT: usize = Pool::MIN;
            let mut pool = Pool::default();
            let (mut used, mut peak): (Vec<Block>, usize) = (Vec::new(), 0);
            for (what, at, units) in steps {
                if what > 0 {
                    let size = units * UNIT;
                    let (block, _freed) = pool.take(size);
                    // A block that is never touched costs no memory.
                    let block = block.unwrap_or_else(|| Block::new(size).unwrap());
                    assert!((size..=64 * size).contains(&block.size()));
                    used.push(block);
                } else if !used.is_empty() {
                    pool.give(used.swap_remove(at % used.len()));
                }
                let sum = |blocks: &[Block]| blocks.iter().map(Block::size).sum::<usize>();
                peak = peak.max(sum(&used));
                assert_eq!(pool.used_bytes, sum(&used));
                assert_eq!(pool.kept_bytes, sum(&pool.kept));
                assert_eq!(pool.peak_bytes, peak);
                assert!(pool.used_bytes + pool.kept_bytes <= peak);
            }
        }
    }

    /// Threads that share a client never get the same block at one time.
    #[test]
    fn blocks_are_exclusive_across_threads() {
        let c = Client::cpu_with_threads(2).unwrap();
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let c = &c;
                s.spawn(move || {
                    for i in 0..50u32 {
                        let len = (1 << 18) + (i as usize * 7919) % (1 << 18);
                        let mut x = DeviceBuffer::<u32>::uninit(c, len).unwrap();
                        let mark = t << 16 | i;
                        x.write_host(&vec![mark; len]).unwrap();
                        std::thread::yield_now();
                        assert!(x.to_host().unwrap().iter().all(|&v| v == mark));
                    }
                });
            }
        });
        assert_eq!(c.memory_usage_bytes().0, 0);
        c.memory_cleanup();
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
