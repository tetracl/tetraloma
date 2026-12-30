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
    /// Bytes of live buffers in blocks below [`Pool::MIN`], padding included.
    small: AtomicUsize,
    /// The same for the blocks of the pool.
    large: AtomicUsize,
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

    /// The best kept block for `size` bytes, now counted as used. If there is none, the caller
    /// allocates one and calls [`Self::add`]; the blocks to free before that come second.
    fn take(&mut self, size: usize) -> (Option<Block>, Vec<Block>) {
        let fits = size..=size.saturating_mul(Self::MAX_RATIO);
        let best = (0..self.kept.len())
            .filter(|&i| fits.contains(&self.kept[i].size()))
            .min_by_key(|&i| self.kept[i].size());
        let Some(best) = best else {
            return (None, self.trim(size));
        };
        let block = self.kept.remove(best);
        self.kept_bytes -= block.size();
        let excess = self.add(block.size());
        (Some(block), excess)
    }

    /// Counts a block of `size` bytes as used. The returned blocks must be freed.
    fn add(&mut self, size: usize) -> Vec<Block> {
        self.used_bytes += size;
        self.peak_bytes = self.peak_bytes.max(self.used_bytes);
        self.trim(0)
    }

    /// Removes the oldest kept blocks that have no room below the peak beside the blocks in use
    /// and `size` more bytes. A request that fails must not raise the peak, so this leaves it.
    fn trim(&mut self, size: usize) -> Vec<Block> {
        let used = self.used_bytes.saturating_add(size);
        let room = self.peak_bytes.saturating_sub(used);
        let mut freed = 0;
        while self.kept_bytes > room {
            self.kept_bytes -= self.kept[freed].size();
            freed += 1;
        }
        self.kept.drain(..freed).collect()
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
        // A size that no block can have must not cost the kept ones.
        Layout::from_size_align(size, Block::ALIGN).ok()?;
        let (block, excess) = self.pool().take(size);
        drop(excess);
        if let Some(block) = block {
            return Some((block, false));
        }
        let block = Block::new(size).or_else(|| {
            self.cleanup();
            Block::new(size)
        })?;
        let excess = self.pool().add(size);
        drop(excess);
        Some((block, true))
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

    /// The count for buffers in blocks of `block` bytes.
    fn live(&self, block: usize) -> &AtomicUsize {
        if block < Pool::MIN {
            &self.small
        } else {
            &self.large
        }
    }

    /// Bytes of live buffers, and the bytes reserved for them and for reuse: a block of the pool
    /// counts in full, also when a smaller buffer uses it.
    pub fn usage(&self) -> (usize, usize) {
        // Locked first: a buffer is counted after its block and leaves the count before it, so
        // the bytes read under the lock are never more than the blocks.
        let pool = self.pool();
        let small = self.small.load(Ordering::Relaxed);
        let large = self.large.load(Ordering::Relaxed);
        (small + large, small + pool.used_bytes + pool.kept_bytes)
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
            memory.live(block.size()).fetch_add(size, Ordering::Relaxed);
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
                .live(block.size())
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

    /// Small blocks and blocks the allocator maps on their own (over 64 MiB), the larger ones
    /// reused for shorter and shorter buffers, whose padding lies on elements of the last one:
    /// every buffer is aligned to 64 bytes and has zero padding, and its elements hold no zeros
    /// that a kernel could rely on.
    #[test]
    fn new_buffers_are_aligned_with_zero_padding() {
        fn check<T: CubeElement>(value: T, unusable: fn(T) -> bool) {
            let c = Client::cpu_with_threads(2).unwrap();
            for longest in [3, 19, 4096, 400_003, (64 << 20) / size_of::<T>() + 5] {
                for len in [longest, longest - 1, longest - 2] {
                    let mut x = DeviceBuffer::<T>::uninit(&c, len).unwrap();
                    assert!(x.native_data_ptr_align().unwrap() >= 64);
                    let host = x.read_padded_host().unwrap();
                    assert_eq!(host.len(), x.padded_len());
                    assert!(T::as_bytes(&host[len..]).iter().all(|&b| b == 0), "{len}");
                    if cfg!(debug_assertions) {
                        assert!(host[..len].iter().all(|&v| unusable(v)), "{len}");
                    }
                    x.write_host(&vec![value; len]).unwrap();
                }
            }
            c.memory_cleanup();
            assert_eq!(c.memory_usage_bytes(), (0, 0));
        }
        check(1.5f64, f64::is_nan);
        check(1.5f32, f32::is_nan);
        check(7u32, |v| v == POISON);
    }

    /// A buffer larger than the address space, or than the system gives, is an error that costs
    /// nothing: the peak stays, and with it the bound on the kept blocks.
    #[test]
    fn a_failed_request_does_not_raise_the_peak() {
        let c = Client::cpu_with_threads(1).unwrap();
        drop(DeviceBuffer::<u32>::uninit(&c, 1 << 20).unwrap());
        let peak = || c.native().unwrap().memory.pool().peak_bytes;
        let before = peak();
        assert!(before >= 4 << 20);
        // The first size is refused before it costs a kept block. The second one is tried.
        for (bytes, kept) in [(isize::MAX as usize & !63, before), (1 << 62, 0)] {
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| {
                        let x = DeviceBuffer::<u32>::uninit(&c, bytes / 4);
                        assert!(matches!(x, Err(DeviceError::TooLarge)));
                    });
                }
            });
            assert_eq!((peak(), c.memory_usage_bytes()), (before, (0, kept)));
        }
    }

    #[test]
    fn the_oldest_kept_blocks_are_freed_first() {
        const UNIT: usize = Pool::MIN;
        let mut pool = Pool::default();
        let blocks = [10, 12, 11].map(|units| {
            assert!(pool.take(units * UNIT).0.is_none());
            assert!(pool.add(units * UNIT).is_empty());
            Block::new(units * UNIT).unwrap()
        });
        blocks.into_iter().for_each(|b| pool.give(b));
        let (block, freed) = pool.take(13 * UNIT);
        assert!(block.is_none());
        assert_eq!(
            freed.iter().map(Block::size).collect::<Vec<_>>(),
            [10 * UNIT, 12 * UNIT]
        );
        assert_eq!(pool.kept[0].size(), 11 * UNIT);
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
        let (used, reserved) = c.memory_usage_bytes();
        assert_eq!(used, 16 * MIB);
        assert!(reserved >= 128 * MIB);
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
        /// Whatever the order of requests, also of ones the system refuses: the counts are those of the blocks, blocks in use and
        /// kept stay within the peak, and a block fits its request.
        #[test]
        fn the_pool_stays_within_the_peak(
            steps in proptest::collection::vec((0..4u8, 0..8usize, 1..200usize), 1..200)
        ) {
            const UNIT: usize = Pool::MIN;
            let mut pool = Pool::default();
            let (mut used, mut peak): (Vec<Block>, usize) = (Vec::new(), 0);
            for (what, at, units) in steps {
                let size = units * UNIT;
                if what == 3 {
                    if let (Some(block), _freed) = pool.take(size) {
                        used.push(block);
                    }
                } else if what > 0 {
                    let (block, _freed) = pool.take(size);
                    // A block that is never touched costs no memory.
                    let block = block.unwrap_or_else(|| {
                        pool.add(size);
                        Block::new(size).unwrap()
                    });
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
