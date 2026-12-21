//! Stable LSD radix sort with 8-bit digits; SortDigits is generic over the vector size.
//!
//! One partition, from the SortDigits plan: a unit owns `items_per_unit · vector_size`
//! consecutive keys and a cube `cube_dim` times as many. Each pass sorts by one 8-bit digit,
//! from the last word's lowest digit to word 0's highest, in three launches:
//!
//! 1. **SortDigits** counts the digits of each cube in shared memory and writes the counts
//!    digit-major, `counts[digit · cubes + cube]`. Under the blocks scheme each unit counts
//!    into its own shared column and the columns are summed in unit order; under the split
//!    scheme the cube's units share 256 atomic counters.
//! 2. The exclusive scan of the counts gives each (digit, cube) its first output position.
//! 3. A stable scatter ranks the keys of each cube with the same digit in input order and
//!    writes each key and its payload to its offset plus its rank. The ranking scheme is
//!    chosen from the plan:
//!    - **Blocks** (`items_per_unit > 1`, CPUs): each unit counts the digits of its block in
//!      shared memory, the counts are scanned across the units of the cube, and each unit
//!      walks its block again. The digits are processed in chunks that fit in shared memory.
//!    - **Split** (`items_per_unit = 1`, GPUs): the cube sorts its digits stably in shared
//!      memory by eight 1-bit splits; a key's rank is its position minus the first position
//!      of its digit.
//!
//! The counts are integers and every rank follows the input order, so the result is bitwise
//! deterministic. The passes ping-pong between two buffers; no cube waits for another.

use cubecl::prelude::*;

use crate::buffer::pad_len;
use crate::device_error::{DeviceError, Result};
use crate::plan::debug_assert_bindings;
use crate::{DeviceBuffer, KernelKind, LaunchPlan, SortKeys, VECTOR_PAD, exclusive_scan, testing};

/// Digits per pass: 8 bits.
const RADIX: usize = 256;
/// Bits of a packed split slot that hold the key's position in its cube; the digit is above.
const SLOT_BITS: u32 = 16;

/// The split scheme's digit counts of the cube's keys, through 256 shared atomic counters,
/// written to `counts[digit · cubes + CUBE_POS]`. Reads the
/// plane of the pass's word, which starts at vector `plane`; lanes at index >= `len` are not
/// counted.
#[cube(launch_unchecked)]
fn sort_digits_kernel<N: Size>(
    words: &[Vector<u32, N>],
    counts: &mut [u32],
    plane: u32,
    shift: u32,
    len: u32,
    num_vectors: u32,
    items_per_unit: u32,
    cubes: u32,
    #[comptime] cube_dim: u32,
) {
    let lanes = N::value();
    let hist = Shared::<[Atomic<u32>]>::new_slice(RADIX);
    let mut b = UNIT_POS as usize;
    while b < RADIX {
        hist[b].store(0u32);
        b += cube_dim as usize;
    }
    sync_cube();
    let len = len as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let v = first + i;
        if v < num_vectors as usize {
            let start = v * lanes;
            let digits = (words[plane as usize + v] >> Vector::<u32, N>::broadcast(shift))
                & Vector::<u32, N>::broadcast(255u32);
            if start + lanes <= len {
                #[unroll]
                for l in 0..lanes {
                    hist[digits.extract(l) as usize].fetch_add(1u32);
                }
            } else if start < len {
                // The one vector that holds the end.
                #[unroll]
                for l in 0..lanes {
                    if start + l < len {
                        hist[digits.extract(l) as usize].fetch_add(1u32);
                    }
                }
            }
        }
    }
    sync_cube();
    let mut b = UNIT_POS as usize;
    while b < RADIX {
        counts[b * cubes as usize + CUBE_POS] = hist[b].load();
        b += cube_dim as usize;
    }
}

/// The blocks scheme's digit counts, without atomics: per digit chunk, each unit counts the
/// digits of its `items_per_unit` vectors into its own column of shared memory, and the
/// columns are summed in unit order into `counts[digit · cubes + CUBE_POS]`. A column holds
/// one unit's `chunk_digits` counters contiguously, so units that are threads (CPUs) do not
/// write the same cache lines. Lanes outside the chunk or at index >= `len` add 0.
#[cube(launch_unchecked)]
fn sort_digits_blocks_kernel<N: Size>(
    words: &[Vector<u32, N>],
    counts: &mut [u32],
    plane: u32,
    shift: u32,
    len: u32,
    num_vectors: u32,
    items_per_unit: u32,
    cubes: u32,
    #[comptime] cube_dim: u32,
    #[comptime] chunk_digits: u32,
) {
    let lanes = N::value();
    let units = cube_dim as usize;
    let chunk = chunk_digits as usize;
    let mut columns = Shared::<[u32]>::new_slice(chunk * units);
    let column = UNIT_POS as usize * chunk;
    let len = len as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    let mut d0 = 0u32;
    while d0 < RADIX as u32 {
        for d in 0..chunk {
            columns[column + d] = 0u32;
        }
        for i in 0..items_per_unit as usize {
            let v = first + i;
            if v < num_vectors as usize {
                let start = v * lanes;
                let digits = (words[plane as usize + v] >> Vector::<u32, N>::broadcast(shift))
                    & Vector::<u32, N>::broadcast(255u32);
                #[unroll]
                for l in 0..lanes {
                    // Digits below d0 wrap to large values and fall outside the chunk.
                    let d = digits.extract(l) - d0;
                    let inside = d < chunk_digits && start + l < len;
                    let slot = column + select(inside, d, 0u32) as usize;
                    columns[slot] += select(inside, 1u32, 0u32);
                }
            }
        }
        sync_cube();
        let mut d = UNIT_POS as usize;
        while d < chunk {
            let mut sum = 0u32;
            for u in 0..units {
                sum += columns[u * chunk + d];
            }
            counts[(d0 as usize + d) * cubes as usize + CUBE_POS] = sum;
            d += units;
        }
        sync_cube();
        d0 += chunk_digits;
    }
}

/// Writes key `j` (every word) and its payload to position `dest`.
#[cube]
fn move_key(
    keys_in: &[u32],
    payload_in: &[u32],
    keys_out: &mut [u32],
    payload_out: &mut [u32],
    j: usize,
    dest: usize,
    pad: usize,
    num_words: u32,
) {
    for w in 0..num_words as usize {
        keys_out[w * pad + dest] = keys_in[w * pad + j];
    }
    payload_out[dest] = payload_in[j];
}

/// The blocks scheme (`items_per_unit > 1`): each unit owns `span` consecutive keys. Per digit
/// chunk, each unit counts its block's digits in its column of `counts`, the columns are
/// scanned across the units in order, and each unit walks its block again, taking ranks from
/// its column.
#[cube(launch_unchecked)]
fn scatter_blocks_kernel(
    keys_in: &[u32],
    payload_in: &[u32],
    offsets: &[u32],
    keys_out: &mut [u32],
    payload_out: &mut [u32],
    len: u32,
    pad: u32,
    num_words: u32,
    plane: u32,
    shift: u32,
    span: u32,
    cubes: u32,
    #[comptime] cube_dim: u32,
    #[comptime] chunk_digits: u32,
) {
    let u = UNIT_POS as usize;
    let units = cube_dim as usize;
    let mut counts = Shared::<[u32]>::new_slice(chunk_digits as usize * units);
    let len = len as usize;
    let pad = pad as usize;
    let plane = plane as usize;
    let first = ABSOLUTE_POS * span as usize;
    let mut d0 = 0u32;
    while d0 < RADIX as u32 {
        for d in 0..chunk_digits as usize {
            counts[d * units + u] = 0u32;
        }
        for i in 0..span as usize {
            let j = first + i;
            if j < len {
                let d = ((keys_in[plane + j] >> shift) & 255u32) - d0;
                if d < chunk_digits {
                    counts[d as usize * units + u] += 1u32;
                }
            }
        }
        sync_cube();
        // Exclusive scan of each digit's row across the units, in unit order.
        let mut d = u;
        while d < chunk_digits as usize {
            let mut acc = 0u32;
            for v in 0..units {
                let c = counts[d * units + v];
                counts[d * units + v] = acc;
                acc += c;
            }
            d += units;
        }
        sync_cube();
        for i in 0..span as usize {
            let j = first + i;
            if j < len {
                let digit = (keys_in[plane + j] >> shift) & 255u32;
                let d = digit - d0;
                if d < chunk_digits {
                    let slot = d as usize * units + u;
                    let rank = counts[slot];
                    counts[slot] = rank + 1u32;
                    let dest = offsets[digit as usize * cubes as usize + CUBE_POS] + rank;
                    move_key(
                        keys_in,
                        payload_in,
                        keys_out,
                        payload_out,
                        j,
                        dest as usize,
                        pad,
                        num_words,
                    );
                }
            }
        }
        sync_cube();
        d0 += chunk_digits;
    }
}

/// The split scheme (`items_per_unit = 1`): each unit owns `N` consecutive keys. The cube's
/// `num_slots = cube_dim · N` slots hold `digit << SLOT_BITS | position`; eight stable 1-bit splits
/// sort them by digit, and a key's rank is its sorted slot minus the first slot of its digit. Keys
/// at index >= `len` take digit 255 and sort after every real key, so they change no rank.
#[cube(launch_unchecked)]
fn scatter_split_kernel<N: Size>(
    keys_in: &[u32],
    payload_in: &[u32],
    offsets: &[u32],
    keys_out: &mut [u32],
    payload_out: &mut [u32],
    len: u32,
    pad: u32,
    num_words: u32,
    plane: u32,
    shift: u32,
    cubes: u32,
    #[comptime] cube_dim: u32,
    #[comptime] num_slots: u32,
) {
    let lanes = N::value();
    let units = cube_dim as usize;
    let mut slots = Shared::<[u32]>::new_slice(num_slots as usize);
    let mut totals = Shared::<[u32]>::new_slice(cube_dim as usize);
    let mut starts = Shared::<[u32]>::new_slice(RADIX);
    let len = len as usize;
    let pad = pad as usize;
    let u = UNIT_POS as usize;
    let base = CUBE_POS * units * lanes;
    let mine = u * lanes;

    #[unroll]
    for l in 0..lanes {
        let j = base + mine + l;
        let mut digit = 255u32;
        if j < len {
            digit = (keys_in[plane as usize + j] >> shift) & 255u32;
        }
        slots[mine + l] = (digit << SLOT_BITS) | (mine + l) as u32;
    }
    sync_cube();

    for b in 0..8u32 {
        let bit_shift = SLOT_BITS + b;
        let mut values = Vector::<u32, N>::broadcast(0u32);
        let mut zeros = 0u32;
        #[unroll]
        for l in 0..lanes {
            let x = slots[mine + l];
            values.insert(l, x);
            zeros += 1u32 - ((x >> bit_shift) & 1u32);
        }
        // Inclusive scan of the units' zero counts (Hillis-Steele, fixed order).
        totals[u] = zeros;
        sync_cube();
        let mut stride = 1usize;
        while stride < units {
            let mut add = 0u32;
            if u >= stride {
                add = totals[u - stride];
            }
            sync_cube();
            totals[u] += add;
            sync_cube();
            stride *= 2;
        }
        let all_zeros = totals[units - 1];
        // Zeros before the slot: a zero goes there, a one after all zeros.
        let mut z = totals[u] - zeros;
        #[unroll]
        for l in 0..lanes {
            let x = values.extract(l);
            let bit = (x >> bit_shift) & 1u32;
            let p = (mine + l) as u32;
            let dest = (1u32 - bit) * z + bit * (all_zeros + p - z);
            slots[dest as usize] = x;
            z += 1u32 - bit;
        }
        sync_cube();
    }

    #[unroll]
    for l in 0..lanes {
        let p = mine + l;
        let digit = slots[p] >> SLOT_BITS;
        let mut prev = 256u32;
        if p > 0 {
            prev = slots[p - 1] >> SLOT_BITS;
        }
        if digit != prev {
            starts[digit as usize] = p as u32;
        }
    }
    sync_cube();
    #[unroll]
    for l in 0..lanes {
        let p = mine + l;
        let x = slots[p];
        let digit = x >> SLOT_BITS;
        let j = base + (x & ((1u32 << SLOT_BITS) - 1u32)) as usize;
        if j < len {
            let rank = p as u32 - starts[digit as usize];
            let dest = offsets[digit as usize * cubes as usize + CUBE_POS] + rank;
            move_key(
                keys_in,
                payload_in,
                keys_out,
                payload_out,
                j,
                dest as usize,
                pad,
                num_words,
            );
        }
    }
}

/// How the scatter ranks the keys of a cube.
#[derive(Clone, Copy, Debug)]
enum Scheme {
    /// Per-unit counters in shared memory, `chunk_digits` digits at a time.
    Blocks { chunk_digits: u32 },
    /// Eight 1-bit splits in shared memory.
    Split,
}

/// Sorts `keys` in ascending order, word 0 most significant, and permutes `payload` with them:
/// a stable least-significant-digit radix sort with 8-bit digits. Equal keys keep their input
/// order.
///
/// Entity creation finds equal sub-entities with it ([Meshes and
/// topology](https://tetracl.github.io/tetraloma/concepts/meshes.html#cells-and-entities)). The
/// result is the same on every run
/// ([Precision](https://tetracl.github.io/tetraloma/concepts/precision.html#determinism)).
///
/// # Errors
///
/// `LengthMismatch { expected: keys.len(), found: payload.len() }` if the lengths differ;
/// `TooLarge` if there are 2^32 or more keys, if the planar words or the digit counts
/// overflow u32 indices, if the device's shared memory cannot hold a cube's ranking, or if the
/// scan of the digit counts returns it (see [`exclusive_scan`](crate::exclusive_scan)).
///
/// # Example
///
/// ```
/// use tetraloma_device::{DeviceBuffer, SortKeys, radix_sort};
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// // Keys of two words, key-major: (1, 5), (0, 9), (1, 2), (0, 9).
/// let keys = SortKeys::from_host(&client, &[1, 5, 0, 9, 1, 2, 0, 9], 2).unwrap();
/// let payload = DeviceBuffer::from_host(&client, &[0u32, 1, 2, 3]).unwrap();
/// let (sorted, perm) = radix_sort(&keys, &payload).unwrap();
/// assert_eq!(sorted.to_host().unwrap(), vec![0, 9, 0, 9, 1, 2, 1, 5]);
/// assert_eq!(perm.to_host().unwrap(), vec![1, 3, 2, 0]); // stable: 1 before 3
/// ```
pub fn radix_sort(
    keys: &SortKeys,
    payload: &DeviceBuffer<u32>,
) -> Result<(SortKeys, DeviceBuffer<u32>)> {
    sort(Source::Borrowed(keys, payload))
}

/// [`radix_sort`] that consumes its input and sorts through it, so the device holds two sets of
/// keys and payloads instead of three; the result is the same. The passes write into the
/// input's memory, so a buffer that shares it (`DeviceBuffer::share`) is overwritten. For
/// tetraloma's entity creation (the M8 memory bound, docs/plans/M8.md T5b); not part of the
/// stable API.
///
/// # Errors
///
/// As for [`radix_sort`].
///
/// # Example
///
/// ```
/// use tetraloma_device::{DeviceBuffer, SortKeys, radix_sort_owned};
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let keys = SortKeys::from_host(&client, &[1, 5, 0, 9, 1, 2, 0, 9], 2).unwrap();
/// let payload = DeviceBuffer::from_host(&client, &[0u32, 1, 2, 3]).unwrap();
/// let (sorted, perm) = radix_sort_owned(keys, payload).unwrap();
/// assert_eq!(sorted.to_host().unwrap(), vec![0, 9, 0, 9, 1, 2, 1, 5]);
/// assert_eq!(perm.to_host().unwrap(), vec![1, 3, 2, 0]);
/// ```
#[doc(hidden)]
pub fn radix_sort_owned(
    keys: SortKeys,
    payload: DeviceBuffer<u32>,
) -> Result<(SortKeys, DeviceBuffer<u32>)> {
    sort(Source::Owned(keys, payload))
}

/// The input of [`sort`].
#[allow(clippy::large_enum_variant)] // passed once by value, never stored
enum Source<'a> {
    Borrowed(&'a SortKeys, &'a DeviceBuffer<u32>),
    Owned(SortKeys, DeviceBuffer<u32>),
}

/// [`radix_sort`] of `source`. The passes alternate between two sets of keys and payloads: two
/// new ones for a borrowed input (pass 0 reads the input), or a new one and the input itself.
fn sort(source: Source<'_>) -> Result<(SortKeys, DeviceBuffer<u32>)> {
    let (keys, payload) = match &source {
        Source::Borrowed(k, p) => (*k, *p),
        Source::Owned(k, p) => (k, p),
    };
    keys.words().client().check_buffer(payload)?;
    let len = keys.len();
    if payload.len() != len {
        return Err(DeviceError::LengthMismatch {
            expected: len,
            found: payload.len(),
        });
    }
    let client = keys.words().client();
    let num_words = keys.num_words();
    if len == 0 {
        return match source {
            Source::Owned(k, p) => Ok((k, p)),
            Source::Borrowed(..) => Ok((
                SortKeys::uninit(client, 0, num_words)?,
                DeviceBuffer::uninit(client, 0)?,
            )),
        };
    }
    let client = &client.clone();
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| DeviceError::TooLarge);
    let len_u32 = to_u32(len)?;
    let pad = pad_len(len)?;
    to_u32(keys.words().padded_len())?;

    let fresh = || -> Result<(SortKeys, DeviceBuffer<u32>)> {
        Ok((
            SortKeys::uninit(client, len, num_words)?,
            DeviceBuffer::<u32>::uninit(client, len)?,
        ))
    };
    if client.is_native_cpu() {
        let plan = crate::native_exec::NativePlan::elementwise(
            client,
            KernelKind::SortDigits,
            len,
            4,
            VECTOR_PAD,
            2,
        )?;
        let mut scratch = NativeScratch::new(&plan, len)?;
        let mut temp = fresh()?;
        let (mut initial, mut result) = match source {
            Source::Borrowed(k, p) => (Some((k, p)), fresh()?),
            Source::Owned(k, p) => (None, (k, p)),
        };
        for pass in 0..4 * num_words {
            let (k, p) = initial.take().unwrap_or((&result.0, &result.1));
            native_pass(&plan, &mut scratch, k, p, &mut temp, pad, pass)?;
            std::mem::swap(&mut temp, &mut result);
        }
        return Ok(result);
    }

    let plan = LaunchPlan::elementwise(client, KernelKind::SortDigits, len, 4, VECTOR_PAD, 2)?;
    let n = plan.vector_size;
    let cube_dim = plan.cube_dim.num_elems();
    let cubes = plan.num_cubes();
    let num_counts = cubes.checked_mul(RADIX).ok_or(DeviceError::TooLarge)?;
    to_u32(num_counts.checked_add(1).ok_or(DeviceError::TooLarge)?)?;
    let pad_u32 = to_u32(pad)?;
    let num_words_u32 = to_u32(num_words)?;
    let cubes_u32 = to_u32(cubes)?;
    let n_u32 = to_u32(n)?;
    let block = plan
        .items_per_unit
        .checked_mul(n_u32)
        .ok_or(DeviceError::TooLarge)?;
    let slots = cube_dim.checked_mul(n_u32).ok_or(DeviceError::TooLarge)?;
    let shared = testing::properties(client).hardware.max_shared_memory_size;
    let scheme = scheme(&plan, shared)?;

    // Pass p writes out[p mod 2] and reads out[(p + 1) mod 2], or the borrowed input in pass 0.
    let (input, out) = match source {
        Source::Borrowed(k, p) => (Some((k, p)), [fresh()?, fresh()?]),
        Source::Owned(k, p) => (None, [fresh()?, (k, p)]),
    };
    let passes = 4 * num_words;
    for pass in 0..passes {
        let (src_keys, src_payload) = match input {
            Some(input) if pass == 0 => input,
            _ => {
                let (k, p) = &out[(pass + 1) % 2];
                (k, p)
            }
        };
        let (dst_keys, dst_payload) = &out[pass % 2];
        let word = num_words - 1 - pass / 4;
        let plane = to_u32(word.checked_mul(pad).ok_or(DeviceError::TooLarge)?)?;
        let shift = 8 * (pass % 4) as u32;

        let counts = DeviceBuffer::<u32>::uninit(client, num_counts)?;
        debug_assert_bindings(client, 2);
        // SAFETY (both kernels): the words buffer holds num_words · pad elements, pad / n whole
        // vectors per plane; the kernels read vector plane / n + v only for v < num_vectors =
        // pad / n, so within the plane of `word`. `counts` holds 256 · cubes elements, and each
        // cube writes counts[b · cubes + CUBE_POS] for b < 256 and CUBE_POS < cubes. Split:
        // the shared array has 256 entries, indexed by digits (< 256) and by b < 256. Blocks:
        // it has chunk_digits · cube_dim entries, indexed by UNIT_POS · chunk_digits + d with
        // d < chunk_digits, and the chunks d0 + d (d0 a multiple of chunk_digits, which
        // divides 256) stay below 256.
        unsafe {
            match scheme {
                Scheme::Blocks { chunk_digits } => sort_digits_blocks_kernel::launch_unchecked(
                    client.cubecl()?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    n,
                    src_keys.words().as_cubecl()?.vector_arg(n),
                    counts.as_cubecl()?.arg(),
                    plane / n_u32,
                    shift,
                    len_u32,
                    plan.num_vectors,
                    plan.items_per_unit,
                    cubes_u32,
                    cube_dim,
                    chunk_digits,
                ),
                Scheme::Split => sort_digits_kernel::launch_unchecked(
                    client.cubecl()?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    n,
                    src_keys.words().as_cubecl()?.vector_arg(n),
                    counts.as_cubecl()?.arg(),
                    plane / n_u32,
                    shift,
                    len_u32,
                    plan.num_vectors,
                    plan.items_per_unit,
                    cubes_u32,
                    cube_dim,
                ),
            }
        }
        crate::native_exec::record_cubecl_launch();
        let offsets = exclusive_scan(&counts)?;
        debug_assert_bindings(client, 5);
        // SAFETY (both schemes): the kernels read key j and payload j only for j < len, at
        // w · pad + j < num_words · pad for w < num_words, and write them at dest = offsets of
        // (digit, cube) plus the key's rank. The rank counts the cube's earlier keys with the
        // same digit, and the offsets are the exclusive scan of those counts, so dest < len
        // and every dest is written once. `offsets` holds 256 · cubes + 1 elements and is read
        // at digit · cubes + CUBE_POS. Blocks: the shared array has chunk_digits · cube_dim
        // entries, indexed by d < chunk_digits and units < cube_dim. Split: the slots hold
        // cube_dim · n entries, indexed below that by positions and by the destinations of
        // the split (a permutation of the slots); `totals` has cube_dim entries and `starts`
        // 256, indexed by digits.
        unsafe {
            match scheme {
                Scheme::Blocks { chunk_digits } => scatter_blocks_kernel::launch_unchecked(
                    client.cubecl()?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    src_keys.words().as_cubecl()?.arg(),
                    src_payload.as_cubecl()?.arg(),
                    offsets.as_cubecl()?.arg(),
                    dst_keys.words().as_cubecl()?.arg(),
                    dst_payload.as_cubecl()?.arg(),
                    len_u32,
                    pad_u32,
                    num_words_u32,
                    plane,
                    shift,
                    block,
                    cubes_u32,
                    cube_dim,
                    chunk_digits,
                ),
                Scheme::Split => scatter_split_kernel::launch_unchecked(
                    client.cubecl()?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    n,
                    src_keys.words().as_cubecl()?.arg(),
                    src_payload.as_cubecl()?.arg(),
                    offsets.as_cubecl()?.arg(),
                    dst_keys.words().as_cubecl()?.arg(),
                    dst_payload.as_cubecl()?.arg(),
                    len_u32,
                    pad_u32,
                    num_words_u32,
                    plane,
                    shift,
                    cubes_u32,
                    cube_dim,
                    slots,
                ),
            }
        }
        crate::native_exec::record_cubecl_launch();
    }
    let [even, odd] = out;
    Ok(if (passes - 1) % 2 == 0 { even } else { odd })
}

/// The ranking scheme of `plan` on a device with `shared` bytes of shared memory per cube.
fn scheme(plan: &LaunchPlan, shared: usize) -> Result<Scheme> {
    let units = plan.cube_dim.num_elems() as usize;
    if plan.items_per_unit > 1 {
        // The largest power-of-two chunk of digits whose per-unit counters fit.
        let per_digit = units
            .checked_mul(size_of::<u32>())
            .ok_or(DeviceError::TooLarge)?;
        let fit = shared / per_digit;
        if fit == 0 {
            return Err(DeviceError::TooLarge);
        }
        let chunk_digits = (1usize << fit.ilog2()).min(RADIX);
        Ok(Scheme::Blocks {
            chunk_digits: chunk_digits as u32,
        })
    } else {
        let slots = units
            .checked_mul(plan.vector_size)
            .ok_or(DeviceError::TooLarge)?;
        let bytes = slots
            .checked_add(units)
            .and_then(|w| w.checked_add(RADIX))
            .and_then(|w| w.checked_mul(size_of::<u32>()))
            .ok_or(DeviceError::TooLarge)?;
        if slots > 1 << SLOT_BITS || bytes > shared {
            return Err(DeviceError::TooLarge);
        }
        Ok(Scheme::Split)
    }
}

// Reusable scratch shared across all 4 * num_words digit passes: each pass
// resets its bucket counters before counting and overwrites every entry of
// `order` because the prefix offsets partition `0..len`.
struct NativeScratch {
    grain: usize,
    buckets: Vec<[u32; RADIX]>,
    order: Vec<std::sync::atomic::AtomicU32>,
}

impl NativeScratch {
    fn new(plan: &crate::native_exec::NativePlan, len: usize) -> Result<Self> {
        let grain = plan.job_size(len);
        let blocks = len.div_ceil(grain);
        u32::try_from(blocks.checked_mul(RADIX).ok_or(DeviceError::TooLarge)?)
            .map_err(|_| DeviceError::TooLarge)?;
        Ok(Self {
            grain,
            buckets: vec![[0u32; RADIX]; blocks],
            order: (0..len)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
        })
    }
}

// Stable LSD digit pass. Each block owns a consecutive subrange of
// every digit bucket in original block order. Relaxed stores let us
// scatter a permutation without raw pointers or shared mutable slices.
// The dispatch joins before the permutation is read.
fn native_pass(
    plan: &crate::native_exec::NativePlan,
    scratch: &mut NativeScratch,
    keys: &SortKeys,
    payload: &DeviceBuffer<u32>,
    dest: &mut (SortKeys, DeviceBuffer<u32>),
    pad: usize,
    pass: usize,
) -> Result<()> {
    use crate::native_exec::{Access, borrow};
    use std::sync::atomic::Ordering::Relaxed;
    let len = keys.len();
    let width = plan.vector_size();
    let grain = scratch.grain;
    debug_assert_eq!(scratch.buckets.len(), len.div_ceil(grain));
    debug_assert_eq!(scratch.order.len(), len);
    let [k, p, mut sorted, mut permuted] = borrow([
        Access::read(keys.words())?,
        Access::read(payload)?,
        Access::write(dest.0.words_mut())?,
        Access::write(&mut dest.1)?,
    ])?;
    let words = k.slice::<u32>();
    let plane = (keys.num_words() - 1 - pass / 4) * pad;
    let digit = |v: u32| ((v >> (8 * (pass % 4))) & 255) as usize;
    let block = |i: usize| &words[plane + i * grain..plane + len.min((i + 1) * grain)];
    let buckets = &mut scratch.buckets;
    let order = &scratch.order;
    plan.for_each_grain_mut(buckets, 1, |i, job| {
        job[0].fill(0);
        for group in block(i).chunks(width) {
            for &v in group {
                job[0][digit(v)] += 1;
            }
        }
    });
    let mut start = 0u32;
    for d in 0..RADIX {
        for counts in buckets.iter_mut() {
            let count = counts[d];
            counts[d] = start;
            start += count;
        }
    }
    debug_assert_eq!(start as usize, len);
    plan.for_each_grain_mut(buckets, 1, |i, job| {
        for (j, &v) in block(i).iter().enumerate() {
            let pos = &mut job[0][digit(v)];
            order[*pos as usize].store((i * grain + j) as u32, Relaxed);
            *pos += 1;
        }
    });
    let reorder = |input: &[u32], output: &mut [u32]| {
        plan.for_each_mut(&mut output[..len], |start, chunk| {
            for (item, index) in chunk.iter_mut().zip(&order[start..]) {
                *item = input[index.load(Relaxed) as usize];
            }
        });
    };
    for (src, dst) in words
        .chunks_exact(pad)
        .zip(sorted.slice_mut::<u32>().chunks_exact_mut(pad))
    {
        reorder(src, dst);
    }
    reorder(p.slice(), permuted.slice_mut());
    Ok(())
}

#[test]
fn native_radix_histograms_are_bounded_by_workers() {
    use crate::{Client, VectorSizeOverride, native_exec::NativePlan};
    let client = Client::cpu_with_threads(3).unwrap();
    let mut props = client.properties().clone();
    props.hardware.num_cpu_cores = None;
    let len = 1usize << 24;
    let plan = testing::with_properties(props, || {
        testing::with_vector_size(VectorSizeOverride::Scalar, || {
            NativePlan::elementwise(&client, KernelKind::SortDigits, len, 4, VECTOR_PAD, 2).unwrap()
        })
    });
    assert_eq!(plan.chunk_size(), 1);
    assert!(len.div_ceil(plan.job_size(len)) <= plan.threads());
}

#[test]
fn native_radix_reuses_scratch_and_overwrites_full_order_stably() {
    use crate::{Client, CpuUnits, VectorSizeOverride, native_exec::NativePlan};
    use std::sync::atomic::Ordering::Relaxed;

    let len = 5000usize;
    let num_words = 2usize;
    // Construct keys with duplicate pairs across all byte positions to test stability and coverage.
    let mut host_keys = Vec::with_capacity(len * num_words);
    let mut expected: Vec<([u32; 2], u32)> = Vec::with_capacity(len);
    for i in 0..len {
        let g = (i / 3) as u32;
        let hi = g.wrapping_mul(0x0103_070b) ^ (g << 17);
        let lo = g.wrapping_mul(0x9e37_79b9).rotate_left(g & 31);
        host_keys.extend_from_slice(&[hi, lo]);
        expected.push(([hi, lo], i as u32));
    }
    expected.sort_by_key(|&(k, _)| k);
    let want_keys: Vec<u32> = expected.iter().flat_map(|&(k, _)| k).collect();
    let want_payload: Vec<u32> = expected.iter().map(|&(_, p)| p).collect();
    let host_payload: Vec<u32> = (0..len as u32).collect();

    let client = Client::cpu_with_threads(4).unwrap();
    let pad = pad_len(len).unwrap();
    let plan = testing::with_cpu_units(CpuUnits::All, || {
        testing::with_cpu_block_bytes(4096, || {
            NativePlan::elementwise(&client, KernelKind::SortDigits, len, 4, VECTOR_PAD, 2).unwrap()
        })
    });
    let mut scratch = NativeScratch::new(&plan, len).unwrap();
    let buckets_ptr = scratch.buckets.as_ptr();
    let order_ptr = scratch.order.as_ptr();
    // Poison bucket counts before pass 0; subsequent passes also test resetting dirty
    // post-scatter counters from the previous pass.
    for row in &mut scratch.buckets {
        row.fill(777);
    }

    let keys_in = SortKeys::from_host(&client, &host_keys, num_words).unwrap();
    let payload_in = DeviceBuffer::from_host(&client, &host_payload).unwrap();
    let mut temp = (
        SortKeys::uninit(&client, len, num_words).unwrap(),
        DeviceBuffer::<u32>::uninit(&client, len).unwrap(),
    );
    let mut result = (
        SortKeys::uninit(&client, len, num_words).unwrap(),
        DeviceBuffer::<u32>::uninit(&client, len).unwrap(),
    );
    let mut initial = Some((&keys_in, &payload_in));
    for pass in 0..4 * num_words {
        // Poison `order` before every pass to prove each pass overwrites every slot.
        for slot in &scratch.order {
            slot.store(u32::MAX, Relaxed);
        }
        let (k, p) = initial.take().unwrap_or((&result.0, &result.1));
        native_pass(&plan, &mut scratch, k, p, &mut temp, pad, pass).unwrap();
        assert_eq!(scratch.buckets.as_ptr(), buckets_ptr);
        assert_eq!(scratch.order.as_ptr(), order_ptr);
        let mut covered: Vec<u32> = scratch.order.iter().map(|a| a.load(Relaxed)).collect();
        covered.sort_unstable();
        assert_eq!(
            covered, host_payload,
            "pass {pass} left uncovered order slots"
        );
        std::mem::swap(&mut temp, &mut result);
    }
    assert_eq!(result.0.to_host().unwrap(), want_keys);
    assert_eq!(result.1.to_host().unwrap(), want_payload);

    // Determinism across thread counts, borrowed vs owned, and vector sizes.
    for threads in [1usize, 2, 4] {
        let c = Client::cpu_with_threads(threads).unwrap();
        for width in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
            let (sk, sp) = testing::with_vector_size(width, || {
                let k = SortKeys::from_host(&c, &host_keys, num_words).unwrap();
                let p = DeviceBuffer::from_host(&c, &host_payload).unwrap();
                let (bk, bp) = radix_sort(&k, &p).unwrap();
                let (ok, op) = radix_sort_owned(k, p).unwrap();
                assert_eq!(bk.to_host().unwrap(), ok.to_host().unwrap());
                assert_eq!(bp.to_host().unwrap(), op.to_host().unwrap());
                (bk.to_host().unwrap(), bp.to_host().unwrap())
            });
            assert_eq!(sk, want_keys);
            assert_eq!(sp, want_payload);
        }
    }
}
