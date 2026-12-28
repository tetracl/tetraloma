// Design: section 28 (Transposed dofmap, Writer bits); ADR-0085.
//! Device-side transposed dofmap (`TransposedBlock`) and owned-first writer-bit builder
//! (`build_writers`), shared by discontinuous, continuous and geometry spaces.

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::{
    DeviceBuffer, DeviceStrided, ReduceOp, SortKeys, debug_assert_bindings, exclusive_scan,
    histogram, radix_sort, segmented_reduce,
};
use tetraloma_topology::{GridError, Result};

use crate::native::{self, dofs::Numbering};
use crate::util::{check_strided, fit_u32, scalar_plan};

/// Mask extracting the local DOF slot index `k` from a packed `TransposedBlock::slots` word.
pub(crate) const SLOT_INDEX_MASK: u32 = 0x7FFF_FFFF;

/// Bit position of the folded sign bit inside a packed `TransposedBlock::slots` word.
pub(crate) const SIGN_BIT_SHIFT: u32 = 31;

/// Per-cell-block transposed dofmap in CSR layout, built on the device via stable radix sort.
///
/// For local DOF `d in 0..num_local_dofs`, entries `offsets[d]..offsets[d + 1]` list every
/// `(cell, slot)` touching `d` in strictly ascending `(cell, slot)` order. Each entry of `slots`
/// packs `k | (sign_bit << 31)`.
pub(crate) struct TransposedBlock {
    pub(crate) offsets: DeviceBuffer<u32>,
    pub(crate) cells: DeviceBuffer<u32>,
    pub(crate) slots: DeviceBuffer<u32>,
}

/// Per-block inputs for [`build_writers`].
#[derive(Clone, Copy)]
pub(crate) struct WriterBlockInput<'a> {
    pub(crate) dofs: &'a DeviceStrided<u32>,
    pub(crate) transposed: &'a TransposedBlock,
    pub(crate) num_cells: usize,
    pub(crate) num_owned_cells: usize,
    pub(crate) dim: usize,
}

/// Emits `(dof, entry_idx)` pairs into 1-word `SortKeys` plane 0 and ascending payload
/// `entry_idx = c * dim + k` so stable radix sort preserves ascending `(c, k)` order per DOF.
#[cube(launch_unchecked)]
fn pack_dof_entries_kernel(
    dofs: &[u32],
    keys_out: &mut [u32],
    payload_out: &mut [u32],
    num_entries: u32,
    dim: u32,
    dofs_stride: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let i = first + j;
        if i < num_entries as usize {
            let idx = i as u32;
            let c = idx / dim;
            let k = idx % dim;
            keys_out[i] = dofs[c as usize * dofs_stride as usize + k as usize];
            payload_out[i] = idx;
        }
    }
}

/// Copies the first `len` words of `src` (such as a padded 1-word `SortKeys` plane) into `dst`.
#[cube(launch_unchecked)]
fn copy_prefix_kernel(src: &[u32], dst: &mut [u32], len: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let i = first + j;
        if i < len as usize {
            dst[i] = src[i];
        }
    }
}

/// Unpacks sorted `entry_idx = c * dim + k` payloads into `cells_out` and `slots_out`, packing
/// `k | (sign_bit << 31)` when `has_signs` is true.
#[cube(launch_unchecked)]
fn unpack_transposed_kernel(
    sorted_entries: &[u32],
    signs: &[u32],
    cells_out: &mut [u32],
    slots_out: &mut [u32],
    num_entries: u32,
    dim: u32,
    signs_stride: u32,
    items_per_unit: u32,
    #[comptime] has_signs: bool,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let i = first + j;
        if i < num_entries as usize {
            let entry = sorted_entries[i];
            let c = entry / dim;
            let k = entry % dim;
            cells_out[i] = c;
            if has_signs {
                let word = signs[c as usize * signs_stride as usize + (k >> 5u32) as usize];
                let sign_bit = (word >> (k & 31u32)) & 1u32;
                slots_out[i] = k | (sign_bit << SIGN_BIT_SHIFT);
            } else {
                slots_out[i] = k;
            }
        }
    }
}

/// Computes unique owned-first writer ranks for every occurrence in a block's transposed dofmap.
#[cube(launch_unchecked)]
fn writer_ranks_kernel(
    cells: &[u32],
    slots: &[u32],
    ranks_out: &mut [u32],
    num_entries: u32,
    dim: u32,
    num_owned_cells: u32,
    owned_base: u32,
    ghost_base: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let i = first + j;
        if i < num_entries as usize {
            let c = cells[i];
            let k = slots[i] & SLOT_INDEX_MASK;
            if c < num_owned_cells {
                ranks_out[i] = owned_base + c * dim + k;
            } else {
                ranks_out[i] = ghost_base + (c - num_owned_cells) * dim + k;
            }
        }
    }
}

/// Element-wise in-place minimum `acc[i] = min(acc[i], rhs[i])`.
#[cube(launch_unchecked)]
fn min_inplace_kernel(acc: &mut [u32], rhs: &[u32], len: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let i = first + j;
        if i < len as usize {
            acc[i] = min(acc[i], rhs[i]);
        }
    }
}

/// Zero-atomic per-`(cell, word)` writer bitset kernel: sets bit `k % 32` of word
/// `c * w_stride + k / 32` iff `dof < num_owned_dofs` and `min_writer_rank[dof]` equals the
/// slot's owned-first writer rank; unused high bits (`k >= dim`) stay `0`.
#[cube(launch_unchecked)]
fn fill_writers_bitset_kernel(
    dofs: &[u32],
    min_writer_rank: &[u32],
    writers: &mut [u32],
    total_words: u32,
    w_stride: u32,
    dofs_stride: u32,
    dim: u32,
    num_owned_cells: u32,
    num_owned_dofs: u32,
    owned_base: u32,
    ghost_base: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let i = first + j;
        if i < total_words as usize {
            let idx = i as u32;
            let c = idx / w_stride;
            let w = idx % w_stride;
            let k_start = w * 32u32;
            let k_end = min(k_start + 32u32, dim);
            let cell_base = if c < num_owned_cells {
                owned_base + c * dim
            } else {
                ghost_base + (c - num_owned_cells) * dim
            };
            let dof_row = c as usize * dofs_stride as usize;
            let mut mask = 0u32;
            for k in k_start..k_end {
                let dof = dofs[dof_row + k as usize];
                if dof < num_owned_dofs && min_writer_rank[dof as usize] == cell_base + k {
                    mask |= 1u32 << (k - k_start);
                }
            }
            writers[i] = mask;
        }
    }
}

/// Builds the CSR [`TransposedBlock`] for one cell block on the device via stable radix sort.
pub(crate) fn build_transposed_block(
    client: &Client,
    dofs: &DeviceStrided<u32>,
    signs: Option<&DeviceStrided<u32>>,
    num_cells: usize,
    dim: usize,
    num_local_dofs: usize,
) -> Result<TransposedBlock> {
    let num_bins = fit_u32(num_local_dofs)?;
    let offsets_len = num_local_dofs.checked_add(1).ok_or(GridError::TooLarge)?;
    if dim > (1_usize << SIGN_BIT_SHIFT) {
        return Err(GridError::TooLarge);
    }
    check_strided(dofs, num_cells, dim, "invalid dofmap stride or length")?;
    client.check_buffer(&dofs.data)?;
    let words_per_cell = dim.div_ceil(32);
    if let Some(s) = signs {
        check_strided(
            s,
            num_cells,
            words_per_cell,
            "invalid signs stride or length",
        )?;
        client.check_buffer(&s.data)?;
    }

    let num_entries = num_cells.checked_mul(dim).ok_or(GridError::TooLarge)?;
    if num_entries == 0 {
        return Ok(TransposedBlock {
            offsets: DeviceBuffer::zeros(client, offsets_len)?,
            cells: DeviceBuffer::uninit(client, 0)?,
            slots: DeviceBuffer::uninit(client, 0)?,
        });
    }
    if num_local_dofs == 0 {
        return Err(GridError::SpaceMismatch(
            "non-empty dofmap with zero local DOFs",
        ));
    }

    let num_entries_u32 = fit_u32(num_entries)?;
    let dim_u32 = fit_u32(dim)?;
    let mut keys = SortKeys::uninit(client, num_entries, 1)?;
    let payload = DeviceBuffer::<u32>::uninit(client, num_entries)?;
    if client.is_native_cpu() {
        native::dofs::pack_dof_entries(client, dofs, keys.words_mut(), &payload, num_entries, dim)?;
    } else {
        let pack_plan = scalar_plan(client, num_entries, size_of::<u32>())?;
        debug_assert_bindings(client, 3);
        // SAFETY: `dofs.data` has at least `num_cells * dofs_stride` elements, `keys.words_mut()`
        // has `pad_len(num_entries) >= num_entries` elements, and `payload` has `num_entries`
        // elements. The kernel accesses `i < num_entries`, `c < num_cells`, and `k < dim <= dofs_stride`.
        unsafe {
            pack_dof_entries_kernel::launch_unchecked(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                pack_plan.cube_count,
                pack_plan.cube_dim,
                dofs.data.as_cubecl()?.arg(),
                keys.words_mut().as_cubecl()?.arg(),
                payload.as_cubecl()?.arg(),
                num_entries_u32,
                dim_u32,
                dofs.stride,
                pack_plan.items_per_unit,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }

    let (_sorted_keys, sorted_entries) = radix_sort(&keys, &payload)?;

    let counts = if dofs.stride as usize == dim && dofs.data.len() == num_entries {
        histogram(&dofs.data, num_bins)?
    } else {
        let compact = DeviceBuffer::<u32>::uninit(client, num_entries)?;
        if client.is_native_cpu() {
            native::dofs::copy_prefix(client, keys.words(), &compact, num_entries)?;
        } else {
            let copy_plan = scalar_plan(client, num_entries, size_of::<u32>())?;
            debug_assert_bindings(client, 2);
            // SAFETY: `keys.words()` has at least `num_entries` elements and `compact` has
            // `num_entries` elements; the kernel copies `i < num_entries`.
            unsafe {
                copy_prefix_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    copy_plan.cube_count,
                    copy_plan.cube_dim,
                    keys.words().as_cubecl()?.arg(),
                    compact.as_cubecl()?.arg(),
                    num_entries_u32,
                    copy_plan.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
        histogram(&compact, num_bins)?
    };
    let offsets = exclusive_scan(&counts)?;

    let cells = DeviceBuffer::<u32>::uninit(client, num_entries)?;
    let slots = DeviceBuffer::<u32>::uninit(client, num_entries)?;
    if client.is_native_cpu() {
        native::dofs::unpack_transposed(
            client,
            &sorted_entries,
            signs,
            &cells,
            &slots,
            num_entries,
            dim,
        )?;
        return Ok(TransposedBlock {
            offsets,
            cells,
            slots,
        });
    }
    let dummy_signs;
    let (signs_buf, signs_stride, has_signs) = match signs {
        Some(s) => (&s.data, s.stride, true),
        None => {
            dummy_signs = DeviceBuffer::<u32>::uninit(client, 1)?;
            (&dummy_signs, 0u32, false)
        }
    };
    let unpack_plan = scalar_plan(client, num_entries, size_of::<u32>())?;
    debug_assert_bindings(client, 4);
    // SAFETY: `sorted_entries`, `cells` and `slots` each hold `num_entries` u32s. Every payload
    // `entry < num_entries`, so `c = entry / dim < num_cells` and `k = entry % dim < dim`. When
    // `has_signs` is true, `signs_buf` holds at least `num_cells * signs_stride` u32s with
    // `k / 32 < signs_stride`; when false, `signs_buf` is never read.
    unsafe {
        unpack_transposed_kernel::launch_unchecked(
            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
            unpack_plan.cube_count,
            unpack_plan.cube_dim,
            sorted_entries.as_cubecl()?.arg(),
            signs_buf.as_cubecl()?.arg(),
            cells.as_cubecl()?.arg(),
            slots.as_cubecl()?.arg(),
            num_entries_u32,
            dim_u32,
            signs_stride,
            unpack_plan.items_per_unit,
            has_signs,
        );
        tetraloma_device::native_exec::record_cubecl_launch();
    }

    Ok(TransposedBlock {
        offsets,
        cells,
        slots,
    })
}

/// Builds zero-atomic owned-first writer bitsets for every cell block.
///
/// Every owned DOF (`0..num_owned_dofs`) is flagged in exactly one slot across all blocks: the
/// minimal `(is_ghost, block_idx, local_cell_idx, slot)` touching it. Ghost DOFs
/// (`num_owned_dofs..num_local_dofs`) and unused high bits (`k >= dim`) are `0`.
pub(crate) fn build_writers(
    client: &Client,
    blocks: &[WriterBlockInput<'_>],
    num_local_dofs: usize,
    num_owned_dofs: usize,
) -> Result<Vec<DeviceStrided<u32>>> {
    if num_owned_dofs > num_local_dofs {
        return Err(GridError::SpaceMismatch(
            "num_owned_dofs exceeds num_local_dofs",
        ));
    }
    let num_local_dofs_u32 = fit_u32(num_local_dofs)?;
    let num_owned_dofs_u32 = fit_u32(num_owned_dofs)?;

    let mut owned_offsets = Vec::with_capacity(blocks.len());
    let mut ghost_offsets = Vec::with_capacity(blocks.len());
    let mut total_owned_entries = 0_usize;
    let mut total_ghost_entries = 0_usize;

    for b in blocks {
        if b.num_owned_cells > b.num_cells {
            return Err(GridError::SpaceMismatch(
                "num_owned_cells exceeds num_cells",
            ));
        }
        check_strided(
            b.dofs,
            b.num_cells,
            b.dim,
            "invalid dofmap stride or length",
        )?;
        let num_entries = b.num_cells.checked_mul(b.dim).ok_or(GridError::TooLarge)?;
        if num_entries > 0 && num_local_dofs == 0 {
            return Err(GridError::SpaceMismatch(
                "non-empty dofmap with zero local DOFs",
            ));
        }
        if b.transposed.cells.len() != num_entries
            || b.transposed.slots.len() != num_entries
            || b.transposed.offsets.len()
                != num_local_dofs.checked_add(1).ok_or(GridError::TooLarge)?
        {
            return Err(GridError::SpaceMismatch("transposed block shape mismatch"));
        }
        client.check_buffer(&b.dofs.data)?;
        client.check_buffer(&b.transposed.offsets)?;
        client.check_buffer(&b.transposed.cells)?;
        client.check_buffer(&b.transposed.slots)?;
        owned_offsets.push(total_owned_entries);
        let owned_entries = b
            .num_owned_cells
            .checked_mul(b.dim)
            .ok_or(GridError::TooLarge)?;
        total_owned_entries = total_owned_entries
            .checked_add(owned_entries)
            .ok_or(GridError::TooLarge)?;

        ghost_offsets.push(total_ghost_entries);
        let ghost_entries = (b.num_cells - b.num_owned_cells)
            .checked_mul(b.dim)
            .ok_or(GridError::TooLarge)?;
        total_ghost_entries = total_ghost_entries
            .checked_add(ghost_entries)
            .ok_or(GridError::TooLarge)?;
    }

    // Reserve `u32::MAX` as the `ReduceOp::Min` identity sentinel for untouched DOFs.
    let total_entries = total_owned_entries
        .checked_add(total_ghost_entries)
        .ok_or(GridError::TooLarge)?;
    if total_entries >= u32::MAX as usize {
        return Err(GridError::TooLarge);
    }

    let mut min_writer_rank: Option<DeviceBuffer<u32>> = None;
    for (idx, b) in blocks.iter().enumerate() {
        let num_entries = b.num_cells * b.dim;
        if num_entries == 0 {
            continue;
        }
        let owned_base = fit_u32(owned_offsets[idx])?;
        let ghost_base = fit_u32(total_owned_entries + ghost_offsets[idx])?;
        let ranks = DeviceBuffer::<u32>::uninit(client, num_entries)?;
        if client.is_native_cpu() {
            let cells = Numbering {
                num_owned: fit_u32(b.num_owned_cells)?,
                owned_base,
                ghost_base,
            };
            native::dofs::writer_ranks(client, b.transposed, &ranks, num_entries, b.dim, cells)?;
        } else {
            let rank_plan = scalar_plan(client, num_entries, size_of::<u32>())?;
            debug_assert_bindings(client, 3);
            // SAFETY: `b.transposed.cells`, `b.transposed.slots` and `ranks` all hold `num_entries`
            // u32s; the kernel accesses `i < num_entries`, and all writer ranks stay below `u32::MAX`.
            unsafe {
                writer_ranks_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    rank_plan.cube_count,
                    rank_plan.cube_dim,
                    b.transposed.cells.as_cubecl()?.arg(),
                    b.transposed.slots.as_cubecl()?.arg(),
                    ranks.as_cubecl()?.arg(),
                    fit_u32(num_entries)?,
                    fit_u32(b.dim)?,
                    fit_u32(b.num_owned_cells)?,
                    owned_base,
                    ghost_base,
                    rank_plan.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }

        let block_min = segmented_reduce(&ranks, &b.transposed.offsets, ReduceOp::Min)?;
        match &mut min_writer_rank {
            None => min_writer_rank = Some(block_min),
            Some(acc) => {
                if client.is_native_cpu() {
                    native::dofs::min_inplace(client, acc, &block_min, num_local_dofs)?;
                } else {
                    let min_plan = scalar_plan(client, num_local_dofs, size_of::<u32>())?;
                    debug_assert_bindings(client, 2);
                    // SAFETY: `acc` and `block_min` both hold `num_local_dofs` u32s; the kernel
                    // accesses `i < num_local_dofs`.
                    unsafe {
                        min_inplace_kernel::launch_unchecked(
                            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                            min_plan.cube_count,
                            min_plan.cube_dim,
                            acc.as_cubecl()?.arg(),
                            block_min.as_cubecl()?.arg(),
                            num_local_dofs_u32,
                            min_plan.items_per_unit,
                        );
                        tetraloma_device::native_exec::record_cubecl_launch();
                    }
                }
            }
        }
    }

    let mut writers_out = Vec::with_capacity(blocks.len());
    for (idx, b) in blocks.iter().enumerate() {
        let words_per_cell = b.dim.div_ceil(32);
        let w_stride = fit_u32(words_per_cell)?;
        let total_words = b
            .num_cells
            .checked_mul(words_per_cell)
            .ok_or(GridError::TooLarge)?;
        let out = DeviceBuffer::<u32>::uninit(client, total_words)?;
        if total_words > 0 {
            let min_ranks = min_writer_rank
                .as_ref()
                .expect("non-empty block implies min_writer_rank was computed");
            let owned_base = fit_u32(owned_offsets[idx])?;
            let ghost_base = fit_u32(total_owned_entries + ghost_offsets[idx])?;
            if client.is_native_cpu() {
                let cells = Numbering {
                    num_owned: fit_u32(b.num_owned_cells)?,
                    owned_base,
                    ghost_base,
                };
                native::dofs::fill_writers(
                    client,
                    b.dofs,
                    min_ranks,
                    &out,
                    total_words,
                    b.dim,
                    num_owned_dofs_u32,
                    cells,
                )?;
            } else {
                let plan = scalar_plan(client, total_words, size_of::<u32>())?;
                debug_assert_bindings(client, 3);
                // SAFETY: `out` holds `total_words = num_cells * w_stride` u32s, `b.dofs.data` holds
                // at least `num_cells * dofs_stride` u32s with `dim <= dofs_stride`, and `min_ranks`
                // holds `num_local_dofs >= num_owned_dofs` u32s so `dof < num_owned_dofs` is in bounds.
                unsafe {
                    fill_writers_bitset_kernel::launch_unchecked(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        b.dofs.data.as_cubecl()?.arg(),
                        min_ranks.as_cubecl()?.arg(),
                        out.as_cubecl()?.arg(),
                        fit_u32(total_words)?,
                        w_stride,
                        b.dofs.stride,
                        fit_u32(b.dim)?,
                        fit_u32(b.num_owned_cells)?,
                        num_owned_dofs_u32,
                        owned_base,
                        ghost_base,
                        plan.items_per_unit,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
        }
        writers_out.push(DeviceStrided {
            data: out,
            stride: w_stride,
        });
    }

    Ok(writers_out)
}

#[cfg(test)]
mod tests {
    use tetraloma::{D3, Mesh, Real};
    use tetraloma_device::Client;
    use tetraloma_device::{DeviceBuffer, DeviceStrided};
    use tetraloma_element::{Family, Variant};
    use tetraloma_geometry::DeviceGrid;
    use tetraloma_refcell::NodeFamily;
    use tetraloma_testing::{mixed_box, supports, test_client};
    use tetraloma_topology::GridError;

    use super::{
        SIGN_BIT_SHIFT, SLOT_INDEX_MASK, TransposedBlock, WriterBlockInput, build_transposed_block,
        build_writers,
    };
    use crate::{Continuity, ElementFamily, FunctionSpace};

    #[test]
    fn empty_transpose_checks_dofs_and_signs_before_filling_offsets() {
        use tetraloma_device::testing::{foreign_client, record_backend_launches};

        let client = Client::cpu_with_threads(1).unwrap();
        let empty = |c| DeviceStrided {
            data: DeviceBuffer::uninit(c, 0).unwrap(),
            stride: 1,
        };
        let local = empty(&client);
        let mixed = empty(&foreign_client());
        for (dofs, signs) in [(&mixed, None), (&local, Some(&mixed))] {
            let (result, counts) =
                record_backend_launches(|| build_transposed_block(&client, dofs, signs, 0, 1, 0));
            assert!(matches!(result, Err(GridError::BackendMismatch)));
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }
    }

    #[test]
    fn writers_check_every_buffer_even_on_empty_blocks() {
        use tetraloma_device::testing::{foreign_client, record_backend_launches};

        let client = Client::cpu_with_threads(1).unwrap();
        let other = foreign_client();
        for mixed in 0..4 {
            let buffer = |i, len| {
                let source = if i == mixed { &other } else { &client };
                DeviceBuffer::uninit(source, len).unwrap()
            };
            let dofs = DeviceStrided {
                data: buffer(0, 0),
                stride: 1,
            };
            let transposed = TransposedBlock {
                offsets: buffer(1, 1),
                cells: buffer(2, 0),
                slots: buffer(3, 0),
            };
            let input = WriterBlockInput {
                dofs: &dofs,
                transposed: &transposed,
                num_cells: 0,
                num_owned_cells: 0,
                dim: 1,
            };
            let (result, counts) =
                record_backend_launches(|| build_writers(&client, &[input], 0, 0));
            assert!(
                matches!(result, Err(GridError::BackendMismatch)),
                "input {mixed}"
            );
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }
    }

    fn assert_csr_matches(
        tb: &TransposedBlock,
        dofs: &[u32],
        dofs_stride: usize,
        signs: Option<(&[u32], usize)>,
        num_cells: usize,
        dim: usize,
        num_local_dofs: usize,
    ) {
        let offsets = tb.offsets.to_host().unwrap();
        let cells = tb.cells.to_host().unwrap();
        let slots = tb.slots.to_host().unwrap();
        assert_eq!(offsets.len(), num_local_dofs + 1);
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[num_local_dofs] as usize, num_cells * dim);
        assert_eq!(cells.len(), num_cells * dim);
        assert_eq!(slots.len(), num_cells * dim);

        let mut want: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_local_dofs];
        for c in 0..num_cells {
            for k in 0..dim {
                let dof = dofs[c * dofs_stride + k] as usize;
                let neg = signs.is_some_and(|(s, ss)| ((s[c * ss + k / 32] >> (k % 32)) & 1) != 0);
                let packed = (k as u32) | (u32::from(neg) << SIGN_BIT_SHIFT);
                want[dof].push((c as u32, packed));
            }
        }
        for (dof, expected) in want.iter().enumerate() {
            let (lo, hi) = (offsets[dof] as usize, offsets[dof + 1] as usize);
            let got: Vec<(u32, u32)> = (lo..hi).map(|i| (cells[i], slots[i])).collect();
            assert_eq!(got, *expected, "CSR mismatch for dof {dof}");
            // Verify strictly ascending (cell, slot_index) order within each DOF segment.
            for w in got.windows(2) {
                let a = (w[0].0, w[0].1 & SLOT_INDEX_MASK);
                let b = (w[1].0, w[1].1 & SLOT_INDEX_MASK);
                assert!(
                    a < b,
                    "non-ascending CSR order for dof {dof}: {a:?} >= {b:?}"
                );
            }
        }
    }

    #[test]
    fn transposed_block_recovers_exact_csr_ascending_order_signs_and_empty() {
        let client = test_client();

        // 1. Multi-cell dofmap with shared DOFs, repeated DOF within one cell, untouched DOF (1),
        //    and multi-word signs (dim = 35 -> 2 words per cell).
        let (num_cells, dim, num_local_dofs) = (3, 35, 12);
        let mut host_dofs = vec![0u32; num_cells * dim];
        for c in 0..num_cells {
            for k in 0..dim {
                let d = ((c * 7 + k * 3) % (num_local_dofs - 1)) as u32;
                host_dofs[c * dim + k] = if d >= 1 { d + 1 } else { 0 }; // leave dof 1 untouched
            }
        }
        let s_stride = dim.div_ceil(32);
        let host_signs = vec![
            0xA5A5_0001u32,
            0b101u32, // cell 0: word 0 has bit 0 + upper pattern, word 1 has bits 32, 34
            0x8000_0002u32,
            0b010u32, // cell 1: bits 1, 31, 33 set
            0x0000_0000u32,
            0b111u32, // cell 2: bits 32, 33, 34 set
        ];
        let dofs = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &host_dofs).unwrap(),
            stride: dim as u32,
        };
        let signs = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &host_signs).unwrap(),
            stride: s_stride as u32,
        };
        let tb1 =
            build_transposed_block(&client, &dofs, Some(&signs), num_cells, dim, num_local_dofs)
                .unwrap();
        let tb2 =
            build_transposed_block(&client, &dofs, Some(&signs), num_cells, dim, num_local_dofs)
                .unwrap();
        assert_csr_matches(
            &tb1,
            &host_dofs,
            dim,
            Some((&host_signs, s_stride)),
            num_cells,
            dim,
            num_local_dofs,
        );
        // Bitwise determinism across runs.
        assert_eq!(
            tb1.offsets.to_host().unwrap(),
            tb2.offsets.to_host().unwrap()
        );
        assert_eq!(tb1.cells.to_host().unwrap(), tb2.cells.to_host().unwrap());
        assert_eq!(tb1.slots.to_host().unwrap(), tb2.slots.to_host().unwrap());

        // 2. Padded stride (`stride > dim`) exercises the compact-copy histogram fallback.
        let padded_dofs = vec![3u32, 0, 99, 2, 3, 88]; // 2 cells, dim = 2, stride = 3
        let padded = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &padded_dofs).unwrap(),
            stride: 3,
        };
        let tb_pad = build_transposed_block(&client, &padded, None, 2, 2, 4).unwrap();
        assert_csr_matches(&tb_pad, &padded_dofs, 3, None, 2, 2, 4);

        // 3. Empty blocks: non-zero DOFs with 0 cells, and 0 DOFs with 0 cells.
        let empty = DeviceStrided {
            data: DeviceBuffer::<u32>::uninit(&client, 0).unwrap(),
            stride: 4,
        };
        let tb_empty = build_transposed_block(&client, &empty, None, 0, 4, 5).unwrap();
        assert_eq!(tb_empty.offsets.to_host().unwrap(), vec![0; 6]);
        assert_eq!((tb_empty.cells.len(), tb_empty.slots.len()), (0, 0));

        let tb_zero = build_transposed_block(&client, &empty, None, 0, 4, 0).unwrap();
        assert_eq!(tb_zero.offsets.to_host().unwrap(), vec![0]);
        assert_eq!((tb_zero.cells.len(), tb_zero.slots.len()), (0, 0));

        // 4. Validation error branches for `build_transposed_block`.
        assert!(matches!(
            build_transposed_block(&client, &dofs, None, num_cells, dim + 1, num_local_dofs),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_transposed_block(&client, &dofs, None, num_cells + 1, dim, num_local_dofs),
            Err(GridError::SpaceMismatch(_))
        ));
        let short_signs = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &[0u32; 2]).unwrap(),
            stride: 1,
        };
        assert!(matches!(
            build_transposed_block(
                &client,
                &dofs,
                Some(&short_signs),
                num_cells,
                dim,
                num_local_dofs
            ),
            Err(GridError::SpaceMismatch(_))
        ));
        let short_signs_len = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &[0u32; 2]).unwrap(),
            stride: s_stride as u32,
        };
        assert!(matches!(
            build_transposed_block(
                &client,
                &dofs,
                Some(&short_signs_len),
                num_cells,
                dim,
                num_local_dofs
            ),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_transposed_block(&client, &dofs, None, num_cells, dim, 0),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_transposed_block(&client, &empty, None, 0, (1_usize << SIGN_BIT_SHIFT) + 1, 1),
            Err(GridError::TooLarge)
        ));
    }

    #[test]
    fn build_writers_owned_first_across_blocks_multiword_and_empty_blocks() {
        let client = test_client();
        let (num_owned_dofs, num_local_dofs) = (4, 6);

        // Block 0: cell 0 owned ([1, 2, 4]), cell 1 ghost ([0, 1, 5]) — ghost touches owned dof 0!
        let b0_host = vec![1u32, 2, 4, 0, 1, 5];
        let b0_dofs = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &b0_host).unwrap(),
            stride: 3,
        };
        let b0_tb = build_transposed_block(&client, &b0_dofs, None, 2, 3, num_local_dofs).unwrap();

        // Block 1: empty block sandwiched between non-empty blocks.
        let b1_dofs = DeviceStrided {
            data: DeviceBuffer::<u32>::uninit(&client, 0).unwrap(),
            stride: 4,
        };
        let b1_tb = build_transposed_block(&client, &b1_dofs, None, 0, 4, num_local_dofs).unwrap();

        // Block 2: 1 owned cell with dim = 35 (2 writer words) touching owned dof 0 at slot 33
        // (word 1, bit 1) and owned dof 3 at slot 34 (word 1, bit 2), plus shared dof 1 and ghosts.
        let mut b2_host = vec![4u32; 35];
        b2_host[0] = 1; // already owned by Block 0 cell 0 slot 0 (Block 0 must win)
        b2_host[33] = 0; // Block 2 owned cell must beat Block 0 ghost cell for owned dof 0!
        b2_host[34] = 3; // only touched here
        let b2_dofs = DeviceStrided {
            data: DeviceBuffer::from_host(&client, &b2_host).unwrap(),
            stride: 35,
        };
        let b2_tb = build_transposed_block(&client, &b2_dofs, None, 1, 35, num_local_dofs).unwrap();

        let inputs = [
            WriterBlockInput {
                dofs: &b0_dofs,
                transposed: &b0_tb,
                num_cells: 2,
                num_owned_cells: 1,
                dim: 3,
            },
            WriterBlockInput {
                dofs: &b1_dofs,
                transposed: &b1_tb,
                num_cells: 0,
                num_owned_cells: 0,
                dim: 4,
            },
            WriterBlockInput {
                dofs: &b2_dofs,
                transposed: &b2_tb,
                num_cells: 1,
                num_owned_cells: 1,
                dim: 35,
            },
        ];
        let writers = build_writers(&client, &inputs, num_local_dofs, num_owned_dofs).unwrap();
        assert_eq!(writers.len(), 3);
        // Block 0: owned cell 0 writes dofs 1 (bit 0) and 2 (bit 1), not ghost dof 4 (bit 2);
        // ghost cell 1 writes nothing (0) because owned dof 0 went to Block 2 and dof 1 to cell 0.
        assert_eq!(writers[0].stride, 1);
        assert_eq!(writers[0].data.to_host().unwrap(), vec![0b011, 0]);
        // Block 1: empty.
        assert_eq!((writers[1].stride, writers[1].data.len()), (1, 0));
        // Block 2: word 0 is 0 (slot 0 lost to Block 0, slots 1..32 are ghost dof 4);
        // word 1 has bits 1 (slot 33 -> dof 0) and 2 (slot 34 -> dof 3) set, high bits 3..32 zero.
        assert_eq!(writers[2].stride, 2);
        assert_eq!(
            writers[2].data.to_host().unwrap(),
            vec![0, (1 << 1) | (1 << 2)]
        );

        // Validation error branches for `build_writers`.
        assert!(matches!(
            build_writers(&client, &inputs, num_local_dofs, num_local_dofs + 1),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_writers(
                &client,
                &[WriterBlockInput {
                    num_owned_cells: 3,
                    ..inputs[0]
                }],
                num_local_dofs,
                num_owned_dofs
            ),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_writers(
                &client,
                &[WriterBlockInput {
                    dim: 4,
                    ..inputs[0]
                }],
                num_local_dofs,
                num_owned_dofs
            ),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_writers(
                &client,
                &[WriterBlockInput {
                    num_cells: 3,
                    ..inputs[0]
                }],
                num_local_dofs,
                num_owned_dofs
            ),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_writers(&client, &[inputs[0]], num_local_dofs + 1, num_owned_dofs),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            build_writers(&client, &[inputs[0]], 0, 0),
            Err(GridError::SpaceMismatch(_))
        ));
    }

    fn check_space_transposed<F: Real>(client: &Client) {
        let mesh: Mesh<F, D3, D3> = mixed_box(2, 2).build(client).unwrap();
        let dg = FunctionSpace::new(
            &mesh,
            ElementFamily {
                family: Family::Lagrange,
                degree: 2,
                variant: Variant::Nodal(NodeFamily::Equispaced),
                map: None,
            },
            Continuity::Discontinuous,
            &[],
        )
        .unwrap();
        let geom = FunctionSpace::geometry(&mesh).unwrap();
        for sp in [&dg, &geom] {
            let n_dofs = sp.index_map().num_local();
            for (b, cb) in mesh.cell_blocks().iter().enumerate() {
                let dm = sp.dofmap(b);
                let host_dofs = dm.dofs.data.to_host().unwrap();
                assert_csr_matches(
                    sp.transposed(b),
                    &host_dofs,
                    dm.dofs.stride as usize,
                    None,
                    cb.index_map.num_local(),
                    dm.element.dim(),
                    n_dofs,
                );
            }
        }
    }

    #[test]
    fn function_space_transposed_matches_dofmaps_on_dg_and_geometry() {
        let client = test_client();
        check_space_transposed::<f32>(&client);
        if supports::<f64>(&client) {
            check_space_transposed::<f64>(&client);
        }
    }

    /// M14 gate G4: total rank dofmap entries `Σ num_cells * dim >= u32::MAX` returns `TooLarge`.
    #[test]
    fn build_writers_rejects_total_entries_at_u32_max() {
        if usize::BITS <= u32::BITS {
            return;
        }
        let client = test_client();
        let make = |num_cells: usize, dim: usize| {
            let n = num_cells * dim;
            let dofs = DeviceStrided {
                data: DeviceBuffer::<u32>::uninit(&client, n).unwrap(),
                stride: dim as u32,
            };
            let tb = TransposedBlock {
                offsets: DeviceBuffer::<u32>::zeros(&client, 2).unwrap(),
                cells: DeviceBuffer::<u32>::uninit(&client, n).unwrap(),
                slots: DeviceBuffer::<u32>::uninit(&client, n).unwrap(),
            };
            (dofs, tb)
        };
        let (d_full, tb_full) = make(1024, 1024); // 2^20 entries
        let (d_rem, tb_rem) = make((1 << 20) - 1, 1);
        let full = WriterBlockInput {
            dofs: &d_full,
            transposed: &tb_full,
            num_cells: 1024,
            num_owned_cells: 1024,
            dim: 1024,
        };
        let rem = WriterBlockInput {
            dofs: &d_rem,
            transposed: &tb_rem,
            num_cells: (1 << 20) - 1,
            num_owned_cells: (1 << 20) - 1,
            dim: 1,
        };
        // Exact boundary `u32::MAX` (reserved as ReduceOp::Min sentinel) and `u32::MAX + 1`.
        let mut at_max = vec![full; 4095];
        at_max.push(rem);
        assert_eq!(
            at_max.iter().map(|b| b.num_cells * b.dim).sum::<usize>(),
            u32::MAX as usize
        );
        assert!(matches!(
            build_writers(&client, &at_max, 1, 1),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            build_writers(&client, &vec![full; 4096], 1, 1),
            Err(GridError::TooLarge)
        ));
    }
}
