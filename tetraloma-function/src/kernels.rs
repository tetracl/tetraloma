// Design: section 29, Listing F2; ADR-0071, ADR-0085.
//! Internal L-vector ↔ E-vector gather (`FunctionGather`) and accumulation (`FunctionAccumulate`)
//! device kernels, generic over the CubeCL vector size `N: Size`.

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::{
    DeviceBuffer, KernelKind, LaunchPlan, Real, VECTOR_PAD, debug_assert_bindings,
};
use tetraloma_geometry::{DeviceGrid, QuadChunk, alloc_chunks, chunk_cells, policy::Strategy};
use tetraloma_topology::{GridError, Result};

use crate::FunctionSpace;
use crate::native;
use crate::policy::{DIRECT_MAX_DEGREE, FunctionStrategyFamily, choose, record_launch};
use crate::transpose::{SIGN_BIT_SHIFT, SLOT_INDEX_MASK};
use crate::util::{check_parts, check_strided, fit_u32};

/// Chunked E-vector of a function space: one `Vec<QuadChunk<F>>` per cell block, with chunk layout
/// `[k][component][part][cell]` (cells fastest, padded to multiples of `VECTOR_PAD`, copying the
/// block's last cell into padding lanes).
#[allow(dead_code)] // used by evaluation and basis integration in M15
pub(crate) struct FunctionEVector<F: Real> {
    pub(crate) blocks: Vec<Vec<QuadChunk<F>>>,
}

/// One E-vector chunk gathered from the L-vector `[dof][component][part]` into
/// `[k][component][part][cell]` (cells fastest, `width = block_size * parts`), applying folded
/// `signs` bits without branching on lane values. Padding lanes copy the block's last cell.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_gather_kernel<F: Float, N: Size>(
    l_vec: &[F],
    dofs: &[u32],
    signs: &[u32],
    out: &mut [Vector<F, N>],
    first_cell: u32,
    num_cells: u32,
    last_dof: u32,
    dofs_stride: u32,
    signs_stride: u32,
    dim: u32,
    width: u32,
    stride_vectors: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] has_signs: bool,
) {
    let lanes = N::value();
    let last = num_cells - 1u32;
    let d_stride = dofs_stride as usize;
    let s_stride = signs_stride as usize;
    let dim_u = dim as usize;
    let width_u = width as usize;
    let s_vec = stride_vectors as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            for k in 0..dim_u {
                let mut dof_vec = Vector::<u32, N>::broadcast(0u32);
                let mut neg_vec = Vector::<u32, N>::broadcast(0u32);
                let word_off = k >> 5;
                let bit_shift = (k & 31) as u32;
                #[unroll]
                for lane in 0..lanes {
                    let c = min(first_cell + (v * lanes + lane) as u32, last) as usize;
                    dof_vec.insert(lane, min(dofs[c * d_stride + k], last_dof));
                    if has_signs {
                        let word = signs[c * s_stride + word_off];
                        neg_vec.insert(lane, (word >> bit_shift) & 1u32);
                    }
                }
                for w in 0..width_u {
                    let mut x = Vector::<F, N>::broadcast(F::from_int(0));
                    #[unroll]
                    for lane in 0..lanes {
                        let raw = l_vec[dof_vec.extract(lane) as usize * width_u + w];
                        let val = if has_signs {
                            select(neg_vec.extract(lane) != 0u32, -raw, raw)
                        } else {
                            raw
                        };
                        x.insert(lane, val);
                    }
                    out[(k * width_u + w) * s_vec + v] = x;
                }
            }
        }
    }
}

/// `direct` strategy (`p <= 4`) for `FunctionGather`: comptime `dim` unrolled L → E gather with
/// folded `signs` bits, writing the exact same values as [`function_gather_kernel`]. Four buffers;
/// C27-safe (inactive lanes clamp `v` to `0`, `w` clamps to `width - 1`, guarding only stores).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_gather_direct_kernel<F: Float, N: Size>(
    l_vec: &[F],
    dofs: &[u32],
    signs: &[u32],
    out: &mut [Vector<F, N>],
    first_cell: u32,
    num_cells: u32,
    last_dof: u32,
    dofs_stride: u32,
    signs_stride: u32,
    width: u32,
    stride_vectors: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] dim: usize,
    #[comptime] has_signs: bool,
) {
    let lanes = N::value();
    let last = num_cells - 1u32;
    let d_stride = dofs_stride as usize;
    let s_stride = signs_stride as usize;
    let width_u = width as usize;
    let last_w = width - 1u32;
    let s_vec = stride_vectors as usize;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v_raw = first + it;
        let active = v_raw < num_vectors as usize;
        let v = select(active, v_raw as u32, 0u32) as usize;
        #[unroll]
        for k in 0..dim {
            let mut dof_vec = Vector::<u32, N>::broadcast(0u32);
            let mut neg_vec = Vector::<u32, N>::broadcast(0u32);
            let word_off = comptime!(k >> 5);
            let bit_shift = comptime!((k & 31) as u32);
            #[unroll]
            for lane in 0..lanes {
                let c = min(first_cell + (v * lanes + lane) as u32, last) as usize;
                dof_vec.insert(lane, min(dofs[c * d_stride + k], last_dof));
                if comptime!(has_signs) {
                    let word = signs[c * s_stride + word_off];
                    neg_vec.insert(lane, (word >> bit_shift) & 1u32);
                }
            }
            for w in 0..width_u {
                let w_safe = min(w as u32, last_w) as usize;
                let mut x = Vector::<F, N>::broadcast(F::from_int(0));
                #[unroll]
                for lane in 0..lanes {
                    let raw = l_vec[dof_vec.extract(lane) as usize * width_u + w_safe];
                    let val = if comptime!(has_signs) {
                        select(neg_vec.extract(lane) != 0u32, -raw, raw)
                    } else {
                        raw
                    };
                    x.insert(lane, val);
                }
                if active {
                    out[(k * width_u + w_safe) * s_vec + v] = x;
                }
            }
        }
    }
}

/// Branchless lockstep `lower_bound` on sorted `cells[l..r]` across all `N` lanes, returning the
/// first index `idx in [l, r]` with `cells[idx] >= target` (or `r` when all entries are `< target`).
/// Requires `max_span >= max_lane (r_lane - l_lane)` and `cells.len() == last_entry + 1 >= 1`.
#[cube]
fn lower_bound_cells<N: Size>(
    cells: &[u32],
    l_init: Vector<u32, N>,
    r_init: Vector<u32, N>,
    max_span: u32,
    target: u32,
    last_entry: u32,
) -> Vector<u32, N> {
    let lanes = N::value();
    let mut l_vec = l_init;
    let mut r_vec = r_init;
    let mut rem = max_span;
    while rem > 0u32 {
        #[unroll]
        for lane in 0..lanes {
            let l = l_vec.extract(lane);
            let r = r_vec.extract(lane);
            let diff = r - l;
            let mid = l + (diff >> 1u32);
            let val = cells[min(mid, last_entry) as usize];
            let active = diff > 0u32;
            let go_right = active && (val < target);
            let next_l = mid + select(go_right, 1u32, 0u32);
            l_vec.insert(lane, select(go_right, next_l, l));
            r_vec.insert(lane, select(active && !go_right, mid, r));
        }
        rem >>= 1u32;
    }
    l_vec
}

/// Narrows each lane's sorted DOF segment `[lo, hi)` to the contiguous sub-segment of entries with
/// `first_cell <= cells[idx] < end_cell`, returning `(sub_lo_vec, sub_len_vec, sub_max_len)`.
///
/// An endpoint check lets lanes completely before, after, or inside `[first_cell, end_cell)` skip
/// binary search; `lower_bound_cells` runs only for vectors with a lane straddling a chunk edge.
#[cube]
fn narrow_segments<N: Size>(
    cells: &[u32],
    lo_vec: Vector<u32, N>,
    hi_vec: Vector<u32, N>,
    first_cell: u32,
    end_cell: u32,
    last_entry: u32,
) -> (Vector<u32, N>, Vector<u32, N>, u32) {
    let lanes = N::value();
    let mut l_lo = Vector::<u32, N>::broadcast(0u32);
    let mut r_lo = Vector::<u32, N>::broadcast(0u32);
    let mut l_hi = Vector::<u32, N>::broadcast(0u32);
    let mut r_hi = Vector::<u32, N>::broadcast(0u32);
    let mut span_lo = 0u32;
    let mut span_hi = 0u32;

    #[unroll]
    for lane in 0..lanes {
        let lo = lo_vec.extract(lane);
        let hi = hi_vec.extract(lane);
        let has_entries = hi > lo;
        let hi_m1 = hi - select(has_entries, 1u32, 0u32);
        let c_first = cells[min(lo, last_entry) as usize];
        let c_last = cells[min(hi_m1, last_entry) as usize];
        let overlaps = has_entries && (c_last >= first_cell) && (c_first < end_cell);
        let need_lo = overlaps && (c_first < first_cell);
        let need_hi = overlaps && (c_last >= end_cell);
        let lo_p1 = lo + select(need_lo || need_hi, 1u32, 0u32);

        // When `need_lo`, `c_first < first_cell <= c_last` implies `hi - lo >= 2` and the first
        // index `>= first_cell` lies in `[lo + 1, hi - 1]`.
        let a_lo = select(need_lo, lo_p1, lo);
        let b_lo = select(need_lo, hi_m1, lo);
        l_lo.insert(lane, a_lo);
        r_lo.insert(lane, b_lo);
        span_lo = max(span_lo, b_lo - a_lo);

        // When `need_hi`, `c_first < end_cell <= c_last` implies `hi - lo >= 2` and the first
        // index `>= end_cell` lies in `[lo + 1, hi - 1]`. When `overlaps && !need_hi`, every
        // entry is `< end_cell` so `sub_hi = hi`. When `!overlaps`, `sub_lo = sub_hi = lo`.
        let hi_no_search = select(overlaps, hi, lo);
        let a_hi = select(need_hi, lo_p1, hi_no_search);
        let b_hi = select(need_hi, hi_m1, hi_no_search);
        l_hi.insert(lane, a_hi);
        r_hi.insert(lane, b_hi);
        span_hi = max(span_hi, b_hi - a_hi);
    }

    let sub_lo = if span_lo > 0u32 {
        lower_bound_cells::<N>(cells, l_lo, r_lo, span_lo, first_cell, last_entry)
    } else {
        l_lo
    };
    let sub_hi = if span_hi > 0u32 {
        lower_bound_cells::<N>(cells, l_hi, r_hi, span_hi, end_cell, last_entry)
    } else {
        l_hi
    };

    let mut sub_len = Vector::<u32, N>::broadcast(0u32);
    let mut sub_max_len = 0u32;
    #[unroll]
    for lane in 0..lanes {
        let len = sub_hi.extract(lane) - sub_lo.extract(lane);
        sub_len.insert(lane, len);
        sub_max_len = max(sub_max_len, len);
    }
    (sub_lo, sub_len, sub_max_len)
}

/// Loads each lane's DOF segment `[offsets[d], offsets[d + 1])` and, when `multi_chunk` is true,
/// narrows it to the contiguous sub-segment of entries with `first_cell <= cells[idx] < end_cell`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_chunk_segments<N: Size>(
    offsets: &[u32],
    cells: &[u32],
    v: usize,
    first_cell: u32,
    end_cell: u32,
    num_local_dofs: u32,
    last_dof: u32,
    last_entry: u32,
    #[comptime] multi_chunk: bool,
) -> (Vector<u32, N>, Vector<u32, N>, u32) {
    let lanes = N::value();
    let mut lo_vec = Vector::<u32, N>::broadcast(0u32);
    let mut hi_vec = Vector::<u32, N>::broadcast(0u32);
    let mut len_vec = Vector::<u32, N>::broadcast(0u32);
    let mut max_len = 0u32;
    #[unroll]
    for lane in 0..lanes {
        let raw_d = (v * lanes + lane) as u32;
        let in_bounds = raw_d < num_local_dofs;
        let d = min(raw_d, last_dof) as usize;
        let lo = select(in_bounds, offsets[d], 0u32);
        let hi = select(in_bounds, offsets[d + 1], 0u32);
        lo_vec.insert(lane, lo);
        if multi_chunk {
            hi_vec.insert(lane, hi);
        } else {
            let seg_len = hi - lo;
            len_vec.insert(lane, seg_len);
            max_len = max(max_len, seg_len);
        }
    }
    if multi_chunk {
        narrow_segments::<N>(cells, lo_vec, hi_vec, first_cell, end_cell, last_entry)
    } else {
        (lo_vec, len_vec, max_len)
    }
}

/// Runs the fixed-order `(cell, slot)` accumulation loop for one component `w` across all lanes of
/// a DOF vector without branching on lane values. Every active entry in `[lo_vec, lo_vec + len_vec)`
/// must already satisfy `first_cell <= cells[idx] < end_cell`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn accumulate_component<F: Float, N: Size>(
    e_chunk: &[F],
    cells: &[u32],
    slots: &[u32],
    lo_vec: Vector<u32, N>,
    len_vec: Vector<u32, N>,
    max_len: u32,
    acc_init: Vector<F, N>,
    first_cell: u32,
    end_cell: u32,
    chunk_padded: u32,
    dim: u32,
    width: u32,
    w: u32,
    last_entry: u32,
) -> Vector<F, N> {
    let lanes = N::value();
    let last_cell = end_cell - 1u32;
    let last_slot = dim - 1u32;
    let padded_u = chunk_padded as usize;
    let width_u = width as usize;
    let w_u = w as usize;
    let zero = F::from_int(0);
    let one_u32 = Vector::<u32, N>::broadcast(1u32);
    let mut acc = acc_init;
    for step in 0..max_len {
        let mut contrib = Vector::<F, N>::broadcast(zero);
        let mut act_vec = Vector::<u32, N>::broadcast(0u32);
        #[unroll]
        for lane in 0..lanes {
            let seg_len = len_vec.extract(lane);
            let in_seg = step < seg_len;
            let safe_step = select(in_seg, step, 0u32);
            let idx = min(lo_vec.extract(lane) + safe_step, last_entry) as usize;
            let c = cells[idx];
            let packed = slots[idx];
            let k = min(packed & SLOT_INDEX_MASK, last_slot) as usize;
            let neg = (packed >> SIGN_BIT_SHIFT) != 0u32;
            let clamped_c = (min(max(c, first_cell), last_cell) - first_cell) as usize;
            let raw = e_chunk[(k * width_u + w_u) * padded_u + clamped_c];
            let signed_val = select(neg, -raw, raw);
            contrib.insert(lane, select(in_seg, signed_val, zero));
            act_vec.insert(lane, select(in_seg, 1u32, 0u32));
        }
        let mask = act_vec.equal(&one_u32);
        acc = select_many(mask, acc + contrib, acc);
    }
    acc
}

/// Accumulates one E-vector chunk into `l_vec` when `width == block_size * parts == 1`, using
/// contiguous `Vector<F, N>` loads and stores.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_accumulate_scalar_width_kernel<F: Float, N: Size>(
    e_chunk: &[F],
    offsets: &[u32],
    cells: &[u32],
    slots: &[u32],
    l_vec: &mut [Vector<F, N>],
    first_cell: u32,
    end_cell: u32,
    chunk_padded: u32,
    dim: u32,
    num_local_dofs: u32,
    last_entry: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] multi_chunk: bool,
) {
    let last_dof = num_local_dofs - 1u32;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            let (lo_vec, len_vec, max_len) = load_chunk_segments::<N>(
                offsets,
                cells,
                v,
                first_cell,
                end_cell,
                num_local_dofs,
                last_dof,
                last_entry,
                multi_chunk,
            );
            if max_len > 0u32 {
                l_vec[v] = accumulate_component::<F, N>(
                    e_chunk,
                    cells,
                    slots,
                    lo_vec,
                    len_vec,
                    max_len,
                    l_vec[v],
                    first_cell,
                    end_cell,
                    chunk_padded,
                    dim,
                    1u32,
                    0u32,
                    last_entry,
                );
            }
        }
    }
}

/// Accumulates one E-vector chunk into interleaved `[dof][component][part]` `l_vec` when
/// `width = block_size * parts > 1`, with tail-guarded strided stores into `l_vec[d * width + w]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_accumulate_strided_kernel<F: Float, N: Size>(
    e_chunk: &[F],
    offsets: &[u32],
    cells: &[u32],
    slots: &[u32],
    l_vec: &mut [F],
    first_cell: u32,
    end_cell: u32,
    chunk_padded: u32,
    dim: u32,
    width: u32,
    num_local_dofs: u32,
    last_entry: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] multi_chunk: bool,
) {
    let lanes = N::value();
    let last_dof = num_local_dofs - 1u32;
    let width_u = width as usize;
    let zero = F::from_int(0);
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            let (lo_vec, len_vec, max_len) = load_chunk_segments::<N>(
                offsets,
                cells,
                v,
                first_cell,
                end_cell,
                num_local_dofs,
                last_dof,
                last_entry,
                multi_chunk,
            );
            if max_len > 0u32 {
                for w in 0..width_u {
                    let mut acc = Vector::<F, N>::broadcast(zero);
                    #[unroll]
                    for lane in 0..lanes {
                        let raw_d = (v * lanes + lane) as u32;
                        let d = min(raw_d, last_dof) as usize;
                        let loaded = l_vec[d * width_u + w];
                        acc.insert(lane, select(raw_d < num_local_dofs, loaded, zero));
                    }
                    acc = accumulate_component::<F, N>(
                        e_chunk,
                        cells,
                        slots,
                        lo_vec,
                        len_vec,
                        max_len,
                        acc,
                        first_cell,
                        end_cell,
                        chunk_padded,
                        dim,
                        width,
                        w as u32,
                        last_entry,
                    );
                    #[unroll]
                    for lane in 0..lanes {
                        let raw_d = (v * lanes + lane) as u32;
                        if raw_d < num_local_dofs {
                            l_vec[raw_d as usize * width_u + w] = acc.extract(lane);
                        }
                    }
                }
            }
        }
    }
}

/// Validates L-vector shape and returns `(width, last_dof)` for gather.
fn same_device(a: &Client, b: &Client) -> bool {
    a.same_backend_domain(b)
}

fn validate_gather_lvec<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    l_vec: &DeviceBuffer<G::F>,
    parts: usize,
) -> Result<(usize, u32)> {
    if l_vec.client().is_native_cpu() != space.grid().client().is_native_cpu() {
        return Err(GridError::BackendMismatch);
    }
    check_parts(parts)?;
    if !same_device(l_vec.client(), space.grid().client()) {
        return Err(GridError::SpaceMismatch(
            "gather input coefficients do not belong to the function space's device",
        ));
    }
    let num_local_dofs = space.index_map().num_local();
    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    if width == 0 {
        return Err(GridError::SpaceMismatch("E-vector width must be positive"));
    }
    let expected_l_len = num_local_dofs
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    fit_u32(expected_l_len)?;
    if l_vec.len() != expected_l_len {
        return Err(GridError::LengthMismatch {
            expected: expected_l_len,
            found: l_vec.len(),
        });
    }
    Ok((width, fit_u32(num_local_dofs)?.saturating_sub(1)))
}

fn alloc_evector_block<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    width: usize,
) -> Result<Vec<QuadChunk<G::F>>> {
    let client = space.grid().client();
    let cb = &space.grid().cell_blocks()[b];
    let dm = space.dofmap(b);
    let num_cells = cb.index_map.num_local();
    let dim = dm.element.dim();
    let per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
    if num_cells == 0 || dim == 0 {
        return Ok(Vec::new());
    }
    let per_chunk = chunk_cells::<G::F>(client, per_cell, VECTOR_PAD)?;
    alloc_chunks::<G::F>(client, num_cells, per_cell, VECTOR_PAD, per_chunk)
}

/// Allocates an uninitialised chunked E-vector for every cell block of `space`.
pub(crate) fn alloc_evector<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    parts: usize,
) -> Result<FunctionEVector<G::F>> {
    check_parts(parts)?;
    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    let n_blocks = space.grid().cell_blocks().len();
    let mut blocks = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        blocks.push(alloc_evector_block(space, b, width)?);
    }
    Ok(FunctionEVector { blocks })
}

/// Validates that E-vector `chunks` contiguously cover `0..target_cells` with `VECTOR_PAD`-aligned
/// `dim * width` chunk lengths.
fn validate_evector_chunks<F: Real>(
    chunks: &[QuadChunk<F>],
    target_cells: usize,
    dim: usize,
    width: usize,
) -> Result<()> {
    let per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
    if target_cells == 0 || dim == 0 {
        if chunks.iter().any(|ch| ch.num_cells != 0) {
            return Err(GridError::SpaceMismatch(
                "non-empty E-vector chunk for empty cell block",
            ));
        }
        return Ok(());
    }
    let mut next_cell = 0usize;
    for ch in chunks {
        if ch.first_cell != next_cell {
            return Err(GridError::SpaceMismatch(
                "E-vector chunks must cover cells contiguously in ascending order",
            ));
        }
        let padded = ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        let want_len = padded.checked_mul(per_cell).ok_or(GridError::TooLarge)?;
        if ch.data.len() != want_len {
            return Err(GridError::SpaceMismatch(
                "E-vector chunk buffer length does not match cell count and width",
            ));
        }
        fit_u32(want_len)?;
        next_cell = next_cell
            .checked_add(ch.num_cells)
            .ok_or(GridError::TooLarge)?;
    }
    if next_cell != target_cells {
        return Err(GridError::SpaceMismatch(
            "E-vector chunks do not cover every cell of the block",
        ));
    }
    Ok(())
}

fn validate_gather_block<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    l_vec: &DeviceBuffer<G::F>,
    width: usize,
    chunks: &[QuadChunk<G::F>],
) -> Result<usize> {
    let client = space.grid().client();
    let num_local_dofs = space.index_map().num_local();
    let cb = &space.grid().cell_blocks()[b];
    let dm = space.dofmap(b);
    let num_cells = cb.index_map.num_local();
    let dim = dm.element.dim();
    check_strided(&dm.dofs, num_cells, dim, "invalid dofmap stride or length")?;
    fit_u32(dm.dofs.data.len())?;
    if let Some(s) = &dm.signs {
        check_strided(
            s,
            num_cells,
            dim.div_ceil(32),
            "invalid signs stride or length",
        )?;
        fit_u32(s.data.len())?;
    }
    for ch in chunks {
        if ch.data.client().is_native_cpu() != client.is_native_cpu() {
            return Err(GridError::BackendMismatch);
        }
        if !same_device(ch.data.client(), client) {
            return Err(GridError::SpaceMismatch(
                "gather output chunk does not belong to the function space's device",
            ));
        }
        if l_vec.shares_allocation(&ch.data) {
            return Err(GridError::SpaceMismatch(
                "gather output chunk must not alias input coefficients",
            ));
        }
    }
    validate_evector_chunks(chunks, num_cells, dim, width)?;
    if num_cells > 0 && dim > 0 && num_local_dofs == 0 {
        return Err(GridError::SpaceMismatch(
            "non-empty dofmap with zero local DOFs",
        ));
    }
    Ok(num_cells)
}

fn launch_gather_block<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    num_cells: usize,
    l_vec: &DeviceBuffer<G::F>,
    width: usize,
    last_dof: u32,
    chunks: &mut [QuadChunk<G::F>],
) -> Result<()> {
    let client = space.grid().client();
    let dm = space.dofmap(b);
    let dim = dm.element.dim();
    if num_cells == 0 || dim == 0 {
        return Ok(());
    }

    let (signs_buf, signs_stride, has_signs) = match &dm.signs {
        Some(s) => (&s.data, s.stride, true),
        // Reuse read-only `dm.dofs.data` (non-empty `DeviceBuffer<u32>`) when signs are absent so
        // `FunctionGather` never allocates a per-block dummy device buffer.
        None => (&dm.dofs.data, 0u32, false),
    };
    let num_cells_u32 = fit_u32(num_cells)?;
    let dim_u32 = fit_u32(dim)?;
    let width_u32 = fit_u32(width)?;
    let degree = dm.element.key().degree;
    let strategy = choose(
        client,
        FunctionStrategyFamily::FunctionGather,
        dm.element.key().cell,
        degree,
        size_of::<G::F>(),
        || Ok(None),
    )?;
    for chunk in chunks.iter_mut() {
        if chunk.num_cells == 0 {
            continue;
        }
        let padded = chunk
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        fit_u32(chunk.data.len())?;
        if client.is_native_cpu() {
            let dofs = native::evector::Dofs {
                data: &dm.dofs.data,
                stride: dm.dofs.stride as usize,
                signs: has_signs.then_some((signs_buf, signs_stride as usize)),
                num_cells,
                dim,
            };
            native::evector::gather(client, l_vec, &dofs, last_dof as usize, width, chunk)?;
            record_launch(FunctionStrategyFamily::FunctionGather, strategy);
            continue;
        }
        let plan = LaunchPlan::elementwise(
            client,
            KernelKind::FunctionGather,
            padded,
            size_of::<G::F>(),
            VECTOR_PAD,
            2,
        )?;
        let n = plan.vector_size;
        let stride_vectors = fit_u32(padded / n)?;
        let first_cell = fit_u32(chunk.first_cell)?;
        debug_assert_bindings(client, 4);
        match strategy {
            Strategy::Direct => {
                debug_assert!(degree <= DIRECT_MAX_DEGREE);
                // SAFETY: `chunk.data` holds `padded * dim * width` elements with `padded` a
                // multiple of `VECTOR_PAD` and hence of `n`; inactive lanes clamp `v` to `0`
                // (`num_vectors = stride_vectors >= 1`), `w_safe <= width - 1`, and only stores
                // are guarded by `active` (`k < dim`, `w_safe < width`). `dofs` has at least
                // `num_cells * dofs_stride` entries (`c <= num_cells - 1`, `k < dim <=
                // dofs_stride`), `signs` has at least `num_cells * signs_stride` entries when
                // `has_signs` (reusing read-only `dofs` unread otherwise), and `l_vec` has
                // `num_local_dofs * width` entries with `dof <= last_dof = num_local_dofs - 1`.
                unsafe {
                    function_gather_direct_kernel::launch_unchecked::<G::F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        l_vec.as_cubecl()?.arg(),
                        dm.dofs.data.as_cubecl()?.arg(),
                        signs_buf.as_cubecl()?.arg(),
                        chunk.data.as_cubecl()?.vector_arg(n),
                        first_cell,
                        num_cells_u32,
                        last_dof,
                        dm.dofs.stride,
                        signs_stride,
                        width_u32,
                        stride_vectors,
                        plan.num_vectors,
                        plan.items_per_unit,
                        dim,
                        has_signs,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            _ => {
                // SAFETY: `chunk.data` holds `padded * dim * width` elements with `padded` a
                // multiple of `VECTOR_PAD` and hence of `n`; the kernel writes vectors `(k * width
                // + w) * stride_vectors + v` for `v < num_vectors = padded / n`, `k < dim` and
                // `w < width`. `dofs` has at least `num_cells * dofs_stride` entries (`c <=
                // num_cells - 1`, `k < dim <= dofs_stride`), `signs` has at least `num_cells *
                // signs_stride` entries when `has_signs` (reusing read-only `dofs` unread
                // otherwise), and `l_vec` has `num_local_dofs * width` entries with `dof <=
                // last_dof = num_local_dofs - 1`.
                unsafe {
                    function_gather_kernel::launch_unchecked::<G::F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        l_vec.as_cubecl()?.arg(),
                        dm.dofs.data.as_cubecl()?.arg(),
                        signs_buf.as_cubecl()?.arg(),
                        chunk.data.as_cubecl()?.vector_arg(n),
                        first_cell,
                        num_cells_u32,
                        last_dof,
                        dm.dofs.stride,
                        signs_stride,
                        dim_u32,
                        width_u32,
                        stride_vectors,
                        plan.num_vectors,
                        plan.items_per_unit,
                        has_signs,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
        }
        record_launch(FunctionStrategyFamily::FunctionGather, strategy);
    }
    Ok(())
}

/// Gathers L-vector coefficients `[dof][component][part]` for a single cell block `b`, applying
/// folded `DofMap::signs` when present.
pub(crate) fn gather_block_to_evector<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    l_vec: &DeviceBuffer<G::F>,
    parts: usize,
) -> Result<Vec<QuadChunk<G::F>>> {
    if b >= space.grid().cell_blocks().len() {
        return Err(GridError::SpaceMismatch("cell block index out of range"));
    }
    let (width, last_dof) = validate_gather_lvec(space, l_vec, parts)?;
    let mut chunks = alloc_evector_block(space, b, width)?;
    let num_cells = validate_gather_block(space, b, l_vec, width, &chunks)?;
    launch_gather_block(space, b, num_cells, l_vec, width, last_dof, &mut chunks)?;
    Ok(chunks)
}

/// Gathers L-vector coefficients `[dof][component][part]` into pre-allocated chunked E-vector
/// `out`, applying folded `DofMap::signs` when present.
pub(crate) fn gather_to_evector_into<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    l_vec: &DeviceBuffer<G::F>,
    parts: usize,
    out: &mut FunctionEVector<G::F>,
) -> Result<()> {
    let (width, last_dof) = validate_gather_lvec(space, l_vec, parts)?;
    let n_blocks = space.grid().cell_blocks().len();
    if out.blocks.len() != n_blocks {
        return Err(GridError::SpaceMismatch(
            "E-vector block count does not match function space",
        ));
    }
    let mut block_cells = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        block_cells.push(validate_gather_block(
            space,
            b,
            l_vec,
            width,
            &out.blocks[b],
        )?);
    }
    for (b, num_cells) in block_cells.into_iter().enumerate() {
        launch_gather_block(
            space,
            b,
            num_cells,
            l_vec,
            width,
            last_dof,
            &mut out.blocks[b],
        )?;
    }
    Ok(())
}

/// Gathers L-vector coefficients `[dof][component][part]` into a chunked E-vector, applying folded
/// `DofMap::signs` when present.
pub(crate) fn gather_to_evector<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    l_vec: &DeviceBuffer<G::F>,
    parts: usize,
) -> Result<FunctionEVector<G::F>> {
    // Validate `parts` and `l_vec` before allocating output chunks.
    validate_gather_lvec(space, l_vec, parts)?;
    let mut out = alloc_evector(space, parts)?;
    gather_to_evector_into(space, l_vec, parts, &mut out)?;
    Ok(out)
}

/// Validates transposed block shape and that `chunks` contiguously cover `0..target_cells`.
fn validate_accumulate_block<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    chunks: &[QuadChunk<G::F>],
    width: usize,
    target_cells: usize,
) -> Result<()> {
    let client = space.grid().client();
    for chunk in chunks {
        client.check_buffer(&chunk.data)?;
    }
    let cb = &space.grid().cell_blocks()[b];
    let num_local_cells = cb.index_map.num_local();
    let num_local_dofs = space.index_map().num_local();
    let offsets_len = num_local_dofs.checked_add(1).ok_or(GridError::TooLarge)?;
    let dim = space.dofmap(b).element.dim();
    let tb = space.transposed(b);
    let num_entries = num_local_cells
        .checked_mul(dim)
        .ok_or(GridError::TooLarge)?;
    if tb.offsets.len() != offsets_len
        || tb.cells.len() != num_entries
        || tb.slots.len() != num_entries
    {
        return Err(GridError::SpaceMismatch("transposed block shape mismatch"));
    }
    validate_evector_chunks(chunks, target_cells, dim, width)
}

/// Launches `FunctionAccumulate` for validated `chunks` of block `b`, accumulating into `l_vec`.
fn launch_accumulate_block<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    chunks: &[QuadChunk<G::F>],
    width: usize,
    target_cells: usize,
    l_vec: &mut DeviceBuffer<G::F>,
) -> Result<()> {
    let client = space.grid().client();
    let num_local_dofs = space.index_map().num_local();
    let cb = &space.grid().cell_blocks()[b];
    let num_local_cells = cb.index_map.num_local();
    let dim = space.dofmap(b).element.dim();
    if num_local_dofs == 0 || target_cells == 0 || dim == 0 {
        return Ok(());
    }
    let tb = space.transposed(b);
    let el_key = space.dofmap(b).element.key();
    let strategy = choose(
        client,
        FunctionStrategyFamily::FunctionAccumulate,
        el_key.cell,
        el_key.degree,
        size_of::<G::F>(),
        || Ok(None),
    )?;
    let num_entries = num_local_cells
        .checked_mul(dim)
        .ok_or(GridError::TooLarge)?;
    let last_entry = fit_u32(num_entries - 1)?;
    let dim_u32 = fit_u32(dim)?;
    let num_local_dofs_u32 = fit_u32(num_local_dofs)?;
    let width_u32 = fit_u32(width)?;
    for ch in chunks {
        if ch.num_cells == 0 {
            continue;
        }
        let first_cell = fit_u32(ch.first_cell)?;
        let end_cell = fit_u32(
            ch.first_cell
                .checked_add(ch.num_cells)
                .ok_or(GridError::TooLarge)?,
        )?;
        let chunk_padded = fit_u32(
            ch.num_cells
                .checked_next_multiple_of(VECTOR_PAD)
                .ok_or(GridError::TooLarge)?,
        )?;
        if client.is_native_cpu() {
            let transposed = native::evector::Transposed {
                offsets: &tb.offsets,
                cells: &tb.cells,
                slots: &tb.slots,
            };
            native::evector::accumulate(client, ch, &transposed, l_vec, num_local_dofs, width)?;
            record_launch(FunctionStrategyFamily::FunctionAccumulate, strategy);
            continue;
        }
        let multi_chunk = ch.first_cell != 0 || ch.num_cells != num_local_cells;
        let plan = LaunchPlan::elementwise(
            client,
            KernelKind::FunctionAccumulate,
            num_local_dofs,
            size_of::<G::F>(),
            VECTOR_PAD,
            2,
        )?;
        let n = plan.vector_size;
        debug_assert_bindings(client, 5);
        if width == 1 {
            // SAFETY: `l_vec` holds `pad_len(num_local_dofs)` elements (`num_vectors =
            // pad_len / n`), `offsets` holds `num_local_dofs + 1` u32s (`d <= num_local_dofs
            // - 1`), `cells` and `slots` hold `num_entries >= 1` u32s (`idx <= last_entry`),
            // and `ch.data` holds `dim * chunk_padded` elements (`k < dim`, `clamped_c <
            // ch.num_cells <= chunk_padded`).
            unsafe {
                function_accumulate_scalar_width_kernel::launch_unchecked::<G::F>(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count,
                    plan.cube_dim,
                    n,
                    ch.data.as_cubecl()?.arg(),
                    tb.offsets.as_cubecl()?.arg(),
                    tb.cells.as_cubecl()?.arg(),
                    tb.slots.as_cubecl()?.arg(),
                    l_vec.as_cubecl()?.vector_arg(n),
                    first_cell,
                    end_cell,
                    chunk_padded,
                    dim_u32,
                    num_local_dofs_u32,
                    last_entry,
                    plan.num_vectors,
                    plan.items_per_unit,
                    multi_chunk,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        } else {
            // SAFETY: as above, with `ch.data` holding `dim * width * chunk_padded` elements
            // (`(k * width + w) * chunk_padded + clamped_c < ch.data.len()`) and `l_vec`
            // holding `num_local_dofs * width` elements (loads clamp `d <= last_dof`; stores
            // guard `raw_d < num_local_dofs`).
            unsafe {
                function_accumulate_strided_kernel::launch_unchecked::<G::F>(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count,
                    plan.cube_dim,
                    n,
                    ch.data.as_cubecl()?.arg(),
                    tb.offsets.as_cubecl()?.arg(),
                    tb.cells.as_cubecl()?.arg(),
                    tb.slots.as_cubecl()?.arg(),
                    l_vec.as_cubecl()?.arg(),
                    first_cell,
                    end_cell,
                    chunk_padded,
                    dim_u32,
                    width_u32,
                    num_local_dofs_u32,
                    last_entry,
                    plan.num_vectors,
                    plan.items_per_unit,
                    multi_chunk,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
        record_launch(FunctionStrategyFamily::FunctionAccumulate, strategy);
    }
    Ok(())
}

/// Accumulates owned-cell (`0..num_owned`) E-vector chunks for block `b` into an existing
/// L-vector `l_vec` in ascending `(cell, slot)` order per DOF, applying folded `DofMap::signs`.
pub(crate) fn accumulate_owned_block_into<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    chunks: &[QuadChunk<G::F>],
    parts: usize,
    l_vec: &mut DeviceBuffer<G::F>,
) -> Result<()> {
    space.grid().client().check_buffer(l_vec)?;
    check_parts(parts)?;
    let cell_blocks = space.grid().cell_blocks();
    if b >= cell_blocks.len() {
        return Err(GridError::SpaceMismatch("cell block index out of range"));
    }
    let num_local_dofs = space.index_map().num_local();
    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    let l_len = num_local_dofs
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    fit_u32(l_len)?;
    if l_vec.len() != l_len {
        return Err(GridError::LengthMismatch {
            expected: l_len,
            found: l_vec.len(),
        });
    }
    let num_owned = cell_blocks[b].index_map.num_owned();
    validate_accumulate_block(space, b, chunks, width, num_owned)?;
    launch_accumulate_block(space, b, chunks, width, num_owned, l_vec)
}

/// Accumulates a chunked E-vector back into an L-vector in ascending `(block, cell, slot)` order
/// per DOF, applying folded `DofMap::signs` when present.
// Retained for `kernels.rs` adjoint/invariance unit tests; `integrate_basis` and
// `bench::accumulate_into` use `accumulate_owned_block_into` (owned-cell assembly / pre-zeroed
// L-vector without timing `KernelKind::Fill`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn accumulate_from_evector<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    e_vec: &FunctionEVector<G::F>,
    parts: usize,
) -> Result<DeviceBuffer<G::F>> {
    check_parts(parts)?;
    let client = space.grid().client();
    let cell_blocks = space.grid().cell_blocks();
    if e_vec.blocks.len() != cell_blocks.len() {
        return Err(GridError::SpaceMismatch(
            "E-vector block count does not match function space",
        ));
    }
    let num_local_dofs = space.index_map().num_local();
    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    let l_len = num_local_dofs
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    fit_u32(l_len)?;

    // Validate all blocks and chunks before allocating or launching.
    for (b, (cb, chunks)) in cell_blocks.iter().zip(&e_vec.blocks).enumerate() {
        validate_accumulate_block(space, b, chunks, width, cb.index_map.num_local())?;
    }

    let mut l_vec = DeviceBuffer::<G::F>::zeros(client, l_len)?;
    for (b, (cb, chunks)) in cell_blocks.iter().zip(&e_vec.blocks).enumerate() {
        launch_accumulate_block(
            space,
            b,
            chunks,
            width,
            cb.index_map.num_local(),
            &mut l_vec,
        )?;
    }

    Ok(l_vec)
}

#[cfg(test)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn narrow_segments_probe_kernel<N: Size>(
    offsets: &[u32],
    cells: &[u32],
    out_lo: &mut [Vector<u32, N>],
    out_len: &mut [Vector<u32, N>],
    out_max_len: &mut [u32],
    first_cell: u32,
    end_cell: u32,
    num_dofs: u32,
    last_entry: u32,
    num_vectors: u32,
    items_per_unit: u32,
) {
    let last_dof = num_dofs - 1u32;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        if v < num_vectors as usize {
            let (sub_lo, sub_len, sub_max_len) = load_chunk_segments::<N>(
                offsets, cells, v, first_cell, end_cell, num_dofs, last_dof, last_entry, true,
            );
            out_lo[v] = sub_lo;
            out_len[v] = sub_len;
            out_max_len[v] = sub_max_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use tetraloma::{Cell2, Cell3, D1, D2, D3, Dim, EmbeddedIn, Mesh, NodeFamily, TopoDim};
    use tetraloma_device::Client;
    use tetraloma_device::{
        DeviceBuffer, KernelKind, Real, VECTOR_PAD, VectorSizeOverride,
        testing::{record_plans, with_kind_vector_size, with_properties},
    };
    use tetraloma_element::{Family, Variant};
    use tetraloma_geometry::{
        DeviceGrid, QuadChunk,
        policy::{Strategy, StrategyOverride},
    };
    use tetraloma_testing::cubecl_reference_client;
    use tetraloma_testing::{
        TOL_F32, TOL_F64, bitwise_device, cube_box, interval_box, mixed_box, mixed_surface,
        square_box, supports, test_client, with_permuted_vertices,
    };
    use tetraloma_topology::GridError;

    use super::{FunctionEVector, accumulate_from_evector, gather_to_evector};
    use crate::policy::{FunctionStrategyFamily, hook, runs_as};
    use crate::{Continuity, ElementFamily, FunctionSpace};

    fn ef(family: Family, degree: u32, variant: Variant) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant,
            map: None,
        }
    }

    fn next_f64(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (*seed ^ (*seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn random_vec<F: Real>(len: usize, seed: &mut u64) -> Vec<F> {
        (0..len).map(|_| F::narrow(next_f64(seed))).collect()
    }

    fn fill_chunk_varying<F: Real>(
        ch: &mut QuadChunk<F>,
        b: usize,
        dim: usize,
        bs: usize,
        parts: usize,
    ) {
        let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
        let mut host = vec![F::narrow(123.0); dim * bs * parts * padded];
        const SCALES: [f64; 4] = [1.0e4, 1.0e-2, -1.0e4, 1.0e-1];
        for k in 0..dim {
            for comp in 0..bs {
                for part in 0..parts {
                    let row = ((k * bs + comp) * parts + part) * padded;
                    for c in 0..ch.num_cells {
                        let gc = ch.first_cell + c;
                        let mut s = ((b as u64 + 1) << 40)
                            ^ ((gc as u64 + 1) << 20)
                            ^ ((k as u64) << 8)
                            ^ ((comp as u64) << 2)
                            ^ part as u64;
                        host[row + c] =
                            F::narrow(next_f64(&mut s) * SCALES[(gc + k + comp + part) & 3]);
                    }
                }
            }
        }
        ch.data.write_host(&host).unwrap();
    }

    fn acc_inner(acc: &mut (f64, f64, f64, f64), ar: f64, ai: f64, br: f64, bi: f64) {
        acc.0 += ar * br + ai * bi;
        acc.1 += ai * br - ar * bi;
        acc.2 += ar * ar + ai * ai;
        acc.3 += br * br + bi * bi;
    }

    fn check_adjoint<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        seed: &mut u64,
        what: &str,
    ) {
        let (client, bs, n_dofs) = (
            space.grid().client(),
            space.block_size(),
            space.index_map().num_local(),
        );
        let tol = if size_of::<F>() == 4 {
            TOL_F32
        } else {
            TOL_F64
        };
        let u_host = random_vec::<F>(n_dofs * bs * parts, seed);
        let gu = gather_to_evector(
            space,
            &DeviceBuffer::from_host(client, &u_host).unwrap(),
            parts,
        )
        .unwrap();

        let (mut e_blocks, mut e_hosts) = (Vec::new(), Vec::new());
        for (b, chunks) in gu.blocks.iter().enumerate() {
            let dim = space.dofmap(b).element.dim();
            let (mut bc, mut bh) = (Vec::new(), Vec::new());
            for ch in chunks {
                let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
                assert_eq!(ch.data.len(), dim * bs * parts * padded, "{what}");
                let mut host = vec![F::narrow(123.0); ch.data.len()];
                for r in 0..dim * bs * parts {
                    for c in 0..ch.num_cells {
                        host[r * padded + c] = F::narrow(next_f64(seed));
                    }
                }
                bc.push(QuadChunk {
                    first_cell: ch.first_cell,
                    num_cells: ch.num_cells,
                    data: DeviceBuffer::from_host(client, &host).unwrap(),
                });
                bh.push(host);
            }
            e_blocks.push(bc);
            e_hosts.push(bh);
        }
        let gte = accumulate_from_evector(space, &FunctionEVector { blocks: e_blocks }, parts)
            .unwrap()
            .to_host()
            .unwrap();
        assert_eq!(gte.len(), u_host.len(), "{what}");

        let (mut lhs, mut rhs) = ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0));
        for (b, (gch, ech)) in gu.blocks.iter().zip(&e_hosts).enumerate() {
            let dm = space.dofmap(b);
            let dim = dm.element.dim();
            let (dofs, ds) = (dm.dofs.data.to_host().unwrap(), dm.dofs.stride as usize);
            let signs = dm
                .signs
                .as_ref()
                .map(|s| (s.stride as usize, s.data.to_host().unwrap()));
            for (ch, eh) in gch.iter().zip(ech) {
                let (gh, padded) = (
                    ch.data.to_host().unwrap(),
                    ch.num_cells.next_multiple_of(VECTOR_PAD),
                );
                for k in 0..dim {
                    for comp in 0..bs {
                        let kc = k * bs + comp;
                        for c in 0..ch.num_cells {
                            let gc = ch.first_cell + c;
                            let dof = dofs[gc * ds + k] as usize;
                            let neg = signs.as_ref().is_some_and(|(ss, sd)| {
                                ((sd[gc * ss + k / 32] >> (k % 32)) & 1) != 0
                            });
                            let base = kc * parts * padded + c;
                            for part in 0..parts {
                                let raw = u_host[(dof * bs + comp) * parts + part].widen();
                                let want = if neg { -raw } else { raw };
                                let got = gh[base + part * padded].widen();
                                assert!(
                                    got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0),
                                    "{what} b={b} c={gc} k={k} comp={comp} part={part}: gathered {got} != {want}"
                                );
                            }
                            let (gi, ei) = if parts == 2 {
                                (gh[base + padded].widen(), eh[base + padded].widen())
                            } else {
                                (0.0, 0.0)
                            };
                            acc_inner(&mut lhs, gh[base].widen(), gi, eh[base].widen(), ei);
                        }
                    }
                }
            }
        }
        for i in 0..n_dofs * bs {
            let (ui, ti) = if parts == 2 {
                (u_host[i * 2 + 1].widen(), gte[i * 2 + 1].widen())
            } else {
                (0.0, 0.0)
            };
            acc_inner(
                &mut rhs,
                u_host[i * parts].widen(),
                ui,
                gte[i * parts].widen(),
                ti,
            );
        }
        let diff = (lhs.0 - rhs.0).hypot(lhs.1 - rhs.1);
        let bound =
            tol * (lhs.0.hypot(lhs.1) + lhs.2.sqrt() * lhs.3.sqrt() + rhs.2.sqrt() * rhs.3.sqrt());
        assert!(
            diff <= bound,
            "{what} parts={parts}: {diff:.3e} > {bound:.3e}"
        );
    }

    fn run_a10<F: Real>(client: &Client) {
        let mut seed = 0x51a7_2026u64;
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 2, 1), 7)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        for (cont, lbl) in [
            (Continuity::Continuous, "tri_cg2"),
            (Continuity::Discontinuous, "tri_dg2"),
        ] {
            for shape in [&[][..], &[3][..]] {
                let sp =
                    FunctionSpace::new(&tri, ef(Family::Lagrange, 2, eq), cont, shape).unwrap();
                for parts in [1, 2] {
                    check_adjoint(&sp, parts, &mut seed, lbl);
                }
            }
        }
        for (fam, lbl) in [
            (Family::N1curl, "tri_n1curl2"),
            (Family::RaviartThomas, "tri_rt2"),
        ] {
            let sp = FunctionSpace::new(
                &tri,
                ef(fam, 2, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            assert!(sp.dofmap(0).signs.is_some(), "{lbl}: expected signs");
            for parts in [1, 2] {
                check_adjoint(&sp, parts, &mut seed, lbl);
            }
        }
        let mut tet: Mesh<F, D3, D3> =
            with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 13)
                .build(client)
                .unwrap();
        tet.create_entities(1).unwrap();
        tet.create_entities(2).unwrap();
        for (fam, lbl) in [
            (Family::N1curl, "tet_n1curl2"),
            (Family::RaviartThomas, "tet_rt2"),
        ] {
            let sp = FunctionSpace::new(
                &tet,
                ef(fam, 2, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            assert!(
                sp.dofmap(0).dense_transforms,
                "{lbl}: expected dense_transforms"
            );
            for parts in [1, 2] {
                check_adjoint(&sp, parts, &mut seed, lbl);
            }
        }
        let mut mixed: Mesh<F, D3, D3> = with_permuted_vertices(&mixed_box(2, 1), 19)
            .build(client)
            .unwrap();
        mixed.create_entities(1).unwrap();
        mixed.create_entities(2).unwrap();
        for shape in [&[][..], &[3][..]] {
            let sp = FunctionSpace::new(
                &mixed,
                ef(Family::Lagrange, 2, eq),
                Continuity::Continuous,
                shape,
            )
            .unwrap();
            for parts in [1, 2] {
                check_adjoint(&sp, parts, &mut seed, "mixed_cg2");
            }
        }
        let dg = FunctionSpace::new(
            &mixed,
            ef(Family::Lagrange, 2, eq),
            Continuity::Discontinuous,
            &[],
        )
        .unwrap();
        check_adjoint(&dg, 1, &mut seed, "mixed_dg2");
        let geom = FunctionSpace::geometry(&mixed).unwrap();
        for parts in [1, 2] {
            check_adjoint(&geom, parts, &mut seed, "mixed_geometry");
        }
    }

    fn check_chunks_bitwise_n<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        expected_chunks: usize,
        what: &str,
    ) {
        let (client, bs, nb) = (
            space.grid().client(),
            space.block_size(),
            space.grid().cell_blocks().len(),
        );
        let max_dim = (0..nb)
            .map(|b| space.dofmap(b).element.dim())
            .max()
            .unwrap();
        let mut seed = 0x7c01_9911u64;
        let u_dev = DeviceBuffer::from_host(
            client,
            &random_vec::<F>(space.index_map().num_local() * bs * parts, &mut seed),
        )
        .unwrap();

        let mut one_e = gather_to_evector(space, &u_dev, parts).unwrap();
        assert!(
            one_e.blocks.iter().all(|c| c.len() == 1),
            "{what}: expected 1 chunk"
        );
        let mut props = client.properties().clone();
        props.memory.max_page_size = (VECTOR_PAD * max_dim * bs * parts * size_of::<F>()) as u64;
        let mut seven_e =
            with_properties(props, || gather_to_evector(space, &u_dev, parts).unwrap());
        assert!(
            seven_e.blocks.iter().all(|c| c.len() == expected_chunks),
            "{what}: expected {expected_chunks} chunks"
        );

        let cmp = |a: &[F], b: &[F], ctx: &str| {
            assert_eq!(a.len(), b.len(), "{ctx}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.widen().to_bits(), y.widen().to_bits(), "{ctx} [{i}]");
            }
        };
        let one_a = accumulate_from_evector(space, &one_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        let sev_a = accumulate_from_evector(space, &seven_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        cmp(&sev_a, &one_a, what);

        // Cell-varying wide-dynamic-range E-vector to make floating-point summation order strict.
        for b in 0..nb {
            let dim = space.dofmap(b).element.dim();
            for ch in &mut one_e.blocks[b] {
                fill_chunk_varying(ch, b, dim, bs, parts);
            }
            for ch in &mut seven_e.blocks[b] {
                fill_chunk_varying(ch, b, dim, bs, parts);
            }
        }
        let one_v = accumulate_from_evector(space, &one_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        let sev_v = accumulate_from_evector(space, &seven_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        cmp(&sev_v, &one_v, what);
    }

    fn check_chunks_bitwise<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        what: &str,
    ) {
        check_chunks_bitwise_n(space, parts, 7, what);
    }

    fn run_a11<F: Real>(client: &Client) {
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 7, 1), 42)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        let cg = FunctionSpace::new(
            &tri,
            ef(Family::Lagrange, 2, eq),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let n1 = FunctionSpace::new(
            &tri,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(n1.dofmap(0).signs.is_some(), "n1curl2: expected signs");

        let mut mixed: Mesh<F, D2, D3> =
            with_permuted_vertices(&mixed_surface(3, 1).first_cells(98), 55)
                .build(client)
                .unwrap();
        mixed.create_entities(1).unwrap();
        let mixed_cg = FunctionSpace::new(
            &mixed,
            ef(Family::Lagrange, 2, eq),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        for parts in [1, 2] {
            check_chunks_bitwise(&cg, parts, "tri_cg2");
            check_chunks_bitwise(&n1, parts, "tri_n1curl2");
            check_chunks_bitwise(&mixed_cg, parts, "mixed_surface_cg2");
        }
    }

    /// M14 A10: gather followed by accumulation satisfies `<Gu, e> = <u, G^T e>` to 10^-12 in f64
    /// and 10^-5 in f32.
    #[test]
    fn gather_accumulate_adjoint_identity() {
        let client = test_client();
        run_a10::<f32>(&client);
        if supports::<f64>(&client) {
            run_a10::<f64>(&client);
        }
    }

    /// M14 A11: accumulation is bitwise identical with 1 and 7 chunks.
    #[test]
    fn accumulate_is_bitwise_identical_with_1_and_7_chunks() {
        let client = test_client();
        run_a11::<f32>(&client);
        if supports::<f64>(&client) {
            run_a11::<f64>(&client);
        }
    }

    const INVARIANCE_LENS: [usize; 6] = [0, 1, 15, 16, 17, 1_000_003];

    fn vector_sizes(client: &Client, elem_bytes: usize) -> Vec<usize> {
        let widest = client
            .properties()
            .io_optimized_vector_sizes(elem_bytes)
            .next()
            .unwrap_or(1)
            .min(client.properties().hardware.max_vector_size)
            .min(VECTOR_PAD);
        let mut sizes = vec![1];
        sizes.extend([2, 4, 8, 16].into_iter().filter(|&n| n <= widest));
        sizes
    }

    fn run_at_size<R>(kind: KernelKind, n: usize, expect_launch: bool, f: impl FnOnce() -> R) -> R {
        let (res, plans) =
            record_plans(|| with_kind_vector_size(kind, VectorSizeOverride::Fixed(n), f));
        let matching: Vec<_> = plans.iter().filter(|(k, _)| *k == kind).collect();
        if expect_launch {
            assert!(
                !matching.is_empty(),
                "expected at least one {kind:?} launch"
            );
            for (_, plan) in matching {
                assert_eq!(
                    plan.vector_size, n,
                    "{kind:?} ran at vector size {}, expected {n}",
                    plan.vector_size
                );
            }
        } else {
            assert!(matching.is_empty(), "empty input made a {kind:?} launch");
        }
        res
    }

    fn assert_slices_match<F: Real>(got: &[F], want: &[F], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        if bitwise_device() {
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits(), "{what} [{i}]");
            }
        } else {
            let tol = if size_of::<F>() == 4 {
                TOL_F32
            } else {
                TOL_F64
            };
            let scale = want
                .iter()
                .map(|v| v.widen().abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                let err = (g.widen() - w.widen()).abs();
                assert!(
                    err <= tol * scale,
                    "{what} [{i}]: err {err:.3e} > {:.3e}",
                    tol * scale
                );
            }
        }
    }

    fn flatten_evector<F: Real>(ev: &FunctionEVector<F>) -> Vec<F> {
        let mut out = Vec::new();
        for chunks in &ev.blocks {
            for ch in chunks {
                out.extend_from_slice(&ch.data.to_host().unwrap());
            }
        }
        out
    }

    /// Exact bitwise equality on every backend (CPU and GPU); `FunctionGather` is a pure signed
    /// copy with zero floating-point arithmetic.
    fn assert_gather_bitwise<F: Real>(got: &[F], want: &[F], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let (gf, wf) = (g.widen(), w.widen());
            assert_eq!(
                gf.to_bits(),
                wf.to_bits(),
                "{what}[{i}]: bitwise mismatch (got {gf}, want {wf})"
            );
        }
    }

    fn check_gather_invariance_on<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        expect_launch: bool,
        sizes: &[usize],
        seed: &mut u64,
        what: &str,
    ) {
        let client = space.grid().client();
        let l_len = space.index_map().num_local() * space.block_size() * parts;
        let u_dev = DeviceBuffer::from_host(client, &random_vec::<F>(l_len, seed)).unwrap();
        let degree = space.dofmap(0).element.key().degree;
        let mut loops_ref: Option<Vec<F>> = None;
        for strat in [Strategy::Loops, Strategy::Direct] {
            let want_strat = if strat == Strategy::Direct && degree <= super::DIRECT_MAX_DEGREE {
                Strategy::Direct
            } else {
                Strategy::Loops
            };
            let want_strat = runs_as(client, want_strat);
            let mut ref_host: Option<Vec<F>> = None;
            for &n in sizes {
                let (ev, ran) = hook::recording(|| {
                    hook::with(
                        FunctionStrategyFamily::FunctionGather,
                        StrategyOverride::Fixed(strat),
                        || {
                            run_at_size(KernelKind::FunctionGather, n, expect_launch, || {
                                gather_to_evector(space, &u_dev, parts).unwrap()
                            })
                        },
                    )
                });
                if expect_launch {
                    let n_chunks: usize = ev
                        .blocks
                        .iter()
                        .map(|b| b.iter().filter(|c| c.num_cells > 0).count())
                        .sum();
                    assert_eq!(
                        ran,
                        vec![(FunctionStrategyFamily::FunctionGather, want_strat); n_chunks],
                        "{what} {strat:?} N={n}"
                    );
                } else {
                    assert!(ran.is_empty(), "{what} empty input recorded {ran:?}");
                }
                let got = flatten_evector(&ev);
                if let Some(ref want) = ref_host {
                    assert_gather_bitwise(&got, want, &format!("{what} {strat:?} N={n}"));
                } else {
                    if let Some(ref lr) = loops_ref {
                        assert_gather_bitwise(&got, lr, &format!("{what} {strat:?} vs Loops"));
                    } else {
                        loops_ref = Some(got.clone());
                    }
                    ref_host = Some(got);
                }
            }
        }
    }

    fn check_accumulate_invariance_on<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        expect_launch: bool,
        sizes: &[usize],
        seed: &mut u64,
        what: &str,
    ) {
        let client = space.grid().client();
        let bs = space.block_size();
        let mut blocks = Vec::new();
        for (b, cb) in space.grid().cell_blocks().iter().enumerate() {
            let num_cells = cb.index_map.num_local();
            if num_cells == 0 {
                blocks.push(Vec::new());
                continue;
            }
            let dim = space.dofmap(b).element.dim();
            let padded = num_cells.next_multiple_of(VECTOR_PAD);
            let host = random_vec::<F>(dim * bs * parts * padded, seed);
            blocks.push(vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::from_host(client, &host).unwrap(),
            }]);
        }
        let e_vec = FunctionEVector { blocks };
        let ref_out = run_at_size(KernelKind::FunctionAccumulate, 1, expect_launch, || {
            accumulate_from_evector(space, &e_vec, parts).unwrap()
        })
        .to_host()
        .unwrap();
        for &n in &sizes[1..] {
            let out = run_at_size(KernelKind::FunctionAccumulate, n, expect_launch, || {
                accumulate_from_evector(space, &e_vec, parts).unwrap()
            })
            .to_host()
            .unwrap();
            assert_slices_match(&out, &ref_out, &format!("{what} N={n}"));
        }
    }

    fn run_gather_invariance<F: Real>(client: &Client) {
        let sizes = vector_sizes(client, size_of::<F>());
        let mut seed = 0x6a7e_1001u64;
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let p1 = ef(Family::Lagrange, 1, eq);

        for len in INVARIANCE_LENS {
            let host = if len == 0 {
                interval_box(4, 1).first_cells(0)
            } else {
                interval_box(len, 1)
            };
            let mesh: Mesh<F, D1, D1> = host.build(client).unwrap();
            assert_eq!(mesh.cell_blocks()[0].index_map.num_local(), len);
            let sp = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            check_gather_invariance_on(&sp, 1, len > 0, &sizes, &mut seed, &format!("cells={len}"));
        }

        // Signed N1curl, block_shape = [3], and complex cases.
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 3, 1), 91)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        let n1 = FunctionSpace::new(
            &tri,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(n1.dofmap(0).signs.is_some());
        for parts in [1, 2] {
            check_gather_invariance_on(&n1, parts, true, &sizes, &mut seed, "tri_n1curl2");
        }
        let vec3 = FunctionSpace::new(
            &tri,
            ef(Family::Lagrange, 2, eq),
            Continuity::Continuous,
            &[3],
        )
        .unwrap();
        for parts in [1, 2] {
            check_gather_invariance_on(&vec3, parts, true, &sizes, &mut seed, "tri_cg2_bs3");
        }

        // DG0 (dim = 1), p = 4 (`Direct` runs), p = 5 (`Direct` falls back to `Loops`),
        // multi-word signs (dim = 54 > 32), and non-applicable `Shared` fallback.
        let iv5: Mesh<F, D1, D1> = interval_box(17, 1).build(client).unwrap();
        let dg0 = FunctionSpace::new(
            &iv5,
            ef(Family::Lagrange, 0, eq),
            Continuity::Discontinuous,
            &[],
        )
        .unwrap();
        check_gather_invariance_on(&dg0, 1, true, &sizes, &mut seed, "iv_dg0");
        for p in [4u32, 5] {
            let sp = FunctionSpace::new(
                &iv5,
                ef(Family::Lagrange, p, Variant::Nodal(NodeFamily::Gll)),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            check_gather_invariance_on(&sp, 1, true, &sizes, &mut seed, &format!("iv_cg{p}"));
        }
        let mut hex: Mesh<F, D3, D3> =
            with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 107)
                .build(client)
                .unwrap();
        hex.create_entities(1).unwrap();
        hex.create_entities(2).unwrap();
        let hex_n1 = FunctionSpace::new(
            &hex,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(hex_n1.dofmap(0).element.dim() > 32);
        check_gather_invariance_on(&hex_n1, 1, true, &sizes, &mut seed, "hex_n1curl2_signs");

        // Multi-chunk (`first_cell > 0`) `Direct` vs `Loops` gather on signed 2D N1curl.
        {
            let mut tri_mc: Mesh<F, D2, D2> =
                with_permuted_vertices(&square_box(Cell2::Triangle, 5, 1), 109)
                    .build(client)
                    .unwrap();
            tri_mc.create_entities(1).unwrap();
            let sp_mc = FunctionSpace::new(
                &tri_mc,
                ef(Family::N1curl, 2, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let dim_mc = sp_mc.dofmap(0).element.dim();
            let u_mc = DeviceBuffer::from_host(
                client,
                &random_vec::<F>(sp_mc.index_map().num_local(), &mut seed),
            )
            .unwrap();
            let mut props = client.properties().clone();
            props.memory.max_page_size = (VECTOR_PAD * dim_mc * size_of::<F>()) as u64;
            with_properties(props, || {
                let ev_l = hook::with(
                    FunctionStrategyFamily::FunctionGather,
                    StrategyOverride::Fixed(Strategy::Loops),
                    || gather_to_evector(&sp_mc, &u_mc, 1).unwrap(),
                );
                assert!(ev_l.blocks[0].len() >= 3, "expected >= 3 gather chunks");
                assert!(ev_l.blocks[0][1].first_cell > 0);
                let (ev_d, ran) = hook::recording(|| {
                    hook::with(
                        FunctionStrategyFamily::FunctionGather,
                        StrategyOverride::Fixed(Strategy::Direct),
                        || gather_to_evector(&sp_mc, &u_mc, 1).unwrap(),
                    )
                });
                assert_eq!(
                    ran,
                    vec![
                        (
                            FunctionStrategyFamily::FunctionGather,
                            runs_as(client, Strategy::Direct)
                        );
                        ev_d.blocks[0].len()
                    ]
                );
                assert_gather_bitwise(
                    &flatten_evector(&ev_d),
                    &flatten_evector(&ev_l),
                    "tri_n1curl2_multichunk Direct vs Loops",
                );
            });
        }

        // Worst-case `p = 4` `Direct` gather: `Hexahedron` `N1curl` `p = 4` (`dim = 300`, C18/C20).
        {
            let mut hex1: Mesh<F, D3, D3> =
                with_permuted_vertices(&cube_box(Cell3::Hexahedron, 1, 1), 113)
                    .build(client)
                    .unwrap();
            hex1.create_entities(1).unwrap();
            hex1.create_entities(2).unwrap();
            let hex_p4 = FunctionSpace::new(
                &hex1,
                ef(Family::N1curl, 4, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            assert_eq!(hex_p4.dofmap(0).element.dim(), 300);
            check_gather_invariance_on(&hex_p4, 1, true, &[1], &mut seed, "hex_n1curl4_dim300");
        }

        // `Shared` does not apply to `FunctionGather`: falls back to and records `Loops`.
        let u_dg0 = DeviceBuffer::from_host(
            client,
            &random_vec::<F>(dg0.index_map().num_local(), &mut seed),
        )
        .unwrap();
        let (_, ran) = hook::recording(|| {
            hook::with(
                FunctionStrategyFamily::FunctionGather,
                StrategyOverride::Fixed(Strategy::Shared),
                || gather_to_evector(&dg0, &u_dg0, 1).unwrap(),
            )
        });
        assert_eq!(
            ran,
            vec![(FunctionStrategyFamily::FunctionGather, Strategy::Loops)]
        );
    }

    fn run_accumulate_invariance<F: Real>(client: &Client) {
        let sizes = vector_sizes(client, size_of::<F>());
        let mut seed = 0xacc0_2002u64;
        let eq = Variant::Nodal(NodeFamily::Equispaced);

        for len in INVARIANCE_LENS {
            let (host, family, cont) = if len == 0 {
                (
                    interval_box(4, 1).first_cells(0),
                    ef(Family::Lagrange, 1, eq),
                    Continuity::Continuous,
                )
            } else if len == 1 {
                (
                    interval_box(1, 1),
                    ef(Family::Lagrange, 0, eq),
                    Continuity::Discontinuous,
                )
            } else {
                (
                    interval_box(len - 1, 1),
                    ef(Family::Lagrange, 1, eq),
                    Continuity::Continuous,
                )
            };
            let mesh: Mesh<F, D1, D1> = host.build(client).unwrap();
            let sp = FunctionSpace::new(&mesh, family, cont, &[]).unwrap();
            assert_eq!(sp.index_map().num_local(), len);
            for parts in [1, 2] {
                check_accumulate_invariance_on(
                    &sp,
                    parts,
                    len > 0,
                    &sizes,
                    &mut seed,
                    &format!("dofs={len} parts={parts}"),
                );
            }
        }

        // Signed N1curl, block_shape = [3], and complex cases (also tests strided accumulate).
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 3, 1), 97)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        let n1 = FunctionSpace::new(
            &tri,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(n1.dofmap(0).signs.is_some());
        for parts in [1, 2] {
            check_accumulate_invariance_on(&n1, parts, true, &sizes, &mut seed, "tri_n1curl2");
        }
        let vec3 = FunctionSpace::new(
            &tri,
            ef(Family::Lagrange, 2, eq),
            Continuity::Continuous,
            &[3],
        )
        .unwrap();
        for parts in [1, 2] {
            check_accumulate_invariance_on(&vec3, parts, true, &sizes, &mut seed, "tri_cg2_bs3");
        }

        // Multi-chunk (7 chunks) E-vector accumulation across every vector size N (width 1 and 2).
        let mut tri7: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 7, 1), 42)
                .build(client)
                .unwrap();
        tri7.create_entities(1).unwrap();
        let n1_7 = FunctionSpace::new(
            &tri7,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let dim = n1_7.dofmap(0).element.dim();
        for parts in [1, 2] {
            let u_dev =
                DeviceBuffer::<F>::zeros(client, n1_7.index_map().num_local() * parts).unwrap();
            let mut one_e = gather_to_evector(&n1_7, &u_dev, parts).unwrap();
            let mut props = client.properties().clone();
            props.memory.max_page_size = (VECTOR_PAD * dim * parts * size_of::<F>()) as u64;
            let mut seven_e =
                with_properties(props, || gather_to_evector(&n1_7, &u_dev, parts).unwrap());
            assert_eq!(one_e.blocks[0].len(), 1);
            assert_eq!(seven_e.blocks[0].len(), 7);
            for ch in &mut one_e.blocks[0] {
                fill_chunk_varying(ch, 0, dim, 1, parts);
            }
            for ch in &mut seven_e.blocks[0] {
                fill_chunk_varying(ch, 0, dim, 1, parts);
            }
            let one_ref = run_at_size(KernelKind::FunctionAccumulate, 1, true, || {
                accumulate_from_evector(&n1_7, &one_e, parts).unwrap()
            })
            .to_host()
            .unwrap();
            for &n in &sizes {
                let sev = run_at_size(KernelKind::FunctionAccumulate, n, true, || {
                    accumulate_from_evector(&n1_7, &seven_e, parts).unwrap()
                })
                .to_host()
                .unwrap();
                assert_slices_match(
                    &sev,
                    &one_ref,
                    &format!("tri_n1curl2_7chunks parts={parts} N={n}"),
                );
            }
        }
    }

    /// Vector-size invariance of `FunctionGather` across section 16 lengths `0, 1, 15, 16, 17` and
    /// `10^6 + 3` cells, plus signed `N1curl`, blocked and complex cases.
    #[test]
    fn function_gather_vector_size_invariance() {
        let client = test_client();
        run_gather_invariance::<f32>(&client);
        if supports::<f64>(&client) {
            run_gather_invariance::<f64>(&client);
        }
    }

    /// Vector-size invariance of `FunctionAccumulate` across section 16 lengths `0, 1, 15, 16, 17`
    /// and `10^6 + 3` DOFs, plus signed `N1curl`, blocked, complex and 7-chunk cases.
    #[test]
    fn function_accumulate_vector_size_invariance() {
        let client = test_client();
        run_accumulate_invariance::<f32>(&client);
        if supports::<f64>(&client) {
            run_accumulate_invariance::<f64>(&client);
        }
    }

    #[test]
    fn accumulation_rejects_foreign_buffers_before_shape_checks() {
        use tetraloma_device::{ServerError, testing::foreign_client};
        use tetraloma_testing::cubecl_reference_client;

        // Keep an explicit CubeCL mesh so foreign-server assertions remain valid even when
        // `TETRALOMA_TEST_DEVICE=native-cpu`.
        let cubecl = cubecl_reference_client();
        let mesh: Mesh<f32, D1, D1> = interval_box(1, 1).build(&cubecl).unwrap();
        let space = FunctionSpace::geometry(&mesh).unwrap();
        let other = foreign_client();
        let mut output = DeviceBuffer::uninit(&other, 0).unwrap();
        assert!(matches!(
            super::accumulate_owned_block_into(&space, 0, &[], 1, &mut output),
            Err(GridError::Server(ServerError::ForeignHandle { .. }))
        ));
        let inputs = FunctionEVector {
            blocks: vec![vec![QuadChunk {
                first_cell: 0,
                num_cells: 1,
                data: output,
            }]],
        };
        assert!(matches!(
            accumulate_from_evector(&space, &inputs, 1),
            Err(GridError::Server(ServerError::ForeignHandle { .. }))
        ));

        // Mixed native CPU / CubeCL buffers are rejected with `BackendMismatch` before shape checks.
        let native = Client::cpu().unwrap();
        let mut native_out = DeviceBuffer::uninit(&native, 0).unwrap();
        assert!(matches!(
            super::accumulate_owned_block_into(&space, 0, &[], 1, &mut native_out),
            Err(GridError::BackendMismatch)
        ));
        let native_inputs = FunctionEVector {
            blocks: vec![vec![QuadChunk {
                first_cell: 0,
                num_cells: 1,
                data: native_out,
            }]],
        };
        assert!(matches!(
            accumulate_from_evector(&space, &native_inputs, 1),
            Err(GridError::BackendMismatch)
        ));
    }

    fn run_validation_padding_and_empty<F: Real>(client: &Client) {
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let mesh: Mesh<F, D1, D1> = interval_box(5, 1).build(client).unwrap();
        let sp = FunctionSpace::new(
            &mesh,
            ef(Family::Lagrange, 1, eq),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let u_vals: Vec<F> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .map(F::narrow)
            .collect();
        let u = DeviceBuffer::from_host(client, &u_vals).unwrap();

        // Padding lanes copy the block's last cell (cell 4 -> DOFs 4 and 5 -> values 5.0 and 6.0).
        let ev = gather_to_evector(&sp, &u, 1).unwrap();
        let ch = &ev.blocks[0][0];
        let data = ch.data.to_host().unwrap();
        let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
        assert_eq!(padded, VECTOR_PAD);
        assert_eq!(data[ch.num_cells - 1].widen(), 5.0);
        assert_eq!(data[padded + ch.num_cells - 1].widen(), 6.0);
        for c in ch.num_cells..padded {
            assert_eq!(
                data[c].widen().to_bits(),
                data[ch.num_cells - 1].widen().to_bits(),
                "k=0 pad lane {c}"
            );
            assert_eq!(
                data[padded + c].widen().to_bits(),
                data[padded + ch.num_cells - 1].widen().to_bits(),
                "k=1 pad lane {c}"
            );
        }

        // Validation error branches.
        assert!(matches!(
            gather_to_evector(&sp, &u, 0),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            gather_to_evector(&sp, &u, 3),
            Err(GridError::SpaceMismatch(_))
        ));
        let short = DeviceBuffer::from_host(client, &[F::narrow(0.0); 3]).unwrap();
        assert!(matches!(
            gather_to_evector(&sp, &short, 1),
            Err(GridError::LengthMismatch {
                expected: 6,
                found: 3
            })
        ));
        assert!(matches!(
            accumulate_from_evector(&sp, &ev, 0),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            accumulate_from_evector(&sp, &FunctionEVector { blocks: vec![] }, 1),
            Err(GridError::SpaceMismatch(_))
        ));
        let bad_first = FunctionEVector {
            blocks: vec![vec![QuadChunk {
                first_cell: 1,
                num_cells: 4,
                data: DeviceBuffer::<F>::zeros(client, 2 * VECTOR_PAD).unwrap(),
            }]],
        };
        assert!(matches!(
            accumulate_from_evector(&sp, &bad_first, 1),
            Err(GridError::SpaceMismatch(_))
        ));
        let bad_len = FunctionEVector {
            blocks: vec![vec![QuadChunk {
                first_cell: 0,
                num_cells: 5,
                data: DeviceBuffer::<F>::zeros(client, VECTOR_PAD).unwrap(),
            }]],
        };
        assert!(matches!(
            accumulate_from_evector(&sp, &bad_len, 1),
            Err(GridError::SpaceMismatch(_))
        ));
        let incomplete = FunctionEVector {
            blocks: vec![vec![QuadChunk {
                first_cell: 0,
                num_cells: 3,
                data: DeviceBuffer::<F>::zeros(client, 2 * VECTOR_PAD).unwrap(),
            }]],
        };
        assert!(matches!(
            accumulate_from_evector(&sp, &incomplete, 1),
            Err(GridError::SpaceMismatch(_))
        ));

        // Multi-word signs (dim = 54 -> 2 sign words per cell): exercises k >= 32 (word_off >= 1).
        let mut hex: Mesh<F, D3, D3> =
            with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 103)
                .build(client)
                .unwrap();
        hex.create_entities(1).unwrap();
        hex.create_entities(2).unwrap();
        let hex_n1 = FunctionSpace::new(
            &hex,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(hex_n1.dofmap(0).element.dim() > 32);
        let signs = hex_n1.dofmap(0).signs.as_ref().unwrap();
        let stride = signs.stride as usize;
        assert!(stride >= 2);
        let signs_host = signs.data.to_host().unwrap();
        assert!(
            signs_host
                .chunks_exact(stride)
                .any(|row| row[1..].iter().any(|&w| w != 0)),
            "expected at least one negative sign bit at k >= 32 (word offset >= 1)"
        );
        let mut seed = 0x5454_u64;
        check_adjoint(&hex_n1, 1, &mut seed, "hex_n1curl2_multiword_signs");

        // Empty mesh (0-cell block): gather returns empty chunks and accumulate returns empty L-vec.
        let empty: Mesh<F, D1, D1> = interval_box(4, 1).first_cells(0).build(client).unwrap();
        let sp_empty = FunctionSpace::new(
            &empty,
            ef(Family::Lagrange, 1, eq),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let u_empty = DeviceBuffer::<F>::from_host(client, &[]).unwrap();
        let ev_empty = gather_to_evector(&sp_empty, &u_empty, 1).unwrap();
        assert_eq!(ev_empty.blocks.len(), 1);
        assert!(ev_empty.blocks[0].is_empty());
        let l_empty = accumulate_from_evector(&sp_empty, &ev_empty, 1).unwrap();
        assert_eq!(l_empty.len(), 0);
    }

    #[test]
    fn gather_and_accumulate_validation_padding_and_empty_blocks() {
        let client = test_client();
        run_validation_padding_and_empty::<f32>(&client);
        if supports::<f64>(&client) {
            run_validation_padding_and_empty::<f64>(&client);
        }
    }

    /// M14 gate G6: verifies `narrow_segments` matches `slice::partition_point` across lengths
    /// `0..=65`, duplicate cell indices, chunk-spanning gaps and every vector size `N`.
    #[test]
    fn narrow_segments_matches_partition_point() {
        let client = cubecl_reference_client();
        let (mut offsets, mut cells) = (vec![0u32], Vec::<u32>::new());
        let mut push = |seg: &[u32]| {
            cells.extend_from_slice(seg);
            offsets.push(cells.len() as u32);
        };
        for seg in [
            &[][..],
            &[0],
            &[5],
            &[12],
            &[1, 10],
            &[4, 4],
            &[4, 7],
            &[0, 1, 10, 11],
            &[0, 2, 2, 2, 5, 5, 8],
            &[2, 2, 2, 2, 2],
        ] {
            push(seg);
        }
        for len in 0..=65usize {
            push(&(0..len).map(|i| ((i * 3) / 4) as u32).collect::<Vec<_>>());
        }
        let (num_dofs, last_entry) = (offsets.len() - 1, (cells.len() - 1) as u32);
        let off_dev = DeviceBuffer::from_host(&client, &offsets).unwrap();
        let cells_dev = DeviceBuffer::from_host(&client, &cells).unwrap();
        let sizes = vector_sizes(&client, size_of::<u32>());

        for (fc, ec) in [(0u32, 1u32), (2, 5), (4, 7), (5, 8), (8, 12), (0, 64)] {
            for &n in &sizes {
                let (out_lo, out_len, out_max) =
                    run_at_size(KernelKind::FunctionAccumulate, n, true, || {
                        let plan = tetraloma_device::LaunchPlan::elementwise(
                            &client,
                            KernelKind::FunctionAccumulate,
                            num_dofs,
                            size_of::<u32>(),
                            VECTOR_PAD,
                            2,
                        )
                        .unwrap();
                        let padded = plan.num_vectors as usize * plan.vector_size;
                        let out_lo = DeviceBuffer::<u32>::zeros(&client, padded).unwrap();
                        let out_len = DeviceBuffer::<u32>::zeros(&client, padded).unwrap();
                        let out_max =
                            DeviceBuffer::<u32>::zeros(&client, plan.num_vectors as usize).unwrap();
                        // SAFETY: `out_lo`/`out_len` hold `plan.num_vectors * plan.vector_size`
                        // u32s, `out_max` holds `plan.num_vectors` u32s, `off_dev` holds
                        // `num_dofs + 1` u32s, and `cells_dev` holds `last_entry + 1` u32s.
                        unsafe {
                            super::narrow_segments_probe_kernel::launch_unchecked(
                                client.as_cubecl().unwrap(),
                                plan.cube_count,
                                plan.cube_dim,
                                plan.vector_size,
                                off_dev.as_cubecl().unwrap().arg(),
                                cells_dev.as_cubecl().unwrap().arg(),
                                out_lo.as_cubecl().unwrap().vector_arg(plan.vector_size),
                                out_len.as_cubecl().unwrap().vector_arg(plan.vector_size),
                                out_max.as_cubecl().unwrap().arg(),
                                fc,
                                ec,
                                num_dofs as u32,
                                last_entry,
                                plan.num_vectors,
                                plan.items_per_unit,
                            );
                            tetraloma_device::native_exec::record_cubecl_launch();
                        }
                        (out_lo, out_len, out_max)
                    });
                let (got_lo, got_len, got_max) = (
                    out_lo.to_host().unwrap(),
                    out_len.to_host().unwrap(),
                    out_max.to_host().unwrap(),
                );
                for (v, &got_v_max) in got_max.iter().enumerate() {
                    let mut want_max = 0u32;
                    for lane in 0..n {
                        let d = v * n + lane;
                        if d >= num_dofs {
                            break;
                        }
                        let (lo, hi) = (offsets[d] as usize, offsets[d + 1] as usize);
                        let seg = &cells[lo..hi];
                        let want_lo = lo + seg.partition_point(|&c| c < fc);
                        let want_len = (lo + seg.partition_point(|&c| c < ec) - want_lo) as u32;
                        assert_eq!(got_len[d], want_len, "[{fc},{ec}) N={n} dof={d}");
                        if want_len > 0 {
                            assert_eq!(got_lo[d], want_lo as u32, "[{fc},{ec}) N={n} dof={d}");
                        }
                        want_max = want_max.max(want_len);
                    }
                    assert_eq!(got_v_max, want_max, "[{fc},{ec}) N={n} vec={v}");
                }
            }
        }
    }

    fn check_chunk_narrowing_regimes<F: Real>(client: &Client) {
        let p2 = ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Equispaced));
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 10, 1), 77)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        let sp_s = FunctionSpace::new(&tri, p2, Continuity::Continuous, &[]).unwrap();
        let sp_v = FunctionSpace::new(&tri, p2, Continuity::Continuous, &[3]).unwrap();
        let (offsets, cells) = (
            sp_v.transposed(0).offsets.to_host().unwrap(),
            sp_v.transposed(0).cells.to_host().unwrap(),
        );
        let num_cells = tri.cell_blocks()[0].index_map.num_local();
        let mut seen = [false; 7];
        for fc in (0..num_cells).step_by(VECTOR_PAD) {
            let ec = (fc + VECTOR_PAD).min(num_cells);
            for w in offsets.windows(2) {
                let seg = &cells[w[0] as usize..w[1] as usize];
                if let (Some(&c0), Some(&c1)) = (seg.first(), seg.last()) {
                    let (c0, c1) = (c0 as usize, c1 as usize);
                    let idx = if c1 < fc {
                        0
                    } else if c0 >= ec {
                        1
                    } else if c0 >= fc && c1 < ec {
                        2
                    } else if c0 < fc && c1 < ec {
                        3
                    } else if c0 >= fc {
                        4
                    } else if seg.iter().any(|&c| (fc..ec).contains(&(c as usize))) {
                        5
                    } else {
                        6
                    };
                    seen[idx] = true;
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "regimes: {seen:?}");

        for (sp, lbl) in [(&sp_s, "narrow_scalar"), (&sp_v, "narrow_vec3")] {
            for parts in [1, 2] {
                check_chunks_bitwise_n(sp, parts, num_cells.div_ceil(VECTOR_PAD), lbl);
            }
        }
    }

    /// M14 gate G6: verifies multi-chunk `FunctionAccumulate` exercises all 7 segment-narrowing
    /// regimes (including chunk-spanning gaps) on a real mesh and stays bitwise identical to 1 chunk
    /// for both scalar-width and strided (`block_shape = [3]`, real & complex) kernels.
    #[test]
    fn accumulate_chunk_narrowing_covers_all_regimes_and_matches_single_chunk() {
        let client = test_client();
        check_chunk_narrowing_regimes::<f32>(&client);
        if supports::<f64>(&client) {
            check_chunk_narrowing_regimes::<f64>(&client);
        }
    }

    /// Regression for PR #338 R3-1: a custom `DeviceGrid` that swaps `cell_blocks()` to a larger
    /// block after validation must not make `gather_to_evector_into` re-query `cell_blocks()` at
    /// dispatch time and read past the validated dofmap.
    #[test]
    fn gather_uses_validated_cell_count_for_changing_grid_view() {
        use std::cell::Cell;
        use tetraloma::CommDyn;
        use tetraloma_dims::Dim;
        use tetraloma_geometry::{EVector, GeometryBlock};
        use tetraloma_parallel::IndexMap;
        use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock, Result};

        use super::{alloc_evector, gather_to_evector_into};

        struct ChangingBlockGrid {
            small: Mesh<f32, D1, D1>,
            large: Mesh<f32, D1, D1>,
            calls: Cell<usize>,
            switch_at: Cell<usize>,
        }

        impl DeviceGrid for ChangingBlockGrid {
            type F = f32;
            type TD = D1;
            type GD = D1;
            fn client(&self) -> &Client {
                self.small.client()
            }
            fn comm(&self) -> &dyn CommDyn {
                self.small.comm()
            }
            fn cell_blocks(&self) -> &[CellBlock<D1>] {
                let n = self.calls.get();
                self.calls.set(n + 1);
                if n >= self.switch_at.get() {
                    self.large.cell_blocks()
                } else {
                    self.small.cell_blocks()
                }
            }
            fn geometry_block(&self, b: usize) -> &GeometryBlock<D1> {
                self.small.geometry_block(b)
            }
            fn nodes(&self) -> &DeviceBuffer<f32> {
                self.small.nodes()
            }
            fn origin(&self) -> <D1 as Dim>::Array<f64> {
                self.small.origin()
            }
            fn evector(&self, b: usize) -> Result<&EVector<f32>> {
                self.small.evector(b)
            }
            fn node_index_map(&self) -> &IndexMap {
                self.small.node_index_map()
            }
            fn vertex_index_map(&self) -> &IndexMap {
                self.small.vertex_index_map()
            }
            fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
                self.small.vertex_origin_ids()
            }
            fn entity_blocks(&self, dim: usize) -> Result<&[EntityBlock]> {
                self.small.entity_blocks(dim)
            }
            fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
                self.small.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                self.small.permutation_info(b)
            }
        }

        let client = test_client();
        let grid = ChangingBlockGrid {
            small: interval_box(8, 1).build(&client).unwrap(),
            large: interval_box(16, 1).build(&client).unwrap(),
            calls: Cell::new(0),
            switch_at: Cell::new(usize::MAX),
        };
        let p1 = ef(Family::Lagrange, 1, Variant::Nodal(NodeFamily::Equispaced));
        let space = FunctionSpace::new(&grid, p1, Continuity::Discontinuous, &[]).unwrap();
        let mut out = alloc_evector(&space, 1).unwrap();
        let coeffs: Vec<f32> = (0..space.index_map().num_local())
            .map(|d| 1.0 + d as f32 * 0.25)
            .collect();
        let l_vec = DeviceBuffer::from_host(&client, &coeffs).unwrap();

        // Switch `cell_blocks()` to the 16-cell block immediately after `gather_to_evector_into`
        // reads the block count (call 0) and validates block 0 (call 1).
        grid.calls.set(0);
        grid.switch_at.set(2);
        gather_to_evector_into(&space, &l_vec, 1, &mut out).unwrap();
        assert_eq!(
            grid.calls.get(),
            2,
            "gather_to_evector_into must not re-query cell_blocks() at dispatch time"
        );

        let got = out.blocks[0][0].data.to_host().unwrap();
        let dofs = space.dofmap(0).dofs.data.to_host().unwrap();
        let dim = space.dofmap(0).element.dim();
        assert_eq!(got.len(), dim * VECTOR_PAD);
        for c in 0..VECTOR_PAD {
            let src_c = c.min(7);
            for k in 0..dim {
                let want = coeffs[dofs[src_c * dim + k] as usize];
                assert_eq!(got[k * VECTOR_PAD + c].to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn gather_and_accumulate_failed_conversions_and_invalid_args_record_no_strategy() {
        use tetraloma_device::testing::{record_backend_launches, record_plans};
        use tetraloma_testing::cubecl_reference_client;

        let cubecl = cubecl_reference_client();
        let native = Client::cpu().unwrap();
        let mesh: Mesh<f32, D1, D1> = interval_box(4, 1).build(&cubecl).unwrap();
        let space = FunctionSpace::geometry(&mesh).unwrap();
        let num_cells = mesh.cell_blocks()[0].index_map.num_local();
        let num_dofs = space.index_map().num_local();
        let dim = space.dofmap(0).element.dim();

        // Gather failed conversion after planning (native buffer on CubeCL space).
        let native_lvec = DeviceBuffer::<f32>::zeros(&native, num_dofs).unwrap();
        let mut cubecl_chunks = super::alloc_evector_block(&space, 0, 1).unwrap();
        for strat in [Strategy::Direct, Strategy::Loops] {
            let (((res, plans), counts), ran) = hook::recording(|| {
                record_backend_launches(|| {
                    record_plans(|| {
                        hook::with(
                            FunctionStrategyFamily::FunctionGather,
                            StrategyOverride::Fixed(strat),
                            || {
                                super::launch_gather_block(
                                    &space,
                                    0,
                                    num_cells,
                                    &native_lvec,
                                    1,
                                    (num_dofs - 1) as u32,
                                    &mut cubecl_chunks,
                                )
                            },
                        )
                    })
                })
            });
            assert!(
                matches!(res, Err(GridError::UnsupportedBackend("CubeCL"))),
                "gather {strat:?}: {res:?}"
            );
            assert!(!plans.is_empty(), "gather {strat:?}: expected LaunchPlan");
            assert!(ran.is_empty(), "gather {strat:?}: recorded {ran:?}");
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }

        // Accumulate failed conversion after planning, both scalar-width (1) and strided (2).
        for width in [1usize, 2] {
            let native_e = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, dim * width * VECTOR_PAD).unwrap(),
            }];
            let mut cubecl_lvec = DeviceBuffer::<f32>::zeros(&cubecl, num_dofs * width).unwrap();
            let (((res, plans), counts), ran) = hook::recording(|| {
                record_backend_launches(|| {
                    record_plans(|| {
                        super::launch_accumulate_block(
                            &space,
                            0,
                            &native_e,
                            width,
                            num_cells,
                            &mut cubecl_lvec,
                        )
                    })
                })
            });
            assert!(
                matches!(res, Err(GridError::UnsupportedBackend("CubeCL"))),
                "accumulate width={width}: {res:?}"
            );
            assert!(
                !plans.is_empty(),
                "accumulate width={width}: expected LaunchPlan"
            );
            assert!(ran.is_empty(), "accumulate width={width}: recorded {ran:?}");
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }

        // Invalid launch arguments at validated entry points leave strategy and backend counts empty.
        let short_lvec = DeviceBuffer::<f32>::zeros(&cubecl, 1).unwrap();
        let mut out_lvec = DeviceBuffer::<f32>::zeros(&cubecl, num_dofs).unwrap();
        let ((res_g, counts_g), ran_g) = hook::recording(|| {
            record_backend_launches(|| gather_to_evector(&space, &short_lvec, 1))
        });
        assert!(matches!(res_g, Err(GridError::LengthMismatch { .. })));
        assert!(ran_g.is_empty());
        assert_eq!((counts_g.native, counts_g.cubecl), (0, 0));

        let ((res_a, counts_a), ran_a) = hook::recording(|| {
            record_backend_launches(|| {
                super::accumulate_owned_block_into(&space, 0, &[], 0, &mut out_lvec)
            })
        });
        assert!(matches!(res_a, Err(GridError::SpaceMismatch(_))));
        assert!(ran_a.is_empty());
        assert_eq!((counts_a.native, counts_a.cubecl), (0, 0));
    }
}
