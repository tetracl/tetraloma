//! Selection of the child cells of a submesh (ADR-0039, items 6, 7, 10 and 11): a mask over
//! the parent entities, per parent block a flag kernel, an exclusive scan, a count read and a
//! compaction, then the child vertex rows and origin ids.
//!
//! Children keep the parent's local order within a block. The parent's entities are
//! [owned | ghost] with ghosts by (owner rank, global index), and a child's global index grows
//! with its parent's on every owner, so the restriction of that order is the child order of
//! ADR-0039 item 6 for cells.

use std::sync::atomic::Ordering;

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::native_exec::{Access, NativePlan, atomic_u32_slice, borrow};
use tetraloma_device::{
    DeviceBuffer, DeviceStrided, ReduceOp, debug_assert_bindings, exclusive_scan, gather,
    histogram, reduce,
};
use tetraloma_dims::{CellType, TopoDim};
use tetraloma_parallel::{CommDyn, CommExt, IndexMap};
use tetraloma_topology::{FacetCells, GridError, Result, Topology};

use super::{fit, for_each_kept, id_words, origin_id, plan};
use crate::MeshTags;

/// The child cells of one child block, before the vertex compaction.
pub(crate) struct Selected {
    /// The child cell type.
    pub(crate) cell: CellType,
    /// The flat parent entity of each child, in child order.
    pub(crate) parents: DeviceBuffer<u32>,
    /// The number of owned children; they come first.
    pub(crate) num_owned: usize,
    /// The index map of the parent block and its first flat index: child cells inherit its
    /// ownership (ADR-0039, item 6).
    pub(crate) parent_map: IndexMap,
    pub(crate) parent_offset: usize,
    /// The child vertex rows, in parent local vertex indices.
    pub(crate) rows: DeviceStrided<u32>,
    /// The interleaved (hi ^ 0x8000_0000, lo) origin id of each child.
    pub(crate) origin_ids: DeviceBuffer<u32>,
    /// Facet children: the flat parent cell and the local facet index of each child.
    pub(crate) facet_of: Option<(DeviceBuffer<u32>, DeviceBuffer<u32>)>,
}

/// The facet mask of `boundary` (`tagged` = 0) or `facet_submesh` (`tagged` = 1):
/// `mask[f] = 1` for a facet with one owned cell globally (and, with tags, a non-zero
/// `tags[f]`); `status[f]` = 2 for a facet with more than two cells, 1 for a tagged facet with
/// two, else 0. Scalar.
#[cube(launch_unchecked)]
fn facet_mask_kernel(
    counts: &[u32],
    tags: &[u32],
    mask: &mut [u32],
    status: &mut [u32],
    len: u32,
    items_per_unit: u32,
    #[comptime] tagged: bool,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize {
            let c = counts[i];
            let mut t = 1u32;
            if tagged {
                t = u32::cast_from(tags[i] > 0);
            }
            mask[i] = u32::cast_from(c == 1) * t;
            let mut s = 0u32;
            if c > 2 {
                s = 2u32;
            } else if c == 2 {
                s = t * u32::cast_from(tagged);
            }
            status[i] = s;
        }
    }
}

/// `mask[i] = min(counts[i], 1)` for i < len.
#[cube(launch_unchecked)]
fn indicator_kernel(counts: &[u32], mask: &mut [u32], len: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize {
            mask[i] = min(counts[i], 1u32);
        }
    }
}

/// Per flat entity i < `num_entities`, a word that is non-zero where `tags` has an entry for i:
/// the number of entries, or 1 on the native CPU backend, where the result lives on `client`
/// whichever native client holds the tags.
///
/// # Errors
///
/// `TooLarge`; allocation and device errors.
pub(crate) fn tag_counts(
    client: &Client,
    tags: &MeshTags,
    num_entities: usize,
) -> Result<DeviceBuffer<u32>> {
    let bins = fit(num_entities)?;
    if !client.is_native_cpu() {
        return Ok(histogram(&tags.indices, bins)?);
    }
    let mut marks = DeviceBuffer::<u32>::zeros(client, num_entities)?;
    let len = tags.indices.len();
    if len > 0 && num_entities > 0 {
        let plan = NativePlan::scalar(client, len)?;
        let [indices, mut out] =
            borrow([Access::read(&tags.indices)?, Access::write(&mut marks)?])?;
        let indices = indices.slice::<u32>();
        let marks = atomic_u32_slice(&mut out.slice_mut()[..num_entities]);
        plan.for_each_range(len, plan.chunk_size(), |start, end| {
            // As the histogram, which drops indices past its bins.
            for mark in indices[start..end]
                .iter()
                .filter_map(|&i| marks.get(i as usize))
            {
                mark.store(1, Ordering::Relaxed);
            }
        });
    }
    Ok(marks)
}

/// The mask over `num_entities` flat entities of `tags`: 1 for an entity with any entry. Tags
/// of `edge_submesh` and `cell_submesh` (ADR-0039, items 3 and 4).
///
/// # Errors
///
/// `TooLarge`; allocation and device errors.
pub(crate) fn tag_mask(
    client: &Client,
    tags: &MeshTags,
    num_entities: usize,
) -> Result<DeviceBuffer<u32>> {
    let counts = tag_counts(client, tags, num_entities)?;
    if client.is_native_cpu() {
        return Ok(counts);
    }
    let client = counts.client();
    let mask = DeviceBuffer::<u32>::uninit(client, num_entities)?;
    if num_entities > 0 {
        let launch = plan(client, num_entities)?;
        debug_assert_bindings(client, 2);
        // SAFETY: the kernel reads counts[i] and writes mask[i] for i < num_entities, the
        // length of both.
        unsafe {
            indicator_kernel::launch_unchecked(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                launch.cube_count,
                launch.cube_dim,
                counts.as_cubecl()?.arg(),
                mask.as_cubecl()?.arg(),
                fit(num_entities)?,
                launch.items_per_unit,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }
    Ok(mask)
}

/// `flags[i] = mask[offset + i]` for i < len.
#[cube(launch_unchecked)]
fn block_flags_kernel(mask: &[u32], flags: &mut [u32], len: u32, offset: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize {
            flags[i] = mask[offset as usize + i];
        }
    }
}

/// `out = [pos[num_owned], pos[len]]`: the owned and total counts of an exclusive scan of
/// length len + 1. Unit 0 only.
#[cube(launch_unchecked)]
fn counts_kernel(pos: &[u32], out: &mut [u32], num_owned: u32, len: u32) {
    if ABSOLUTE_POS == 0 {
        out[0] = pos[num_owned as usize];
        out[1] = pos[len as usize];
    }
}

/// `out[pos[i]] = offset + i` where `flags[i] = 1`, for i < len.
#[cube(launch_unchecked)]
fn compact_kernel(
    flags: &[u32],
    pos: &[u32],
    out: &mut [u32],
    len: u32,
    offset: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize && flags[i] == 1 {
            out[pos[i] as usize] = offset + i as u32;
        }
    }
}

/// The rows of the children i < len whose parent cell lies in the parent block
/// `[cell_begin, cell_end)`: `out[i · k + j] = rows[(c − cell_begin) · stride + table[f · k
/// + j]]`, with c the parent cell, f the child's sub-entity code (the local facet for facet
/// children) and `table` the block's k entries per code (an uploaded closure node map).
/// Scalar.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn facet_rows_kernel(
    cells: &[u32],
    facets: &[u32],
    rows: &[u32],
    table: &[u32],
    out: &mut [u32],
    len: u32,
    k: u32,
    stride: u32,
    cell_begin: u32,
    cell_end: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize {
            let c = cells[i];
            if c >= cell_begin && c < cell_end {
                let base = (c - cell_begin) as usize * stride as usize;
                let f = facets[i] as usize;
                for j in 0..k as usize {
                    out[i * k as usize + j] = rows[base + table[f * k as usize + j] as usize];
                }
            }
        }
    }
}

/// The comptime table of [`facet_rows_comptime_kernel`]: k entries per sub-entity code.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RowTable {
    k: usize,
    entries: Vec<usize>,
}

/// [`facet_rows_kernel`] with the table `t` at comptime, for the reference-cell tables (the
/// facet vertex lists), which are not uploaded. Children whose code has no entry leave their
/// rows unwritten (unspecified). Scalar.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn facet_rows_comptime_kernel(
    cells: &[u32],
    facets: &[u32],
    rows: &[u32],
    out: &mut [u32],
    len: u32,
    stride: u32,
    cell_begin: u32,
    cell_end: u32,
    items_per_unit: u32,
    #[comptime] t: RowTable,
) {
    let k = t.k;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize {
            let c = cells[i];
            if c >= cell_begin && c < cell_end {
                let base = (c - cell_begin) as usize * stride as usize;
                let f = facets[i];
                #[unroll]
                for g in 0..comptime!(t.entries.len() / t.k) {
                    if f == comptime!(g as u32) {
                        #[unroll]
                        for j in 0..k {
                            out[i * k + j] = rows[base + comptime!(t.entries[g * t.k + j])];
                        }
                    }
                }
            }
        }
    }
}

/// The origin ids 8 · id(c) + f of the facet children i < len whose parent cell c lies in
/// `[cell_begin, cell_end)`, f being the local facet, with the parent block's interleaved ids
/// `ids`. On the biased high word w = hi + 2^31, 8 · id + f has the high word
/// 8w + 2^31 + (lo >> 29) (mod 2^32), and it fits i64 iff hi ∈ [−2^28, 2^28), that is
/// w ∈ [2^31 − 2^28, 2^31 + 2^28); otherwise `status[0]` is set to 1. Each child sets
/// `status[present]`, marking the parent block as present. Scalar.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_range_contains)] // no ranges in kernels
fn facet_ids_kernel(
    cells: &[u32],
    facets: &[u32],
    ids: &[u32],
    out: &mut [u32],
    status: &[Atomic<u32>],
    len: u32,
    cell_begin: u32,
    cell_end: u32,
    present: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let i = first + it;
        if i < len as usize {
            let c = cells[i];
            if c >= cell_begin && c < cell_end {
                let local = (c - cell_begin) as usize;
                let w = ids[2 * local];
                let lo = ids[2 * local + 1];
                if w < 1879048192u32 || w >= 2415919104u32 {
                    status[0].store(1u32);
                }
                status[present as usize].store(1u32);
                out[2 * i] = (w << 3u32) + 2147483648u32 + (lo >> 29u32);
                out[2 * i + 1] = (lo << 3u32) | facets[i];
            }
        }
    }
}

/// The facet mask of `facet_cells` and the agreed errors of ADR-0039 item 11: `NonManifold`
/// if any facet has more than two cells globally, else `InteriorFacet` if a tagged facet
/// (`tagged[f]` > 0) has two. `tagged = None` selects every boundary facet. One read of the
/// local status, combined by `comm.max`. Collective.
pub(crate) fn facet_mask(
    comm: &dyn CommDyn,
    facet_cells: &FacetCells,
    tagged: Option<&DeviceBuffer<u32>>,
) -> Result<DeviceBuffer<u32>> {
    let counts = &facet_cells.counts;
    let client = counts.client();
    let n = counts.len();
    let mut mask = DeviceBuffer::<u32>::zeros(client, n)?;
    let mut status = DeviceBuffer::<u32>::zeros(client, n)?;
    if n > 0 {
        if client.is_native_cpu() {
            let plan = NativePlan::scalar(client, n)?;
            let [counts, tags, mut mask, mut status] = borrow([
                Access::read(counts)?,
                Access::read(tagged.unwrap_or(counts))?,
                Access::write(&mut mask)?,
                Access::write(&mut status)?,
            ])?;
            let counts = counts.slice::<u32>();
            let tags = tagged.map(|_| tags.slice::<u32>());
            plan.for_each_slices_mut(
                [
                    &mut mask.slice_mut::<u32>()[..n],
                    &mut status.slice_mut::<u32>()[..n],
                ],
                |start, [mask, status]| {
                    for (i, (mask, status)) in mask.iter_mut().zip(status.iter_mut()).enumerate() {
                        let count = counts[start + i];
                        let tag = tags.map(|t| t[start + i] > 0);
                        *mask = u32::from(count == 1 && tag.unwrap_or(true));
                        *status = match count {
                            0 | 1 => 0,
                            2 => u32::from(tag.unwrap_or(false)),
                            _ => 2,
                        };
                    }
                },
            );
        } else {
            let launch = plan(client, n)?;
            debug_assert_bindings(client, 4);
            // SAFETY: the kernel reads counts[i] and tags[i] (tagged[i] when given, else counts
            // again; both hold n words) and writes mask[i] and status[i] for i < n, their length.
            unsafe {
                facet_mask_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    launch.cube_count,
                    launch.cube_dim,
                    counts.as_cubecl()?.arg(),
                    tagged.unwrap_or(counts).as_cubecl()?.arg(),
                    mask.as_cubecl()?.arg(),
                    status.as_cubecl()?.arg(),
                    fit(n)?,
                    launch.items_per_unit,
                    tagged.is_some(),
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    // The agreed NonManifold and InteriorFacet flags (design "Conventions", ADR-0039 item 18).
    let local = if n > 0 {
        reduce(&status, ReduceOp::Max)?.to_host()?[0]
    } else {
        0
    };
    match comm.max(local) {
        0 => Ok(mask),
        1 => Err(GridError::InteriorFacet),
        _ => Err(GridError::NonManifold),
    }
}

/// One parent block for [`select`]: its first flat index and its index map.
pub(crate) struct ParentBlock<'a> {
    pub(crate) cell: CellType,
    pub(crate) offset: usize,
    pub(crate) index_map: &'a IndexMap,
}

/// The masked entities of one parent block.
pub(crate) struct Chosen {
    /// The parent block's position in the list given to [`select`].
    pub(crate) block: usize,
    pub(crate) cell: CellType,
    /// The flat parent indices, in parent local order.
    pub(crate) parents: DeviceBuffer<u32>,
    /// The number of owned parents; they come first.
    pub(crate) num_owned: usize,
    /// The parent block's index map and first flat index.
    pub(crate) parent_map: IndexMap,
    pub(crate) parent_offset: usize,
}

/// The masked entities of each parent block with a non-zero global count, the same list on
/// every rank (ADR-0039, item 10). On more than one rank a ghost entity takes its owner's mask
/// entry (a forward scatter over the block's index map), so that every ghost child has its
/// parent selected on the owner. One count read per block (owned and total); collective.
pub(crate) fn select(
    comm: &dyn CommDyn,
    mask: &DeviceBuffer<u32>,
    blocks: &[ParentBlock<'_>],
) -> Result<Vec<Chosen>> {
    let client = mask.client();
    let mut out = Vec::new();
    for (b, block) in blocks.iter().enumerate() {
        let n = block.index_map.num_local();
        let num_owned = block.index_map.num_owned();
        let (owned, total, parents) = if n == 0 {
            if comm.size() > 1 {
                block
                    .index_map
                    .scatterer(client, 1)?
                    .forward(&mut DeviceBuffer::<u32>::uninit(client, 0)?)?;
            }
            (0, 0, DeviceBuffer::<u32>::uninit(client, 0)?)
        } else {
            let mut flags = DeviceBuffer::<u32>::uninit(client, n)?;
            if client.is_native_cpu() {
                let plan = NativePlan::scalar(client, n)?;
                let [mask, mut out] = borrow([Access::read(mask)?, Access::write(&mut flags)?])?;
                let mask = &mask.slice::<u32>()[block.offset..];
                plan.for_each_mut(&mut out.slice_mut::<u32>()[..n], |start, chunk| {
                    chunk.copy_from_slice(&mask[start..][..chunk.len()]);
                });
            } else {
                let launch = plan(client, n)?;
                debug_assert_bindings(client, 2);
                // SAFETY: the kernel reads mask[offset + i] < offset + n ≤ mask.len() (the blocks
                // tile the flat entities) and writes flags[i] for i < n, its length.
                unsafe {
                    block_flags_kernel::launch_unchecked(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        launch.cube_count,
                        launch.cube_dim,
                        mask.as_cubecl()?.arg(),
                        flags.as_cubecl()?.arg(),
                        fit(n)?,
                        fit(block.offset)?,
                        launch.items_per_unit,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            if comm.size() > 1 {
                block.index_map.scatterer(client, 1)?.forward(&mut flags)?;
            }
            let pos = exclusive_scan(&flags)?;
            let (owned, total) = if client.is_native_cpu() {
                fit(block.offset + n)?;
                let [pos] = borrow([Access::read(&pos)?])?;
                let pos = pos.slice::<u32>();
                (pos[num_owned] as usize, pos[n] as usize)
            } else {
                let counts = DeviceBuffer::<u32>::uninit(client, 2)?;
                let one = plan(client, 1)?;
                debug_assert_bindings(client, 2);
                // SAFETY: one unit reads pos[num_owned] and pos[n], within its n + 1 words, and
                // writes the two words of `counts`.
                unsafe {
                    counts_kernel::launch_unchecked(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        one.cube_count,
                        one.cube_dim,
                        pos.as_cubecl()?.arg(),
                        counts.as_cubecl()?.arg(),
                        fit(num_owned)?,
                        fit(n)?,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
                // The per-block count read of compaction (design "Conventions", ADR-0039 item 18).
                let c = counts.to_host()?;
                (c[0] as usize, c[1] as usize)
            };
            let mut parents = DeviceBuffer::<u32>::uninit(client, total)?;
            if total > 0 {
                if client.is_native_cpu() {
                    let plan = NativePlan::scalar(client, n)?;
                    let [pos, mut out] =
                        borrow([Access::read(&pos)?, Access::write(&mut parents)?])?;
                    let offset = block.offset;
                    let out = &mut out.slice_mut::<u32>()[..total];
                    for_each_kept(&plan, &pos.slice::<u32>()[..n + 1], out, 1, |i, parent| {
                        parent[0] = (offset + i) as u32;
                    });
                } else {
                    let launch = plan(client, n)?;
                    debug_assert_bindings(client, 3);
                    // SAFETY: the kernel reads flags[i] and pos[i] for i < n and writes
                    // parents[pos[i]] for flagged i, where pos[i] < pos[n] = total, its length.
                    unsafe {
                        compact_kernel::launch_unchecked(
                            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                            launch.cube_count,
                            launch.cube_dim,
                            flags.as_cubecl()?.arg(),
                            pos.as_cubecl()?.arg(),
                            parents.as_cubecl()?.arg(),
                            fit(n)?,
                            fit(block.offset)?,
                            launch.items_per_unit,
                        );
                        tetraloma_device::native_exec::record_cubecl_launch();
                    }
                }
            }
            (owned, total, parents)
        };
        if comm.sum(total as u64) > 0 {
            out.push(Chosen {
                block: b,
                cell: block.cell,
                parents,
                num_owned: owned,
                parent_map: block.index_map.clone(),
                parent_offset: block.offset,
            });
        }
    }
    Ok(out)
}

/// One parent cell block for [`restrict_rows`].
pub(super) struct RowSource<'a> {
    /// The block's rows (vertex rows or dofmap).
    pub(super) rows: &'a DeviceStrided<u32>,
    /// The block's local cell count.
    pub(super) num_local: usize,
    /// k entries per sub-entity code of the block's cell type (per facet for facet children);
    /// `None` if no child has a parent cell in the block.
    pub(super) table: Option<&'a [u32]>,
}

/// How [`restrict_rows`] gives the tables to its kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tables {
    /// Uploaded: the closure node maps (design "Conventions", ADR-0039 item 18).
    Upload,
    /// At comptime: the reference-cell tables, such as the facet vertex lists.
    Comptime,
}

/// The rows of the children with parent cells `cells` and sub-entity codes `facets` (local
/// facets for facet children) restricted from the parent blocks' rows: for the block b holding
/// cell c, entry j of child i is `rows_b[(c − begin_b) · stride_b + table_b[f · k + j]]`.
/// Children whose block has no table keep unspecified rows.
pub(super) fn restrict_rows(
    cells: &DeviceBuffer<u32>,
    facets: &DeviceBuffer<u32>,
    blocks: &[RowSource<'_>],
    k: usize,
    tables: Tables,
) -> Result<DeviceBuffer<u32>> {
    let client = cells.client();
    let n = cells.len();
    let mut out =
        DeviceBuffer::<u32>::uninit(client, n.checked_mul(k).ok_or(GridError::TooLarge)?)?;
    fit(out.len())?;
    let mut cell_begin = 0usize;
    for b in blocks {
        let (rows, num_local) = (b.rows, b.num_local);
        let cell_end = cell_begin + num_local;
        if let Some(table) = b.table
            && n > 0
            && num_local > 0
        {
            if client.is_native_cpu() {
                fit(cell_end)?;
                let plan = NativePlan::scalar(client, n)?;
                let [cells, facets, src, mut dst] = borrow([
                    Access::read(cells)?,
                    Access::read(facets)?,
                    Access::read(&rows.data)?,
                    Access::write(&mut out)?,
                ])?;
                let (cells, facets) = (cells.slice::<u32>(), facets.slice::<u32>());
                let (src, stride) = (src.slice::<u32>(), rows.stride as usize);
                plan.for_each_row(&mut dst.slice_mut::<u32>()[..n * k], k, |i, row| {
                    let c = cells[i] as usize;
                    if (cell_begin..cell_end).contains(&c) {
                        let cell = &src[(c - cell_begin) * stride..][..stride];
                        let entries = &table[facets[i] as usize * k..][..k];
                        for (x, &e) in row.iter_mut().zip(entries) {
                            *x = cell[e as usize];
                        }
                    }
                });
                cell_begin = cell_end;
                continue;
            }
            let launch = plan(client, n)?;
            match tables {
                Tables::Upload => {
                    // The upload of a closure node map (design "Conventions", ADR-0039 item 18).
                    let table = DeviceBuffer::from_host(client, table)?;
                    debug_assert_bindings(client, 5);
                    // SAFETY: children i < n read cells[i] and facets[i] (n words each);
                    // those with a cell c in [cell_begin, cell_end) read the block's row
                    // c − cell_begin, at most stride words from (c − cell_begin) · stride <
                    // rows.len(), at the positions table[f · k + j] < stride (f below the
                    // block's code count, the table holds k per code), and write
                    // out[i · k + j] < n · k, its length.
                    unsafe {
                        facet_rows_kernel::launch_unchecked(
                            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                            launch.cube_count,
                            launch.cube_dim,
                            cells.as_cubecl()?.arg(),
                            facets.as_cubecl()?.arg(),
                            rows.data.as_cubecl()?.arg(),
                            table.as_cubecl()?.arg(),
                            out.as_cubecl()?.arg(),
                            fit(n)?,
                            fit(k)?,
                            rows.stride,
                            fit(cell_begin)?,
                            fit(cell_end)?,
                            launch.items_per_unit,
                        );
                        tetraloma_device::native_exec::record_cubecl_launch();
                    }
                }
                Tables::Comptime => {
                    let t = RowTable {
                        k,
                        entries: table.iter().map(|&e| e as usize).collect(),
                    };
                    debug_assert_bindings(client, 4);
                    // SAFETY: children i < n read cells[i] and facets[i] (n words each);
                    // those with a cell c in [cell_begin, cell_end) and a code f in the table
                    // read the block's row c − cell_begin, at most stride words from
                    // (c − cell_begin) · stride < rows.len(), at the positions
                    // t[f · k + j] < stride, and write out[i · k + j] < n · k, its length.
                    unsafe {
                        facet_rows_comptime_kernel::launch_unchecked(
                            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                            launch.cube_count,
                            launch.cube_dim,
                            cells.as_cubecl()?.arg(),
                            facets.as_cubecl()?.arg(),
                            rows.data.as_cubecl()?.arg(),
                            out.as_cubecl()?.arg(),
                            fit(n)?,
                            rows.stride,
                            fit(cell_begin)?,
                            fit(cell_end)?,
                            launch.items_per_unit,
                            t,
                        );
                        tetraloma_device::native_exec::record_cubecl_launch();
                    }
                }
            }
        }
        cell_begin = cell_end;
    }
    Ok(out)
}

/// The facet children of the selected facets `chosen` (flat facet indices, one child block):
/// their parent cell and local facet from `facet_cells`, their vertex rows in
/// the parent cell's local facet order (ADR-0039, item 8) and their origin ids
/// 8 · id(parent cell) + local facet (item 7). Also returns whether an origin id overflowed
/// i64, and which parent cell blocks hold a parent cell (for the element check of item 8),
/// read together with the overflow flag.
pub(crate) fn facet_children<TD: TopoDim>(
    topology: &Topology<TD>,
    facet_cells: &FacetCells,
    chosen: Chosen,
) -> Result<(Selected, bool, Vec<bool>)> {
    let Chosen {
        cell,
        parents,
        num_owned,
        parent_map,
        parent_offset,
        ..
    } = chosen;
    let client = topology.client();
    let n = parents.len();
    let cells = gather(&facet_cells.cell, &parents)?;
    let facets = gather(&facet_cells.local_facet, &parents)?;
    let k = tetraloma_refcell::num_sub_entities(cell, 0);
    let tables: Vec<Vec<u32>> = topology
        .cell_blocks()
        .iter()
        .map(|b| facet_vertex_table(b.cell.into(), cell, k))
        .collect();
    let blocks: Vec<_> = topology
        .cell_blocks()
        .iter()
        .zip(&tables)
        .map(|(b, t)| RowSource {
            rows: &b.vertices,
            num_local: b.index_map.num_local(),
            table: Some(&t[..]),
        })
        .collect();
    let rows = restrict_rows(&cells, &facets, &blocks, k, Tables::Comptime)?;
    let mut origin_ids =
        DeviceBuffer::<u32>::uninit(client, n.checked_mul(2).ok_or(GridError::TooLarge)?)?;
    fit(origin_ids.len())?;
    let num_blocks = topology.cell_blocks().len();
    // Word 0: overflow; word 1 + b: a child has its parent cell in block b.
    let mut status = DeviceBuffer::<u32>::zeros(client, 1 + num_blocks)?;
    let mut cell_begin = 0usize;
    for (b, block) in topology.cell_blocks().iter().enumerate() {
        let cell_end = cell_begin + block.index_map.num_local();
        if n > 0 && cell_end > cell_begin {
            if client.is_native_cpu() {
                fit(cell_end)?;
                let plan = NativePlan::scalar(client, n)?;
                let [cells, facets, ids, mut out, mut status] = borrow([
                    Access::read(&cells)?,
                    Access::read(&facets)?,
                    Access::read(&block.origin_ids)?,
                    Access::write(&mut origin_ids)?,
                    Access::write(&mut status)?,
                ])?;
                let (cells, facets) = (cells.slice::<u32>(), facets.slice::<u32>());
                let ids = ids.slice::<u32>();
                let status = atomic_u32_slice(&mut status.slice_mut()[..1 + num_blocks]);
                plan.for_each_row(&mut out.slice_mut::<u32>()[..2 * n], 2, |i, row| {
                    let c = cells[i] as usize;
                    if (cell_begin..cell_end).contains(&c) {
                        let id = origin_id(&ids[2 * (c - cell_begin)..][..2]);
                        // 8 · id + f fits i64 exactly if 8 · id does.
                        if id.checked_mul(8).is_none() {
                            status[0].store(1, Ordering::Relaxed);
                        }
                        status[1 + b].store(1, Ordering::Relaxed);
                        row.copy_from_slice(&id_words((id << 3) | i64::from(facets[i])));
                    }
                });
            } else {
                let launch = plan(client, n)?;
                debug_assert_bindings(client, 5);
                // SAFETY: children i < n read cells[i] and facets[i] (n words each); those with a
                // cell c in [cell_begin, cell_end) read words 2(c − cell_begin) and
                // 2(c − cell_begin) + 1 of the block's two words per cell, write out[2i] and
                // out[2i + 1] < 2n, its length, and status words 0 and 1 + b < 1 + num_blocks.
                unsafe {
                    facet_ids_kernel::launch_unchecked(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        launch.cube_count,
                        launch.cube_dim,
                        cells.as_cubecl()?.arg(),
                        facets.as_cubecl()?.arg(),
                        block.origin_ids.as_cubecl()?.arg(),
                        origin_ids.as_cubecl()?.arg(),
                        status.as_cubecl()?.arg(),
                        fit(n)?,
                        fit(cell_begin)?,
                        fit(cell_end)?,
                        fit(1 + b)?,
                        launch.items_per_unit,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
        }
        cell_begin = cell_end;
    }
    // The agreed TooLarge flag, with the parent blocks present for the agreed element check
    // (design "Conventions", ADR-0039 items 8 and 18); the caller agrees both.
    let (overflowed, present) = if n > 0 {
        let s = status.to_host()?;
        (s[0] != 0, s[1..].iter().map(|&w| w != 0).collect())
    } else {
        (false, vec![false; num_blocks])
    };
    Ok((
        Selected {
            cell,
            parents,
            num_owned,
            parent_map,
            parent_offset,
            rows: DeviceStrided {
                data: rows,
                stride: fit(k)?,
            },
            origin_ids,
            facet_of: Some((cells, facets)),
        },
        overflowed,
        present,
    ))
}

/// The facet vertex lists of `parent` for facets of type `child`, `k` per facet; facets of
/// another type hold `k` zeros.
fn facet_vertex_table(parent: CellType, child: CellType, k: usize) -> Vec<u32> {
    let tdim = tetraloma_refcell::tdim(parent);
    let mut table = Vec::new();
    for (f, &t) in tetraloma_refcell::sub_entity_types(parent, tdim - 1)
        .iter()
        .enumerate()
    {
        if t == child {
            table.extend(
                tetraloma_refcell::sub_entities(parent, tdim - 1)[f]
                    .iter()
                    .map(|&v| v as u32),
            );
        } else {
            table.extend(std::iter::repeat_n(0u32, k));
        }
    }
    table
}
