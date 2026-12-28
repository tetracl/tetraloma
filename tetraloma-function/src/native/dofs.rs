//! Integer kernels: degrees of freedom, the transposed dofmap and the writer bits.
//!
//! Each function does the work of the CubeCL kernel it is named after and gives the same integers.

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::{Client, DeviceBuffer, DeviceStrided, Real};
use tetraloma_topology::Result;

use crate::transpose::{SIGN_BIT_SHIFT, SLOT_INDEX_MASK};

/// `out[i] = f(i)` for `i < len`.
fn fill_with(
    client: &Client,
    out: &DeviceBuffer<u32>,
    len: usize,
    f: impl Fn(usize) -> u32 + Sync,
) -> Result<()> {
    let plan = NativePlan::scalar(client, len)?;
    let mut out = out.share();
    let [mut out] = borrow([Access::write(&mut out)?])?;
    plan.for_each_row(&mut out.slice_mut::<u32>()[..len], 1, |i, x| x[0] = f(i));
    Ok(())
}

/// The first number of item `i`: owned items first, then ghosts, each with a base of its own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Numbering {
    pub(crate) num_owned: u32,
    pub(crate) owned_base: u32,
    pub(crate) ghost_base: u32,
}

impl Numbering {
    /// The number of entry 0 of item `i`, with `width` entries per item.
    fn first(self, i: u32, width: u32) -> u32 {
        if i < self.num_owned {
            self.owned_base + i * width
        } else {
            self.ghost_base + (i - self.num_owned) * width
        }
    }
}

/// Discontinuous dofs: `len` entries, numbered in order.
pub(crate) fn fill_dg_dofs(
    client: &Client,
    out: &DeviceBuffer<u32>,
    len: usize,
    entries: Numbering,
) -> Result<()> {
    fill_with(client, out, len, |i| entries.first(i as u32, 1))
}

/// The entity of a cell whose dofs a [`DofRecord`] numbers.
pub(crate) enum DofSource<'a> {
    /// Column `column` of a cells × entities table, less `offset`. The three or one bits of the
    /// cell's permutation word from `shift` on select the row of `permutations`, whose entries
    /// pack an index and a sign.
    Entity {
        table: &'a DeviceStrided<u32>,
        column: usize,
        offset: u32,
        shift: u32,
        mask: u32,
        permutations: &'a [u32],
    },
    /// The cell itself.
    Cell,
}

/// The slots of a cell that belong to one of its sub-entities, and their numbers.
pub(crate) struct DofRecord<'a> {
    pub(crate) source: DofSource<'a>,
    pub(crate) slots: &'a [u32],
    pub(crate) numbering: Numbering,
}

/// Continuous dofs, `dim` per cell, and the sign bits, `signs_stride` words per cell.
pub(crate) fn fill_continuous_dofs(
    client: &Client,
    records: &[DofRecord<'_>],
    permutation_info: Option<&DeviceBuffer<u32>>,
    dofs: (&DeviceBuffer<u32>, usize),
    signs: Option<(&DeviceBuffer<u32>, usize)>,
    num_cells: usize,
) -> Result<()> {
    let dim = dofs.1;
    if num_cells == 0 || dim == 0 {
        return Ok(());
    }
    // Every input lock at once would need a fixed count, so hold one guard per table.
    let mut tables = Vec::with_capacity(records.len());
    for record in records {
        tables.push(match &record.source {
            DofSource::Entity { table, .. } => {
                let [guard] = borrow([Access::read(&table.data)?])?;
                Some(guard)
            }
            DofSource::Cell => None,
        });
    }
    let words = match permutation_info {
        Some(info) => {
            let [guard] = borrow([Access::read(info)?])?;
            Some(guard)
        }
        None => None,
    };
    let tables: Vec<&[u32]> = tables
        .iter()
        .map(|t| t.as_ref().map_or(&[][..], |t| t.slice::<u32>()))
        .collect();
    let words = words.as_ref().map(|w| w.slice::<u32>());
    // The entity of the record in cell `c`, and its packed permutation (none: the identity).
    let entity = |r: usize, c: usize| -> (u32, Option<&[u32]>) {
        match &records[r].source {
            DofSource::Cell => (c as u32, None),
            DofSource::Entity {
                table,
                column,
                offset,
                shift,
                mask,
                permutations,
            } => {
                let e = tables[r][c * table.stride as usize + column] - offset;
                let k = records[r].slots.len();
                let row = words
                    .filter(|_| !permutations.is_empty())
                    .map(|w| (w[c] >> shift & mask) as usize * k);
                (e, row.map(|row| &permutations[row..row + k]))
            }
        }
    };

    let plan = NativePlan::scalar(client, num_cells)?;
    let mut out = dofs.0.share();
    let [mut out] = borrow([Access::write(&mut out)?])?;
    plan.for_each_row(
        &mut out.slice_mut::<u32>()[..num_cells * dim],
        dim,
        |c, row| {
            for (r, record) in records.iter().enumerate() {
                let (e, permutation) = entity(r, c);
                let first = record.numbering.first(e, record.slots.len() as u32);
                for (i, &slot) in record.slots.iter().enumerate() {
                    let p = permutation.map_or(i as u32, |p| p[i] & SLOT_INDEX_MASK);
                    row[slot as usize] = first + p;
                }
            }
        },
    );
    if let Some((signs, stride)) = signs {
        let plan = NativePlan::scalar(client, num_cells)?;
        let mut out = signs.share();
        let [mut out] = borrow([Access::write(&mut out)?])?;
        plan.for_each_row(
            &mut out.slice_mut::<u32>()[..num_cells * stride],
            stride,
            |c, row| {
                for (r, record) in records.iter().enumerate() {
                    let Some(permutation) = entity(r, c).1 else {
                        continue;
                    };
                    for (&slot, packed) in record.slots.iter().zip(permutation) {
                        row[slot as usize / 32] |= (packed >> SIGN_BIT_SHIFT) << (slot % 32);
                    }
                }
            },
        );
    }
    Ok(())
}

/// Sort keys (the dof) and payload (the entry) of every entry of a dofmap.
pub(crate) fn pack_dof_entries(
    client: &Client,
    dofs: &DeviceStrided<u32>,
    keys: &DeviceBuffer<u32>,
    payload: &DeviceBuffer<u32>,
    num_entries: usize,
    dim: usize,
) -> Result<()> {
    let stride = dofs.stride as usize;
    {
        let [dofs] = borrow([Access::read(&dofs.data)?])?;
        let dofs = dofs.slice::<u32>();
        fill_with(client, keys, num_entries, |i| {
            dofs[i / dim * stride + i % dim]
        })?;
    }
    fill_with(client, payload, num_entries, |i| i as u32)
}

/// The first `len` words of `src`.
pub(crate) fn copy_prefix(
    client: &Client,
    src: &DeviceBuffer<u32>,
    dst: &DeviceBuffer<u32>,
    len: usize,
) -> Result<()> {
    let [src] = borrow([Access::read(src)?])?;
    let src = src.slice::<u32>();
    fill_with(client, dst, len, |i| src[i])
}

/// Cells and signed slots of the sorted entries.
pub(crate) fn unpack_transposed(
    client: &Client,
    entries: &DeviceBuffer<u32>,
    signs: Option<&DeviceStrided<u32>>,
    cells: &DeviceBuffer<u32>,
    slots: &DeviceBuffer<u32>,
    num_entries: usize,
    dim: usize,
) -> Result<()> {
    let [entries] = borrow([Access::read(entries)?])?;
    let entries = entries.slice::<u32>();
    fill_with(client, cells, num_entries, |i| entries[i] / dim as u32)?;
    let split = |i: usize| (entries[i] as usize / dim, entries[i] as usize % dim);
    match signs {
        None => fill_with(client, slots, num_entries, |i| split(i).1 as u32),
        Some(signs) => {
            let stride = signs.stride as usize;
            let [signs] = borrow([Access::read(&signs.data)?])?;
            let signs = signs.slice::<u32>();
            fill_with(client, slots, num_entries, |i| {
                let (c, k) = split(i);
                let sign = signs[c * stride + k / 32] >> (k % 32) & 1;
                k as u32 | sign << SIGN_BIT_SHIFT
            })
        }
    }
}

/// The writer rank of every entry of a transposed dofmap: `cells` numbers the entries of a cell.
pub(crate) fn writer_ranks(
    client: &Client,
    transposed: &crate::transpose::TransposedBlock,
    ranks: &DeviceBuffer<u32>,
    num_entries: usize,
    dim: usize,
    cells: Numbering,
) -> Result<()> {
    let [c, k] = borrow([
        Access::read(&transposed.cells)?,
        Access::read(&transposed.slots)?,
    ])?;
    let (c, k) = (c.slice::<u32>(), k.slice::<u32>());
    fill_with(client, ranks, num_entries, |i| {
        cells.first(c[i], dim as u32) + (k[i] & SLOT_INDEX_MASK)
    })
}

/// `acc[i] = min(acc[i], rhs[i])` for `i < len`.
pub(crate) fn min_inplace(
    client: &Client,
    acc: &DeviceBuffer<u32>,
    rhs: &DeviceBuffer<u32>,
    len: usize,
) -> Result<()> {
    let plan = NativePlan::scalar(client, len)?;
    let mut acc = acc.share();
    let [mut acc, rhs] = borrow([Access::write(&mut acc)?, Access::read(rhs)?])?;
    let rhs = rhs.slice::<u32>();
    plan.for_each_row(&mut acc.slice_mut::<u32>()[..len], 1, |i, x| {
        x[0] = x[0].min(rhs[i]);
    });
    Ok(())
}

/// The writer bits of a block: slot k of cell c writes its owned dof if it has the least rank.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_writers(
    client: &Client,
    dofs: &DeviceStrided<u32>,
    min_ranks: &DeviceBuffer<u32>,
    out: &DeviceBuffer<u32>,
    total_words: usize,
    dim: usize,
    num_owned_dofs: u32,
    cells: Numbering,
) -> Result<()> {
    let (stride, words) = (dofs.stride as usize, dim.div_ceil(32));
    let [dofs, min_ranks] = borrow([Access::read(&dofs.data)?, Access::read(min_ranks)?])?;
    let (dofs, min_ranks) = (dofs.slice::<u32>(), min_ranks.slice::<u32>());
    fill_with(client, out, total_words, |i| {
        let (c, start) = (i / words, i % words * 32);
        let first = cells.first(c as u32, dim as u32);
        let row = &dofs[c * stride..][..dim];
        let mut mask = 0;
        for (bit, &dof) in row[start..dim.min(start + 32)].iter().enumerate() {
            let writes =
                dof < num_owned_dofs && min_ranks[dof as usize] == first + (start + bit) as u32;
            mask |= u32::from(writes) << bit;
        }
        mask
    })
}

/// Zeroes `values[start..start + count]`.
pub(crate) fn zero_tail<F: Real>(
    values: &mut DeviceBuffer<F>,
    start: usize,
    count: usize,
) -> Result<()> {
    let plan = NativePlan::scalar(values.client(), count)?;
    let [mut values] = borrow([Access::write(values)?])?;
    let tail = &mut values.slice_mut::<F>()[start..start + count];
    plan.for_each_mut(tail, |_, tail| tail.fill(F::narrow(0.0)));
    Ok(())
}
