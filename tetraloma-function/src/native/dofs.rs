//! Integer kernels: degrees of freedom, the transposed dofmap and the writer bits.
//!
//! Each function does the work of the CubeCL kernel it is named after and gives the same integers.

use tetraloma_device::native_exec::{Access, NativePlan, borrow};
use tetraloma_device::{Client, DeviceBuffer, DeviceStrided, Real};
use tetraloma_topology::Result;

use crate::transpose::{SIGN_BIT_SHIFT, SLOT_INDEX_MASK};

/// The most inputs of a kernel here: the vertices, edges and faces of the cells and their
/// permutation words.
const MAX_INPUTS: usize = 4;

/// Runs `f(x, i, row)` for the rows `i < rows` of `width` words of `out`, where `x[j]` is the
/// input `inputs[j]`, empty from the last one on. One lock request takes every buffer.
fn fill_rows(
    client: &Client,
    inputs: &[&DeviceBuffer<u32>],
    out: &DeviceBuffer<u32>,
    [rows, width]: [usize; 2],
    f: impl Fn(&[&[u32]; MAX_INPUTS], usize, &mut [u32]) + Sync,
) -> Result<()> {
    assert!(inputs.len() <= MAX_INPUTS, "too many inputs");
    let plan = NativePlan::scalar(client, rows)?;
    let mut target = out.share();
    let mut x: [&[u32]; MAX_INPUTS] = [&[]; MAX_INPUTS];
    let Some(&first) = inputs.first() else {
        let [mut out] = borrow([Access::write(&mut target)?])?;
        let out = &mut out.slice_mut::<u32>()[..rows * width];
        plan.for_each_row(out, width, |i, row| f(&x, i, row));
        return Ok(());
    };
    // The first input stands in for the absent ones.
    let input = |j: usize| Access::read(inputs.get(j).copied().unwrap_or(first));
    let [a, b, c, d, mut out] = borrow([
        input(0)?,
        input(1)?,
        input(2)?,
        input(3)?,
        Access::write(&mut target)?,
    ])?;
    for (x, guard) in x.iter_mut().zip([&a, &b, &c, &d]).take(inputs.len()) {
        *x = guard.slice::<u32>();
    }
    let out = &mut out.slice_mut::<u32>()[..rows * width];
    plan.for_each_row(out, width, |i, row| f(&x, i, row));
    Ok(())
}

/// `out[i] = f(x, i)` for `i < len`, with the inputs `x` as in [`fill_rows`].
fn fill_with(
    client: &Client,
    inputs: &[&DeviceBuffer<u32>],
    out: &DeviceBuffer<u32>,
    len: usize,
    f: impl Fn(&[&[u32]; MAX_INPUTS], usize) -> u32 + Sync,
) -> Result<()> {
    fill_rows(client, inputs, out, [len, 1], |x, i, row| row[0] = f(x, i))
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
    fill_with(client, &[], out, len, |_, i| entries.first(i as u32, 1))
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
    // The distinct tables of the records, then the permutation words.
    let mut inputs: Vec<&DeviceBuffer<u32>> = Vec::new();
    let mut table_of = Vec::with_capacity(records.len());
    for record in records {
        table_of.push(match &record.source {
            DofSource::Entity { table, .. } => {
                let known = inputs.iter().position(|t| std::ptr::eq(*t, &table.data));
                known.unwrap_or_else(|| {
                    inputs.push(&table.data);
                    inputs.len() - 1
                })
            }
            DofSource::Cell => 0,
        });
    }
    let words = permutation_info.map(|info| {
        inputs.push(info);
        inputs.len() - 1
    });
    // The entity of the record in cell `c`, and its packed permutation (none: the identity).
    let entity = |x: &[&[u32]; MAX_INPUTS], r: usize, c: usize| -> (u32, Option<&[u32]>) {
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
                let e = x[table_of[r]][c * table.stride as usize + column] - offset;
                let k = records[r].slots.len();
                let row = words
                    .filter(|_| !permutations.is_empty())
                    .map(|w| (x[w][c] >> shift & mask) as usize * k);
                (e, row.map(|row| &permutations[row..row + k]))
            }
        }
    };

    fill_rows(client, &inputs, dofs.0, [num_cells, dim], |x, c, row| {
        for (r, record) in records.iter().enumerate() {
            let (e, permutation) = entity(x, r, c);
            let first = record.numbering.first(e, record.slots.len() as u32);
            for (i, &slot) in record.slots.iter().enumerate() {
                let p = permutation.map_or(i as u32, |p| p[i] & SLOT_INDEX_MASK);
                row[slot as usize] = first + p;
            }
        }
    })?;
    if let Some((signs, stride)) = signs {
        fill_rows(client, &inputs, signs, [num_cells, stride], |x, c, row| {
            for (r, record) in records.iter().enumerate() {
                let Some(permutation) = entity(x, r, c).1 else {
                    continue;
                };
                for (&slot, packed) in record.slots.iter().zip(permutation) {
                    row[slot as usize / 32] |= (packed >> SIGN_BIT_SHIFT) << (slot % 32);
                }
            }
        })?;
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
    fill_with(client, &[&dofs.data], keys, num_entries, |x, i| {
        x[0][i / dim * stride + i % dim]
    })?;
    fill_with(client, &[], payload, num_entries, |_, i| i as u32)
}

/// The first `len` words of `src`.
pub(crate) fn copy_prefix(
    client: &Client,
    src: &DeviceBuffer<u32>,
    dst: &DeviceBuffer<u32>,
    len: usize,
) -> Result<()> {
    fill_with(client, &[src], dst, len, |x, i| x[0][i])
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
    fill_with(client, &[entries], cells, num_entries, |x, i| {
        x[0][i] / dim as u32
    })?;
    match signs {
        None => fill_with(client, &[entries], slots, num_entries, |x, i| {
            x[0][i] % dim as u32
        }),
        Some(signs) => {
            let stride = signs.stride as usize;
            fill_with(
                client,
                &[entries, &signs.data],
                slots,
                num_entries,
                |x, i| {
                    let (c, k) = (x[0][i] as usize / dim, x[0][i] as usize % dim);
                    let sign = x[1][c * stride + k / 32] >> (k % 32) & 1;
                    k as u32 | sign << SIGN_BIT_SHIFT
                },
            )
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
    let inputs = [&transposed.cells, &transposed.slots];
    fill_with(client, &inputs, ranks, num_entries, |x, i| {
        cells.first(x[0][i], dim as u32) + (x[1][i] & SLOT_INDEX_MASK)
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
    let inputs = [&dofs.data, min_ranks];
    fill_with(client, &inputs, out, total_words, |x, i| {
        let (dofs, min_ranks) = (x[0], x[1]);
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
