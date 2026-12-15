//! Indirect transfers and histogram. Binning by destination gives each
//! worker exclusive slices, even when indices repeat in release builds.
use crate::{
    CubeElement, DeviceBuffer, KernelKind, Result, VECTOR_PAD,
    native_exec::{Access, NativePlan, borrow},
};

// Pack and unpack plan in u32 words. Move whole Pod elements so this
// also works for types with weaker alignment than u32.
fn transfer_plan<T: CubeElement>(
    dst: &DeviceBuffer<T>,
    items: usize,
    block: usize,
    kind: KernelKind,
) -> Result<(NativePlan, usize)> {
    let (words, bytes, live, width) = match kind {
        KernelKind::Pack => (size_of::<T>() / 4, 4, 1, VECTOR_PAD),
        KernelKind::Gather => (1, size_of::<T>(), 2, VECTOR_PAD),
        _ => (1, size_of::<T>(), 1, 1),
    };
    // The entry points already checked the total number of words.
    let plan = NativePlan::elementwise(dst.client(), kind, items * words, bytes, width, live)?;
    let blocks = plan.chunk_size().div_ceil(block * words);
    Ok((plan, blocks))
}

pub(super) fn gather<T: CubeElement>(
    src: &DeviceBuffer<T>,
    idx: &DeviceBuffer<u32>,
    block: usize,
    dst: &mut DeviceBuffer<T>,
    kind: KernelKind,
) -> Result<()> {
    if size_of::<T>() == 0 {
        return Ok(());
    }
    let len = dst.len();
    let (plan, grain) = transfer_plan(dst, len, block, kind)?;
    let [input, indices, mut result] =
        borrow([Access::read(src)?, Access::read(idx)?, Access::write(dst)?])?;
    let input = &input.slice::<T>()[..src.len()];
    let indices = indices.slice::<u32>();
    plan.for_each_grain_mut(
        &mut result.slice_mut::<T>()[..len],
        grain * block,
        |start, chunk| {
            for (out, &index) in chunk.chunks_exact_mut(block).zip(&indices[start / block..]) {
                let i = index as usize;
                if i < input.len() / block {
                    out.copy_from_slice(&input[i * block..(i + 1) * block]);
                } else {
                    out.fill(bytemuck::Zeroable::zeroed());
                }
            }
        },
    );
    Ok(())
}

pub(super) fn scatter<T: CubeElement>(
    src: &DeviceBuffer<T>,
    idx: &DeviceBuffer<u32>,
    block: usize,
    dst: &mut DeviceBuffer<T>,
    kind: KernelKind,
) -> Result<()> {
    if size_of::<T>() == 0 {
        return Ok(());
    }
    let len = dst.len();
    let (plan, grain) = transfer_plan(dst, src.len(), block, kind)?;
    let [input, indices, mut result] =
        borrow([Access::read(src)?, Access::read(idx)?, Access::write(dst)?])?;
    let values = input.slice::<T>();
    let indices = &indices.slice::<u32>()[..idx.len()];
    let out = &mut result.slice_mut::<T>()[..len];
    let blocks = len / block;
    // Unpack clamps to the last block, scatter drops out-of-range writes.
    let target = |i: usize| {
        let k = indices[i] as usize;
        if kind == KernelKind::Pack {
            k.min(blocks - 1)
        } else {
            k
        }
    };
    let stride = grain * blocks.div_ceil(grain).div_ceil(plan.threads());
    let mut jobs = vec![Vec::new(); blocks.div_ceil(stride)];
    for i in 0..indices.len() {
        let k = target(i);
        if k < blocks {
            jobs[k / stride].push(i as u32);
        }
    }
    plan.for_each_grain_mut(out, stride * block, |start, chunk| {
        for &i in &jobs[start / block / stride] {
            let i = i as usize;
            let dst = target(i) * block - start;
            chunk[dst..dst + block].copy_from_slice(&values[i * block..(i + 1) * block]);
        }
    });
    Ok(())
}

pub(super) fn histogram(values: &DeviceBuffer<u32>, out: &mut DeviceBuffer<u32>) -> Result<()> {
    const LOCAL: usize = 4096;
    let bins = out.len();
    let plan = NativePlan::elementwise(values.client(), KernelKind::Scalar, values.len(), 4, 1, 1)?;
    let [input, mut result] = borrow([Access::read(values)?, Access::write(out)?])?;
    let values = &input.slice::<u32>()[..values.len()];
    let out = &mut result.slice_mut::<u32>()[..bins];
    if bins <= LOCAL {
        let stride = plan.chunk_size()
            * values
                .len()
                .div_ceil(plan.chunk_size())
                .div_ceil(plan.threads());
        let mut locals = vec![vec![0u32; bins]; values.len().div_ceil(stride)];
        plan.for_each_grain_mut(&mut locals, 1, |i, job| {
            let counts = &mut job[0];
            for &v in &values[i * stride..values.len().min((i + 1) * stride)] {
                if let Some(bin) = counts.get_mut(v as usize) {
                    *bin += 1;
                }
            }
        });
        for local in locals {
            for (count, add) in out.iter_mut().zip(local) {
                *count += add;
            }
        }
    } else {
        // Partition at most 'bins' values per pass. Total staging stays
        // O(bins), even for skewed input or a very small CPU block size.
        let tile = bins.div_ceil(plan.threads()).max(LOCAL);
        for pass in values.chunks(bins) {
            let mut jobs = vec![Vec::new(); bins.div_ceil(tile)];
            for &v in pass {
                if (v as usize) < bins {
                    jobs[v as usize / tile].push(v);
                }
            }
            plan.for_each_grain_mut(out, tile, |start, chunk| {
                for &v in &jobs[start / tile] {
                    chunk[v as usize - start] += 1;
                }
            });
        }
    }
    Ok(())
}
