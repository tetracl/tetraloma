//! Shared host launch paths for topology's u32 arrays.
use crate::Result;
use tetraloma_device::native_exec::{Access, NativePlan, borrow, par_chunks_mut};
use tetraloma_device::{Client, DeviceBuffer, KernelKind, LaunchPlan};

// Transposes are planned before their consumers, even at width one.
// Keep the executor and the resolved launch together until dispatch.
pub(crate) enum Plan {
    Native(NativePlan),
    Cube(LaunchPlan),
}

impl Plan {
    pub fn new(
        client: &Client,
        kind: KernelKind,
        len: usize,
        width: usize,
        live: usize,
    ) -> Result<Self> {
        Ok(if client.is_native_cpu() {
            Self::Native(NativePlan::elementwise(client, kind, len, 4, width, live)?)
        } else {
            Self::Cube(LaunchPlan::elementwise(client, kind, len, 4, width, live)?)
        })
    }

    pub fn vector_size(&self) -> usize {
        match self {
            Self::Native(p) => p.vector_size(),
            Self::Cube(p) => p.vector_size,
        }
    }
}

pub(crate) fn scalar(client: &Client, len: usize) -> Result<NativePlan> {
    Ok(NativePlan::elementwise(
        client,
        KernelKind::Scalar,
        len,
        4,
        1,
        1,
    )?)
}

// For paired outputs or strided records, partition all streams on the same
// logical block boundary. Give the pool at most the resolved number of jobs.
pub(crate) fn stride(plan: &NativePlan, len: usize) -> usize {
    let grain = plan.chunk_size();
    len.div_ceil(grain).div_ceil(plan.threads()) * grain
}

pub(crate) fn map_words(
    src: &DeviceBuffer<u32>,
    dst: &mut DeviceBuffer<u32>,
    base: usize,
    len: usize,
    f: impl Fn(u32) -> u32 + Sync,
) -> Result<()> {
    let plan = scalar(src.client(), len)?;
    let [src, mut dst] = borrow([Access::read(src)?, Access::write(dst)?])?;
    let src = src.slice::<u32>();
    plan.for_each_mut(
        &mut dst.slice_mut::<u32>()[base..base + len],
        |start, chunk| {
            for (out, &x) in chunk.iter_mut().zip(&src[start..]) {
                *out = f(x);
            }
        },
    );
    Ok(())
}

// One payload stream and up to four key planes. Split each plane just
// once per job, so sorting a key emits all words without scratch copies.
pub(crate) fn emit(
    client: &Client,
    plan: &NativePlan,
    keys: &mut [u32],
    payload: &mut [u32],
    plane: usize,
    range: std::ops::Range<usize>,
    key: impl Fn(usize) -> [u32; 4] + Sync,
) {
    let size = stride(plan, range.len());
    let mut jobs: Vec<_> = payload[range.clone()]
        .chunks_mut(size)
        .enumerate()
        .map(|(i, p)| (range.start + i * size, p, Vec::with_capacity(4)))
        .collect();
    for stream in keys.chunks_exact_mut(plane) {
        for (job, slice) in jobs.iter_mut().zip(stream[range.clone()].chunks_mut(size)) {
            job.2.push(slice);
        }
    }
    let width = plan.vector_size();
    par_chunks_mut(client, &mut jobs, 1, |job| {
        let (start, indices, planes) = &mut job[0];
        for base in (0..indices.len()).step_by(width) {
            for i in base..base + width {
                let index = *start + i;
                indices[i] = index as u32;
                for (out, word) in planes.iter_mut().zip(key(index)) {
                    out[i] = word;
                }
            }
        }
    });
}

// Fixed compare-exchange network for the (at most four) local vertex indices.
pub(crate) fn sorted(mut key: [u32; 4], words: usize) -> [u32; 4] {
    for end in (1..words).rev() {
        for j in 0..end {
            let (a, b) = (key[j], key[j + 1]);
            key[j] = a.min(b);
            key[j + 1] = a.max(b);
        }
    }
    key
}
