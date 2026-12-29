//! Shared host launch paths for topology's u32 arrays.
use crate::Result;
use tetraloma_device::native_exec::{Access, NativePlan, borrow};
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

pub(crate) fn map_words(
    src: &DeviceBuffer<u32>,
    dst: &mut DeviceBuffer<u32>,
    base: usize,
    len: usize,
    f: impl Fn(u32) -> u32 + Sync,
) -> Result<()> {
    let plan = scalar(dst.client(), len)?;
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
    plan: &NativePlan,
    keys: &mut [u32],
    payload: &mut [u32],
    plane: usize,
    range: std::ops::Range<usize>,
    key: impl Fn(usize) -> [u32; 4] + Sync,
) {
    let width = plan.vector_size();
    emit_jobs(
        plan,
        keys,
        payload,
        plane,
        range,
        |start, indices, planes| {
            for (v, lanes) in indices.chunks_mut(width).enumerate() {
                for (lane, payload) in lanes.iter_mut().enumerate() {
                    let i = v * width + lane;
                    let index = start + i;
                    *payload = index as u32;
                    for (out, word) in planes.iter_mut().zip(key(index)) {
                        out[i] = word;
                    }
                }
            }
        },
    );
}

/// Runs `f(start, payload, key planes)` on ranges that cover `range`, one a worker.
pub(crate) fn emit_jobs(
    plan: &NativePlan,
    keys: &mut [u32],
    payload: &mut [u32],
    plane: usize,
    range: std::ops::Range<usize>,
    f: impl Fn(usize, &mut [u32], &mut [&mut [u32]]) + Sync,
) {
    if range.is_empty() {
        return;
    }
    let size = plan.job_size(range.len());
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
    plan.for_each_grain_mut(&mut jobs, 1, |_, job| {
        let (start, indices, planes) = &mut job[0];
        f(*start, indices, planes);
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

#[cfg(test)]
mod tests {
    use super::*;
    use tetraloma_device::testing::record_plans;

    #[test]
    fn map_words_uses_destination_pool() {
        let src = Client::cpu_with_threads(4).unwrap();
        let dst = Client::cpu_with_threads(1).unwrap();
        let input = DeviceBuffer::from_host(&src, &[5u32, 1, 7]).unwrap();
        let mut out = DeviceBuffer::from_host(&dst, &[0u32; 5]).unwrap();
        let ((), plans) = record_plans(|| {
            map_words(&input, &mut out, 1, 3, |v| v.min(4)).unwrap();
        });
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].1.cube_dim.num_elems(), 1);
        assert_eq!(out.to_host().unwrap(), [0, 4, 1, 4, 0]);
    }

    #[test]
    fn emit_handles_empty_and_partial_vectors() {
        use tetraloma_device::VectorSizeOverride;
        use tetraloma_device::testing::{record_backend_launches, with_vector_size};
        let client = Client::cpu_with_threads(2).unwrap();
        let plan = with_vector_size(VectorSizeOverride::Fixed(2), || {
            NativePlan::elementwise(&client, KernelKind::TopologyKeys, 3, 4, 16, 6).unwrap()
        });
        let mut keys = [0u32; 8];
        let mut payload = [0u32; 4];
        let (_, counts) = record_backend_launches(|| {
            for range in [0..0, 1..4] {
                emit(&plan, &mut keys, &mut payload, 4, range, |i| {
                    [i as u32, 10 + i as u32, 0, 0]
                });
            }
        });
        assert_eq!(counts.native, 1);
        assert_eq!(keys, [0, 1, 2, 3, 0, 11, 12, 13]);
        assert_eq!(payload, [0, 1, 2, 3]);
    }
}
