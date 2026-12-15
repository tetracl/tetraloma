// Design: "Multilevel partitioning on devices", Quality & Limits; ADR-0086, ADR-0090.
//! Device kernels for [`DeviceGraph::quality`].

use cubecl::prelude::*;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::native_exec::{Access, NativePlan, borrow, par_chunks_mut};
use tetraloma_device::{
    Client, DeviceBuffer, KernelKind, LaunchPlan, ReduceOp as DeviceReduceOp,
    debug_assert_bindings, device_properties, reduce,
};
use tetraloma_parallel::{CommDyn, DType, ReduceOp as CommReduceOp, agree};

use crate::validate::{MAX_PARTS, check_len, check_same_device, validate_nparts};
use crate::{DeviceGraph, GraphError, Quality, Result};

/// Accumulates each cube's owned-row cut edge weights in exact `(lo, hi)` `u32` carry arithmetic
/// and writes one `[lo, hi]` pair per cube to `cube_partials`.
#[cube(launch_unchecked)]
fn edge_cut_kernel(
    offsets: &[u32],
    edges: &[u32],
    parts: &[u32],
    cube_partials: &mut [u32],
    num_owned: u32,
    last_edge: u32,
    last_local: u32,
    items_per_unit: u32,
    half: u32,
    #[comptime] cube_dim: u32,
) {
    let mut lo = 0u32;
    let mut hi = 0u32;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes and predicated loop-exit passes (Mesa lavapipe 25.2.8
        // AVX-512 JIT) to in-bounds indices (`num_owned > 0`, `num_edges > 0`, `parts.len() > 0`).
        let u_safe = if active { u } else { 0usize };
        let pu = parts[u_safe];
        let mut e = if active { offsets[u_safe] } else { 0u32 };
        let end = if active { offsets[u_safe + 1] } else { 0u32 };
        while e < end {
            let in_row = e < end;
            let e_safe = min(e, last_edge);
            let idx = (e_safe as usize) * 2;
            let v = edges[idx];
            let w = edges[idx + 1];
            let v_safe = min(v, last_local) as usize;
            if in_row && parts[v_safe] != pu {
                let next_lo = lo + w;
                if next_lo < lo {
                    hi += 1u32;
                }
                lo = next_lo;
            }
            e += 1u32;
        }
    }

    let mut shared_lo = Shared::<[u32]>::new_slice(cube_dim as usize);
    let mut shared_hi = Shared::<[u32]>::new_slice(cube_dim as usize);
    let tid = UNIT_POS as usize;
    shared_lo[tid] = lo;
    shared_hi[tid] = hi;
    sync_cube();

    let last_unit = cube_dim - 1;
    let mut stride = half;
    while stride > 0 {
        let active = UNIT_POS < stride && UNIT_POS + stride < cube_dim;
        let other = min(UNIT_POS + stride, last_unit) as usize;
        let (a_lo, a_hi) = (shared_lo[tid], shared_hi[tid]);
        let (b_lo, b_hi) = (shared_lo[other], shared_hi[other]);
        if active {
            let sum_lo = a_lo + b_lo;
            let mut sum_hi = a_hi + b_hi;
            if sum_lo < a_lo {
                sum_hi += 1u32;
            }
            shared_lo[tid] = sum_lo;
            shared_hi[tid] = sum_hi;
        }
        sync_cube();
        stride /= 2;
    }

    if UNIT_POS == 0 {
        let out = CUBE_POS * 2;
        cube_partials[out] = shared_lo[0];
        cube_partials[out + 1] = shared_hi[0];
    }
}

/// Accumulates owned vertex weights per part in `chunk_start..chunk_start + chunk_len` using
/// shared-memory `u32` atomics and flushes non-zero sums to `out`.
#[cube(launch_unchecked)]
fn part_weights_kernel(
    parts: &[u32],
    vwgt: &[u32],
    out: &[Atomic<u32>],
    num_owned: u32,
    items_per_unit: u32,
    chunk_start: u32,
    chunk_len: u32,
    #[comptime] chunk_bins: u32,
    #[comptime] cube_dim: u32,
) {
    let weights = Shared::<[Atomic<u32>]>::new_slice(chunk_bins as usize);
    let mut b = UNIT_POS as usize;
    while b < chunk_bins as usize {
        weights[b].store(0u32);
        b += cube_dim as usize;
    }
    sync_cube();

    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes and exit passes to vertex 0 (`num_owned > 0` at launch).
        let u_safe = if active { u } else { 0usize };
        let p = parts[u_safe];
        let w = vwgt[u_safe];
        if active && p >= chunk_start && p - chunk_start < chunk_len && w > 0 {
            weights[(p - chunk_start) as usize].fetch_add(w);
        }
    }
    sync_cube();

    let mut b = UNIT_POS as usize;
    while b < chunk_len as usize {
        let in_chunk = b < chunk_len as usize;
        let b_safe = if in_chunk { b } else { 0usize };
        let w = weights[b_safe].load();
        if in_chunk && w > 0 {
            // Exact in u32: total vertex weight across all owned vertices is capped at 2^31 - 1
            // (docs/design.md, section 34 Limits), so no per-part sum can overflow u32.
            out[chunk_start as usize + b].fetch_add(w);
        }
        b += cube_dim as usize;
    }
}

/// Computes the edge cut and per-part vertex weights of `parts` on `graph`. Collective.
pub(crate) fn quality(
    graph: &DeviceGraph,
    parts: &DeviceBuffer<u32>,
    nparts: usize,
) -> Result<Quality> {
    let comm = graph.comm();
    agree(comm, validate_local(graph, parts, nparts))?;
    let extra_cap = usize::from(comm.size() > 1);
    let (local_doubled_cut, mut part_weights) =
        agree(comm, compute_local(graph, parts, nparts, extra_cap))?;

    let doubled_cut = if comm.size() <= 1 {
        local_doubled_cut
    } else {
        debug_assert!(part_weights.capacity() > nparts);
        part_weights.push(local_doubled_cut);
        all_reduce_sum_u64(comm, &mut part_weights);
        part_weights.pop().unwrap_or(0)
    };
    debug_assert_eq!(doubled_cut % 2, 0);

    Ok(Quality {
        edge_cut: doubled_cut / 2,
        part_weights,
    })
}

fn validate_local(graph: &DeviceGraph, parts: &DeviceBuffer<u32>, nparts: usize) -> Result<()> {
    let num_local = graph.index_map().num_local();
    check_len(num_local, parts.len())?;
    validate_nparts(nparts)?;
    check_same_device(graph.client(), parts)?;
    if num_local > 0 {
        let max_part = reduce(parts, DeviceReduceOp::Max)?.to_host()?[0] as usize;
        if max_part >= nparts {
            return Err(GraphError::IndexOutOfRange {
                index: max_part,
                len: nparts,
            });
        }
    }
    Ok(())
}

fn compute_local(
    graph: &DeviceGraph,
    parts: &DeviceBuffer<u32>,
    nparts: usize,
    extra_cap: usize,
) -> Result<(u64, Vec<u64>)> {
    let num_owned = graph.index_map().num_owned();
    if num_owned == 0 {
        let mut weights = Vec::with_capacity(nparts + extra_cap);
        weights.resize(nparts, 0);
        return Ok((0, weights));
    }
    // Global u32 atomic accumulation in `compute_part_weights` relies on total owned vertex
    // weight fitting in `i32::MAX` (2^31 - 1, docs/design.md section 34 Limits).
    debug_assert!(graph.total_weight() <= i32::MAX as u64);
    let doubled_cut = if graph.num_edges() == 0 {
        0
    } else {
        compute_edge_cut(
            graph.client(),
            graph.offsets(),
            graph.edges(),
            parts,
            num_owned,
            graph.num_edges(),
        )?
    };
    let weights = compute_part_weights_with_extra_cap(
        graph.client(),
        parts,
        graph.vwgt(),
        num_owned,
        nparts,
        extra_cap,
    )?;
    Ok((doubled_cut, weights))
}

// Assign contiguous blocks to at most the resolved worker count. Each job
// needs only one private partial, independent of the number of graph rows.
fn row_jobs<T: Send>(
    client: &Client,
    num_owned: usize,
    init: impl Fn() -> T,
    accumulate: impl Fn(std::ops::Range<usize>, &mut T) + Sync,
) -> Result<Vec<T>> {
    if num_owned == 0 {
        return Ok(Vec::new());
    }
    let plan = NativePlan::elementwise(client, KernelKind::Scalar, num_owned, 4, 1, 1)?;
    let grain = plan.chunk_size();
    let size = num_owned
        .div_ceil(grain)
        .div_ceil(plan.threads())
        .saturating_mul(grain);
    let mut partials: Vec<_> = (0..num_owned).step_by(size).map(|_| init()).collect();
    let mut jobs: Vec<_> = (0..num_owned).step_by(size).zip(&mut partials).collect();
    par_chunks_mut(client, &mut jobs, 1, |job| {
        let (start, partial) = &mut job[0];
        accumulate(*start..start.saturating_add(size).min(num_owned), partial);
    });
    Ok(partials)
}

/// Computes the doubled owned-row edge cut using `(lo, hi)` `u32` carry arithmetic.
pub(crate) fn compute_edge_cut(
    client: &Client,
    offsets: &DeviceBuffer<u32>,
    edges: &DeviceBuffer<u32>,
    parts: &DeviceBuffer<u32>,
    num_owned: usize,
    num_edges: usize,
) -> Result<u64> {
    if num_owned == 0 || num_edges == 0 {
        return Ok(0);
    }
    let n = u32::try_from(num_owned).map_err(|_| GraphError::TooLarge)?;
    let _ = num_edges
        .checked_mul(2)
        .and_then(|words| u32::try_from(words).ok())
        .ok_or(GraphError::TooLarge)?;
    let last_edge = u32::try_from(num_edges - 1).map_err(|_| GraphError::TooLarge)?;
    let last_local = u32::try_from(parts.len().checked_sub(1).ok_or(GraphError::TooLarge)?)
        .map_err(|_| GraphError::TooLarge)?;
    if client.is_native_cpu() {
        let [offsets, edges, parts] = borrow([
            Access::read(offsets)?,
            Access::read(edges)?,
            Access::read(parts)?,
        ])?;
        let offsets = offsets.slice::<u32>();
        let edges = edges.slice::<u32>().as_chunks::<2>().0;
        let parts = parts.slice::<u32>();
        let partials = row_jobs(
            client,
            num_owned,
            || [0u32; 2],
            |rows, [lo, hi]| {
                for u in rows {
                    for &[v, w] in &edges[offsets[u] as usize..offsets[u + 1] as usize] {
                        if parts[v as usize] != parts[u] {
                            let (sum, carry) = lo.overflowing_add(w);
                            *lo = sum;
                            *hi += u32::from(carry);
                        }
                    }
                }
            },
        )?;
        return sum_cut(&partials);
    }
    let plan = LaunchPlan::elementwise(client, KernelKind::Scalar, num_owned, 4, 1, 1)?;
    let cube_dim = plan.cube_dim.num_elems();
    let shared_bytes = (cube_dim as usize)
        .checked_mul(2 * size_of::<u32>())
        .ok_or(GraphError::TooLarge)?;
    if shared_bytes > device_properties(client).hardware.max_shared_memory_size {
        return Err(GraphError::TooLarge);
    }
    let partials_len = num_cubes(&plan.cube_count)?
        .checked_mul(2)
        .ok_or(GraphError::TooLarge)?;
    let _ = u32::try_from(partials_len).map_err(|_| GraphError::TooLarge)?;
    let cube_partials = DeviceBuffer::<u32>::uninit(client, partials_len)?;

    debug_assert_bindings(client, 4);
    // SAFETY: `offsets` has `num_owned + 1` entries and `u_safe < num_owned`; `e_safe <= last_edge`
    // so `2 * e_safe + 1 < edges.len()`; `v_safe <= last_local` so `v_safe < parts.len()`;
    // `cube_partials` has `2 * cubes` entries written by unit 0 of each cube at `2 * CUBE_POS` and
    // `2 * CUBE_POS + 1`; both shared slices have `cube_dim` entries indexed below `cube_dim` and
    // fit `max_shared_memory_size`.
    unsafe {
        edge_cut_kernel::launch_unchecked(
            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
            plan.cube_count.clone(),
            plan.cube_dim,
            offsets.as_cubecl()?.arg(),
            edges.as_cubecl()?.arg(),
            parts.as_cubecl()?.arg(),
            cube_partials.as_cubecl()?.arg(),
            n,
            last_edge,
            last_local,
            plan.items_per_unit,
            cube_dim.next_power_of_two() / 2,
            cube_dim,
        );
        tetraloma_device::native_exec::record_cubecl_launch();
    }

    sum_cut(cube_partials.to_host()?.as_chunks::<2>().0)
}

fn sum_cut(partials: &[[u32; 2]]) -> Result<u64> {
    let mut doubled = 0_u64;
    for &[lo, hi] in partials {
        let partial = u64::from(lo) | (u64::from(hi) << 32);
        doubled = doubled.checked_add(partial).ok_or(GraphError::TooLarge)?;
    }
    Ok(doubled)
}

#[cfg(test)]
fn compute_part_weights(
    client: &Client,
    parts: &DeviceBuffer<u32>,
    vwgt: &DeviceBuffer<u32>,
    num_owned: usize,
    nparts: usize,
) -> Result<Vec<u64>> {
    compute_part_weights_with_extra_cap(client, parts, vwgt, num_owned, nparts, 0)
}

fn compute_part_weights_with_extra_cap(
    client: &Client,
    parts: &DeviceBuffer<u32>,
    vwgt: &DeviceBuffer<u32>,
    num_owned: usize,
    nparts: usize,
    extra_cap: usize,
) -> Result<Vec<u64>> {
    let n = u32::try_from(num_owned).map_err(|_| GraphError::TooLarge)?;
    let nparts_u32 = u32::try_from(nparts).map_err(|_| GraphError::TooLarge)?;
    if client.is_native_cpu() {
        let [parts, vwgt] = borrow([Access::read(parts)?, Access::read(vwgt)?])?;
        let parts = parts.slice::<u32>();
        let vwgt = vwgt.slice::<u32>();
        // At most 4096 bins (16 KiB) per job. Each partial is bounded by
        // the graph's total vertex weight, at most i32::MAX.
        let partials = row_jobs(
            client,
            num_owned,
            || vec![0u32; nparts],
            |rows, bins| {
                for u in rows {
                    bins[parts[u] as usize] += vwgt[u];
                }
            },
        )?;
        let mut weights = Vec::with_capacity(nparts + extra_cap);
        weights.resize(nparts, 0);
        for partial in partials {
            for (weight, sum) in weights.iter_mut().zip(partial) {
                *weight += u64::from(sum);
            }
        }
        return Ok(weights);
    }
    let out = DeviceBuffer::<u32>::zeros(client, nparts)?;
    let plan = LaunchPlan::elementwise(client, KernelKind::Scalar, num_owned, 4, 1, 1)?;
    let cube_dim = plan.cube_dim.num_elems();
    let bins = chunk_bins(
        device_properties(client).hardware.max_shared_memory_size,
        nparts_u32,
    );

    debug_assert_bindings(client, 3);
    let mut chunk_start = 0_u32;
    while chunk_start < nparts_u32 {
        let chunk_len = bins.min(nparts_u32 - chunk_start);
        // SAFETY: `parts` and `vwgt` have at least `num_owned` entries, read only for
        // `u < num_owned`; `out` has `nparts` entries updated only at `chunk_start + b` for
        // `b < chunk_len <= nparts - chunk_start` (sums cannot overflow u32 because total owned
        // vertex weight <= 2^31 - 1); the shared atomic slice has `bins >= chunk_len` entries
        // indexed below `bins` and fits `max_shared_memory_size`.
        unsafe {
            part_weights_kernel::launch_unchecked(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                plan.cube_count.clone(),
                plan.cube_dim,
                parts.as_cubecl()?.arg(),
                vwgt.as_cubecl()?.arg(),
                out.as_cubecl()?.arg(),
                n,
                plan.items_per_unit,
                chunk_start,
                chunk_len,
                bins,
                cube_dim,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
        chunk_start += chunk_len;
    }

    let host = out.to_host()?;
    let mut weights = Vec::with_capacity(nparts + extra_cap);
    weights.extend(host.into_iter().map(u64::from));
    Ok(weights)
}

fn num_cubes(cube_count: &CubeCount) -> Result<usize> {
    match *cube_count {
        CubeCount::Static(x, y, z) => (x as usize)
            .checked_mul(y as usize)
            .and_then(|xy| xy.checked_mul(z as usize))
            .ok_or(GraphError::TooLarge),
        CubeCount::Dynamic(_) => unreachable!("LaunchPlan always produces static cube counts"),
    }
}

/// Power-of-two shared-memory bin count for `nparts` (`<= MAX_PARTS`), capped by `shared_bytes`.
fn chunk_bins(shared_bytes: usize, nparts: u32) -> u32 {
    let fit = (shared_bytes / size_of::<u32>()).clamp(1, MAX_PARTS);
    let cap = 1_usize << fit.ilog2();
    (nparts as usize).next_power_of_two().min(cap) as u32
}

fn all_reduce_sum_u64(comm: &dyn CommDyn, values: &mut [u64]) {
    if comm.size() <= 1 || values.is_empty() {
        return;
    }
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for &v in values.iter() {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    comm.all_reduce_bytes(&mut bytes, DType::U64, CommReduceOp::Sum);
    for (dst, chunk) in values.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *dst = u64::from_ne_bytes(*chunk);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::rc::Rc;

    use proptest::prelude::*;
    use tetraloma_device::testing::{
        foreign_client, record_plans, with_cpu_block_bytes, with_properties, with_vector_size,
    };
    use tetraloma_device::{
        DeviceBuffer, KernelKind, ServerError, VectorSizeOverride, device_properties,
    };
    use tetraloma_parallel::{CommDyn, IndexMap};
    use tetraloma_partition::Graph;
    use tetraloma_testing_base::{ThreadComm, test_client};

    use super::{
        MAX_PARTS, all_reduce_sum_u64, chunk_bins, compute_edge_cut, compute_part_weights,
        num_cubes,
    };
    use crate::{DeviceGraph, GraphError, Quality};

    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        pub(crate) fn below(&mut self, bound: u64) -> u64 {
            self.next_u64() % bound
        }
    }

    pub(crate) fn undirected(
        n: usize,
        edges: &[(u32, u32, u32)],
        vwgt: Option<Vec<u32>>,
        ew: bool,
    ) -> Graph {
        let mut adj = vec![Vec::new(); n];
        for &(u, v, w) in edges {
            adj[u as usize].push((v, w));
            adj[v as usize].push((u, w));
        }
        let (mut xadj, mut adjncy) = (vec![0_u32], Vec::with_capacity(2 * edges.len()));
        let mut adjwgt = ew.then(|| Vec::with_capacity(2 * edges.len()));
        for row in adj {
            for (v, w) in row {
                adjncy.push(v);
                if let Some(a) = &mut adjwgt {
                    a.push(w);
                }
            }
            xadj.push(adjncy.len() as u32);
        }
        Graph {
            xadj,
            adjncy,
            vwgt,
            adjwgt,
        }
    }

    pub(crate) fn random_graph(n: usize, m: usize, wv: bool, we: bool, rng: &mut Rng) -> Graph {
        let mut edges = Vec::new();
        if n >= 2 {
            for _ in 0..m {
                let u = rng.below(n as u64) as u32;
                let r = rng.below(n as u64 - 1) as u32;
                let w = if we { rng.below(500) as u32 + 1 } else { 1 };
                edges.push((u, if r >= u { r + 1 } else { r }, w));
            }
        }
        let vwgt = wv.then(|| (0..n).map(|_| rng.below(200) as u32).collect());
        undirected(n, &edges, vwgt, we)
    }

    fn host_quality(g: &Graph, parts: &[u32], nparts: usize) -> Quality {
        Quality {
            edge_cut: g.edge_cut(parts).unwrap(),
            part_weights: g.part_weights(parts, nparts).unwrap(),
        }
    }

    #[test]
    fn quality_empty_isolated_disconnected_and_weighted() {
        let client = test_client();

        let dg_empty = DeviceGraph::from_graph(&client, &undirected(0, &[], None, false)).unwrap();
        let empty_parts = DeviceBuffer::<u32>::from_host(&client, &[]).unwrap();
        let (q_empty, plans) = record_plans(|| dg_empty.quality(&empty_parts, 5).unwrap());
        assert_eq!(
            q_empty,
            Quality {
                edge_cut: 0,
                part_weights: vec![0; 5]
            }
        );
        assert!(plans.is_empty(), "empty graph must launch no kernels");

        let iso = undirected(4, &[], Some(vec![0, 7, 0, 11]), false);
        let iso_p = [2_u32, 0, 2, 1];
        let dg_iso = DeviceGraph::from_graph(&client, &iso).unwrap();
        let iso_dev = DeviceBuffer::from_host(&client, &iso_p).unwrap();
        assert_eq!(
            dg_iso.quality(&iso_dev, 3).unwrap(),
            host_quality(&iso, &iso_p, 3)
        );

        // Disconnected weighted graph with parallel edges (merged on upload).
        let disc = undirected(
            6,
            &[(0, 1, 3), (0, 1, 4), (1, 2, 5), (3, 4, 9)],
            Some(vec![2, 0, 6, 4, 8, 1]),
            true,
        );
        let dg_disc = DeviceGraph::from_graph(&client, &disc).unwrap();
        for &(parts, nparts) in &[
            (&[0_u32, 1, 1, 2, 0, 2][..], 4),
            (&[0_u32; 6][..], 1),
            (&[0_u32, 1, 1023, 2048, 4095, 4095][..], MAX_PARTS),
        ] {
            let p_dev = DeviceBuffer::from_host(&client, parts).unwrap();
            assert_eq!(
                dg_disc.quality(&p_dev, nparts).unwrap(),
                host_quality(&disc, parts, nparts)
            );
        }
    }

    #[test]
    fn quality_rejects_invalid_inputs() {
        #[derive(Debug)]
        enum Want {
            Len(usize, usize),
            TooLarge,
            Oob(usize, usize),
        }
        let client = test_client();
        let dg =
            DeviceGraph::from_graph(&client, &undirected(3, &[(0, 1, 2)], None, true)).unwrap();
        let dg_empty = DeviceGraph::from_graph(&client, &undirected(0, &[], None, false)).unwrap();
        let cases: &[(&DeviceGraph, &[u32], usize, Want)] = &[
            (&dg, &[0, 1, 0], 0, Want::Len(1, 0)),
            (&dg, &[0, 1, 0], MAX_PARTS + 1, Want::TooLarge),
            (&dg, &[0, 1], 2, Want::Len(3, 2)),
            (&dg, &[0, 1, 0, 1], 2, Want::Len(3, 4)),
            (&dg, &[0, 1, 2], 2, Want::Oob(2, 2)),
            (&dg, &[0, u32::MAX, 0], 2, Want::Oob(u32::MAX as usize, 2)),
            (&dg_empty, &[], 0, Want::Len(1, 0)),
            (&dg_empty, &[], MAX_PARTS + 1, Want::TooLarge),
            (&dg_empty, &[0, 1], 2, Want::Len(0, 2)),
        ];
        for (graph, p, nparts, want) in cases {
            let buf = DeviceBuffer::from_host(&client, p).unwrap();
            let err = graph.quality(&buf, *nparts).unwrap_err();
            let ok = match *want {
                Want::Len(e, f) => matches!(
                    err,
                    GraphError::LengthMismatch { expected, found } if (expected, found) == (e, f)
                ),
                Want::TooLarge => matches!(err, GraphError::TooLarge),
                Want::Oob(i, l) => matches!(
                    err,
                    GraphError::IndexOutOfRange { index, len } if (index, len) == (i, l)
                ),
            };
            assert!(ok, "expected {want:?}, got {err:?}");
        }
    }

    #[test]
    fn edge_cut_carry_reduction_above_u32_max() {
        let client = test_client();

        // Intra-thread lo + w carry past 2^32 even when items_per_unit == 1.
        let offsets_1 = DeviceBuffer::from_host(&client, &[0_u32, 5, 5]).unwrap();
        let edges_1 = DeviceBuffer::from_host(&client, &[1_u32, 1_000_000_000].repeat(5)).unwrap();
        let parts_1 = DeviceBuffer::from_host(&client, &[0_u32, 1]).unwrap();
        assert_eq!(
            compute_edge_cut(&client, &offsets_1, &edges_1, &parts_1, 2, 5).unwrap(),
            5_000_000_000
        );

        // 16_384 vertices (8_192 disjoint edges of weight 2e9 <= i32::MAX): with a 4 KiB CPU
        // block (1024 items/unit on CPU, 1 on GPU) and cube_dim <= 6, every backend launches
        // multiple cubes with non-zero (lo, hi) pairs per unit, exercising per-thread carry,
        // shared-memory tree carry, multi-cube host accumulation and multi-unit atomic sums.
        let (n, w) = (16_384_usize, 2_000_000_000_u32);
        let offsets_h: Vec<u32> = (0..=n as u32).collect();
        let edges_h: Vec<u32> = (0..n as u32).flat_map(|u| [u ^ 1, w]).collect();
        let parts_h: Vec<u32> = (0..n as u32).map(|u| u & 1).collect();
        let vwgt_h: Vec<u32> = (0..n as u32).map(|u| (u % 7) + 1).collect();
        let offsets_2 = DeviceBuffer::from_host(&client, &offsets_h).unwrap();
        let edges_2 = DeviceBuffer::from_host(&client, &edges_h).unwrap();
        let parts_2 = DeviceBuffer::from_host(&client, &parts_h).unwrap();
        let vwgt_2 = DeviceBuffer::from_host(&client, &vwgt_h).unwrap();
        let expected = (n as u64) * u64::from(w);
        assert!(expected > u64::from(u32::MAX));
        assert_eq!(
            compute_edge_cut(&client, &offsets_2, &edges_2, &parts_2, n, n).unwrap(),
            expected
        );

        let want_pw: Vec<u64> = [0_u32, 1]
            .iter()
            .map(|&p| {
                parts_h
                    .iter()
                    .zip(&vwgt_h)
                    .filter(|&(&q, _)| q == p)
                    .map(|(_, &vw)| u64::from(vw))
                    .sum()
            })
            .collect();

        // Check cube_dim = 1 and a non-power-of-two cube_dim <= the device's own limit.
        let base = device_properties(&client);
        for cap in [1_u32, 6_u32] {
            if cap <= base.hardware.max_units_per_cube {
                let mut props = (*base).clone();
                props.hardware.max_units_per_cube = cap;
                props.hardware.max_cube_dim.0 = props.hardware.max_cube_dim.0.min(cap);
                let ((cut, pw), plans) = record_plans(|| {
                    with_properties(props, || {
                        with_cpu_block_bytes(4096, || {
                            let c = compute_edge_cut(&client, &offsets_2, &edges_2, &parts_2, n, n)
                                .unwrap();
                            let w = compute_part_weights(&client, &parts_2, &vwgt_2, n, 2).unwrap();
                            (c, w)
                        })
                    })
                });
                assert_eq!(cut, expected);
                assert_eq!(pw, want_pw);
                let scalar_cubes: Vec<usize> = plans
                    .iter()
                    .filter(|(k, _)| *k == KernelKind::Scalar)
                    .map(|(_, p)| num_cubes(&p.cube_count).unwrap())
                    .collect();
                assert_eq!(scalar_cubes.len(), 2);
                assert!(
                    scalar_cubes.iter().all(|&c| c > 1),
                    "expected > 1 cube for cap={cap}, got {scalar_cubes:?}"
                );
            }
        }
    }

    #[test]
    fn quality_vector_size_invariance_plan_kinds_chunking_and_comm() {
        let client = test_client();
        let mut rng = Rng(0x5eed_cafe);
        let g = random_graph(200, 600, true, true, &mut rng);
        let dg = DeviceGraph::from_graph(&client, &g).unwrap();
        let parts_h: Vec<u32> = (0..200).map(|_| rng.below(37) as u32).collect();
        let parts = DeviceBuffer::from_host(&client, &parts_h).unwrap();

        let (q_scalar, plans) = record_plans(|| {
            with_vector_size(VectorSizeOverride::Scalar, || {
                dg.quality(&parts, 37).unwrap()
            })
        });
        let q_widest = with_vector_size(VectorSizeOverride::Widest, || {
            dg.quality(&parts, 37).unwrap()
        });
        assert_eq!(q_scalar, q_widest);
        assert_eq!(q_scalar, host_quality(&g, &parts_h, 37));

        assert!(plans.iter().any(|(k, _)| *k == KernelKind::Scalar));
        for (kind, _) in &plans {
            assert!(
                matches!(
                    kind,
                    KernelKind::Scalar
                        | KernelKind::Fill
                        | KernelKind::Copy
                        | KernelKind::Reduce
                        | KernelKind::ScanTile
                        | KernelKind::SortDigits
                        | KernelKind::Gather
                        | KernelKind::Pack
                ),
                "unexpected KernelKind recorded by DeviceGraph::quality: {kind:?}"
            );
        }

        // Shared-memory chunking when `max_shared_memory_size < 4 * nparts` (64 B -> 16 bins,
        // 3 chunks for 37 parts, independent of the host's hardware thread count).
        assert_eq!(chunk_bins(16_384, 4096), 4096);
        assert_eq!(chunk_bins(16_384, 17), 32);
        assert_eq!(chunk_bins(64, 37), 16);
        assert_eq!(chunk_bins(0, 5), 1);
        let mut props = (*device_properties(&client)).clone();
        props.hardware.max_shared_memory_size = 64;
        let pw_chunked = with_properties(props, || {
            compute_part_weights(&client, &parts, dg.vwgt(), 200, 37).unwrap()
        });
        assert_eq!(pw_chunked, g.part_weights(&parts_h, 37).unwrap());

        // Multi-rank collective sum helper and multi-rank `quality` reduction path.
        let summed = ThreadComm::run(3, |comm| {
            let r = comm.rank() as u64 + 1;
            let mut vals = vec![r, 10 * r, 100 * r];
            all_reduce_sum_u64(&comm, &mut vals);
            vals
        });
        assert_eq!(summed, vec![vec![6, 60, 600]; 3]);

        // Two-rank collective quality: rank 0 owns vertices 0, 1 (edge weight 5 to ghost 2);
        // rank 1 owns vertex 2 (edge weight 5 to ghost 1). Parts: [0, 1, 0] -> cut 5, weights [4, 2].
        let qs = ThreadComm::run(2, |comm| {
            let rank = comm.rank();
            let (im, offsets, edges, vwgt, gids, parts_h, total_w, num_edges) = if rank == 0 {
                (
                    IndexMap::with_ghosts(&comm, 2, vec![2], vec![1]).unwrap(),
                    vec![0_u32, 0, 1],
                    vec![2_u32, 5],
                    vec![1_u32, 2, 3],
                    vec![0_u32, 1, 2],
                    vec![0_u32, 1, 0],
                    3_u64,
                    1_usize,
                )
            } else {
                (
                    IndexMap::with_ghosts(&comm, 1, vec![1], vec![0]).unwrap(),
                    vec![0_u32, 1],
                    vec![1_u32, 5],
                    vec![3_u32, 2],
                    vec![2_u32, 1],
                    vec![0_u32, 1],
                    3_u64,
                    1_usize,
                )
            };
            let dg_r = DeviceGraph::from_parts(
                client.clone(),
                Rc::new(comm),
                im,
                DeviceBuffer::from_host(&client, &offsets).unwrap(),
                DeviceBuffer::from_host(&client, &edges).unwrap(),
                DeviceBuffer::from_host(&client, &vwgt).unwrap(),
                DeviceBuffer::from_host(&client, &gids).unwrap(),
                total_w,
                num_edges,
            );
            let parts = DeviceBuffer::from_host(&client, &parts_h).unwrap();
            dg_r.quality(&parts, 2).unwrap()
        });
        assert_eq!(
            qs,
            vec![
                Quality {
                    edge_cut: 5,
                    part_weights: vec![4, 2],
                };
                2
            ]
        );

        // Two-rank collective quality with an empty rank (rank 1 owns 0 vertices): exercises the
        // empty-rank `extra_cap` pre-allocation path without reallocating on push.
        let qs_empty_rank = ThreadComm::run(2, |comm| {
            let rank = comm.rank();
            let (im, offsets, edges, vwgt, gids, parts_h, total_w, num_edges) = if rank == 0 {
                (
                    IndexMap::new(&comm, 2).unwrap(),
                    vec![0_u32, 1, 2],
                    vec![1_u32, 7, 0, 7],
                    vec![2_u32, 3],
                    vec![0_u32, 1],
                    vec![0_u32, 1],
                    5_u64,
                    2_usize,
                )
            } else {
                (
                    IndexMap::new(&comm, 0).unwrap(),
                    vec![0_u32],
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    0_u64,
                    0_usize,
                )
            };
            let dg_r = DeviceGraph::from_parts(
                client.clone(),
                Rc::new(comm),
                im,
                DeviceBuffer::from_host(&client, &offsets).unwrap(),
                DeviceBuffer::from_host(&client, &edges).unwrap(),
                DeviceBuffer::from_host(&client, &vwgt).unwrap(),
                DeviceBuffer::from_host(&client, &gids).unwrap(),
                total_w,
                num_edges,
            );
            let parts = DeviceBuffer::from_host(&client, &parts_h).unwrap();
            dg_r.quality(&parts, 2).unwrap()
        });
        assert_eq!(
            qs_empty_rank,
            vec![
                Quality {
                    edge_cut: 7,
                    part_weights: vec![2, 3],
                };
                2
            ]
        );
    }

    #[test]
    fn empty_native_rows_do_not_dispatch() {
        let client = tetraloma_device::Client::cpu().unwrap();
        let (partials, counts) = tetraloma_device::testing::record_backend_launches(|| {
            super::row_jobs(&client, 0, || 0u32, |_, _| panic!("empty job")).unwrap()
        });
        assert!(partials.is_empty());
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }

    #[test]
    fn part_weights_multi_cube_reaches_i32_max() {
        let client = test_client();
        // 16_384 vertices summing to exact i32::MAX = 2_147_483_647 = 16_383 * 131_072 + 131_071,
        // distributed across multiple cubes on every backend with 4 KiB CPU blocks and cap in [1, 6].
        let n = 16_384_usize;
        let mut vwgt = vec![131_072_u32; n];
        vwgt[n - 1] = 131_071;
        assert_eq!(
            vwgt.iter().map(|&w| u64::from(w)).sum::<u64>(),
            i32::MAX as u64
        );
        let g = undirected(n, &[], Some(vwgt), false);
        let dg = DeviceGraph::from_graph(&client, &g).unwrap();

        let all_zero_h = vec![0_u32; n];
        let all_zero = DeviceBuffer::from_host(&client, &all_zero_h).unwrap();
        let split_h: Vec<u32> = (0..n as u32).map(|u| u & 1).collect();
        let split = DeviceBuffer::from_host(&client, &split_h).unwrap();

        let want_all_zero = host_quality(&g, &all_zero_h, 2);
        assert_eq!(want_all_zero.part_weights, vec![i32::MAX as u64, 0]);
        let want_split = host_quality(&g, &split_h, 2);
        assert_eq!(want_split.part_weights.iter().sum::<u64>(), i32::MAX as u64);

        // End-to-end `DeviceGraph::quality` with real device limits (default and Scalar override).
        assert_eq!(dg.quality(&all_zero, 2).unwrap(), want_all_zero);
        assert_eq!(dg.quality(&split, 2).unwrap(), want_split);
        with_vector_size(VectorSizeOverride::Scalar, || {
            assert_eq!(dg.quality(&all_zero, 2).unwrap(), want_all_zero);
            assert_eq!(dg.quality(&split, 2).unwrap(), want_split);
        });

        // Multi-cube stress across injected cube_dim caps 1 and 6: exercises `compute_part_weights`
        // directly (matching `edge_cut_carry_reduction_above_u32_max`, since `reduce` rejects small
        // injected caps when a padded 16-element level cannot shrink on GPUs under Scalar/2-wide).
        let base = device_properties(&client);
        for cap in [1_u32, 6_u32] {
            if cap <= base.hardware.max_units_per_cube {
                let mut props = (*base).clone();
                props.hardware.max_units_per_cube = cap;
                props.hardware.max_cube_dim.0 = props.hardware.max_cube_dim.0.min(cap);
                let ((pw0, pw1), plans) = record_plans(|| {
                    with_properties(props, || {
                        with_cpu_block_bytes(4096, || {
                            (
                                compute_part_weights(&client, &all_zero, dg.vwgt(), n, 2).unwrap(),
                                compute_part_weights(&client, &split, dg.vwgt(), n, 2).unwrap(),
                            )
                        })
                    })
                });
                assert_eq!(pw0, want_all_zero.part_weights);
                assert_eq!(pw1, want_split.part_weights);
                let scalar_cubes: Vec<usize> = plans
                    .iter()
                    .filter(|(k, _)| *k == KernelKind::Scalar)
                    .map(|(_, p)| num_cubes(&p.cube_count).unwrap())
                    .collect();
                assert_eq!(scalar_cubes.len(), 2);
                assert!(
                    scalar_cubes.iter().all(|&c| c > 1),
                    "expected > 1 cube for cap={cap}, got {scalar_cubes:?}"
                );
            }
        }
    }

    #[test]
    fn quality_rejects_foreign_device_parts_and_agrees() {
        let client = test_client();
        let other = foreign_client();

        let g = undirected(3, &[(0, 1, 2)], Some(vec![1, 2, 3]), true);
        let dg = DeviceGraph::from_graph(&client, &g).unwrap();
        let foreign_parts = DeviceBuffer::from_host(&other, &[0_u32, 1, 0]).unwrap();
        let (err, plans) = record_plans(|| dg.quality(&foreign_parts, 2).unwrap_err());
        let check_error = |error: &GraphError| {
            if client.is_native_cpu() {
                assert!(matches!(error, GraphError::BackendMismatch), "{error:?}");
            } else {
                assert!(
                    matches!(error, GraphError::Server(ServerError::ForeignHandle { .. })),
                    "{error:?}"
                );
            }
        };
        check_error(&err);
        assert!(
            plans.is_empty(),
            "foreign-device quality must launch no kernels"
        );

        // Empty graph must also reject a foreign-device parts buffer without launching kernels.
        let dg_empty = DeviceGraph::from_graph(&client, &undirected(0, &[], None, false)).unwrap();
        let foreign_empty = DeviceBuffer::<u32>::from_host(&other, &[]).unwrap();
        let (err_empty, plans_empty) =
            record_plans(|| dg_empty.quality(&foreign_empty, 2).unwrap_err());
        check_error(&err_empty);
        assert!(plans_empty.is_empty());

        // Reverse direction: graph on `other`, parts on `client`.
        let dg_other = DeviceGraph::from_graph(&other, &g).unwrap();
        let local_parts = DeviceBuffer::from_host(&client, &[0_u32, 1, 0]).unwrap();
        let err_rev = dg_other.quality(&local_parts, 2).unwrap_err();
        check_error(&err_rev);

        // Multi-rank agreement: rank 1 passes a foreign parts buffer -> rank 1 gets the local error
        // and rank 0 gets RemoteFailure { rank: 1 }.
        let results = ThreadComm::run(2, |comm| {
            let rank = comm.rank();
            let im = IndexMap::new(&comm, 2).unwrap();
            let dg_r = DeviceGraph::from_parts(
                client.clone(),
                Rc::new(comm),
                im,
                DeviceBuffer::zeros(&client, 3).unwrap(),
                DeviceBuffer::uninit(&client, 0).unwrap(),
                DeviceBuffer::from_host(&client, &[1_u32, 1]).unwrap(),
                DeviceBuffer::from_host(&client, &[2 * rank as u32, 2 * rank as u32 + 1]).unwrap(),
                2,
                0,
            );
            let p_client = if rank == 1 { &other } else { &client };
            let parts = DeviceBuffer::from_host(p_client, &[0_u32, 1]).unwrap();
            dg_r.quality(&parts, 2)
        });
        assert!(
            matches!(results[0], Err(GraphError::RemoteFailure { rank: 1 })),
            "rank 0 expected RemoteFailure {{ rank: 1 }}, got {:?}",
            results[0]
        );
        check_error(results[1].as_ref().unwrap_err());
    }

    fn nparts_strategy() -> impl Strategy<Value = usize> {
        prop_oneof![6 => 1_usize..=32, 2 => 33_usize..=512, 1 => 513_usize..=MAX_PARTS]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn quality_matches_host_graph_metrics(
            n in 0_usize..=256,
            degree in 0_usize..=8,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            nparts in nparts_strategy(),
            seed in any::<u64>(),
        ) {
            let client = test_client();
            let mut rng = Rng(seed);
            let g = random_graph(n, degree * n / 2, weighted_v, weighted_e, &mut rng);
            let dg = DeviceGraph::from_graph(&client, &g).unwrap();
            let parts_h: Vec<u32> = (0..n).map(|_| rng.below(nparts as u64) as u32).collect();
            let parts_dev = DeviceBuffer::from_host(&client, &parts_h).unwrap();
            prop_assert_eq!(dg.quality(&parts_dev, nparts).unwrap(), host_quality(&g, &parts_h, nparts));
        }
    }
}
