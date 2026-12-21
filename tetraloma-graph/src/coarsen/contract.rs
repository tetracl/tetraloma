// Design: "Multilevel partitioning on devices", Contraction & Limits; ADR-0090.
//! Deterministic single-device graph contraction kernels.

use cubecl::prelude::*;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::{
    Client, DeviceBuffer, ReduceOp, SortKeys, debug_assert_bindings, exclusive_scan, gather,
    pad_len, radix_sort_owned, reduce, run_length, segmented_reduce,
};
use tetraloma_parallel::IndexMap;

use super::{Plan, UNMATCHED, compact};
use crate::validate::{check_len, validate_single_device};
use crate::{DeviceGraph, GraphError, Result};
use tetraloma_device::native_exec::{Access, borrow};

/// Leader numbering produced before edge contraction so `coarsen_hierarchy` can discard stalled
/// levels without contracting edges.
///
/// Constructed exclusively by [`number_leaders`], which keeps `partner`, `rep`, `is_leader`,
/// `leader_scan` and `n_coarse` consistent by construction.
pub(crate) struct LeaderNumbering<'a> {
    partner: &'a DeviceBuffer<u32>,
    rep: DeviceBuffer<u32>,
    is_leader: DeviceBuffer<u32>,
    leader_scan: DeviceBuffer<u32>,
    n_coarse: usize,
}

impl LeaderNumbering<'_> {
    /// Number of coarse vertices (`leader_scan[num_owned]`).
    pub(crate) fn n_coarse(&self) -> usize {
        self.n_coarse
    }
}

/// Output of contracting a single-device [`DeviceGraph`] under a vertex matching.
pub(crate) struct ContractedGraph {
    /// The contracted coarse graph on the device.
    pub(crate) graph: DeviceGraph,
    /// Map from each fine owned vertex to its coarse vertex index in `0..n_coarse`.
    pub(crate) fine_to_coarse: DeviceBuffer<u32>,
}

/// Writes `rep[u] = min(u, partner[u])` (or `u` when unmatched) and `is_leader[u] = (rep[u] == u)`.
#[cube(launch_unchecked)]
fn leader_flags_kernel(
    partner: &[u32],
    rep: &mut [u32],
    is_leader: &mut [u32],
    num_owned: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes to index 0 (`num_owned > 0`).
        let u_safe = if active { u } else { 0usize };
        let u_u32 = u_safe as u32;
        let r = min(u_u32, partner[u_safe]);
        let leader = select(r == u_u32, 1u32, 0u32);
        if active {
            rep[u] = r;
            is_leader[u] = leader;
        }
    }
}

/// Writes each coarse vertex's weight `vwgt[u] (+ vwgt[partner[u]])`, one writer per coarse vertex.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn coarse_vwgt_kernel(
    vwgt: &[u32],
    partner: &[u32],
    is_leader: &[u32],
    leader_scan: &[u32],
    coarse_vwgt: &mut [u32],
    num_owned: u32,
    last_local: u32,
    last_coarse_v: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes and unmatched partner indices (`num_owned > 0`).
        let u_safe = if active { u } else { 0usize };
        let leader = active && is_leader[u_safe] != 0u32;
        let p = partner[u_safe];
        let matched = leader && p != UNMATCHED && p != u_safe as u32;
        let p_safe = if matched {
            min(p, last_local) as usize
        } else {
            0usize
        };
        let sum = vwgt[u_safe] + select(matched, vwgt[p_safe], 0u32);
        let c = min(leader_scan[u_safe], last_coarse_v) as usize;
        if leader {
            coarse_vwgt[c] = sum;
        }
    }
}

/// Fills `out[i] = i` for `i in 0..len`.
#[cube(launch_unchecked)]
fn iota_kernel(out: &mut [u32], len: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let idx = first + i;
        if idx < len as usize {
            out[idx] = idx as u32;
        }
    }
}

/// Binary searches `offsets` (`num_owned + 1` entries) for `u` with `offsets[u] <= e < offsets[u + 1]`.
#[cube]
fn find_row(offsets: &[u32], num_owned: u32, e: u32) -> u32 {
    let mut lo = 0u32;
    let mut hi = num_owned;
    while lo + 1u32 < hi {
        let mid = lo + ((hi - lo) >> 1u32);
        if offsets[mid as usize] <= e {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Marks each fine edge `e` as `1` if its endpoints map to distinct coarse vertices (`cu != cv`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn count_kept_edges_kernel(
    offsets: &[u32],
    edges: &[u32],
    fine_to_coarse: &[u32],
    keep: &mut [u32],
    num_owned: u32,
    num_edges: u32,
    last_local: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let e = first + i;
        let active = e < num_edges as usize;
        // C27-safe: clamp inactive lanes to edge 0 (`num_edges > 0`, `num_owned > 0`).
        let e_safe = if active { e } else { 0usize };
        let u = find_row(offsets, num_owned, e_safe as u32);
        let v = edges[e_safe * 2];
        let cu = fine_to_coarse[min(u, last_local) as usize];
        let cv = fine_to_coarse[min(v, last_local) as usize];
        let flag = select(cu != cv, 1u32, 0u32);
        if active {
            keep[e] = flag;
        }
    }
}

/// Compacts non-self-loop edges into planar 2-word `SortKeys` `(cu, cv)` and payload `kept_w`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn compact_edges_kernel(
    offsets: &[u32],
    edges: &[u32],
    fine_to_coarse: &[u32],
    kept_offsets: &[u32],
    sort_keys_words: &mut [u32],
    kept_w: &mut [u32],
    num_owned: u32,
    num_edges: u32,
    last_local: u32,
    pad_kept: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    let pad = pad_kept as usize;
    for i in 0..items_per_unit as usize {
        let e = first + i;
        let active = e < num_edges as usize;
        // C27-safe: clamp inactive lanes to edge 0 (`num_edges > 0`, `num_owned > 0`).
        let e_safe = if active { e } else { 0usize };
        let u = find_row(offsets, num_owned, e_safe as u32);
        let idx = e_safe * 2;
        let v = edges[idx];
        let w = edges[idx + 1];
        let cu = fine_to_coarse[min(u, last_local) as usize];
        let cv = fine_to_coarse[min(v, last_local) as usize];
        let pos = kept_offsets[e_safe] as usize;
        if active && cu != cv {
            sort_keys_words[pos] = cu;
            sort_keys_words[pad + pos] = cv;
            kept_w[pos] = w;
        }
    }
}

/// Records `[row_start[cu], row_end[cu])` at run boundaries of sorted coarse row ids `cu`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn row_bounds_kernel(
    unique_keys_words: &[u32],
    row_start: &mut [u32],
    row_end: &mut [u32],
    m_coarse: u32,
    last_coarse_edge: u32,
    last_coarse_v: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for k in 0..items_per_unit as usize {
        let i = first + k;
        let active = i < m_coarse as usize;
        // C27-safe: clamp all read indices (`m_coarse > 0`, `n_coarse > 0`).
        let i_safe = if active { i } else { 0usize };
        let prev_cu = unique_keys_words[i_safe - min(i_safe, 1usize)];
        let cu = unique_keys_words[i_safe];
        let next_cu = unique_keys_words[min(i_safe + 1, last_coarse_edge as usize)];
        let cu_safe = min(cu, last_coarse_v) as usize;
        if active && (i == 0 || prev_cu != cu) {
            row_start[cu_safe] = i as u32;
        }
        if active && (i + 1 == m_coarse as usize || next_cu != cu) {
            row_end[cu_safe] = (i + 1) as u32;
        }
    }
}

/// Computes `row_counts[r] = row_end[r] - row_start[r]` for every coarse vertex `r`.
#[cube(launch_unchecked)]
fn row_counts_kernel(
    row_start: &[u32],
    row_end: &[u32],
    row_counts: &mut [u32],
    n_coarse: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for k in 0..items_per_unit as usize {
        let r = first + k;
        let active = r < n_coarse as usize;
        // C27-safe: clamp inactive lanes to index 0 (`n_coarse > 0`).
        let r_safe = if active { r } else { 0usize };
        let count = row_end[r_safe] - row_start[r_safe];
        if active {
            row_counts[r] = count;
        }
    }
}

/// Interleaves `(cv, coarse_w)` pairs into `coarse_edges`.
#[cube(launch_unchecked)]
fn interleave_edges_kernel(
    unique_keys_words: &[u32],
    coarse_w: &[u32],
    coarse_edges: &mut [u32],
    m_coarse: u32,
    pad_unique: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    let pad = pad_unique as usize;
    for k in 0..items_per_unit as usize {
        let i = first + k;
        let active = i < m_coarse as usize;
        // C27-safe: clamp inactive lanes to index 0 (`m_coarse > 0`).
        let i_safe = if active { i } else { 0usize };
        let cv = unique_keys_words[pad + i_safe];
        let w = coarse_w[i_safe];
        if active {
            coarse_edges[i * 2] = cv;
            coarse_edges[i * 2 + 1] = w;
        }
    }
}

fn to_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| GraphError::TooLarge)
}

/// Numbers coarse leaders in canonical endpoint order (`min(u, partner[u])`).
pub(crate) fn number_leaders<'a>(
    client: &Client,
    partner: &'a DeviceBuffer<u32>,
) -> Result<LeaderNumbering<'a>> {
    let num_owned = partner.len();
    if num_owned > i32::MAX as usize {
        return Err(GraphError::TooLarge);
    }
    if num_owned == 0 {
        return Ok(LeaderNumbering {
            partner,
            rep: DeviceBuffer::uninit(client, 0)?,
            is_leader: DeviceBuffer::uninit(client, 0)?,
            leader_scan: DeviceBuffer::zeros(client, 1)?,
            n_coarse: 0,
        });
    }
    let plan = Plan::scalar(client, num_owned)?;
    let (mut rep, mut is_leader) = (
        DeviceBuffer::<u32>::uninit(client, num_owned)?,
        DeviceBuffer::<u32>::uninit(client, num_owned)?,
    );
    match &plan {
        Plan::Native(plan) => {
            let [partners, mut reps, mut flags] = borrow([
                Access::read(partner)?,
                Access::write(&mut rep)?,
                Access::write(&mut is_leader)?,
            ])?;
            let partners = partners.slice::<u32>();
            plan.for_each_slices_mut(
                [
                    &mut reps.slice_mut::<u32>()[..num_owned],
                    &mut flags.slice_mut::<u32>()[..num_owned],
                ],
                |start, [reps, flags]| {
                    for i in 0..reps.len() {
                        let u = start + i;
                        reps[i] = partners[u].min(u as u32);
                        flags[i] = u32::from(reps[i] == u as u32);
                    }
                },
            );
        }
        Plan::Cube(plan) => {
            debug_assert_bindings(client, 3);
            // SAFETY: `partner`, `rep` and `is_leader` have `num_owned > 0` entries; all accesses stay in bounds.
            unsafe {
                leader_flags_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    partner.as_cubecl()?.arg(),
                    rep.as_cubecl()?.arg(),
                    is_leader.as_cubecl()?.arg(),
                    num_owned as u32,
                    plan.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    let leader_scan = exclusive_scan(&is_leader)?;
    let n_coarse = reduce(&is_leader, ReduceOp::Sum)?.to_host()?[0] as usize;
    Ok(LeaderNumbering {
        partner,
        rep,
        is_leader,
        leader_scan,
        n_coarse,
    })
}

/// Contracts `graph` using precomputed `leaders`, checking `wdeg <= 2^31 - 1`.
pub(crate) fn contract_with_leaders(
    graph: &DeviceGraph,
    leaders: LeaderNumbering<'_>,
) -> Result<ContractedGraph> {
    validate_single_device(graph)?;
    let client = graph.client();
    let num_owned = graph.index_map().num_owned();
    check_len(num_owned, leaders.partner.len())?;
    if num_owned > i32::MAX as usize {
        return Err(GraphError::TooLarge);
    }
    if num_owned == 0 {
        return Ok(ContractedGraph {
            graph: DeviceGraph::from_parts(
                client.clone(),
                graph.comm_rc(),
                IndexMap::new(graph.comm(), 0)?,
                DeviceBuffer::zeros(client, 1)?,
                DeviceBuffer::uninit(client, 0)?,
                DeviceBuffer::uninit(client, 0)?,
                DeviceBuffer::uninit(client, 0)?,
                0,
                0,
            ),
            fine_to_coarse: DeviceBuffer::uninit(client, 0)?,
        });
    }
    let n_coarse = leaders.n_coarse;
    debug_assert!(n_coarse >= 1 && n_coarse <= num_owned);
    let (n, last_local, nc, last_coarse_v) = (
        num_owned as u32,
        (num_owned - 1) as u32,
        n_coarse as u32,
        (n_coarse - 1) as u32,
    );
    let fine_to_coarse = gather(&leaders.leader_scan, &leaders.rep)?;
    drop(leaders.rep);

    let plan_owned = Plan::scalar(client, num_owned)?;
    let mut coarse_vwgt = DeviceBuffer::<u32>::uninit(client, n_coarse)?;
    match &plan_owned {
        Plan::Native(plan) => {
            let [weights, partners, scan, mut dst] = borrow([
                Access::read(graph.vwgt())?,
                Access::read(leaders.partner)?,
                Access::read(&leaders.leader_scan)?,
                Access::write(&mut coarse_vwgt)?,
            ])?;
            let weights = weights.slice::<u32>();
            let partners = partners.slice::<u32>();
            let scan = &scan.slice::<u32>()[..=num_owned];
            plan.for_each_mut(&mut dst.slice_mut::<u32>()[..n_coarse], |start, out| {
                let mut u = scan.partition_point(|&x| (x as usize) < start);
                for weight in out {
                    while scan[u] == scan[u + 1] {
                        u += 1;
                    }
                    *weight = weights[u];
                    let p = partners[u];
                    if p != UNMATCHED && p != u as u32 {
                        *weight += weights[p as usize];
                    }
                    u += 1;
                }
            });
        }
        Plan::Cube(plan_owned) => {
            debug_assert_bindings(client, 5);
            // SAFETY: `vwgt`, `partner`, `is_leader` have `num_owned` entries (`leader_scan` has
            // `num_owned + 1`); reads clamp to `<= last_local` and writes clamp to `<= last_coarse_v`.
            // Because `leaders` is constructed only by `number_leaders`, every leader has a unique
            // `leader_scan[u] < n_coarse = coarse_vwgt.len()`.
            unsafe {
                coarse_vwgt_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_owned.cube_count.clone(),
                    plan_owned.cube_dim,
                    graph.vwgt().as_cubecl()?.arg(),
                    leaders.partner.as_cubecl()?.arg(),
                    leaders.is_leader.as_cubecl()?.arg(),
                    leaders.leader_scan.as_cubecl()?.arg(),
                    coarse_vwgt.as_cubecl()?.arg(),
                    n,
                    last_local,
                    last_coarse_v,
                    plan_owned.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    drop((leaders.is_leader, leaders.leader_scan));

    let plan_coarse = Plan::scalar(client, n_coarse)?;
    let mut coarse_global_ids = DeviceBuffer::<u32>::uninit(client, n_coarse)?;
    match &plan_coarse {
        Plan::Native(plan) => {
            let [mut ids] = borrow([Access::write(&mut coarse_global_ids)?])?;
            plan.for_each_mut(&mut ids.slice_mut::<u32>()[..n_coarse], |start, out| {
                for (i, id) in out.iter_mut().enumerate() {
                    *id = (start + i) as u32;
                }
            });
        }
        Plan::Cube(plan_coarse) => {
            debug_assert_bindings(client, 1);
            // SAFETY: `coarse_global_ids` has `n_coarse > 0` entries; writes stay in `< n_coarse`.
            unsafe {
                iota_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_coarse.cube_count.clone(),
                    plan_coarse.cube_dim,
                    coarse_global_ids.as_cubecl()?.arg(),
                    nc,
                    plan_coarse.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }

    let (offsets, edges, m_coarse) = contract_edges(
        graph,
        &fine_to_coarse,
        &plan_coarse,
        n,
        last_local,
        n_coarse,
    )?;
    let coarse = DeviceGraph::from_parts(
        client.clone(),
        graph.comm_rc(),
        IndexMap::new(graph.comm(), n_coarse)?,
        offsets,
        edges,
        coarse_vwgt,
        coarse_global_ids,
        graph.total_weight(),
        m_coarse,
    );
    Ok(ContractedGraph {
        graph: coarse,
        fine_to_coarse,
    })
}

fn contract_edges(
    graph: &DeviceGraph,
    fine_to_coarse: &DeviceBuffer<u32>,
    plan_coarse: &Plan,
    n: u32,
    last_local: u32,
    n_coarse: usize,
) -> Result<(DeviceBuffer<u32>, DeviceBuffer<u32>, usize)> {
    let client = graph.client();
    let num_edges = graph.num_edges();
    let empty = || -> Result<_> {
        Ok((
            DeviceBuffer::zeros(client, n_coarse + 1)?,
            DeviceBuffer::uninit(client, 0)?,
            0,
        ))
    };
    if num_edges == 0 {
        return empty();
    }
    to_u32(num_edges.checked_mul(2).ok_or(GraphError::TooLarge)?)?;
    let m = to_u32(num_edges)?;
    let plan_edges = Plan::scalar(client, num_edges)?;
    let mut keep = DeviceBuffer::<u32>::uninit(client, num_edges)?;
    match &plan_edges {
        Plan::Native(plan) => {
            let [offsets, edges, map, mut dst] = borrow([
                Access::read(graph.offsets())?,
                Access::read(graph.edges())?,
                Access::read(fine_to_coarse)?,
                Access::write(&mut keep)?,
            ])?;
            let offsets = &offsets.slice::<u32>()[..=n as usize];
            let edges = edges.slice::<u32>().as_chunks::<2>().0;
            let map = map.slice::<u32>();
            plan.for_each_mut(&mut dst.slice_mut::<u32>()[..num_edges], |start, out| {
                let mut u = offsets.partition_point(|&x| x <= start as u32) - 1;
                for (i, flag) in out.iter_mut().enumerate() {
                    let e = start + i;
                    while offsets[u + 1] <= e as u32 {
                        u += 1;
                    }
                    *flag = u32::from(map[u] != map[edges[e][0] as usize]);
                }
            });
        }
        Plan::Cube(plan_edges) => {
            debug_assert_bindings(client, 4);
            // SAFETY: `offsets` (`num_owned + 1`), `edges` (`2 * num_edges`), `fine_to_coarse` (`num_owned`),
            // and `keep` (`num_edges`) are all indexed within clamped bounds.
            unsafe {
                count_kept_edges_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_edges.cube_count.clone(),
                    plan_edges.cube_dim,
                    graph.offsets().as_cubecl()?.arg(),
                    graph.edges().as_cubecl()?.arg(),
                    fine_to_coarse.as_cubecl()?.arg(),
                    keep.as_cubecl()?.arg(),
                    n,
                    m,
                    last_local,
                    plan_edges.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }

    let m_kept = reduce(&keep, ReduceOp::Sum)?.to_host()?[0] as usize;
    if m_kept == 0 {
        return empty();
    }
    let kept_offsets = exclusive_scan(&keep)?;
    drop(keep);
    let pad_kept = to_u32(pad_len(m_kept)?)?;
    let mut sort_keys = SortKeys::uninit(client, m_kept, 2)?;
    to_u32(sort_keys.words().padded_len())?;
    let mut kept_w = DeviceBuffer::<u32>::uninit(client, m_kept)?;
    match &plan_edges {
        Plan::Native(plan) => {
            let [offsets, edges, map, scan, mut keys, mut weights] = borrow([
                Access::read(graph.offsets())?,
                Access::read(graph.edges())?,
                Access::read(fine_to_coarse)?,
                Access::read(&kept_offsets)?,
                Access::write(sort_keys.words_mut())?,
                Access::write(&mut kept_w)?,
            ])?;
            let offsets = &offsets.slice::<u32>()[..=n as usize];
            let edges = edges.slice::<u32>().as_chunks::<2>().0;
            let map = map.slice::<u32>();
            let mut row = None;
            compact(
                plan,
                &scan.slice::<u32>()[..=num_edges],
                keys.slice_mut::<u32>(),
                &mut weights.slice_mut::<u32>()[..m_kept],
                move |e| {
                    let u =
                        row.get_or_insert_with(|| offsets.partition_point(|&x| x <= e as u32) - 1);
                    while offsets[*u + 1] <= e as u32 {
                        *u += 1;
                    }
                    let [v, w] = edges[e];
                    [map[*u], map[v as usize], w]
                },
            );
        }
        Plan::Cube(plan_edges) => {
            debug_assert_bindings(client, 6);
            // SAFETY: `kept_offsets` has `num_edges + 1`; each kept edge writes a unique `pos < m_kept <= pad_kept`
            // into `sort_keys` (`2 * pad_kept`) and `kept_w` (`m_kept`).
            unsafe {
                compact_edges_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_edges.cube_count.clone(),
                    plan_edges.cube_dim,
                    graph.offsets().as_cubecl()?.arg(),
                    graph.edges().as_cubecl()?.arg(),
                    fine_to_coarse.as_cubecl()?.arg(),
                    kept_offsets.as_cubecl()?.arg(),
                    sort_keys.words().as_cubecl()?.arg(),
                    kept_w.as_cubecl()?.arg(),
                    n,
                    m,
                    last_local,
                    pad_kept,
                    plan_edges.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    drop(kept_offsets);

    let (sorted_keys, sorted_w) = radix_sort_owned(sort_keys, kept_w)?;
    let runs = run_length(&sorted_keys)?;
    drop(sorted_keys);
    let m_coarse = runs.keys.len();
    debug_assert!(m_coarse >= 1);
    to_u32(runs.keys.words().padded_len())?;
    let coarse_w = segmented_reduce(&sorted_w, &runs.offsets, ReduceOp::Sum)?;
    drop((sorted_w, runs.offsets));

    let (mc, last_e, last_v) = (
        to_u32(m_coarse)?,
        to_u32(m_coarse - 1)?,
        (n_coarse - 1) as u32,
    );
    let pad_unique = to_u32(pad_len(m_coarse)?)?;
    let plan_mc = Plan::scalar(client, m_coarse)?;
    let (mut row_start, mut row_end) = (
        DeviceBuffer::<u32>::zeros(client, n_coarse)?,
        DeviceBuffer::<u32>::zeros(client, n_coarse)?,
    );
    match (plan_coarse, &plan_mc) {
        (Plan::Native(plan), _) => {
            debug_assert_eq!(plan.padded_len(), pad_len(n_coarse)?);
            let [keys, mut starts, mut ends] = borrow([
                Access::read(runs.keys.words())?,
                Access::write(&mut row_start)?,
                Access::write(&mut row_end)?,
            ])?;
            let rows = &keys.slice::<u32>()[..m_coarse];
            // Own whole rows, including empty ones. Find each job's first edge
            // once and advance through the sorted row ids in order.
            plan.for_each_slices_mut(
                [
                    &mut starts.slice_mut::<u32>()[..n_coarse],
                    &mut ends.slice_mut::<u32>()[..n_coarse],
                ],
                |start, [starts, ends]| {
                    let mut e = rows.partition_point(|&r| r < start as u32);
                    for i in 0..starts.len() {
                        starts[i] = e as u32;
                        while e < rows.len() && rows[e] == (start + i) as u32 {
                            e += 1;
                        }
                        ends[i] = e as u32;
                    }
                },
            );
        }
        (_, Plan::Cube(plan_mc)) => {
            debug_assert_bindings(client, 3);
            // SAFETY: `runs.keys.words()` has `>= m_coarse > 0` word-0 entries; `row_start`/`row_end` have
            // `n_coarse > 0` entries; sorted `cu` guarantees one writer per distinct `cu`.
            unsafe {
                row_bounds_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_mc.cube_count.clone(),
                    plan_mc.cube_dim,
                    runs.keys.words().as_cubecl()?.arg(),
                    row_start.as_cubecl()?.arg(),
                    row_end.as_cubecl()?.arg(),
                    mc,
                    last_e,
                    last_v,
                    plan_mc.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
        _ => unreachable!("vertex and edge plans belong to the same client"),
    }

    let mut row_counts = DeviceBuffer::<u32>::uninit(client, n_coarse)?;
    match plan_coarse {
        Plan::Native(plan) => {
            let [starts, ends, mut dst] = borrow([
                Access::read(&row_start)?,
                Access::read(&row_end)?,
                Access::write(&mut row_counts)?,
            ])?;
            let starts = starts.slice::<u32>();
            let ends = ends.slice::<u32>();
            plan.for_each_mut(&mut dst.slice_mut::<u32>()[..n_coarse], |start, out| {
                for (i, count) in out.iter_mut().enumerate() {
                    *count = ends[start + i] - starts[start + i];
                }
            });
        }
        Plan::Cube(plan_coarse) => {
            debug_assert_bindings(client, 3);
            // SAFETY: `row_start`, `row_end` and `row_counts` each have `n_coarse > 0` entries.
            unsafe {
                row_counts_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_coarse.cube_count.clone(),
                    plan_coarse.cube_dim,
                    row_start.as_cubecl()?.arg(),
                    row_end.as_cubecl()?.arg(),
                    row_counts.as_cubecl()?.arg(),
                    n_coarse as u32,
                    plan_coarse.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    drop((row_start, row_end));
    let coarse_offsets = exclusive_scan(&row_counts)?;
    drop(row_counts);

    let coarse_edges_words = m_coarse.checked_mul(2).ok_or(GraphError::TooLarge)?;
    to_u32(coarse_edges_words)?;
    let mut coarse_edges = DeviceBuffer::<u32>::uninit(client, coarse_edges_words)?;
    match &plan_mc {
        Plan::Native(plan) => {
            let [keys, weights, mut dst] = borrow([
                Access::read(runs.keys.words())?,
                Access::read(&coarse_w)?,
                Access::write(&mut coarse_edges)?,
            ])?;
            let neighbours = &keys.slice::<u32>()[pad_unique as usize..];
            let weights = weights.slice::<u32>();
            let pairs = dst.slice_mut::<u32>().as_chunks_mut::<2>().0;
            plan.for_each_mut(&mut pairs[..m_coarse], |start, out| {
                for (i, edge) in out.iter_mut().enumerate() {
                    *edge = [neighbours[start + i], weights[start + i]];
                }
            });
        }
        Plan::Cube(plan_mc) => {
            debug_assert_bindings(client, 3);
            // SAFETY: `runs.keys.words()` has `2 * pad_unique`, `coarse_w` has `m_coarse`, `coarse_edges` has
            // `2 * m_coarse`; writes stay in `< 2 * m_coarse`.
            unsafe {
                interleave_edges_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_mc.cube_count.clone(),
                    plan_mc.cube_dim,
                    runs.keys.words().as_cubecl()?.arg(),
                    coarse_w.as_cubecl()?.arg(),
                    coarse_edges.as_cubecl()?.arg(),
                    mc,
                    pad_unique,
                    plan_mc.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    drop(runs.keys);

    // Overflow-free in u32: each coarse vertex merges <= 2 fine vertices of wdeg <= 2^31 - 1,
    // so every coarse row's weighted degree is <= 2^32 - 2 <= u32::MAX.
    let wdeg = segmented_reduce(&coarse_w, &coarse_offsets, ReduceOp::Sum)?;
    drop(coarse_w);
    if reduce(&wdeg, ReduceOp::Max)?.to_host()?[0] > i32::MAX as u32 {
        return Err(GraphError::TooLarge);
    }
    Ok((coarse_offsets, coarse_edges, m_coarse))
}

/// Numbers leaders and contracts `graph` under `partner`.
pub(crate) fn contract(
    graph: &DeviceGraph,
    partner: &DeviceBuffer<u32>,
) -> Result<ContractedGraph> {
    let leaders = number_leaders(graph.client(), partner)?;
    contract_with_leaders(graph, leaders)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use tetraloma_device::testing::{record_plans, with_vector_size};
    use tetraloma_device::{DeviceBuffer, KernelKind, VectorSizeOverride, gather};
    use tetraloma_parallel::{IndexMap, Serial};
    use tetraloma_partition::{Graph, PartitionError};
    use tetraloma_testing_base::test_client;

    use super::{contract, contract_with_leaders, number_leaders};
    use crate::coarsen::matching::heavy_edge_match;
    use crate::coarsen::two_hop::two_hop_match;
    use crate::coarsen::{UNMATCHED, pair_weight_cap};
    use crate::quality::tests::{Rng, random_graph, undirected};
    use crate::testing::to_host_graph;
    use crate::{DeviceGraph, GraphError, Result};

    /// Exact host reference of section 34's single-device contraction and weighted-degree check.
    fn host_contract(g: &Graph, partner: &[u32]) -> Result<(Graph, Vec<u32>, Vec<u32>)> {
        let n = g.num_vertices();
        let vwgt = g.vwgt.clone().unwrap_or_else(|| vec![1; n]);
        let (mut f2c, mut lid, mut nc) = (vec![0_u32; n], vec![0_u32; n], 0_u32);
        for (u, &p) in partner.iter().enumerate() {
            if (u as u32).min(p) == u as u32 {
                lid[u] = nc;
                nc += 1;
            }
        }
        let mut c_vwgt = vec![0_u32; nc as usize];
        for (u, &p) in partner.iter().enumerate() {
            let c = lid[(u as u32).min(p) as usize];
            f2c[u] = c;
            c_vwgt[c as usize] += vwgt[u];
        }
        let mut rows: Vec<BTreeMap<u32, u64>> = vec![BTreeMap::new(); nc as usize];
        for u in 0..n {
            let cu = f2c[u] as usize;
            for idx in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                let cv = f2c[g.adjncy[idx] as usize];
                if cv as usize != cu {
                    let w = g.adjwgt.as_ref().map_or(1_u64, |a| u64::from(a[idx]));
                    *rows[cu].entry(cv).or_insert(0) += w;
                }
            }
        }
        let (mut xadj, mut adjncy, mut adjwgt) = (vec![0_u32], Vec::new(), Vec::new());
        for row in &rows {
            if row.values().sum::<u64>() > i32::MAX as u64 {
                return Err(GraphError::TooLarge);
            }
            for (&cv, &w) in row {
                adjncy.push(cv);
                adjwgt.push(w as u32);
            }
            xadj.push(adjncy.len() as u32);
        }
        let coarse = Graph {
            xadj,
            adjncy,
            vwgt: Some(c_vwgt),
            adjwgt: Some(adjwgt),
        };
        Ok((coarse, (0..nc).collect(), f2c))
    }

    fn check(dg: &DeviceGraph, partner: &[u32], validate_host: bool) -> (DeviceGraph, Vec<u32>) {
        let host_in = to_host_graph(dg).unwrap();
        let p_dev = DeviceBuffer::from_host(dg.client(), partner).unwrap();
        let leaders = number_leaders(dg.client(), &p_dev).unwrap();
        let (want_g, want_gids, want_f2c) = host_contract(&host_in.graph, partner).unwrap();
        assert_eq!(leaders.n_coarse(), want_g.num_vertices());
        let out = contract_with_leaders(dg, leaders).unwrap();
        let got_f2c = out.fine_to_coarse.to_host().unwrap();
        let got_host = to_host_graph(&out.graph).unwrap();
        assert_eq!(
            (&got_f2c, &got_host.global_ids, &got_host.graph),
            (&want_f2c, &want_gids, &want_g)
        );
        assert_eq!(
            (out.graph.total_weight(), out.graph.num_edges()),
            (dg.total_weight(), want_g.adjncy.len())
        );
        if validate_host {
            got_host.graph.validate().unwrap();
        }
        (out.graph, got_f2c)
    }

    fn synthetic_graph(xadj: &[u32], edges: &[u32], vwgt: &[u32]) -> DeviceGraph {
        let client = test_client();
        let n = vwgt.len();
        DeviceGraph::from_parts(
            client.clone(),
            Rc::new(Serial),
            IndexMap::new(&Serial, n).unwrap(),
            DeviceBuffer::from_host(&client, xadj).unwrap(),
            DeviceBuffer::from_host(&client, edges).unwrap(),
            DeviceBuffer::from_host(&client, vwgt).unwrap(),
            DeviceBuffer::from_host(&client, &(0..n as u32).collect::<Vec<_>>()).unwrap(),
            vwgt.iter().map(|&w| u64::from(w)).sum(),
            edges.len() / 2,
        )
    }

    #[test]
    fn contract_empty_isolated_single_edge_and_validation() {
        const U: u32 = UNMATCHED;
        let client = test_client();
        let upload = |g: &Graph| DeviceGraph::from_graph(&client, g).unwrap();

        let (c_empty, f2c_empty) = check(&upload(&undirected(0, &[], None, false)), &[], true);
        assert_eq!(
            (c_empty.index_map().num_owned(), c_empty.num_edges()),
            (0, 0)
        );
        assert!(f2c_empty.is_empty());

        let dg_iso = upload(&undirected(5, &[], Some(vec![3, 0, 5, 2, 1]), false));
        check(&dg_iso, &[U; 5], true);
        check(&dg_iso, &[1, 0, U, 4, 3], true);

        let dg_one = upload(&undirected(2, &[(0, 1, 7)], Some(vec![4, 9]), true));
        let (c_one, _) = check(&dg_one, &[1, 0], true);
        assert_eq!((c_one.index_map().num_owned(), c_one.num_edges()), (1, 0));
        check(&dg_one, &[U, U], true);

        let bad_p = DeviceBuffer::from_host(&client, &[U]).unwrap();
        assert!(matches!(
            contract(&dg_one, &bad_p),
            Err(GraphError::LengthMismatch {
                expected: 2,
                found: 1
            })
        ));
        let bad_l = number_leaders(&client, &bad_p).unwrap();
        assert!(matches!(
            contract_with_leaders(&dg_one, bad_l),
            Err(GraphError::LengthMismatch {
                expected: 2,
                found: 1
            })
        ));
    }

    #[test]
    fn contract_parallel_merge_disconnected_and_cut_conservation() {
        const U: u32 = UNMATCHED;
        let client = test_client();
        // Isolated vertices (0, 4, 8), K4 ({1,2,3,5}) with 4 parallel edges merging to weight 38,
        // and matched pair {6,7} whose edge vanishes as a self-loop.
        let edges = [
            (1, 2, 3),
            (1, 3, 5),
            (1, 5, 7),
            (2, 3, 11),
            (2, 5, 13),
            (3, 5, 17),
            (6, 7, 19),
        ];
        let dg = DeviceGraph::from_graph(
            &client,
            &undirected(9, &edges, Some(vec![2, 4, 6, 8, 1, 10, 3, 5, 7]), true),
        )
        .unwrap();
        let (coarse, f2c) = check(&dg, &[U, 5, 3, 2, U, 1, 7, 6, U], true);
        let nc = coarse.index_map().num_owned();
        assert_eq!(nc, 6);

        let f2c_dev = DeviceBuffer::from_host(&client, &f2c).unwrap();
        let mut rng = Rng(0x205a_cafe);
        for nparts in 2..=6 {
            let c_parts: Vec<u32> = (0..nc).map(|_| rng.below(nparts as u64) as u32).collect();
            let c_dev = DeviceBuffer::from_host(&client, &c_parts).unwrap();
            let f_dev = gather(&c_dev, &f2c_dev).unwrap();
            assert_eq!(
                coarse.quality(&c_dev, nparts).unwrap(),
                dg.quality(&f_dev, nparts).unwrap()
            );
        }
    }

    #[test]
    fn contract_star_hub_multi_cube_vector_invariance_and_plans() {
        let client = test_client();

        // 10,000-leaf star: O(log n) binary search on a high-degree hub after heavy-edge + two-hop.
        let leaves = 10_000_u32;
        let star = Graph {
            xadj: [0, leaves]
                .into_iter()
                .chain((1..=leaves).map(|i| leaves + i))
                .collect(),
            adjncy: (1..=leaves)
                .chain(std::iter::repeat_n(0, leaves as usize))
                .collect(),
            vwgt: None,
            adjwgt: None,
        };
        let dg_star = DeviceGraph::from_graph(&client, &star).unwrap();
        let w_cap = pair_weight_cap(dg_star.total_weight(), 8);
        let hem = heavy_edge_match(&dg_star, w_cap, 0, 0).unwrap();
        let (star_partner, star_triggered) = two_hop_match(&dg_star, hem, w_cap).unwrap();
        assert!(star_triggered);
        let (c_star, _) = check(&dg_star, &star_partner.to_host().unwrap(), true);
        assert_eq!(c_star.index_map().num_owned(), 5_001);

        // Multi-cube random weighted graph: Scalar vs Widest identity + LaunchPlan kind check.
        let mut rng = Rng(0x205a_1234);
        let dg = DeviceGraph::from_graph(&client, &random_graph(513, 1800, true, true, &mut rng))
            .unwrap();
        let w_cap_r = pair_weight_cap(dg.total_weight(), 4).max(150);
        let m = heavy_edge_match(&dg, w_cap_r, 7, 1).unwrap();
        let (partner_r, _) = two_hop_match(&dg, m, w_cap_r).unwrap();
        let run = || {
            let out = contract(&dg, &partner_r).unwrap();
            (
                to_host_graph(&out.graph).unwrap(),
                out.fine_to_coarse.to_host().unwrap(),
            )
        };
        let ((sc_out, sc_f2c), plans) =
            record_plans(|| with_vector_size(VectorSizeOverride::Scalar, run));
        let (wi_out, wi_f2c) = with_vector_size(VectorSizeOverride::Widest, run);
        assert_eq!((&sc_out, &sc_f2c), (&wi_out, &wi_f2c));
        let host_in = to_host_graph(&dg).unwrap();
        let (want_g, want_gids, want_f2c) =
            host_contract(&host_in.graph, &partner_r.to_host().unwrap()).unwrap();
        assert_eq!(
            (sc_out.graph, sc_out.global_ids, sc_f2c),
            (want_g, want_gids, want_f2c)
        );
        assert!(plans.iter().any(|(k, _)| *k == KernelKind::Scalar));
        assert!(plans.iter().all(|(k, _)| matches!(
            k,
            KernelKind::Scalar
                | KernelKind::Fill
                | KernelKind::Copy
                | KernelKind::Reduce
                | KernelKind::ScanTile
                | KernelKind::SortDigits
                | KernelKind::Gather
                | KernelKind::Pack
        )));
    }

    #[test]
    fn contract_weighted_degree_limit_returns_too_large() {
        const U: u32 = UNMATCHED;
        let client = test_client();
        let half_plus = (1_u32 << 30) + 1; // 2^30 + 1 <= i32::MAX; sum 2^31 + 2 > i32::MAX.
        let dg_over = synthetic_graph(
            &[0, 1, 2, 3, 4],
            &[2, half_plus, 3, half_plus, 0, half_plus, 1, half_plus],
            &[1, 1, 1, 1],
        );
        // Parallel merge -> single edge of weight 2^31 + 2 -> TooLarge.
        let p_merge = DeviceBuffer::from_host(&client, &[1, 0, 3, 2]).unwrap();
        assert!(matches!(
            contract(&dg_over, &p_merge),
            Err(GraphError::TooLarge)
        ));
        // Two distinct edges summing to row weighted degree 2^31 + 2 -> TooLarge.
        let p_row = DeviceBuffer::from_host(&client, &[1, 0, U, U]).unwrap();
        assert!(matches!(
            contract(&dg_over, &p_row),
            Err(GraphError::TooLarge)
        ));

        // Exact per-vertex boundary 2^30 + (2^30 - 1) = 2^31 - 1 == i32::MAX succeeds on device
        // (even though host Graph::validate rejects total directed edge weight 2 * i32::MAX).
        let (w0, w1) = (1_u32 << 30, (1_u32 << 30) - 1);
        let dg_exact = synthetic_graph(&[0, 1, 2, 3, 4], &[2, w0, 3, w1, 0, w0, 1, w1], &[1; 4]);
        let (c_exact, _) = check(&dg_exact, &[1, 0, 3, 2], false);
        assert_eq!(
            c_exact.edges().to_host().unwrap(),
            [1, i32::MAX as u32, 0, i32::MAX as u32]
        );
        assert!(matches!(
            to_host_graph(&c_exact).unwrap().graph.validate(),
            Err(PartitionError::TooLarge)
        ));
    }

    #[test]
    fn native_row_bounds_uses_vertex_plan_when_edges_outnumber_vertices() {
        // 512 disjoint K_8 cliques + 64 isolated vertices (32 in the middle, 32 at the end):
        // pairing each clique into 4 vertices gives n_coarse = 2112 (pad_len = 2112 > 2 * 1024,
        // so threads = 2, 4 split row_bounds across multiple jobs with non-zero start offsets)
        // while m_coarse = 512 * 12 = 6144 (pad_len = 6144 != pad_len(n_coarse)).
        const CLIQUES: usize = 512;
        const HALF_ISO: usize = 32;
        let num_vertices = CLIQUES * 8 + 2 * HALF_ISO;
        let mut edges = Vec::with_capacity(CLIQUES * 28);
        let mut partner = Vec::with_capacity(num_vertices);
        let mut base = 0_u32;
        for c in 0..CLIQUES {
            if c == CLIQUES / 2 {
                partner.extend(std::iter::repeat_n(UNMATCHED, HALF_ISO));
                base += HALF_ISO as u32;
            }
            for u in 0..8_u32 {
                for v in (u + 1)..8_u32 {
                    edges.push((base + u, base + v, 1 + ((u + v) % 5)));
                }
                partner.push(base + (u ^ 1));
            }
            base += 8;
        }
        partner.extend(std::iter::repeat_n(UNMATCHED, HALF_ISO));

        let host = undirected(num_vertices, &edges, Some(vec![1; num_vertices]), true);
        let (want_g, want_gids, want_f2c) = host_contract(&host, &partner).unwrap();

        for threads in [1usize, 2, 4] {
            let client = tetraloma_device::Client::cpu_with_threads(threads).unwrap();
            let dg = DeviceGraph::from_graph(&client, &host).unwrap();
            let p = DeviceBuffer::from_host(&client, &partner).unwrap();
            let (out, counts) = tetraloma_device::testing::record_backend_launches(|| {
                tetraloma_device::testing::with_cpu_units(tetraloma_device::CpuUnits::All, || {
                    tetraloma_device::testing::with_cpu_block_bytes(4096, || {
                        contract(&dg, &p).unwrap()
                    })
                })
            });
            assert!(counts.native > 0 && counts.cubecl == 0);
            let got = to_host_graph(&out.graph).unwrap();
            assert_eq!(got.graph.num_vertices(), CLIQUES * 4 + 2 * HALF_ISO);
            assert_eq!(got.graph.adjncy.len(), CLIQUES * 12);
            assert_eq!(
                (
                    got.graph,
                    got.global_ids,
                    out.fine_to_coarse.to_host().unwrap()
                ),
                (want_g.clone(), want_gids.clone(), want_f2c.clone())
            );
        }
    }
}
