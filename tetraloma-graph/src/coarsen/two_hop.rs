// Design: "Multilevel partitioning on devices", Two-hop matching; ADR-0090.
//! Deterministic two-hop matching kernels.

use cubecl::prelude::*;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::{
    DeviceBuffer, SortKeys, debug_assert_bindings, exclusive_scan, pad_len, radix_sort_owned,
    unique_by_key_runs,
};

use super::matching::HeavyEdgeMatching;
use super::{Plan, UNMATCHED, compact};
use crate::validate::{check_len, validate_single_device};
use crate::{DeviceGraph, GraphError, Result};
use tetraloma_device::native_exec::{Access, borrow};

/// Marks each owned vertex as `1` if unmatched (`partner[u] == UNMATCHED`), else `0`.
#[cube(launch_unchecked)]
fn unmatched_flags_kernel(
    partner: &[u32],
    unmatched_flag: &mut [u32],
    num_owned: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes to index 0 (`num_owned > 0`).
        let u_safe = if active { u } else { 0usize };
        let is_unmatched = select(partner[u_safe] == UNMATCHED, 1u32, 0u32);
        if active {
            unmatched_flag[u] = is_unmatched;
        }
    }
}

/// For each unmatched owned vertex `u`, scans all incident edges (matched or unmatched neighbours)
/// and writes the global id of the neighbour on the heaviest edge (ties to lowest neighbour global
/// id), or [`UNMATCHED`] (`u32::MAX`) if matched or isolated.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn heaviest_neighbour_kernel(
    offsets: &[u32],
    edges: &[u32],
    partner: &[u32],
    global_ids: &[u32],
    best_nbr_gid: &mut [u32],
    num_owned: u32,
    last_edge: u32,
    last_local: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes and predicated loop-exit passes to in-bounds indices
        // (`num_owned > 0`, `num_edges > 0`).
        let u_safe = if active { u } else { 0usize };
        let eligible = active && partner[u_safe] == UNMATCHED;

        let mut e = if eligible { offsets[u_safe] } else { 0u32 };
        let end = if eligible { offsets[u_safe + 1] } else { 0u32 };
        let mut best_w = 0u32;
        // Typed literal (= UNMATCHED): `#[cube]` treats a const `let mut` initializer as comptime.
        let mut best_gid = 0xffff_ffffu32;

        while e < end {
            let in_row = e < end;
            let idx = (min(e, last_edge) as usize) * 2;
            let v = edges[idx];
            let w = edges[idx + 1];
            let v_safe = min(v, last_local) as usize;
            let gid_v = global_ids[v_safe];

            if in_row && (w > best_w || (w == best_w && gid_v < best_gid)) {
                best_w = w;
                best_gid = gid_v;
            }
            e += 1u32;
        }
        if active {
            best_nbr_gid[u] = best_gid;
        }
    }
}

/// Compacts all unmatched vertices into planar 2-word `SortKeys` `(best_nbr_gid, u_gid)` and
/// local vertex payload `u_payload`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn compact_unmatched_kernel(
    unmatched_flag: &[u32],
    compact_offsets: &[u32],
    best_nbr_gid: &[u32],
    global_ids: &[u32],
    sort_keys_words: &mut [u32],
    u_payload: &mut [u32],
    num_owned: u32,
    pad: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    let pad = pad as usize;
    for i in 0..items_per_unit as usize {
        let u = first + i;
        let active = u < num_owned as usize;
        // C27-safe: clamp inactive lanes to index 0 (`num_owned > 0`).
        let u_safe = if active { u } else { 0usize };
        let keep = active && unmatched_flag[u_safe] != 0u32;
        let pos = compact_offsets[u_safe] as usize;
        let nbr = best_nbr_gid[u_safe];
        let gid = global_ids[u_safe];
        if keep {
            sort_keys_words[pos] = nbr;
            sort_keys_words[pad + pos] = gid;
            u_payload[pos] = u as u32;
        }
    }
}

/// Extracts word 0 (`best_nbr_gid`) of a 2-word planar `SortKeys` into a 1-word `SortKeys`.
#[cube(launch_unchecked)]
fn extract_word0_kernel(src_words: &[u32], dst_words: &mut [u32], len: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let idx = first + i;
        let active = idx < len as usize;
        // C27-safe: clamp inactive lanes to index 0 (`len > 0`).
        let idx_safe = if active { idx } else { 0usize };
        let val = src_words[idx_safe];
        if active {
            dst_words[idx] = val;
        }
    }
}

/// Within each maximal run of equal `best_nbr_gid != u32::MAX`, pairs run-local even offsets
/// `(2k, 2k + 1)` subject to `vwgt[a] + vwgt[b] <= w_cap` (one writer per paired vertex).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn pair_two_hop_kernel(
    sorted_u: &[u32],
    group: &[u32],
    run_offsets: &[u32],
    unique_keys_words: &[u32],
    vwgt: &[u32],
    partner: &mut [u32],
    unmatched: u32,
    last_unmatched: u32,
    last_run: u32,
    last_local: u32,
    w_cap: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for k in 0..items_per_unit as usize {
        let i = first + k;
        let active = i < unmatched as usize;
        // C27-safe: clamp all read indices to in-bounds positions (`unmatched >= 2`, `runs >= 1`,
        // `num_owned >= 2`).
        let i_safe = if active { i } else { 0usize };
        let next_safe = min(i_safe + 1, last_unmatched as usize);
        let g_safe = min(group[i_safe], last_run) as usize;
        let key = unique_keys_words[g_safe];
        let start = run_offsets[g_safe];
        let end = run_offsets[g_safe + 1];
        let i_u32 = i_safe as u32;
        let in_run = active && key != UNMATCHED && i_u32 >= start && i_u32 + 1u32 < end;
        let offset = if i_u32 >= start { i_u32 - start } else { 0u32 };
        let even_pair = in_run && (offset & 1u32) == 0u32;

        let a = sorted_u[i_safe];
        let b = sorted_u[next_safe];
        let a_safe = min(a, last_local) as usize;
        let b_safe = min(b, last_local) as usize;
        let wa = vwgt[a_safe];
        let wb = vwgt[b_safe];
        let rem = if wa <= w_cap { w_cap - wa } else { 0u32 };

        if even_pair && wa <= w_cap && wb <= rem {
            partner[a_safe] = b;
            partner[b_safe] = a;
        }
    }
}

/// Consumes `matching` and runs section 34's deterministic two-hop matching pass in place on its
/// `partner` buffer when strictly more than 25% of owned vertices remain unmatched
/// (`4 * unmatched > n`).
///
/// Consuming [`HeavyEdgeMatching`] keeps `unmatched` exact by construction without re-counting on
/// the device or leaving a stale `matched` count afterwards. Returns the updated `partner` buffer
/// and `true` when the 25% threshold triggers on a graph with edges (`false` otherwise).
pub(crate) fn two_hop_match(
    graph: &DeviceGraph,
    matching: HeavyEdgeMatching,
    w_cap: u32,
) -> Result<(DeviceBuffer<u32>, bool)> {
    two_hop_match_with_gids(graph, graph.global_ids(), matching, w_cap)
}

fn two_hop_match_with_gids(
    graph: &DeviceGraph,
    global_ids: &DeviceBuffer<u32>,
    matching: HeavyEdgeMatching,
    w_cap: u32,
) -> Result<(DeviceBuffer<u32>, bool)> {
    validate_single_device(graph)?;
    let (mut partner, unmatched) = matching.into_partner_and_unmatched();
    let client = graph.client();
    let num_owned = graph.index_map().num_owned();
    check_len(num_owned, global_ids.len())?;
    check_len(num_owned, partner.len())?;
    debug_assert!(unmatched <= num_owned);
    let num_edges = graph.num_edges();
    if num_owned < 2 || num_edges == 0 {
        return Ok((partner, false));
    }
    if (unmatched as u64) * 4 <= num_owned as u64 {
        return Ok((partner, false));
    }
    if unmatched < 2 {
        return Ok((partner, true));
    }

    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| GraphError::TooLarge);
    let n = to_u32(num_owned)?;
    let _ = num_edges
        .checked_mul(2)
        .and_then(|w| u32::try_from(w).ok())
        .ok_or(GraphError::TooLarge)?;
    let (last_edge, last_local) = (to_u32(num_edges - 1)?, to_u32(num_owned - 1)?);

    let plan_owned = Plan::scalar(client, num_owned)?;
    let mut unmatched_flag = DeviceBuffer::<u32>::uninit(client, num_owned)?;
    match &plan_owned {
        Plan::Native(plan) => {
            let [src, mut dst] =
                borrow([Access::read(&partner)?, Access::write(&mut unmatched_flag)?])?;
            let src = src.slice::<u32>();
            plan.for_each_mut(&mut dst.slice_mut::<u32>()[..num_owned], |start, out| {
                for (flag, &p) in out.iter_mut().zip(&src[start..]) {
                    *flag = u32::from(p == UNMATCHED);
                }
            });
        }
        Plan::Cube(plan_owned) => {
            debug_assert_bindings(client, 2);
            // SAFETY: `partner` and `unmatched_flag` have `num_owned > 0` entries; all accesses stay in bounds.
            unsafe {
                unmatched_flags_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_owned.cube_count.clone(),
                    plan_owned.cube_dim,
                    partner.as_cubecl()?.arg(),
                    unmatched_flag.as_cubecl()?.arg(),
                    n,
                    plan_owned.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }

    let compact_offsets = exclusive_scan(&unmatched_flag)?;
    let mut best_nbr_gid = DeviceBuffer::<u32>::uninit(client, num_owned)?;
    match &plan_owned {
        Plan::Native(plan) => {
            let [offsets, edges, partners, ids, mut dst] = borrow([
                Access::read(graph.offsets())?,
                Access::read(graph.edges())?,
                Access::read(&partner)?,
                Access::read(global_ids)?,
                Access::write(&mut best_nbr_gid)?,
            ])?;
            let offsets = offsets.slice::<u32>();
            let edges = edges.slice::<u32>().as_chunks::<2>().0;
            let partners = partners.slice::<u32>();
            let ids = ids.slice::<u32>();
            plan.for_each_mut(&mut dst.slice_mut::<u32>()[..num_owned], |start, out| {
                for (i, best) in out.iter_mut().enumerate() {
                    let u = start + i;
                    *best = UNMATCHED;
                    if partners[u] == UNMATCHED {
                        let row = &edges[offsets[u] as usize..offsets[u + 1] as usize];
                        let mut weight = 0;
                        for &[v, w] in row {
                            let id = ids[v as usize];
                            if w > weight || (w == weight && id < *best) {
                                weight = w;
                                *best = id;
                            }
                        }
                    }
                }
            });
        }
        Plan::Cube(plan_owned) => {
            debug_assert_bindings(client, 5);
            // SAFETY: `offsets` (`num_owned + 1`), `edges` (`2 * num_edges`), `partner`, `global_ids` and
            // `best_nbr_gid` (`num_owned`) are all indexed within clamped bounds (`u_safe`, `v_safe`, `last_edge`).
            unsafe {
                heaviest_neighbour_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_owned.cube_count.clone(),
                    plan_owned.cube_dim,
                    graph.offsets().as_cubecl()?.arg(),
                    graph.edges().as_cubecl()?.arg(),
                    partner.as_cubecl()?.arg(),
                    global_ids.as_cubecl()?.arg(),
                    best_nbr_gid.as_cubecl()?.arg(),
                    n,
                    last_edge,
                    last_local,
                    plan_owned.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }

    let pad = to_u32(pad_len(unmatched)?)?;
    let mut sort_keys = SortKeys::uninit(client, unmatched, 2)?;
    let mut u_payload = DeviceBuffer::<u32>::uninit(client, unmatched)?;
    match &plan_owned {
        Plan::Native(plan) => {
            let [scan, best, ids, mut keys, mut payload] = borrow([
                Access::read(&compact_offsets)?,
                Access::read(&best_nbr_gid)?,
                Access::read(global_ids)?,
                Access::write(sort_keys.words_mut())?,
                Access::write(&mut u_payload)?,
            ])?;
            let best = best.slice::<u32>();
            let ids = ids.slice::<u32>();
            compact(
                client,
                plan,
                &scan.slice::<u32>()[..=num_owned],
                keys.slice_mut::<u32>(),
                &mut payload.slice_mut::<u32>()[..unmatched],
                |u| [best[u], ids[u], u as u32],
            );
        }
        Plan::Cube(plan_owned) => {
            debug_assert_bindings(client, 6);
            // SAFETY: vertex buffers have `num_owned` entries (`compact_offsets` has `num_owned + 1`);
            // each unmatched `u` writes a unique `pos < unmatched <= pad` in `sort_keys` (`2 * pad`) and `u_payload`.
            unsafe {
                compact_unmatched_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_owned.cube_count.clone(),
                    plan_owned.cube_dim,
                    unmatched_flag.as_cubecl()?.arg(),
                    compact_offsets.as_cubecl()?.arg(),
                    best_nbr_gid.as_cubecl()?.arg(),
                    global_ids.as_cubecl()?.arg(),
                    sort_keys.words().as_cubecl()?.arg(),
                    u_payload.as_cubecl()?.arg(),
                    n,
                    pad,
                    plan_owned.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    drop((unmatched_flag, compact_offsets, best_nbr_gid));

    let (sorted_keys, sorted_u) = radix_sort_owned(sort_keys, u_payload)?;
    let (unmatched_u32, last_unmatched) = (to_u32(unmatched)?, to_u32(unmatched - 1)?);
    let plan_unmatched = Plan::scalar(client, unmatched)?;
    let mut best_nbr_keys = SortKeys::uninit(client, unmatched, 1)?;
    match &plan_unmatched {
        Plan::Native(plan) => {
            let [src, mut dst] = borrow([
                Access::read(sorted_keys.words())?,
                Access::write(best_nbr_keys.words_mut())?,
            ])?;
            let src = src.slice::<u32>();
            plan.for_each_mut(&mut dst.slice_mut::<u32>()[..unmatched], |start, out| {
                out.copy_from_slice(&src[start..start + out.len()]);
            });
        }
        Plan::Cube(plan_unmatched) => {
            debug_assert_bindings(client, 2);
            // SAFETY: both word buffers hold at least `unmatched` entries; accesses stay in `< unmatched`.
            unsafe {
                extract_word0_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_unmatched.cube_count.clone(),
                    plan_unmatched.cube_dim,
                    sorted_keys.words().as_cubecl()?.arg(),
                    best_nbr_keys.words().as_cubecl()?.arg(),
                    unmatched_u32,
                    plan_unmatched.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    drop(sorted_keys);

    let (mut unique, run_offsets) = unique_by_key_runs(&best_nbr_keys, &sorted_u)?;
    drop(best_nbr_keys);

    let runs = unique.keys.len();
    debug_assert!(runs >= 1);
    let last_run = to_u32(runs - 1)?;
    match &plan_unmatched {
        Plan::Native(plan) => {
            let [sorted, mut groups, offsets, keys, weights, mut partners] = borrow([
                Access::read(&sorted_u)?,
                Access::write(&mut unique.group)?,
                Access::read(&run_offsets)?,
                Access::read(unique.keys.words())?,
                Access::read(graph.vwgt())?,
                Access::write(&mut partner)?,
            ])?;
            let sorted = &sorted.slice::<u32>()[..unmatched];
            let offsets = offsets.slice::<u32>();
            let keys = keys.slice::<u32>();
            let weights = weights.slice::<u32>();
            let groups = &mut groups.slice_mut::<u32>()[..unmatched];
            // Reuse the consumed group ids for the decisions. Even offsets are
            // relative to the run, including when a pair straddles two jobs.
            plan.for_each_mut(groups, |start, chunk| {
                for (j, g) in chunk.iter_mut().enumerate() {
                    let i = start + j;
                    let run = *g as usize;
                    *g = 0;
                    if keys[run] != UNMATCHED
                        && (i - offsets[run] as usize).is_multiple_of(2)
                        && i + 1 < offsets[run + 1] as usize
                    {
                        let a = weights[sorted[i] as usize];
                        let b = weights[sorted[i + 1] as usize];
                        *g = u32::from(a <= w_cap && b <= w_cap - a);
                    }
                }
            });
            // The sorted permutation scatters across arbitrary partner slices.
            // Apply each disjoint pair once, without aliasing mutable references.
            let partners = partners.slice_mut::<u32>();
            for (i, &pair) in groups.iter().enumerate() {
                if pair != 0 {
                    let (a, b) = (sorted[i], sorted[i + 1]);
                    partners[a as usize] = b;
                    partners[b as usize] = a;
                }
            }
        }
        Plan::Cube(plan_unmatched) => {
            debug_assert_bindings(client, 6);
            // SAFETY: `sorted_u`/`group` (`unmatched >= 2`), `run_offsets` (`runs + 1`), `unique.keys.words()`
            // (`>= runs`), `vwgt`/`partner` (`num_owned`) are all indexed in clamped bounds; run-local even
            // offsets `(start + 2k, start + 2k + 1)` give one writer per paired vertex in `partner`.
            unsafe {
                pair_two_hop_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan_unmatched.cube_count.clone(),
                    plan_unmatched.cube_dim,
                    sorted_u.as_cubecl()?.arg(),
                    unique.group.as_cubecl()?.arg(),
                    run_offsets.as_cubecl()?.arg(),
                    unique.keys.words().as_cubecl()?.arg(),
                    graph.vwgt().as_cubecl()?.arg(),
                    partner.as_cubecl()?.arg(),
                    unmatched_u32,
                    last_unmatched,
                    last_run,
                    last_local,
                    w_cap,
                    plan_unmatched.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }
    Ok((partner, true))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use tetraloma_device::testing::{record_plans, with_vector_size};
    use tetraloma_device::{DeviceBuffer, KernelKind, VectorSizeOverride};
    use tetraloma_partition::Graph;
    use tetraloma_testing_base::test_client;

    use super::{two_hop_match, two_hop_match_with_gids};
    use crate::coarsen::matching::{HeavyEdgeMatching, heavy_edge_match};
    use crate::coarsen::{UNMATCHED, pair_weight_cap};
    use crate::quality::tests::{Rng, random_graph, undirected};
    use crate::testing::to_host_graph;
    use crate::{DeviceGraph, GraphError};

    /// Exact host reference of section 34's two-hop matching pass (ADR-0090).
    fn host_two_hop(g: &Graph, gids: &[u32], partner: &mut [u32], w_cap: u32) -> bool {
        let n = g.num_vertices();
        let unmatched: Vec<usize> = (0..n).filter(|&u| partner[u] == UNMATCHED).collect();
        if n < 2 || g.adjncy.is_empty() || (unmatched.len() as u64) * 4 <= n as u64 {
            return false;
        }
        if unmatched.len() < 2 {
            return true;
        }
        let mut entries: Vec<(u32, u32, u32)> = unmatched
            .into_iter()
            .map(|u| {
                let (mut best_w, mut best_nbr) = (0_u32, UNMATCHED);
                for idx in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                    let v = g.adjncy[idx] as usize;
                    let w = g.adjwgt.as_ref().map_or(1, |a| a[idx]);
                    if w > best_w || (w == best_w && gids[v] < best_nbr) {
                        (best_w, best_nbr) = (w, gids[v]);
                    }
                }
                (best_nbr, gids[u], u as u32)
            })
            .collect();
        entries.sort_unstable_by_key(|&(nbr, gid, _)| (nbr, gid));
        let mut start = 0;
        while start < entries.len() {
            let key = entries[start].0;
            let end = start + entries[start..].partition_point(|e| e.0 == key);
            if key != UNMATCHED {
                for &[(_, _, a), (_, _, b)] in entries[start..end].as_chunks::<2>().0 {
                    let (a, b) = (a as usize, b as usize);
                    let w = |v| g.vwgt.as_ref().map_or(1, |vw| vw[v]);
                    if u64::from(w(a)) + u64::from(w(b)) <= u64::from(w_cap) {
                        (partner[a], partner[b]) = (b as u32, a as u32);
                    }
                }
            }
            start = end;
        }
        true
    }

    fn check_with_gids(
        dg: &DeviceGraph,
        gids: Option<&[u32]>,
        initial: &[u32],
        w_cap: u32,
    ) -> (Vec<u32>, bool) {
        let host = to_host_graph(dg).unwrap();
        let matching = HeavyEdgeMatching::from_host_for_test(dg.client(), initial).unwrap();
        let ((partner, triggered), ref_gids) = match gids {
            Some(g) => {
                let dev_g = DeviceBuffer::from_host(dg.client(), g).unwrap();
                (
                    two_hop_match_with_gids(dg, &dev_g, matching, w_cap).unwrap(),
                    g,
                )
            }
            None => (
                two_hop_match(dg, matching, w_cap).unwrap(),
                host.global_ids.as_slice(),
            ),
        };
        let got = partner.to_host().unwrap();
        let mut want = initial.to_vec();
        let want_trig = host_two_hop(&host.graph, ref_gids, &mut want, w_cap);
        assert_eq!((&got, triggered), (&want, want_trig));
        let vwgt = host.graph.vwgt.as_ref().unwrap();
        for (u, &p) in got.iter().enumerate() {
            if p == UNMATCHED {
                assert_eq!(initial[u], UNMATCHED);
            } else {
                let v = p as usize;
                assert!(v < got.len() && v != u && got[v] == u as u32);
                if initial[u] == UNMATCHED {
                    assert!(
                        initial[v] == UNMATCHED
                            && u64::from(vwgt[u]) + u64::from(vwgt[v]) <= u64::from(w_cap)
                    );
                }
            }
        }
        (got, triggered)
    }

    fn check(dg: &DeviceGraph, initial: &[u32], w_cap: u32) -> (Vec<u32>, bool) {
        check_with_gids(dg, None, initial, w_cap)
    }

    fn star_graph(leaves: usize) -> Graph {
        let l = leaves as u32;
        Graph {
            xadj: [0, l].into_iter().chain((1..=l).map(|i| l + i)).collect(),
            adjncy: (1..=l).chain(std::iter::repeat_n(0, leaves)).collect(),
            vwgt: None,
            adjwgt: None,
        }
    }

    #[test]
    fn two_hop_star_100k_reduces_to_50001_coarse_vertices() {
        let client = test_client();
        let dg = DeviceGraph::from_graph(&client, &star_graph(100_000)).unwrap();
        let w_cap = pair_weight_cap(dg.total_weight(), 8);
        let hem = heavy_edge_match(&dg, w_cap, 0, 0).unwrap();
        assert_eq!(hem.matched(), 2);
        let (got, triggered) = check(&dg, &hem.partner_to_host().unwrap(), w_cap);
        let matched = got.iter().filter(|&&p| p != UNMATCHED).count();
        let unmatched = got.len() - matched;
        assert!(triggered && (matched, unmatched, matched / 2 + unmatched) == (100_000, 1, 50_001));
    }

    #[test]
    fn two_hop_threshold_runs_ties_weights_isolated_and_plans() {
        const U: u32 = UNMATCHED;
        let client = test_client();
        let upload = |g: &Graph| DeviceGraph::from_graph(&client, g).unwrap();
        let check_u =
            |e, init: &[u32]| check(&upload(&undirected(init.len(), e, None, true)), init, 10);

        // Empty graph launches zero kernels; all-isolated returns false; wrong partner len errors.
        let dg_empty = upload(&undirected(0, &[], None, false));
        let m_empty = HeavyEdgeMatching::from_host_for_test(&client, &[]).unwrap();
        let ((_, t0), plans0) = record_plans(|| two_hop_match(&dg_empty, m_empty, 10).unwrap());
        assert!(!t0 && plans0.is_empty());
        assert_eq!(
            check(&upload(&undirected(6, &[], None, false)), &[U; 6], 10),
            (vec![U; 6], false)
        );
        let bad_m = HeavyEdgeMatching::from_host_for_test(&client, &[U]).unwrap();
        assert!(matches!(
            two_hop_match(&upload(&undirected(2, &[(0, 1, 1)], None, true)), bad_m, 10),
            Err(GraphError::LengthMismatch {
                expected: 2,
                found: 1
            })
        ));

        // Exact 25% boundary: 4*2 == 8 (false), 4*4 > 8 (true), 4*1 < 5 (false),
        // 4*1 > 3 (true, 0 pairs), 4*2 > 6 (true, pairs (4, 5)).
        let e8 = [(0, 1, 5), (2, 3, 5), (4, 5, 5), (0, 6, 5), (0, 7, 5)];
        // Non-triggered threshold (`4 * unmatched <= n`) and `< 2` unmatched must launch no kernels.
        let dg_e8 = upload(&undirected(8, &e8, None, true));
        let m_below =
            HeavyEdgeMatching::from_host_for_test(&client, &[1, 0, 3, 2, 5, 4, U, U]).unwrap();
        let ((_, trig_below), plans_below) =
            record_plans(|| two_hop_match(&dg_e8, m_below, 10).unwrap());
        assert!(!trig_below && plans_below.is_empty());
        let dg_3 = upload(&undirected(3, &[(0, 1, 5), (0, 2, 5)], None, true));
        let m_one = HeavyEdgeMatching::from_host_for_test(&client, &[1, 0, U]).unwrap();
        let ((_, trig_one), plans_one) = record_plans(|| two_hop_match(&dg_3, m_one, 10).unwrap());
        assert!(trig_one && plans_one.is_empty());
        assert_eq!(
            check_u(&e8, &[1, 0, 3, 2, 5, 4, U, U]),
            (vec![1, 0, 3, 2, 5, 4, U, U], false)
        );
        assert_eq!(
            check_u(&e8, &[1, 0, 3, 2, U, U, U, U]),
            (vec![1, 0, 3, 2, U, U, 7, 6], true)
        );
        assert_eq!(
            check_u(&[(0, 1, 5), (2, 3, 5), (0, 4, 5)], &[1, 0, 3, 2, U]),
            (vec![1, 0, 3, 2, U], false)
        );
        assert_eq!(
            check_u(&[(0, 1, 5), (0, 2, 5)], &[1, 0, U]),
            (vec![1, 0, U], true)
        );
        assert_eq!(
            check_u(
                &[(0, 1, 5), (2, 3, 5), (0, 4, 5), (0, 5, 5)],
                &[1, 0, 3, 2, U, U]
            ),
            (vec![1, 0, 3, 2, 5, 4], true)
        );

        // Multi-hub: odd run [2, 3, 7] (hub 0; leaf 7 ties wt 9 -> gid 0 wins), then run
        // [4, 8, 9, 10] (hub 5; starts at odd index 3; (4, 8) weighs 9+5>10, (9, 10) weighs 3+3<=10),
        // then isolated [11, 12] (trailing u32::MAX run of len 2 skipped).
        let me = [
            (0, 1, 5),
            (5, 6, 5),
            (0, 2, 9),
            (0, 3, 9),
            (5, 7, 9),
            (0, 7, 9),
            (0, 4, 8),
            (5, 4, 10),
            (5, 8, 4),
            (5, 9, 4),
            (5, 10, 4),
        ];
        let vw = [1_u32, 1, 2, 2, 9, 1, 1, 2, 5, 3, 3, 1, 1];
        let init_m = [1, 0, U, U, U, 6, 5, U, U, U, U, U, U];
        let (got_m, trig_m) = check(
            &upload(&undirected(13, &me, Some(vw.to_vec()), true)),
            &init_m,
            10,
        );
        assert!(trig_m && got_m == [1, 0, 3, 2, U, 6, 5, U, U, 10, 9, U, U]);

        // High weights near 2^31 and w_cap = u32::MAX exercise the `w_cap - wa` underflow guard.
        let dg_big = upload(&undirected(
            4,
            &[(0, 1, 1), (0, 2, 1), (0, 3, 1)],
            Some(vec![1, 1, 1_500_000_000, 600_000_000]),
            true,
        ));
        let init_b = [1, 0, U, U];
        for (cap, want) in [
            (u32::MAX, [1, 0, 3, 2]),
            (2_100_000_000, [1, 0, 3, 2]),
            (2_099_999_999, init_b),
            (1_499_999_999, init_b),
        ] {
            assert_eq!(check(&dg_big, &init_b, cap).0, want);
        }

        // Local-vertex permutation with gid 5 at local 2 < gid 0 at local 11 pins global-id
        // tie-breaking (local-index tie-breaking would pick gid 5 on vertex 7's tie).
        let perm = [7_u32, 12, 5, 11, 2, 9, 1, 4, 6, 3, 10, 0, 8];
        let mut inv = [0_u32; 13];
        for (i, &g) in perm.iter().enumerate() {
            inv[g as usize] = i as u32;
        }
        let map_p = |p: u32, tbl: &[u32]| if p == U { U } else { tbl[p as usize] };
        let pe: Vec<_> = me
            .iter()
            .map(|&(u, v, w)| (inv[u as usize], inv[v as usize], w))
            .collect();
        let pvw: Vec<_> = perm.iter().map(|&g| vw[g as usize]).collect();
        let p_init: Vec<_> = perm
            .iter()
            .map(|&g| map_p(init_m[g as usize], &inv))
            .collect();
        let (got_perm, trig_perm) = check_with_gids(
            &upload(&undirected(13, &pe, Some(pvw), true)),
            Some(&perm),
            &p_init,
            10,
        );
        assert!(trig_perm);
        for (u, &p) in got_perm.iter().enumerate() {
            assert_eq!(map_p(p, &perm), got_m[perm[u] as usize]);
        }

        // Multi-cube (n = 600) out-of-order multi-hub sort, Scalar vs Widest invariance, and plans.
        let mut mh_edges: Vec<_> = (0_u32..16).map(|h| (h, h + 16, 2)).collect();
        for u in 32_u32..600 {
            let h = (u * 7) % 16;
            mh_edges.push((u, h, 5));
            mh_edges.push((u, (h + 1) % 16, 1));
        }
        let dg_mh = upload(&undirected(600, &mh_edges, None, true));
        let init_mh: Vec<u32> = (16..32)
            .chain(0..16)
            .chain(std::iter::repeat_n(U, 568))
            .collect();
        let (sc, plans) = record_plans(|| {
            with_vector_size(VectorSizeOverride::Scalar, || check(&dg_mh, &init_mh, 10))
        });
        assert_eq!(
            sc,
            with_vector_size(VectorSizeOverride::Widest, || check(&dg_mh, &init_mh, 10))
        );
        assert!(plans.iter().any(|(k, _)| *k == KernelKind::Scalar));
        assert!(plans.iter().all(|(k, _)| matches!(
            k,
            KernelKind::Scalar
                | KernelKind::Fill
                | KernelKind::Reduce
                | KernelKind::ScanTile
                | KernelKind::SortDigits
        )));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn two_hop_match_equals_host_reference(
            n in 0_usize..=128,
            degree in 0_usize..=6,
            weighted_v in any::<bool>(),
            weighted_e in any::<bool>(),
            permute_gids in any::<bool>(),
            w_cap in 0_u32..=500,
            pre_match_pairs in 0_usize..=32,
            graph_seed in any::<u64>(),
        ) {
            let client = test_client();
            let mut rng = Rng(graph_seed);
            let g = random_graph(n, degree * n / 2, weighted_v, weighted_e, &mut rng);
            let dg = DeviceGraph::from_graph(&client, &g).unwrap();
            let mut init = vec![UNMATCHED; n];
            let mut order: Vec<u32> = (0..n as u32).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            for &[a, b] in order[..2 * pre_match_pairs.min(n / 2)].as_chunks::<2>().0 {
                (init[a as usize], init[b as usize]) = (b, a);
            }
            let gids = permute_gids.then(|| {
                let mut g = (0..n as u32).collect::<Vec<_>>();
                for i in (1..n).rev() {
                    g.swap(i, rng.below(i as u64 + 1) as usize);
                }
                g
            });
            let _ = check_with_gids(&dg, gids.as_deref(), &init, w_cap);
        }
    }
}
