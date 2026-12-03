// Design: section 28 (entity-numbered dofmaps, zero per-DOF communication); ADR-0085.
//! Carrier-based entity-numbered DOF `IndexMap` construction with one host-staged
//! neighbourhood offset exchange and zero per-DOF communication.

use tetraloma_parallel::{CommDyn, DType, IndexMap, Neighbourhood, ReduceOp, agree};
use tetraloma_topology::{GridError, Result};

/// One entity carrier contributing `dofs_per_entity` DOFs per entity to a function space.
#[derive(Clone, Copy)]
pub(crate) struct Carrier<'a> {
    pub(crate) index_map: &'a IndexMap,
    pub(crate) dofs_per_entity: usize,
    pub(crate) owned_dof_offset: u32,
    pub(crate) ghost_dof_offset: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CarrierLayout {
    pub(crate) offsets: Vec<(u32, u32)>,
    pub(crate) total_owned: usize,
    pub(crate) total_ghosts: usize,
}

/// Computes `(owned_dof_offset, ghost_dof_offset)` per carrier from `(num_owned, num_ghosts, k)`
/// triples, or `GridError::TooLarge` if local DOFs exceed `u32::MAX`.
pub(crate) fn layout_carriers(counts: &[(usize, usize, usize)]) -> Result<CarrierLayout> {
    let mut total_owned = 0_usize;
    let mut owned_offsets = Vec::with_capacity(counts.len());
    for &(owned, _, k) in counts {
        owned_offsets.push(u32::try_from(total_owned).map_err(|_| GridError::TooLarge)?);
        let add = owned.checked_mul(k).ok_or(GridError::TooLarge)?;
        total_owned = total_owned.checked_add(add).ok_or(GridError::TooLarge)?;
    }
    let mut cursor = total_owned;
    let mut offsets = Vec::with_capacity(counts.len());
    for (&(_, ghosts, k), owned_off) in counts.iter().zip(owned_offsets) {
        let ghost_off = u32::try_from(cursor).map_err(|_| GridError::TooLarge)?;
        let add = ghosts.checked_mul(k).ok_or(GridError::TooLarge)?;
        cursor = cursor.checked_add(add).ok_or(GridError::TooLarge)?;
        offsets.push((owned_off, ghost_off));
    }
    u32::try_from(cursor).map_err(|_| GridError::TooLarge)?;
    Ok(CarrierLayout {
        offsets,
        total_owned,
        total_ghosts: cursor - total_owned,
    })
}

/// Builds the DOF `IndexMap` and per-carrier offsets for `specs` with one host-staged
/// neighbourhood exchange of per-carrier offsets and zero per-DOF communication.
///
/// Collective over `comm`. Every rank must pass the same number of carriers in the same order
/// with identical `dofs_per_entity` values (otherwise returns `GridError::SpaceMismatch`).
pub(crate) fn build_index_map<'a>(
    comm: &dyn CommDyn,
    specs: &[(&'a IndexMap, usize)],
) -> Result<(Vec<Carrier<'a>>, IndexMap)> {
    // Verify uniform carrier count and `dofs_per_entity` signature across ranks so `active` and
    // `pair_len` agree before the neighbourhood offset exchange.
    let mut k_hash = 0xcbf2_9ce4_8422_2325_u64;
    for &(_, k) in specs {
        k_hash ^= k as u64;
        k_hash = k_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let sig = [specs.len() as u64, k_hash];
    let (mut lo, mut hi) = (sig, sig);
    comm.all_reduce_bytes(bytemuck::bytes_of_mut(&mut lo), DType::U64, ReduceOp::Min);
    comm.all_reduce_bytes(bytemuck::bytes_of_mut(&mut hi), DType::U64, ReduceOp::Max);
    if lo != hi {
        return Err(GridError::SpaceMismatch(
            "carrier count or dofs_per_entity differs across ranks",
        ));
    }

    let counts: Vec<(usize, usize, usize)> = specs
        .iter()
        .map(|&(im, k)| (im.num_owned(), im.num_ghosts(), k))
        .collect();
    let CarrierLayout {
        offsets,
        total_owned,
        total_ghosts,
    } = agree(comm, layout_carriers(&counts))?;
    let carriers: Vec<Carrier<'a>> = specs
        .iter()
        .zip(offsets)
        .map(
            |(&(index_map, dofs_per_entity), (owned_dof_offset, ghost_dof_offset))| Carrier {
                index_map,
                dofs_per_entity,
                owned_dof_offset,
                ghost_dof_offset,
            },
        )
        .collect();

    // Global owned range of this rank (checks global i64 overflow collectively).
    let space_begin = IndexMap::new(comm, total_owned)?.owned_range().0;

    let active: Vec<usize> = carriers
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.dofs_per_entity > 0).then_some(i))
        .collect();

    let (mut sources, mut destinations) = (Vec::new(), Vec::new());
    for &ci in &active {
        let im = carriers[ci].index_map;
        let (srcs, rcounts, _) = im.recv_lists();
        for (&r, &cnt) in srcs.iter().zip(rcounts) {
            if cnt > 0 {
                sources.push(r);
            }
        }
        let (dests, scounts, _) = im.send_lists();
        for (&r, &cnt) in dests.iter().zip(scounts) {
            if cnt > 0 {
                destinations.push(r);
            }
        }
    }
    sources.sort_unstable();
    sources.dedup();
    destinations.sort_unstable();
    destinations.dedup();

    // Exchange (global_block_start, entity_owned_begin) per active carrier once over one
    // temporary neighbourhood (zero per-DOF communication).
    let pair_len = active.len().checked_mul(2).ok_or(GridError::TooLarge)?;
    let mut local_pairs = Vec::with_capacity(pair_len);
    for &ci in &active {
        let c = &carriers[ci];
        let global_block_start = space_begin
            .checked_add(i64::from(c.owned_dof_offset))
            .ok_or(GridError::TooLarge)?;
        local_pairs.push(global_block_start);
        local_pairs.push(c.index_map.owned_range().0);
    }
    let mut recv_pairs = vec![
        0_i64;
        sources
            .len()
            .checked_mul(pair_len)
            .ok_or(GridError::TooLarge)?
    ];
    if comm.size() > 1 {
        let send_len = destinations
            .len()
            .checked_mul(pair_len)
            .ok_or(GridError::TooLarge)?;
        let mut send_pairs = Vec::with_capacity(send_len);
        for _ in 0..destinations.len() {
            send_pairs.extend_from_slice(&local_pairs);
        }
        let send_counts = vec![pair_len; destinations.len()];
        let recv_counts = vec![pair_len; sources.len()];
        let nb = Neighbourhood::new(comm, sources.clone(), destinations.clone())?;
        comm.neighbour_all_to_all_v_bytes(
            &nb,
            bytemuck::cast_slice(&send_pairs),
            &send_counts,
            bytemuck::cast_slice_mut(&mut recv_pairs),
            &recv_counts,
            DType::I64,
        )?;
        // `nb` drops here in collective order before `IndexMap::from_exchange` builds its own.
    }

    let mut ghosts = Vec::with_capacity(total_ghosts);
    let mut ghost_owners = Vec::with_capacity(total_ghosts);
    for (ai, &ci) in active.iter().enumerate() {
        let c = &carriers[ci];
        let k = c.dofs_per_entity;
        for (&e_global, &owner) in c.index_map.ghosts().iter().zip(c.index_map.ghost_owners()) {
            let si = sources
                .binary_search(&(owner as usize))
                .expect("ghost owner is in union sources");
            let base = si * pair_len + ai * 2;
            let (owner_block_start, owner_ent_begin) = (recv_pairs[base], recv_pairs[base + 1]);
            let dof_base = owner_block_start + (e_global - owner_ent_begin) * (k as i64);
            for i in 0..k {
                ghosts.push(dof_base + i as i64);
                ghost_owners.push(owner);
            }
        }
    }

    // Expand send and receive lists locally in matching (neighbour, active carrier, pos, i) order.
    let (send_counts, send_idx) = expand_exchange_lists(&destinations, &carriers, &active, false);
    let (recv_counts, recv_idx) = expand_exchange_lists(&sources, &carriers, &active, true);

    let index_map = IndexMap::from_exchange(
        comm,
        total_owned,
        ghosts,
        ghost_owners,
        sources,
        destinations,
        send_counts,
        send_idx,
        recv_counts,
        recv_idx,
    )?;
    Ok((carriers, index_map))
}

fn expand_exchange_lists(
    peers: &[usize],
    carriers: &[Carrier<'_>],
    active: &[usize],
    is_recv: bool,
) -> (Vec<usize>, Vec<u32>) {
    let mut counts = Vec::with_capacity(peers.len());
    let mut idx = Vec::new();
    for &peer in peers {
        let mut total = 0_usize;
        for &ci in active {
            let c = &carriers[ci];
            let k = c.dofs_per_entity;
            let (ranks, pcounts, pidx) = if is_recv {
                c.index_map.recv_lists()
            } else {
                c.index_map.send_lists()
            };
            if let Some(pos) = ranks.iter().position(|&r| r == peer) {
                let start: usize = pcounts[..pos].iter().sum();
                let slice = &pidx[start..start + pcounts[pos]];
                let (dof_off, ent_base) = if is_recv {
                    (c.ghost_dof_offset, c.index_map.num_owned() as u32)
                } else {
                    (c.owned_dof_offset, 0)
                };
                total += slice.len() * k;
                for &e in slice {
                    let base = dof_off + (e - ent_base) * (k as u32);
                    for i in 0..k as u32 {
                        idx.push(base + i);
                    }
                }
            }
        }
        counts.push(total);
    }
    (counts, idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetraloma_parallel::{Comm, CommError, Serial};
    use tetraloma_testing::ThreadComm;

    #[derive(Clone)]
    struct NoAllToAll<C>(C);

    impl<C: Comm> CommDyn for NoAllToAll<C> {
        fn rank(&self) -> usize {
            self.0.rank()
        }
        fn size(&self) -> usize {
            self.0.size()
        }
        fn barrier(&self) {
            self.0.barrier();
        }
        fn all_reduce_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
            self.0.all_reduce_bytes(buf, dtype, op);
        }
        fn exscan_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
            self.0.exscan_bytes(buf, dtype, op);
        }
        fn all_to_all_v_bytes(
            &self,
            _: &[u8],
            _: &[usize],
            _: &mut [u8],
            _: &[usize],
            _: DType,
        ) -> tetraloma_parallel::Result<(), CommError> {
            panic!("build_index_map must perform zero all_to_all_v calls");
        }
        fn neighbour_all_to_all_v_bytes(
            &self,
            nb: &Neighbourhood,
            send: &[u8],
            send_counts: &[usize],
            recv: &mut [u8],
            recv_counts: &[usize],
            dtype: DType,
        ) -> tetraloma_parallel::Result<(), CommError> {
            self.0
                .neighbour_all_to_all_v_bytes(nb, send, send_counts, recv, recv_counts, dtype)
        }
        fn duplicate(&self) -> std::rc::Rc<dyn CommDyn> {
            std::rc::Rc::new(self.clone())
        }
    }

    #[test]
    fn layout_carriers_checks_u32_overflow() {
        let max = u32::MAX as usize;
        // Exact boundary fits.
        let layout = layout_carriers(&[(max, 0, 1)]).unwrap();
        assert_eq!(
            (layout.offsets, layout.total_owned, layout.total_ghosts),
            (vec![(0, u32::MAX)], max, 0)
        );
        // Exceeding u32::MAX by 1 (owned or ghost) returns TooLarge.
        assert!(matches!(
            layout_carriers(&[(max, 1, 1)]),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            layout_carriers(&[(max, 0, 1), (1, 0, 1)]),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            layout_carriers(&[(usize::MAX, 0, 2)]),
            Err(GridError::TooLarge)
        ));
        // End-to-end through build_index_map on Serial and agreed across ThreadComm.
        let big = IndexMap::new(&Serial, (max / 2) + 1).unwrap();
        assert!(matches!(
            build_index_map(&Serial, &[(&big, 2)]),
            Err(GridError::TooLarge)
        ));
        let out = ThreadComm::run(2, |comm| {
            let n = if comm.rank() == 1 { (max / 2) + 1 } else { 4 };
            let m = IndexMap::new(&comm, n).unwrap();
            build_index_map(&comm, &[(&m, 2)]).err()
        });
        assert!(matches!(out[0], Some(GridError::RemoteFailure { rank: 1 })));
        assert!(matches!(out[1], Some(GridError::TooLarge)));
    }

    #[test]
    fn multi_carrier_numbering_matches_with_ghosts_and_uses_no_all_to_all() {
        let (empty_c, empty_im) = build_index_map(&NoAllToAll(Serial), &[]).unwrap();
        assert!(empty_c.is_empty() && empty_im.size_global() == 0 && empty_im.num_local() == 0);

        for n_ranks in [2, 3, 4] {
            ThreadComm::run(n_ranks, |comm| {
                let rank = comm.rank();
                let next = (rank + 1) % n_ranks;
                let prev = (rank + n_ranks - 1) % n_ranks;
                // Carrier 0: k = 2, ghosts the owner's last entity (`3 * next + 2`) so the
                // non-zero `(e_global - owner_ent_begin) * k` offset term is exercised directly.
                let c0 =
                    IndexMap::with_ghosts(&comm, 3, vec![3 * next as i64 + 2], vec![next as i32])
                        .unwrap();
                // Carrier 1: k = 0 (inactive); on 4 ranks ghosts `(rank + 2) % 4`, which is
                // disjoint from `{prev, next}` so any regression including k = 0 adds a neighbour.
                let inactive_peer = if n_ranks >= 3 {
                    (rank + 2) % n_ranks
                } else {
                    prev
                };
                let c1 = IndexMap::with_ghosts(
                    &comm,
                    2,
                    vec![2 * inactive_peer as i64],
                    vec![inactive_peer as i32],
                )
                .unwrap();
                // Carrier 2: k = 3, ghosts from `prev`; on 4 ranks, rank 2 owns 0 entities.
                let c2_owned: Vec<usize> = (0..n_ranks)
                    .map(|r| if n_ranks == 4 && r == 2 { 0 } else { r + 1 })
                    .collect();
                let mut c2_starts = vec![0_i64; n_ranks];
                for r in 1..n_ranks {
                    c2_starts[r] = c2_starts[r - 1] + c2_owned[r - 1] as i64;
                }
                let (c2_g, c2_o) = if c2_owned[prev] > 0 {
                    (vec![c2_starts[prev]], vec![prev as i32])
                } else {
                    (vec![], vec![])
                };
                let c2 = IndexMap::with_ghosts(&comm, c2_owned[rank], c2_g, c2_o).unwrap();

                let (carriers, got) =
                    build_index_map(&NoAllToAll(comm.clone()), &[(&c0, 2), (&c1, 0), (&c2, 3)])
                        .unwrap();
                assert_eq!(carriers[0].owned_dof_offset, 0);
                assert_eq!(carriers[2].owned_dof_offset, 6);
                assert_eq!(got.num_owned(), 6 + c2_owned[rank] * 3);
                assert_eq!(got.num_ghosts(), 2 + c2.num_ghosts() * 3);

                let want = IndexMap::with_ghosts(
                    &comm,
                    got.num_owned(),
                    got.ghosts().to_vec(),
                    got.ghost_owners().to_vec(),
                )
                .unwrap();
                assert_eq!(got.owned_range(), want.owned_range());
                assert_eq!(got.size_global(), want.size_global());
                assert_eq!(got.send_lists(), want.send_lists());
                assert_eq!(got.recv_lists(), want.recv_lists());
            });
        }

        // Mismatched `dofs_per_entity` across ranks is rejected synchronously on every rank.
        let errs = ThreadComm::run(2, |comm| {
            let m = IndexMap::new(&comm, 2).unwrap();
            let k = if comm.rank() == 0 { 1 } else { 2 };
            build_index_map(&comm, &[(&m, k)]).err()
        });
        assert!(
            errs.iter()
                .all(|e| matches!(e, Some(GridError::SpaceMismatch(_))))
        );
    }
}
