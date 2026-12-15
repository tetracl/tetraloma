//! `IndexMap` without ghosts (M2); M6 adds ghosts, `scatterer` and the device field.

use std::cell::OnceCell;
use std::rc::Rc;

use tetraloma_comm::agree;
use tetraloma_device::Client;

use crate::error::Result;
use crate::scatterer::SharedIndices;
use crate::{CommDyn, CommExt, DType, Neighbourhood, ParallelError, ReduceOp, Scatterer};

/// The ownership of a set of indices distributed over the ranks, such as the vertices or cells
/// of a mesh: which indices this rank owns, and which it holds as ghosts of other ranks.
///
/// Local indices list the `num_owned()` owned indices first and the `num_ghosts()` ghosts after
/// them. The owned indices of a rank have the contiguous global numbers `owned_range()`, rank after
/// rank in the order of the ranks; each ghost knows its global number and its owner's rank. This is
/// the layout of DOLFINx's index maps. A mesh has one index map for each cell block, for its
/// vertices, its geometry nodes and its entity blocks, and [`scatterer`](Self::scatterer) runs the
/// halo exchange of a map ([Halo
/// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
///
/// Dropping the last clone of a map with ghosts under `Mpi` frees the communicators of its
/// neighbourhoods, which MPI makes collective (`MPI_Comm_free`): every rank drops its
/// distributed maps, and the meshes that hold them, in the same order.
///
/// # Example
///
/// ```
/// use tetraloma_parallel::{IndexMap, Serial};
///
/// let map = IndexMap::new(&Serial, 10)?;
/// assert_eq!(map.owned_range(), (0, 10));
/// assert_eq!(map.size_global(), 10);
/// assert_eq!((map.num_owned(), map.num_ghosts(), map.num_local()), (10, 0, 10));
/// assert!(map.ghosts().is_empty() && map.ghost_owners().is_empty());
/// # Ok::<(), tetraloma_parallel::ParallelError>(())
/// ```
pub struct IndexMap {
    owned_range: (i64, i64),
    ghosts: Vec<i64>,
    ghost_owners: Vec<i32>,
    size_global: i64,
    /// The neighbourhoods and host index lists, shared by clones.
    exchange: Rc<Exchange>,
    /// The device index lists of the scatterers, for the first client; not copied by clones.
    device: OnceCell<SharedIndices>,
}

/// The communication pattern of an [`IndexMap`] (ADR-0026, item 5).
///
/// The forward direction (owner → ghosts) sends `send_counts[i]` values, the owned local
/// indices `send_idx` in order, to `forward.destinations()[i]`, ordered within each
/// destination by the ghost position on the receiver, and receives `recv_counts[i]` values
/// from `forward.sources()[i]` into the ghost local indices `recv_idx`. The reverse
/// neighbourhood is the transpose.
pub(crate) struct Exchange {
    pub(crate) forward: Neighbourhood,
    pub(crate) reverse: Neighbourhood,
    pub(crate) send_idx: Vec<u32>,
    pub(crate) send_counts: Vec<usize>,
    pub(crate) recv_idx: Vec<u32>,
    pub(crate) recv_counts: Vec<usize>,
}

impl Exchange {
    /// No neighbours.
    fn empty() -> Self {
        Exchange {
            forward: Neighbourhood::empty(),
            reverse: Neighbourhood::empty(),
            send_idx: Vec::new(),
            send_counts: Vec::new(),
            recv_idx: Vec::new(),
            recv_counts: Vec::new(),
        }
    }
}

/// Splits `n` into its high and low 32-bit halves, each held in a u64.
fn halves(n: u64) -> [u64; 2] {
    [n >> 32, n & 0xFFFF_FFFF]
}

/// Recombines summed halves; exact while fewer than 2^32 ranks contribute.
fn combine([hi, lo]: [u64; 2]) -> u128 {
    (u128::from(hi) << 32) + u128::from(lo)
}

impl IndexMap {
    /// The map in which this rank owns `num_owned` indices and holds no ghosts. Collective: every
    /// rank of `comm` calls it, and rank r's owned indices get the global numbers after those of
    /// the ranks below r ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Errors
    ///
    /// `TooLarge` on every rank if the global size exceeds `i64::MAX`. (The sums run on the
    /// 32-bit halves of the counts, so they cannot wrap with fewer than 2^32 ranks.)
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, ParallelError, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3)?;
    /// assert_eq!(map.owned_range(), (0, 3));
    ///
    /// assert!(matches!(IndexMap::new(&Serial, usize::MAX), Err(ParallelError::TooLarge)));
    /// # Ok::<(), ParallelError>(())
    /// ```
    pub fn new(comm: &dyn CommDyn, num_owned: usize) -> Result<IndexMap> {
        let n = u64::try_from(num_owned).map_err(|_| ParallelError::TooLarge)?;
        let mut total = halves(n);
        let mut before = halves(n);
        comm.all_reduce_bytes(
            bytemuck::bytes_of_mut(&mut total),
            DType::U64,
            ReduceOp::Sum,
        );
        comm.exscan_bytes(
            bytemuck::bytes_of_mut(&mut before),
            DType::U64,
            ReduceOp::Sum,
        );

        // begin + n <= total, so all three fit in i64 once total does.
        let size_global = i64::try_from(combine(total)).map_err(|_| ParallelError::TooLarge)?;
        let begin = i64::try_from(combine(before)).map_err(|_| ParallelError::TooLarge)?;
        let end = i64::try_from(n)
            .ok()
            .and_then(|n| begin.checked_add(n))
            .ok_or(ParallelError::TooLarge)?;
        Ok(IndexMap {
            owned_range: (begin, end),
            ghosts: Vec::new(),
            ghost_owners: Vec::new(),
            size_global,
            exchange: Rc::new(Exchange::empty()),
            device: OnceCell::new(),
        })
    }
    // ADR-0026: requests by `all_to_all_v`, owners range-check them (agreed); forward and
    // transposed reverse neighbourhoods; send lists ordered by (neighbour rank, ghost position on
    // the receiver).
    /// The map in which this rank owns `num_owned` indices and holds the ghosts `ghosts`:
    /// `ghosts[k]` is the global number of ghost k and `ghost_owners[k]` the rank that owns it.
    /// Collective ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// The owners check that they own the indices asked for. The map then knows the ranks it
    /// exchanges with: it receives from the owners of its ghosts and sends to the ranks that
    /// hold its owned indices as ghosts, both in ascending rank order.
    ///
    /// # Errors
    ///
    /// Agreed over the ranks: ranks without a local error return `RemoteFailure` with the lowest
    /// failing rank.
    /// - `LengthMismatch` if `ghost_owners` and `ghosts` differ in length;
    /// - `IndexOutOfRange { index: owner, len: size }` for an owner that is not another rank;
    /// - `IndexOutOfRange { index: g, len: size_global }` on the owner, for a requested global
    ///   index g it does not own;
    /// - `TooLarge` if the local count does not fit u32, or as [`IndexMap::new`].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{CommDyn, IndexMap, Result};
    ///
    /// /// Each rank owns three indices and holds the first index of the next rank, round the
    /// /// ring, as a ghost.
    /// fn ring(comm: &dyn CommDyn) -> Result<IndexMap> {
    ///     let next = (comm.rank() + 1) % comm.size();
    ///     IndexMap::with_ghosts(comm, 3, vec![3 * next as i64], vec![next as i32])
    /// }
    ///
    /// // `maps`: `ring` called on each of two ranks, run as two threads of this process by a
    /// // test communicator. Under MPI, each process calls `ring` with its `Mpi`.
    /// # let maps = tetraloma_testing_base::ThreadComm::run(2, |comm| {
    /// #     let map = ring(&comm).unwrap();
    /// #     (map.owned_range(), map.ghosts().to_vec(), map.ghost_owners().to_vec(), map.size_global())
    /// # });
    /// // Rank 0 owns the global indices 0, 1, 2 and holds index 3 of rank 1 as a ghost.
    /// assert_eq!(maps[0], ((0, 3), vec![3], vec![1], 6));
    /// // Rank 1 owns 3, 4, 5 and holds index 0 of rank 0.
    /// assert_eq!(maps[1], ((3, 6), vec![0], vec![0], 6));
    /// ```
    ///
    /// On one rank there is no other rank to take ghosts from:
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, ParallelError, Serial};
    ///
    /// let map = IndexMap::with_ghosts(&Serial, 4, vec![], vec![])?;
    /// assert_eq!((map.owned_range(), map.num_ghosts()), ((0, 4), 0));
    /// let err = IndexMap::with_ghosts(&Serial, 4, vec![2], vec![0]);
    /// assert!(matches!(err, Err(ParallelError::IndexOutOfRange { index: 0, len: 1 })));
    /// # Ok::<(), ParallelError>(())
    /// ```
    pub fn with_ghosts(
        comm: &dyn CommDyn,
        num_owned: usize,
        ghosts: Vec<i64>,
        ghost_owners: Vec<i32>,
    ) -> Result<IndexMap> {
        let base = IndexMap::new(comm, num_owned)?;
        let (p, rank) = (comm.size(), comm.rank());

        // Local checks, agreed before any exchange.
        let local = (|| {
            if ghost_owners.len() != ghosts.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: ghosts.len(),
                    found: ghost_owners.len(),
                });
            }
            if let Some(&o) = ghost_owners
                .iter()
                .find(|&&o| usize::try_from(o).map_or(true, |o| o >= p || o == rank))
            {
                return Err(ParallelError::IndexOutOfRange {
                    index: usize::try_from(o).unwrap_or(usize::MAX),
                    len: p,
                });
            }
            let local = num_owned
                .checked_add(ghosts.len())
                .ok_or(ParallelError::TooLarge)?;
            u32::try_from(local).map_err(|_| ParallelError::TooLarge)?;
            Ok(())
        })();
        agree(comm, local)?;

        // Requests to the owners: ghosts grouped by owner, in ghost order within each owner.
        let mut order: Vec<usize> = (0..ghosts.len()).collect();
        order.sort_by_key(|&k| ghost_owners[k]);
        let mut request_counts = vec![0_usize; p];
        for &o in &ghost_owners {
            request_counts[o as usize] += 1;
        }
        let request: Vec<i64> = order.iter().map(|&k| ghosts[k]).collect();
        let (requested, requested_counts) = comm.all_to_all_v(&request, &request_counts)?;

        // Owners range-check the requests.
        let (begin, end) = base.owned_range;
        let local = match requested.iter().find(|g| !(begin..end).contains(g)) {
            Some(&g) => Err(ParallelError::IndexOutOfRange {
                index: usize::try_from(g).unwrap_or(usize::MAX),
                len: usize::try_from(base.size_global).unwrap_or(usize::MAX),
            }),
            None => Ok(()),
        };
        agree(comm, local)?;

        // In range and below u32 (checked above), so the casts are exact.
        let send_idx: Vec<u32> = requested.iter().map(|&g| (g - begin) as u32).collect();
        let destinations: Vec<usize> = (0..p).filter(|&r| requested_counts[r] > 0).collect();
        let send_counts: Vec<usize> = destinations.iter().map(|&r| requested_counts[r]).collect();
        let sources: Vec<usize> = (0..p).filter(|&r| request_counts[r] > 0).collect();
        let recv_counts: Vec<usize> = sources.iter().map(|&r| request_counts[r]).collect();
        let recv_idx: Vec<u32> = order.iter().map(|&k| (num_owned + k) as u32).collect();
        let forward = Neighbourhood::new(comm, sources.clone(), destinations.clone())?;
        let reverse = Neighbourhood::new(comm, destinations, sources)?;
        Ok(IndexMap {
            ghosts,
            ghost_owners,
            exchange: Rc::new(Exchange {
                forward,
                reverse,
                send_idx,
                send_counts,
                recv_idx,
                recv_counts,
            }),
            ..base
        })
    }
    // Design: section 28 (zero per-DOF communication), section 18 (dependency rule 7);
    // ADR-0026, ADR-0085.
    /// Builds an [`IndexMap`] directly from pre-expanded forward exchange lists without a
    /// per-index `all_to_all_v`, for `tetraloma-function` (which expands entity exchange lists
    /// by `k` DOFs per entity locally on the host); not part of the stable API.
    ///
    /// Collective over `comm`. The caller guarantees that `sources` and `destinations` are
    /// mutually consistent across ranks and that `send_idx` / `recv_idx` match in order within
    /// each neighbour. Local invariants are checked and agreed across ranks before creating the
    /// forward and reverse [`Neighbourhood`]s.
    ///
    /// # Errors
    ///
    /// Agreed over the ranks (`RemoteFailure` on ranks without a local error):
    /// - `LengthMismatch` if `ghost_owners`, `send_counts`, `recv_counts`, `send_idx` or
    ///   `recv_idx` disagree in length with their companion slices or count sums;
    /// - `IndexOutOfRange` for an owner rank outside `0..size` or equal to this rank, a ghost
    ///   global index outside `0..size_global` or within `owned_range`, a `send_idx` entry
    ///   `>= num_owned`, a `recv_idx` entry outside `num_owned..num_local`, a duplicate
    ///   `recv_idx` entry, or a ghost whose `ghost_owners` rank differs from its source rank;
    /// - `TooLarge` if local indices exceed `u32::MAX`, counts overflow `usize`, or as
    ///   [`IndexMap::new`].
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_exchange(
        comm: &dyn CommDyn,
        num_owned: usize,
        ghosts: Vec<i64>,
        ghost_owners: Vec<i32>,
        sources: Vec<usize>,
        destinations: Vec<usize>,
        send_counts: Vec<usize>,
        send_idx: Vec<u32>,
        recv_counts: Vec<usize>,
        recv_idx: Vec<u32>,
    ) -> Result<IndexMap> {
        let base = IndexMap::new(comm, num_owned)?;
        let (p, rank) = (comm.size(), comm.rank());
        let (begin, end) = base.owned_range;

        let local = (|| -> Result<()> {
            if ghost_owners.len() != ghosts.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: ghosts.len(),
                    found: ghost_owners.len(),
                });
            }
            if let Some(&o) = ghost_owners
                .iter()
                .find(|&&o| usize::try_from(o).map_or(true, |o| o >= p || o == rank))
            {
                return Err(ParallelError::IndexOutOfRange {
                    index: usize::try_from(o).unwrap_or(usize::MAX),
                    len: p,
                });
            }
            if let Some(&g) = ghosts
                .iter()
                .find(|&&g| g < 0 || g >= base.size_global || (begin..end).contains(&g))
            {
                return Err(ParallelError::IndexOutOfRange {
                    index: usize::try_from(g).unwrap_or(usize::MAX),
                    len: usize::try_from(base.size_global).unwrap_or(usize::MAX),
                });
            }
            let local = num_owned
                .checked_add(ghosts.len())
                .ok_or(ParallelError::TooLarge)?;
            u32::try_from(local).map_err(|_| ParallelError::TooLarge)?;

            if send_counts.len() != destinations.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: destinations.len(),
                    found: send_counts.len(),
                });
            }
            let total_send = send_counts
                .iter()
                .try_fold(0_usize, |a, &c| a.checked_add(c))
                .ok_or(ParallelError::TooLarge)?;
            if total_send != send_idx.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: total_send,
                    found: send_idx.len(),
                });
            }
            if let Some(&s) = send_idx.iter().find(|&&s| (s as usize) >= num_owned) {
                return Err(ParallelError::IndexOutOfRange {
                    index: s as usize,
                    len: num_owned,
                });
            }

            if recv_counts.len() != sources.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: sources.len(),
                    found: recv_counts.len(),
                });
            }
            if recv_idx.len() != ghosts.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: ghosts.len(),
                    found: recv_idx.len(),
                });
            }
            let mut seen = vec![false; ghosts.len()];
            let mut pos = 0_usize;
            for (&src, &cnt) in sources.iter().zip(&recv_counts) {
                let end_pos = pos.checked_add(cnt).ok_or(ParallelError::TooLarge)?;
                let slice = recv_idx
                    .get(pos..end_pos)
                    .ok_or(ParallelError::LengthMismatch {
                        expected: end_pos,
                        found: recv_idx.len(),
                    })?;
                for &r in slice {
                    let r = r as usize;
                    if r < num_owned || r >= local {
                        return Err(ParallelError::IndexOutOfRange {
                            index: r,
                            len: local,
                        });
                    }
                    let g = r - num_owned;
                    if seen[g] {
                        return Err(ParallelError::IndexOutOfRange {
                            index: r,
                            len: local,
                        });
                    }
                    if ghost_owners[g] as usize != src {
                        return Err(ParallelError::IndexOutOfRange {
                            index: ghost_owners[g] as usize,
                            len: p,
                        });
                    }
                    seen[g] = true;
                }
                pos = end_pos;
            }
            if pos != recv_idx.len() {
                return Err(ParallelError::LengthMismatch {
                    expected: pos,
                    found: recv_idx.len(),
                });
            }
            Ok(())
        })();
        agree(comm, local)?;

        let forward = Neighbourhood::new(comm, sources.clone(), destinations.clone())?;
        let reverse = Neighbourhood::new(comm, destinations, sources)?;
        Ok(IndexMap {
            ghosts,
            ghost_owners,
            exchange: Rc::new(Exchange {
                forward,
                reverse,
                send_idx,
                send_counts,
                recv_idx,
                recv_counts,
            }),
            ..base
        })
    }
    /// The [`Scatterer`] of this map for arrays of `block_size` values per local index on
    /// `client`'s device: `block_size · num_local()` values, the owned blocks first. Not collective
    /// ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#scatterers)).
    ///
    /// The first call uploads the map's lists of indices to send and receive, and the map
    /// keeps them for later scatterers on the same device; a scatterer on another device
    /// uploads its own copy. Make a scatterer once and use it for every exchange.
    ///
    /// # Errors
    ///
    /// `LengthMismatch` if `block_size` is 0; `TooLarge` if the local values or the reverse
    /// buffer do not fit u32 indices; device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, ParallelError, Serial, Transport};
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing_base::test_client();
    /// let map = IndexMap::new(&Serial, 4)?;
    /// // Three values per index: arrays of 3 · 4 values.
    /// let scatterer = map.scatterer(&client, 3)?;
    /// assert_eq!(scatterer.transport(), Transport::HostStaged);
    /// // A block of no values is refused.
    /// assert!(matches!(map.scatterer(&client, 0), Err(ParallelError::LengthMismatch { .. })));
    /// # Ok::<(), ParallelError>(())
    /// ```
    pub fn scatterer(&self, client: &Client, block_size: usize) -> Result<Scatterer> {
        Scatterer::new(self, client, block_size)
    }
    /// The forward send lists: (destination ranks, count per destination, owned local
    /// indices in send order). Used by `tetraloma-function` and by tests of the exchange pattern;
    /// not part of the stable API.
    #[doc(hidden)]
    pub fn send_lists(&self) -> (&[usize], &[usize], &[u32]) {
        let e = &self.exchange;
        (e.forward.destinations(), &e.send_counts, &e.send_idx)
    }
    /// The forward receive lists: (source ranks, count per source, ghost local indices in
    /// receive order). Used by `tetraloma-function` and by tests of the exchange pattern;
    /// not part of the stable API.
    #[doc(hidden)]
    pub fn recv_lists(&self) -> (&[usize], &[usize], &[u32]) {
        let e = &self.exchange;
        (e.forward.sources(), &e.recv_counts, &e.recv_idx)
    }
    /// The bytes of the host vectors (ghosts, owners, neighbour ranks, counts and index lists)
    /// plus the cached device index lists, if a scatterer created them. For memory accounting
    /// in tests (`Mesh::footprint_bytes`, ADR-0035); not part of the stable API. Clones share
    /// the exchange lists, and each clone counts them.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// assert_eq!(map.footprint_bytes(), 0);
    /// ```
    #[doc(hidden)]
    pub fn footprint_bytes(&self) -> usize {
        let e = &self.exchange;
        let ranks = e.forward.sources().len()
            + e.forward.destinations().len()
            + e.reverse.sources().len()
            + e.reverse.destinations().len();
        size_of_val(self.ghosts.as_slice())
            + size_of_val(self.ghost_owners.as_slice())
            + ranks * size_of::<usize>()
            + size_of_val(e.send_counts.as_slice())
            + size_of_val(e.recv_counts.as_slice())
            + size_of_val(e.send_idx.as_slice())
            + size_of_val(e.recv_idx.as_slice())
            + self.device.get().map_or(0, SharedIndices::footprint_bytes)
    }
    /// The communication pattern, for the scatterer.
    pub(crate) fn exchange_rc(&self) -> Rc<Exchange> {
        Rc::clone(&self.exchange)
    }
    /// The cached device index lists, for the scatterer.
    pub(crate) fn device_cache(&self) -> &OnceCell<SharedIndices> {
        &self.device
    }
    /// The global numbers `[begin, end)` of the indices this rank owns ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// assert_eq!(map.owned_range(), (0, 3));
    /// ```
    pub fn owned_range(&self) -> (i64, i64) {
        self.owned_range
    }
    /// The global number of each ghost, in the order of the local ghost indices ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// // Serial maps have no ghosts.
    /// assert!(map.ghosts().is_empty());
    /// ```
    pub fn ghosts(&self) -> &[i64] {
        &self.ghosts
    }
    /// The rank that owns each ghost ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// assert!(map.ghost_owners().is_empty());
    /// ```
    pub fn ghost_owners(&self) -> &[i32] {
        &self.ghost_owners
    }
    /// The number of indices this rank owns; local indices `0..num_owned()` are the owned ones
    /// ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// assert_eq!(map.num_owned(), 3);
    /// ```
    pub fn num_owned(&self) -> usize {
        // Fits: it was a usize when the map was built.
        (self.owned_range.1 - self.owned_range.0) as usize
    }
    /// The number of ghosts on this rank ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// assert_eq!(map.num_ghosts(), 0);
    /// ```
    pub fn num_ghosts(&self) -> usize {
        self.ghosts.len()
    }
    /// The number of local indices: owned plus ghosts ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// assert_eq!(map.num_local(), 3);
    /// ```
    pub fn num_local(&self) -> usize {
        self.num_owned() + self.num_ghosts()
    }
    /// The number of indices over all ranks: the sum of `num_owned()` ([Halo
    /// exchange](https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps)).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_parallel::{IndexMap, Serial};
    ///
    /// let map = IndexMap::new(&Serial, 3).unwrap();
    /// // Serial: one rank owns everything.
    /// assert_eq!(map.size_global(), 3);
    /// ```
    pub fn size_global(&self) -> i64 {
        self.size_global
    }
}

// ADR-0026.
/// A copy that shares the communication pattern; the device copies of the index lists, which a
/// scatterer makes, are not copied.
///
/// # Example
///
/// ```
/// use tetraloma_parallel::{IndexMap, Serial};
///
/// let map = IndexMap::new(&Serial, 5).unwrap();
/// let copy = map.clone();
/// assert_eq!((copy.owned_range(), copy.size_global()), (map.owned_range(), map.size_global()));
/// ```
impl Clone for IndexMap {
    fn clone(&self) -> Self {
        IndexMap {
            owned_range: self.owned_range,
            ghosts: self.ghosts.clone(),
            ghost_owners: self.ghost_owners.clone(),
            size_global: self.size_global,
            exchange: Rc::clone(&self.exchange),
            device: OnceCell::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Serial;
    use proptest::prelude::*;

    /// Pretends to be rank `rank` of `size` ranks that all pass the same buffer: the sum is
    /// `size` times the value and the exclusive scan `rank` times. Only u64 sums.
    #[derive(Clone)]
    struct Uniform {
        rank: usize,
        size: usize,
    }

    impl Uniform {
        fn scale(buf: &mut [u8], dtype: DType, op: ReduceOp, factor: usize) {
            assert!(matches!((dtype, op), (DType::U64, ReduceOp::Sum)));
            let words: &mut [u64] = bytemuck::cast_slice_mut(buf);
            for w in words {
                *w = w
                    .checked_mul(factor as u64)
                    .expect("the test values do not wrap");
            }
        }
    }

    impl CommDyn for Uniform {
        fn rank(&self) -> usize {
            self.rank
        }
        fn size(&self) -> usize {
            self.size
        }
        fn barrier(&self) {}
        fn all_reduce_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
            Self::scale(buf, dtype, op, self.size);
        }
        fn exscan_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp) {
            Self::scale(buf, dtype, op, self.rank);
        }
        fn all_to_all_v_bytes(
            &self,
            _: &[u8],
            _: &[usize],
            _: &mut [u8],
            _: &[usize],
            _: DType,
        ) -> tetraloma_comm::Result<()> {
            unimplemented!()
        }
        fn neighbour_all_to_all_v_bytes(
            &self,
            _: &Neighbourhood,
            _: &[u8],
            _: &[usize],
            _: &mut [u8],
            _: &[usize],
            _: DType,
        ) -> tetraloma_comm::Result<()> {
            unimplemented!()
        }
        fn duplicate(&self) -> std::rc::Rc<dyn CommDyn> {
            std::rc::Rc::new(self.clone())
        }
    }

    #[test]
    fn empty_map() {
        let map = IndexMap::new(&Serial, 0).unwrap();
        assert_eq!(map.owned_range(), (0, 0));
        assert_eq!(
            (map.num_owned(), map.num_local(), map.size_global()),
            (0, 0, 0)
        );
    }

    #[test]
    fn largest_serial_map_fits_and_one_more_is_too_large() {
        let max = i64::MAX as usize;
        let map = IndexMap::new(&Serial, max).unwrap();
        assert_eq!(map.owned_range(), (0, i64::MAX));
        assert_eq!(map.num_owned(), max);
        assert!(matches!(
            IndexMap::new(&Serial, max + 1),
            Err(ParallelError::TooLarge)
        ));
        assert!(matches!(
            IndexMap::new(&Serial, usize::MAX),
            Err(ParallelError::TooLarge)
        ));
    }

    #[test]
    fn ranges_on_several_ranks() {
        for rank in 0..4 {
            let comm = Uniform { rank, size: 4 };
            let map = IndexMap::new(&comm, 5).unwrap();
            let begin = 5 * rank as i64;
            assert_eq!(map.owned_range(), (begin, begin + 5));
            assert_eq!(map.size_global(), 20);
            assert_eq!(map.num_ghosts(), 0);
        }
    }

    #[test]
    fn global_overflow_is_too_large_on_every_rank() {
        // 3 * 2^61 fits in i64; 4 * 2^61 = 2^63 does not.
        let n = 1_usize << 61;
        let last = IndexMap::new(&Uniform { rank: 2, size: 3 }, n).unwrap();
        assert_eq!(last.owned_range(), (1 << 62, 3 << 61));
        assert_eq!(last.size_global(), 3 << 61);
        for rank in 0..4 {
            let r = IndexMap::new(&Uniform { rank, size: 4 }, n);
            assert!(matches!(r, Err(ParallelError::TooLarge)), "rank {rank}");
        }
        // The sum of the halves does not wrap even when the total exceeds u64.
        for rank in 0..4 {
            let r = IndexMap::new(&Uniform { rank, size: 4 }, 1 << 62);
            assert!(matches!(r, Err(ParallelError::TooLarge)), "rank {rank}");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn prop_serial_map(n in 0..=(i64::MAX as usize)) {
            let map = IndexMap::new(&Serial, n).unwrap();
            prop_assert_eq!(map.owned_range(), (0, n as i64));
            prop_assert_eq!(map.size_global(), n as i64);
            prop_assert_eq!(map.num_owned(), n);
            prop_assert_eq!(map.num_ghosts(), 0);
            prop_assert_eq!(map.num_local(), n);
            prop_assert!(map.ghosts().is_empty());
            prop_assert!(map.ghost_owners().is_empty());
        }

        #[test]
        fn prop_too_large_serial(n in (i64::MAX as usize + 1)..=usize::MAX) {
            prop_assert!(matches!(IndexMap::new(&Serial, n), Err(ParallelError::TooLarge)));
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn prop_uniform_ranks(size in 1..64_usize, rank_seed in any::<usize>(), n in 0..(1_usize << 40)) {
            let rank = rank_seed % size;
            let map = IndexMap::new(&Uniform { rank, size }, n).unwrap();
            let begin = (rank * n) as i64;
            prop_assert_eq!(map.owned_range(), (begin, begin + n as i64));
            prop_assert_eq!(map.size_global(), (size * n) as i64);
            prop_assert_eq!(map.num_local(), n);
        }
    }

    /// Wraps a communicator and panics if `all_to_all_v_bytes` is ever called.
    #[derive(Clone)]
    struct NoAllToAll<C>(C);

    impl<C: crate::Comm> CommDyn for NoAllToAll<C> {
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
        ) -> tetraloma_comm::Result<()> {
            panic!("from_exchange must not call all_to_all_v_bytes");
        }
        fn neighbour_all_to_all_v_bytes(
            &self,
            nb: &Neighbourhood,
            send: &[u8],
            send_counts: &[usize],
            recv: &mut [u8],
            recv_counts: &[usize],
            dtype: DType,
        ) -> tetraloma_comm::Result<()> {
            self.0
                .neighbour_all_to_all_v_bytes(nb, send, send_counts, recv, recv_counts, dtype)
        }
        fn duplicate(&self) -> std::rc::Rc<dyn CommDyn> {
            std::rc::Rc::new(self.clone())
        }
    }

    #[test]
    fn from_exchange_matches_with_ghosts() {
        use crate::ReverseOp;
        use tetraloma_device::DeviceBuffer;
        use tetraloma_testing_base::{run_thread_ranks, test_client};

        // Single rank: empty ghosts and exchange lists.
        let serial_ref = IndexMap::with_ghosts(&Serial, 5, vec![], vec![]).unwrap();
        let serial_got = IndexMap::from_exchange(
            &NoAllToAll(Serial),
            5,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        assert_eq!(serial_got.owned_range(), serial_ref.owned_range());
        assert_eq!(serial_got.size_global(), serial_ref.size_global());
        assert_eq!(serial_got.send_lists(), serial_ref.send_lists());
        assert_eq!(serial_got.recv_lists(), serial_ref.recv_lists());

        // Multi-rank (2, 3, 4 ranks): expand an entity IndexMap by k = 3 locally.
        for n_ranks in [2, 3, 4] {
            run_thread_ranks(n_ranks, |comm| {
                let rank = comm.rank();
                // Rank 2 on 4 ranks owns 0 entities to cover empty-owned ranks.
                let owned_counts: Vec<usize> = (0..n_ranks)
                    .map(|r| if n_ranks == 4 && r == 2 { 0 } else { r + 2 })
                    .collect();
                let mut starts = vec![0_i64; n_ranks];
                for r in 1..n_ranks {
                    starts[r] = starts[r - 1] + owned_counts[r - 1] as i64;
                }
                let mut ent_ghosts = Vec::new();
                let mut ent_owners = Vec::new();
                for other in 0..n_ranks {
                    if other == rank || owned_counts[other] == 0 {
                        continue;
                    }
                    // Ghost the first and last owned entity of each non-empty peer.
                    ent_ghosts.push(starts[other]);
                    ent_owners.push(other as i32);
                    if owned_counts[other] > 1 && (rank + other) % 2 == 0 {
                        ent_ghosts.push(starts[other] + owned_counts[other] as i64 - 1);
                        ent_owners.push(other as i32);
                    }
                }
                let base = IndexMap::with_ghosts(&comm, owned_counts[rank], ent_ghosts, ent_owners)
                    .unwrap();

                let k = 3_usize;
                let num_owned = base.num_owned() * k;
                let mut ghosts = Vec::with_capacity(base.num_ghosts() * k);
                let mut ghost_owners = Vec::with_capacity(base.num_ghosts() * k);
                for (&eg, &owner) in base.ghosts().iter().zip(base.ghost_owners()) {
                    for i in 0..k {
                        ghosts.push(eg * k as i64 + i as i64);
                        ghost_owners.push(owner);
                    }
                }
                let (dests, sc, si) = base.send_lists();
                let (srcs, rc, ri) = base.recv_lists();
                let send_counts: Vec<usize> = sc.iter().map(|&c| c * k).collect();
                let recv_counts: Vec<usize> = rc.iter().map(|&c| c * k).collect();
                let send_idx: Vec<u32> = si
                    .iter()
                    .flat_map(|&e| (0..k as u32).map(move |i| e * k as u32 + i))
                    .collect();
                let recv_idx: Vec<u32> = ri
                    .iter()
                    .flat_map(|&e| {
                        let g = e - base.num_owned() as u32;
                        (0..k as u32).map(move |i| num_owned as u32 + g * k as u32 + i)
                    })
                    .collect();

                let want =
                    IndexMap::with_ghosts(&comm, num_owned, ghosts.clone(), ghost_owners.clone())
                        .unwrap();
                let got = IndexMap::from_exchange(
                    &NoAllToAll(comm.clone()),
                    num_owned,
                    ghosts,
                    ghost_owners,
                    srcs.to_vec(),
                    dests.to_vec(),
                    send_counts,
                    send_idx,
                    recv_counts,
                    recv_idx,
                )
                .unwrap();

                assert_eq!(got.owned_range(), want.owned_range());
                assert_eq!(got.size_global(), want.size_global());
                assert_eq!(got.ghosts(), want.ghosts());
                assert_eq!(got.ghost_owners(), want.ghost_owners());
                assert_eq!(got.send_lists(), want.send_lists());
                assert_eq!(got.recv_lists(), want.recv_lists());

                // Verify forward and reverse Scatterer match identically.
                let client = test_client();
                let init: Vec<f32> = (0..got.num_local())
                    .map(|i| {
                        if i < got.num_owned() {
                            (got.owned_range().0 as usize + i + 1) as f32
                        } else {
                            (rank as f32 + 1.0) * 0.25 + i as f32
                        }
                    })
                    .collect();
                let mut x_got = DeviceBuffer::from_host(&client, &init).unwrap();
                let mut x_want = DeviceBuffer::from_host(&client, &init).unwrap();
                got.scatterer(&client, 1)
                    .unwrap()
                    .forward(&mut x_got)
                    .unwrap();
                want.scatterer(&client, 1)
                    .unwrap()
                    .forward(&mut x_want)
                    .unwrap();
                assert_eq!(x_got.to_host().unwrap(), x_want.to_host().unwrap());

                let mut r_got = DeviceBuffer::from_host(&client, &init).unwrap();
                let mut r_want = DeviceBuffer::from_host(&client, &init).unwrap();
                got.scatterer(&client, 1)
                    .unwrap()
                    .reverse(&mut r_got, ReverseOp::Add)
                    .unwrap();
                want.scatterer(&client, 1)
                    .unwrap()
                    .reverse(&mut r_want, ReverseOp::Add)
                    .unwrap();
                assert_eq!(r_got.to_host().unwrap(), r_want.to_host().unwrap());
            });
        }
    }

    #[test]
    fn from_exchange_validates_inputs_and_agrees_on_errors() {
        use tetraloma_testing_base::ThreadComm;

        // Length mismatch between ghosts and ghost_owners.
        let err = IndexMap::from_exchange(
            &Serial,
            2,
            vec![],
            vec![0],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        assert!(matches!(err, Err(ParallelError::LengthMismatch { .. })));

        // Out-of-range send_idx on rank 1 is agreed as RemoteFailure on rank 0.
        let out = ThreadComm::run(2, |comm| {
            let (rank, other) = (comm.rank(), 1 - comm.rank());
            let bad_send = if rank == 1 { vec![9] } else { vec![0] };
            IndexMap::from_exchange(
                &comm,
                2,
                vec![2 * other as i64],
                vec![other as i32],
                vec![other],
                vec![other],
                vec![1],
                bad_send,
                vec![1],
                vec![2],
            )
            .err()
        });
        assert!(matches!(
            out[0],
            Some(ParallelError::RemoteFailure { rank: 1 })
        ));
        assert!(matches!(
            out[1],
            Some(ParallelError::IndexOutOfRange { index: 9, len: 2 })
        ));

        // Duplicate recv_idx rejected.
        let out = ThreadComm::run(2, |comm| {
            let other = 1 - comm.rank();
            let recv_idx = if comm.rank() == 0 {
                vec![2, 2]
            } else {
                vec![2, 3]
            };
            IndexMap::from_exchange(
                &comm,
                2,
                vec![2 * other as i64, 2 * other as i64 + 1],
                vec![other as i32; 2],
                vec![other],
                vec![other],
                vec![2],
                vec![0, 1],
                vec![2],
                recv_idx,
            )
            .err()
        });
        assert!(matches!(
            out[0],
            Some(ParallelError::IndexOutOfRange { index: 2, len: 4 })
        ));
        assert!(matches!(
            out[1],
            Some(ParallelError::RemoteFailure { rank: 0 })
        ));

        // Self-owner, ghost inside owned_range / out of size_global, count/len mismatches,
        // recv_idx outside num_owned..num_local, and owner vs source mismatch.
        let check_serial_err = |ghosts, owners, srcs, dests, sc, si, rc, ri| {
            IndexMap::from_exchange(&Serial, 2, ghosts, owners, srcs, dests, sc, si, rc, ri).err()
        };
        assert!(matches!(
            check_serial_err(
                vec![0],
                vec![0],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![]
            ),
            Some(ParallelError::IndexOutOfRange { index: 0, len: 1 })
        ));
        assert!(matches!(
            check_serial_err(
                vec![],
                vec![],
                vec![],
                vec![],
                vec![1],
                vec![],
                vec![],
                vec![]
            ),
            Some(ParallelError::LengthMismatch {
                expected: 0,
                found: 1
            })
        ));
        assert!(matches!(
            check_serial_err(
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![0],
                vec![],
                vec![]
            ),
            Some(ParallelError::LengthMismatch {
                expected: 0,
                found: 1
            })
        ));
        assert!(matches!(
            check_serial_err(
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![1],
                vec![]
            ),
            Some(ParallelError::LengthMismatch {
                expected: 0,
                found: 1
            })
        ));

        // Ghost inside own range and out of global range, recv_idx < num_owned, recv count mismatch.
        let out = ThreadComm::run(2, |comm| {
            let (r, other) = (comm.rank(), 1 - comm.rank());
            let e1 = IndexMap::from_exchange(
                &comm,
                2,
                vec![0],
                vec![other as i32],
                vec![other],
                vec![other],
                vec![1],
                vec![0],
                vec![1],
                vec![2],
            )
            .err();
            let bad_oor = if r == 0 { 99 } else { 0 };
            let e2 = IndexMap::from_exchange(
                &comm,
                2,
                vec![bad_oor],
                vec![other as i32],
                vec![other],
                vec![other],
                vec![1],
                vec![0],
                vec![1],
                vec![2],
            )
            .err();
            let bad_ridx = if r == 0 { vec![1] } else { vec![2] };
            let e3 = IndexMap::from_exchange(
                &comm,
                2,
                vec![2 * other as i64],
                vec![other as i32],
                vec![other],
                vec![other],
                vec![1],
                vec![0],
                vec![1],
                bad_ridx,
            )
            .err();
            let bad_rc = if r == 0 { vec![2] } else { vec![1] };
            let e4 = IndexMap::from_exchange(
                &comm,
                2,
                vec![2 * other as i64],
                vec![other as i32],
                vec![other],
                vec![other],
                vec![1],
                vec![0],
                bad_rc,
                vec![2],
            )
            .err();
            (e1, e2, e3, e4)
        });
        assert!(matches!(
            out[0].0,
            Some(ParallelError::IndexOutOfRange { index: 0, len: 4 })
        ));
        assert!(matches!(
            out[0].1,
            Some(ParallelError::IndexOutOfRange { index: 99, len: 4 })
        ));
        assert!(matches!(
            out[0].2,
            Some(ParallelError::IndexOutOfRange { index: 1, len: 3 })
        ));
        assert!(matches!(
            out[0].3,
            Some(ParallelError::LengthMismatch {
                expected: 2,
                found: 1
            })
        ));
        assert!(matches!(
            out[1].0,
            Some(ParallelError::RemoteFailure { rank: 0 })
        ));

        // Ghost owner rank (2) differs from the source rank (1) whose recv bucket holds it.
        let out = ThreadComm::run(3, |comm| {
            let r = comm.rank();
            let (ghosts, owners, srcs, dests, sc, si, rc, ri) = match r {
                0 => (
                    vec![4],
                    vec![2],
                    vec![1],
                    vec![],
                    vec![],
                    vec![],
                    vec![1],
                    vec![2],
                ),
                1 => (
                    vec![],
                    vec![],
                    vec![],
                    vec![0],
                    vec![1],
                    vec![0],
                    vec![],
                    vec![],
                ),
                _ => (
                    vec![],
                    vec![],
                    vec![],
                    vec![],
                    vec![],
                    vec![],
                    vec![],
                    vec![],
                ),
            };
            IndexMap::from_exchange(&comm, 2, ghosts, owners, srcs, dests, sc, si, rc, ri).err()
        });
        assert!(matches!(
            out[0],
            Some(ParallelError::IndexOutOfRange { index: 2, len: 3 })
        ));
        assert!(matches!(
            out[1],
            Some(ParallelError::RemoteFailure { rank: 0 })
        ));
        assert!(matches!(
            out[2],
            Some(ParallelError::RemoteFailure { rank: 0 })
        ));
    }
}
