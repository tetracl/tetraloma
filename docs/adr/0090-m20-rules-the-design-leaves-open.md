# ADR-0090: M20, rules the design leaves open and M19 gate follow-ups

Status: Accepted
Date: 2026-12-09
Decision issue: #287
Raised by: the plan of M20 (`docs/plans/M20.md`) and M19 gate findings G1, G3, G8, G9, G10 and G14 (`docs/reviews/M19.md`)

## Context

Planning **M20: Device graphs and coarsening** (`docs/roadmap.md`, sections 7, 8, 18 and 34) found four areas where `docs/design.md` leaves contracts open that directly affect M20's public surface, device kernels and committed A10 fixture, alongside six deferred design-sync items from the M19 gate (`docs/reviews/M19.md`, G1, G3, G8, G9, G10 and G14) that the maintainer directed folding into M20's ADR on 2026-12-09.

### 1. M20 scope of `DeviceGraph::from_dist` and M19 gate finding G9 (sections 33 and 34)

- Roadmap M20's `Out of scope` states: *"refinement and `DeviceMultilevel` (M21); graphs distributed over ranks (M22)."* Roadmap M22 bullet 1 (A1) is the first acceptance criterion that tests `DeviceGraph::from_dist` (on 1–4 ranks of `ThreadComm`).
- Listing G2 (`docs/design.md:3305–3339`) lists `DeviceGraph::from_graph`, `DeviceGraph::from_dist`, `DeviceGraph::index_map`, `DeviceGraph::quality`, `Quality` and `DeviceMultilevel` together across M20–M22. M20 also adds `tetraloma-graph` to `scripts/check-user-docs.sh` (A12), which requires every public method to have a working implementation and a running `# Example` doctest.
- M19 gate finding G9 (`docs/reviews/M19.md:97`) noted that `tetraloma-partition`'s `validate_unscaled_weights` and `scale_weights` (`tetraloma-partition/src/graph.rs:308, 384`) are `pub(crate)` and single-slice, whereas `DeviceGraph::from_dist` needs distributed validation (per-rank, not global, row entries capped at `2^31 − 1`; uncapped non-negative `i64` vertex weights; exact multiset symmetry) and identical GCD / rounding-up power-of-two vertex-weight scaling across ranks without gathering. Without a hidden hook in `tetraloma-partition`, `tetraloma-graph` would duplicate that logic.
- Following the precedent of M14 (omitting M15/M16 methods from Listing F2 until their milestones) and M19 (omitting M23's `scotch_order` from Listing G1), omitting `DeviceGraph::from_dist` in M20 keeps M20 strictly single-process on `DeviceGraph` (`from_graph`, `index_map`, `quality`, single-device coarsening) while M22 adds `DeviceGraph::from_dist` alongside distributed coarsening and Listing G1's hidden `validate_and_scale_dist` hook. `tetraloma` re-exports `GraphError` at its root in M20 (and `DeviceMultilevel` in M21).

### 2. Section 34 coarsening rules frozen by the A10 fixture, and section 22 scalar reads (sections 22 and 34)

Four rules in section 34 (`docs/design.md:3347–3356`) are under-specified for an implementation whose level-1 coarse graph must match a committed cross-backend fixture (M20 A10):

- **Exact 32-bit mixing function `h` (`docs/design.md:3353`):** Section 34 specifies *"where `h` is a fixed 32-bit mixing function of the two global ids, the seed, the level and the round, the same on host and device"*, without naming the formula. Because section 7's Vulkan target does not guarantee `shaderInt64` (and no kernel in `tetraloma-device` or `tetraloma-topology` uses `u64`), `h` must use pure 32-bit `u32` arithmetic. With the Prospector/Wellons `lowbias32` 32-bit finaliser (`x ^= x >> 16; x = x.wrapping_mul(0x7feb_352d); x ^= x >> 15; x = x.wrapping_mul(0x846c_a68b); x ^= x >> 16;`), set `s ← lowbias32(u_min ^ 0x9e37_79b9)`, then update `s ← lowbias32(s ^ x)` for `x = u_max, seed, level, round` in that order, and return `h = s`. This is pure `u32`, fast, low-bias, and bitwise identical on host and every device backend.
- **Two-hop matching (`docs/design.md:3354`):** Section 34 specifies *"If more than 25% of a level's vertices are unmatched after the rounds, each rank sorts its unmatched owned vertices by `(global id of the neighbour on their heaviest edge, vertex global id)` — with ties among equally heavy edges broken to the lowest neighbour global id — and pairs consecutive vertices with the same such neighbour, subject to `W_c`."* Three details must be fixed:
  1. The threshold in exact integer arithmetic is `4 * unmatched_global > n_global` (strictly more than 25%).
  2. Each unmatched owned vertex searches *all* of its incident edges (matched or unmatched neighbours, essential for hubs/stars whose hub was matched in round 1); isolated unmatched vertices (degree 0) carry key `u32::MAX` (so the sort is sized by the `unmatched` count already read without an extra host read, placing isolated vertices in one trailing `u32::MAX` run that pairing skips).
  3. Within each maximal run of equal `best_nbr_gid != u32::MAX` in the sorted `(best_nbr_gid, u_gid)` list, consecutive even-offset entries `(2k, 2k + 1)` from the start of the run are paired iff `w[a] + w[b] <= W_c`. Using run-local even offsets ensures pairing never crosses run boundaries and is independent of the parity of earlier runs.
- **Stopping rule and stalled levels (`docs/design.md:3350`):** Coarsening loops while `n_cur > n_c` (`n_c = max(64 · nparts, 1024)`) and fewer than 47 coarse levels have been produced (so at most 48 levels `0..=47` exist in total, and `coarsen_hierarchy`'s returned `Vec` holds at most 47 coarse levels). If a candidate coarse level has `n_coarse <= n_c`, it is kept and coarsening stops. If `n_coarse > n_c` and `10 * n_coarse > 9 * n_fine` (fewer than 10% of vertices removed), the stalled level is discarded without contracting edges and coarsening stops (matching section 33 / M19 G1a).
- **Parallel edges in `DeviceGraph::from_graph` (`docs/design.md:3311, 3347`):** `Graph::validate` allows symmetric parallel edges (`tetraloma-partition/src/host_graph.rs:13`), whereas section 34's matching key `(edge weight, h, u_min, u_max)` and two-hop heaviest-neighbour selection assume at most one edge per undirected pair `{u, v}`. Merging parallel edges during `DeviceGraph::from_graph` by summing their weights makes level 0 simple while leaving simple graphs (including all mesh dual graphs) in their input row order (`Graph::validate` already bounds total directed edge weight at `2^31 − 1`, so every vertex's weighted degree stays within `2^31 − 1`).
- **Section 22 allowed host↔device reads (`docs/design.md:2445–2452`):** Coarsening needs scalar `u32` count reads per level (`matched` per round to stop early, `unmatched` for the 25% two-hop check and sort sizing, `n_coarse` after leader scan to check stalling/stopping and size coarse buffers, `m_kept` after self-loop compaction to size sort buffers, and `max_wdeg` for the `2^31 − 1` weighted-degree limit check), plus the scalar `max_part` check in `quality`. Naming these scalar reads explicitly in section 22 avoids any ambiguity with the allowed-copies rule.

### 3. `DeviceGraph::quality` contract and M19 gate finding G10 (section 34)

- **`DeviceGraph::quality(&self, parts: &DeviceBuffer<u32>, nparts: usize) -> Result<Quality>` (`docs/design.md:3318, 3366–3368`):**
  - Validation: `parts.len() != self.index_map().num_local()` returns `GraphError::LengthMismatch`; `nparts == 0` returns `GraphError::LengthMismatch { expected: 1, found: 0 }`; `nparts > 4096` returns `GraphError::TooLarge`; any `parts[v] >= nparts` returns `GraphError::IndexOutOfRange { index, len: nparts }` (checked on device via `reduce(parts, ReduceOp::Max)` so invalid parts are never silently ignored). Empty graphs (`num_local == 0`) return `Quality { edge_cut: 0, part_weights: vec![0; nparts] }` without launching kernels over empty inputs (section 7 / ADR-0011).
  - Arithmetic: section 34 bounds each vertex's weighted degree at `2^31 − 1`, so the sum of cut edge weights across vertices on a rank can exceed `u32::MAX` even though each vertex's cut weight fits `u32`. Accumulating owned-row cut weights per cube in `(lo, hi)` `u32` carry arithmetic (a fixed-order tree in shared memory, no `u64` and no 64-bit atomics, correct for plane size 1), summing per-cube pairs in `u64` on the host (and over `comm` in M22) and dividing by 2 is exact on every backend. Owned part weights fit `u32` (total scaled vertex weight `<= 2^31 − 1`) and accumulate per cube in shared-memory `u32` atomics (`<= 4096 × 4 = 16 KiB`), summed across cubes (and `comm` in M22) in `u64`.
- **M19 gate finding G10 (`docs/reviews/M19.md:98`; `docs/design.md:3272, 3367`):** Section 34 permits more than `2^31 − 1` global row entries across ranks (capping only per-rank entries and per-vertex weighted degrees at `2^31 − 1`) and passes the coarsest graph to `Multilevel::partition_graph`, whose `Graph::validate` (`tetraloma-partition/src/host_graph.rs:124–133`) caps `adjncy.len()` and total directed edge weight at `2^31 − 1`. On a coarsest graph read to the host (M21/M22), if the sum of directed `adjwgt` entries exceeds `2^31 − 1`, scaling `adjwgt` with section 33's GCD / rounding-up power-of-two scaling brings the total within `2^31 − 1` while preserving every weight `>= 1` and reverse-edge equality (and is a no-op whenever the total already fits). If coarsening stalls on a distributed level with more than `2^24` vertices *or* more than `2^31 − 1` global row entries, the partitioner fails with `PartitionerFailed { name: "device-multilevel", code: -6 }`.

### 4. M19 gate deferred follow-ups G1, G3, G8 and G14 (`docs/reviews/M19.md`; section 33)

At the M19 gate (`docs/reviews/M19.md:114, 117`), the maintainer confirmed and directed folding four section 33 clarifications into M20's ADR:

- **M19 G1 (section 33, "One bisection", `docs/design.md:3264–3266`):** Record the six confirmed algorithm choices frozen by M19's A6 fixture (`tetraloma-partition/src/multilevel/{coarsen,bisect,refine}.rs`):
  1. neighbours exceeding the pair-weight cap `⌈3 · W_s / 128⌉` are filtered out before choosing the heaviest edge;
  2. coarse vertices are numbered in seeded visit order;
  3. a stalled coarsening level (removing fewer than 10% of vertices) is discarded without contracting;
  4. initial bisection tries every vertex `0..n` without an RNG draw when `n <= 8`, and selects 8 distinct start vertices by Floyd sampling otherwise;
  5. an unbalanced FM move is admissible iff it strictly decreases *total* excess `max(0, w_0 − B_0) + max(0, w_1 − B_1)`;
  6. FM states are ordered lexicographically by `(excess, cut)` with strict improvement resetting the 100-move counter.
- **M19 G3 (section 33, "Weights", `docs/design.md:3268`):** Document explicitly that `Multilevel::partition_graph` uses `Graph`'s `u32` vertex weights as given (no GCD division), whereas `Partitioner::partition` (through `gather_graph`) divides `DistGraph`'s `i64` vertex weights by their GCD and, if needed, by a rounding-up power of two.
- **M19 G8 (section 33, Listing G1, `docs/design.md:3243`):** Update the comment above `gather_graph` to note `tetraloma-graph`, `tetraloma-bench` and M23's Scotch reference.
- **M19 G14 (section 33, "Weights", `docs/design.md:3268`):** Note that ceiling rounding in power-of-two weight scaling adds less than 1 scaled unit per vertex (`Σδ < n` on a scaled total `≳ 2^30`), adding up to about `n / 2^30` (under 1% at `10^7` vertices) on top of the 3% balance target.

### The maintainer's answers so far

Said to the agent in a session on 2026-12-09, on M20 planning questions Q1–Q4:

- Q1 (`DeviceGraph::from_dist` & M19 G9): `"(Recommended) Omit DeviceGraph::from_dist in M20 (add it in M22 with distributed coarsening and M19 G9's hidden hook); re-export GraphError at tetraloma's root in M20 and specify G9's hook in M20's ADR"`
- Q2 (Section 34 coarsening rules frozen by A10): `"(Recommended) Adopt all 4 rules (32-bit lowbias32 hash h over (u_min, u_max, seed, level, round) with no u64 in kernels; two-hop on 4*unmatched > n pairing even-offset (2k, 2k+1) within each maximal heaviest-neighbour run; discard stalled levels when n_coarse > n_c and 10*n_coarse > 9*n_fine; merge parallel edges in from_graph)"`
- Q3 (`DeviceGraph::quality` & M19 G10): `"(Recommended) Adopt both: quality checks lengths/1..=4096/parts<nparts with exact (lo, hi) u32 cut reduction and shared-memory u32 part weights; G10 scales coarsest adjwgt via GCD/power-of-two when total > 2^31-1 and maps stalled >2^31-1 entries to code -6"`
- Q4 (ADR-0090, A10 fixture format, and plan structure): `"(Recommended) Draft ADR-0090 (Q1–Q3 + M19 G1/G3/G8/G9/G10/G14) and the M20 draft plan PR (~7 tasks T0–T6 budgeted <= 600 lines incl. tests; SHA-256 + summary A10 fixture; OnceLock per-graph audit cache in tetraloma/tests/graph_coarsen.rs)"`

## Options

1. **Keep the design as written.** Leaves `h`, two-hop run pairing, stalled-level discard, `from_graph` parallel edges and `quality` validation under-specified before M20's A10 fixture is generated; leaves `DeviceGraph::from_dist` ambiguously placed between M20 and M22; and leaves M19 gate findings G1, G3, G8, G9, G10 and G14 unrecorded in `docs/design.md`.
2. **Adopt all four resolutions and M19 gate follow-ups (recommended, matching Q1–Q4 above).** Fixes every open rule in section 34 before M20 begins, keeps M20 strictly single-device (deferring `DeviceGraph::from_dist` and `validate_and_scale_dist` to M22), closes G10 cleanly, and syncs section 33 with M19's merged implementation.
3. **Implement `DeviceGraph::from_dist` and `validate_and_scale_dist` in M20.** Pulls distributed graph construction into M20 even though M20's `Out of scope` defers distributed graphs to M22 and M22 A1 is the test that exercises `from_dist` on 1–4 ranks.

## Recommendation

Option 2. It keeps M20 cleanly scoped to single-device `DeviceGraph`, `quality` and coarsening, pins every detail that affects the cross-backend A10 fixture using pure 32-bit integer kernel arithmetic, and resolves every M19 gate finding tracked for M20's ADR in one place.

## Changes if accepted

No edits to `docs/roadmap.md`, `AGENTS.md`, or any protected path of section 23. Each edit to `docs/design.md` carries `(ADR-0090)`.

- **Design sections:**
  - **Section 18 (`docs/design.md`, crate table row `tetraloma-graph`):** note the self dev-dependency `tetraloma-graph (feature testing)` alongside `proptest` and `tetraloma-testing-base`, so `cargo test -p tetraloma-graph` enables `tetraloma_graph::testing` without pulling in `tetraloma-testing` (dependency rule 9).
  - **Section 22 (`docs/design.md`, allowed host↔device copies):** add `tetraloma-graph`'s scalar count reads during coarsening (`matched`, `unmatched`, `n_coarse`, `m_kept`, `max_wdeg`) and `quality`'s `max_part` range-check read to the `tetraloma-graph` clause.
  - **Section 33 (`docs/design.md`, Listing G1 and Behaviour and invariants):**
    - update Listing G1's hidden-hook comment to note `tetraloma-graph`, `tetraloma-bench` and M23's Scotch reference (M19 G8);
    - add Listing G1's hidden distributed validation/scaling hook `#[doc(hidden)] pub fn validate_and_scale_dist(comm: &dyn CommDyn, g: &DistGraph, name: &'static str) -> Result<(Vec<u32>, u32)>` (implemented in M22 with `DeviceGraph::from_dist`, M19 G9);
    - clarify the six confirmed M19 algorithm choices under *Coarsening*, *The initial bisection* and *Refinement* (M19 G1);
    - clarify under *Weights* that `Multilevel::partition_graph` uses `Graph` vertex weights as given while `Partitioner::partition` applies GCD / power-of-two scaling (M19 G3), and note the `~n / 2^30` ceiling-rounding margin (M19 G14).
  - **Section 34 (`docs/design.md`, Listing G2 and Behaviour and invariants):**
    - note on Listing G2 that M20 delivers `GraphError`, `Result`, `Quality`, `DeviceGraph::{from_graph, index_map, quality}`, single-device coarsening and `tetraloma_graph::testing`'s M20 hooks (`HostGraph`, `CoarseLevel`, `to_host_graph`, `pair_weight_cap`, `coarsen_level`, `coarsen_hierarchy`; with `GraphError` re-exported at `tetraloma`'s root in M20), M21 adds `DeviceMultilevel` and refinement hooks, and M22 adds `DeviceGraph::from_dist` and distributed levels (Q1);
    - document under *Layout* that `DeviceGraph::from_graph` validates `g` via `Graph::validate` and merges parallel edges by summing weights, preserving row order on simple graphs (Q2d);
    - pin under *Matching* the pure 32-bit `lowbias32` mixing function `h(u_min, u_max, seed, level, round)` (`s ← lowbias32(u_min ^ 0x9e37_79b9)`, then `s ← lowbias32(s ^ x)` for `x = u_max, seed, level, round`, `h = s`) with no `u64` in kernels (Q2a);
    - pin under *Two-hop matching* the integer trigger `4 * unmatched_global > n_global`, search over all incident edges (matched or unmatched; isolated vertices carry sentinel `u32::MAX` so the sort uses the `unmatched` count already read), and run-local even-offset `(2k, 2k + 1)` pairing within each maximal run of equal `best_nbr_gid != u32::MAX` subject to `W_c` (Q2b);
    - pin under *Scheme* the exact loop bound (`n_cur > n_c` and at most 47 coarsening steps / 48 levels `0..=47`, so `coarsen_hierarchy`'s returned `Vec` holds at most 47 coarse levels) and stalled-level rule (keep if `n_coarse <= n_c`; discard without contracting if `n_coarse > n_c` and `10 * n_coarse > 9 * n_fine`) (Q2c);
    - document under *Gathered levels* and *Limits* the `DeviceGraph::quality` validation (`parts.len() == num_local`, `1 <= nparts <= 4096`, `parts[v] < nparts` → `IndexOutOfRange`), `(lo, hi)` `u32` carry cut reduction and shared-memory `u32` part-weight accumulation (Q3a), and the coarsest-graph edge-weight scaling (GCD / rounding-up power of two when directed edge-weight sum exceeds `2^31 − 1`, preserving `>= 1`) plus `code: −6` when a stalled distributed level exceeds `2^24` vertices or `2^31 − 1` global row entries (Q3b / M19 G10).
- **ADR index:** add ADR-0090's row to `docs/adr/README.md`.
- **Interfaces and tests:** `tetraloma-graph` (M20 T0–T6) implements `GraphError`, `Result`, `Quality`, `DeviceGraph::{from_graph, index_map, quality}`, single-device coarsening and `tetraloma_graph::testing`'s coarsening hooks; `tetraloma_partition::validate_and_scale_dist` and `DeviceGraph::from_dist` are implemented in M22; coarsest-graph `adjwgt` scaling and `code: −6` entry-cap checks land with `DeviceMultilevel` in M21/M22.
- **Plans and tasks affected:** `docs/plans/M20.md` (depends on ADR-0090 merging before T0 starts); future plans for M21 and M22 inherit G9 and G10.
- **New tasks:** none beyond `docs/plans/M20.md`.

## Decision

> accept adr 90

2026-12-09, said to the agent in a session. Accepted Option 2 (matching session answers Q1–Q4).
