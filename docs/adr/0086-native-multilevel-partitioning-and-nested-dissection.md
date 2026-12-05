# ADR-0086: Native multilevel graph partitioning and nested dissection

Status: Accepted
Date: 2026-12-05
Decision issue: #232
Raised by: the maintainer, in a design discussion about replacing the C partitioning libraries by a native partitioner (no task)

## Context

tetraloma partitions meshes through `Partitioner` (section 12). Since M18 the crates below the mesh can be used without a mesh, so a partitioner can be written on them. The design as it stands does not provide one:

1. **Every partitioner that reads the edges is a C library.** Section 12 lists `Block`, which "ignores the edges" (`tetraloma-partition/src/lib.rs`), and METIS, Scotch, PT-Scotch and ParMETIS behind features. A build without those features partitions by input order only.
2. **The distributed partitioners depend on particular system builds.** PT-Scotch is verified for 7.0.4 and 7.0.14 only, 7.0.18 is not deterministic (ADR-0034), and builds with `SCOTCH_PTHREAD_MPI` are unsupported. ParMETIS has licence terms to check and excludes the vendored METIS (ADR-0033). Section 19 counts "the external partitioner and MPI bindings" among the largest risks.
3. **Rank-0 partitioners stop at about 10^7 cells** (section 12), and `gather_to_root` returns `MessageTooLarge` above `i32::MAX` vertices or edges (`tetraloma-partition/src/rank0.rs`). Without PT-Scotch or ParMETIS there is no partitioner for larger meshes.
4. **Partitioning does not use the devices.** Stage 3 of the creation pipeline (section 11) runs on the host, although every rank holds a device, and sections 7 and 11 already provide what a multilevel partitioner needs there: radix sort, scans, run-length encoding, gather, segmented reduce, `IndexMap` and `Scatterer`.
5. **The planned linear algebra library needs fill-reducing orderings.** ADR-0074 names it and a native partitioner as the two consumers of the foundation crates. Nested dissection shares its coarsening and its bisection with partitioning, and the design has no source for it.
6. **No Rust crate fills the gap.** Section 2 states "coupe is not used" (change-log entry MAJ-18), and the maintainer excludes the METIS crates for the linear algebra library (below).

### What the literature offers

- **Multilevel partitioning on one GPU.** Jet ([Gilbert, Madduri, Boman and Rajamanickam, SIAM J. Sci. Comput. 2024](https://arxiv.org/abs/2304.13194)) coarsens on the GPU by heavy-edge and two-hop matching (triggering two-hop matching when more than 25% of vertices remain unmatched), partitions the coarsest graph with METIS on the CPU, and refines with a synchronous, unconstrained label propagation (candidate filter constant `c = 3/4` on coarser levels and `c = 1/4` on the finest level; stopping after 12 consecutive passes without an improvement below `0.999` times the previous best) followed by rebalancing. It reports cuts more than 6% smaller than Metis, Mt-Metis and KaMinPar in all but one configuration, and within 0.5% of Mt-KaHyPar-D. Jet is not deterministic: tie-breaks and bucket insertions race, and it uses racing atomics. It hands initial partitioning on the GPU to future work.
- **Deterministic Jet.** [Krause, Gottesbüren and Maas (ACDA 2025)](https://arxiv.org/abs/2504.12013) make Jet's refinement and rebalancing deterministic in Mt-KaHyPar. Quality matches or exceeds the non-deterministic default, at about 15% more time. [Krause's thesis (KIT, 2024)](https://publikationen.bibliothek.kit.edu/1000186721/169233869) describes the rebalancer: it sorts the moves of each overweight part by priority and takes the shortest sufficient prefix by prefix sums.
- **Jet in distributed memory.** [Sanders and Seemaier (2024)](https://arxiv.org/abs/2406.03169) port Jet's refinement to dKaMinPar: interface vertices send their gains to ghost copies before moves are confirmed. Against dKaMinPar's label propagation it gives cuts at least 10% smaller on half of the instances, and it scales to 8192 cores. [Gilbert, Boman and Madduri (November 2026)](https://arxiv.org/abs/2611.24264) report a multi-GPU Jet with CUDA-aware MPI in a bulk-synchronous structure, with quality comparable to Jet and weak scaling to 256 GPUs.
- **Nested dissection needs its own refinement.** [LaSalle and Karypis (Euro-Par 2015)](https://dlasalle.github.io/publications/mtmetis2015nd.pdf) give vertex separators a parallel refinement of their own, a greedy and a segmented FM method combined, because neither suffices alone. Their orderings have 1.0% more fill than serial METIS and 3.7% less than ParMETIS and PT-Scotch.
- **The host algorithms are classical.** Heavy-edge matching, greedy graph growing and Fiduccia–Mattheyses refinement are those of Karypis and Kumar, "A fast and high quality multilevel scheme for partitioning irregular graphs", SIAM J. Sci. Comput. 20(1), 1998.

### Direction from the maintainer in the design discussion (to confirm)

Said to an assistant in a design discussion outside the repository, between 22 November and 5 December 2026:

| Topic | Words |
| --- | --- |
| A native partitioner | "Metis for partitioning is also used in tetraloma [...]. I was planning to substitute this by a native newly developed CubeCL library with MPI support." |
| The planned linear algebra library | "Metis, feral and faer should not be used in the project." |
| One repository | "Let's work with the monorepo approach then." |
| Order of work | "M18 is fully implemented. I would like to go on with the partitioner." |

They are read as: tetraloma gets its own partitioner in this workspace, in crates named `tetraloma-*`, on CubeCL and MPI; the linear algebra library will take its orderings from it and from no C library.

## Options

1. **Keep the design as written.** No work. A build without C libraries partitions with `Block`; meshes above about 10^7 cells need PT-Scotch or ParMETIS; the linear algebra library has no ordering.
2. **Bind another library.** dKaMinPar and Jet are C++ (Jet on Kokkos). This adds a C++ toolchain and a second GPU programming model beside CubeCL, keeps findings 1 and 2, and contradicts the direction above. Jet's results are not reproducible run to run, against the determinism rule of sections 7 and 16.
3. **Use a Rust crate.** Excluded by section 2 (`coupe`) and by the direction above (the METIS crates). The crates found run on the host only.
4. **Native partitioners in two layers.** A multilevel recursive bisection and a nested dissection on the host, and a multilevel k-way partitioner with Jet-style refinement on the devices, distributed over ranks. This is the design text of parts A to C. Its cost is five milestones, M19–M23, and one more published crate.
5. **A native partitioner on the host only.** Sections 33 and 35 without section 34. Two milestones instead of five. It removes finding 1 and gives the orderings, but keeps findings 3 and 4, and it is not the CubeCL and MPI library the direction asks for.
6. **A repository of its own.** Against the direction above; `cubecl` and `cubecl-runtime` are pinned in one place (section 23, row 4).

Considered and not proposed:

- **Spectral partitioning on GPUs.** Jet's authors report cuts up to 50 times worse than Metis and ParMetis for the GPU spectral partitioner Sphynx on irregular graphs.
- **Geometric partitioning** (coordinate bisection, space-filling curves). `Partitioner` takes a graph only (section 12), and matrices have no coordinates.

### Points to settle under option 4

- **P1. Crates.**
  - a. The host algorithms (sections 33 and 35) go into tetraloma-partition, which stays host-only. The device algorithms (section 34) go into a new published crate, tetraloma-graph, with its own `GraphError`. Thirteen published crates. `GraphError` and `GridError` differ by one syllable.
  - b. One new crate for all of it. tetraloma-partition could then not offer `Multilevel` without a dependency cycle, and the host ordering would pull `cubecl` into the linear algebra library's host analysis.
  - c. As a, with the crate named tetraloma-multilevel and the error `MultilevelError`. No resemblance to `GridError`; the name says less about what the crate holds.
- **P2. Kernel families of the new crate.**
  - a. Every kernel plans as `KernelKind::Scalar`. Section 8 already says that vectors "do not help indirect gathers and scatters", which is what graph kernels are. `KernelKind` and `vector-policy.toml` stay as they are.
  - b. New `KernelKind` variants, optional in `vector-policy.toml` with the defaults ADR-0085 gave the function kinds. Benchmarks could then give them CPU block sizes. It changes a closed enum in tetraloma-device for no measured gain.
  - c. Open `KernelKind` to other crates. A design of its own (ADR-0074, P4).
- **P3. Determinism.**
  - a. The algorithms use integer arithmetic only, with one writer per output element and no racing atomics (at most commutative `u32` addition atomics, as in `tetraloma-device`'s `histogram` and `radix_sort`). For a fixed number of ranks the partition is then the same on every backend, vector size and CPU thread count, which fixtures can test. The cost is sort-based rebalancing instead of Jet's racing buckets.
  - b. Only the rule of sections 7 and 16: bitwise identical on the same device and rank count.
- **P4. Nested dissection.**
  - a. In this ADR: section 35 and M23, on the host, in tetraloma-partition. M23 needs only M19, so it can run beside M20–M22.
  - b. In a later ADR, with the linear algebra design. Its interface is then drawn with its consumer in view; the ordering arrives later.
- **P5. Levels distributed over ranks.**
  - a. In this ADR: M22.
  - b. In a later ADR, after M21's records. Until then `DeviceMultilevel` is a rank-0 partitioner on a device.
- **P6. Defaults and the external partitioners.**
  - a. Unchanged. Fixed decision 9 and the default choice of section 12 stay. The native partitioners are used when passed to the builder or reader. The C libraries stay as optional features and as the quality references of the tests. Section 24 records the question.
  - b. `Multilevel` replaces the vendored METIS as the CI default for partition-quality tests once M19 is closed. This changes fixed decision 9 before any record exists.
  - c. The native partitioners become the defaults in this ADR.
- **P7. Quality bars of the acceptance criteria.**
  - a. The bars M7 set for METIS (ADR-0029): edge cut at most 1.25 times Scotch's, weighted imbalance at most 5% for a 3% target. The same factor for fill against Scotch's ordering.
  - b. The bar M7 set for PT-Scotch: 1.10. Closer to what Jet reports, with no measurement of this code behind it.
- **P8. Device-layer errors through `Partitioner::partition`.**
  - a. `DeviceMultilevel` maps them to `PartitionerFailed { name: "device-multilevel", code }` with tetraloma's negative codes, continuing those of ADR-0029: −4 an allocation above the device's limit, −5 an error of the compute server, −6 coarsening stalled. Its own method `partition_on` returns the full `GraphError`. `PartitionError` and `GridError` keep their variants.
  - b. New `PartitionError` variants `AllocationTooLarge` and `Server(String)`, with their `GridError` mappings. The error is lossless through the trait; two enums and every conversion between the foundation errors change (section 22).

## Recommendation

Option 4, with P1a, P2a, P3a, P4a, P5a, P6a, P7a and P8a.

- **Option 4 over option 5:** the host layer alone leaves the 10^7-cell limit in place. The host layer is still built first and is useful by itself: M19 gives a partitioner without a C library, and M23 the ordering.
- **P1a:** tetraloma-partition stays free of CubeCL (dependency rule 9), so the host ordering needs no device, and `Multilevel` sits beside `Block`.
- **P2a:** no change to a protected path, and section 8 already classes these kernels.
- **P3a:** reproducible partitions are a requirement of section 12, and a backend-independent result lets one fixture test every target.
- **P4a:** the bisection of M19 is what the ordering starts from, so M23 is cheap once M19 exists, and the linear algebra work can begin against a tested ordering.
- **P5a:** distribution is the reason for the device layer. The single-device milestones come first, so M22 is planned with their records in hand.
- **P6a:** no default changes before a quality record exists.
- **P7a:** the bars have a precedent here. `docs/perf/partition.md` records the actual ratios for the later decision on defaults.
- **P8a:** it follows the convention already in `PartitionerFailed` and changes no enum.

## Changes if accepted

For option 4 with the recommended points. Each design edit carries the marker `(ADR-0086)`.

Verified against `docs/design.md`, `docs/roadmap.md`, `docs/plans/M14.md` and the code on `main` on 2026-12-05:

- `ADR-0086`, design sections `33`–`35`, roadmap milestones `M19`–`M23` and thirteen published library crates are the next free ids.
- `scotch-sys 0.2.1` runs bindgen on `<scotch.h>` and exposes `SCOTCH_graphOrder` (and `SCOTCH_graphOrderInit`/`Compute`/`Exit`). Because section 22 restricts FFI calls to `tetraloma-comm`, `tetraloma-device` and `tetraloma-partition` and dependency rule 9 prevents `tetraloma-partition` from dev-depending on `tetraloma-testing` (where M7's two graphs live), `tetraloma-partition` exposes a hidden safe wrapper `scotch_order` (behind feature `scotch`, dependency rule 7) for M23's tests in `tetraloma` and benchmarks in `tetraloma-bench`.
- `tetraloma-partition/src/graph.rs` (`check_totals`) currently caps the unscaled vertex-weight sum and global `adjncy` count at `max`, so `Multilevel` and `DeviceGraph::from_dist` validate non-negative `i64` vertex weights before GCD / power-of-two scaling (and `DeviceGraph::from_dist` caps per-rank, not global, row entries at `2^31 − 1`).
- `docs/plans/M14.md` touches neither `tetraloma-partition` nor section 12; the only open issue (`#228`, M14 gate follow-up in `tetraloma-function`) is unaffected.

Summary:

- **Design sections:**
    - new sections 33 (Multilevel partitioning on the host), 34 (Multilevel partitioning on devices) and 35 (Nested dissection orderings);
    - edits to sections 2, 7, 8, 11, 12, 14, 16, 18, 19, 22, 24 and 25.

  The design text is in parts A and B below, the roadmap text in part C. Headings in parts A and C are shown two levels deeper than they will appear in `docs/design.md` and `docs/roadmap.md`; applying the ADR promotes them (`####` to `##`, `#####` to `###`).
- **Interfaces and tests:**
    - **New crate:** `tetraloma-graph` (Listing G2): `DeviceGraph`, `Quality`, `DeviceMultilevel`, `GraphError` (with `From<ServerError>`, `From<CommError>`, `From<DeviceError>`, `From<ParallelError>` and `From<PartitionError>`) and its `Result`; the hidden `tetraloma_graph::testing` behind the feature `testing`.
    - **tetraloma-partition:** `Graph`, `Multilevel` (Listing G1), `NestedDissection` and `Dissection` (Listing G3); the hidden hooks `gather_graph`, `scatter_parts` and (behind `scotch`) `scotch_order` (dependency rule 7); the codes −4, −5 and −6 in the documentation of `PartitionerFailed` (and `GridError::PartitionerFailed` in `tetraloma-topology`). No variant is added to `PartitionError`.
    - **tetraloma:** re-exports `Multilevel`, `DeviceMultilevel` and `GraphError` at its root, not in the prelude.
    - **tetraloma-testing, tetraloma-mpi-tests and tetraloma-bench:** `tetraloma-testing` enables `tetraloma-graph/testing`; `tetraloma-mpi-tests` adds `tetraloma-graph` (feature `testing`) for M22's distributed-level MPI tests; `tetraloma-bench` adds `tetraloma-graph`, `tetraloma-partition` and optional `metis`/`scotch`/`ptscotch` features for the partition and ordering benchmarks behind `docs/perf/partition.md` and `docs/perf/ordering.md`.
    - **Tests:** `scripts/check-workspace-deps.sh` checks rule 9 for `tetraloma-graph`; `scripts/check-foundation-names.sh` covers it; `scripts/check-user-docs.sh` audits thirteen published crates. The quality and ordering comparison tests take Scotch as reference (using `tetraloma-partition`'s hidden `scotch_order` wrapper for M23) and run in the `ptscotch` job.
- **Process documents and scripts:**
    - `AGENTS.md`: rule 11 ("twelve published library crates" becomes thirteen; the review checks rule 9 for `tetraloma-graph`); Lessons (add `tetraloma-graph` to the foundation crate list for `tetraloma-testing-base/metal`).
    - `docs/README.md` and `docs/dev-environment.md`: "twelve library crates" becomes thirteen; `ptscotch.yml` trigger paths and local partitioner test commands.
    - `scripts/check-workspace-deps.sh`, `scripts/check-foundation-names.sh`, `scripts/doc_audit.py`, `scripts/check-user-docs.sh`, `scripts/build-site.sh`: their crate lists.
    - `.github/workflows/ci.yml` (`cpu` default-list guards for `tetraloma-graph`, `docs` crate list) and `.github/workflows/ptscotch.yml` (`tetraloma-graph/**` path filter and quality/ordering test steps).
    - `docs/user/`: the tutorial on distributed meshes and partitioners (`tutorials/distributed.md`), the features chapter (`features.md`), the crate list (`introduction.md`) and the glossary (`glossary.md`: edge cut, imbalance, nested dissection, separator tree).
    - `docs/adr/README.md`: the row of this ADR.
- **Plans and tasks affected:** none. `docs/plans/M14.md` touches neither `tetraloma-partition` nor section 12, `#228` is unrelated, and M15–M17 are not planned yet.
- **New tasks:** milestones M19–M23 in `docs/roadmap.md` (part C). Their plans and issues follow the `plan-milestone` skill.

### A. New design sections

#### 33. Multilevel partitioning on the host

##### Purpose

A graph partitioner in Rust that needs no library: multilevel recursive bisection on one process. It serves three callers: `Multilevel`, the built-in partitioner that reads the edges; the device partitioner of section 34, which gives it the coarsest graph; and the nested dissection of section 35, which starts from its bisection (ADR-0086).

##### Interface

**Listing G1 — host graphs and the host partitioner (tetraloma-partition)**

```rust
// tetraloma-partition: host only, no CubeCL (dependency rule 9).

/// A graph on one process in CSR form: symmetric and without self-loops.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    /// Row offsets: n + 1 entries, starting at 0.
    pub xadj: Vec<u32>,
    /// Neighbours, as vertex indices below n.
    pub adjncy: Vec<u32>,
    /// Vertex weights; None for unit weights.
    pub vwgt: Option<Vec<u32>>,
    /// Edge weights, at least 1 and equal in both directions of an edge; None for unit weights.
    pub adjwgt: Option<Vec<u32>>,
}
impl Graph {
    pub fn num_vertices(&self) -> usize;
    /// The checks of section 12 on one process: lengths, ranges, self-loops, symmetry and totals.
    pub fn validate(&self) -> Result<()>;
    /// Total weight of the edges whose ends lie in different parts, each edge counted once.
    pub fn edge_cut(&self, parts: &[u32]) -> Result<u64>;
    /// The weight of each of `nparts` parts.
    pub fn part_weights(&self, parts: &[u32], nparts: usize) -> Result<Vec<u64>>;
}

/// Multilevel recursive bisection. On several ranks the graph is gathered on rank 0, as for
/// Metis and Scotch.
#[derive(Clone, Copy, Debug, Default)]
pub struct Multilevel { /* seed */ }
impl Multilevel {
    pub fn seed(self, seed: u32) -> Self;                                  // default 0
    /// The part, in 0..nparts, of every vertex of a graph on this process. Not collective.
    pub fn partition_graph(&self, g: &Graph, nparts: usize) -> Result<Vec<u32>>;
}
impl Partitioner for Multilevel { /* name(): "multilevel" */ }

// Hidden hooks for tetraloma-graph and M23's Scotch reference (dependency rule 7).
/// Section 12's checks under `name`, then the graph gathered on rank 0 with scaled weights:
/// Some on rank 0, None elsewhere. Collective; the result is agreed.
#[doc(hidden)]
pub fn gather_graph(comm: &dyn CommDyn, g: &DistGraph, nparts: usize, name: &'static str)
    -> Result<Option<Graph>>;
/// Rank 0's parts, one per global vertex, sent to the owning ranks. Collective.
#[doc(hidden)]
pub fn scatter_parts(comm: &dyn CommDyn, vtxdist: &[i64], parts: Option<Result<Vec<u32>>>)
    -> Result<Vec<i32>>;
/// Scotch's default ordering (`SCOTCH_graphOrder`, deterministic context under `seed`),
/// for M23's tests and benchmarks (keeps FFI in tetraloma-partition, section 22).
#[cfg(feature = "scotch")]
#[doc(hidden)]
pub fn scotch_order(g: &Graph, seed: u32) -> Result<Vec<u32>>;
```

##### Behaviour and invariants

- **Recursive bisection.** A vertex set that must hold k parts is split in two, with target weights in the ratio ⌈k/2⌉ : ⌊k/2⌋, and each side is split again in its induced subgraph until it holds one part.
- **One bisection** is multilevel.
    - *Coarsening* is heavy-edge matching. Vertices are visited in a seeded pseudo-random order. An unmatched vertex is matched with the unmatched neighbour on its heaviest edge, ties to the lowest index, provided their weights sum to at most ⌈3 · W_s / 128⌉, with W_s the weight of the subgraph. A matched pair becomes one vertex; parallel edges merge and their weights add. Coarsening stops at 64 or fewer vertices, or when a level removes fewer than 10% of the vertices.
    - *The initial bisection* is greedy graph growing, tried from 8 seeded start vertices. A region grows from its start vertex by the frontier vertex that reduces the cut most, ties to the lowest index, until it reaches its target weight. When the frontier is empty it continues from the unassigned vertex of lowest index, so disconnected graphs are handled. Each trial is refined as below, and the trial with the smallest cut within the bounds is kept.
    - *Refinement* on every level is boundary Fiduccia–Mattheyses with at most 8 passes. In a pass every vertex moves at most once, highest gain first, ties to the lowest index. A move is admissible if both sides are within their bounds afterwards, or if it reduces the excess of a side above its bound. A pass ends after 100 consecutive moves without a new best state, and returns to the best state: the smallest cut within the bounds, or else the smallest excess.
- **Balance.** The target is 3%, as for the partitioners of section 12. With d = ⌈log2 nparts⌉, a side with target weight t is bounded by ⌈t · (100 d + 3) / (100 d)⌉. All balance arithmetic is in integers.
- **Weights.** `DistGraph` weights are `i64`, and the algorithms use `u32`. Validation checks that `DistGraph` vertex weights are non-negative `i64` (their unscaled sum may exceed 2^31 − 1). The weights are divided by their greatest common divisor; if their total then exceeds 2^31 − 1, they are divided by the smallest power of two that brings it below, rounding up. Balance is exact up to that rounding. `DistGraph` has no edge weights, so input edges weigh 1.
- **Rank-0 path.** `Multilevel` runs section 12's checks (with the weight scaling above), gathers the graph on rank 0, partitions it there and scatters the parts, as `Metis` does. The limits of section 12's rank-0 partitioners apply.
- **Determinism.** The algorithm is sequential and uses integers and one generator (SplitMix64, seeded with the seed) only. The same graph, part count and seed give the same partition on every platform. It holds no process-wide state and takes no mutex.
- **Part counts.** 1 ≤ `nparts` ≤ `i32::MAX`, as for `Block` (`nparts` = 0 returns `LengthMismatch { expected: 1, found: 0 }`). One part gives zeros. Parts may stay empty when `nparts` exceeds the number of vertices.
- **Limits.** At most 2^31 − 1 vertices and 2^31 − 1 `adjncy` entries; the scaled vertex-weight total and the edge-weight total over all `adjncy` entries are each at most 2^31 − 1. Otherwise `TooLarge`.
- **Errors.** `LengthMismatch` (including empty `xadj`, non-zero `xadj[0]`, decreasing `xadj`, `xadj[n] != adjncy.len()`, wrong `vwgt`/`adjwgt` length, or `nparts == 0`), `IndexOutOfRange` and `TooLarge` (including `adjwgt` entries equal to 0) as in section 12; `PartitionerFailed { name, code }` with −2 for a self-loop and −3 for an edge without a matching reverse edge (or unequal reverse edge weight), using `name: "graph"` in `Graph::validate` and `name: "multilevel"` in `Multilevel`; on several ranks the errors of the gather, agreed over the ranks.

##### Out of scope

- Direct k-way refinement on the host.
- Host threads.
- Edge weights in `DistGraph`, multi-constraint weights, fixed vertices.
- Repartitioning with a migration cost.

#### 34. Multilevel partitioning on devices

##### Purpose

k-way graph partitioning on the compute devices of the ranks. The graph is coarsened and refined in kernels, on one device or distributed over the ranks with the halo exchange of section 11. Only the coarsest graph goes to the host, to section 33. It partitions meshes that exceed rank 0's memory, and graphs that already live on a device (ADR-0086).

##### Interface

**Listing G2 — device graphs and the device partitioner (tetraloma-graph)**

```rust
// tetraloma-graph: depends on tetraloma-partition, tetraloma-parallel, tetraloma-device and
// cubecl; on no mesh crate (dependency rule 9).

/// Errors of tetraloma-graph: the eight variants of ParallelError (section 11),
/// PartitionerFailed { name, code } and NeedsMpiCommunicator(&'static str), with
/// From<ServerError>, From<CommError>, From<DeviceError>, From<ParallelError> and
/// From<PartitionError>. tetraloma re-exports it.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum GraphError { /* ... */ }
pub type Result<T, E = GraphError> = core::result::Result<T, E>;

/// One rank's rows of a graph on a device. Local vertices are the owned vertices, then the
/// ghosts: the neighbours that other ranks own.
pub struct DeviceGraph { /* client, communicator, IndexMap, offsets, (neighbour, weight) pairs,
                            vertex weights, global ids */ }
impl DeviceGraph {
    /// A graph on one process. Not collective.
    pub fn from_graph(client: &Client, g: &Graph) -> Result<DeviceGraph>;
    /// This rank's rows of a distributed graph. Collective: section 12's checks, the weight
    /// scaling of section 33, the IndexMap of the vertices, then the upload.
    pub fn from_dist(client: &Client, comm: &dyn CommDyn, g: &DistGraph) -> Result<DeviceGraph>;
    pub fn index_map(&self) -> &IndexMap;
    /// Edge cut and part weights of `parts` (one part per local vertex), summed over the
    /// ranks. Collective.
    pub fn quality(&self, parts: &DeviceBuffer<u32>, nparts: usize) -> Result<Quality>;
}

/// Edge cut, each edge counted once, and the weight of every part, in scaled weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quality { pub edge_cut: u64, pub part_weights: Vec<u64> }

/// Multilevel k-way partitioner on the devices of the ranks.
#[derive(Clone, Debug)]
pub struct DeviceMultilevel { /* client, seed */ }
impl DeviceMultilevel {
    pub fn new(client: &Client) -> DeviceMultilevel;
    pub fn seed(self, seed: u32) -> Self;                                  // default 0
    /// As Partitioner::partition, with the errors of this crate. Collective.
    pub fn partition_on(&self, comm: &dyn CommDyn, g: &DistGraph, nparts: usize)
        -> Result<Vec<i32>>;
    /// The part of every local vertex of a graph on the device. Collective over the graph's
    /// communicator.
    pub fn partition_device(&self, g: &DeviceGraph, nparts: usize) -> Result<DeviceBuffer<u32>>;
}
impl Partitioner for DeviceMultilevel { /* name(): "device-multilevel" */ }

// Hidden test hooks (feature `testing`; dependency rule 7): tetraloma_graph::testing with one
// coarsening level (the coarse graph and the fine-to-coarse map), one LP pass, one rebalancing
// pass, the refinement of one level, and an override of the gather threshold.
```

##### Behaviour and invariants

- **Layout.** Local vertices are `u32`, owned first, then ghosts, as in the graph's `IndexMap`. Global ids fit one `u32`, because a graph has at most 2^31 − 1 vertices. Vertex and edge weights are `u32`, scaled as in section 33, identically on every rank. Each row stores `(neighbour, weight)` pairs interleaved in one buffer.
- **Kernels.** Every kernel plans as `KernelKind::Scalar` and takes its launch shape from `LaunchPlan` (section 8). Kernels use integers only, one writer per output element, and no racing atomics (at most commutative `u32` addition atomics, as in `tetraloma-device`'s `histogram` and `radix_sort`). They bind at most six buffers (section 22). Sorting, scans, run-length encoding, gathers and segmented reductions are the primitives of section 7.
- **Scheme.** Levels are numbered from the input graph, level 0.
    1. Coarsen until a level has at most n_c = max(64 · `nparts`, 1024) vertices, or removes fewer than 10% of the vertices of the level before, or 48 levels exist.
    2. Read the coarsest graph to the host and partition it with `Multilevel::partition_graph` and the same seed.
    3. From the coarsest level back to level 0, project the partition to the finer level and refine it there.
- **Matching.** A level is matched in at most 8 rounds; the rounds end early when one forms no pair. In a round every unmatched vertex selects one unmatched neighbour, among those whose weight added to its own is at most W_c = ⌈3 · W / (2 · n_c)⌉, with W the total vertex weight. It selects the edge with the largest key `(edge weight, h, smaller global id, larger global id)`, where `h` is a fixed 32-bit mixing function of the two global ids, the seed, the level and the round, the same on host and device. Two vertices that select each other are matched. The key is the same from both ends, so the largest remaining edge always forms a pair, and the result does not depend on how the graph is distributed.
- **Two-hop matching.** If more than 25% of a level's vertices are unmatched after the rounds, each rank sorts its unmatched owned vertices by `(global id of the neighbour on their heaviest edge, vertex global id)` — with ties among equally heavy edges broken to the lowest neighbour global id — and pairs consecutive vertices with the same such neighbour, subject to W_c. This is Jet's threshold; it keeps stars and hubs from stalling the coarsening.
- **Contraction.** A pair becomes one coarse vertex, owned by the rank that owns its endpoint of smaller global id; an unmatched vertex becomes a coarse vertex of its own rank. Each rank numbers its coarse vertices in the order of those endpoints, and an exclusive scan over the ranks gives global ids. Rows whose coarse vertex another rank owns are sent to that rank through the host; only rows of interface vertices travel. Coarse rows are sorted by `(coarse vertex, coarse neighbour)`; equal entries merge and their weights add; self-loops are dropped. Every level has its own `IndexMap` and scatterers.
- **Coarsening invariants.** The total vertex weight is conserved. The edge cut of any partition of a coarse graph equals the cut of its projection to the finer graph. Every coarse graph is symmetric, without self-loops and duplicate entries. No coarse vertex is heavier than the larger of W_c and the heaviest vertex of the finer level.
- **Gathered levels.** A level with at most 2^22 vertices in total is held on rank 0's device. The first such level is gathered there through the host, coarser levels are built there, and their refinement runs there; the parts are scattered to the ranks when refinement reaches the coarsest distributed level. A graph with at most 2^22 vertices is gathered at level 0. If coarsening stops for lack of progress on a distributed level, that level is gathered when it has at most 2^24 vertices; otherwise the partitioner fails with code −6.
- **Refinement of a level** follows Jet, made deterministic as in Krause, Gottesbüren and Maas. L_max = ⌈103 · W / (100 · nparts)⌉. A pass is an LP pass when every part weighs at most L_max, and a rebalancing pass otherwise.
    - *LP pass.* `conn(v, p)` is the weight of v's edges into part p. For every unlocked owned vertex v with a neighbour in another part, `d(v)` is the other part of largest `conn`, ties to the lower part, and `F(v) = conn(v, d(v)) − conn(v, part(v))`. v is a candidate if `F(v) ≥ 0`, or if `−F(v) < ⌊c · conn(v, part(v))⌋`, with `c = 3/4` above level 0 and `c = 1/4` on level 0. Candidates are ordered by `F`, largest first, then by global id. `F2(v)` is `F(v)` recomputed as if every candidate neighbour before v in that order had moved. The vertices with `F2(v) ≥ 0` move, all at once. A forward scatter brings `(d, F)` of ghost candidates before `F2` is computed, and the new parts afterwards. Moved vertices are locked in the next LP pass.
    - *Rebalancing pass.* A part may receive if it weighs at most ⌊W / nparts⌋. For every vertex v of a part above L_max, `t(v)` is the receiving part of largest `conn`, or the lightest receiving part when none is adjacent, ties to the lower part, and its loss is `conn(v, part(v)) − conn(v, t(v))`. The class of a loss ℓ is `32 + sign(ℓ) · ⌈log2(|ℓ| + 1)⌉`. Per overweight part, its vertices are ordered by `(class, global id)`, and the shortest prefix whose weight covers the part's excess over L_max is selected. Per receiving part, the selected vertices bound for it are taken in the same order while the part stays at most L_max. The vertices taken move at once. Global ids are contiguous per rank in rank order, so the order is the same on one rank and on several: ranks all-reduce the weight per `(part, class)` and take their share in rank order by an exclusive scan.
    - *End of a level.* The best partition seen is kept, and the projected partition counts as seen: among those within L_max the one of smallest cut, the earliest on ties; if none is within L_max, the one of smallest maximum part weight. The level ends after 12 consecutive passes without a new best whose cut is below 999/1000 of the previous best (Jet's values), after 256 passes, or at cut 0, and returns the best partition.
    - *Reads.* On a single-device or gathered level, each pass reads back only the cut and the `nparts` part weights. On a distributed level, an LP pass also runs the host-staged halo exchange (`Scatterer::forward`), and a rebalancing pass reads back the local `(part, class)` weight arrays for the rank all-reduce and exclusive scan and uploads the per-rank cutoffs.
- **Balance.** The target is 3%. Rebalancing does not guarantee it for every graph; the roadmap states what is tested.
- **Determinism.** For the same graph, distribution over ranks, part count and seed, the partition is the same on every backend, vector size and CPU thread count. A graph with at most 2^22 vertices also gets the same partition on every number of ranks and for every distribution of its rows.
- **Limits.**
    - 1 ≤ `nparts` ≤ 4096: part weights are accumulated per cube in shared memory (using commutative `u32` addition atomics), of which section 7 assumes 16 KiB. `nparts` = 0 returns `LengthMismatch { expected: 1, found: 0 }`; more than 4096 parts return `TooLarge`; `nparts` = 1 returns zeros without coarsening; an empty graph returns empty output.
    - At most 2^31 − 1 vertices in total. Per rank at most 2^31 − 1 local vertices and 2^31 − 1 row entries (the global sum of row entries across ranks may exceed 2^31 − 1). Scaled vertex-weight total (after section 33's GCD / power-of-two scaling from `i64`) and the weighted degree of every vertex on every level at most 2^31 − 1. Otherwise `TooLarge`.
    - Every array fits the device's largest allocation (section 7); otherwise `AllocationTooLarge`.
- **Errors.** `partition_on`, `partition_device`, `from_dist` and `quality` return `GraphError` and agree on it over the ranks, as section 11's collective operations do. Through `Partitioner::partition`, `AllocationTooLarge` becomes `PartitionerFailed { name: "device-multilevel", code: −4 }`, `UnsupportedPrecision` and `Server` become code −5, and the other variants map one to one. Code −6 is stalled coarsening. Codes −2 and −3 are section 12's.

##### Out of scope

- GPU-aware exchange (deferred with section 11's).
- Folding distributed levels onto fewer ranks, other than the gather on rank 0.
- Initial partitioning on the device.
- More than 4096 parts.
- Repartitioning with a migration cost, multi-constraint weights, hypergraphs.
- Vertex separators on the device.

#### 35. Nested dissection orderings

##### Purpose

Fill-reducing elimination orders of symmetric sparse matrices by nested dissection, together with the separator tree, on the host. Sparse direct solvers built on the foundation crates use the order to limit fill, and the top of the tree to split a matrix among ranks (ADR-0086).

##### Interface

**Listing G3 — nested dissection (tetraloma-partition)**

```rust
/// An elimination order with its separator tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dissection {
    /// perm[i] is the vertex eliminated at position i.
    pub perm: Vec<u32>,
    /// Tree nodes in postorder: node t holds the positions ranges[t]..ranges[t + 1] of perm.
    /// One entry more than there are nodes.
    pub ranges: Vec<u32>,
    /// The parent of every node; u32::MAX for a root.
    pub parent: Vec<u32>,
}
impl Dissection {
    /// The position of every vertex: inverse[perm[i]] = i.
    pub fn inverse(&self) -> Vec<u32>;
}

/// Nested dissection by multilevel vertex separators, with minimum degree on small subgraphs.
#[derive(Clone, Copy, Debug)]
pub struct NestedDissection { /* seed: 0, leaf_size: 120 */ }
impl Default for NestedDissection { /* ... */ }
impl NestedDissection {
    pub fn seed(self, seed: u32) -> Self;
    /// Subgraphs of at most `n` vertices are ordered by minimum degree; clamped to 1..=65536.
    pub fn leaf_size(self, n: usize) -> Self;
    /// The order of g. Vertex weights are honoured; edge weights are ignored. Not collective.
    pub fn order(&self, g: &Graph) -> Result<Dissection>;
}
```

##### Behaviour and invariants

- **Dissection.** A subgraph with more than `leaf_size` vertices is split into A, B and a separator S, with no edge between A and B. Its positions are A's, then B's, then S's, so S is eliminated last. A and B are dissected in the same way. A subgraph of at most `leaf_size` vertices is a leaf.
- **Tree.** Every leaf and every separator is one node. The nodes of A, then those of B, then S's node follow each other in `ranges`; S's node is the parent of the last node of A and of the last node of B. A separator may be empty; its node then holds no position.
- **Separator.** The subgraph is coarsened as in one bisection of section 33 and bisected there. On the coarsest level S is a minimum vertex cover, by vertex count, of the cut edges, found by bipartite matching in vertex-index order. On every finer level the projection of S is refined by vertex Fiduccia–Mattheyses: moving a vertex v of S to a side puts v's neighbours on the other side into S, with gain w(v) minus their weight. Passes, pass ends and tie-breaks are those of section 33. A move is admissible if the heavier side then weighs at most ⌈6 · w / 10⌉, with w the weight of the subgraph, or if it reduces that side. The best state is the lightest separator within the bound.
- **Leaves** are ordered by minimum degree: at each step the vertex with the fewest neighbours in the elimination graph, ties to the lowest index.
- **Invariants.** `perm` is a permutation of the vertices. `ranges` starts at 0, does not decrease and ends at n. `parent[t]` is above t for every node but the roots, and the subtree of a node holds consecutive positions. No edge joins vertices held in the subtrees of two different children of a node.
- **Fill** of an order is the number of entries of the Cholesky factor of a positive definite matrix with the graph's pattern, permuted by `perm`, the diagonal included. The tests compute it symbolically.
- **Unsymmetric matrices.** The caller passes the pattern of A + Aᵀ.
- **Determinism** as in section 33.
- **Limits and errors** as `Graph::validate` in section 33. An empty graph gives an empty order without nodes.

##### Out of scope

- Separators computed on devices, and host threads.
- Orders of graphs distributed over ranks.
- Elimination trees, column counts and supernodes, which belong to the solver.
- Approximate minimum degree as an ordering of whole graphs.
- Constrained orderings.

### B. Edits to existing design sections

Each edit carries the marker `(ADR-0086)` in the design.

**Section 2, Requirements.** The bullet **Distribution** becomes:

> **Distribution:** MPI-distributed meshes with ownership, ghost layers and parallel partitioning. PT-Scotch is the production default; other partitioners are pluggable, among them tetraloma's own multilevel partitioners in Rust, on the host and on the devices (sections 33–34; ADR-0086).

Fixed decision 9 and the table of review decisions are unchanged.

**Section 7, Device model and backends.** In the paragraph after Listing S1:

- Update the root re-exports of foundation errors on `tetraloma` to: "`CommError`, `DeviceError`, `ParallelError`, `PartitionError` and `GraphError`" (ADR-0086).
- Note on `GridError::PartitionerFailed` that codes −4, −5 and −6 are `DeviceMultilevel`'s (section 34; ADR-0086).

**Section 8, after the candidate list.** After "Histograms, connectivity inversion, segmented reductions over irregular segments and the scatter phase of the sort stay scalar." add:

> So do the graph kernels of section 34 (ADR-0086).

**Section 11, Parallel creation pipeline.** In the row of stage 3, the column "Where" becomes "host, or the ranks' devices with `DeviceMultilevel` (section 34; ADR-0086)".

**Section 12, Partitioning.**

- After the first paragraph, add:

  > tetraloma's own partitioners need no library: `Multilevel` on the host (section 33) and `DeviceMultilevel` on the devices (section 34) (ADR-0086).

- Listing S3, in the comment on `PartitionError`, add: "`PartitionerFailed` codes −4, −5 and −6 are `DeviceMultilevel`'s (section 34; ADR-0086)." After `impl Partitioner for Block`, add:

  ```rust
  // tetraloma's own multilevel partitioners (ADR-0086): Multilevel (Listing G1, this crate) and
  // DeviceMultilevel (Listing G2, tetraloma-graph).
  ```

- Backend table, two rows after Block:

  > | Multilevel | built in (section 33) | – | Rank-0 partitioner without a library; small and medium meshes (ADR-0086) |
  > | DeviceMultilevel | tetraloma-graph (section 34) | – | Partitioner on the ranks' devices, distributed above 2^22 cells (ADR-0086) |

- **Rank-0 partitioners:** add "`Multilevel` is one of them, and `DeviceMultilevel` gathers its levels of at most 2^22 vertices in the same way (ADR-0086)."
- **Default choice:** add "The native partitioners are used only when passed to the builder or reader (ADR-0086)."
- **Reproducibility:** add "`Multilevel` and `DeviceMultilevel` hold no process-wide state and take no mutex; sections 33 and 34 state what fixes their results (ADR-0086)."
- **Checks and balance:** add "The native partitioners run the same checks and target the same 3% (ADR-0086)."

**Section 14, User documentation.** "twelve published library crates" becomes "thirteen", with tetraloma-graph in the list of **Site**, and in **API documentation** and the sentence on the `docs` job (ADR-0086).

**Section 16, Testing and validation.** New bullet after **Elements and grid functions**:

> **Partitioning and ordering** (ADR-0086):
>   - weighted imbalance, and edge cut against Scotch on rank 0, on the dual graphs of M7's meshes;
>   - the coarsening invariants of section 34 on every level;
>   - single passes of refinement against a host implementation of section 34's rules;
>   - committed partitions and orders that every target must reproduce;
>   - the tree invariants of section 35, and fill against a geometric order on grids and against Scotch's order.

**Section 18, Workspace layout.**

- Crate table, row `tetraloma-partition`: the purpose gains "`Graph`, `Multilevel` (section 33), `NestedDissection`, `Dissection` (section 35), and the hidden hooks `gather_graph`, `scatter_parts` and (behind `scotch`) `scotch_order` (ADR-0086)". Its dependencies are unchanged.
- Crate table, new row after `tetraloma-partition`:

  > | tetraloma-graph | Graphs and multilevel k-way partitioning on devices (section 34): `DeviceGraph`, `Quality`, `DeviceMultilevel`, `GraphError`; test hooks (feature `testing`) (ADR-0086) | tetraloma-partition, tetraloma-parallel, tetraloma-device, cubecl; dev: proptest, tetraloma-testing-base |

- Crate table, row `tetraloma`: add "`Multilevel`, `DeviceMultilevel` and `GraphError` (re-exported at the root, ADR-0086)", and `tetraloma-graph` among its dependencies.
- Crate table, row `tetraloma-testing`: add `tetraloma-graph (feature testing)` among its dependencies (ADR-0086).
- Crate table, row `tetraloma-mpi-tests`: add `tetraloma-graph (feature testing)` among its dependencies (ADR-0086).
- Crate table, row `tetraloma-bench`: add "the partition and ordering benchmarks (sections 33–35; ADR-0086)", and `tetraloma-graph` and `tetraloma-partition` (plus optional `metis`, `scotch`, `ptscotch` features) among its dependencies.
- Dependency rule 1: `tetraloma-graph` joins the crates that define or launch kernels (ADR-0086).
- Dependency rule 9 becomes:

  > tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-partition and tetraloma-graph depend on no mesh crate (tetraloma-dims, tetraloma-refcell, tetraloma-topology, tetraloma-geometry, tetraloma-io, tetraloma-element, tetraloma-function, tetraloma), and tetraloma-comm and tetraloma-partition depend on no `cubecl` crate (ADR-0074, ADR-0086).

- Cargo features, **Test-support feature:** add "`tetraloma-graph`'s `testing` feature enables the hidden `tetraloma_graph::testing` (single levels and passes, the gather threshold), turned on by `tetraloma-testing` (ADR-0086)."
- CI matrix: in the row `cpu`, rule 9 and the public-name check cover `tetraloma-graph`; the row `ptscotch` runs on changes to `tetraloma-partition` or `tetraloma-graph`; the row `docs` reads "thirteen library crates" (ADR-0086).

**Section 19, Risks and mitigations.** New rows:

> | A new multilevel code gives worse partitions than the C libraries | Scotch is the reference of the tests; the C libraries and the defaults stay; `docs/perf/partition.md` records the ratios (ADR-0086) |
> | Synchronous, sort-based refinement costs time against racing updates | Accepted for reproducible partitions; times are recorded beside the cuts (ADR-0086) |
> | Host-staged exchange in every refinement pass of a distributed level | Only interface data travels; levels of at most 2^22 vertices run on one device; GPU-aware exchange stays deferred with section 11's (ADR-0086) |
> | Coarsening stalls on graphs with hubs | Two-hop matching; gather up to 2^24 vertices; a named error beyond (ADR-0086) |
> | Separator quality decides the fill of every factorisation built on section 35 | Vertex refinement on every level; fill tested against a geometric order and against Scotch's (ADR-0086) |

**Section 22, Conventions.**

- In the rule on allowed host↔device copies in library code, append:

  > in tetraloma-graph, the upload of input graphs (`from_graph`, `from_dist`), the read-back of `quality` and final parts (`partition_on` / `Partitioner::partition`), the host-staged exchange of coarse interface rows and ghost lists when building a coarse level's `IndexMap`, gathering levels of at most 2^22 (or 2^24 when stalled) vertices to rank 0 and scattering parts back, reading the coarsest graph to the host and uploading its partition, and in refinement reading back the cut, part weights and (on distributed levels) `(part, class)` weights and uploading per-rank rebalancing cutoffs (halo exchanges use `Scatterer`, already allowed) (ADR-0086).

- In the rule on foundation errors, the list becomes "`CommError`, `DeviceError`, `ParallelError`, `PartitionError`, `GraphError`", noting that `GraphError` converts from the first four (and `ServerError`) and into `PartitionError` inside `DeviceMultilevel`'s `Partitioner` implementation rather than directly into `GridError` (ADR-0086).
- In the rule on user documentation, "twelve published library crates" becomes "thirteen" (ADR-0086).

**Section 24, Open questions.** New bullets:

> - Whether a native partitioner replaces the vendored METIS as CI default and PT-Scotch as production default (fixed decision 9; section 12, **Default choice**): decided with the records of M21 and M22 (ADR-0086).
> - Whether vertex separators are computed on devices: decided with the records of M23 and the needs of the linear algebra library (ADR-0086).

**Section 25, Glossary.**

- **Foundation crates** becomes: "tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-partition and tetraloma-graph, the published crates below the mesh (dependency rule 9; ADR-0074, ADR-0078, ADR-0086)."
- New terms:

  > - **Edge cut, imbalance:** the weight of the edges between different parts, and the heaviest part's weight over the mean part weight, minus one (sections 33–34) (ADR-0086).
  > - **Level:** one graph of a multilevel hierarchy; level 0 is the input (section 34) (ADR-0086).
  > - **Separator tree, fill:** section 35 (ADR-0086).

Section 23 is unchanged: no protected path is added, and `tetraloma-device/vector-policy.toml` is not touched. Committed partitions and orders are test fixtures; a task that changes an algorithm regenerates them and says so in its pull request.

### C. New roadmap entries

Appended to `docs/roadmap.md`, headings promoted as in part A. "M7's two graphs" are the dual graphs of M7's meshes: the 10^6-cell tetrahedral box (`n = 56`, 1 053 696 cells) and the 2 · 10^5-cell mixed hexahedron, prism and pyramid mesh (`n = 41`, 208 444 cells). Imbalance is measured with the unscaled weights.

#### M19: Host multilevel partitioner

Depends on: M18
Design: 12, 33
Acceptance:
- For M7's two graphs at 4, 8 and 64 parts, `Multilevel`'s weighted imbalance is at most 5%.
- For the same graphs and part counts, `Multilevel`'s edge cut is at most 1.25 times that of Scotch on rank 0 with seed 0.
- For random `DistGraph` instances of 10^5 vertices whose unscaled `i64` vertex weights sum to more than 2^31 − 1, at 8 parts, `Multilevel`'s weighted imbalance is at most 5%.
- For a graph of 64 disconnected 16 × 16 grids at 8 parts, `Multilevel`'s imbalance is at most 5%.
- For the graphs above, `Multilevel` returns the same partition in two runs with the same seed.
- The partition of the 7-point grid graph with 32 × 32 × 32 vertices into 8 parts with seed 0 equals the committed fixture on every target of the standing matrix.
- On 1, 2, 3 and 4 ranks of `ThreadComm`, `Multilevel` gives every global vertex of a random graph of 10^4 vertices the same part.
- The same test passes on 1–4 ranks under MPICH and Open MPI.
- A graph with a self-loop, one with a missing reverse edge, one with a neighbour out of range and one with inconsistent array lengths each return the error section 33 names, from `Graph::validate` (`name: "graph"`) and from `Multilevel` (`name: "multilevel"`).
- For `nparts` = 1 every vertex gets part 0.
- `docs/perf/partition.md` records the time and edge cut of `Multilevel`, `Metis` and `Scotch` for M7's two graphs at 4, 8 and 64 parts on the local Mac and on one Kathleen node.

Out of scope: device kernels (M20–M22); nested dissection (M23); any change to the default partitioners.
Runs: the timings of `docs/perf/partition.md` on the local Mac and on one Kathleen node.

#### M20: Device graphs and coarsening

Depends on: M19
Design: 7, 8, 18, 34
Acceptance:
- `scripts/check-workspace-deps.sh` fails if the dependencies of tetraloma-graph include a mesh crate of dependency rule 9.
- The foundation public-name check passes with tetraloma-graph among its crates.
- For M7's two graphs, the 5-point grid of 1024 × 1024 vertices, the 7-point grid of 100 × 100 × 100 vertices and random graphs of 10^5 vertices, weighted and unweighted, every coarsening level for 8 parts conserves the total vertex weight.
- For the same graphs, on every level the edge cut of 16 random partitions of the coarse graph equals the cut of their projections to the finer level.
- For the same graphs, every coarse graph is symmetric and has no self-loop and no duplicate entry.
- For the same graphs, no coarse vertex is heavier than the larger of W_c and the heaviest vertex of the finer level.
- For M7's two graphs and the two grids, each of the first five levels has at most 0.65 times the vertices of the level before.
- For a star graph with 10^5 leaves and 8 parts, level 1 has at most 0.55 times the vertices of level 0.
- For M7's tetrahedral graph and 2, 8 and 64 parts, the coarsest level is the first with at most max(64 · `nparts`, 1024) vertices.
- Level 1 of M7's mixed graph for 8 parts and seed 0, read back with global ids, equals the committed fixture on every target of the standing matrix.
- Every launch plan that tetraloma-graph records is `KernelKind::Scalar` or the kind of a primitive of section 7.
- `scripts/check-user-docs.sh` passes with tetraloma-graph among the thirteen published library crates.

Out of scope: refinement and `DeviceMultilevel` (M21); graphs distributed over ranks (M22).
Runs: none

#### M21: Refinement and the device partitioner

Depends on: M20
Design: 11, 12, 34
Acceptance:
- For M7's two graphs at 4, 8 and 64 parts, `DeviceMultilevel`'s weighted imbalance is at most 5%.
- For the same graphs and part counts, `DeviceMultilevel`'s edge cut is at most 1.25 times that of Scotch on rank 0 with seed 0.
- For the same graphs and part counts, on every level whose projected partition is within L_max, the refined partition's edge cut is at most the projected partition's.
- One LP pass equals a host implementation of section 34's rule, for random graphs of 10^4 vertices and random partitions into 8 parts.
- One rebalancing pass equals a host implementation of section 34's rule, for the same graphs and partitions with one part made 20% overweight.
- For M7's two graphs at 8 parts, `DeviceMultilevel` returns the same partition in two runs with the same seed.
- The partition of M7's mixed graph into 8 parts with seed 0 equals the committed fixture on every target of the standing matrix.
- On 1, 2, 3 and 4 ranks of `ThreadComm`, `DeviceMultilevel` gives every global vertex of M7's mixed graph the same part.
- The same test passes on 1–4 ranks under MPICH and Open MPI.
- M7's mixed mesh, built on 1–4 ranks with `DeviceMultilevel` as its partitioner, has the global entity counts of the serial mesh.
- `nparts` = 4097 returns `TooLarge`.
- `docs/perf/partition.md` records the time and edge cut of `DeviceMultilevel` beside `Multilevel`, `Metis` and `Scotch` for M7's two graphs at 4, 8 and 64 parts on every benchmark platform.

Out of scope: levels distributed over ranks: until M22 a graph on several ranks is gathered on rank 0 whatever its size; any change to the default partitioners.
Runs: the benchmark platforms of section 8.

#### M22: Distributed levels

Depends on: M21
Design: 11, 34
Acceptance:
- `DeviceGraph::from_dist` on 1–4 ranks of `ThreadComm`, read back with global ids, holds exactly the rows and scaled weights of the `DistGraph`, for random graphs of 10^5 vertices.
- With the gather threshold lowered to 2^10 vertices by the test hook, every distributed coarsening level of M7's two graphs on 2, 3 and 4 ranks conserves the total vertex weight.
- With the same hook, graphs and ranks, on every distributed level the edge cut of 16 random partitions of the coarse graph equals the cut of their projections.
- With the same hook, on 2, 3 and 4 ranks and for 8 parts, `DeviceMultilevel`'s weighted imbalance on M7's two graphs is at most 5%.
- With the same hook, ranks and parts, `DeviceMultilevel`'s edge cut on M7's two graphs is at most 1.25 times that of Scotch on rank 0 with seed 0.
- With the same hook, `DeviceMultilevel` returns the same partition of M7's mixed graph in two runs on 4 ranks.
- With the same hook, the partition of M7's mixed graph into 8 parts on 4 ranks with seed 0 equals the committed fixture on every target of the standing matrix.
- The tests above that use the hook pass on 2–4 ranks under MPICH and Open MPI.
- On 8 ranks of one Kathleen node, for the dual graph of a tetrahedral box of 1.6 · 10^7 cells and 8 parts, `DeviceMultilevel`'s weighted imbalance is at most 5%.
- In the same run, `DeviceMultilevel`'s edge cut is at most 1.25 times PT-Scotch's on the same ranks.
- `docs/perf/partition.md` records the time and edge cut of `DeviceMultilevel` and PT-Scotch for 2.5 · 10^6 cells per rank on 1, 2, 4 and 8 ranks of one Kathleen node, and of `DeviceMultilevel` on one and two GPUs of a Myriad node (so two ranks hold 5 · 10^6 > 2^22 vertices and exercise distributed levels on both GPUs).

Out of scope: GPU-aware exchange (section 11); folding levels onto fewer ranks; any change to the default partitioners.
Runs: one Kathleen node with 8 ranks; one Myriad node with two GPUs.

#### M23: Nested dissection on the host

Depends on: M19
Design: 33, 35
Acceptance:
- For M7's two graphs, the 5-point grid of 255 × 255 vertices, the 7-point grid of 47 × 47 × 47 vertices, random graphs of 10^4 vertices, a graph of 64 disconnected 16 × 16 grids, the empty graph and a single vertex, `perm` is a permutation of the vertices.
- For the same graphs, `ranges` and `parent` satisfy the tree invariants of section 35.
- For the same graphs, no edge joins vertices held in the subtrees of two different children of a node.
- For M7's two graphs and the two grids, at every separator node the heavier child subtree weighs at most ⌈6 · w / 10⌉, with w the weight of the subgraph the node splits.
- For the two grids, the fill of `NestedDissection`'s order is at most 1.25 times that of the geometric nested dissection order with the same leaf size, computed by the test.
- For M7's two graphs, the fill of `NestedDissection`'s order is at most 1.25 times that of Scotch's default ordering (`SCOTCH_graphOrder`, called through `tetraloma-partition`'s hidden `scotch_order` wrapper).
- For the graphs above, `NestedDissection` returns the same order in two runs with the same seed.
- The order of the 7-point grid of 16 × 16 × 16 vertices with seed 0 equals the committed fixture on every target of the standing matrix.
- `docs/perf/ordering.md` records the fill and time of `NestedDissection` and of Scotch's default ordering for the two grids and M7's two graphs on the local Mac.

Out of scope: separators on devices; host threads; symbolic factorisation beyond the fill count of the tests.
Runs: none

## Decision

> accept as recommended

2026-12-05, said to the agent in a session. Accepted **Option 4** with **P1a, P2a, P3a, P4a, P5a, P6a, P7a and P8a**, and confirmed the four maintainer-direction statements in Context.
