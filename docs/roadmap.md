# tetraloma roadmap

The order in which `docs/design.md` is built, as milestones with testable acceptance criteria. ADR-0069 moved the roadmap here from the design.

Rules for new entries (from M11; ids below M11 are not used again):

- The heading is `## M<n>: <title>`. An id never changes and is never reused.
- The fields Depends on, Design, Acceptance, Out of scope and Runs appear in that order.
- Depends on lists M11+ ids, or `none`: every milestone before M11 is merged.
- Design lists the section numbers of `docs/design.md` the milestone implements.
- Each acceptance bullet is one sentence that one automated test can decide, with its range and tolerance stated.
- Out of scope names what the milestone leaves out; Runs names the machines or long runs it needs, or `none`.
- A milestone is roughly four to eight tasks. No status, checkboxes or dates.

In M11–M17 (ADR-0071), the degree ranges and tolerances are those of the design sections cited; "the tolerances of section 16" include its scaling above degree 4.

In M19–M23 (ADR-0086), "M7's two graphs" are the dual graphs of M7's meshes: the 10^6-cell tetrahedral box (`n = 56`, 1 053 696 cells) and the 2 · 10^5-cell mixed hexahedron, prism and pyramid mesh (`n = 41`, 208 444 cells). Imbalance is measured with the unscaled weights.

The milestones before ADR-0069 follow, as the design stated them (E3 had no roadmap entry; its plan is `docs/plans/E3.md`).

## Milestones before ADR-0069

Each milestone is one Claude Code work package. Every acceptance test is automated and runs on the targets of "Testing and validation", and later milestones depend only on the public interfaces of earlier ones. E0 sets up and checks the development environment before any library code exists. M1a (type layer) precedes M1b (reference cells), because tetraloma-refcell builds on tetraloma-dims. M3s measures where SIMD vectors pay off once the primitives and mesh kernels exist. M9h studies the degree-dependent kernels up to p = 8 before M10 benchmarks the final kernels (ADR-0041).

| Milestone | Depends on |
| --- | --- |
| E0 Development environment | – |
| M0 Workspace and CI | E0 |
| M1a Type layer | M0 |
| M1b Reference cells | M1a |
| M2 Device primitives and communication core | M0 |
| M3 Serial mesh core | M1b, M2 |
| M3s SIMD vectorization and benchmarks | M3 |
| M4 Gmsh I/O (serial) | M3 |
| M5 VTK output | M3 |
| M6 Parallel core | M3 |
| M7 Partitioners | M6 |
| M8 Parallel I/O | M4, M5, M7 |
| M9 Submeshes and manifolds | M6 |
| M9h High-order performance | M9 |
| M10 Hardening | all |
| M10c CPU vector policy | M10 |
| E1 Rename to tetraloma | M10c |
| E2 Real MPICH runs in hosted CI | E1 |
| D1 User documentation | E1; E2 for its MPICH acceptance item (ADR-0068) |

### E0 Development environment

**Scope:**

- the targets of "Development environment and test targets": the M3 Max, the Myriad V100 and A100 nodes, and Locust;
- `rust-toolchain.toml` with Rust 1.99 at the repository root, and a `.gitignore` that covers build output, `target/hpc/` and `scripts/hpc/targets.env`;
- `tools/env-check/`, a standalone crate outside the future workspace. For each runtime compiled in (`cpu`, `metal`, `cuda`) it:
    - opens the device and records its name and properties (f64 and u64 support, `max_page_size`, `max_bindings`, `max_cube_count`, plane sizes, `load_width`, `vector_register_count`, `max_units_per_cube`, and `io_optimized_vector_sizes` for f32 and f64);
    - runs an element-wise add over 10^7 elements in f32 and, where supported, f64, at vector size 1 and at the widest size the device offers, with `calculate_cube_count_elemwise`;
    - runs a u32 atomic histogram;
    - with its `mpi` feature, checks an allreduce of rank ids;
    - checks the results and writes a JSON report;
- `scripts/hpc/`: `remote-test.sh` with the interface above, one job script per target, `targets.example.env`, `status.sh` and `cancel.sh`;
- `docs/dev-environment.md`, filled in with everything E0 finds.

**Acceptance:**

- **M3 Max:**
    - env-check passes on the CPU runtime (f32, f64) and on Metal (f32, with f64 reported as unsupported);
    - a 4-rank MPI allreduce passes;
    - `vtk` ≥ 9.2 and `meshio` import in Python;
    - the output of `gmsh --version` and `claude --version` (≥ 2.1.286) is recorded.
- **Myriad V100:** `scripts/hpc/remote-test.sh myriad-v100 -- cargo run --release --manifest-path tools/env-check/Cargo.toml --features cuda` runs from the M3 Max without interaction.
    - The report shows sm_70, a CUDA 12.x toolkit no newer than the driver's CUDA version, and passing f32 and f64 kernels.
    - With `--gpus 2`, both GPUs pass and a 2-rank MPI allreduce passes within the node.
    - Whether the MPI is CUDA-aware is recorded.
- **Myriad A100:** the same, with sm_80 and the newest toolkit the driver supports (CUDA 13 if available).
- **Locust:** the same, with sm_90 on an aarch64 host; env-check also passes on the CPU runtime on Grace. If Locust is unavailable, this item is recorded as pending and does not block M0.
- **Runner robustness:**
    - a deliberately failing command exits non-zero and prints its first error;
    - a run that exceeds `--max-wait` is deleted and exits with status 124;
    - no job is left in `qstat` after the acceptance runs.
- **Turnaround:** queue wait and run time are recorded for each remote target, as the median of three runs.
- **Record:** `docs/dev-environment.md` has no open fields left, apart from Locust details that ARC cannot provide.

### M0 Workspace and CI

**Scope:** the workspace of "Workspace layout" as skeleton crates; `rust-toolchain.toml` with Rust 1.99; `cubecl = "=0.11.0"` in `[workspace.dependencies]`; tetraloma-testing with `test_client()`; the tetraloma-mpi-tests skeleton; the hosted CI jobs cpu, mpi-mpich, mpi-openmpi and vulkan, plus skeletons for the conformance and ptscotch jobs. tetraloma-testing selects the device from `TETRALOMA_TEST_DEVICE` both locally and inside `scripts/hpc` jobs.

**Acceptance:**

- an element-wise add kernel in the workspace passes on the CPU runtime (f32, f64) and Metal (f32) on the M3 Max, on Vulkan (f32) in hosted CI, and on CUDA (f32, f64) on a Myriad V100 through `scripts/hpc`;
- a 4-rank MPI smoke test (allreduce of rank ids) passes under MPICH and Open MPI;
- the conformance job builds and links ndelement at f8cbffe and compares one table (triangle edges);
- `cargo test --workspace` builds neither ndelement, BLAS nor MPI, checked with `cargo tree`.

### M1a Type layer (tetraloma-dims)

**Scope:** Listings B1 and B2. This includes `CellType`, `Cell1`–`Cell3`, `TopoDim` and the `WrongCellDim` conversions, plus a test-only stub `Mesh` with Listing B4's impl bounds.

**Acceptance:**

- **compile-fail tests:**
    - `normals()` on a volume mesh gives E0599;
    - a `Cell3` in a `CellBlock<D2>` gives E0308;
    - `boundary()` on a curve mesh gives E0599;
    - the `.stderr` files are generated with `TRYBUILD=overwrite` and reviewed.
- **compile-pass tests:**
    - `normals()` on surface and planar-curve meshes;
    - `boundary()` on volume and surface meshes;
    - `boundary().boundary()` on a volume mesh.
- `CellType` ↔ `CellN` round trips for every cell; a wrong dimension returns `WrongCellDim`.

### M1b Reference cells (tetraloma-refcell, tetraloma-conformance)

**Scope:**

- tables A.1–A.4 for the eight cells, generated by the lexicographic rule;
- Lagrange layouts for any p, including the prism and pyramid rules of A.5;
- the DefElement pyramid space, with an orthonormal rationomial basis;
- point families: equispaced on every cell, GLL on tensor cells;
- quadrature, and tabulation with tetraloma-refcell's own LU;
- orientation bits (A.6) and the format permutation generators (A.9);
- the conformance crate with fixture export (A.10).

**Acceptance:**

- node counts match A.4 for p ≤ 10;
- partition of unity and reproduction of each element's own space to 10^−12 for p ≤ 8 (f64);
- sub-entity tables equal ndelement's for all eight cells;
- orientation bits equal `compute_orientation` for 10 000 random vertex numberings per cell type with D_TOP ≥ 2;
- point sets equal ndelement's node by node for intervals, triangles, quadrilaterals, tetrahedra and hexahedra, p ≤ 4, equispaced and (tensor cells) GLL;
- the generators reproduce every A.9 row and DOLFINx's Gmsh P3 tables (tet20 after A.11; quad16, hex64, prism40 and pyramid30 unchanged);
- quadrature integrates monomials (rationomials on pyramids) up to its degree to 10^−13;
- `cargo test --workspace` still builds neither ndelement nor BLAS.

### M2 Device primitives and communication core (tetraloma-device, tetraloma-parallel)

**Scope:**

- `Real` and the `DeviceBuffer` family with limit checks and `VECTOR_PAD` padding, plus `check_precision`;
- `LaunchPlan` and `VectorPolicy`, with vector size 1 and tile width 16 everywhere until M3s, and the `TETRALOMA_VECTOR_SIZE` and `TETRALOMA_QUAD_TILE` overrides;
- scan, radix sort (u32-word keys with u32 payload), unique-by-key, run-length, histogram, gather/scatter, segmented reduce, fill and copy. Fill, copy, reduce, the tile-local scan phase, the digit counting of the sort (SortDigits) and gather are generic over the vector size (ADR-0009);
- `CommDyn`, `Comm`, `CommExt` and `Serial`, and `IndexMap` without ghosts.

**Acceptance:**

- property tests against CPU references, with sizes up to 10^5 and 256 cases plus fixed sizes of 10^6 and 10^7. They run on the CPU runtime, and on Vulkan and Metal with u32 keys and f32 values;
- results are bitwise identical across two runs;
- the throughput of sorting 10^7 two-word keys is recorded per backend;
- every vector-generic primitive gives the same results at vector size 1 and at every larger power of two up to 16 that the device offers, for lengths 0, 1, 15, 16, 17 and 10^6 + 3: integers bitwise, float reductions within the tolerances;
- on the CPU runtime, `LaunchPlan` uses one unit per hardware thread and blocks of whole 128-byte lines; with injected device properties, no plan exceeds `max_units_per_cube`, `max_cube_dim` or `max_cube_count` (property test);
- with an injected limit, an allocation above `max_page_size` returns `AllocationTooLarge`;
- an f64 request on Metal returns `UnsupportedPrecision`.

### M3 Serial mesh core

**Scope:**

- `Mesh` from host arrays, built with origin ids;
- device entity creation ("Topology construction"), connectivity and permutation info;
- geometry blocks, `QuadRule` and `FacetQuadRule`;
- E-vectors of the geometry nodes, built on demand and cached per geometry block, and the tiled `QuadField`;
- factor kernels (X, J, det J, K, facet normals, normals), generic over the vector size, and `measure`;
- `AnyMesh`, `AnyMeshRef`, `with_mesh!` and `DeviceGrid` (change log, BLK-3); `boundary()` is declared and returns `NotYetImplemented` until M9 (ADR-0012);
- the tetraloma-testing mesh generators;
- the real `Mesh` replaces the M1a stub in the compile-fail tests.

**Acceptance:**

- closed-form entity counts and Euler characteristic 1 for boxes of every cell type and the mixed box, at three refinements;
- unit volume for p = 1–4, to 10^−12 in f64 and 10^−5 in f32;
- sphere-area convergence rate ≥ p+1 − 0.2 for p = 1–4 over four refinements (f64);
- f32 results agree with f64 to 10^−5 relative;
- Jacobians on a mixed triangle–quadrilateral surface mesh use one `QuadRule` and match a host reference to 10^−12;
- permutation info equals the conformance fixtures for every cell;
- with an injected limit, `QuadField` results are identical with 1 and 7 chunks;
- factor kernels on E-vectors agree with a scalar L-vector reference kernel at every vector size from 1 up to 16 that the device offers and the tile holds, and at tile widths 1 and 16, bitwise on the CPU runtime, with +0 and −0 equal (ADR-0013), for the direct kernels and for strategies that sum over nodes in node order; within the tolerances for sum-factorised and cooperative kernels (ADR-0054), and within the tolerances on GPUs.

### M3s SIMD vectorization and benchmarks

**Scope:**

- tetraloma-bench, with the protocol of "Vectorization and CPU execution": vector sizes, tile widths, CPU block sizes, problem sizes, medians, compile times and JSON output;
- benchmarks of every candidate family that exists after M3: Fill, Copy, Reduce, ScanTile, SortDigits, Gather, TopologyKeys, PermutationInfo, EVector and GeomFactors;
- for TopologyKeys and PermutationInfo, the cell-fastest copy of the connectivity they need, built behind the policy and measured including the transpose;
- the decision rule applied for every family, device class and scalar type; `vector-policy.toml` and `docs/perf/vectorization.md` written.

**Acceptance:**

- benchmark JSON committed under `docs/perf/data/` for the M3 Max (CPU runtime, Metal), Locust (CPU runtime on Grace, CUDA) and one socket of a whole Kathleen node (CPU runtime on its AVX-512 Xeon; ADR-0020), plus a Myriad D node if Kathleen was unavailable, and Myriad's V100 and A100 nodes if Locust was unavailable (ADR-0014, ADR-0016);
- `docs/perf/vectorization.md` lists, for every candidate family, device class and scalar type, the measured speedup of each vector size over size 1, the chosen size and the reason;
- every vector size above 1 in `vector-policy.toml` is at least 10% faster than size 1 at 10^6 and 10^7 items on its device class (the geometric mean over its measured devices), and every chosen configuration (vector size, tile width, block size, CPU units) is within 3% of the fastest one the 10% rule admits (ADR-0015; for a shared 4-byte entry, at a size every type admits, ADR-0019), or, where none is, the closest one, at most 10% slower (25% for a shared 4-byte entry, ADR-0021) and marked in the report (ADR-0018);
- a test checks that `vector-policy.toml` covers every `KernelKind` and `DeviceClass`, and that every numeric value is a power of two from 1 to 16 and every `cpu_units` value is `all` or `performance` (ADR-0017);
- with the chosen policy, the whole test suite passes on every target, including the vector-size invariance tests;
- entities created per second and geometric factors per second are recorded on the M3 Max CPU runtime and one socket of a Kathleen node, with the chosen policy and with every kernel scalar (ADR-0016, ADR-0020).

### M4 Gmsh I/O (serial)

**Scope:** reader and writer, the element table (A.7), serendipity upgrade, MeshTags from physical groups by key matching, D_TOP and D_GEO inference, and origin ids from tags.

**Acceptance:**

- read → write → read gives identical topology (cell types and degrees, cell and vertex origin ids, names and tags keyed by origin ids), and coordinates equal to 10^−15 relative to the largest absolute coordinate (f64; 10^−5 in f32) (ADR-0022);
- the committed fixture corpus reads without error with correct node counts (file: Gmsh's node count; mesh: the nodes of D_TOP elements). It is written by a pinned Gmsh version and covers every element type up to order 4, pyramids up to order 3;
- nodes and elements agree with mshio on every fixture mshio can read; mshio 0.4.2 cannot read the 18-node prism (type 13), and the test asserts that it fails on exactly the files that contain it (ADR-0023);
- tag counts equal Gmsh's physical-group sizes;
- D_GEO is inferred correctly on 1D, 2D and 3D fixtures, and duplicate node tags are rejected.

### M5 VTK output

**Scope:** VTU (version 2.2) with linear and Lagrange cells, cell and point data, the PVTU skeleton and the pyramid fallback, and the device GLL → equispaced conversion for both writers.

**Acceptance:**

- VTK's Python reader (pinned, ≥ 9.2) reads every fixture;
- the integrated volume or area of affine P2 and P3 meshes (`vtkIntegrateAttributes`) equals tetraloma's `measure` to 10^−10 (f64); on curved P2 and P3 meshes, VTK's `EvaluateLocation` at Gauss points equals `physical_points` to 10^−10 (f64) (ADR-0024);
- meshio reads identical raw arrays from the inline-base64 files (with and without zlib), and every appended file parses to the same arrays as its base64 twin (ADR-0025);
- a P2 pyramid mesh is written as linear cells with one warning.

### M6 Parallel core

**Scope:**

- `Mpi` and the `mpi::ffi` wrappers (distributed graph, neighbourhood all-to-all-v);
- `IndexMap` with ghosts, and `Scatterer` (host-staged, deterministic reverse); its pack and unpack kernels take their shape from `LaunchPlan` and are generic over the vector size (`KernelKind::Pack`);
- pipeline stages 1–10 from host arrays with the block partitioner, ghost modes, ownership rules, global numbering and locality ordering.

**Acceptance** on 1–4 ranks under MPICH and Open MPI:

- global entity counts and tag counts are identical to one rank, and total volume agrees to 10^−12 (f64) and 10^−5 (f32) relative (ADR-0026);
- canonical entity vertex lists (origin ids) and permutation bits per cell origin id are identical to one rank;
- a forward scatter of global ids reproduces the ghost global ids;
- a reverse Add of ones equals the number of ranks holding each index;
- two runs are bitwise identical;
- on a randomly permuted structured box, locality ordering at least halves the mean over owned cells of (max − min local index of the cell's owned nodes); ghost nodes, ordered by (owner rank, global index), are excluded (ADR-0027).

### M7 Partitioners

**Scope:** vertex weights on M6's distributed dual graph (ADR-0026), ptscotch-sys and its wrapper, parmetis-sys and its wrapper (feature-gated), METIS on rank 0 (vendored) and Scotch on rank 0.

**Acceptance** on a 10^6-cell tetrahedral box and a 2 · 10^5-cell mixed hexahedron/prism/pyramid mesh, at 4 and 8 ranks (8-rank runs on one Kathleen node through `scripts/hpc`; ADR-0016), read as in ADR-0029 (imbalance for every external partitioner; cut(PT-Scotch) ≤ 1.10 · Scotch's and cut(METIS) ≤ 1.25 · Scotch's; reproducibility per partitioner and rank count; ADR-0029, ADR-0032):

- weighted imbalance ≤ 5%;
- PT-Scotch's edge cut is within 10% of sequential Scotch on the same graph, and METIS's within 25% of Scotch;
- a fixed seed reproduces the partition for a fixed rank count.

### M8 Parallel I/O

**Scope:** chunked binary Gmsh reading, partitioned writing, PVTU with `vtkGhostType`, and VTKHDF (hdf5-metno with `mpio`).

**Acceptance** (read as in ADR-0035: bullet 1 item 14, bullet 2 item 13, bullet 3 item 15):

- the global mesh, compared by origin ids, is identical for 1–8 ranks;
- reading a 10^7-cell binary file on 8 ranks of one Kathleen node keeps peak resident memory per rank below twice the rank's final mesh size plus 256 MiB (measured with getrusage);
- VTKHDF read back by VTK's Python reader equals the PVTU content;
- after VTK removes ghost cells, every cell appears exactly once.

### M9 Submeshes and manifolds

**Scope:** boundary, facet, edge and cell submeshes with `EntityMap` (`boundary()` replaces M3's `NotYetImplemented`; ADR-0039); distributed manifold orientation (`orient`); the manifold tests of normals, pseudo-inverse and facet normals, whose kernels exist from M3 (ADR-0012); pull-back, generic over the vector size.

**Acceptance:**

- normals on the boundary of a centred ball satisfy n·x > 0 at every quadrature point;
- ∮ x·n = D_GEO · V to 10^−10 (f64);
- `orient(Outward)` on a closed sphere with randomly flipped cells recovers outward normals on 1–4 ranks;
- error cases:
    - an edge with three cells gives `NonManifold`;
    - interior facets in `facet_submesh` give `InteriorFacet`;
    - `Outward` on an open surface gives `NeedsReferencePoint`;
    - a Möbius strip gives `NonOrientable`;
- pull-back recovers reference points to 10^−12 for p = 1–3;
- pull-back gives the same reference points at vector size 1 and at the widest size the device offers, to 10^−12 (read as in ADR-0039 item 14: bitwise on the CPU runtime).

### M9h High-order performance

**Scope (ADR-0041):**

- degree sweeps (p = 1–8) in tetraloma-bench, with the protocol of "Vectorization and CPU execution", for every degree-dependent kernel family: EVector, GeomFactors (points, Jacobian, det J, pseudo-inverse, normals, facet normals), PullBack and the device basis evaluator; with, per kernel and device, the time per cell and per quadrature point, the first-use compile and load time, and on CUDA the registers and local memory per thread;
- strategies, each compared with M9's direct evaluation: runtime loops instead of full unrolling (bounding code size and JIT time); sum factorisation for quadrilaterals, hexahedra and prisms; tabulations or coefficients in shared memory; a workgroup cooperating on one cell only where these fall short, with fixed-order reductions that do not depend on the plane size;
- a degree policy: the strategy of each family chosen per degree range and device class from the measurements, recorded in `docs/perf/high-order.md`, with an override for tests (as `TETRALOMA_VECTOR_SIZE` is for vector sizes);
- C18 closed: its cause isolated with the CUDA kernel attributes, and reported upstream if it is CubeCL's.

**Acceptance** (read as in ADR-0042: bullet 1 item 2, bullet 2 item 7, bullet 3 item 1, bullet 4 item 11, bullet 5 items 2, 8 and 9, bullet 6 item 12, and ADR-0050 to ADR-0053 and ADR-0055):

- every cell type except pyramids, at p = 1–8 and with both node families where offered: physical points, Jacobians, det J, pseudo-inverses, normals and facet normals from the device match the host reference (tetraloma-refcell's f64 tabulation) to 10^−12 (f64) and 10^−5 (f32), and the pull-back recovers reference points to the same tolerances; on the CPU runtime, Metal (f32) and CUDA (Locust); pyramids as before (p ≤ 3, experimental above 2); gates after ADR-0103 run the gate degrees of the design's **Standing matrix** on CUDA and Metal, and the full-range runs cover the others;
- every kernel variant up to p = 8 compiles, loads and launches on each backend, and the first-use compile and load time of each is at most 30 s on Locust;
- for quadrilaterals and hexahedra, the time per quadrature point of geometric factors and of a pull-back Newton step at p = 8 over that at p = 4 is measured and reported per device class against a target of 3 (direct evaluation: about 5.8 times), with the speedup over M9 at p = 8 (ADR-0053);
- no policy family is more than 5% slower than in M9 at p ≤ 4 on any device class, in a paired comparison where M9's direct kernel is selectable (ADR-0055);
- the determinism, vector-size invariance and parallel invariance tests pass at p = 1–8: bitwise on the CPU runtime, to 10^−12 (f64) and 10^−5 (f32) on GPUs; at gates after ADR-0103 with the same degrees as the first bullet;
- `docs/perf/high-order.md` lists, for every family, device class and degree range, the measured cost of each strategy, the chosen one and the reason, with benchmark JSON under `docs/perf/data/` from the targets of M3s (Locust's Grace CPU: the drift baseline and the paired check only, ADR-0051).

### M10 Hardening

**Scope:** a hardened host-staged halo exchange and `local_gpu_index` (ADR-0026, ADR-0059), benchmarks (including a re-run of the M3s vectorization study for every kernel family and a check of M9h's degree policy, both with the candidate protocol of "Benchmarks"; ADR-0057), ending with four generic parameter sets, CPU and GPU for f32 and f64 (ADR-0058), documentation and examples.

**Acceptance** (read as in ADR-0057, ADR-0058, ADR-0059 and ADR-0060):

- the host-staged halo exchange (`forward` and `reverse`, halos of 10^3, 10^4 and 10^5 nodes with block 3) is recorded on the local Mac (CPU runtime, Metal) and Locust (CUDA, 1 and 2 ranks); for 10^5 nodes, its host-to-device copy takes at most 1.5 times its device-to-host copy on Metal and on CUDA with one process per GPU (on the CPU runtime, whose read returns a view of the runtime's storage, and on CUDA with two ranks sharing one GPU, both are recorded and docs/perf/halo-exchange.md reports the ratio with its cause; ADR-0061, ADR-0062), and `reverse` at most twice `forward` on each, and results stay bitwise identical to M9h's (ADR-0059);
- for quadrilaterals and hexahedra, the time per point of geometric factors and of a pull-back Newton step at p = 8 is at most 3 times that at p = 4 on every benchmark platform under the generic degree policy, each degree under its own choice (ADR-0042 item 1 as amended by ADR-0064, ADR-0053, ADR-0058), or the gap is reported with its cause;
- benchmarks (entities created per second, geometric factors per second at p = 1, 4 and 8; ADR-0041) are recorded on the local Mac (CPU runtime, Metal), Locust and one socket of a whole Kathleen node (AVX-512; ADR-0020), plus a Myriad D node if Kathleen was unavailable, and Myriad's V100 and A100 nodes if Locust was unavailable (ADR-0014, ADR-0016);
- the M3s study covers every candidate `KernelKind`, including Pack, PullBack and any kernel family M9h adds (ADR-0041), and the degree-dependent families are measured at p = 1, 4 and 8, each with the candidate protocol of "Benchmarks" (ADR-0057); `vector-policy.toml`, `degree-policy.toml`, `docs/perf/vectorization.md` and `docs/perf/high-order.md` are updated from these runs on the benchmark platforms, and from M9h's records between those degrees;
- `DeviceClass` has exactly the variants `Cpu` and `Gpu`. A test checks that `vector-policy.toml` and `degree-policy.toml` hold exactly four sets, Cpu and Gpu for 4-byte and 8-byte scalars, and that each entry follows the generic decision rule of "Benchmarks": no platform is more than 25% slower than its own best candidate, unless the report marks the entry with its worst case (ADR-0058);
- every example runs on the CPU runtime and on at least one GPU backend;
- rustdoc builds without warnings, and every public item is documented.

### M10c CPU vector policy

**Scope (ADR-0065):** the `[Cpu]` vector set re-derived with interleaved timing in two processes over a grid of widths, blocks and units; the generic rule's fallback without the admission gate, applied to all four sets.

**Acceptance:**

- every `[Cpu]` vector entry is measured on the three Cpu platforms with the protocol and grid of "Benchmarks", and the records carry both processes; `docs/perf/vectorization.md` gives each platform's noise between processes;
- `vector-policy.toml` and `degree-policy.toml` follow the generic decision rule, with the fallback of ADR-0065, on the committed records; every entry that misses the bound is marked with its worst case and the cause;
- the standing matrix passes with the new sets.

### E1 Rename to tetraloma

**Scope (ADR-0066):** the project's permanent name, tetraloma, throughout: crate names and directories, Rust paths, environment variables (`TETRALOMA_*`), scripts, CI, documentation and the Claude Code configuration; the repository moves to github.com/tetracl/tetraloma. No type, function or behaviour changes.

**Acceptance:**

- `scripts/check-name.sh` passes, in CI: no old name in tracked paths or content outside the allowlist of ADR-0066, every workspace crate except the two `-sys` crates is named `tetraloma` or `tetraloma-*`, the workspace manifest names the repository, and only `TETRALOMA_*` variables are read;
- the standing matrix passes unchanged.

### E2 Real MPICH runs in hosted CI

**Scope (ADR-0068):** hosted CI's MPICH jobs start every rank as a singleton (Ubuntu 24.04's MPICH 4.2.0 is built with PMIx, which its hydra launcher does not serve; Launchpad bug 2072338), so the MPICH half of "under both MPICH and Open MPI" has not run on more than one rank. E2 adds a rank-count guard: `scripts/mpi-test.sh` and `scripts/run-examples.sh` pass the requested rank count to every rank (`TETRALOMA_EXPECT_RANKS`), and `tetraloma_mpi_tests::run` and the MPI examples fail at once if the world size differs. The jobs `mpi-mpich` and `mpi-mpich-hdf5` move to `ubuntu-26.04` with Ubuntu's MPICH 4.3.2 and its parallel HDF5 (within the supported 1.10.10–2.2.0); the other jobs stay on `ubuntu-24.04`. Failures that real multi-rank MPICH runs expose are fixed in E2. Fallback if `ubuntu-26.04` breaks those jobs: Debian's fixed MPICH `4.2.0-5.1` on `ubuntu-24.04`. No public API changes; tetraloma-mpi-tests and tetraloma-examples (unpublished) gain the check.

**Acceptance:**

- the guard fails a singleton launch (checked once under Ubuntu 24.04's MPICH);
- `scripts/mpi-test.sh 1 2 3 4` and the hdf5 targets pass under MPICH in CI with the guard;
- the MPI examples pass on 1–4 ranks under MPICH in CI with the guard;
- the Open MPI jobs pass unchanged, with the guard, in CI and locally.

### D1 User documentation

**Scope (ADR-0067):** the user documentation of "User documentation": the book in `docs/user/` with the contents listed there, its figures and its programs in tetraloma-examples; the doc tools; the site at `https://tetracl.github.io/tetraloma/` with the API of the nine published library crates, built and deployed by CI; the API documentation of those crates rewritten for users; and the checks of `scripts/check-user-docs.sh`. No public item, signature or behaviour changes; only doc comments change in the library crates.

**Acceptance:**

- `scripts/check-user-docs.sh` passes in CI;
- the book's doctests pass on the CPU runtime;
- the book's programs pass on the CPU runtime, Metal and CUDA in f32 and, where supported, f64, and the MPI programs on 1–4 ranks under MPICH and Open MPI;
- the library sources differ from the base commit only in comments;
- the site is deployed from `main`;
- the hosted CI jobs pass.

## M11: Lagrange and DG elements

Depends on: none
Design: 6, 22, 26
Acceptance:
- For `Nodal(Equispaced)` Lagrange on intervals, triangles, quadrilaterals, tetrahedra and hexahedra and `Nodal(Gll)` on intervals, quadrilaterals and hexahedra, p = 1–6, values and first derivatives at the fixture points equal ndelement's to 10^−12.
- For `Nodal(Gll)` on triangles, tetrahedra and prisms and `Nodal(Equispaced)` on prisms (p = 1–6) and pyramids (p = 1–3), values and first derivatives at the fixture points equal Basix's after the A.11 conversion to 10^−12.
- Gll points on triangles, tetrahedra and prisms equal Basix's `gll_isaac` points to 10^−14 for p = 1–15.
- On every sub-entity of a triangle, tetrahedron and prism, the Gll points restricted to it equal that sub-entity's Gll points to 10^−15 for p = 1–15.
- The Lebesgue constant of Gll points on triangles and tetrahedra, on a sample grid of 10^4 points, is below that of equispaced points for every p = 3–15.
- For every Lagrange element and variant of section 26 with p ≤ 10 (`Nodal(Equispaced)`: p ≤ 6), applying its interpolation to its basis gives the identity to 10^−12.
- For `Legendre` on every cell, p = 0–10, the reference mass matrix under a `Gauss` rule of degree 2p is the identity to 10^−12.
- Every base transformation of every Lagrange element with p ≤ 10 is a permutation without negation.
- For p ≤ 6, the base transformations of Lagrange elements on intervals, triangles, quadrilaterals, tetrahedra and hexahedra equal ndelement's.
- On two cells sharing an entity, for every relative orientation and every pair of cell types that can share it, a Lagrange function with random coefficients is continuous across the entity to 10^−12 for p ≤ 6.
- On quadrilaterals and hexahedra, the product of the tensor factors reproduces the dense construction's values and first derivatives to 10^−12 for p ≤ 8.
- Degrees outside the table of section 26, and `Nodal(Gll)` on pyramids, return `ElementError::Unsupported`.
- `scripts/check-workspace-deps.sh` fails if tetraloma-element depends on cubecl.

Out of scope: N1curl and RT (M12); device kernels; element construction on the device.
Runs: none

## M12: N1curl and RT elements

Depends on: M11
Design: 26
Acceptance:
- For N1curl and RT on triangles, quadrilaterals, tetrahedra and hexahedra, p = 1–8, the number of DOFs on each sub-entity equals Symfem's.
- For the same elements and degrees, the span of the basis functions associated with each sub-entity closure equals ndelement's (Basix's where ndelement lacks the element), by a rank test at 100 random points (max(100, ⌈dim / tdim⌉ + 20) for the cell closure when dim ≥ 100 · tdim) with tolerance 10^−10, run in conformance/ (ADR-0080).
- For the same elements with p ≤ 10, applying the interpolation to the basis gives the identity to 10^−12.
- For the same elements with p ≤ 10, interpolation reproduces every member of an orthonormal basis of the space to 10^−11.
- Every base transformation of N1curl and RT on quadrilaterals and hexahedra with p ≤ 10 is classified as a signed permutation.
- On two cells sharing an entity, for every relative orientation, N1curl functions with random coefficients have tangential components continuous across the entity to 10^−12 for p ≤ 6.
- On two cells sharing an entity, for every relative orientation, RT functions with random coefficients have normal components continuous across the entity to 10^−12 for p ≤ 6.
- On each of the four cells and for p ≤ 8, the gradients of Lagrange_p lie in N1curl_p with least-squares residual below 10^−12.
- On tetrahedra and hexahedra the curl, and on triangles and quadrilaterals the rot, of N1curl_p lies in RT_p or DG_{p−1} respectively, with residual below 10^−12 for p ≤ 8.
- On each of the four cells and for p ≤ 8, the divergence of RT_p lies in DG_{p−1} with residual below 10^−12.
- On quadrilaterals and hexahedra, the product of the tensor factors reproduces the dense construction's values to 10^−12 for p ≤ 8.

Out of scope: second-kind families; prisms and pyramids; point-evaluation DOFs.
Runs: none

## M13: Quadrature rules and point sets

Depends on: M11
Design: 10, 27
Acceptance:
- Every rule of every `QuadratureType` integrates the orthonormal set of its degree with relative error at most 10^−14, for `Symmetric` degree 1–30, `Gauss` degree 0–40 and `GaussLobatto` 2–41 points per direction.
- Every point of every `Gauss` and `Symmetric` rule lies in the interior of its cell, and every weight is positive.
- Every `Symmetric` rule on triangles and tetrahedra maps onto itself under every vertex permutation of the cell, with points and weights equal to 10^−15.
- For every degree 4–30, the `Default` rule on triangles and on tetrahedra has fewer points than the `Gauss` rule.
- The mass matrix of the `Nodal(Gll)` Lagrange element of degree n − 1 under the n-point `GaussLobatto` rule is diagonal to 10^−14 for n = 2–17 on intervals, quadrilaterals and hexahedra.
- On meshes with randomly permuted vertex order (tetrahedra, hexahedra, the mixed box and a triangulated sphere), facet points mapped from both cells of every interior facet with `rule_permutation` coincide to 10^−12 in f64 and 10^−5 in f32, on 1–4 ranks.
- `PointSet::tabulate_element` equals the host tabulation of every element of M11 (and M12 once M12 is merged; if M13 merges first, M12 extends the check to N1curl and RT) with p ≤ 6 to 10^−12 in f64 and 10^−5 in f32 (ADR-0081).
- `permute_vertices` agrees with `physical_points` of a cell whose vertices are permuted, to 10^−12, for every cell type and geometry degree 1–3.
- Every table in `tetraloma-refcell/tables/` has a source and licence entry in `tables/sources.json`.

Out of scope: singular quadrature; adaptive rules; symmetric rules on prisms and pyramids.
Runs: none

## M14: Function spaces and dofmaps

Depends on: M12, M18
Design: 28, 29
Acceptance:
- Global DOF counts equal closed-form counts for every family of section 26, continuous and discontinuous, with block shapes [] and [3], on boxes of every cell type and the mixed box at three refinements, p = 1–4.
- Global DOF numbers form a bijection onto [0, N) on 1–4 ranks under MPICH and Open MPI.
- N is the same on 1, 2, 3 and 4 ranks.
- Every ghost DOF's global number equals its owner's on 1–4 ranks.
- For every pair of cells sharing an entity, the global DOFs of that entity agree in number and order, after the folded permutations and signs.
- `FunctionSpace::new` returns `EntitiesNotCreated(d)` for a mesh that lacks a dimension d the space needs.
- After `create_entities_for`, `FunctionSpace::new` succeeds and no entity dimension outside `dof_dimensions` exists.
- A discontinuous space is created on a mesh without created entities.
- Every owned DOF has exactly one writer slot on its owning rank, on 1–4 ranks.
- Gather followed by accumulation satisfies ⟨Gu, e⟩ = ⟨u, Gᵀe⟩ to 10^−12 in f64 and 10^−5 in f32.
- Accumulation is bitwise identical with 1 and 7 chunks on the CPU runtime.
- The geometry space's dofmaps and IndexMap are the geometry blocks' and the node IndexMap.
- The halo exchange of a complex function equals the exchanges of its real and imaginary parts bitwise.
- A `Legendre` Lagrange element, or `map = Some(L2Piola)`, in a continuous space returns `SpaceMismatch`.

Out of scope: evaluation (M15); DOF reordering; product spaces; constraints.
Runs: none

## M15: Evaluation of grid functions

Depends on: M13, M14
Design: 8, 29
Acceptance:
- For every family, cell and variant of section 26 with p ≤ 6 (pyramids p ≤ 3, matching section 29's verified range and ADR-0041; ADR-0087), on affine meshes and on curved meshes of geometry degree 2 and 3, `evaluate` with `Op::Value` matches a host reference to the tolerances of section 16.
- Under the same conditions (pyramids p ≤ 3; ADR-0087), `evaluate` with the family's derivative (`Grad`, `Curl` or `Div`) matches a host reference to the tolerances of section 16.
- On triangles and quadrilaterals in 3D and intervals in 2D and 3D, `evaluate` with `Value` and the family's derivative matches a host reference to the tolerances of section 16 for p ≤ 6.
- On meshes with randomly permuted vertex order, at matched facet points, Lagrange values evaluated from both cells agree to 10^−12 in f64 on 1–4 ranks for p ≤ 6 (pyramids p ≤ 3; ADR-0087).
- Under the same conditions, N1curl tangential components agree to 10^−12 in f64, including tetrahedra with dense transformations at p = 2–5.
- Under the same conditions, RT normal components agree to 10^−12 in f64, and on surface meshes the in-plane conormal components agree.
- The geometry view evaluated at a rule's points equals `physical_points` minus `origin()` to 10^−12 in f64 for geometry degree 1–4.
- `evaluate` and `integrate_basis` satisfy ⟨Bu, v⟩ = ⟨u, Bᵀv⟩ to 10^−12 in f64 for every family with p ≤ 6 (pyramids p ≤ 3; ADR-0087).
- The sum over all DOFs of `integrate_basis` of the constant 1 with `Op::Value` and Lagrange_p equals `measure` to 10^−12 in f64 for p = 1–4.
- `evaluate_at` with `CellPoints` at a rule's points agrees with `evaluate` with the rule to the tolerances of section 16 on every backend, and is bitwise identical across two runs and at vector sizes 1 and widest on the CPU runtime (ADR-0087).
- A complex function evaluates to its real and imaginary parts evaluated separately, bitwise on the CPU runtime.
- Evaluation is bitwise identical with 1 and 7 chunks and at vector sizes 1 and widest on the CPU runtime, for every strategy of section 29.
- The strategies loops, shared and cooperative agree with each other to the tolerances of section 16 for p = 1–8 on every cell type except pyramids (p = 1–3), and with direct for p = 1–4 (pyramids p = 1–3).
- A test checks that `tetraloma-function/degree-policy.toml` holds the four sets for FunctionGather, DofTransform, FunctionEval, FunctionEvalComplex, FunctionAccumulate and Interpolate, each following the generic decision rule and deterministic degree-range rule on the committed records of p = 1, 4 and 8 (`p = 1, 3` pyramids; `DofTransform` `Tetrahedron` `p = 2, 4, 8`) for the five M15 families while `Interpolate` holds its default `[[1, "loops"]]` four-set entry until M16 benchmarks interpolation (ADR-0087).

Out of scope: sum factorisation (M17); interpolation (M16).
Runs: the benchmark platforms of section 8 (local Mac CPU runtime and Metal, Locust Grace and H100, one Kathleen socket) for the candidate protocol at p = 1, 4 and 8.

## M16: Interpolation and output

Depends on: M15, M26 (ADR-0092)
Design: 13, 31, 32
Acceptance:
- Interpolation from a `DeviceExpression` reproduces every polynomial of the space on affine meshes to 10^−10 in f64 for every family, cell and variant with p ≤ 6.
- The L2 interpolation error of a smooth field converges at a rate of at least p + 1 − 0.2 for Lagrange and DG of degree p = 1–4, over four refinements on meshes of geometry degree 2, in f64.
- The L2 interpolation error of a smooth field converges at a rate of at least p − 0.2 for N1curl and RT of degree p = 1–4, over four refinements on meshes of geometry degree 2, in f64.
- For u with random coefficients in Lagrange_p, p = 1–5, interpolating ∇u into N1curl_p reproduces ∇u at quadrature points to 10^−10 on affine and curved meshes.
- For u with random coefficients in N1curl_p, p = 1–5, interpolating its curl into RT_p on tetrahedra and hexahedra, and its rot into L2-Piola DG_{p−1} on triangles and quadrilaterals, reproduces it at quadrature points to 10^−10 on affine and curved meshes.
- For u with random coefficients in RT_p, p = 1–5, interpolating div u into L2-Piola DG_{p−1} reproduces it at quadrature points to 10^−10 on affine and curved meshes.
- On the boundaries of a box and a ball, the trace of an interpolated polynomial Lagrange field equals the interpolation of its trace to 10^−10 for p = 1–4.
- On the same boundaries, the tangential trace of an interpolated polynomial N1curl field into surface N1curl equals the interpolation of its tangential trace to 10^−10 for p = 1–4.
- On the same boundaries, the n× trace of an interpolated polynomial N1curl field into surface RT equals the interpolation of its rotated trace to 10^−10 for p = 1–4.
- Lifting a boundary function into the parent space and taking its trace returns the boundary function to 10^−12.
- Interpolating a DG function into continuous Lagrange gives bitwise identical coefficients in two runs and with 1 and 7 chunks on the CPU runtime.
- After interpolation, every ghost value equals its owner's on 1–4 ranks.
- `interpolate_host` and the expression path give the same coefficients to 10^−12 in f64 and 10^−5 in f32 on 1–4 ranks.
- Functions written by `VtkWriter::function` and read back by VTK's Python reader equal the device values at the output points to 10^−12 in f64 and 10^−5 in f32, for Lagrange, DG, N1curl, RT and complex functions in VTU, PVTU and VTKHDF on 1–4 ranks.
- On the same Gmsh mesh, L2 norms of interpolants of the same expressions agree with DOLFINx's to 10^−10 for Lagrange, N1curl and RT with p = 1–3.

Out of scope: non-matching interpolation; point location; Gmsh output; checkpointing; traces on edge submeshes.
Runs: none

## M17: Sum-factorised evaluation and comparison benchmarks

Depends on: M15, M26 (ADR-0092)
Design: 8, 30
Acceptance:
- The sumfact strategy agrees with the loops strategy to the tolerances of section 16 for every family on quadrilaterals and hexahedra, every applicable `Op` and p = 1–16, in f32 and f64.
- The sumfact strategy's `evaluate` and `integrate_basis` satisfy the adjoint identity to 10^−12 in f64 for p = 1–16.
- For p = 1–16 on every target of the standing matrix, every sumfact plan stays within the device's units per cube and shared-memory limit, as reported by `LaunchPlan`.
- The sumfact strategy is bitwise identical with 1 and 7 chunks on the CPU runtime for p = 1–16.
- A test checks that `tetraloma-function/degree-policy.toml` follows the generic decision rule for FunctionEval and FunctionEvalComplex on quadrilaterals and hexahedra on the committed records of p = 1, 4, 8 and 16.
- `docs/perf/high-order.md` records, for FunctionEval on hexahedra at p = 1, 4, 8 and 16, the time per point of each strategy on every benchmark platform.
- `docs/perf/function-comparison.md` records BP1 and BP3 throughput at p = 4 and 8 for tetraloma, MFEM or libCEED on Locust's H100, and deal.II on one Kathleen socket, with versions and commands.

Out of scope: sum factorisation on simplices, prisms and pyramids; tensor-core instructions; matrix-free operators beyond `integrate_basis`.
Runs: the benchmark platforms of section 8 for p = 1, 4, 8 and 16; MFEM or libCEED on Locust; deal.II on one Kathleen socket.

## M18: Mesh-independent device and communication crates

Depends on: none
Design: 7, 9, 11, 12, 14, 16, 18, 22, 29
Acceptance:
- `scripts/check-workspace-deps.sh` fails if the normal dependencies of tetraloma-comm, tetraloma-device, tetraloma-parallel or tetraloma-partition include a mesh crate of dependency rule 9.
- `scripts/check-workspace-deps.sh --no-cubecl tetraloma-comm` and `scripts/check-workspace-deps.sh --no-cubecl tetraloma-partition` pass.
- No public type, trait, function or constant of tetraloma-comm, tetraloma-device, tetraloma-parallel or tetraloma-partition has `Grid`, `Mesh`, `Cell`, `Conn` or `Dof` in its name, checked on the generated API pages.
- Every error that tetraloma-comm, tetraloma-device and tetraloma-parallel can return converts through `From` — and every error that tetraloma-partition can return converts through `tetraloma`'s conversion helper — into the `GridError` variant it produced before the milestone, checked variant by variant.
- `tetraloma-device/vector-policy.toml` is byte-identical to its content before the milestone.
- A workspace test crate whose normal dependencies hold no workspace crate other than tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-comm-testing and tetraloma-testing-base runs fill, copy, reduce, scan, radix sort, gather and segmented reduce on 10^6 elements on the CPU runtime, exactly for i32 and u32 and to 10^−5 (f32) and 10^−12 (f64) relative for floats.
- In that crate, `Scatterer::forward` and `Scatterer::reverse` with Add, Min, Max and Insert equal a host reference on 1–4 ranks of `ThreadComm`, for f32, f64, i32 and u32 and block sizes 1–3, exactly for integers and forward exchanges and to the float tolerances above for reverse.
- The same scatter tests pass on 1–4 ranks under MPICH and Open MPI.
- tetraloma-device exports `FieldScalar` for f32, f64, `Complex<f32>` and `Complex<f64>`, with `PARTS` equal to 1 and 2.
- `scripts/check-user-docs.sh` passes with tetraloma-comm among the published library crates.
- The standing matrix passes unchanged.

Out of scope: an open set of kernel families (`KernelKind` keeps its mesh and function entries, and `VectorPolicy::quad_tile` stays unchanged); scatter begin and end; point-to-point messages; communicator splitting; GPU-aware transport; any change to kernels, policies or numerical behaviour.
Runs: none

## M19: Host multilevel partitioner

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

## M20: Device graphs and coarsening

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

## M21: Refinement and the device partitioner

Depends on: M20, M26 (ADR-0092)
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

## M22: Distributed levels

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

## M23: Nested dissection on the host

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

## M24: Native host CPU backend, primitives, topology, graph and MPI threading

Depends on: M15, M20
Design: 7, 8, 9, 11, 15, 18, 22, 34
Acceptance:
- All workspace crates, tests, examples and benchmarks build and pass the standing matrix through tetraloma-device's owned `Client` and `Device` types and checked `CubeclBufferView` interop without breaking GPU backends (ADR-0092).
- Native `DeviceBuffer` enforces `VECTOR_PAD = 16`, 64-byte alignment, `max_page_size`, stable `AllocationId`, zero-initialized padding, alias-safe `share()`/`deep_clone()`/`write_host()`/`to_host()` semantics, and returns `BackendMismatch` on mixed native/CubeCL inputs and `UnsupportedBackend` on CubeCL-only accessors, wired exhaustively into `ParallelError`, `GraphError` and `GridError` (ADR-0092).
- The quarantined `tetraloma-device/src/simd/` module passes unit and adversarial cancellation (`a = 1 + 2^-23`, `b = 1 - 2^-23`, `c = -1`), signed-zero, subnormal and masked-lane tests in f32 and f64 with bitwise identical results between `Scalar` and the host's native ISA (NEON on Apple silicon/Grace, AVX2+FMA on CI, AVX-512 on the private VM with Kathleen as fallback) (ADR-0092, ADR-0097).
- Under `TETRALOMA_TEST_DEVICE=native-cpu`, all 16 device primitives of Listing S1b and `tetraloma-parallel` `Scatterer::{forward,reverse}` pass with zero CubeCL launches, exact integer parity, §16 float parity against GPU/CubeCL, and bitwise determinism across 2 runs, 1 vs. 7 chunks and thread counts `1, 2, 4, N` (ADR-0092).
- Under `TETRALOMA_TEST_DEVICE=native-cpu`, `tetraloma-topology` (entity creation, connectivity, permutation info, matching), `tetraloma-graph` (post-M20 coarsening and quality, matching committed M20 fixtures and wrapping `lowbias32` hashes) and independent `tetraloma` tag operations pass with zero CubeCL launches across thread counts `1, 2, 4, N` (ADR-0092).
- MPI programs and `tetraloma-mpi-tests` initialise with `Threading::Funneled`, keep MPI calls and `MPI_Abort` off Rayon worker threads, and pass the M24 native foundation, topology and graph MPI targets on 1–4 ranks locally on the Mac CPU (with capped Rayon threads) and under MPICH and Open MPI in CI (ADR-0092).
- `tetraloma_device::testing` hooks (`with_properties`, `with_vector_size`, `with_kind_vector_size`, `with_quad_tile`, `with_cpu_block_bytes`, `with_cpu_units`, `with_performance_cores`, `record_plans`) resolve on the calling thread and pass on `native-cpu` without relying on Rayon worker thread-locals (ADR-0092).

Out of scope: `tetraloma-geometry` and `tetraloma` boundary/facet submeshes (M25); `tetraloma-function`, 3-platform CPU benchmarks and switching the default CPU backend (M26); SVE beyond 128-bit NEON; any change to GPU kernel bodies.
Runs: none

## M25: Native SIMD CPU geometry kernels and complete submeshes

Depends on: M24
Design: 8, 10, 15, 22, 27
Acceptance:
- Under `TETRALOMA_TEST_DEVICE=native-cpu`, `EVector`, geometric factors (`X`, `J`, `K`, `det J`, normals and facet normals) for p = 1–8 (pyramids p = 1–3), `sumfact` on quadrilaterals and hexahedra (p = 1–20) and prisms, `equispaced_nodes` and `measure` match host references and GPU backends to §16 tolerances in f32 and f64 with zero CubeCL launches (ADR-0092).
- Under `TETRALOMA_TEST_DEVICE=native-cpu`, `basis_eval`, Newton `pull_back` (with frozen converged lanes and divergence handling) and `cell_points_factors` match host references and GPU backends to §16 tolerances in f32 and f64 with zero CubeCL launches (ADR-0092).
- Under `TETRALOMA_TEST_DEVICE=native-cpu`, distributed `Mesh::orient` (parity, propagation and global convergence) and all `tetraloma` submesh operations (`cell_submesh`, `boundary`, `facet_submesh`, `edge_submesh`, including `facet_flags` via native `detj_block`) pass serial, `ThreadComm` and 1–4 rank MPI tests with zero CubeCL launches (ADR-0092).
- Lane-independent native geometry kernels are bitwise identical across `Scalar` vs. native SIMD width, across 2 runs, across 1 vs. 7 chunks, and across thread counts `1, 2, 4, N` in f32 and f64 (ADR-0092).
- Distributed I/O (`tetraloma-io` and `read_memory`) passes on `native-cpu` within the `2 × mesh_footprint + 256 MiB` peak RSS bound (ADR-0092).

Out of scope: `tetraloma-function`, 3-platform CPU benchmarks, protected-policy regeneration and switching the default CPU backend (M26); any change to GPU kernel bodies.
Runs: none

## M26: Native SIMD CPU function kernels, CPU benchmarks, default switchover and CubeCL CPU removal

Depends on: M25
Design: 7, 8, 14, 17, 18, 22, 23, 29
Acceptance:
- Under `TETRALOMA_TEST_DEVICE=native-cpu`, all M14 and M15 `tetraloma-function` acceptance tests (dofmaps, DG numbering, writer ranks, transpose, `FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate`, `integrate_basis`, `evaluate_at`, `evaluate_facets`, halo/zero-tail, A1–A13) pass in f32 and f64 with zero CubeCL launches, bitwise identical across `Scalar` vs. native SIMD, 2 runs, 1 vs. 7 chunks and thread counts `1, 2, 4, N`, and across 1–4 ranks locally on Mac CPU and 2–16 ranks on two Kathleen nodes (ADR-0092).
- `docs/perf/data/m26-cpu-*.json` and updated `docs/perf/{vectorization,high-order}.md` record 3-platform native CPU benchmarks (local Mac NEON, one Kathleen socket AVX-512, Locust Grace NEON) alongside a matched contemporary CubeCL CPU comparison and cold-start/test-suite turnaround times (ADR-0092).
- `tetraloma-device/vector-policy.toml`, `tetraloma-geometry/degree-policy.toml` and `tetraloma-function/degree-policy.toml` hold updated `[Cpu]` native entries verified by independent `tetraloma-bench` tests, while `[Gpu]` sections stay byte-identical, `Interpolate` stays `[[1, "loops"]]` until M16, and historical M10c/M15/M26 CubeCL CPU records remain archived under `docs/perf/` (ADR-0092, ADR-0096).
- After maintainer sign-off on the benchmark report, default `Client::cpu()` switches to the native SIMD backend, all CubeCL CPU runtime features, code paths and workarounds (`cubecl/cpu`, `TestBackend::CubeclCpu`, `cubecl_cpu_client()`, C14/C21/C24 CubeCL-CPU workarounds) are completely removed from the workspace, and `scripts/check-workspace-deps.sh` (with a negative control) verifies that the workspace dependency graph contains no `cubecl-cpu`, `--all-features` included, and `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` only with the features `cuda` or `hip` (ADR-0092, ADR-0096, ADR-0106).
- `tetraloma-examples` `custom_kernel` and CubeCL GPU strategy/interop tests pass on GPU backends (hosted CI `vulkan` via `scripts/ci-vulkan.sh`, local Mac Metal, Locust CUDA), while the pull request set and the nightly set of hosted CI (`cpu`, `vulkan`, `mpi-mpich`, `mpi-openmpi`, `docs`; ADR-0103), `scripts/check-user-docs.sh`, local Mac CPU, Metal and CPU MPI (1–4 ranks), two-node Kathleen MPI, Locust CUDA and CUDA MPI on 2 and 4 ranks (ADR-0104) all pass with zero GPU `#[cube]` kernel body changes (ADR-0092, ADR-0096).

Out of scope: M16 interpolation; M17 sum-factorised evaluation; M21–M22 device refinement and distributed levels; SVE beyond 128-bit NEON; any change to GPU kernel bodies.
Runs: local Mac CPU, one Kathleen socket and Locust Grace CPU for 3-platform benchmarks, plus two Kathleen nodes and Locust CUDA at the gate.

## M27: Checked Tetrabridge GPU interoperability

Depends on: M26
Design: 7, 16, 18
Acceptance:
- After every CubeCL pin moved to 0.11.4, the version of Tetrabridge, the workspace passes the standing matrix with the §8 native CPU and GPU policies unchanged, `scripts/check-workspace-deps.sh` verifies no `cubecl-cpu` dependency under `--all-features` (including the optional Tetrabridge feature) and `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` only with `cuda` or `hip`, and Tetraleaf is absent from normal workspace dependencies (ADR-0099, ADR-0106, ADR-0109).
- Under the optional Tetrabridge feature on `tetraloma-device`, `Client::from_bridge(&Context)` attaches CubeCL GPU contexts whose `Client::name` is `cuda` or `metal`, a wrapping server included, and rejects every other context (ADR-0099, ADR-0109).
- `DeviceBuffer<T>::bridge_view(&self)` rejects native CPU buffers with `UnsupportedBackend`, preserves `AllocationId` across `share()`, yields a distinct `AllocationId` after `deep_clone()`, supports empty views backed by one `VECTOR_PAD` block, and reports logical length 101 with padded capacity 112 (ADR-0099).
- `DeviceBuffer<T>::bridge_view_mut(&mut self)` succeeds only with exclusive access across all aliases, refuses writes whenever an alias exists, and keeps all work of the client on the context's stream (ADR-0099, ADR-0109).
- The Tetrabridge M3 interoperability fixture passes on Metal (local Mac) and CUDA (Locust) with zero intermediate host transfers (ADR-0099).

Out of scope: changes to M24–M26 tasks, §8 policies, or internal buffer allocation and padding policies; adding Tetraleaf to normal dependencies; tiled `QuadField` packing (deferred to the consumer); replacing tetraloma's buffer allocator.
Runs: local Mac Metal and Locust CUDA for the Tetrabridge M3 fixture and gate. The adapter is merged first with its own tests, then Tetrabridge runs its M3 with it, and the gate closes with that run (#467). The pin change makes the full-range CUDA run due (ADR-0103, ADR-0109).
