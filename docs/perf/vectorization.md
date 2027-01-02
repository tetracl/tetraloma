# Vectorization on tetraloma's devices (M3s)

This report records how M3s chose `tetraloma-device/vector-policy.toml` (docs/design.md,
"Vectorization and CPU execution", "Benchmarks"). The tables under "Results" are written by
`cargo run -p tetraloma-bench --bin policy_report` from the JSON under `docs/perf/data/`, between
its marker comments; the rest is written by hand. CpuSimd512 is measured on one socket of a
whole Kathleen node (ADR-0020), and CpuSimd256 copies its table.

## Protocol

- **Binary:** `vector_sweep` (tetraloma-bench), release build, CubeCL's persistent kernel cache
  off. One timed region per family, the smallest call whose launches all take their shape from
  the family's plan (docs/plans/M3s.md, question 13): the primitives for Fill, Copy, Reduce
  and Gather; `inclusive_scan` then `exclusive_scan` for ScanTile; `radix_sort` for SortDigits;
  the hidden `tetraloma_topology::bench` hooks for TopologyKeys and PermutationInfo, which include
  the cell-fastest transpose at sizes above 1; `DeviceGrid::evector` on a fresh clone for
  EVector; X, J, det J and K on P2 tetrahedra and P2 triangles in 3D for GeomFactors.
- **Configurations:** vector sizes 1, 2, 4, 8 and 16 on every device (a device that cannot run
  a size records the size it ran, "(ran m)"); QuadField tiles 1, 4 and 16 for GeomFactors; on
  CPUs, blocks of 4, 16 and 64 KiB, and on the M3 Max both CPU unit settings (all 16 threads,
  or the 12 performance cores; ADR-0017). Sizes 10^5, 10^6 and 10^7 items (cells for the mesh
  families). `KernelKind::Scalar` is measured on CPUs at vector size 1 only, for its blocks and
  units: histogram (u32) and segmented reduce (f64).
- **Timing (ADR-0018):** a warm-up call checked against a host reference in f64; one untimed
  calibration call that fixes k = ⌈20 ms / its time⌉, at most 10,000; ten timed runs of k calls,
  each call ending with `client.sync()`; the median of the ten per-call times. The compile time
  is the warm-up minus that median; the bandwidth ratio is relative to a u32 copy of the same
  length on the same device.
- **Decision rule:** "Benchmarks" in docs/design.md, as read in ADR-0015, ADR-0017, ADR-0018 and
  ADR-0019 (a summary heads the generated tables).

## Conditions

The M3 Max and Locust sweeps were measured at commit 3ab0f31 (M3s T22), the Kathleen sweep at
55deca2; the protocol is the same, and CpuSimd512 kept its default entries until its own data
existed, so the helpers inside the timed calls ran the same kernels.

| Device | Class | Run | Records | Conditions |
| --- | --- | --- | ---: | --- |
| M3 Max CPU runtime (Mac15,9; 12 performance and 4 efficiency cores) | CpuSimd128 | 2026-10-25 18:05–19:01, one family per part; Reduce repeated 19:12–19:14 | 1,800 | Mains power (100%, charged) and other applications closed, confirmed by the maintainer; each part started below a 1-minute load average of 3. Microsoft Defender (cannot be closed) used 0.3–0.7 of a core, with one burst of 1.7 cores before Fill; Outlook and Docker still ran during the first Reduce part, which was therefore repeated with both closed. |
| M3 Max Metal | Gpu | 2026-10-25 19:06–19:08; Fill repeated at 19:17 | 207 | As above. Sizes 8 and 16 run at 4. |
| Locust Grace CPU (Neoverse-V2, 72 threads; no performance-core count) | CpuSimd128 | job 20261025170542-3734076, 825 s | 900 | `node load: idle` before and after. |
| Locust H100 (GH200) | Gpu | job 20261025180049-1677957, 196 s | 294 | `node load: idle` before and after; no clamped sizes. |
| Kathleen, socket 0 of one node (Xeon Gold 6248, 20 cores, AVX-512) | CpuSimd512 | job 608520, 2026-10-26 14:16–14:49, 1,985 s | 900 | The whole node reserved (80 hardware threads allocated, no other job on the node); the sweep bound with `numactl --physcpubind=0-19 --membind=0`, so the CPU runtime ran 20 threads (ADR-0020). No performance-core count, so `plan` only. A second Fill sweep in the same job agreed within 0.76–1.08× at 10^7. |

Batching (ADR-0018) cut the noise of the sub-millisecond calls: the spread of the 3rd to 8th
sorted run over the median fell, for example, on the M3 Max CPU from 0.24 / 0.08 to
0.03 / 0.01 (Fill, 10^6 / 10^7) and from 1.03 / 0.52 to 0.38 / 0.40 (Reduce), on Grace from
0.33 / 0.30 to 0.15 / 0.09 (Gather), and on the H100 to below 0.01. Ten entries (14 table
rows, not counting the CpuSimd256 copies) still have no admitted configuration within 3% of
the fastest at both sizes: Fill CpuSimd128 4-byte, GeomFactors CpuSimd128 f32 and f64, Scalar
CpuSimd128 f64, Reduce Gpu 4- and 8-byte, and Copy 4-byte and Gather 4- and 8-byte on
CpuSimd512. The rule then takes the closest (3.2–6.8% slower; ADR-0018), and the tables mark
them "closest". CpuSimd512 Fill 4-byte is 14.7% slower, because f32 and u32 admit different
sizes and prefer different blocks; it is marked "closest across types" (ADR-0021).

## Observations

- **Streaming kernels on CPUs gain most at 10^7.** Fill and Copy on Grace run 4.3–6.1× faster
  at sizes 4 to 16 than at 1 for 10^7 items, but only 0.9–1.2× at 10^6, where the data fit in
  cache and the launch dominates; on the M3 Max they gain up to 1.5× (Copy at 10^7: 0.95–1.08×). The 4-byte
  entries take 16 (Fill) and 8 (Copy); f64 Fill stays at 1, because Grace does not gain at 10^6.
- **Barrier-heavy kernels gain on GPUs.** Reduce and ScanTile run 1.3–2.4× faster at sizes 4 to
  16 on both the H100 and Metal; SortDigits gains 1.8–2.3× on Metal but only 1.1–1.3× on the
  H100 (0.86× at size 16 and 10^7). The Gpu class takes 16 (Reduce 4-byte), 4 (Reduce f64), 8
  (ScanTile) and 4 (SortDigits). On CPUs, SortDigits is flat (the scatter phase, scalar by
  design, takes about 90% of the sort after T21), and Reduce and ScanTile gain 1.1–1.9× on the
  M3 Max and at most 1.2× on Grace; the class means take the Reduce 4-byte and ScanTile entries
  to 16.
- **Gather is latency-bound.** At 10^7 no size makes Gather more than 10% faster on any device
  (and sizes 8 and 16 slow it on the H100, down to 0.54×); the gains at 10^6 (up to 1.9× on
  Grace for u32) are not repeated at 10^7, so it stays at 1.
- **The cell-fastest copy does not pay for itself yet.** At 10^7, TopologyKeys and
  PermutationInfo are slower at every size above 1 on every device (0.45–0.88×), and at 10^6
  on every device except the M3 Max CPU for PermutationInfo (up to 1.16×), because the
  transpose (scalar, `KernelKind::Scalar`) costs more than the vector loads save. They stay at 1, where no copy is
  made. A persistent cell-fastest layout, which would remove the per-launch transpose, is a
  question for the M10 re-run.
- **Geometry on CPUs gains from small tiles and vectors.** GeomFactors runs 2.0–3.0× faster in
  f32 at size 4 on both CPUs; in f64 it gains 1.6–1.7× on the M3 Max but 0.96–1.13× on Grace.
  The policy takes size 4 at tile 4 for both types (the tile entry is per class and element
  size). EVector takes 16 (f32) and 8 (f64) on
  CpuSimd128, driven by Grace.
- **Wide vectors hurt geometry on GPUs.** EVector and GeomFactors on the H100 run at 0.02–0.34×
  at sizes 8 and 16 (register pressure; f64 worst), and Metal's GeomFactors loses 22–29% at
  size 4. The Gpu
  class keeps 1 for EVector, GeomFactors, Gather, TopologyKeys and PermutationInfo, and the
  QuadField tile stays 16.
- **AVX-512 (one Kathleen socket).** GeomFactors gains most: 2.8× / 3.5× in f32 and 1.9× /
  2.1× in f64 at size 16, which the policy takes with tile 16 for both types. PermutationInfo,
  slower above size 1 on every other device, gains 3.1× / 1.4× at size 16 here, and Reduce and
  ScanTile 4-byte take size 8 (1.1–1.4×). SortDigits, Gather, TopologyKeys and EVector stay at 1.
- **Two sockets are unstable (ADR-0020).** The first Kathleen sweeps ran the CPU runtime's 40
  unpinned threads across both sockets. Then a configuration's time at 10^7 depended on where
  the threads landed, up to 4× between runs (Fill f32, size 16, 64 KiB blocks: 340, 369, 422,
  98 and 421 µs in five runs), with or without interleaved memory, and a different Fill entry
  failed the rule in each sweep. On one socket the times are stable. Thread pinning in the CPU
  runtime is left to M10.
- **f32 and u32 Fill disagree on AVX-512 (ADR-0021).** At size 1, u32 Fill takes about 1.6× as
  long as f32 Fill at 10^7 for the same bytes, so u32 gains 2.4–3.1× from vectors and f32 much
  less. The two types admit different sizes (f32 2 and 4, u32 8 and 16), so the shared entry
  keeps size 1, and at size 1 they prefer different blocks; the entry takes 16 KiB, "closest
  across types", 14.7% from one type's fastest.

## CPU units (question 8, ADR-0017)

The sweep measured every CPU configuration with all hardware threads and with the performance
cores. Grace reports no performance-core count, so it gives both settings the same time and
the M3 Max decides. The policy takes the performance cores for 12 of the 17 CpuSimd128 entries
with data, mostly the kernels with barriers or several phases: Reduce (1.6× at 4 bytes; 3.7× /
1.2× at 8 bytes), ScanTile (1.7× / 2.6×), SortDigits (1.6× / 1.1×), Gather, TopologyKeys,
PermutationInfo, the 4-byte Fill entry, f64 EVector and both Scalar entries. GeomFactors keeps
all threads in both types, as T14's preliminary sweep found (below), and so do Copy, f64 Fill
and f32 EVector. The reasons in
the tables give each gain over the best admitted all-threads configuration.

## Compile times

The compile time of a configuration is its warm-up minus its median; only the first
configuration of each vector size compiles, and the first configuration of a family also pays
one-time setup. Per device, the median over families is a few milliseconds at every size (CPU
runtime 0.2–3.4 ms, CUDA below 0.1 ms, Metal 0.1–1.0 ms). The largest are the geometry kernels:

| Device | Family | 1 | 2 | 4 | 8 | 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M3 Max CPU | GeomFactors | 2,775 ms | 155 ms | 184 ms | 273 ms | 521 ms |
| M3 Max CPU | EVector | 105 ms | 28 ms | 45 ms | 86 ms | 241 ms |
| Grace CPU | GeomFactors | 988 ms | 245 ms | 286 ms | 409 ms | 738 ms |
| Grace CPU | EVector | 80 ms | 36 ms | 57 ms | 107 ms | 287 ms |
| H100 | GeomFactors | 216 ms | 210 ms | 216 ms | 243 ms | 295 ms |
| H100 | EVector | 34 ms | 46 ms | 82 ms | 178 ms | 476 ms |
| Metal | GeomFactors | 239 ms | 368 ms | 610 ms | (ran 4) | (ran 4) |
| Kathleen CPU (one socket) | GeomFactors | 5,511 ms | 275 ms | 274 ms | 275 ms | 275 ms |
| Kathleen CPU (one socket) | EVector | 503 ms | 48 ms | 69 ms | 125 ms | 298 ms |

Above size 2 the compile time of the geometry kernels grows with the vector size, by about 2–3×
from 2 to 16 on the CPUs and up to 10× for EVector on the H100; the other families stay below
about 0.4 s at every size. These are one-time costs per process, which CubeCL's kernel cache
removes in later runs.

## Throughput (acceptance bullet 6)

`mesh_throughput` (f64, about 10^6 cells, the median of ten runs; ADR-0018 timing), with the
committed policy and with every kernel at vector size 1 (`--vector-size scalar`; blocks and
units still from the policy). Entities: edges and faces created by `create_entities(1)` and
`create_entities(2)` on fresh P1 meshes. Factors: (cell, quadrature point) pairs for which X, J,
det J and K are computed on P2 tetrahedra with a degree-4 rule.

| Device | Measure | Mesh | Policy | Scalar | Policy / scalar |
| --- | --- | --- | ---: | ---: | ---: |
| M3 Max CPU | entities / s | P1 tetrahedra (998,250 cells) | 1.48e7 | 1.41e7 | 1.05 |
| M3 Max CPU | entities / s | P1 hexahedra | 8.35e6 | 8.46e6 | 0.99 |
| M3 Max CPU | factors / s | P2 tetrahedra | 3.13e8 | 2.48e8 | 1.26 |
| Kathleen CPU (one socket) | entities / s | P1 tetrahedra | 1.49e6 | 1.49e6 | 1.00 |
| Kathleen CPU (one socket) | entities / s | P1 hexahedra | 1.84e6 | 1.79e6 | 1.03 |
| Kathleen CPU (one socket) | factors / s | P2 tetrahedra | 1.83e8 | 9.38e7 | 1.95 |

M3 Max run: commit b96f49c (the committed policy), 2026-10-25 20:07, 32 s; mains power and
other applications closed (confirmed by the maintainer); 1-minute load average 2.98 before,
Microsoft Defender at 0.14 of a core and Spotlight at 0.08. Entity creation is dominated by the
radix sort and the scalar helpers, which the policy leaves at size 1 on CPUs, so it changes
little; the geometric factors follow GeomFactors' size-4 entry.

Kathleen run: job 608596 at commit adc4917 (the committed policy), 2026-10-26 16:12–16:17,
269 s, a node reserved whole (no other job on it), bound to socket 0 with
`numactl --physcpubind=0-19 --membind=0` (20 threads; ADR-0020). The factors follow
GeomFactors' size-16 entry (1.95×). Entity creation takes about ten times as long as on the M3
Max (2.15 s against 0.22 s for the tetrahedra), on 20 x86-64 cores against 16 Apple cores; its
cause is not studied here (M10).

## CPU `cube_dim` and test times (T14)

The M3 review follow-up m6 (docs/plans/M3.md, question 20) found the test-time budgets exceeded:
debug `cargo test --workspace` took 16:01 on the idle M3 Max (budget about 15 min) and the
hosted cpu job 35:17 (budget about 30 min). tetraloma-device's `primitives_prop` took most of it
(545 s debug). The M2 review attributed it to the `sync_cube` barriers of 16-unit CPU cubes.
The "CPUs" rule of `LaunchPlan` sets `cube_dim` to `max_units_per_cube`, which is 16 on the M3
Max (12 performance and 4 efficiency cores).

### Method

- Commit 41f2d64 plus a temporary, uncommitted cap in `plan.rs`, read from an environment
  variable, so that every run used the same debug build. The cap lowers the CPU `cube_dim` and
  changes nothing else.
- M3 Max on mains power. macOS background services (indexing, Defender, Teams) used about 1.5
  cores; no other cargo job ran. Runs were one at a time.
- Debug `cargo test -p tetraloma-device --test primitives_prop`, and debug
  `cargo test --workspace --no-fail-fast`, at `cube_dim` 16, 12 and 4. libtest's default of
  16 test threads applies, unless stated otherwise.
- Wall times include cargo's fingerprint check (the build was done beforehand, 33 s).

### Results

| CPU `cube_dim` | Test threads | `primitives_prop` | `primitives_large` | `cargo test --workspace` |
| --- | --- | --- | --- | --- |
| 16 (current rule) | 16 | 541 s | 90 s | 949 s (15:49) |
| 12 (performance cores) | 16 | 340 s | 38 s | 572 s (9:32) |
| 4 | 16 | 100 s | 43 s | 292 s (4:52) |
| 16 | 4 | 230 s (203 s in the workspace run) | 88 s | 596 s (9:56) |
| 16 | 1 | 96 s | – | – |

Every workspace run passed 552 tests, except for the four `perf_record` tests, which wait for
T17's data. At `cube_dim` 12 and 4, `cpu_plan_one_unit_per_thread_whole_lines` also failed, as
expected: it asserts the current rule.

### Observations

- **Oversubscription dominates `primitives_prop`.** Its cases run 16 at a time, and each launch
  starts `cube_dim` worker threads that wait at every `sync_cube`. At `cube_dim` 16 with one
  test thread, `primitives_prop` takes 96 s, the same as at `cube_dim` 4 with 16 test threads.
  The barrier cost comes from up to 256 workers on 16 cores, not from 16-unit cubes as such.
- **Efficiency cores slow large single launches.** `primitives_large` runs its 10^6 + 3 cases
  with little test parallelism. It takes 88–90 s at 16 units, whatever the test threads, but
  38 s at 12. With static blocks, the units on efficiency cores finish last, and the barriers
  wait for them ("Benchmarks", "Conditions").
- **The budgets.** Debug `cargo test --workspace` on the M3 Max meets the 15 min budget either
  with `cube_dim` 12 (9:32) or with 4 test threads at `cube_dim` 16 (9:56). The hosted runner
  (4 vCPUs of one kind) has no efficiency cores, so only test-thread limits can help it; it was
  not measured here.

### Preliminary sweep: `cube_dim` 12 against 16

A short release sweep with the T8 binary (`vector_sweep --cube-dim both`, vector sizes 1 and 4,
16 KiB blocks, under the same background load) compared one launch per timed call. The table
gives the median at `cube_dim` 12 divided by the median at 16; below 1 means 12 is faster.
These numbers do not meet T15's conditions (other applications closed, confirmed by the
maintainer) and do not enter the policy.

| Family | Type | 10^6, v = 1 | 10^6, v = 4 | 10^7, v = 1 | 10^7, v = 4 |
| --- | --- | --- | --- | --- | --- |
| Fill | f32 | 0.73 | 0.82 | 0.90 | 0.69 |
| Fill | u32 | 0.69 | 0.79 | 0.68 | 0.92 |
| Copy | u32 | 0.92 | 0.60 | 0.99 | 0.96 |
| Reduce | f32 | 0.20 | 0.26 | 0.45 | 0.51 |
| Reduce | u32 | 0.11 | 0.18 | 0.41 | 0.33 |
| ScanTile | u32 | 0.43 | 0.35 | 0.50 | 0.34 |
| SortDigits | u32 | 0.75 | 0.67 | 0.61 | 0.60 |
| Gather | f32 | 0.78 | 0.76 | 0.90 | 0.86 |
| Gather | u32 | 0.42 | 0.44 | 0.89 | 0.87 |
| TopologyKeys | u32 | 0.52 | 0.36 | – | – |
| GeomFactors | f64 | 1.23 | 1.11 | – | – |

The kernels with barriers or several phases (Reduce, ScanTile, SortDigits, TopologyKeys) gain
the most. GeomFactors, which is compute-bound and has no barriers, is 11–23% slower at 12
units, because it loses the efficiency cores' work. A single rule for every kind would therefore
cost GeomFactors. ADR-0017 proposes letting the policy choose the unit count per kind and
element size from T15's data.

## Results

<!-- BEGIN GENERATED by policy_report; do not edit -->

### Vector sizes

Speedup of each vector size over size 1 at 10^6 / 10^7 items: the best time over tiles blocks and CPU units at size 1 over the best at that size; for a class measured on several devices, the geometric mean of the per-device ratios (ADR-0015). "(ran m)": every device ran the size at m lanes. Size, tile, block and units are the entries of `vector-policy.toml`; f32 and u32 share the 4-byte entries. Units: all hardware threads or the performance cores; a device without a performance-core count gives both the same time (ADR-0017). A reason "closest, x% slower" marks an entry where no admitted configuration is within 3% of the fastest at both sizes, so the rule took the one with the smallest worst-case ratio, at most 10% slower (ADR-0018); "closest across types" marks a shared 4-byte entry whose types disagree, at most 25% slower (ADR-0021); "unresolved" marks one where even that bound is exceeded.

| Family | Class | Type | 2 | 4 | 8 | 16 | Size | Tile | Block | Units | Reason |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Fill | CpuSimd128 | f32 | 1.19 / 1.45 | 1.28 / 2.53 | 1.24 / 2.80 | 1.26 / 2.85 | 16 | – | 64 KiB | performance | closest, 3.9% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Fill | CpuSimd128 | f64 | 1.07 / 1.37 | 1.05 / 2.19 | 1.08 / 2.35 | 1.06 / 2.28 | 1 | – | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Fill | CpuSimd128 | u32 | 1.19 / 1.47 | 1.28 / 2.81 | 1.25 / 2.93 | 1.23 / 2.87 | 16 | – | 64 KiB | performance | closest, 3.9% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Fill | CpuSimd256 | f32 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: closest across types, 14.7% slower: no admitted configuration within 10% of each type's fastest at both sizes (ADR-0021); size 2, 4 for f32 and 8, 16 for u32 admitted, not by every type (shared 4-byte entry) |
| Fill | CpuSimd256 | f64 | – | – | – | – | 1 | – | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| Fill | CpuSimd256 | u32 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: closest across types, 14.7% slower: no admitted configuration within 10% of each type's fastest at both sizes (ADR-0021); size 2, 4 for f32 and 8, 16 for u32 admitted, not by every type (shared 4-byte entry) |
| Fill | CpuSimd512 | f32 | 1.28 / 1.43 | 1.10 / 1.85 | 0.96 / 1.89 | 0.87 / 2.03 | 1 | – | 16 KiB | all | closest across types, 14.7% slower: no admitted configuration within 10% of each type's fastest at both sizes (ADR-0021); size 2, 4 for f32 and 8, 16 for u32 admitted, not by every type (shared 4-byte entry) |
| Fill | CpuSimd512 | f64 | 1.21 / 1.03 | 1.14 / 1.03 | 1.15 / 1.01 | 1.15 / 1.03 | 1 | – | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Fill | CpuSimd512 | u32 | 1.07 / 2.36 | 1.00 / 2.64 | 1.34 / 2.76 | 1.15 / 2.84 | 1 | – | 16 KiB | all | closest across types, 14.7% slower: no admitted configuration within 10% of each type's fastest at both sizes (ADR-0021); size 2, 4 for f32 and 8, 16 for u32 admitted, not by every type (shared 4-byte entry) |
| Fill | Gpu | f32 | 0.98 / 1.28 | 1.08 / 1.41 | 1.02 / 1.15 | 1.00 / 1.06 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7; size 2 for u32 admitted, not by every type (shared 4-byte entry) |
| Fill | Gpu | f64 | 1.06 / 1.10 | 0.87 / 0.68 | 0.83 / 0.57 | 0.76 / 0.28 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Fill | Gpu | u32 | 1.11 / 1.28 | 1.09 / 1.42 | 1.04 / 1.19 | 1.02 / 1.02 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7; size 2 for u32 admitted, not by every type (shared 4-byte entry) |
| Copy | CpuSimd128 | u32 | 1.34 / 1.06 | 1.39 / 2.06 | 1.43 / 2.27 | 1.38 / 2.17 | 8 | – | 64 KiB | all | 1.43x / 2.27x over size 1; smallest admitted size within 3% of the fastest |
| Copy | CpuSimd256 | u32 | – | – | – | – | 1 | – | 4 KiB | all | copies CpuSimd512: closest, 6.6% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Copy | CpuSimd512 | u32 | 1.34 / 1.03 | 1.31 / 1.07 | 1.09 / 1.09 | 1.35 / 1.09 | 1 | – | 4 KiB | all | closest, 6.6% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Copy | Gpu | u32 | 1.12 / 1.07 | 1.11 / 1.14 | 1.10 / 1.14 | 1.07 / 1.01 | 4 | – | – | – | 1.11x / 1.14x over size 1; smallest admitted size within 3% of the fastest |
| Reduce | CpuSimd128 | f32 | 1.08 / 1.19 | 1.16 / 1.31 | 1.26 / 1.39 | 1.17 / 1.43 | 16 | – | 64 KiB | performance | 1.17x / 1.17x over size 1; smallest admitted size within 3% of the fastest; performance cores, 1.58x / 1.57x over all threads; size 8 for f32 admitted, not by every type (shared 4-byte entry) |
| Reduce | CpuSimd128 | f64 | 1.07 / 0.99 | 1.17 / 1.07 | 1.03 / 1.05 | 1.16 / 0.99 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 3.67x / 1.22x over all threads |
| Reduce | CpuSimd128 | u32 | 1.16 / 1.10 | 1.24 / 1.11 | 1.35 / 1.09 | 1.37 / 1.17 | 16 | – | 64 KiB | performance | 1.17x / 1.17x over size 1; smallest admitted size within 3% of the fastest; performance cores, 1.58x / 1.57x over all threads; size 8 for f32 admitted, not by every type (shared 4-byte entry) |
| Reduce | CpuSimd256 | f32 | – | – | – | – | 8 | – | 64 KiB | all | copies CpuSimd512: 1.23x / 1.12x over size 1; smallest admitted size within 3% of the fastest; size 2, 4 for f32 admitted, not by every type (shared 4-byte entry) |
| Reduce | CpuSimd256 | f64 | – | – | – | – | 1 | – | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| Reduce | CpuSimd256 | u32 | – | – | – | – | 8 | – | 64 KiB | all | copies CpuSimd512: 1.23x / 1.12x over size 1; smallest admitted size within 3% of the fastest; size 2, 4 for f32 admitted, not by every type (shared 4-byte entry) |
| Reduce | CpuSimd512 | f32 | 1.28 / 1.21 | 1.43 / 1.31 | 1.52 / 1.33 | 1.45 / 1.31 | 8 | – | 64 KiB | all | 1.23x / 1.12x over size 1; smallest admitted size within 3% of the fastest; size 2, 4 for f32 admitted, not by every type (shared 4-byte entry) |
| Reduce | CpuSimd512 | f64 | 1.13 / 1.05 | 1.19 / 1.07 | 1.21 / 1.05 | 1.20 / 1.06 | 1 | – | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Reduce | CpuSimd512 | u32 | 1.12 / 0.99 | 1.17 / 1.00 | 1.23 / 1.12 | 1.22 / 1.10 | 8 | – | 64 KiB | all | 1.23x / 1.12x over size 1; smallest admitted size within 3% of the fastest; size 2, 4 for f32 admitted, not by every type (shared 4-byte entry) |
| Reduce | Gpu | f32 | 1.03 / 1.50 | 1.65 / 1.96 | 1.48 / 2.07 | 1.63 / 2.19 | 16 | – | – | – | closest, 6.7% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018); size 2 for u32 admitted, not by every type (shared 4-byte entry) |
| Reduce | Gpu | f64 | 1.05 / 1.39 | 1.36 / 1.60 | 1.34 / 1.57 | 1.29 / 1.65 | 4 | – | – | – | closest, 3.2% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Reduce | Gpu | u32 | 1.28 / 1.47 | 1.43 / 1.86 | 1.56 / 2.02 | 1.47 / 1.89 | 16 | – | – | – | closest, 6.7% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018); size 2 for u32 admitted, not by every type (shared 4-byte entry) |
| ScanTile | CpuSimd128 | u32 | 1.11 / 1.05 | 1.08 / 1.11 | 1.14 / 1.12 | 1.21 / 1.11 | 16 | – | 64 KiB | performance | 1.21x / 1.11x over size 1; smallest admitted size within 3% of the fastest; performance cores, 1.71x / 2.61x over all threads |
| ScanTile | CpuSimd256 | u32 | – | – | – | – | 8 | – | 64 KiB | all | copies CpuSimd512: 1.40x / 1.18x over size 1; smallest admitted size within 3% of the fastest |
| ScanTile | CpuSimd512 | u32 | 1.23 / 1.06 | 1.36 / 1.10 | 1.40 / 1.18 | 1.36 / 1.13 | 8 | – | 64 KiB | all | 1.40x / 1.18x over size 1; smallest admitted size within 3% of the fastest |
| ScanTile | Gpu | u32 | 1.12 / 1.48 | 1.56 / 1.82 | 1.53 / 1.85 | 1.51 / 1.88 | 8 | – | – | – | 1.53x / 1.85x over size 1; smallest admitted size within 3% of the fastest |
| SortDigits | CpuSimd128 | u32 | 1.01 / 1.00 | 0.99 / 0.97 | 0.97 / 1.00 | 0.97 / 1.00 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.57x / 1.13x over all threads |
| SortDigits | CpuSimd256 | u32 | – | – | – | – | 1 | – | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| SortDigits | CpuSimd512 | u32 | 1.00 / 1.01 | 1.00 / 1.01 | 1.00 / 1.01 | 0.99 / 1.01 | 1 | – | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| SortDigits | Gpu | u32 | 1.36 / 1.46 | 1.49 / 1.72 | 1.45 / 1.63 | 1.44 / 1.42 | 4 | – | – | – | 1.49x / 1.72x over size 1; smallest admitted size within 3% of the fastest |
| Gather | CpuSimd128 | f32 | 1.24 / 0.99 | 1.25 / 0.98 | 1.27 / 1.00 | 1.39 / 0.98 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.11x / 1.03x over all threads |
| Gather | CpuSimd128 | f64 | 1.04 / 1.00 | 1.10 / 1.05 | 1.20 / 1.03 | 1.14 / 1.00 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.63x / 1.00x over all threads |
| Gather | CpuSimd128 | u32 | 1.09 / 1.00 | 1.30 / 0.99 | 1.44 / 1.01 | 1.38 / 1.03 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.11x / 1.03x over all threads |
| Gather | CpuSimd256 | f32 | – | – | – | – | 1 | – | 4 KiB | all | copies CpuSimd512: closest, 6.8% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Gather | CpuSimd256 | f64 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: closest, 3.4% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Gather | CpuSimd256 | u32 | – | – | – | – | 1 | – | 4 KiB | all | copies CpuSimd512: closest, 6.8% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Gather | CpuSimd512 | f32 | 0.94 / 1.04 | 0.92 / 1.12 | 0.91 / 1.13 | 0.94 / 1.11 | 1 | – | 4 KiB | all | closest, 6.8% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Gather | CpuSimd512 | f64 | 1.01 / 0.93 | 1.08 / 1.02 | 1.22 / 0.98 | 1.19 / 0.99 | 1 | – | 16 KiB | all | closest, 3.4% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Gather | CpuSimd512 | u32 | 0.95 / 1.08 | 0.94 / 1.13 | 0.93 / 1.15 | 1.05 / 1.12 | 1 | – | 4 KiB | all | closest, 6.8% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| Gather | Gpu | f32 | 1.18 / 1.00 | 1.26 / 1.00 | 1.18 / 0.98 | 0.96 / 0.83 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Gather | Gpu | f64 | 1.00 / 1.00 | 0.96 / 1.00 | 0.90 / 0.86 | 0.84 / 0.54 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Gather | Gpu | u32 | 0.93 / 1.00 | 1.00 / 1.00 | 1.17 / 0.98 | 1.19 / 0.83 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| Pack | CpuSimd128 | f32 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| Pack | CpuSimd128 | f64 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| Pack | CpuSimd256 | f32 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: no kernel before M6/M9; measured in the M10 re-run |
| Pack | CpuSimd256 | f64 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: no kernel before M6/M9; measured in the M10 re-run |
| Pack | CpuSimd512 | f32 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| Pack | CpuSimd512 | f64 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| Pack | Gpu | f32 | – | – | – | – | 1 | – | – | – | no kernel before M6/M9; measured in the M10 re-run |
| Pack | Gpu | f64 | – | – | – | – | 1 | – | – | – | no kernel before M6/M9; measured in the M10 re-run |
| TopologyKeys | CpuSimd128 | u32 | 0.65 / 0.64 | 0.65 / 0.62 | 0.66 / 0.67 | 0.85 / 0.81 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.07x / 1.13x over all threads |
| TopologyKeys | CpuSimd256 | u32 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| TopologyKeys | CpuSimd512 | u32 | 0.61 / 0.84 | 0.61 / 0.87 | 0.62 / 0.88 | 0.62 / 0.88 | 1 | – | 16 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| TopologyKeys | Gpu | u32 | 0.77 / 0.75 | 0.75 / 0.75 | 0.65 / 0.65 | 0.62 / 0.60 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| PermutationInfo | CpuSimd128 | u32 | 0.76 / 0.77 | 0.86 / 0.87 | 0.88 / 0.85 | 0.87 / 0.82 | 1 | – | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.07x / 1.10x over all threads |
| PermutationInfo | CpuSimd256 | u32 | – | – | – | – | 16 | – | 4 KiB | all | copies CpuSimd512: 3.11x / 1.43x over size 1; smallest admitted size within 3% of the fastest |
| PermutationInfo | CpuSimd512 | u32 | 1.54 / 1.26 | 2.26 / 1.43 | 2.54 / 1.40 | 3.11 / 1.43 | 16 | – | 4 KiB | all | 3.11x / 1.43x over size 1; smallest admitted size within 3% of the fastest |
| PermutationInfo | Gpu | u32 | 0.72 / 0.54 | 0.76 / 0.54 | 0.76 / 0.51 | 0.69 / 0.45 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| EVector | CpuSimd128 | f32 | 1.06 / 1.02 | 1.07 / 1.03 | 1.13 / 1.06 | 1.38 / 1.24 | 16 | – | 64 KiB | all | 1.38x / 1.24x over size 1; smallest admitted size within 3% of the fastest |
| EVector | CpuSimd128 | f64 | 1.02 / 1.02 | 1.01 / 1.10 | 1.18 / 1.47 | 1.08 / 1.37 | 8 | – | 16 KiB | performance | 1.18x / 1.47x over size 1; smallest admitted size within 3% of the fastest; performance cores, 1.01x / 1.01x over all threads |
| EVector | CpuSimd256 | f32 | – | – | – | – | 1 | – | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| EVector | CpuSimd256 | f64 | – | – | – | – | 1 | – | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| EVector | CpuSimd512 | f32 | 1.03 / 0.96 | 1.05 / 0.98 | 1.05 / 0.98 | 0.98 / 0.95 | 1 | – | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| EVector | CpuSimd512 | f64 | 1.00 / 1.11 | 0.99 / 1.11 | 1.07 / 1.30 | 1.03 / 1.16 | 1 | – | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| EVector | Gpu | f32 | 0.97 / 0.96 | 0.79 / 0.79 | 0.55 / 0.53 | 0.57 / 0.56 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| EVector | Gpu | f64 | 0.88 / 0.90 | 0.47 / 0.44 | 0.22 / 0.17 | 0.21 / 0.15 | 1 | – | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| GeomFactors | CpuSimd128 | f32 | 1.68 / 1.57 | 2.45 / 2.83 | 2.23 / 2.24 | 1.93 / 2.09 | 4 | 4 | 4 KiB | all | closest, 5.0% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| GeomFactors | CpuSimd128 | f64 | 1.17 / 1.21 | 1.40 / 1.33 | 1.18 / 1.00 | 1.09 / 0.96 | 4 | 4 | 64 KiB | all | closest, 5.7% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| GeomFactors | CpuSimd256 | f32 | – | – | – | – | 16 | 16 | 64 KiB | all | copies CpuSimd512: 2.78x / 3.49x over size 1; smallest admitted size within 3% of the fastest |
| GeomFactors | CpuSimd256 | f64 | – | – | – | – | 16 | 16 | 4 KiB | all | copies CpuSimd512: 1.92x / 2.05x over size 1; smallest admitted size within 3% of the fastest |
| GeomFactors | CpuSimd512 | f32 | 1.81 / 1.81 | 2.41 / 2.77 | 2.74 / 3.10 | 2.78 / 3.49 | 16 | 16 | 64 KiB | all | 2.78x / 3.49x over size 1; smallest admitted size within 3% of the fastest |
| GeomFactors | CpuSimd512 | f64 | 1.53 / 1.58 | 1.78 / 1.95 | 1.80 / 1.96 | 1.92 / 2.05 | 16 | 16 | 4 KiB | all | 1.92x / 2.05x over size 1; smallest admitted size within 3% of the fastest |
| GeomFactors | Gpu | f32 | 0.98 / 0.99 | 0.80 / 0.83 | 0.21 / 0.21 | 0.26 / 0.25 | 1 | 16 | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| GeomFactors | Gpu | f64 | 1.00 / 1.01 | 0.54 / 0.57 | 0.04 / 0.04 | 0.02 / 0.03 | 1 | 16 | – | – | no size at least 10% faster than 1 at 10^6 and 10^7 |
| PullBack | CpuSimd128 | f32 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| PullBack | CpuSimd128 | f64 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| PullBack | CpuSimd256 | f32 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: no kernel before M6/M9; measured in the M10 re-run |
| PullBack | CpuSimd256 | f64 | – | – | – | – | 1 | – | 16 KiB | all | copies CpuSimd512: no kernel before M6/M9; measured in the M10 re-run |
| PullBack | CpuSimd512 | f32 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| PullBack | CpuSimd512 | f64 | – | – | – | – | 1 | – | 16 KiB | all | no kernel before M6/M9; measured in the M10 re-run |
| PullBack | Gpu | f32 | – | – | – | – | 1 | – | – | – | no kernel before M6/M9; measured in the M10 re-run |
| PullBack | Gpu | f64 | – | – | – | – | 1 | – | – | – | no kernel before M6/M9; measured in the M10 re-run |

### Per device

The speedups of each measured device, at 10^6 / 10^7 items.

| Family | Type | Class | Device | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Fill | f32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.02 / 1.58 | 1.11 / 4.79 | 1.03 / 5.74 | 1.04 / 5.95 |
| Fill | f32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.39 / 1.34 | 1.49 / 1.28 | 1.52 / 1.32 | 1.54 / 1.33 |
| Fill | f32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.28 / 1.43 | 1.10 / 1.85 | 0.96 / 1.89 | 0.87 / 2.03 |
| Fill | f32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.05 / 1.42 | 1.10 / 1.64 | 1.01 / 1.07 | 0.96 / 0.94 |
| Fill | f32 | Gpu | m3max metal (Apple M3 Max) | 0.90 / 1.16 | 1.05 / 1.21 | 1.04 / 1.23 (ran 4) | 1.04 / 1.20 (ran 4) |
| Fill | f64 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.01 / 1.69 | 0.96 / 4.26 | 1.00 / 4.84 | 0.92 / 4.54 |
| Fill | f64 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.11 / 1.11 | 1.18 / 1.14 | 1.15 / 1.14 | 1.19 / 1.14 |
| Fill | f64 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.21 / 1.03 | 1.14 / 1.03 | 1.15 / 1.01 | 1.15 / 1.03 |
| Fill | f64 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.06 / 1.10 | 0.87 / 0.68 | 0.83 / 0.57 | 0.76 / 0.28 |
| Fill | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.08 / 1.62 | 1.09 / 5.66 | 1.03 / 6.06 | 1.01 / 5.86 |
| Fill | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.27 / 1.29 | 1.44 / 1.34 | 1.44 / 1.36 | 1.45 / 1.36 |
| Fill | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.07 / 2.36 | 1.00 / 2.64 | 1.34 / 2.76 | 1.15 / 2.84 |
| Fill | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.07 / 1.42 | 1.09 / 1.64 | 1.00 / 1.08 | 0.96 / 0.93 |
| Fill | u32 | Gpu | m3max metal (Apple M3 Max) | 1.16 / 1.15 | 1.09 / 1.22 | 1.09 / 1.33 (ran 4) | 1.09 / 1.11 (ran 4) |
| Copy | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.16 / 1.35 | 1.14 / 4.51 | 1.16 / 5.46 | 1.11 / 4.72 |
| Copy | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.23 / 1.05 | 1.34 / 1.08 | 1.40 / 0.95 | 1.37 / 0.99 |
| Copy | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.34 / 1.03 | 1.31 / 1.07 | 1.09 / 1.09 | 1.35 / 1.09 |
| Copy | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.06 / 1.25 | 1.07 / 1.30 | 1.03 / 1.28 | 0.98 / 1.00 |
| Copy | u32 | Gpu | m3max metal (Apple M3 Max) | 1.19 / 0.92 | 1.16 / 1.00 | 1.17 / 1.01 (ran 4) | 1.17 / 1.01 (ran 4) |
| Reduce | f32 | CpuSimd128 | locust cpu (Neoverse-V2) | 0.98 / 0.97 | 1.00 / 1.02 | 1.07 / 1.01 | 0.92 / 1.09 |
| Reduce | f32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.20 / 1.45 | 1.35 / 1.69 | 1.48 / 1.91 | 1.48 / 1.87 |
| Reduce | f32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.28 / 1.21 | 1.43 / 1.31 | 1.52 / 1.33 | 1.45 / 1.31 |
| Reduce | f32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.07 / 1.39 | 1.36 / 1.78 | 1.39 / 2.04 | 1.35 / 2.30 |
| Reduce | f32 | Gpu | m3max metal (Apple M3 Max) | 0.99 / 1.61 | 2.02 / 2.16 | 1.59 / 2.10 (ran 4) | 1.97 / 2.09 (ran 4) |
| Reduce | f64 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.08 / 0.95 | 1.07 / 0.94 | 0.91 / 0.98 | 1.03 / 0.97 |
| Reduce | f64 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.07 / 1.04 | 1.28 / 1.22 | 1.17 / 1.12 | 1.30 / 1.00 |
| Reduce | f64 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.13 / 1.05 | 1.19 / 1.07 | 1.21 / 1.05 | 1.20 / 1.06 |
| Reduce | f64 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.05 / 1.39 | 1.36 / 1.60 | 1.34 / 1.57 | 1.29 / 1.65 |
| Reduce | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.09 / 0.97 | 1.20 / 0.92 | 1.24 / 0.95 | 1.18 / 0.93 |
| Reduce | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.24 / 1.24 | 1.29 / 1.33 | 1.47 / 1.26 | 1.60 / 1.47 |
| Reduce | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.12 / 0.99 | 1.17 / 1.00 | 1.23 / 1.12 | 1.22 / 1.10 |
| Reduce | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.08 / 1.39 | 1.33 / 1.79 | 1.41 / 2.01 | 1.36 / 2.38 |
| Reduce | u32 | Gpu | m3max metal (Apple M3 Max) | 1.51 / 1.56 | 1.55 / 1.92 | 1.72 / 2.02 (ran 4) | 1.59 / 1.50 (ran 4) |
| ScanTile | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.10 / 1.03 | 0.97 / 1.00 | 1.05 / 1.01 | 1.09 / 1.01 |
| ScanTile | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.12 / 1.07 | 1.20 / 1.23 | 1.23 / 1.24 | 1.33 / 1.22 |
| ScanTile | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.23 / 1.06 | 1.36 / 1.10 | 1.40 / 1.18 | 1.36 / 1.13 |
| ScanTile | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.06 / 1.50 | 1.60 / 1.98 | 1.54 / 2.04 | 1.49 / 2.09 |
| ScanTile | u32 | Gpu | m3max metal (Apple M3 Max) | 1.19 / 1.46 | 1.52 / 1.68 | 1.52 / 1.68 (ran 4) | 1.53 / 1.69 (ran 4) |
| SortDigits | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.05 / 0.99 | 1.01 / 0.94 | 1.01 / 1.00 | 0.98 / 1.01 |
| SortDigits | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 0.98 / 1.01 | 0.97 / 1.00 | 0.94 / 1.00 | 0.95 / 1.00 |
| SortDigits | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.00 / 1.01 | 1.00 / 1.01 | 1.00 / 1.01 | 0.99 / 1.01 |
| SortDigits | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.25 / 1.31 | 1.23 / 1.27 | 1.15 / 1.13 | 1.14 / 0.86 |
| SortDigits | u32 | Gpu | m3max metal (Apple M3 Max) | 1.49 / 1.62 | 1.81 / 2.34 | 1.81 / 2.34 (ran 4) | 1.83 / 2.35 (ran 4) |
| Gather | f32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.37 / 0.98 | 1.42 / 0.99 | 1.19 / 1.02 | 1.52 / 0.98 |
| Gather | f32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.10 / 1.02 | 1.23 / 0.98 | 1.30 / 0.98 | 1.30 / 1.02 |
| Gather | f32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 0.94 / 1.04 | 0.92 / 1.12 | 0.91 / 1.13 | 0.94 / 1.11 |
| Gather | f32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.98 / 1.00 | 0.98 / 0.99 | 0.97 / 0.96 | 0.95 / 0.69 |
| Gather | f32 | Gpu | m3max metal (Apple M3 Max) | 1.42 / 1.00 | 1.61 / 1.00 | 1.44 / 0.99 (ran 4) | 0.98 / 1.00 (ran 4) |
| Gather | f64 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.01 / 1.00 | 1.08 / 1.09 | 1.32 / 1.05 | 1.35 / 1.05 |
| Gather | f64 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.08 / 1.00 | 1.12 / 1.01 | 1.16 / 1.02 | 1.07 / 0.96 |
| Gather | f64 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.01 / 0.93 | 1.08 / 1.02 | 1.22 / 0.98 | 1.19 / 0.99 |
| Gather | f64 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.00 / 1.00 | 0.96 / 1.00 | 0.90 / 0.86 | 0.84 / 0.54 |
| Gather | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.13 / 1.00 | 1.57 / 0.99 | 1.90 / 1.02 | 1.62 / 1.05 |
| Gather | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.02 / 1.00 | 1.09 / 1.00 | 1.14 / 1.00 | 1.19 / 1.02 |
| Gather | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 0.95 / 1.08 | 0.94 / 1.13 | 0.93 / 1.15 | 1.05 / 1.12 |
| Gather | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.99 / 1.00 | 0.98 / 0.99 | 0.97 / 0.96 | 0.95 / 0.69 |
| Gather | u32 | Gpu | m3max metal (Apple M3 Max) | 0.87 / 1.01 | 1.02 / 1.00 | 1.41 / 1.00 (ran 4) | 1.48 / 1.00 (ran 4) |
| TopologyKeys | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 0.57 / 0.56 | 0.52 / 0.50 | 0.55 / 0.59 | 0.95 / 0.83 |
| TopologyKeys | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 0.77 / 0.72 | 0.79 / 0.77 | 0.78 / 0.77 | 0.76 / 0.79 |
| TopologyKeys | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 0.61 / 0.84 | 0.61 / 0.87 | 0.62 / 0.88 | 0.62 / 0.88 |
| TopologyKeys | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.79 / 0.74 | 0.79 / 0.74 | 0.58 / 0.56 | 0.53 / 0.48 |
| TopologyKeys | u32 | Gpu | m3max metal (Apple M3 Max) | 0.75 / 0.76 | 0.72 / 0.75 | 0.73 / 0.75 (ran 4) | 0.72 / 0.75 (ran 4) |
| PermutationInfo | u32 | CpuSimd128 | locust cpu (Neoverse-V2) | 0.58 / 0.81 | 0.65 / 0.86 | 0.73 / 0.88 | 0.66 / 0.85 |
| PermutationInfo | u32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 0.99 / 0.71 | 1.15 / 0.84 | 1.10 / 0.79 | 1.16 / 0.80 |
| PermutationInfo | u32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.54 / 1.26 | 2.26 / 1.43 | 2.54 / 1.40 | 3.11 / 1.43 |
| PermutationInfo | u32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.71 / 0.63 | 0.71 / 0.63 | 0.66 / 0.57 | 0.60 / 0.45 |
| PermutationInfo | u32 | Gpu | m3max metal (Apple M3 Max) | 0.74 / 0.46 | 0.82 / 0.46 | 0.88 / 0.46 (ran 4) | 0.79 / 0.45 (ran 4) |
| EVector | f32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.02 / 1.01 | 1.02 / 1.00 | 1.13 / 1.02 | 1.92 / 1.56 |
| EVector | f32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.08 / 1.02 | 1.13 / 1.06 | 1.13 / 1.09 | 0.98 / 0.97 |
| EVector | f32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.03 / 0.96 | 1.05 / 0.98 | 1.05 / 0.98 | 0.98 / 0.95 |
| EVector | f32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.95 / 0.97 | 0.64 / 0.66 | 0.32 / 0.29 | 0.34 / 0.33 |
| EVector | f32 | Gpu | m3max metal (Apple M3 Max) | 0.99 / 0.95 | 0.98 / 0.95 | 0.95 / 0.95 (ran 4) | 0.98 / 0.94 (ran 4) |
| EVector | f64 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.00 / 1.01 | 0.97 / 1.12 | 1.38 / 2.14 | 1.28 / 1.98 |
| EVector | f64 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.05 / 1.03 | 1.04 / 1.04 | 0.99 / 1.00 | 0.90 / 0.92 |
| EVector | f64 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.00 / 1.11 | 0.99 / 1.11 | 1.07 / 1.30 | 1.03 / 1.16 |
| EVector | f64 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.88 / 0.90 | 0.47 / 0.44 | 0.22 / 0.17 | 0.21 / 0.15 |
| GeomFactors | f32 | CpuSimd128 | locust cpu (Neoverse-V2) | 1.39 / 1.42 | 2.03 / 2.63 | 1.83 / 1.64 | 1.61 / 1.60 |
| GeomFactors | f32 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.87 / 1.71 | 2.84 / 2.99 | 2.49 / 3.01 | 2.35 / 2.68 |
| GeomFactors | f32 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.81 / 1.81 | 2.41 / 2.77 | 2.74 / 3.10 | 2.78 / 3.49 |
| GeomFactors | f32 | Gpu | locust cuda (NVIDIA GH200 480GB) | 0.98 / 0.99 | 0.90 / 0.89 | 0.06 / 0.05 | 0.10 / 0.08 |
| GeomFactors | f32 | Gpu | m3max metal (Apple M3 Max) | 0.98 / 0.99 | 0.71 / 0.78 | 0.71 / 0.78 (ran 4) | 0.71 / 0.78 (ran 4) |
| GeomFactors | f64 | CpuSimd128 | locust cpu (Neoverse-V2) | 0.94 / 0.82 | 1.13 / 0.96 | 1.02 / 0.79 | 1.08 / 0.75 |
| GeomFactors | f64 | CpuSimd128 | m3max cpu (Apple M3 Max) | 1.42 / 1.69 | 1.58 / 1.72 | 1.24 / 1.24 | 1.03 / 1.14 |
| GeomFactors | f64 | CpuSimd512 | kathleen cpu (Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz) | 1.53 / 1.58 | 1.78 / 1.95 | 1.80 / 1.96 | 1.92 / 2.05 |
| GeomFactors | f64 | Gpu | locust cuda (NVIDIA GH200 480GB) | 1.00 / 1.01 | 0.54 / 0.57 | 0.04 / 0.04 | 0.02 / 0.03 |

### Scalar kernels

CPU blocks and units of `KernelKind::Scalar` (vector size 1), from histogram (u32) and segmented reduce (f64) (ADR-0015, item 7; ADR-0017).

| Class | Type | Block | Units | Reason |
| --- | --- | ---: | --- | --- |
| CpuSimd128 | u32 | 64 KiB | performance | no size at least 10% faster than 1 at 10^6 and 10^7; performance cores, 1.06x / 1.05x over all threads |
| CpuSimd128 | f64 | 4 KiB | performance | closest, 4.2% slower: no admitted configuration within 3% of the fastest at both sizes (ADR-0018) |
| CpuSimd256 | u32 | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| CpuSimd256 | f64 | 64 KiB | all | copies CpuSimd512: no size at least 10% faster than 1 at 10^6 and 10^7 |
| CpuSimd512 | u32 | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |
| CpuSimd512 | f64 | 64 KiB | all | no size at least 10% faster than 1 at 10^6 and 10^7 |

<!-- END GENERATED -->

## M10: the four generic sets (ADR-0058)

From M10, `tetraloma-device/vector-policy.toml` holds four generic sets, `[Cpu]` and `[Gpu]` for
4- and 8-byte scalars, chosen to be good enough on every benchmark platform rather than best on
one (ADR-0058). The sections above are M3s's and stay as they were; the M3s policy is kept in
`tetraloma-bench/history/vector-policy-pre-m10.toml`.

- **Runs (M10 T7):** the candidate protocol (ADR-0057 item 3, ADR-0060 item 2): per entry only
  the configurations of `candidates::vector_candidates`, Pack and PullBack included, at 10^6
  and 10^7 items, five timed runs. Platforms: the Mac mini's CPU runtime (both unit settings)
  and Metal; Locust's Grace CPU and GH200, each idle before and after; one socket of a whole
  Kathleen node under `numactl --physcpubind=0-19 --membind=0` (ADR-0020). Details of each run
  are in docs/plans/M10.md (Deviations log, T7).
- **Rule (ADR-0058 item 4):** the members of an entry are its class's platforms and, for a
  shared 4-byte entry, each 4-byte type on each of them. A candidate is admitted if it is at
  least 10% faster than the baseline by the geometric mean over the members at both sizes; of
  the baseline and the admitted, those with r ≤ 1.25 on every member and size are kept (r: the
  time over the member's fastest candidate at that size), and the simplest within 3% of the
  smallest geometric mean of r is chosen. If none is kept, the admitted candidate with the
  smallest worst-case r is chosen and marked with it.

<!-- BEGIN GENERATED M10; do not edit -->

Written by `policy_report` from the `m10-vector-*.json` records with the generic rule (ADR-0058 item 4).

Records:

- kathleen cpu: Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz (commit 28d1121)
- locust cpu: Neoverse-V2 (commit a01b959)
- locust cuda: NVIDIA GH200 480GB (commit a01b959)
- macmini cpu: Apple M6 (commit a01b959)
- macmini metal: Apple M6 (commit a01b959)

Per entry of the four sets and platform of its class: the platform's best configuration (smallest geometric mean of r over its types and sizes), the generic choice, the platform's r for that choice (largest over its types and the sizes 10^6 and 10^7), and the reason. Admission at 1.1× over the baseline, bound r ≤ 1.25, simplest within 1.03×. 13 of 52 entries need the fallback (smallest worst case); 12 take the default (no data, or not used).

| kind | class | bytes | target backend | best | choice | r | reason |
| --- | --- | ---: | --- | --- | --- | ---: | --- |
| Fill | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 16, 64 KiB, performance | 1.00 | worst case r = 1.28: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Fill | Cpu | 4 | locust cpu | n = 16, 64 KiB, performance | n = 16, 64 KiB, performance | 1.05 | worst case r = 1.28: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Fill | Cpu | 4 | kathleen cpu | n = 16, 64 KiB, performance | n = 16, 64 KiB, performance | 1.28 | worst case r = 1.28: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Fill | Cpu | 8 | macmini cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, all | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Fill | Cpu | 8 | locust cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, all | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Fill | Cpu | 8 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, all | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Copy | Cpu | 4 | macmini cpu | n = 8, 64 KiB, all | n = 1, 64 KiB, all | 2.32 | worst case r = 2.32: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Copy | Cpu | 4 | locust cpu | n = 1, 4 KiB, all | n = 1, 64 KiB, all | 2.21 | worst case r = 2.32: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Copy | Cpu | 4 | kathleen cpu | n = 8, 64 KiB, all | n = 1, 64 KiB, all | 1.44 | worst case r = 2.32: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Copy | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu |
| Reduce | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 16, 64 KiB, performance | 1.00 | worst case r = 1.61: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Reduce | Cpu | 4 | locust cpu | n = 16, 64 KiB, performance | n = 16, 64 KiB, performance | 1.61 | worst case r = 1.61: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Reduce | Cpu | 4 | kathleen cpu | n = 8, 64 KiB, all | n = 16, 64 KiB, performance | 1.04 | worst case r = 1.61: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Reduce | Cpu | 8 | macmini cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Reduce | Cpu | 8 | locust cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Reduce | Cpu | 8 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| ScanTile | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 1, 64 KiB, performance | 2.28 | worst case r = 2.28: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| ScanTile | Cpu | 4 | locust cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | worst case r = 2.28: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| ScanTile | Cpu | 4 | kathleen cpu | n = 8, 64 KiB, all | n = 1, 64 KiB, performance | 1.37 | worst case r = 2.28: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| ScanTile | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu |
| SortDigits | Cpu | 4 | macmini cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| SortDigits | Cpu | 4 | locust cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| SortDigits | Cpu | 4 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| SortDigits | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu |
| Gather | Cpu | 4 | macmini cpu | n = 1, 4 KiB, all | n = 1, 64 KiB, performance | 1.10 | worst case r = 1.32: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Gather | Cpu | 4 | locust cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | worst case r = 1.32: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Gather | Cpu | 4 | kathleen cpu | n = 1, 4 KiB, all | n = 1, 64 KiB, performance | 1.32 | worst case r = 1.32: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Gather | Cpu | 8 | macmini cpu | n = 1, 16 KiB, all | n = 1, 64 KiB, performance | 1.11 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Gather | Cpu | 8 | locust cpu | n = 1, 16 KiB, all | n = 1, 64 KiB, performance | 1.05 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Gather | Cpu | 8 | kathleen cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Pack | Cpu | 4 | macmini cpu | n = 16, 16 KiB, all | n = 1, 16 KiB, all | 1.13 | worst case r = 2.44: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Pack | Cpu | 4 | locust cpu | n = 16, 16 KiB, all | n = 1, 16 KiB, all | 2.44 | worst case r = 2.44: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Pack | Cpu | 4 | kathleen cpu | n = 1, 4 KiB, all | n = 1, 16 KiB, all | 1.57 | worst case r = 2.44: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Pack | Cpu | 8 | macmini cpu | n = 16, 16 KiB, all | n = 16, 16 KiB, all | 1.04 | 1.40x / 1.34x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.007; worst r 1.04) |
| Pack | Cpu | 8 | locust cpu | n = 16, 16 KiB, all | n = 16, 16 KiB, all | 1.00 | 1.40x / 1.34x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.007; worst r 1.04) |
| Pack | Cpu | 8 | kathleen cpu | n = 16, 16 KiB, all | n = 16, 16 KiB, all | 1.00 | 1.40x / 1.34x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.007; worst r 1.04) |
| TopologyKeys | Cpu | 4 | macmini cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.03 | worst case r = 2.63: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| TopologyKeys | Cpu | 4 | locust cpu | n = 1, 16 KiB, all | n = 1, 64 KiB, performance | 2.63 | worst case r = 2.63: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| TopologyKeys | Cpu | 4 | kathleen cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | worst case r = 2.63: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| TopologyKeys | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu |
| PermutationInfo | Cpu | 4 | macmini cpu | n = 16, 4 KiB, all | n = 16, 4 KiB, all | 1.05 | 1.41x / 1.16x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.067; worst r 1.22) |
| PermutationInfo | Cpu | 4 | locust cpu | n = 1, 64 KiB, performance | n = 16, 4 KiB, all | 1.22 | 1.41x / 1.16x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.067; worst r 1.22) |
| PermutationInfo | Cpu | 4 | kathleen cpu | n = 16, 4 KiB, all | n = 16, 4 KiB, all | 1.00 | 1.41x / 1.16x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.067; worst r 1.22) |
| PermutationInfo | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu |
| EVector | Cpu | 4 | macmini cpu | n = 16, 64 KiB, all | n = 1, 64 KiB, all | 1.02 | worst case r = 1.50: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| EVector | Cpu | 4 | locust cpu | n = 16, 64 KiB, all | n = 1, 64 KiB, all | 1.50 | worst case r = 1.50: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| EVector | Cpu | 4 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, all | 1.01 | worst case r = 1.50: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| EVector | Cpu | 8 | macmini cpu | n = 1, 64 KiB, all | n = 8, 16 KiB, performance | 1.13 | 1.20x / 1.61x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.039; worst r 1.13) |
| EVector | Cpu | 8 | locust cpu | n = 8, 16 KiB, performance | n = 8, 16 KiB, performance | 1.00 | 1.20x / 1.61x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.039; worst r 1.13) |
| EVector | Cpu | 8 | kathleen cpu | n = 8, 16 KiB, performance | n = 8, 16 KiB, performance | 1.00 | 1.20x / 1.61x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.039; worst r 1.13) |
| GeomFactors | Cpu | 4 | macmini cpu | n = 4, tile 4, 4 KiB, all | n = 4, tile 4, 4 KiB, all | 1.00 | 3.65x / 3.23x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.059; worst r 1.24) |
| GeomFactors | Cpu | 4 | locust cpu | n = 4, tile 4, 4 KiB, all | n = 4, tile 4, 4 KiB, all | 1.01 | 3.65x / 3.23x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.059; worst r 1.24) |
| GeomFactors | Cpu | 4 | kathleen cpu | n = 16, tile 16, 64 KiB, all | n = 4, tile 4, 4 KiB, all | 1.24 | 3.65x / 3.23x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.059; worst r 1.24) |
| GeomFactors | Cpu | 8 | macmini cpu | n = 4, tile 4, 64 KiB, all | n = 16, tile 16, 4 KiB, all | 1.44 | worst case r = 1.44: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| GeomFactors | Cpu | 8 | locust cpu | n = 16, tile 16, 4 KiB, all | n = 16, tile 16, 4 KiB, all | 1.25 | worst case r = 1.44: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| GeomFactors | Cpu | 8 | kathleen cpu | n = 4, tile 4, 64 KiB, all | n = 16, tile 16, 4 KiB, all | 1.01 | worst case r = 1.44: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| PullBack | Cpu | 4 | macmini cpu | n = 4, 4 KiB, all | n = 4, 4 KiB, all | 1.01 | 7.45x / 3.88x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.021; worst r 1.12) |
| PullBack | Cpu | 4 | locust cpu | n = 4, 4 KiB, all | n = 4, 4 KiB, all | 1.00 | 7.45x / 3.88x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.021; worst r 1.12) |
| PullBack | Cpu | 4 | kathleen cpu | n = 4, 4 KiB, all | n = 4, 4 KiB, all | 1.12 | 7.45x / 3.88x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.021; worst r 1.12) |
| PullBack | Cpu | 8 | macmini cpu | n = 16, 16 KiB, all | n = 16, 4 KiB, all | 1.03 | worst case r = 1.31: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| PullBack | Cpu | 8 | locust cpu | n = 16, 4 KiB, all | n = 16, 4 KiB, all | 1.31 | worst case r = 1.31: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| PullBack | Cpu | 8 | kathleen cpu | n = 16, 16 KiB, all | n = 16, 4 KiB, all | 1.13 | worst case r = 1.31: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Scalar | Cpu | 4 | macmini cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Scalar | Cpu | 4 | locust cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Scalar | Cpu | 4 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Scalar | Cpu | 8 | macmini cpu | n = 1, 64 KiB, all | n = 1, 4 KiB, performance | 1.34 | worst case r = 1.34: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Scalar | Cpu | 8 | locust cpu | n = 1, 4 KiB, performance | n = 1, 4 KiB, performance | 1.00 | worst case r = 1.34: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Scalar | Cpu | 8 | kathleen cpu | n = 1, 4 KiB, performance | n = 1, 4 KiB, performance | 1.00 | worst case r = 1.34: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| Fill | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Fill | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Fill | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Copy | Gpu | 4 | macmini metal | n = 4 | n = 1 | 1.01 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Copy | Gpu | 4 | locust cuda | n = 4 | n = 1 | 1.24 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Copy | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu |
| Reduce | Gpu | 4 | macmini metal | n = 16 | n = 16 | 1.00 | 1.11x / 2.11x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.005; worst r 1.04) |
| Reduce | Gpu | 4 | locust cuda | n = 16 | n = 16 | 1.04 | 1.11x / 2.11x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.005; worst r 1.04) |
| Reduce | Gpu | 8 | locust cuda | n = 4 | n = 1 | 1.35 | worst case r = 1.35: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| ScanTile | Gpu | 4 | macmini metal | n = 8 | n = 8 | 1.00 | 1.58x / 1.77x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) |
| ScanTile | Gpu | 4 | locust cuda | n = 8 | n = 8 | 1.00 | 1.58x / 1.77x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) |
| ScanTile | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu |
| SortDigits | Gpu | 4 | macmini metal | n = 4 | n = 4 | 1.00 | 1.47x / 1.41x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) |
| SortDigits | Gpu | 4 | locust cuda | n = 4 | n = 4 | 1.00 | 1.47x / 1.41x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) |
| SortDigits | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu |
| Gather | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Gather | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Gather | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Pack | Gpu | 4 | macmini metal | n = 4 | n = 1 | 1.05 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Pack | Gpu | 4 | locust cuda | n = 4 | n = 1 | 1.22 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Pack | Gpu | 8 | locust cuda | n = 4 | n = 1 | 1.30 | worst case r = 1.30: no admitted candidate within 1.25 on every platform and size; the smallest worst case |
| TopologyKeys | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| TopologyKeys | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| TopologyKeys | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu |
| PermutationInfo | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| PermutationInfo | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| PermutationInfo | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu |
| EVector | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| EVector | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| EVector | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| GeomFactors | Gpu | 4 | macmini metal | n = 1, tile 16 | n = 1, tile 16 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| GeomFactors | Gpu | 4 | locust cuda | n = 1, tile 16 | n = 1, tile 16 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| GeomFactors | Gpu | 8 | locust cuda | n = 1, tile 16 | n = 1, tile 16 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| PullBack | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| PullBack | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| PullBack | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 |
| Scalar | Gpu | 4 | – | – | n = 1 | – | not used: no 4-byte type on Gpu |
| Scalar | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu |

<!-- END GENERATED M10 -->

## M10c: the Cpu set from interleaved grid runs (ADR-0065)

M10's `[Cpu]` set came from candidates timed one after the other, and 13 of its 52 entries fell
back. On the Grace CPU a candidate's time depended on when it ran, and the candidate sets missed
configurations that suit all three CPUs (ADR-0065, Problem). M10c re-derives `[Cpu]` from records
timed in interleaved rounds over a grid, and applies M10c's fallback to all four sets. M10's
section above stays as M10's rule wrote it; M10's policy is kept in
`tetraloma-bench/history/vector-policy-m10.toml`.

- **Grid (ADR-0065 item 2):** every `[Cpu]` entry with a type (13 four-byte, 8 eight-byte) at
  vector sizes 1, 4, 8 and 16, CPU blocks of 4, 16 and 64 KiB, and both unit settings where the
  device reports performance cores (the Mac mini), else all hardware threads; GeomFactors at tile
  4 up to size 4 and tile 16 above; Scalar at size 1. That is 24 configurations per entry on the
  Mac mini and 12 elsewhere (Scalar 6 and 3).
- **Protocol (ADR-0065 item 1):** `vector_sweep --grid` warms up, checks and calibrates every
  (member type, size, configuration) of an entry (at least 20 ms per batched run, ADR-0018). It
  then times five rounds, each with one batched run of every slot in an order shuffled from the
  process's seed. Each platform ran two processes one after the other, seeds 1 and 2
  (`cpu-vector-grid.sh`, deleted in M26). A configuration's time is the geometric mean of the two
  processes' medians.
- **Platforms and conditions (M10c T5):** the Mac mini's CPU runtime, on mains power with other
  applications closed. Its idle 1-minute load average is 6–8 (Microsoft Defender's daemons), and
  each process started below 9. GeomFactors at 10^7 was left out on the Mac (its working set does
  not fit 24 GB; M10c T4), so GeomFactors votes at 10^6 only there. Locust's Grace CPU, idle before
  and after; the first job's processes disagreed by up to 7.8× on whole entries, so it was
  repeated and only the repeat is committed. One socket of a whole Kathleen node (20 threads,
  `numactl --physcpubind=0-19 --membind=0`, ADR-0020). Details are in docs/plans/M10c.md
  (Deviations log, T4 and T5).
- **Rule (ADR-0058 item 4 with ADR-0065 items 3 and 4):** as M10's, with two changes. If no
  admitted configuration meets the bound r ≤ 1.25, the bound and the choice apply to all
  configurations. Only if none meets it is the admitted one with the smallest worst case taken,
  marked with its worst case and cause. A member without a time at a size (GeomFactors f32 and
  f64 at 10^7 on the Mac) is left out of that size's admission mean, r and the bound. `[Gpu]`
  entries are still decided from M10's records, but under the new fallback: Reduce 8B and Pack 8B
  move from n = 1 to n = 4.

### Observations

- **Two fallbacks instead of 13.** Only PermutationInfo 4B (worst r 1.2503 on Grace) and
  GeomFactors 4B (worst r 1.31 on Kathleen) miss the bound. Both are conflicts between the
  platforms' bests. On GeomFactors 4B the Mac and Grace prefer n = 4 at tile 4 and Kathleen n = 16
  at tile 16. With its 10^7 cell missing, the Mac votes at 10^6 only.
- **ScanTile 4B.** Under M10 it fell back to n = 1 with r = 2.28 on the Mac. Under M10c it takes
  n = 8 on the performance cores, worst r 1.07, at 1.46× / 1.35× over the baseline. Two things
  changed. M10's Mac candidates had n = 8 only on all threads, where the scan runs 4.4–5.6× slower
  than on the performance cores; the grid adds n = 8 on the performance cores. And Grace's n = 16
  at 10^6, 4.8× slower than n = 1 in M10's sequential run, is within 1.2× of it in the
  interleaved rounds.
- **The units on macOS.** On the Mac mini (2 Super, 4 Performance and 6 Efficiency cores; 12
  threads) the kernels with `sync_cube` run much faster on the performance cores than on all
  threads, at their best configuration of each setting. These are Reduce (3.7–10×), ScanTile
  (2.1–4.5×) and SortDigits (1.25–1.9×). The CPU runtime cannot pin threads on macOS
  (docs/cubecl-upstream.md, C25), so a cube's units also land on the efficiency cores, and each
  barrier waits for the slowest of them. Kernels without barriers that do more work per item
  prefer all threads: PullBack by 1.3–1.5×, GeomFactors by 1.3–1.4× (10^6) and Pack by 1.4× at
  10^7. The policy follows this split. Fill 4B, Reduce, ScanTile, PermutationInfo 4B and Gather 8B
  take the performance cores, and SortDigits, TopologyKeys and Scalar 4B keep their baseline's.
  The setting has no effect on Grace and Kathleen, which report no performance levels.
- **Noise between processes.** The median ratio of the two processes' medians is 1.02 on the
  Mac, 1.03 on Kathleen and 1.06 on Grace; the 90th percentiles are 1.13, 1.21 and 1.40. Grace's
  largest ratios are systematic between its two processes, not scattered: PullBack f64 at n = 8
  (3.5–9.1×) and GeomFactors f64 at 10^6 (about 3×). The other platforms show nothing like them.
  The geometric mean of the two processes weighs both runs equally. Neither PullBack 8B nor
  GeomFactors 8B falls back.
- **PullBack 4B at n = 8 and 16.** The pull-back's plan caps f32 at n = 4, so the grid's n = 8
  and n = 16 slots ran at n = 4 (`vector_size_ran`) on every platform: three slots of one launch
  per block and units, timed in different positions. The Mac mini's best, n = 8 at 4 KiB on all
  threads, is that n = 4 launch within the noise between slots; the choice, n = 4, is the launch
  that ran.

<!-- BEGIN GENERATED M10c; do not edit -->

Written by `policy_report` with the generic rule and M10c's fallback (ADR-0058 item 4, ADR-0065): `[Cpu]` entries from the `m10c-vector-cpu-*.json` grid records (a configuration's time the geometric mean of the two processes' medians), `[Gpu]` entries from the `m10-vector-*.json` records.

Records:

- kathleen cpu: Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz (commit c1747d9; seeds 1 and 2, 1080 records)
- locust cpu: Neoverse-V2 (commit c1747d9; seeds 1 and 2, 1080 records)
- locust cuda: NVIDIA GH200 480GB (commit a01b959)
- macmini cpu: Apple M6 (commit c1747d9; seeds 1 and 2, 2064 records)
- macmini metal: Apple M6 (commit a01b959)

### Noise between processes

Per Cpu platform, over every launch both processes timed (member type, size and configuration): the ratio of the larger to the smaller of the two medians; its median, 90th percentile (nearest rank) and maximum.

| target backend | launches | median | p90 | max |
| --- | ---: | ---: | ---: | ---: |
| kathleen cpu | 540 | 1.029 | 1.208 | 2.140 |
| locust cpu | 540 | 1.062 | 1.399 | 9.070 |
| macmini cpu | 1032 | 1.018 | 1.129 | 2.556 |

### Choices

Per entry of the four sets and platform of its class: the platform's best configuration (smallest geometric mean of r over its types and sizes), the generic choice, the platform's r for that choice (largest over its types and the sizes 10^6 and 10^7 it measured), the reason, and for a fallback its cause. Admission at 1.1× over the baseline, bound r ≤ 1.25, simplest within 1.03×; if no admitted configuration meets the bound, the bound and the choice apply to all configurations (3 entries). 2 of 52 entries need the fallback (smallest worst case); 12 take the default (no data, or not used).

| kind | class | bytes | target backend | best | choice | r | reason | cause |
| --- | --- | ---: | --- | --- | --- | ---: | --- | --- |
| Fill | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 8, 64 KiB, performance | 1.13 | 1.81x / 3.78x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.043; worst r 1.13) | – |
| Fill | Cpu | 4 | locust cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, performance | 1.06 | 1.81x / 3.78x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.043; worst r 1.13) | – |
| Fill | Cpu | 4 | kathleen cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, performance | 1.09 | 1.81x / 3.78x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.043; worst r 1.13) | – |
| Fill | Cpu | 8 | macmini cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, all | 1.13 | 1.25x / 1.83x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.029; worst r 1.13) | – |
| Fill | Cpu | 8 | locust cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, all | 1.05 | 1.25x / 1.83x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.029; worst r 1.13) | – |
| Fill | Cpu | 8 | kathleen cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, all | 1.00 | 1.25x / 1.83x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.029; worst r 1.13) | – |
| Copy | Cpu | 4 | macmini cpu | n = 16, 64 KiB, all | n = 16, 64 KiB, all | 1.11 | 1.72x / 1.98x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.018; worst r 1.11) | – |
| Copy | Cpu | 4 | locust cpu | n = 16, 64 KiB, all | n = 16, 64 KiB, all | 1.00 | 1.72x / 1.98x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.018; worst r 1.11) | – |
| Copy | Cpu | 4 | kathleen cpu | n = 16, 64 KiB, all | n = 16, 64 KiB, all | 1.00 | 1.72x / 1.98x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.018; worst r 1.11) | – |
| Copy | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu | – |
| Reduce | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 8, 64 KiB, performance | 1.18 | 1.47x / 1.54x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.049; worst r 1.24) | – |
| Reduce | Cpu | 4 | locust cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, performance | 1.24 | 1.47x / 1.54x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.049; worst r 1.24) | – |
| Reduce | Cpu | 4 | kathleen cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, performance | 1.07 | 1.47x / 1.54x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.049; worst r 1.24) | – |
| Reduce | Cpu | 8 | macmini cpu | n = 8, 64 KiB, performance | n = 8, 64 KiB, performance | 1.01 | 1.39x / 1.37x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.003; worst r 1.01) | – |
| Reduce | Cpu | 8 | locust cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, performance | 1.00 | 1.39x / 1.37x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.003; worst r 1.01) | – |
| Reduce | Cpu | 8 | kathleen cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, performance | 1.01 | 1.39x / 1.37x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.003; worst r 1.01) | – |
| ScanTile | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 8, 64 KiB, performance | 1.07 | 1.46x / 1.35x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.037; worst r 1.07) | – |
| ScanTile | Cpu | 4 | locust cpu | n = 4, 64 KiB, all | n = 8, 64 KiB, performance | 1.05 | 1.46x / 1.35x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.037; worst r 1.07) | – |
| ScanTile | Cpu | 4 | kathleen cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, performance | 1.07 | 1.46x / 1.35x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.037; worst r 1.07) | – |
| ScanTile | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu | – |
| SortDigits | Cpu | 4 | macmini cpu | n = 16, 64 KiB, performance | n = 1, 64 KiB, performance | 1.02 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| SortDigits | Cpu | 4 | locust cpu | n = 16, 64 KiB, all | n = 1, 64 KiB, performance | 1.10 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| SortDigits | Cpu | 4 | kathleen cpu | n = 8, 64 KiB, all | n = 1, 64 KiB, performance | 1.01 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| SortDigits | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu | – |
| Gather | Cpu | 4 | macmini cpu | n = 16, 64 KiB, all | n = 8, 16 KiB, all | 1.12 | 1.11x / 1.14x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.065; worst r 1.23) | – |
| Gather | Cpu | 4 | locust cpu | n = 16, 4 KiB, all | n = 8, 16 KiB, all | 1.23 | 1.11x / 1.14x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.065; worst r 1.23) | – |
| Gather | Cpu | 4 | kathleen cpu | n = 8, 64 KiB, all | n = 8, 16 KiB, all | 1.14 | 1.11x / 1.14x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.065; worst r 1.23) | – |
| Gather | Cpu | 8 | macmini cpu | n = 8, 64 KiB, performance | n = 4, 16 KiB, performance | 1.15 | 1.28x / 1.10x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.073; worst r 1.15) | – |
| Gather | Cpu | 8 | locust cpu | n = 16, 16 KiB, all | n = 4, 16 KiB, performance | 1.07 | 1.28x / 1.10x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.073; worst r 1.15) | – |
| Gather | Cpu | 8 | kathleen cpu | n = 8, 16 KiB, all | n = 4, 16 KiB, performance | 1.13 | 1.28x / 1.10x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.073; worst r 1.15) | – |
| Pack | Cpu | 4 | macmini cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, all | 1.07 | 1.15x / 1.25x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.071; worst r 1.14) | – |
| Pack | Cpu | 4 | locust cpu | n = 16, 64 KiB, all | n = 8, 64 KiB, all | 1.14 | 1.15x / 1.25x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.071; worst r 1.14) | – |
| Pack | Cpu | 4 | kathleen cpu | n = 16, 16 KiB, all | n = 8, 64 KiB, all | 1.14 | 1.15x / 1.25x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.071; worst r 1.14) | – |
| Pack | Cpu | 8 | macmini cpu | n = 8, 64 KiB, all | n = 16, 64 KiB, all | 1.05 | 1.11x / 1.37x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.038; worst r 1.11) | – |
| Pack | Cpu | 8 | locust cpu | n = 16, 64 KiB, all | n = 16, 64 KiB, all | 1.00 | 1.11x / 1.37x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.038; worst r 1.11) | – |
| Pack | Cpu | 8 | kathleen cpu | n = 16, 4 KiB, all | n = 16, 64 KiB, all | 1.11 | 1.11x / 1.37x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.038; worst r 1.11) | – |
| TopologyKeys | Cpu | 4 | macmini cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.18 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| TopologyKeys | Cpu | 4 | locust cpu | n = 1, 16 KiB, all | n = 1, 64 KiB, performance | 1.10 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| TopologyKeys | Cpu | 4 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| TopologyKeys | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu | – |
| PermutationInfo | Cpu | 4 | macmini cpu | n = 4, 64 KiB, performance | n = 16, 16 KiB, performance | 1.06 | worst case r = 1.2503: no admitted candidate within 1.25 on every platform and size; the smallest worst case | largest r 1.2503 on locust cpu (its best: n = 4, 64 KiB); the platforms' bests conflict (macmini cpu best n = 4, 64 KiB, performance; locust cpu best n = 4, 64 KiB; kathleen cpu best n = 16, 16 KiB), and no candidate is within 1.25 on all of them |
| PermutationInfo | Cpu | 4 | locust cpu | n = 4, 64 KiB, all | n = 16, 16 KiB, performance | 1.25 | worst case r = 1.2503: no admitted candidate within 1.25 on every platform and size; the smallest worst case | largest r 1.2503 on locust cpu (its best: n = 4, 64 KiB); the platforms' bests conflict (macmini cpu best n = 4, 64 KiB, performance; locust cpu best n = 4, 64 KiB; kathleen cpu best n = 16, 16 KiB), and no candidate is within 1.25 on all of them |
| PermutationInfo | Cpu | 4 | kathleen cpu | n = 16, 16 KiB, all | n = 16, 16 KiB, performance | 1.00 | worst case r = 1.2503: no admitted candidate within 1.25 on every platform and size; the smallest worst case | largest r 1.2503 on locust cpu (its best: n = 4, 64 KiB); the platforms' bests conflict (macmini cpu best n = 4, 64 KiB, performance; locust cpu best n = 4, 64 KiB; kathleen cpu best n = 16, 16 KiB), and no candidate is within 1.25 on all of them |
| PermutationInfo | Cpu | 8 | – | – | n = 1, 16 KiB, all | – | not used: no 8-byte type on Cpu | – |
| EVector | Cpu | 4 | macmini cpu | n = 8, 64 KiB, all | n = 16, 64 KiB, all | 1.04 | 1.17x / 1.16x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.033; worst r 1.10) | – |
| EVector | Cpu | 4 | locust cpu | n = 16, 64 KiB, all | n = 16, 64 KiB, all | 1.00 | 1.17x / 1.16x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.033; worst r 1.10) | – |
| EVector | Cpu | 4 | kathleen cpu | n = 4, 64 KiB, all | n = 16, 64 KiB, all | 1.10 | 1.17x / 1.16x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.033; worst r 1.10) | – |
| EVector | Cpu | 8 | macmini cpu | n = 4, 64 KiB, all | n = 8, 64 KiB, all | 1.02 | 1.28x / 1.55x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.009; worst r 1.02) | – |
| EVector | Cpu | 8 | locust cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, all | 1.01 | 1.28x / 1.55x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.009; worst r 1.02) | – |
| EVector | Cpu | 8 | kathleen cpu | n = 8, 64 KiB, all | n = 8, 64 KiB, all | 1.00 | 1.28x / 1.55x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.009; worst r 1.02) | – |
| GeomFactors | Cpu | 4 | macmini cpu | n = 4, tile 4, 16 KiB, all | n = 4, tile 4, 16 KiB, all | 1.00 | worst case r = 1.31: no admitted candidate within 1.25 on every platform and size; the smallest worst case | largest r 1.31 on kathleen cpu (its best: n = 16, tile 16, 16 KiB); the platforms' bests conflict (macmini cpu best n = 4, tile 4, 16 KiB, all; locust cpu best n = 4, tile 4, 64 KiB; kathleen cpu best n = 16, tile 16, 16 KiB), and no candidate is within 1.25 on all of them |
| GeomFactors | Cpu | 4 | locust cpu | n = 4, tile 4, 64 KiB, all | n = 4, tile 4, 16 KiB, all | 1.05 | worst case r = 1.31: no admitted candidate within 1.25 on every platform and size; the smallest worst case | largest r 1.31 on kathleen cpu (its best: n = 16, tile 16, 16 KiB); the platforms' bests conflict (macmini cpu best n = 4, tile 4, 16 KiB, all; locust cpu best n = 4, tile 4, 64 KiB; kathleen cpu best n = 16, tile 16, 16 KiB), and no candidate is within 1.25 on all of them |
| GeomFactors | Cpu | 4 | kathleen cpu | n = 16, tile 16, 16 KiB, all | n = 4, tile 4, 16 KiB, all | 1.31 | worst case r = 1.31: no admitted candidate within 1.25 on every platform and size; the smallest worst case | largest r 1.31 on kathleen cpu (its best: n = 16, tile 16, 16 KiB); the platforms' bests conflict (macmini cpu best n = 4, tile 4, 16 KiB, all; locust cpu best n = 4, tile 4, 64 KiB; kathleen cpu best n = 16, tile 16, 16 KiB), and no candidate is within 1.25 on all of them |
| GeomFactors | Cpu | 8 | macmini cpu | n = 4, tile 4, 64 KiB, all | n = 4, tile 4, 4 KiB, all | 1.04 | 1.63x / 1.70x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.051; worst r 1.09) | – |
| GeomFactors | Cpu | 8 | locust cpu | n = 4, tile 4, 4 KiB, all | n = 4, tile 4, 4 KiB, all | 1.05 | 1.63x / 1.70x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.051; worst r 1.09) | – |
| GeomFactors | Cpu | 8 | kathleen cpu | n = 16, tile 16, 64 KiB, all | n = 4, tile 4, 4 KiB, all | 1.09 | 1.63x / 1.70x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.051; worst r 1.09) | – |
| PullBack | Cpu | 4 | macmini cpu | n = 8, 4 KiB, all | n = 4, 4 KiB, all | 1.02 | 7.10x / 3.83x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.030; worst r 1.14) | – |
| PullBack | Cpu | 4 | locust cpu | n = 4, 4 KiB, all | n = 4, 4 KiB, all | 1.01 | 7.10x / 3.83x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.030; worst r 1.14) | – |
| PullBack | Cpu | 4 | kathleen cpu | n = 4, 4 KiB, all | n = 4, 4 KiB, all | 1.14 | 7.10x / 3.83x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.030; worst r 1.14) | – |
| PullBack | Cpu | 8 | macmini cpu | n = 8, 4 KiB, all | n = 16, 4 KiB, all | 1.05 | 3.75x / 2.51x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.099; worst r 1.17) | – |
| PullBack | Cpu | 8 | locust cpu | n = 4, 4 KiB, all | n = 16, 4 KiB, all | 1.17 | 3.75x / 2.51x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.099; worst r 1.17) | – |
| PullBack | Cpu | 8 | kathleen cpu | n = 8, 16 KiB, all | n = 16, 4 KiB, all | 1.15 | 3.75x / 2.51x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.099; worst r 1.17) | – |
| Scalar | Cpu | 4 | macmini cpu | n = 1, 64 KiB, performance | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Scalar | Cpu | 4 | locust cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Scalar | Cpu | 4 | kathleen cpu | n = 1, 64 KiB, all | n = 1, 64 KiB, performance | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Scalar | Cpu | 8 | macmini cpu | n = 1, 64 KiB, all | n = 1, 4 KiB, all | 1.03 | no admitted candidate within 1.25, so the bound and the choice apply to all candidates (ADR-0065): 1.03x / 1.14x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.044; worst r 1.19) | – |
| Scalar | Cpu | 8 | locust cpu | n = 1, 16 KiB, all | n = 1, 4 KiB, all | 1.19 | no admitted candidate within 1.25, so the bound and the choice apply to all candidates (ADR-0065): 1.03x / 1.14x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.044; worst r 1.19) | – |
| Scalar | Cpu | 8 | kathleen cpu | n = 1, 4 KiB, all | n = 1, 4 KiB, all | 1.04 | no admitted candidate within 1.25, so the bound and the choice apply to all candidates (ADR-0065): 1.03x / 1.14x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.044; worst r 1.19) | – |
| Fill | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Fill | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Fill | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Copy | Gpu | 4 | macmini metal | n = 4 | n = 1 | 1.01 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Copy | Gpu | 4 | locust cuda | n = 4 | n = 1 | 1.24 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Copy | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu | – |
| Reduce | Gpu | 4 | macmini metal | n = 16 | n = 16 | 1.00 | 1.11x / 2.11x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.005; worst r 1.04) | – |
| Reduce | Gpu | 4 | locust cuda | n = 16 | n = 16 | 1.04 | 1.11x / 2.11x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.005; worst r 1.04) | – |
| Reduce | Gpu | 8 | locust cuda | n = 4 | n = 4 | 1.06 | no admitted candidate within 1.25, so the bound and the choice apply to all candidates (ADR-0065): 0.94x / 1.35x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.032; worst r 1.06) | – |
| ScanTile | Gpu | 4 | macmini metal | n = 8 | n = 8 | 1.00 | 1.58x / 1.77x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) | – |
| ScanTile | Gpu | 4 | locust cuda | n = 8 | n = 8 | 1.00 | 1.58x / 1.77x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) | – |
| ScanTile | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu | – |
| SortDigits | Gpu | 4 | macmini metal | n = 4 | n = 4 | 1.00 | 1.47x / 1.41x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) | – |
| SortDigits | Gpu | 4 | locust cuda | n = 4 | n = 4 | 1.00 | 1.47x / 1.41x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) | – |
| SortDigits | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu | – |
| Gather | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Gather | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Gather | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Pack | Gpu | 4 | macmini metal | n = 4 | n = 1 | 1.05 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Pack | Gpu | 4 | locust cuda | n = 4 | n = 1 | 1.22 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Pack | Gpu | 8 | locust cuda | n = 4 | n = 4 | 1.00 | no admitted candidate within 1.25, so the bound and the choice apply to all candidates (ADR-0065): 1.07x / 1.30x over the baseline at 10^6 / 10^7 (geometric mean over the platforms); the simplest within 3% of the smallest geometric mean of r (1.000; worst r 1.00) | – |
| TopologyKeys | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| TopologyKeys | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| TopologyKeys | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu | – |
| PermutationInfo | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| PermutationInfo | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| PermutationInfo | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu | – |
| EVector | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| EVector | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| EVector | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| GeomFactors | Gpu | 4 | macmini metal | n = 1, tile 16 | n = 1, tile 16 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| GeomFactors | Gpu | 4 | locust cuda | n = 1, tile 16 | n = 1, tile 16 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| GeomFactors | Gpu | 8 | locust cuda | n = 1, tile 16 | n = 1, tile 16 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| PullBack | Gpu | 4 | macmini metal | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| PullBack | Gpu | 4 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| PullBack | Gpu | 8 | locust cuda | n = 1 | n = 1 | 1.00 | the baseline: no candidate at least 10% faster by the geometric mean over the platforms at 10^6 and 10^7 | – |
| Scalar | Gpu | 4 | – | – | n = 1 | – | not used: no 4-byte type on Gpu | – |
| Scalar | Gpu | 8 | – | – | n = 1 | – | not used: no 8-byte type on Gpu | – |

<!-- END GENERATED M10c -->

## M26: the Cpu set of the native backend (ADR-0106)

`[Cpu]` of `vector-policy.toml` now belongs to the native CPU backend (ADR-0092). It is chosen
from the native backend's own times. M10c's set, for CubeCL's CPU runtime, is kept in
`tetraloma-bench/history/vector-policy-m10c.toml`. `[Gpu]` is unchanged.

- **What was timed.** The 13 kinds of M10c and the five function kinds. Vector sizes 1, 4, 8 and
  16, blocks of 4, 16 and 64 KiB, and on the M3 Max all 16 threads or its 12 performance cores.
  The kinds that read or write tiled quadrature fields (GeomFactors, PullBack, FunctionEval,
  FunctionEvalComplex) were also timed with tiles of 4, 8 and 16 cells. 10^6 and 10^7 items.
- **How.** Five rounds in a random order, in each of two processes. Each timed run follows one
  untimed call of the same configuration. A vector size wider than the machine's registers runs as a
  narrower one, so it was timed once under the size that ran.
- **Items.** Cells for the mesh kinds; quadrature points for the function kinds, on P2 tetrahedra
  with the rule of degree 4 (`DofTransform`: N1curl of degree 2 on permuted vertices). PullBack is
  nine Newton iterations and then J, its pseudo-inverse and det J at the points found.
- **Rule.** M10c's rule chooses each entry. The baseline is vector size 1 with the block and units
  the kind had before M10, or for the function kinds 16 KiB and all threads. One tile serves all
  four tiled kinds of a scalar size: the one with the smallest geometric mean of the time over the
  fastest tile's, among those at most 1.25 times slower everywhere; within 3%, the smaller.
- **CubeCL CPU** ran every kind at M10c's policy in its own process. It has no say in the choice. Its
  records are older than the native ones, because M26 then removed that backend.

The records are `docs/perf/data/m26-cpu-vector-*.json` and `m26-cpu-cubecl-vector-*.json`, written
by `scripts/bench/m26-cpu.sh`. `cargo run -p tetraloma-bench --bin native_report` writes the tables.

### Conditions (M26)

The native records come from the clean commit `f3115e3`, measured on 2026-12-31 (#459). Those of
CubeCL CPU come from the clean commit `04ad3f3`, measured on 2026-12-29 on the same machines.

| Target | Machine | Grid | CubeCL CPU | Conditions |
| --- | --- | --- | --- | --- |
| m3max | Apple M3 Max, 16 threads (12 performance, 4 efficiency cores) | 2760 s, both processes | 193 s | mains power, no sleep; native: other applications closed, 94% idle before the start; CubeCL CPU: some background programs stayed open |
| locust | Grace (Neoverse-V2), 72 threads | 1331 s, both processes | 327 s | node idle before and after each job |
| kathleen | Xeon Gold 6248, one socket (20 threads, `numactl --physcpubind=0-19 --membind=0`) of a whole node | 4582 s and 4481 s, a job for each process | 412 s | whole nodes |

### Observations (M26)

- **Tiles.** f32 uses tiles of 16 cells and f64 tiles of 8. Both stay within 1.25 of the fastest tile
  everywhere: at most 1.08 and 1.11 times its time.
- **Choices.** Every entry but one is within 1.25 of the best configuration on every platform.
  `DofTransform` in f32 misses it by a hair (1.2501, on the M3 Max).
- **Against CubeCL CPU** the native backend takes 0.82 (M3 Max), 0.50 (Locust) and 0.46 (Kathleen) of
  the time in the geometric mean. It is slower in 70 of the 204 comparisons, and more than twice as
  slow in four: `Gather` in f64 (2.26), `ScanTile` in u32 (2.14) and `DofTransform` in f64 (2.01), all
  at 10^6 on the M3 Max, and `DofTransform` in f64 at 10^7 on Locust (2.13).
- **Slower in the mean** over platforms, types and sizes are `FunctionGather` (1.24), `DofTransform`
  (1.17), `PermutationInfo` (1.14), `EVector` (1.05) and `Gather` (1.01).

### Measured twice (M26)

The first native records, from `04ad3f3`, had two defects. Records and policy were therefore replaced
in #459.

- **Four slow kernels** were fixed only after those records (#456): `FunctionAccumulate`,
  `DofTransform`, `PermutationInfo` and `GeomFactors`. Times at 10^7 items, in ms:

  | Kernel | Platform | First records | These records | CubeCL CPU |
  | --- | --- | --- | --- | --- |
  | `FunctionAccumulate`, f64 | m3max | 1.72 | 0.82 | 0.83 |
  | `FunctionAccumulate`, f64 | locust | 0.39 | 0.18 | 0.19 |
  | `FunctionAccumulate`, f64 | kathleen | 2.67 | 1.24 | 0.90 |
  | `DofTransform`, f64 | m3max | 1.71 | 0.89 | 0.49 |
  | `DofTransform`, f64 | locust | 0.35 | 0.23 | 0.11 |
  | `DofTransform`, f64 | kathleen | 1.04 | 0.65 | 1.65 |
  | `PermutationInfo` | m3max | 17.2 | 9.3 | 6.1 |
  | `PermutationInfo` | locust | 2.4 | 1.3 | 2.3 |
  | `PermutationInfo` | kathleen | 8.6 | 9.0 | 9.0 |

  `GeomFactors` gains at high degrees, where all cells were one block ([high-order.md](high-order.md),
  M26).
- **The order of the runs.** The native backend reuses freed memory (ADR-0107). A run of
  `GeomFactors` at 10^6 items straight after one at 10^7 could get fresh memory instead and took 1.7
  to 3 times as long, so the shuffled order decided its median. The two processes differed by up to
  3.40. With one untimed call before every timed run they differ by at most 1.81.

<!-- BEGIN GENERATED M26; do not edit -->

### Platforms

| Row | Platform | Threads | Performance levels | Registers (bits) | Commit |
|---|---|---|---|---|---|
| Platform | m3max | 16 | 12 Performance, 4 Efficiency | 128 | f3115e3 |
| Platform | locust | 72 | not reported | 128 | f3115e3 |
| Platform | kathleen | 20 | not reported | 512 | f3115e3 |

Noise: the slower median of a configuration's two processes over the faster one.

| Row | Platform | Configurations | Median | 90% | Largest |
|---|---|---|---|---|---|
| Noise | kathleen | 1020 | 1.04 | 1.10 | 1.50 |
| Noise | locust | 588 | 1.03 | 1.14 | 1.81 |
| Noise | m3max | 1176 | 1.02 | 1.09 | 1.37 |

r is a time relative to the fastest candidate on the same platform, type and size. A row shows the largest r of the choice on its platform.

### Tile of quadrature fields

| Row | Bytes | Tile | Geometric mean | Largest | Chosen |
|---|---|---|---|---|---|
| Tile | 4 | 4 | 1.42 | 4.06 | no |
| Tile | 4 | 8 | 1.20 | 2.09 | no |
| Tile | 4 | 16 | 1.02 | 1.08 | yes |
| Tile | 8 | 4 | 1.22 | 2.15 | no |
| Tile | 8 | 8 | 1.02 | 1.11 | yes |
| Tile | 8 | 16 | 1.04 | 1.27 | no |

### Vector size, block and units

| Row | Kind | Bytes | Platform | Choice | Fastest there | r | Reason |
|---|---|---|---|---|---|---|---|
| Choice | Fill | 4 | m3max | n = 1, 4 KiB, all | n = 4, 4 KiB, all | 1.02 | within the bound only without the admission gain |
| Choice | Fill | 4 | locust | n = 1, 4 KiB, all | n = 4, 64 KiB, all | 1.22 | within the bound only without the admission gain |
| Choice | Fill | 4 | kathleen | n = 1, 4 KiB, all | n = 4, 4 KiB, all | 1.08 | within the bound only without the admission gain |
| Choice | Fill | 8 | m3max | n = 1, 64 KiB, all | n = 1, 16 KiB, all | 1.06 | geometric mean of r 1.05 |
| Choice | Fill | 8 | locust | n = 1, 64 KiB, all | n = 4, 64 KiB, all | 1.08 | geometric mean of r 1.05 |
| Choice | Fill | 8 | kathleen | n = 1, 64 KiB, all | n = 4, 4 KiB, all | 1.18 | geometric mean of r 1.05 |
| Choice | Copy | 4 | m3max | n = 1, 16 KiB, all | n = 4, 4 KiB, all | 1.18 | within the bound only without the admission gain |
| Choice | Copy | 4 | locust | n = 1, 16 KiB, all | n = 1, 64 KiB, all | 1.05 | within the bound only without the admission gain |
| Choice | Copy | 4 | kathleen | n = 1, 16 KiB, all | n = 4, 16 KiB, all | 1.16 | within the bound only without the admission gain |
| Choice | Reduce | 4 | m3max | n = 16, 16 KiB, all | n = 4, 64 KiB, all | 1.13 | geometric mean of r 1.04 |
| Choice | Reduce | 4 | locust | n = 16, 16 KiB, all | n = 4, 16 KiB, all | 1.02 | geometric mean of r 1.04 |
| Choice | Reduce | 4 | kathleen | n = 16, 16 KiB, all | n = 16, 4 KiB, all | 1.21 | geometric mean of r 1.04 |
| Choice | Reduce | 8 | m3max | n = 1, 4 KiB, all | n = 1, 16 KiB, all | 1.09 | within the bound only without the admission gain |
| Choice | Reduce | 8 | locust | n = 1, 4 KiB, all | n = 1, 64 KiB, all | 1.10 | within the bound only without the admission gain |
| Choice | Reduce | 8 | kathleen | n = 1, 4 KiB, all | n = 16, 4 KiB, all | 1.21 | within the bound only without the admission gain |
| Choice | ScanTile | 4 | m3max | n = 4, 4 KiB, performance | n = 1, 16 KiB, performance | 1.12 | within the bound only without the admission gain |
| Choice | ScanTile | 4 | locust | n = 4, 4 KiB, performance | n = 1, 64 KiB, all | 1.12 | within the bound only without the admission gain |
| Choice | ScanTile | 4 | kathleen | n = 4, 4 KiB, performance | n = 1, 4 KiB, all | 1.04 | within the bound only without the admission gain |
| Choice | SortDigits | 4 | m3max | n = 4, 64 KiB, performance | n = 4, 64 KiB, performance | 1.00 | within the bound only without the admission gain |
| Choice | SortDigits | 4 | locust | n = 4, 64 KiB, performance | n = 4, 64 KiB, all | 1.10 | within the bound only without the admission gain |
| Choice | SortDigits | 4 | kathleen | n = 4, 64 KiB, performance | n = 8, 4 KiB, all | 1.21 | within the bound only without the admission gain |
| Choice | Gather | 4 | m3max | n = 4, 16 KiB, all | n = 4, 64 KiB, performance | 1.06 | within the bound only without the admission gain |
| Choice | Gather | 4 | locust | n = 4, 16 KiB, all | n = 4, 64 KiB, all | 1.15 | within the bound only without the admission gain |
| Choice | Gather | 4 | kathleen | n = 4, 16 KiB, all | n = 8, 4 KiB, all | 1.05 | within the bound only without the admission gain |
| Choice | Gather | 8 | m3max | n = 1, 64 KiB, performance | n = 4, 16 KiB, performance | 1.07 | geometric mean of r 1.10 |
| Choice | Gather | 8 | locust | n = 1, 64 KiB, performance | n = 4, 16 KiB, all | 1.21 | geometric mean of r 1.10 |
| Choice | Gather | 8 | kathleen | n = 1, 64 KiB, performance | n = 4, 16 KiB, all | 1.17 | geometric mean of r 1.10 |
| Choice | Pack | 4 | m3max | n = 1, 4 KiB, all | n = 1, 4 KiB, all | 1.06 | within the bound only without the admission gain |
| Choice | Pack | 4 | locust | n = 1, 4 KiB, all | n = 1, 64 KiB, all | 1.10 | within the bound only without the admission gain |
| Choice | Pack | 4 | kathleen | n = 1, 4 KiB, all | n = 8, 16 KiB, all | 1.07 | within the bound only without the admission gain |
| Choice | Pack | 8 | m3max | n = 1, 16 KiB, all | n = 4, 64 KiB, performance | 1.10 | geometric mean of r 1.06 |
| Choice | Pack | 8 | locust | n = 1, 16 KiB, all | n = 1, 64 KiB, all | 1.05 | geometric mean of r 1.06 |
| Choice | Pack | 8 | kathleen | n = 1, 16 KiB, all | n = 4, 4 KiB, all | 1.18 | geometric mean of r 1.06 |
| Choice | TopologyKeys | 4 | m3max | n = 16, 4 KiB, performance | n = 4, 4 KiB, performance | 1.01 | geometric mean of r 1.02 |
| Choice | TopologyKeys | 4 | locust | n = 16, 4 KiB, performance | n = 4, 16 KiB, all | 1.06 | geometric mean of r 1.02 |
| Choice | TopologyKeys | 4 | kathleen | n = 16, 4 KiB, performance | n = 16, 16 KiB, all | 1.01 | geometric mean of r 1.02 |
| Choice | PermutationInfo | 4 | m3max | n = 4, 4 KiB, performance | n = 4, 16 KiB, performance | 1.04 | geometric mean of r 1.01 |
| Choice | PermutationInfo | 4 | locust | n = 4, 4 KiB, performance | n = 4, 4 KiB, all | 1.00 | geometric mean of r 1.01 |
| Choice | PermutationInfo | 4 | kathleen | n = 4, 4 KiB, performance | n = 16, 4 KiB, all | 1.01 | geometric mean of r 1.01 |
| Choice | EVector | 4 | m3max | n = 1, 4 KiB, performance | n = 1, 4 KiB, performance | 1.00 | geometric mean of r 1.01 |
| Choice | EVector | 4 | locust | n = 1, 4 KiB, performance | n = 4, 16 KiB, all | 1.07 | geometric mean of r 1.01 |
| Choice | EVector | 4 | kathleen | n = 1, 4 KiB, performance | n = 16, 4 KiB, all | 1.00 | geometric mean of r 1.01 |
| Choice | EVector | 8 | m3max | n = 1, 4 KiB, all | n = 4, 4 KiB, performance | 1.08 | within the bound only without the admission gain |
| Choice | EVector | 8 | locust | n = 1, 4 KiB, all | n = 4, 16 KiB, all | 1.05 | within the bound only without the admission gain |
| Choice | EVector | 8 | kathleen | n = 1, 4 KiB, all | n = 1, 4 KiB, all | 1.00 | within the bound only without the admission gain |
| Choice | GeomFactors | 4 | m3max | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 64 KiB, performance | 1.04 | geometric mean of r 1.02 |
| Choice | GeomFactors | 4 | locust | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 16 KiB, all | 1.03 | geometric mean of r 1.02 |
| Choice | GeomFactors | 4 | kathleen | n = 16, tile 16, 4 KiB, performance | n = 16, tile 16, 64 KiB, all | 1.01 | geometric mean of r 1.02 |
| Choice | GeomFactors | 8 | m3max | n = 8, tile 8, 4 KiB, performance | n = 4, tile 8, 16 KiB, performance | 1.03 | geometric mean of r 1.02 |
| Choice | GeomFactors | 8 | locust | n = 8, tile 8, 4 KiB, performance | n = 4, tile 8, 64 KiB, all | 1.07 | geometric mean of r 1.02 |
| Choice | GeomFactors | 8 | kathleen | n = 8, tile 8, 4 KiB, performance | n = 8, tile 8, 64 KiB, all | 1.01 | geometric mean of r 1.02 |
| Choice | PullBack | 4 | m3max | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 16 KiB, performance | 1.05 | geometric mean of r 1.04 |
| Choice | PullBack | 4 | locust | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 16 KiB, all | 1.06 | geometric mean of r 1.04 |
| Choice | PullBack | 4 | kathleen | n = 16, tile 16, 4 KiB, performance | n = 16, tile 16, 64 KiB, all | 1.04 | geometric mean of r 1.04 |
| Choice | PullBack | 8 | m3max | n = 8, tile 8, 16 KiB, performance | n = 4, tile 8, 64 KiB, performance | 1.01 | geometric mean of r 1.01 |
| Choice | PullBack | 8 | locust | n = 8, tile 8, 16 KiB, performance | n = 4, tile 8, 64 KiB, all | 1.06 | geometric mean of r 1.01 |
| Choice | PullBack | 8 | kathleen | n = 8, tile 8, 16 KiB, performance | n = 8, tile 8, 64 KiB, all | 1.02 | geometric mean of r 1.01 |
| Choice | Scalar | 4 | m3max | n = 1, 64 KiB, performance | n = 1, 16 KiB, performance | 1.17 | geometric mean of r 1.04 |
| Choice | Scalar | 4 | locust | n = 1, 64 KiB, performance | n = 1, 64 KiB, all | 1.00 | geometric mean of r 1.04 |
| Choice | Scalar | 4 | kathleen | n = 1, 64 KiB, performance | n = 1, 64 KiB, all | 1.07 | geometric mean of r 1.04 |
| Choice | Scalar | 8 | m3max | n = 1, 4 KiB, performance | n = 1, 4 KiB, performance | 1.12 | geometric mean of r 1.03 |
| Choice | Scalar | 8 | locust | n = 1, 4 KiB, performance | n = 1, 4 KiB, all | 1.04 | geometric mean of r 1.03 |
| Choice | Scalar | 8 | kathleen | n = 1, 4 KiB, performance | n = 1, 4 KiB, all | 1.00 | geometric mean of r 1.03 |
| Choice | FunctionGather | 4 | m3max | n = 1, 4 KiB, performance | n = 1, 16 KiB, performance | 1.13 | within the bound only without the admission gain |
| Choice | FunctionGather | 4 | locust | n = 1, 4 KiB, performance | n = 4, 4 KiB, all | 1.10 | within the bound only without the admission gain |
| Choice | FunctionGather | 4 | kathleen | n = 1, 4 KiB, performance | n = 4, 4 KiB, all | 1.06 | within the bound only without the admission gain |
| Choice | FunctionGather | 8 | m3max | n = 1, 16 KiB, performance | n = 1, 16 KiB, performance | 1.11 | within the bound only without the admission gain |
| Choice | FunctionGather | 8 | locust | n = 1, 16 KiB, performance | n = 1, 16 KiB, all | 1.04 | within the bound only without the admission gain |
| Choice | FunctionGather | 8 | kathleen | n = 1, 16 KiB, performance | n = 4, 16 KiB, all | 1.08 | within the bound only without the admission gain |
| Choice | DofTransform | 4 | m3max | n = 16, 16 KiB, all | n = 4, 4 KiB, all | 1.2501 | worst case: no candidate within 1.25 everywhere; smallest is 1.2501 |
| Choice | DofTransform | 4 | locust | n = 16, 16 KiB, all | n = 4, 16 KiB, all | 1.00 | worst case: no candidate within 1.25 everywhere; smallest is 1.2501 |
| Choice | DofTransform | 4 | kathleen | n = 16, 16 KiB, all | n = 16, 16 KiB, all | 1.00 | worst case: no candidate within 1.25 everywhere; smallest is 1.2501 |
| Choice | DofTransform | 8 | m3max | n = 8, 16 KiB, all | n = 4, 16 KiB, performance | 1.14 | geometric mean of r 1.04 |
| Choice | DofTransform | 8 | locust | n = 8, 16 KiB, all | n = 4, 4 KiB, all | 1.07 | geometric mean of r 1.04 |
| Choice | DofTransform | 8 | kathleen | n = 8, 16 KiB, all | n = 16, 16 KiB, all | 1.00 | geometric mean of r 1.04 |
| Choice | FunctionEval | 4 | m3max | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 4 KiB, performance | 1.01 | geometric mean of r 1.03 |
| Choice | FunctionEval | 4 | locust | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 4 KiB, all | 1.13 | geometric mean of r 1.03 |
| Choice | FunctionEval | 4 | kathleen | n = 16, tile 16, 4 KiB, performance | n = 16, tile 16, 16 KiB, all | 1.07 | geometric mean of r 1.03 |
| Choice | FunctionEval | 8 | m3max | n = 8, tile 8, 16 KiB, performance | n = 4, tile 8, 4 KiB, performance | 1.02 | geometric mean of r 1.05 |
| Choice | FunctionEval | 8 | locust | n = 8, tile 8, 16 KiB, performance | n = 4, tile 8, 64 KiB, all | 1.16 | geometric mean of r 1.05 |
| Choice | FunctionEval | 8 | kathleen | n = 8, tile 8, 16 KiB, performance | n = 8, tile 8, 4 KiB, all | 1.01 | geometric mean of r 1.05 |
| Choice | FunctionEvalComplex | 4 | m3max | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 16 KiB, performance | 1.01 | geometric mean of r 1.02 |
| Choice | FunctionEvalComplex | 4 | locust | n = 16, tile 16, 4 KiB, performance | n = 4, tile 16, 4 KiB, all | 1.13 | geometric mean of r 1.02 |
| Choice | FunctionEvalComplex | 4 | kathleen | n = 16, tile 16, 4 KiB, performance | n = 16, tile 16, 4 KiB, all | 1.00 | geometric mean of r 1.02 |
| Choice | FunctionEvalComplex | 8 | m3max | n = 8, tile 8, 16 KiB, performance | n = 4, tile 8, 4 KiB, performance | 1.03 | geometric mean of r 1.05 |
| Choice | FunctionEvalComplex | 8 | locust | n = 8, tile 8, 16 KiB, performance | n = 4, tile 8, 64 KiB, all | 1.25 | geometric mean of r 1.05 |
| Choice | FunctionEvalComplex | 8 | kathleen | n = 8, tile 8, 16 KiB, performance | n = 8, tile 8, 4 KiB, all | 1.01 | geometric mean of r 1.05 |
| Choice | FunctionAccumulate | 4 | m3max | n = 1, 4 KiB, all | n = 4, 4 KiB, performance | 1.06 | geometric mean of r 1.02 |
| Choice | FunctionAccumulate | 4 | locust | n = 1, 4 KiB, all | n = 4, 4 KiB, all | 1.01 | geometric mean of r 1.02 |
| Choice | FunctionAccumulate | 4 | kathleen | n = 1, 4 KiB, all | n = 1, 4 KiB, all | 1.01 | geometric mean of r 1.02 |
| Choice | FunctionAccumulate | 8 | m3max | n = 1, 4 KiB, performance | n = 4, 4 KiB, performance | 1.00 | geometric mean of r 1.02 |
| Choice | FunctionAccumulate | 8 | locust | n = 1, 4 KiB, performance | n = 4, 4 KiB, all | 1.01 | geometric mean of r 1.02 |
| Choice | FunctionAccumulate | 8 | kathleen | n = 1, 4 KiB, performance | n = 4, 4 KiB, all | 1.08 | geometric mean of r 1.02 |

### Against CubeCL CPU at its M10c policy

| Row | Kind | Type | Platform | Items | Native (ms) | CubeCL (ms) | CubeCL / native |
|---|---|---|---|---|---|---|---|
| CubeCL | Fill | f32 | m3max | 10^6 | 0.066 | 0.053 | 0.80 |
| CubeCL | Fill | f32 | m3max | 10^7 | 0.388 | 0.342 | 0.88 |
| CubeCL | Fill | f64 | m3max | 10^6 | 0.102 | 0.078 | 0.77 |
| CubeCL | Fill | f64 | m3max | 10^7 | 0.709 | 0.703 | 0.99 |
| CubeCL | Fill | u32 | m3max | 10^6 | 0.067 | 0.059 | 0.88 |
| CubeCL | Fill | u32 | m3max | 10^7 | 0.394 | 0.342 | 0.87 |
| CubeCL | Fill | f32 | locust | 10^6 | 0.045 | 0.113 | 2.53 |
| CubeCL | Fill | f32 | locust | 10^7 | 0.051 | 0.051 | 1.01 |
| CubeCL | Fill | f64 | locust | 10^6 | 0.038 | 0.043 | 1.12 |
| CubeCL | Fill | f64 | locust | 10^7 | 0.101 | 0.144 | 1.42 |
| CubeCL | Fill | u32 | locust | 10^6 | 0.044 | 0.042 | 0.96 |
| CubeCL | Fill | u32 | locust | 10^7 | 0.051 | 0.050 | 0.99 |
| CubeCL | Fill | f32 | kathleen | 10^6 | 0.035 | 0.044 | 1.25 |
| CubeCL | Fill | f32 | kathleen | 10^7 | 0.217 | 0.276 | 1.27 |
| CubeCL | Fill | f64 | kathleen | 10^6 | 0.065 | 0.079 | 1.20 |
| CubeCL | Fill | f64 | kathleen | 10^7 | 1.260 | 1.329 | 1.06 |
| CubeCL | Fill | u32 | kathleen | 10^6 | 0.034 | 0.057 | 1.64 |
| CubeCL | Fill | u32 | kathleen | 10^7 | 0.246 | 0.280 | 1.14 |
| CubeCL | Copy | u32 | m3max | 10^6 | 0.077 | 0.052 | 0.67 |
| CubeCL | Copy | u32 | m3max | 10^7 | 0.416 | 0.649 | 1.56 |
| CubeCL | Copy | u32 | locust | 10^6 | 0.042 | 0.103 | 2.47 |
| CubeCL | Copy | u32 | locust | 10^7 | 0.076 | 0.063 | 0.82 |
| CubeCL | Copy | u32 | kathleen | 10^6 | 0.050 | 0.082 | 1.64 |
| CubeCL | Copy | u32 | kathleen | 10^7 | 0.764 | 1.056 | 1.38 |
| CubeCL | Reduce | f32 | m3max | 10^6 | 0.081 | 0.121 | 1.50 |
| CubeCL | Reduce | f32 | m3max | 10^7 | 0.538 | 0.724 | 1.35 |
| CubeCL | Reduce | f64 | m3max | 10^6 | 0.106 | 0.176 | 1.66 |
| CubeCL | Reduce | f64 | m3max | 10^7 | 0.807 | 1.739 | 2.15 |
| CubeCL | Reduce | u32 | m3max | 10^6 | 0.076 | 0.184 | 2.42 |
| CubeCL | Reduce | u32 | m3max | 10^7 | 0.441 | 0.784 | 1.78 |
| CubeCL | Reduce | f32 | locust | 10^6 | 0.049 | 0.240 | 4.89 |
| CubeCL | Reduce | f32 | locust | 10^7 | 0.139 | 4.057 | 29.13 |
| CubeCL | Reduce | f64 | locust | 10^6 | 0.062 | 1.160 | 18.69 |
| CubeCL | Reduce | f64 | locust | 10^7 | 0.177 | 7.211 | 40.64 |
| CubeCL | Reduce | u32 | locust | 10^6 | 0.056 | 0.377 | 6.78 |
| CubeCL | Reduce | u32 | locust | 10^7 | 0.153 | 4.072 | 26.67 |
| CubeCL | Reduce | f32 | kathleen | 10^6 | 0.062 | 0.382 | 6.16 |
| CubeCL | Reduce | f32 | kathleen | 10^7 | 0.487 | 2.573 | 5.28 |
| CubeCL | Reduce | f64 | kathleen | 10^6 | 0.088 | 0.589 | 6.70 |
| CubeCL | Reduce | f64 | kathleen | 10^7 | 0.850 | 5.746 | 6.76 |
| CubeCL | Reduce | u32 | kathleen | 10^6 | 0.076 | 0.370 | 4.85 |
| CubeCL | Reduce | u32 | kathleen | 10^7 | 0.438 | 2.627 | 6.00 |
| CubeCL | ScanTile | u32 | m3max | 10^6 | 1.427 | 0.667 | 0.47 |
| CubeCL | ScanTile | u32 | m3max | 10^7 | 7.077 | 3.842 | 0.54 |
| CubeCL | ScanTile | u32 | locust | 10^6 | 0.353 | 1.375 | 3.90 |
| CubeCL | ScanTile | u32 | locust | 10^7 | 1.592 | 21.375 | 13.43 |
| CubeCL | ScanTile | u32 | kathleen | 10^6 | 0.970 | 2.021 | 2.08 |
| CubeCL | ScanTile | u32 | kathleen | 10^7 | 7.886 | 17.127 | 2.17 |
| CubeCL | SortDigits | u32 | m3max | 10^6 | 9.389 | 27.980 | 2.98 |
| CubeCL | SortDigits | u32 | m3max | 10^7 | 189.194 | 225.754 | 1.19 |
| CubeCL | SortDigits | u32 | locust | 10^6 | 4.141 | 24.407 | 5.89 |
| CubeCL | SortDigits | u32 | locust | 10^7 | 33.109 | 223.466 | 6.75 |
| CubeCL | SortDigits | u32 | kathleen | 10^6 | 15.717 | 127.034 | 8.08 |
| CubeCL | SortDigits | u32 | kathleen | 10^7 | 183.387 | 1179.755 | 6.43 |
| CubeCL | Gather | f32 | m3max | 10^6 | 0.235 | 0.170 | 0.72 |
| CubeCL | Gather | f32 | m3max | 10^7 | 8.255 | 8.099 | 0.98 |
| CubeCL | Gather | f64 | m3max | 10^6 | 0.254 | 0.112 | 0.44 |
| CubeCL | Gather | f64 | m3max | 10^7 | 10.133 | 12.129 | 1.20 |
| CubeCL | Gather | u32 | m3max | 10^6 | 0.231 | 0.209 | 0.91 |
| CubeCL | Gather | u32 | m3max | 10^7 | 8.290 | 8.249 | 1.00 |
| CubeCL | Gather | f32 | locust | 10^6 | 0.098 | 0.119 | 1.21 |
| CubeCL | Gather | f32 | locust | 10^7 | 0.620 | 0.582 | 0.94 |
| CubeCL | Gather | f64 | locust | 10^6 | 0.107 | 0.138 | 1.29 |
| CubeCL | Gather | f64 | locust | 10^7 | 0.944 | 0.712 | 0.75 |
| CubeCL | Gather | u32 | locust | 10^6 | 0.102 | 0.079 | 0.78 |
| CubeCL | Gather | u32 | locust | 10^7 | 0.594 | 0.611 | 1.03 |
| CubeCL | Gather | f32 | kathleen | 10^6 | 0.168 | 0.223 | 1.33 |
| CubeCL | Gather | f32 | kathleen | 10^7 | 3.611 | 4.585 | 1.27 |
| CubeCL | Gather | f64 | kathleen | 10^6 | 0.259 | 0.253 | 0.97 |
| CubeCL | Gather | f64 | kathleen | 10^7 | 6.235 | 7.902 | 1.27 |
| CubeCL | Gather | u32 | kathleen | 10^6 | 0.168 | 0.166 | 0.99 |
| CubeCL | Gather | u32 | kathleen | 10^7 | 3.708 | 5.087 | 1.37 |
| CubeCL | Pack | f32 | m3max | 10^6 | 0.122 | 0.348 | 2.86 |
| CubeCL | Pack | f32 | m3max | 10^7 | 3.432 | 4.037 | 1.18 |
| CubeCL | Pack | f64 | m3max | 10^6 | 0.224 | 0.456 | 2.04 |
| CubeCL | Pack | f64 | m3max | 10^7 | 4.778 | 8.611 | 1.80 |
| CubeCL | Pack | f32 | locust | 10^6 | 0.062 | 0.176 | 2.82 |
| CubeCL | Pack | f32 | locust | 10^7 | 0.281 | 0.630 | 2.24 |
| CubeCL | Pack | f64 | locust | 10^6 | 0.068 | 0.101 | 1.49 |
| CubeCL | Pack | f64 | locust | 10^7 | 0.533 | 0.972 | 1.82 |
| CubeCL | Pack | f32 | kathleen | 10^6 | 0.114 | 0.402 | 3.54 |
| CubeCL | Pack | f32 | kathleen | 10^7 | 2.029 | 6.716 | 3.31 |
| CubeCL | Pack | f64 | kathleen | 10^6 | 0.126 | 0.998 | 7.93 |
| CubeCL | Pack | f64 | kathleen | 10^7 | 3.573 | 12.217 | 3.42 |
| CubeCL | TopologyKeys | u32 | m3max | 10^6 | 1.979 | 1.926 | 0.97 |
| CubeCL | TopologyKeys | u32 | m3max | 10^7 | 19.126 | 17.782 | 0.93 |
| CubeCL | TopologyKeys | u32 | locust | 10^6 | 0.481 | 0.467 | 0.97 |
| CubeCL | TopologyKeys | u32 | locust | 10^7 | 8.727 | 12.546 | 1.44 |
| CubeCL | TopologyKeys | u32 | kathleen | 10^6 | 3.247 | 4.200 | 1.29 |
| CubeCL | TopologyKeys | u32 | kathleen | 10^7 | 36.909 | 39.796 | 1.08 |
| CubeCL | PermutationInfo | u32 | m3max | 10^6 | 0.956 | 0.673 | 0.70 |
| CubeCL | PermutationInfo | u32 | m3max | 10^7 | 9.300 | 6.135 | 0.66 |
| CubeCL | PermutationInfo | u32 | locust | 10^6 | 0.190 | 0.209 | 1.10 |
| CubeCL | PermutationInfo | u32 | locust | 10^7 | 1.309 | 2.347 | 1.79 |
| CubeCL | PermutationInfo | u32 | kathleen | 10^6 | 0.903 | 0.460 | 0.51 |
| CubeCL | PermutationInfo | u32 | kathleen | 10^7 | 9.016 | 9.004 | 1.00 |
| CubeCL | EVector | f32 | m3max | 10^6 | 1.668 | 1.821 | 1.09 |
| CubeCL | EVector | f32 | m3max | 10^7 | 16.057 | 17.750 | 1.11 |
| CubeCL | EVector | f64 | m3max | 10^6 | 3.135 | 3.133 | 1.00 |
| CubeCL | EVector | f64 | m3max | 10^7 | 29.647 | 31.813 | 1.07 |
| CubeCL | EVector | f32 | locust | 10^6 | 0.839 | 0.574 | 0.68 |
| CubeCL | EVector | f32 | locust | 10^7 | 9.519 | 7.478 | 0.79 |
| CubeCL | EVector | f64 | locust | 10^6 | 1.501 | 1.151 | 0.77 |
| CubeCL | EVector | f64 | locust | 10^7 | 17.269 | 12.246 | 0.71 |
| CubeCL | EVector | f32 | kathleen | 10^6 | 3.213 | 3.566 | 1.11 |
| CubeCL | EVector | f32 | kathleen | 10^7 | 31.989 | 39.577 | 1.24 |
| CubeCL | EVector | f64 | kathleen | 10^6 | 5.614 | 5.808 | 1.03 |
| CubeCL | EVector | f64 | kathleen | 10^7 | 58.181 | 62.700 | 1.08 |
| CubeCL | GeomFactors | f32 | m3max | 10^6 | 23.051 | 28.749 | 1.25 |
| CubeCL | GeomFactors | f32 | m3max | 10^7 | 247.977 | 199.370 | 0.80 |
| CubeCL | GeomFactors | f64 | m3max | 10^6 | 42.527 | 57.376 | 1.35 |
| CubeCL | GeomFactors | f64 | m3max | 10^7 | 481.973 | 2555.550 | 5.30 |
| CubeCL | GeomFactors | f32 | locust | 10^6 | 12.892 | 11.279 | 0.87 |
| CubeCL | GeomFactors | f32 | locust | 10^7 | 141.767 | 106.889 | 0.75 |
| CubeCL | GeomFactors | f64 | locust | 10^6 | 28.362 | 38.779 | 1.37 |
| CubeCL | GeomFactors | f64 | locust | 10^7 | 271.378 | 289.331 | 1.07 |
| CubeCL | GeomFactors | f32 | kathleen | 10^6 | 33.598 | 58.971 | 1.76 |
| CubeCL | GeomFactors | f32 | kathleen | 10^7 | 338.824 | 519.205 | 1.53 |
| CubeCL | GeomFactors | f64 | kathleen | 10^6 | 69.263 | 99.079 | 1.43 |
| CubeCL | GeomFactors | f64 | kathleen | 10^7 | 679.476 | 905.254 | 1.33 |
| CubeCL | PullBack | f32 | m3max | 10^6 | 16.802 | 24.556 | 1.46 |
| CubeCL | PullBack | f32 | m3max | 10^7 | 180.497 | 221.379 | 1.23 |
| CubeCL | PullBack | f64 | m3max | 10^6 | 30.808 | 40.105 | 1.30 |
| CubeCL | PullBack | f64 | m3max | 10^7 | 338.742 | 443.707 | 1.31 |
| CubeCL | PullBack | f32 | locust | 10^6 | 5.227 | 9.633 | 1.84 |
| CubeCL | PullBack | f32 | locust | 10^7 | 60.859 | 85.940 | 1.41 |
| CubeCL | PullBack | f64 | locust | 10^6 | 9.562 | 16.733 | 1.75 |
| CubeCL | PullBack | f64 | locust | 10^7 | 96.572 | 166.555 | 1.72 |
| CubeCL | PullBack | f32 | kathleen | 10^6 | 16.569 | 40.885 | 2.47 |
| CubeCL | PullBack | f32 | kathleen | 10^7 | 180.349 | 414.967 | 2.30 |
| CubeCL | PullBack | f64 | kathleen | 10^6 | 26.257 | 62.005 | 2.36 |
| CubeCL | PullBack | f64 | kathleen | 10^7 | 282.066 | 538.855 | 1.91 |
| CubeCL | Scalar | u32 | m3max | 10^6 | 0.154 | 14.824 | 96.31 |
| CubeCL | Scalar | u32 | m3max | 10^7 | 0.452 | 149.317 | 330.36 |
| CubeCL | Scalar | f64 | m3max | 10^6 | 0.212 | 0.160 | 0.75 |
| CubeCL | Scalar | f64 | m3max | 10^7 | 1.112 | 1.419 | 1.28 |
| CubeCL | Scalar | u32 | locust | 10^6 | 0.080 | 10.195 | 127.88 |
| CubeCL | Scalar | u32 | locust | 10^7 | 0.176 | 90.366 | 513.80 |
| CubeCL | Scalar | f64 | locust | 10^6 | 0.106 | 0.101 | 0.96 |
| CubeCL | Scalar | f64 | locust | 10^7 | 0.227 | 0.226 | 1.00 |
| CubeCL | Scalar | u32 | kathleen | 10^6 | 0.208 | 11.719 | 56.28 |
| CubeCL | Scalar | u32 | kathleen | 10^7 | 1.436 | 128.783 | 89.67 |
| CubeCL | Scalar | f64 | kathleen | 10^6 | 0.229 | 0.120 | 0.52 |
| CubeCL | Scalar | f64 | kathleen | 10^7 | 1.141 | 1.499 | 1.31 |
| CubeCL | FunctionGather | f32 | m3max | 10^6 | 0.141 | 0.090 | 0.64 |
| CubeCL | FunctionGather | f32 | m3max | 10^7 | 0.583 | 0.455 | 0.78 |
| CubeCL | FunctionGather | f64 | m3max | 10^6 | 0.141 | 0.074 | 0.52 |
| CubeCL | FunctionGather | f64 | m3max | 10^7 | 0.580 | 0.565 | 0.97 |
| CubeCL | FunctionGather | f32 | locust | 10^6 | 0.053 | 0.107 | 2.03 |
| CubeCL | FunctionGather | f32 | locust | 10^7 | 0.175 | 0.105 | 0.60 |
| CubeCL | FunctionGather | f64 | locust | 10^6 | 0.057 | 0.044 | 0.77 |
| CubeCL | FunctionGather | f64 | locust | 10^7 | 0.157 | 0.102 | 0.65 |
| CubeCL | FunctionGather | f32 | kathleen | 10^6 | 0.110 | 0.080 | 0.73 |
| CubeCL | FunctionGather | f32 | kathleen | 10^7 | 0.897 | 0.964 | 1.07 |
| CubeCL | FunctionGather | f64 | kathleen | 10^6 | 0.112 | 0.078 | 0.69 |
| CubeCL | FunctionGather | f64 | kathleen | 10^7 | 1.044 | 0.960 | 0.92 |
| CubeCL | DofTransform | f32 | m3max | 10^6 | 0.118 | 0.090 | 0.76 |
| CubeCL | DofTransform | f32 | m3max | 10^7 | 0.669 | 0.409 | 0.61 |
| CubeCL | DofTransform | f64 | m3max | 10^6 | 0.164 | 0.082 | 0.50 |
| CubeCL | DofTransform | f64 | m3max | 10^7 | 0.886 | 0.490 | 0.55 |
| CubeCL | DofTransform | f32 | locust | 10^6 | 0.055 | 0.070 | 1.29 |
| CubeCL | DofTransform | f32 | locust | 10^7 | 0.141 | 0.136 | 0.97 |
| CubeCL | DofTransform | f64 | locust | 10^6 | 0.063 | 0.043 | 0.68 |
| CubeCL | DofTransform | f64 | locust | 10^7 | 0.226 | 0.106 | 0.47 |
| CubeCL | DofTransform | f32 | kathleen | 10^6 | 0.086 | 0.100 | 1.17 |
| CubeCL | DofTransform | f32 | kathleen | 10^7 | 0.608 | 0.662 | 1.09 |
| CubeCL | DofTransform | f64 | kathleen | 10^6 | 0.089 | 0.085 | 0.95 |
| CubeCL | DofTransform | f64 | kathleen | 10^7 | 0.653 | 1.651 | 2.53 |
| CubeCL | FunctionEval | f32 | m3max | 10^6 | 0.346 | 0.350 | 1.01 |
| CubeCL | FunctionEval | f32 | m3max | 10^7 | 2.678 | 3.628 | 1.35 |
| CubeCL | FunctionEval | f64 | m3max | 10^6 | 0.551 | 0.480 | 0.87 |
| CubeCL | FunctionEval | f64 | m3max | 10^7 | 5.005 | 3.791 | 0.76 |
| CubeCL | FunctionEval | f32 | locust | 10^6 | 0.094 | 0.369 | 3.94 |
| CubeCL | FunctionEval | f32 | locust | 10^7 | 0.545 | 0.750 | 1.38 |
| CubeCL | FunctionEval | f64 | locust | 10^6 | 0.150 | 0.202 | 1.35 |
| CubeCL | FunctionEval | f64 | locust | 10^7 | 1.186 | 0.766 | 0.65 |
| CubeCL | FunctionEval | f32 | kathleen | 10^6 | 0.136 | 1.356 | 9.97 |
| CubeCL | FunctionEval | f32 | kathleen | 10^7 | 1.254 | 8.223 | 6.56 |
| CubeCL | FunctionEval | f64 | kathleen | 10^6 | 0.246 | 1.309 | 5.31 |
| CubeCL | FunctionEval | f64 | kathleen | 10^7 | 2.621 | 8.729 | 3.33 |
| CubeCL | FunctionEvalComplex | f32 | m3max | 10^6 | 0.518 | 0.676 | 1.31 |
| CubeCL | FunctionEvalComplex | f32 | m3max | 10^7 | 4.568 | 8.584 | 1.88 |
| CubeCL | FunctionEvalComplex | f64 | m3max | 10^6 | 0.925 | 0.806 | 0.87 |
| CubeCL | FunctionEvalComplex | f64 | m3max | 10^7 | 9.471 | 9.885 | 1.04 |
| CubeCL | FunctionEvalComplex | f32 | locust | 10^6 | 0.136 | 0.726 | 5.32 |
| CubeCL | FunctionEvalComplex | f32 | locust | 10^7 | 0.981 | 1.802 | 1.84 |
| CubeCL | FunctionEvalComplex | f64 | locust | 10^6 | 0.217 | 0.413 | 1.90 |
| CubeCL | FunctionEvalComplex | f64 | locust | 10^7 | 2.173 | 1.716 | 0.79 |
| CubeCL | FunctionEvalComplex | f32 | kathleen | 10^6 | 0.194 | 2.275 | 11.70 |
| CubeCL | FunctionEvalComplex | f32 | kathleen | 10^7 | 2.181 | 16.626 | 7.62 |
| CubeCL | FunctionEvalComplex | f64 | kathleen | 10^6 | 0.386 | 1.272 | 3.29 |
| CubeCL | FunctionEvalComplex | f64 | kathleen | 10^7 | 4.693 | 24.455 | 5.21 |
| CubeCL | FunctionAccumulate | f32 | m3max | 10^6 | 0.156 | 0.144 | 0.93 |
| CubeCL | FunctionAccumulate | f32 | m3max | 10^7 | 0.881 | 0.744 | 0.84 |
| CubeCL | FunctionAccumulate | f64 | m3max | 10^6 | 0.143 | 0.128 | 0.89 |
| CubeCL | FunctionAccumulate | f64 | m3max | 10^7 | 0.821 | 0.834 | 1.02 |
| CubeCL | FunctionAccumulate | f32 | locust | 10^6 | 0.085 | 0.143 | 1.69 |
| CubeCL | FunctionAccumulate | f32 | locust | 10^7 | 0.185 | 0.175 | 0.94 |
| CubeCL | FunctionAccumulate | f64 | locust | 10^6 | 0.059 | 0.182 | 3.11 |
| CubeCL | FunctionAccumulate | f64 | locust | 10^7 | 0.182 | 0.194 | 1.06 |
| CubeCL | FunctionAccumulate | f32 | kathleen | 10^6 | 0.152 | 0.266 | 1.75 |
| CubeCL | FunctionAccumulate | f32 | kathleen | 10^7 | 0.993 | 0.831 | 0.84 |
| CubeCL | FunctionAccumulate | f64 | kathleen | 10^6 | 0.132 | 0.194 | 1.47 |
| CubeCL | FunctionAccumulate | f64 | kathleen | 10^7 | 1.243 | 0.900 | 0.72 |

<!-- END GENERATED M26 -->

## M27: the Gpu kernels on CubeCL 0.11.4 (ADR-0110)

M27.T1 moves CubeCL from 0.11.0 to 0.11.4. **No policy changes.** This section reports where the
decision rules would now choose otherwise; each such entry is the maintainer's separate decision.
The CPU kernels were not measured, because they do not use CubeCL.

- **Before and after.** EVector and GeomFactors, 10^6 items, f32, on the same machine, one run each:

  | Kernel | Platform | 0.11.0 (ms) | 0.11.4 (ms) | 0.11.4 / 0.11.0 |
  |---|---|---|---|---|
  | EVector | locust cuda | 0.0773 | 0.0775 | 1.00 |
  | EVector | m3max metal-native | 0.876 | 0.751 | 0.86 |
  | GeomFactors | locust cuda | 0.711 | 0.708 | 1.00 |
  | GeomFactors | m3max metal-native | 6.399 | 6.401 | 1.00 |

  None is slower by more than 10%, the limit of ADR-0109.
- **Study.** The GPU part of M10's and M15's studies again, with the same candidates, sizes (10^6 and
  10^7) and five timed runs: `vector_sweep --candidates`, `degree-sweep.sh` with `--candidates` at
  p = 1, 4 and 8, and `function-sweep.sh`. Commit `92d1c82`, 2027-01-01. Locust was idle before and
  after each job, and the M3 Max was on mains power. No configuration failed or was stopped.
- **Records.** `docs/perf/data/m27-*.json`. The report programs do not read them, so the rule was applied
  to a copy of the directory. There, the vector, degree and function records of M27 replace
  `m10-vector-*`, `m10-degree-*` and `m15-function-*` of `cuda-locust` and `metal-macmini`. In the Metal
  records `target` and `backend` are changed to `macmini` and `metal`, the only names that the rule knows.
  The two `m10-degree-*-adr63.json` files of these platforms are removed, because the new records contain
  their configurations; the two `-remeasure.json` files, at other degrees, stay. Applied to the old
  records, the programs give the present policies exactly.

### Observations (M27)

- **Driver on Locust.** The runs of M27, on 0.11.0 and on 0.11.4, used driver 620.70.06. M10's CUDA records
  are from before 2026-12-05, the first run known with that driver, and probably used 565.57.01. A change
  from M10's CUDA records can therefore come from the driver as well as from CubeCL. The timings before and
  after, made on the same day, do not have this problem.
- **CUDA is as fast as before.** Against the old records, the geometric mean of new over old time is
  between 0.98 and 1.07 in 20 of the 26 groups (kernel family and study), and lower in the
  other six. The old records are older than CubeCL's change: tetraloma's own code changed too.
- **Single configurations** differ by up to a factor of 1.45, mostly where a call takes less than
  0.05 ms. The largest, PullBack on triangles at p = 8 in f32 with nine iterations (`direct`, 10^6), is
  not the policy's choice, which is `loops`.
- **Metal cannot be compared with the old records.** They come from the Mac mini (M6) and from Metal
  through wgpu; the new ones from an M3 Max and the native runtime.

### Where the rule would now choose otherwise (M27)

"Gain" is the time of the present choice over that of the new one at 10^6 / 10^7 items, in the new
records; above 1 the new choice is faster. Metal has no f64. Only p = 1, 4 and 8 were measured (for the
function kernels also p = 2 on tetrahedra and p = 3 on pyramids), so a choice for other degrees follows from these.

| Kernel | Cell | Bytes | Degrees | Present | New rule | Gain on CUDA | Gain on Metal | Caused by |
|---|---|---|---|---|---|---|---|---|
| Copy (vector size) | – | 4 | – | 1 | 4 | 1.34 / 1.29 | 1.06 / 1.20 | CUDA |
| Pack (vector size) | – | 4 | – | 1 | 4 | 0.98 / 1.30 | 1.01 / 1.00 | CUDA |
| Jacobian | Tetrahedron | 4 | 8 and above | cooperative | loops | 0.05 / 0.40 | 0.37 / 1.65 | Metal |
| FunctionGather | Quadrilateral | 8 | 4 | direct | loops | 1.14 / 1.22 | – | CUDA |
| FunctionGather | Tetrahedron | 8 | 4 | direct | loops | 0.98 / 1.80 | – | CUDA |
| FunctionGather | Pyramid | 8 | 3 | direct | loops | 0.98 / 1.76 | – | CUDA |
| FunctionGather | Prism | 4 | 4 | loops | direct | 0.98 / 0.50 | 1.28 / 0.99 | Metal |
| DofTransform | Tetrahedron | 8 | 5 and above | shared | loops | 1.02 / 0.97 | – | CUDA |
| FunctionEval | Triangle | 8 | 1–3 | direct | loops | 1.27 / 0.93 | – | CUDA |
| FunctionEval | Pyramid | 4 | 1–2 | shared | direct | 0.90 / 1.07 | 1.17 / 1.11 | CUDA |
| FunctionEvalComplex | Interval | 8 | 5 and above | shared | loops | 0.92 / 0.87 | – | CUDA |
| FunctionEvalComplex | Quadrilateral | 4 | 5 and above | loops | shared | 1.05 / 1.33 | 0.99 / 0.82 | Metal |

"Caused by" names the platform whose new records alone, with the old ones of the other, give the new
choice.

- **Jacobian on tetrahedra** should stay `cooperative`. It is the best strategy on both platforms, by a
  factor of 20 on CUDA at 10^6 points, and its times on CUDA have not changed. The rule drops it because it
  admits only strategies that beat the baseline at every size, and on the M3 Max `cooperative` is slower
  than `loops` at 10^7 points.
- **Candidates for a change** are Copy, and FunctionGather in f64 on the three cells above: they gain up
  to a factor of 1.8 on CUDA and lose at most 2%. The other entries gain little, or gain on one platform
  what they lose on the other.
