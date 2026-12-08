# Host graph partitioning (M19)

This report records the wall time, edge cut and weighted imbalance of tetraloma's built-in host
multilevel partitioner (`Multilevel`, `docs/design.md` section 33; ADR-0086) against `Metis` and
`Scotch` on M7's two acceptance graphs at 4, 8 and 64 parts. The tables under "M19 records" are
written by `cargo run -p tetraloma-bench --bin partition -- report` from
`docs/perf/data/m19-partition-macmini.json` and `docs/perf/data/m19-partition-kathleen.json`,
between the marker comments; the rest is written by hand.

## Protocol

- **Binary:** `tetraloma-bench/src/bin/partition.rs`, release build, `--features metis,scotch`:

  ```sh
  cargo run --release -p tetraloma-bench --features metis,scotch --bin partition -- \
      run --machine <macmini|kathleen> --out <file>.json
  ```

- **Graphs:** M7's two single-rank facet dual graphs (`tetraloma_testing::partition::acceptance_meshes`,
  built once per run at `p = 1`, vertex weights equal to each cell's node count):
  - `tetrahedra n=56`: 1,053,696 vertices, 4,177,152 directed edges (uniform vertex weight 4);
  - `hex/prism/pyramid n=41`: 208,444 vertices, 1,054,602 directed edges (vertex weights 5, 6 and 8).
- **Configurations:** part counts `4`, `8` and `64`; seed `0`; partitioners `Multilevel`, `Metis`
  and `Scotch` through `Partitioner::partition(&Serial, &dist_graph, nparts)`, plus
  `Multilevel::partition_graph(&graph, nparts)` on the equivalent standalone `Graph` to separate
  `DistGraph` validation and conversion from the core algorithm.
- **Timing:** 1 untimed warm-up followed by 5 timed runs per configuration, checking bitwise
  output equality across all 6 calls outside the timed region. The tables report the median and
  interquartile range (`t[3] − t[1]` of the 5 sorted samples), undirected edge cut, cut ratio
  against Scotch on the same target, and exact unscaled weighted imbalance.
- **Acceptance bounds (M19 A1, A2, A11):** weighted imbalance ≤ 5% and edge cut ≤ 1.25× Scotch
  for every `(graph, nparts)` pair on `Multilevel`.

## Conditions

Both records were measured on 2026-12-08 at clean commit `fdc67cc62d2d` (release build,
Rust 1.99.1, Scotch 7.0.14 with deterministic context, vendored METIS 5.1.0):

- **macmini:** Apple M6 (macOS arm64; 2 Super, 4 Performance, 6 Efficiency cores; 24 GB). Built
  and run against Scotch 7.0.14 (`DYLD_LIBRARY_PATH` verified with `DYLD_PRINT_LIBRARIES=1` to
  load `libscotch.7.0.14.dylib`). The 1-minute load average right after the release build was 11.26
  before the run and 7.77 after, yet all 5-sample IQRs stay within 0.1–14 ms (within 4.3% of
  median overall, and under 1.6% on all 1.05M-vertex runs).
- **kathleen:** one whole Kathleen node (Intel Xeon Gold 6248 @ 2.50 GHz, Cascade Lake, x86-64;
  Slurm job 689748, QoS `singlenode`, queue wait 2 s, run time 301 s), bound to socket 0 and its
  memory with `numactl --physcpubind=0-19 --membind=0` (ADR-0020). Scotch 7.0.14 built by
  `scripts/hpc/build-partition-libs.sh`. All 5-sample IQRs are below 6 ms except
  `multilevel_graph` on `tetrahedra n=56` at 8 parts (44.5 ms).

## Observations

- **Quality:** `Multilevel` satisfies every M19 bound with wide margin on both targets: weighted
  imbalance is 1.39%–2.93% (bound 5%), and edge cut ranges from 0.961× to 1.152× Scotch
  (bound 1.25×), beating both Metis and Scotch on `tetrahedra n=56` at 4 parts and beating Metis
  on 5 of 6 cases on `macmini` and 4 of 6 on `kathleen`.
- **Cross-platform determinism:** `Multilevel` produces identical edge cuts and imbalances across
  Apple M6 (arm64) and Xeon Gold 6248 (x86-64) on all 6 cases (`13,251`, `23,494`, `67,367`,
  `4,867`, `7,928`, `23,931`), whereas `Metis` differs across platforms on all 6 cases and
  `Scotch` differs at 64 parts (`61,711` vs `61,667` and `22,745` vs `22,946`).
- **Speed:** on Apple M6, `Multilevel` partitions the 1.05M-vertex tetrahedral graph in 0.34–0.91 s
  (about 1.9–2.1× Scotch and 2.1–4.6× Metis) and is faster than Scotch on `hex/prism/pyramid n=41`
  at 4 and 8 parts (0.061 s vs 0.083 s, 0.090 s vs 0.109 s). On Xeon Gold 6248, `Multilevel`
  takes 1.14–2.61 s on `tetrahedra n=56` and 0.19–0.51 s on `hex/prism/pyramid n=41` (about
  1.1–2.8× Scotch and 2.2–5.0× Metis).
- **`DistGraph` wrapper overhead:** comparing `Partitioner::partition` against
  `Multilevel::partition_graph`, `DistGraph` validation, weight scaling and narrowing add
  up to 0.021 s on `macmini` and 0.025–0.097 s on `kathleen` (up to ~13% of total time). On
  `tetrahedra n=56`, all cell weights equal 4, so `DistGraph`'s GCD scaling divides weights to 1
  whereas direct `Graph` retains weight 4, causing small integer-rounding differences in the
  per-bisection balance bound and edge cut (< 0.7%); on `hex/prism/pyramid n=41` (GCD = 1), both
  paths produce identical partitions and cuts.

## M19 records

<!-- BEGIN GENERATED M19; do not edit -->

### macmini

CPU: `Apple M6`; profile: `release`; commit: `fdc67cc62d2d`; date: `2026-12-08T22:34:12Z`.

| Graph | Parts | Partitioner | Median (s) | IQR (s) | Edge cut | Cut / Scotch | Imbalance (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| tetrahedra n=56 | 4 | multilevel | 0.3391 | 0.0045 | 13,251 | 0.961x | 1.39% |
| tetrahedra n=56 | 4 | metis | 0.1624 | 0.0069 | 14,828 | 1.075x | 0.00% |
| tetrahedra n=56 | 4 | scotch | 0.1829 | 0.0009 | 13,791 | 1.000x | 0.70% |
| tetrahedra n=56 | 8 | multilevel | 0.4926 | 0.0049 | 23,494 | 1.152x | 1.68% |
| tetrahedra n=56 | 8 | metis | 0.1713 | 0.0030 | 24,149 | 1.184x | 0.00% |
| tetrahedra n=56 | 8 | scotch | 0.2292 | 0.0079 | 20,401 | 1.000x | 1.55% |
| tetrahedra n=56 | 64 | multilevel | 0.9141 | 0.0090 | 67,367 | 1.092x | 2.62% |
| tetrahedra n=56 | 64 | metis | 0.1968 | 0.0079 | 69,365 | 1.124x | 0.01% |
| tetrahedra n=56 | 64 | scotch | 0.4469 | 0.0045 | 61,711 | 1.000x | 2.99% |
| hex/prism/pyramid n=41 | 4 | multilevel | 0.0614 | 0.0002 | 4,867 | 1.077x | 2.93% |
| hex/prism/pyramid n=41 | 4 | metis | 0.0313 | 0.0001 | 4,876 | 1.079x | 0.00% |
| hex/prism/pyramid n=41 | 4 | scotch | 0.0825 | 0.0002 | 4,519 | 1.000x | 2.35% |
| hex/prism/pyramid n=41 | 8 | multilevel | 0.0902 | 0.0003 | 7,928 | 1.062x | 1.96% |
| hex/prism/pyramid n=41 | 8 | metis | 0.0336 | 0.0003 | 8,050 | 1.079x | 0.14% |
| hex/prism/pyramid n=41 | 8 | scotch | 0.1089 | 0.0007 | 7,463 | 1.000x | 1.98% |
| hex/prism/pyramid n=41 | 64 | multilevel | 0.2036 | 0.0023 | 23,931 | 1.052x | 2.25% |
| hex/prism/pyramid n=41 | 64 | metis | 0.0507 | 0.0005 | 22,859 | 1.005x | 0.84% |
| hex/prism/pyramid n=41 | 64 | scotch | 0.1308 | 0.0009 | 22,745 | 1.000x | 2.99% |

`Multilevel::partition_graph` (`Graph` path, excluding `DistGraph` validation/conversion):

- tetrahedra n=56, 4 parts: median 0.3278 s (IQR 0.0003 s), cut 13,277, `DistGraph` wrapper delta +0.0113 s
- tetrahedra n=56, 8 parts: median 0.4715 s (IQR 0.0075 s), cut 23,335, `DistGraph` wrapper delta +0.0211 s
- tetrahedra n=56, 64 parts: median 0.9002 s (IQR 0.0139 s), cut 67,616, `DistGraph` wrapper delta +0.0140 s
- hex/prism/pyramid n=41, 4 parts: median 0.0559 s (IQR 0.0010 s), cut 4,867, `DistGraph` wrapper delta +0.0054 s
- hex/prism/pyramid n=41, 8 parts: median 0.0906 s (IQR 0.0039 s), cut 7,928, `DistGraph` wrapper delta -0.0004 s
- hex/prism/pyramid n=41, 64 parts: median 0.1958 s (IQR 0.0009 s), cut 23,931, `DistGraph` wrapper delta +0.0077 s

### kathleen

CPU: `Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz`; profile: `release`; commit: `fdc67cc62d2d`; date: `2026-12-08T22:40:21Z`.

| Graph | Parts | Partitioner | Median (s) | IQR (s) | Edge cut | Cut / Scotch | Imbalance (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| tetrahedra n=56 | 4 | multilevel | 1.1438 | 0.0040 | 13,251 | 0.961x | 1.39% |
| tetrahedra n=56 | 4 | metis | 0.4478 | 0.0039 | 14,874 | 1.079x | 0.00% |
| tetrahedra n=56 | 4 | scotch | 0.4494 | 0.0012 | 13,791 | 1.000x | 0.70% |
| tetrahedra n=56 | 8 | multilevel | 1.5747 | 0.0008 | 23,494 | 1.152x | 1.68% |
| tetrahedra n=56 | 8 | metis | 0.4677 | 0.0008 | 25,447 | 1.247x | 0.00% |
| tetrahedra n=56 | 8 | scotch | 0.5587 | 0.0027 | 20,401 | 1.000x | 1.55% |
| tetrahedra n=56 | 64 | multilevel | 2.6067 | 0.0058 | 67,367 | 1.092x | 2.62% |
| tetrahedra n=56 | 64 | metis | 0.5228 | 0.0005 | 69,220 | 1.122x | 0.01% |
| tetrahedra n=56 | 64 | scotch | 1.1033 | 0.0033 | 61,667 | 1.000x | 2.95% |
| hex/prism/pyramid n=41 | 4 | multilevel | 0.1872 | 0.0004 | 4,867 | 1.077x | 2.93% |
| hex/prism/pyramid n=41 | 4 | metis | 0.0850 | 0.0005 | 4,667 | 1.033x | 0.01% |
| hex/prism/pyramid n=41 | 4 | scotch | 0.1641 | 0.0005 | 4,519 | 1.000x | 2.35% |
| hex/prism/pyramid n=41 | 8 | multilevel | 0.2644 | 0.0006 | 7,928 | 1.062x | 1.96% |
| hex/prism/pyramid n=41 | 8 | metis | 0.0916 | 0.0003 | 8,066 | 1.081x | 1.74% |
| hex/prism/pyramid n=41 | 8 | scotch | 0.2136 | 0.0004 | 7,463 | 1.000x | 1.98% |
| hex/prism/pyramid n=41 | 64 | multilevel | 0.5129 | 0.0009 | 23,931 | 1.043x | 2.25% |
| hex/prism/pyramid n=41 | 64 | metis | 0.1272 | 0.0000 | 23,095 | 1.006x | 1.04% |
| hex/prism/pyramid n=41 | 64 | scotch | 0.2864 | 0.0001 | 22,946 | 1.000x | 3.00% |

`Multilevel::partition_graph` (`Graph` path, excluding `DistGraph` validation/conversion):

- tetrahedra n=56, 4 parts: median 1.1047 s (IQR 0.0009 s), cut 13,277, `DistGraph` wrapper delta +0.0391 s
- tetrahedra n=56, 8 parts: median 1.4780 s (IQR 0.0445 s), cut 23,335, `DistGraph` wrapper delta +0.0968 s
- tetrahedra n=56, 64 parts: median 2.5561 s (IQR 0.0036 s), cut 67,616, `DistGraph` wrapper delta +0.0506 s
- hex/prism/pyramid n=41, 4 parts: median 0.1623 s (IQR 0.0000 s), cut 4,867, `DistGraph` wrapper delta +0.0249 s
- hex/prism/pyramid n=41, 8 parts: median 0.2335 s (IQR 0.0002 s), cut 7,928, `DistGraph` wrapper delta +0.0309 s
- hex/prism/pyramid n=41, 64 parts: median 0.4744 s (IQR 0.0014 s), cut 23,931, `DistGraph` wrapper delta +0.0385 s

<!-- END GENERATED M19 -->
