# ADR-0106: Policies and planning for the native CPU backend

Status: Accepted
Date: 2026-12-28
Decision issue: #453
Raised by: the plan of M26 (`docs/plans/M26.md`, Decisions, question 1; T2 and T3)

## Context

ADR-0092 lets M26 derive the `[Cpu]` policies again for the native CPU backend, with a candidate set of its own. ADR-0096 removes the CubeCL CPU runtime afterwards. Section 8 does not yet say how, and in four places M26 cannot be built as the design is written.

1. **The candidates are those of CubeCL kernels.** Section 8 measures strategies from the baseline `direct`, and `direct` has no native kernel. It takes the degrees between p = 1, 4 and 8 from M9h's records, which are CubeCL records. For vectors it measures sizes 1, 4, 8 and 16 everywhere. The native plan caps the size at the lanes of one f32 register: 4 on NEON, 8 on AVX2, 16 on AVX-512 (`max_vector_size` in `tetraloma-device/src/native/pool.rs`). On two of the three benchmark platforms, sizes 8 and 16 are therefore the same run as size 4.
2. **The function kernels have no entry.** Section 8 keeps the function kinds out of `vector-policy.toml`, at vector size 1, until M17 or the next refresh. At size 1 the native backend uses its scalar code (`NativePlan::dispatch_simd`), so native evaluation would run without SIMD.
3. **One tile serves several kernels.** `vector-policy.toml` holds one `quad_tile` per class and scalar size. Section 8 varies the tile for GeomFactors only. On the native CPU the tile also bounds the vector size of the pull-back and of evaluation, so with today's tile of 4 an AVX-512 register of 16 f32 lanes is used for 4 cells. No rule says how to choose one tile for kernels that prefer different ones.
4. **`LaunchPlan::per_group` describes a CPU cube.** Listing S2 says how a cube of cooperating units is planned on CPUs. After the removal no cube runs on a CPU. ADR-0096 removes that path but does not say what the function then returns.

Besides, many passages call the CubeCL CPU runtime the present CPU backend.

## Options

1. **Keep the design as written.** T2 measures native kernels with CubeCL's candidates, repeats equal runs on NEON, and leaves function kernels scalar on the CPU until M17. T3 has to keep a CPU plan that nothing launches, or deviate from Listing S2.
2. **One set of rules for the native CPU (recommended).** The rules below, with the decision rule of section 8 unchanged.
3. **A wider study.** All of option 2, and also the tile per kernel kind, 10^5 items, and `sumfact` above p = 8. A tile per kind changes the public `VectorPolicy::quad_tile` and the layout of `QuadField`, which several kernels share. The runs take about twice as long. No decision of M26 needs the additional numbers.

For item 4 alone there are three ways: return an error on CPUs; plan a CPU like a GPU; or keep the CPU plan. The last two return a plan that cannot be launched on the native backend, so a mistake shows only later. The error shows it at once.

## Recommendation

Option 2, with these rules.

1. **Vector candidates of the native CPU.** Vector sizes 1, 4, 8 and 16; blocks of 4, 16 and 64 KiB; all threads or the performance cores.
    - Requested sizes that resolve to the same size on a platform are measured once there. The record names the resolved size, and its time counts for each of them.
    - The instruction set is not a candidate: size 1 runs the scalar code, and every other size runs the widest instruction set of the host, with steps of at most the vector size.
    - The kinds are the 13 of M10c and `FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex` and `FunctionAccumulate`. The protocol is M10c's (ADR-0065): 10^6 and 10^7 items, five interleaved rounds, two processes.
2. **Policy file.** `[Cpu]` of `vector-policy.toml` holds 18 kinds, `[Gpu]` its present 13. `Interpolate` stays optional until M16. The function kinds of `[Gpu]` stay optional until M17 or the next GPU refresh.
3. **Tile.** The tiled kinds are GeomFactors, PullBack, FunctionEval and FunctionEvalComplex. They are measured at tiles 4, 8 and 16, with vector sizes up to the tile. For each scalar size:
    - for every tile, each kind takes its best configuration at that tile by the generic rule;
    - the tile with the smallest geometric mean of the times relative to the fastest tile wins, over kinds, platforms and sizes with equal weight, among the tiles that are nowhere more than 1.25 times slower. If no tile meets that bound, the one with the smallest worst case wins, and the report marks it;
    - within 3% the smaller tile wins.

    The entries of the tiled kinds are then those at the chosen tile.
4. **Strategies.** The baseline is `loops`. `sumfact` is the only other candidate, for Points, Jacobian, Normals, FacetNormals and PullBack on quadrilaterals, hexahedra and prisms where it applies. Both are measured at every degree from 1 to 8 with 10^6 points, under the new vector policy, and ranges are maximal runs of equal choices; the last one is open-ended. No M9h record votes. Every other `[Cpu]` entry is `[[1, "loops"]]`, because it has one native strategy.
5. **CubeCL CPU comparison.** At its M10c and M15 policies, on the same platforms, sizes and commit, in processes of its own. It is a comparison only and has no vote.
6. **`LaunchPlan::per_group`** returns `UnsupportedBackend("CubeCL")` on `DeviceClass::Cpu` from T3 on. Its signature stays. `LaunchPlan::elementwise` keeps its CPU rule, because `NativePlan` resolves blocks, threads and vector size through it.
7. **A CubeCL CPU device opened by a user.** A program can still link CubeCL's CPU runtime itself and pass the device to `Device::from_cubecl`. tetraloma does not reject it, but it is neither supported nor tested. The workarounds that T3 removes concern its speed (C14, C21, C24), not its results. The user book names `Device::cpu()` as the CPU backend.
8. **Wording.** Where the design describes the present, "CPU runtime" becomes "CPU backend", which is the native one. The change log (section 21) and the milestones up to M25 stay as history.

**What is lost.** With NEON on two of three platforms, a gain that only AVX-512 shows counts for a third in the geometric mean. A larger size that is less than about 9% faster on Kathleen alone falls within the 3% rule, and the smaller size wins. This follows from generic sets (ADR-0058) and stays so.

**Cost.** The tiles make the vector grid about twice M10c's: about 30 min on the Mac, 40 min on Locust and 70 min on Kathleen, scaled from M10c's runs. This is inside the plan's estimates of 1 to 2 h per platform.

## Changes if accepted

Each edit carries `(ADR-0106)`.

- **Design sections:**
    - 1; 2 (`Backends`, `CPU performance`, Fixed decision 11): the native backend as the CPU backend.
    - 7: the introduction and the table of `Supported backends` (the row of the CubeCL CPU runtime goes; one sentence says that it is the default until M26.T3 is merged); `Precision policy`; the two limits that quote the CPU runtime; `Device primitives` (plane operations).
    - 8: the introduction; "How the CPU runtime runs a kernel" becomes "How the native CPU backend runs a kernel"; Listing S2 (`per_group`: item 6); `Vector size` and `CPUs` below it (items 1 and 2); `Determinism across vector sizes`; `Benchmarks` (`What it runs`, `Where`, `Conditions`, `Generic decision rule`, `Record`, `Degree sweep`: items 1 to 5).
    - 10 (pull-back results across vector sizes); 14 (what the snippets and programs run on); 16 (targets table, `Parallel invariance`, `Vector-size invariance`); 17 (targets table, `Remote dev offload`); 18 (dependency rule 4, `Runtime features`, `CI matrix`); 19 (the LLVM download risk goes); 22 (toolchain and vector rules); 25 (`Standing matrix`, `Native CPU backend`); 29 (`Strategies`, `Determinism`).
    - 23: in both policy rows, `cargo test -p tetraloma-bench --test m26_cpu_record` joins the checks. The older record tests check `[Gpu]` against the live files and `[Cpu]` against the policies kept in `tetraloma-bench/history/`.
- **Roadmap:** none.
- **Interfaces and tests:** no public signature changes. `LaunchPlan::per_group` gets the error of item 6. `tetraloma-device/tests/policy.rs` expects 18 kinds in `[Cpu]` and 13 in `[Gpu]`. No tolerance changes.
- **Plans and tasks affected:** `docs/plans/M26.md`: T2 (steps 2 and 3, and the rules that waited for this ADR) and T3 (`per_group`). M26.T2 (#451) is unblocked.
- **New tasks:** none.

## Decision

> accept ADR 106 as written, 2026-12-28, said to the agent in a session.

Option 2 applies as written.

### Correction of the check of ADR-0096

While applying the edits, the agent found that ADR-0096 asks for something CubeCL does not allow. It wants a workspace that contains none of `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` under `--all-features`. In CubeCL 0.11.0, `cubecl-cuda` and `cubecl-hip` depend on `cubecl-llvm`, which brings in the other three, and no feature turns this off. `cargo tree` on tetraloma-testing without its default feature `cpu` shows the four packages with `cuda` and with `hip`, and none of them with `vulkan`, `metal`, `metal-native` or `wgpu`.

The agent proposed this correction, in place of the five packages of ADR-0096:

- `cubecl-cpu` is absent from the workspace dependency graph, `--all-features` included;
- the four LLVM packages are absent with the default features and with every runtime feature except `cuda` and `hip`.

> Please do, 2026-12-28, said to the agent in a session, in answer to "Shall I add this correction of the LLVM check to ADR-0106 in #454, and update the design, the roadmap, the M26 plan and issue #452 to match?"

It changes design section 18 (dependency rule 4; `CI matrix`, row `cpu`), the roadmap (M26, bullet 4; M27, the bullet on the CubeCL pin) and `docs/plans/M26.md` (A4, T3). The risk of the LLVM download in section 19, which the list above removes, stays and now names `cuda` and `hip`.
