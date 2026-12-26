# ADR-0105: The native Metal runtime is the supported Metal path

Status: Accepted
Date: 2026-12-26
Decision issue: #436
Raised by: #432, found by a run for #428

## Context

Design §7 says: "The supported Metal path is wgpu with MSL. The native Metal runtime is optional and not CI-gated." CubeCL has both. The feature `metal` goes through wgpu, and `metal-native` calls Metal directly. Both compile the same generated shader language (MSL) for the same kernels.

1. **A wrong result, with no error.** On an M3 Max with macOS 27.3, `high_order_invariance::vector_size_invariance::p8` fails on `metal` with a relative error of 118 in J (#432). Apple's compiler loses a term of a sum in `factor_kernel` when it compiles with fast math. The kernel's MSL alone, on random input, gives 633 of 7776 wrong values with fast math and none with safe math. The test passed on 2026-12-17, most likely on the M6 Mac mini. Whether the GPU or the macOS version makes the difference is not known.
2. **The cause is a setting of the path.** wgpu sets no math mode for the shaders CubeCL hands to it, so Apple's default applies: fast math. CubeCL's native runtime sets safe math. CubeCL 0.11.4 and wgpu's main branch are the same in this. It is reported as tracel-ai/cubecl#2637, with no answer yet (C29 in `docs/cubecl-upstream.md`, added by #431).
3. **How far it reaches.** The known fault is at vector size 4. The policy uses size 1 for these kernels on GPUs, where the tests against the host reference pass at p = 1–8. No wrong result is known at the default settings. Other kernels, and kernels that users write, can meet the same fault.
4. **`metal-native` passes the Metal suite.** On 2026-12-26 on the M3 Max, on the library and test code of `main` at `61e00a7`:

    | Part | `metal-native` | `metal` |
    | --- | --- | --- |
    | Gate degrees, release | 51 of 51, 14 min | 63 of 64, 11 min (with 13 f64 tests, which run no Metal kernel) |
    | Full-range degrees, release | 25 of 25, 8 min | 28 of 28, 7 min (with 3 f64 tests) |
    | Full-range `sumfact`, f32, release | 20 of 20, 22 s | 20 of 20, 33 s |
    | Workspace, debug | 2208 passed, 37 min | 2208 passed, 33 min |

    Times include builds, from scratch on `metal-native`. Six tests of its workspace run first failed for want of the Python oracles, and passed when repeated with them.
    The ten serial examples pass on it as well, with a feature `metal-native` added to tetraloma-examples for the trial: the crate does not have one. Not run on `metal-native`: the MPI programs, and anything on the M6 Mac mini.
5. **Speed is about the same, with exceptions.** Both runtimes in one release build on the M3 Max, two alternating rounds, f32, the policies' strategies and vector sizes, 10^6 points; the better median of each. This is an indication, not a record under the candidate protocol (§8).

    | Measured | Time on `metal-native` / `metal` |
    | --- | --- |
    | E-vector, X, J, det J, K and normals at p = 1, 4 and 8 (57 cases) | 0.88 to 0.94 on average per family, 0.74 to 1.02 in single cases |
    | Pull-back (9 cases) | 1.19 on average, 0.87 to 1.73 |
    | Basis evaluation (9 cases) | 1.15 on average, 0.83 to 1.94 |
    | Entities and factors of whole meshes (8 cases) | 0.98 on average, 0.91 to 1.03 |
    | Radix sort and scans (3 cases) | 0.96 to 1.08 |

    Repeats of one runtime differed by 1 to 5% on average, and by 17% for the sort and scans on `metal-native`.

## Options

1. **Keep the design as written.** Every Metal run of the gate degrees fails in #432 until CubeCL, wgpu or Apple changes something, or gates accept a known failure. Users stay on a path that can give wrong results.
2. **Support and test both paths.** The Metal runs on the Mac take about twice as long (about 50 min more for the whole suite), and #432 stays open on one of them.
3. **Move to `metal-native`.** The cause of #432 is gone from the supported path, for our kernels and for those of users. The runtime is new to this project: it has passed the suite once, on one Mac. The policies were measured on `metal`, and the pull-back and the basis evaluation are slower in some cases.
4. **Stay on wgpu and avoid the fault through the policies.** Another strategy or vector size for this one kernel. It touches a protected path, and it does nothing for any other kernel.
5. **Patch CubeCL.** A pragma in the shader source corrects the kernel. A patched dependency does not reach the users of the published crates.

## Recommendation

Option 3, with these rules.

1. **Supported path.** `metal-native`, opened with `cubecl::Device::metal(MetalDevice::DefaultDevice)`. It needs macOS 15 or newer and a GPU of the family Metal 3. CubeCL's README names macOS 14, but the runtime compiles for MSL 3.2, which needs macOS 15. The `metal` runtime asks for MSL 3.2 too.
2. **Tests.** Every Metal run of the design and of `AGENTS.md` uses `TETRALOMA_TEST_DEVICE=metal-native` and `--features tetraloma-testing/metal-native`. The gate degrees, the full-range runs and their record do not change otherwise. The MPI tests on Metal, which end under ADR-0104, stay on `metal` until then.
3. **`metal` stays available,** as best effort like WGSL: the features, the device names and the test support remain, and no run is required. After a change of the CubeCL pin, or an answer to tracel-ai/cubecl#2637, the test of #432 runs on it once, and the warning in the book is checked against the result.
4. **Policies.** They stay as they are (§8). They are generic for all GPUs, and results do not depend on them. A later measurement for the Gpu class uses `metal-native` on the Mac. Records name the runtime, and records of the two runtimes are not compared as if they were one.
5. **Programs.** Listing B8 and the examples open `metal-native`. If a build links both, `metal-native` is tried first.
6. **The user book says plainly that Metal through wgpu can cause problems.** Text for the chapter "Compute devices", section "Metal", in place of its first two paragraphs on the choice of the path:

    > On Apple silicon, use CubeCL's native Metal runtime: the cubecl feature `metal-native`, opened with `cubecl::Device::metal(MetalDevice::DefaultDevice)`. It needs macOS 15 or newer. tetraloma is tested on it.
    >
    > **Warning: Metal through wgpu can give wrong results without an error.** The cubecl feature `metal` (`cubecl::Device::metal_msl`) reaches the same GPU through wgpu, which compiles kernels with fast math. On an M3 Max with macOS 27.3, Apple's compiler then dropped a term from a sum in one of tetraloma's kernels, and the Jacobians were wrong. We know of no wrong result at tetraloma's default settings, but your own kernels can be affected too, and tetraloma no longer tests this path. If you use it, compare your results with the CPU backend.
    >
    > To move a program from wgpu to the native runtime, change the cubecl feature from `metal` to `metal-native`, and `Device::metal_msl(WgpuDeviceKind::DefaultDevice)` to `Device::metal(MetalDevice::DefaultDevice)`. Nothing else in tetraloma's interface changes.

    The other places are short and link to this warning:
    - the table in "Compute devices": `metal-native` "on every change (Apple silicon)", and `metal` "not tested; can give wrong results";
    - the table in "Installation": `metal-native` before `metal`, with the same remark;
    - "Cargo features": `metal-native` is the feature for Apple GPUs, and `metal` only with the warning;
    - "Troubleshooting": a new entry "Wrong results on Metal", from the symptom to the feature to change;
    - "First program", the crate documentation of tetraloma and tetraloma-examples, and `README.md`: `metal-native` where they name `metal`.

**What is lost.** Regular tests of the path that shares wgpu with Vulkan and WebGPU. Vulkan in hosted CI still tests CubeCL's wgpu runtime, but not its Metal part.

**Open.** M27 runs a Tetrabridge fixture on Metal. Whether Tetrabridge can share a context with the native runtime is checked when M27 is planned.

## Changes if accepted

- Design sections: 2 ("Backends": "Metal (through wgpu)" becomes "Metal (native runtime)"); 5 (Listing B8: the device order); 7 ("Supported backends": both Metal rows and the paragraph below the table); 16 (targets table: row Local Mac); 18 ("Runtime features": which Metal feature is the tested one).
- Roadmap: none. "Metal" in M26 and M27 then means the native runtime.
- Interfaces and tests: no public interface, tolerance or test content of the library crates changes. tetraloma-examples gets the feature `metal-native`. Protected paths (§23): none changes; the policies and the CubeCL pin stay.
- Process documents, in the task that makes them true: `AGENTS.md` (rule 11, Test targets; Checks; Lessons); the verify, review and hpc-test skills; `.claude/agents/test-runner.md`; `docs/dev-environment.md`; `scripts/full-tests.sh` (#431).
- Plans and tasks affected: #428 finishes with `metal`, as its runs did; #432 closes when the task below is merged; #435 is not affected.
- New task, before M26's gate. This section gives it the job of changing the check commands (`AGENTS.md`, rule 3). **Native Metal runtime:** the feature and the device order of the examples; `scripts/full-tests.sh`; the documents above and the user book with the warning; the examples on `metal-native`; one run of the Metal suite through the final commands on the M3 Max, the current local Mac, and its record in "Full test runs". The task does not wait for the M6 Mac mini, which is not available until about 2027-01-09. When the mini is the local Mac again, its first due Metal run covers it, and the test of #432 runs there once on `metal`, to learn whether the fault depends on the machine.

## Decision

> I accept ADR-0105 as written, please apply it, 2026-12-26, said to the agent in a session.

Option 3 applies as written.
