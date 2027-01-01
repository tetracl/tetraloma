# ADR-0110: Corrections to ADR-0109 and gaps found while planning M27

Status: Accepted
Date: 2027-01-01
Decision issue: none (no task exists yet that it blocks)
Raised by: the plan of M27, and Tetrabridge's ADR-0003

## Context

ADR-0109 fixes the version of CubeCL and the rules of the Tetrabridge adapter. Its decisions stay. Three of its statements are not right, and the plan of M27 needs five things that the design does not say or says differently. Each point can be decided alone.

**Statements that are not right**

**1. The stream (rule 5).** The rule fixes the client "to the current stream, which rule 4 has shown to be the stream of the context's thread". A program can make a context from a client that already has a fixed stream. `Context::sync` then covers that stream, and the current one is another. Nothing reports this: in Tetrabridge's measurements on Metal and CUDA, work on a stream that `sync` does not cover left `sync` successful, and a read after it could return old data. Tetrabridge has settled the rule in its ADR-0003: the adapter takes the stream from a handle that the context's client made, on the thread of the context, right after a successful `sync`. Since `8b5e8b5` its `Context` also refuses a current stream other than the one on which it was made (`Error::WrongStream`). That check does not find the case above.

**2. What keeps an allocation alive (rule 11).** The rule says that "a queued launch holds its allocation until it has run". CubeCL does this only for a buffer of another stream (cubecl-server 0.11.4, `src/stream/event.rs`). On one stream it lets go when the launch is enqueued. A later use of the memory is safe because the stream runs in order.

**3. After a failure (rule 11).** The rule says that the owner "starts again with a new context". After a fault in a kernel, CUDA refuses the device until the process ends (Tetrabridge's test `a_device_fault_is_reported_and_blocks_reuse`). CubeCL's Metal runtime keeps the fault for the stream (cubecl-metal 0.11.4, `src/compute/stream.rs`; from the source, not tried), so a new context on the same thread fails again.

**Gaps**

**4. Errors (rule 9).** The rule adds `ConflictingAccess` and `Bridge(String)` to `DeviceError` and `GridError`. `ParallelError` and `GraphError` convert from `DeviceError` too, and panic on a variant that they do not know (`tetraloma-parallel/src/error.rs`, `tetraloma-graph/src/error.rs`).

**5. Benchmarks after a pin change.** Rule 2 of ADR-0109 asks for the times of two kernel kinds. Section 8 still says that the whole study is run again with the candidate protocol "after any CubeCL pin bump", and the degree sweep "after a CubeCL pin bump". ADR-0109 does not mention these sentences. They date from when the CPU kernels ran on CubeCL. Since M26 the native CPU backend does not use it, so a new version cannot change the CPU times. For the GPU kernels the study is short: the compile and run times in its last records (M10 and M15) add up to about 24 min on Locust and 5 min on Metal. With builds and meshes that is an estimated 45 to 60 min and 20 to 30 min.

**6. LLVM on Myriad.** Section 19 wants the LLVM of Myriad rebuilt "with every CubeCL upgrade". 0.11.4 brings another version of the bundler (23.1.0-5 instead of 23.1.0-3). Since ADR-0103 Myriad runs only when the maintainer asks or a comparison needs it.

**7. Where the fixture runs.** The last criterion of M27 needs a program that links tetraloma-device, Tetrabridge's fixture and Tetraleaf. Dependency rule 10 keeps Tetraleaf out of the workspace, and rule 6 lists the packages outside the workspace; there is none for this. Tetraleaf pins a revision of Tetrabridge of its own, so Cargo builds two crates `tetrabridge`, and a view of one is no view of the other. A scratch package showed this with Tetrabridge's present fixture. With a `[patch]` section that names one revision, Cargo resolved one crate.

**8. The public interface.** The design names the three functions but not their types. Tetrabridge has views of `f32`, `f64` and `u32` only, and its trait `Scalar` is sealed. Section 18 says that library features are "on tetraloma, forwarded to the crates concerned", and names the adapter feature on tetraloma-device only. Rule 10 wants `cubecl-environment` "for the current stream"; with point 1, no code names the type of a stream.

## Options

1. **Keep the design as written.** An adapter built by rule 5 can miss work without an error. The documentation of the adapter would state two things that are not so. The plan of M27 would have to measure the CPU kernels on three platforms, which cannot show a difference, and rebuild LLVM on Myriad, or deviate from the design.
2. **Correct the statements and fill the gaps (recommended).** The rules below. Cost: the GPU study, about an hour of machine time, and one more package outside the workspace.
3. **As 2, but without the GPU study.** The two timings of ADR-0109 are then the only ones. It saves the hour, and nobody sees a change in the other kinds before the next study.

## Recommendation

Option 2, with these rules.

1. `from_bridge` calls `Context::sync` and then takes the stream from a handle that the context's client makes. It fixes its own clone of the client to that stream. All of this happens in the call, on the thread of the context. The documentation of `from_bridge` says what nobody checks: work through a client that is not fixed to this stream, for instance a plain clone of the context's client on another thread. `sync` then succeeds without covering it, and a read can return old data.
2. A view borrows its buffer. Work on a buffer that has been dropped is safe because all work is on one ordered stream. tetraloma keeps no list of pending work.
3. After a failed completion the context refuses all further views, and the owner drops the client and its buffers. The documentation promises no recovery in the same process: on CUDA a new process is needed, and on Metal at least another stream. No test of tetraloma provokes a device fault.
4. `ParallelError` and `GraphError` get the variants `ConflictingAccess` and `Bridge(String)` too, with their conversions.
5. After a change of the CubeCL pin, the study and the degree sweep run again for the GPU kernels only, on the platforms of the Gpu class, with the candidate protocol. The CPU kernels are left out as long as they do not use CubeCL. In M27 this is part of T1, next to the two timings of ADR-0109, rule 2, which alone decide whether the task stops. The policies stay byte-identical in M27. Where the generic decision rule would now choose otherwise, the task reports it, and the maintainer decides about it separately.
6. The LLVM of Myriad is rebuilt, and env-check run there, before Myriad is next used after a CubeCL upgrade that changes the bundler. An upgrade does not wait for it.
7. A package `interop/` (`tetraloma-interop`, never published, with a lock file of its own) runs Tetrabridge's fixture at a pinned revision against the tetraloma-device of the checkout. It is outside the workspace, like `conformance/`. It names no CubeCL version, and its `[patch]` section gives one revision of Tetrabridge to the whole graph. It is the only package that reaches Tetraleaf.
8. The interface, with the feature `tetrabridge` of tetraloma-device, which tetraloma forwards under the same name:

   ```rust
   impl Client {
       pub fn from_bridge(context: &tetrabridge::Context) -> Result<Self>;
   }
   impl<T: CubeElement + tetrabridge::Scalar> DeviceBuffer<T> {
       pub fn bridge_view(&self) -> Result<tetrabridge::BufferView<'_, T>>;
       pub fn bridge_view_mut(&mut self) -> Result<tetrabridge::BufferViewMut<'_, T>>;
   }
   ```

   A buffer of another element type has no views, which the compiler reports. The client keeps a clone of the context, from which the views borrow. The feature does not need `cubecl-environment`.

**What is lost.** If 0.11.4 makes another choice faster on the GPU, M27 reports it but does not use it. Myriad cannot run CUDA jobs until its LLVM is rebuilt. Buffers of complex numbers and of 64-bit integers cannot be lent through the bridge.

## Changes if accepted

Each edit of the design carries `(ADR-0110)`.

- **Design sections:**
  - 7: **Checked Tetrabridge GPU views** (points 1 to 4 and 8), and the paragraph on `DeviceError` and `GridError`, which lists their variants and lacks the two of ADR-0109.
  - 8, "Benchmarks": **What it runs**, **Record** and **Degree sweep** say that a pin change repeats the GPU part only (point 5).
  - 11 and 34: the comments that count and list the variants of `ParallelError` and `GraphError` (point 4).
  - 16, **GPU interoperability**: a launch from another thread through a client of `from_bridge` is covered by `Context::sync`; the fixture runs from `interop/`.
  - 18: a row for `interop/` in the table of crates; rules 6 and 10; **Library features** (points 7 and 8).
  - 19: the row on the LLVM of Myriad (point 6).
- **Roadmap:** none. The criteria of M27 stay as they are.
- **Interfaces and tests:** the signatures of point 8; the two variants in four error types; a test on Metal and CUDA that launches from another thread, calls `Context::sync` and reads the new data.
- **Earlier ADRs:** amends ADR-0109 (rules 5, 9 and 11), ADR-0057 (the study after a pin change) and ADR-0004 (when LLVM is rebuilt).
- **Plans and tasks affected:** the plan of M27: points 5 and 6 concern T1, points 1 to 4 and 8 T2 and T3, point 7 T4.
- **New tasks:** none beyond those of M27.

## Decision

> accept adr 110

2027-01-01, said to the agent in a session. Option 2 applies with rules 1 to 8. Rule 5 is the version that the maintainer had agreed to just before: the GPU part of the study runs, instead of no study. No independent reviewer had read the ADR.

## Additions after the review of the plan

The review of the plan of M27 (#470) found four more places that the design has to name. They do not change rules 1 to 8.

9. **The API on the site.** Section 14 lists the features with which the API documentation is built. `tetraloma/tetrabridge` joins them, so that the three functions are on the site and `scripts/check-user-docs.sh` audits them. `scripts/build-site.sh`, `scripts/check-user-docs.sh`, `scripts/check-docs.sh` and the docs job of hosted CI follow in T2.
10. **Workspace tests.** tetraloma-testing-base turns on the feature `tetrabridge` of tetraloma-device, as it does `testing`, and hosted CI also checks the library without it. Section 18 says so in the row of tetraloma-testing-base and under "Cargo features".
11. **When `interop/` runs.** On Metal and on CUDA, at a gate when tetraloma-device, `interop/` or the CubeCL pin has changed since its last recorded pass, and after every change of the CubeCL pin. Otherwise the gate cites that pass. Sections 16 and 25 (**Standing matrix**) say so; `AGENTS.md` follows in T4.
12. **M21.** Section 34 leaves it to M21 how the host adapter of `DeviceMultilevel` handles `BackendMismatch` and `UnsupportedBackend`. The sentence also names `ConflictingAccess` and `Bridge(String)`.

**Decision on points 9 to 12**

> accept points 9 to 12 of ADR-0110

2027-01-01, said to the agent in a session. The edits are in sections 14, 16, 18, 25 and 34.
