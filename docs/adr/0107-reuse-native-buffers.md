# ADR-0107: Reuse of native CPU buffers without zeroing

Status: Accepted
Date: 2026-12-29
Decision issue: #457
Raised by: M26.T2 (#451, pull request #456)

## Context

Listing S1 says of `DeviceBuffer::uninit`: "Native CPU zeroes the entire allocation, including padding." ADR-0092 (contract 3) gives the reason, sound slices over the whole buffer, and asks for "a separate measurement" before any change. This is that measurement.

The native backend takes zeroed memory from the operating system for every buffer and returns it when the buffer is dropped. Large blocks come as fresh pages, which the system clears and maps one by one while the kernel runs, and unmaps afterwards. CubeCL keeps its memory in pools. M26.T2 found native kernels several times slower than the same kernels on CubeCL's CPU runtime. #456 fixes the kernels; what is left is mostly this.

Medians in ms at 10^6 items on the private AVX-512 VM with 7 threads, one run each, with the kernels of #456:

| Kernel | Fresh pages (today) | Reuse, zeroed again by all threads | Reuse, not zeroed | CubeCL CPU |
| --- | --- | --- | --- | --- |
| EVector f64 | 32.8 | 9.5 | 8.0 | 6.9 |
| GeomFactors f64 | 513 | 102 | 83 | 85 |
| TopologyKeys | 30.5 | 12.5 | 11.7 | 8.3 |
| Gather f64 | 2.0 | 0.6 | 0.5 | 1.8 |

Equal configurations differed by up to about 30% between runs, so the gain from reuse is clear, and zeroed against not zeroed is only an indication. Zeroing cost between 14% and 52% in eight of the nine pairs of kernel and scalar type measured one after the other. In the ninth, PermutationInfo, the zeroed run was 24% faster, which shows the size of the noise.

**Does native code rely on the zeros?** In an experiment every new native buffer was filled with a bit pattern that is NaN in f32 and f64 and an index out of range in u32, with only the padding left at zero. The default native tests of tetraloma, tetraloma-device, -topology, -geometry, -graph, -parallel, -partition and -function gave 957 passes and two failures. Both failures are assertions that a new buffer is zero. Not covered: the MPI programs, and 250 tests of tetraloma that are ignored by default.

## Options

1. **Keep the design as written.** No memory is held back, and a new buffer is always zero. The kernels above stay about 4 to 6 times slower than on CubeCL, except Gather, and no policy can change that.
2. **Reuse, and zero the block again on all threads.** Keeps the zeros. Every output is written twice, which costs most in kernels that mainly move memory, and more where many cores share the bandwidth.
3. **Reuse without zeroing (recommended).** Level with or near CubeCL. The contents of a new buffer are then unspecified on every backend. A kernel that leaves part of its output unwritten gives wrong results that can change between runs, where today it gives zeros.
4. **Huge pages instead of reuse.** Fewer page faults and no memory held back, but only on Linux: 17 ms for EVector f64 and 155 ms for GeomFactors f64.

## Recommendation

Option 3, with these rules.

1. **Contents.** After `uninit`, the elements of a native buffer are unspecified. Its padding is zero, as today. `from_host` and `zeros` do not change.
2. **Soundness.** Every block is allocated zeroed the first time, and reuse only ever sees initialised memory. The elements are plain data for which every bit pattern is valid (`Pod`), so slices over the whole buffer stay sound and no `MaybeUninit` is needed.
3. **What is kept.** Blocks of 1 MiB or more, by the client that allocated them and its clones. A request takes the smallest kept block that is large enough and at most 64 times its size. Smaller blocks go back to the allocator.
4. **Cap.** Blocks in use and blocks kept together never exceed the largest amount that was in use at one time. A block counts in full while it is in use. The oldest kept blocks are freed first.
5. **Release.** `Client::memory_cleanup` frees all kept blocks, and so does dropping the last clone of the client and its last buffer. `Client::memory_usage_bytes` reports the kept blocks in its second value, the reserved bytes, as for CubeCL.
6. **Test pattern.** In builds with debug assertions, `uninit` fills the elements of every native buffer, new or reused, with the pattern of the experiment. The test suites then fail on a kernel that relies on old contents. Release builds and benchmarks do not do this.

**What is lost.**

- A process keeps memory that it has freed. Peak resident memory rose from 2.84 to 3.30 GB in the GeomFactors benchmark and from 1.32 to 1.45 GB in the EVector benchmark, and not at all for TopologyKeys. The bound of M25 on reading meshes (twice the mesh plus 256 MiB) stays and is tested.
- A small buffer that lives long can occupy a block up to 64 times its size. Stricter limits lose the gain: with a factor of 16, GeomFactors f64 takes 329 ms, and with a factor of 2, 510 ms.
- A program that relies on zeros after `uninit` on the native backend breaks. The user book documents the zeros today. `zeros` is the replacement.

## Changes if accepted

Each edit of the design carries `(ADR-0107)`.

- **Design sections:** 7, Listing S1 (the comment of `DeviceBuffer::uninit`) and the paragraph above it (reuse, cap and release); 8, `Padding and tiles` (after `uninit`, the padding of a native buffer is zero and that of a CubeCL buffer unspecified); 16 (the test pattern).
- **Roadmap:** none. The criterion of M24 on zero-initialized padding and the memory bound of M25 stay as they are.
- **Earlier ADRs:** amends ADR-0092 (contract 3, zeroing by `uninit`; contract 4, memory reporting).
- **Interfaces and tests:** no signature changes. The rustdoc of `uninit` and the page on devices in the user book change. In `native_cpu::native_buffer_contract_and_exhaustive_error_wiring` the assertion that the elements are zero after `uninit` goes, and the one on the padding stays. The unit test `new_buffers_are_aligned_and_zero` checks the padding only. New tests cover reuse, the cap, the release, use from several threads, and the pattern.
- **Plans and tasks affected:** M26.T2 (#451): the change goes into #456, before the final measurements; the Decisions table of `docs/plans/M26.md` records the answer.
- **New tasks:** none.

## Decision

> accept ADR-0107 as written, 2026-12-29, said to the agent in a session.

Option 3 applies as written.
