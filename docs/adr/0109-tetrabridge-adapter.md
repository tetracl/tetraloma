# ADR-0109: CubeCL 0.11.4 and the rules of the Tetrabridge adapter

Status: Accepted
Date: 2027-01-01
Decision issue: #467
Raised by: proposal from Tetrabridge for the plan of M27

## Context

ADR-0099 adds a checked Tetrabridge adapter in M27. Three points are open before M27 can be planned. They can be decided one by one.

**A. The CubeCL version.** Design section 2 (fixed decision 2) pins 0.11.0. Tetrabridge and Tetraleaf pin 0.11.4. Libraries can share buffers only if the program has one `cubecl-runtime`, and exact pins on two versions do not resolve. The criterion of M27 says "after reconciling the CubeCL pin", without a version.

- There are more pins than the two that the design names: `cubecl-common` and `cubecl-environment` in `tetraloma-device/Cargo.toml`, and `cubecl` in `tools/env-check/Cargo.toml`. Cargo refuses the workspace if only the two move.
- A scratch copy of `main` (`bcd42e5`) with every pin at 0.11.4 needed no source change. Clippy passes on the workspace with all targets, `scripts/check-workspace-deps.sh` passes, and the 276 tests and doc examples of tetraloma-device pass on Metal (`metal-native`, M3 Max). Not run: the other crates' tests, CUDA, Vulkan, MPI and benchmarks.
- The sources of cubecl-server, cubecl-cuda and cubecl-metal are the same in both versions. Changed are, among others, the code generators (cubecl-cpp, cubecl-llvm, cubecl-spirv), cubecl-wgpu, where a loop reads its condition (cubecl-core), and how the idle device thread waits (cubecl-common). Generated kernels and timings can therefore differ.

**B. How `from_bridge` recognises the backend.** ADR-0099 asks it to reject incompatible contexts and does not say how. The fixture of Tetrabridge M3 counts transfers in a server that wraps CubeCL's own. A check of the server's type would refuse that client. Tetraleaf compares `Client::name` with `metal` and `cuda`. tetraloma already tells CubeCL runtimes apart by name (`stages_in_pinned_memory`).

**C. How `bridge_view_mut` shows exclusive access.** The design allows it "only when exclusive write access holds across all `share()` aliases and no conflicting outstanding work exists", and names no mechanism. `&mut self` does not exclude a second `DeviceBuffer` made by `share()`. A probe on Metal with CubeCL 0.11.4 gave:

| Situation | `Handle::can_mut` |
| --- | --- |
| One `DeviceBuffer`, from `from_host`, `zeros`, `uninit` or `deep_clone`, before and after `sync` | true |
| A `share()` or a clone of the raw handle exists | false |
| That alias is dropped again | true |
| A launch argument from `CubeclBufferView::arg` exists | true: **not counted** |

CubeCL keeps one handle itself from the creation on, and `can_mut` allows for it.

Counting aliases does not cover work that an alias started on another thread before it was dropped. CubeCL gives each thread its own stream, and `Context::sync` covers only the stream of the context's thread. In the probe, a buffer that another thread made with an ordinary client was on another stream. With a client whose stream is fixed (`Client::set_stream`) it was on the stream of the context.

## Options

1. **Keep the design as written.** The pin stays at 0.11.0, and the plan of M27 chooses the checks. The adapter cannot be built against Tetrabridge as it is: Tetrabridge and Tetraleaf would have to go back to 0.11.0. The question of point C comes back in the first task that meets it.
2. **Move to 0.11.4, recognise by name, and check aliases and the stream (recommended).** The rules below. `bridge_view_mut` is a safe function. Cost: the full runs of a pin change, and one `unsafe` call in tetraloma-device.
3. **As 2, but make `bridge_view_mut` an `unsafe` function, without fixing the stream.** The caller promises that no other thread has work on the buffer. Simpler, but nothing finds a broken promise, and the design asks for a checked export.

## Recommendation

Option 2, with these rules.

**A. Version**

1. Every CubeCL pin of the repository moves to `=0.11.4` in one task, the first of M27, before any adapter code.
2. The policies of section 8 stay byte-identical. The task runs the standing matrix and the full-range CUDA run, which a pin change makes due (ADR-0103). It also times EVector and GeomFactors at 10^6 items in f32 before and after the change, one run each on Locust and on the local Mac. A slowdown of more than 10% that a second run confirms stops the task for a decision.

**B. `Client::from_bridge(&Context)`**

3. It accepts a context whose `Client::name` is `cuda` or `metal`, the runtimes on which Tetrabridge is tested, and refuses every other one with `UnsupportedBackend`. It never checks the type of the server.
4. It calls `Context::sync` once. This refuses a context that has failed and a call from a thread other than the context's.
5. It clones the client of the context and fixes the clone to the current stream, which rule 4 has shown to be the stream of the context's thread. All work of the tetraloma client and its clones is then in order with the work of the other participants, whatever thread submits it. Tetrabridge advises against `set_stream` on a context because it can change the stream. Here it keeps the stream, and the client inside the context is untouched.

**C. Views**

6. `bridge_view` and `bridge_view_mut` refuse a buffer whose client does not come from `from_bridge` with `UnsupportedBackend`, as they do for a native one.
7. `bridge_view_mut` refuses unless `Handle::can_mut` holds. The caller drops its aliases first. Earlier work on the buffer needs no wait, because it is on the same ordered stream.
8. Launch arguments are not counted. Making one is `unsafe`, and the safety section of `arg` and `vector_arg` gets the sentence that no argument of a buffer may be launched while a writable view of it exists.
9. `DeviceError` gets two variants: `ConflictingAccess` for rule 7, and `Bridge(String)` with the message of any other refusal by Tetrabridge. They exist without the feature too, and `GridError` gets the same two: its conversion from `DeviceError` covers every variant and panics on an unknown one, and tetraloma-topology does not know the feature.
10. With the feature, a `DeviceBuffer` carries a Tetrabridge `AllocationId` from its creation, and `share()` keeps it. tetraloma's own `AllocationId` does not change.
11. Lifetime: a view borrows its buffer, and a queued launch holds its allocation until it has run. After a failed completion the context refuses all further views. The owner then drops the client and its buffers and starts again with a new context. tetraloma adds no mechanism of its own for this.

**What is lost.** A buffer that has an alias, used or not, cannot be written through the bridge. Threads that share a bridged client share one stream. Vulkan and HIP contexts are refused until Tetrabridge is tested there. Rule 11 rests on the documentation and source of CubeCL and Tetrabridge; no device fault was provoked for it.

## Changes if accepted

Each edit of the design carries `(ADR-0109)`.

- **Design sections:** 2 (fixed decision 2); 7 (**Checked Tetrabridge GPU views**: rules 3 to 11; `DeviceError`); 11 (the comment of Listing S2b); 16 (**GPU interoperability**: the tests below); 18 (rule 10: the feature also needs `cubecl-environment`, for the stream); 22 and 23 (the pins, with the two in `tetraloma-device/Cargo.toml` and the one in `tools/env-check`); 19 (the two rows that name the pin). The API caveat in section 1 says that the sketches follow 0.11.0 and that the pin is 0.11.4.
- **Roadmap, M27:** bullet 1 names 0.11.4. Bullet 2 names the runtimes of rule 3. Bullet 4 says "refuses writes whenever an alias exists, and keeps all work of the client on the context's stream" instead of "whenever an alias or outstanding work conflicts". The last bullet does not change; the order agreed on #467 (adapter first, then Tetrabridge M3, then the gate) goes under Runs.
- **Interfaces and tests:** the two variants of rule 9 in `DeviceError` and `GridError`, with their conversion. Tests on Metal and CUDA: a wrapping server is accepted; the names `cpu`, `hip` and wgpu's are refused; a call from another thread is refused; a buffer made on another thread is on the context's stream; `bridge_view_mut` is refused with a `share()` and with a raw handle clone, and accepted after they are dropped.
- **Earlier ADRs:** amends ADR-0099 (the version, and the mechanism of `bridge_view_mut`).
- **Plans and tasks affected:** the plan of M27, which does not exist yet. No open task.
- **New tasks:** none beyond those of M27.

## Decision

> accept ADR-0109 as written

2027-01-01, said to the agent in a session. Option 2 applies as written, with rules 1 to 11. No independent reviewer had read the ADR.
