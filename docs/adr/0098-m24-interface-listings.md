# ADR-0098: Reconcile the M24 device, error and MPI listings

- Status: Accepted
- Date: 2026-12-16
- Decision issue: #373
- Raised by: M24 gate G3 and G4 at `ec7e2d0` (#345)

## Context

A caller following [Listing S1](https://github.com/tetracl/tetraloma/blob/ec7e2d0b2a8ffd642f41323a6c33fff646f6a567/docs/design.md#L776) would store a CubeCL
handle in every buffer and call `buffer.arg()` directly. A caller following
the [§7 prose](https://github.com/tetracl/tetraloma/blob/ec7e2d0b2a8ffd642f41323a6c33fff646f6a567/docs/design.md#L875) and ADR-0092 would first obtain a checked
view. Only the second form works with the merged M24 interface.

- [The buffer implementation](../../tetraloma-device/src/buffer.rs#L131)
  uses CubeCL's empty allocation on that backend and zero-initialized
  aligned memory on native CPU. The raw handle and kernel argument methods
  belong to [the view](../../tetraloma-device/src/buffer.rs#L520).
  The A1 and A2 tests exercise this distinction.
- Listings S2c and G2 describe eight parallel error variants.
  [ParallelError](../../tetraloma-parallel/src/error.rs) now has ten,
  including `BackendMismatch` and `UnsupportedBackend`. GraphError has
  those ten plus two partitioning variants. The host PartitionError
  has no direct equivalents for the two new backend errors.
- The walkthrough still initializes MPI with Single. The [MPI harness](../../tetraloma-mpi-tests/src/lib.rs)
  requests Funneled and caps native work if only Single is provided.
  The PT-Scotch text also assumes Single.
- The book guidance in §14 keeps an optional CubeCL CPU runtime after
  the M26 transition. ADR-0096 removes it at the end of M26, following
  the comparison benchmarks and maintainer sign-off.

## Options

1. Keep the design as written. Readers must know which listings predate
   the accepted ADRs and consult the implementation to resolve conflicts.
2. Update the examples, listings and crate table to express the accepted
   M24 interfaces. Retain the current transition schedule. In §34, limit
   the one-to-one conversion claim to variants shared by the host and
   device errors. Require the future DeviceMultilevel design to resolve
   the two backend cases before implementing that adapter.
3. Mark the old listings as historical and point readers to the source.
   This avoids duplicating signatures but leaves the public contract
   incomplete for subsequent milestones and interface reviews.

## Recommendation

Choose option 2. It gives callers one usable interface and lets future
reviews compare the code with the design. It leaves the choice of any
new host error or numeric code to the partitioner decision.

## Changes if accepted

Mark each affected design passage with `(ADR-0098)`.

- **§§4–5.** Use the owned tetraloma client in mesh storage, wrap CubeCL
  devices explicitly, propagate the result of `Device::client()`, and
  take kernel arguments through checked views. Show Funneled initialization,
  the Single fallback and rank-thread-only MPI calls.
- **§7, Listing S1 and backend selection.** Show the opaque owned
  `Client`, the non-exhaustive `Device::{Cpu, CpuWithThreads(usize),
  CubeCl(cubecl::Device)}`, the native CPU constructors, `from_cubecl`,
  `Client::as_cubecl() -> Option<&cubecl::prelude::Client>`,
  `is_native_cpu`, fallible synchronous `sync` and `Device::client() -> Result<Client>`.
  Keep buffer internals opaque. Show `allocation_id() -> AllocationId`
  and `as_cubecl() -> Result<CubeclBufferView<'_, T>>` on the buffer,
  with `len`, `padded_len`, `handle`, unsafe `arg` and unsafe `vector_arg`
  on the view. Distinguish zeroed native padding on allocation from
  unspecified CubeCL `uninit` padding. Preserve the existing rules for
  aliasing, mixed backends, foreign servers and unsupported accessors.
- **§11 Listing S2c and §34 Listing G2 and Errors.** Include both new
  backend variants, correct the counts and qualify the host conversion
  as in option 2. Preserve the established codes and collective agreement.
- **§12 and §18.** Correct the MPI level without relaxing the restriction
  on threaded PT-Scotch. Show that tetraloma-device owns Client and Device.
  The facade exports both, AllocationId and CubeclBufferView at its root.
  Its prelude includes Client and Device.
- **§14.** Keep CubeCL CPU examples during the transition, then use the
  native CPU and CubeCL GPU examples after the M26 switchover. Remove
  the optional post-transition CPU runtime from the guidance.
- **Interfaces and tests.** No change to runtime behavior, public signatures,
  test assertions, tolerances, protected files or CI. Check the revised
  listings against M24 A1, A2 and A6, the exhaustive error tests, the
  device guide and the facade exports.
- **Milestones and tasks.** M24 T0a, T2 and T6 remain closed. M25 and M26
  retain their scope. M21's DeviceMultilevel design must address the
  host conversion before its implementation. No new code task, roadmap
  change or change to the M24 verification set is proposed. Add the ADR
  index entry on acceptance.

## Decision

> accept adr 98 with recommended option

Said to the agent in a session on 2026-12-16. The recommended option was option 2.
