# ADR-0099: Expose checked Tetrabridge GPU views from tetraloma-device after M26

Status: Accepted
Date: 2026-12-22
Decision issue: #398
Raised by: Tetrabridge interoperability design

## Context

[Client](../../tetraloma-device/src/client.rs) distinguishes native CPU
from CubeCL storage. [DeviceBuffer](../../tetraloma-device/src/buffer.rs)
supports shared aliases, pads to 16 elements and exposes a checked
CubeclBufferView. ADR-0098 requires this check. Another library cannot
infer write exclusivity from a mutable borrow of just one alias.

ADR-0096 preserves the CubeCL CPU comparison through M26 before removing
that runtime. The current CubeCL 0.11.0 pin differs from Tetraleaf's
0.11.4. Changing it during the comparison could alter its baseline.

## Options

1. Keep the design as written. Callers must supply their own interop code
   or stage data through host memory. No dependency changes are needed.
2. Adopt a shared context and borrowed ranges behind an optional adapter.
   This adds version coordination and access checks while preserving
   internal storage and independent kernel implementations.
3. Replace both owning buffer implementations with one allocator. This
   couples padding, aliasing and memory budgets before exchange is tested.

## Recommendation

Choose option 2. Keep native CPU storage and existing allocation policies. Adapt the checked CubeCL view, preserving allocation identity, padding and access rules. Prototype separately and merge the adapter after M26, without changing its CPU comparison baseline.

## Changes if accepted

- Design sections: amend [design.md](../design.md) §§7, 16 and 18 for
  checked export, GPU interoperability tests and optional dependency
  direction. Preserve the native CPU and GPU policies in §8.
- Interfaces and tests: add checked Client::from_bridge(&Context) and
  DeviceBuffer<T>::bridge_view(&self). Allow bridge_view_mut only with
  exclusion across all aliases and outstanding work, otherwise refuse
  writes. Test native CPU rejection, incompatible contexts, identity
  through share(), distinct deep_clone() identity and bounds at logical
  length 101 with capacity 112. Check an empty view and alias conflicts.
- Plans and tasks affected: add M27 after M26 in [roadmap.md](../roadmap.md).
  No M24–M26 task changes. A prototype can run separately. Defer the
  dependency change and integration merge until the M26 comparison and
  CPU removal are complete. Preserve ADR-0096 and ADR-0098.
- New tasks: reconcile CubeCL pins and verify no CubeCL CPU dependency
  under all features, attach the client, export checked ranges, test
  alias and padding rules, then run the Tetrabridge M3 fixture on Metal
  and CUDA with zero intermediate host transfers. Keep Tetraleaf out of
  normal dependencies. Defer tiled QuadField packing to the consumer.

## Decision

> I accept option 2 of the Tetrabridge ADR.

2026-12-22, said to the agent in a session. Option 2 applies as written.

Amended by [ADR-0109](0109-tetrabridge-adapter.md): the CubeCL version, and the mechanism of `bridge_view_mut`.
