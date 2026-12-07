# ADR-0088: `GridFunctionRef::geometry` `FieldScalar` bound (Listing F2)

Status: Accepted
Date: 2026-12-06
Decision issue: #265
Raised by: M15.T0a (#248, PR #264 Round 1 review findings A-F1 / F-F1)

## Context

Section 29 of `docs/design.md` (Listing F2, lines 2983–2987) specifies:

```rust
/// A read-only function that shares its coefficients, such as the geometry.
pub struct GridFunctionRef<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> { /* space, shared L-vector */ }
impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F> {
    /// Requires a space from FunctionSpace::geometry (otherwise SpaceMismatch); values relative to origin() (ADR-0087).
    pub fn geometry(space: &'a FunctionSpace<'a, G>) -> Result<Self>;
}
```

This `impl` block does not compile as written:

- `DeviceGrid::F` (`tetraloma-geometry/src/grid.rs:50`) has the bound `type F: Real;`.
- `Real` (`tetraloma-device/src/precision.rs:30`, Listing B3) is `pub trait Real: Float + CubeElement`, without `FieldScalar<Real = Self>` as a supertrait.
- `FieldScalar` (`tetraloma-device/src/precision.rs:108–134`) is implemented only for the four concrete scalar types `f32`, `f64`, `Complex<f32>` and `Complex<f64>`.
- Instantiating `GridFunctionRef<'a, G, G::F>` in `impl<'a, G: DeviceGrid>` therefore fails with `E0277: the trait bound <G as DeviceGrid>::F: FieldScalar is not satisfied`.

The same bound is already required whenever generic code over `G: DeviceGrid` instantiates `GridFunction<'a, G, G::F>` (for example `tetraloma-function/src/function.rs:421` writes `F: Real + FieldScalar<Real = F>`).

## Options

1. **Keep the design as written.**
   - Does not compile (`E0277` on `impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F>`), blocking M15.T0a (#248) and all downstream M15 tasks.
2. **Add `where G::F: FieldScalar<Real = G::F>` to `impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F>` in Listing F2 (recommended).**
   - Leaves `tetraloma-device` (`Real`, Listing B3) and `DeviceGrid` untouched (zero foundation-crate churn and no cyclic supertrait between `Real` and `FieldScalar`).
   - Concrete meshes (`Mesh<f32, ...>`, `Mesh<f64, ...>`) satisfy the bound automatically with no annotation at call sites.
   - Generic downstream code written over `G: DeviceGrid` alone must add `where G::F: FieldScalar<Real = G::F>` to call `GridFunctionRef::geometry` (the same bound already required to construct `GridFunction<'_, G, G::F>`).
3. **Add `FieldScalar<Real = Self>` as a supertrait of `Real` in `tetraloma-device` (`pub trait Real: Float + CubeElement + FieldScalar<Real = Self>`).**
   - Listing F2 compiles verbatim with no extra `where` clause, and any generic function over `G: DeviceGrid` can construct both `GridFunction<'_, G, G::F>` and `GridFunctionRef<'_, G, G::F>::geometry` without repeating a `FieldScalar` bound.
   - Modifies `tetraloma-device` (a foundation crate outside M15's scope, amending Listing B3) and introduces a cyclic associated-type supertrait (`Real: FieldScalar<Real = Self>` with `FieldScalar { type Real: Real; }`).

## Recommendation

Option 2. It is a one-line fix in Listing F2 that matches `GridFunction<'a, G, G::F>`, keeps concrete call sites unchanged, and avoids modifying the foundation crate `tetraloma-device` or introducing a cyclic supertrait on `Real`.

## Changes if accepted

For Option 2 (if Option 3 is chosen instead, amend Listing B3 in `docs/design.md` section 4 and `tetraloma-device/src/precision.rs` instead of Listing F2):

- **Design sections:** `docs/design.md` section 29, Listing F2 (`impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F> where G::F: FieldScalar<Real = G::F>`), marked `(ADR-0088)`.
- **Process documents:** `docs/adr/README.md`, add the row for ADR-0088.
- **Interfaces and tests:** `tetraloma-function/src/function.rs` keeps `where G::F: FieldScalar<Real = G::F>` on `impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F>` (no change to `tetraloma-device` or `tetraloma-geometry`).
- **Plans and tasks affected:** `docs/plans/M15.md` (`T0a` #248, `T1a`).
- **New tasks:** none.

## Decision

> all options as recommended. accept adr 88, 2026-12-06, said to the agent in a session.

Option 2 (the recommendation) applies as written. The design, ADR index and M15 plan edits are applied in this pull request.
