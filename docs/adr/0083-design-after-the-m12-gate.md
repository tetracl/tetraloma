# ADR-0083: Sections 18, 26 and A.10 after the M12 gate

Status: Accepted
Date: 2026-11-30
Decision issue: #189
Raised by: the M12 gate, findings G9–G12 (`docs/reviews/M12.md`)

## Context

The gate of M12 (at `be3e89f`) found four places where `docs/design.md` lags behind the code and workflows merged for M12, or leaves an ordering contract implicit that `tetraloma-element` relies on. At the M12 gate triage (2026-11-30), the maintainer chose to capture them in one cleanup ADR before M14's plan: "(Recommended) Draft one cleanup ADR (ADR-0083) before M14's plan covering G9–G12 (plus refcell polyset ordering test for G11)".

### 1. Vector dual matrix and subspace basis (G9)

- Section 26, "Construction", bullet "The dual basis" states: "comes from the matrix D_ij = l_i(ψ_j) over the orthonormal set ψ, inverted with `DenseLu` in f64."
- For vector `N1curl` and `RaviartThomas` subspaces on simplices, the full vector polyset `polyset(cell, p)^d` has dimension `d · polyset::dim(cell, p) > dim`, so `l_i(ψ_j)` is rectangular rather than square.
- Both the implementation (`tetraloma-element/src/ciarlet.rs:228-235`, `simplex.rs:73-197`) and the user book (`docs/user/src/fem/elements.md:268`) form the square `dim × dim` dual matrix `D_ij = l_i(w_j)` over an `L²`-orthonormal basis `w_j` of the projected vector subspace (`S` in `[dim][component][polyset]` layout), solve `D Y = I` with `DenseLu`, and obtain the basis coefficients `C = Yᵀ S`.

### 2. Tensor-cell moment spaces (G10)

- Section 26, "Construction", bullet "DOFs" names the face and interior moment spaces only for simplices (`P_{p−1}`, `P_{p−2}²`, `P_{p−3}³`) and covers tensor cells with the single phrase "tensor-product Legendre moments on quadrilaterals and hexahedra" / "on tensor cells".
- The implementation (`tetraloma-element/src/layout.rs:105-131`, `moments.rs:110-354`), verified by A1 (Symfem) and A2 (`ndelement`), uses:
  - `N1curl` on hexahedron faces: tangential vector moments against `Q_{p−1, p−2} × Q_{p−2, p−1}` (`2 p (p − 1)` DOFs);
  - `RaviartThomas` on hexahedron faces: normal moments against `Q_{p−1}` (`p²` DOFs);
  - interiors on quadrilaterals: `Q_{p−1, p−2} × Q_{p−2, p−1}` for `RTCE_p` and `Q_{p−2, p−1} × Q_{p−1, p−2}` for `RTCF_p` (`2 p (p − 1)` DOFs);
  - interiors on hexahedra: `Q_{p−1, p−2, p−2} × Q_{p−2, p−1, p−2} × Q_{p−2, p−2, p−1}` for `NCE_p` (`3 p (p − 1)²` DOFs) and `Q_{p−2, p−1, p−1} × Q_{p−1, p−2, p−1} × Q_{p−1, p−1, p−2}` for `NCF_p` (`3 (p − 1) p²` DOFs).

### 3. `polyset` basis ordering and nesting contract (G11)

- Listing E1 (`docs/design.md:2596-2600`) and `tetraloma-refcell/src/polynomials.rs:271-283` specify only the shape `[derivative][basis][point]` of `polyset::tabulate`, not the order of basis functions within the `basis` axis.
- `tetraloma-element` relies directly on two ordering properties:
  - on `Triangle` and `Tetrahedron`, Dubiner basis functions are ordered with outer index `i`, middle `j`, inner `k` (`i + j (+ k) ≤ p`), and the subset with total degree `≤ p − 1` is identically `polyset(cell, p − 1)` in the same order (`simplex.rs:24-66, 90-97`);
  - on `Quadrilateral` and `Hexahedron`, basis functions are x-fastest tensor products `k = j_0 + (p + 1)(j_1 (+ (p + 1) j_2))` of 1D orthonormal Legendre polynomials (`tensor.rs:843-924`).
- If `tetraloma-refcell` ever changed that ordering, `cargo test --workspace` would only fail indirectly; pinning the contract in Listing E1, `tetraloma-refcell`'s rustdoc, and a dedicated `tetraloma-refcell` unit test protects both M12 and downstream M15/M16 code that reads `Element::coefficients()`.

### 4. Conformance CI trigger, Listing A.1 manifest and Symfem fast-path provenance (G12)

- **CI trigger:** Section 18 (`docs/design.md:1943`) and A.10 (`:2173`) say the conformance job runs "nightly; every ndelement pin bump". `.github/workflows/conformance.yml:2-14` runs on every push touching `conformance/**`, `tetraloma-refcell/**`, `tetraloma-element/**` or `tetraloma-dims/**` (plus nightly and manual), and M12's plan (`docs/plans/M12.md:59`) relies on that push trigger for A2.
- **Listing A.1 manifest:** `docs/design.md:2214-2240` omits the `[[bin]]`, `[workspace]`, `[profile.dev] opt-level = 3`, and `[profile.dev.package."*"] opt-level = 3` sections present in `conformance/Cargo.toml` (the profile blocks were required by ADR-0080).
- **Symfem 3D fast-path provenance:** A.10 ("Fixtures" and "Oracles", `docs/design.md:2172, 2185`) says `hcurl_hdiv_dofs_symfem.json` is written "from the pinned Symfem". On 3D cells at `p = 3..=8`, unmodified Symfem 2025.12.0 triggers symbolic rational LU inside `IntegralMoment.__init__`, so `scripts/fixtures/element/generate.py` scopes an in-process patch `_symfem_entity_dofs_only()` to 3D cells (reading sub-entity DOF counts without building symbolic dual matrices) while cross-checking 3D `p = 1, 2` against unmodified Symfem on every run (and A2 independently verifies all `entity_dofs` lengths against `ndelement` for `p = 1..=8`). This is documented in `scripts/fixtures/element/README.md` but not in A.10.

## Options

1. **Keep the design as written.** Section 26 keeps a scalar-only dual-matrix formula and omits tensor-cell moment spaces; `polyset`'s ordering remains an undocumented cross-crate assumption; section 18 and A.10 stay out of sync with `conformance.yml`, `conformance/Cargo.toml` and `generate.py`. Later reviews will report the same four gaps again.
2. **Update sections 18, 26 and A.10 to match the merged M12 implementation and pin `polyset` ordering.** Document the orthonormal subspace dual solve, tensor-cell moment spaces, `polyset` basis ordering/nesting, conformance CI trigger, Listing A.1 manifest, and Symfem 3D fast-path provenance with `(ADR-0083)` markers, and add a small follow-up commit/PR pinning the `polyset` ordering in `tetraloma-refcell` rustdoc and unit tests.

## Recommendation

Option 2. Every item documents behaviour already merged and verified in M12, and pinning `polyset`'s ordering contract in Listing E1 and `tetraloma-refcell` protects M15/M16 (which consume `Element::coefficients()` directly).

## Changes if accepted

For option 2. Every design edit carries the marker `(ADR-0083)`.

- **Design sections:**
  - **Section 18, CI matrix, row `conformance`, "Trigger":** "nightly; every ndelement pin bump" becomes "pushes touching `conformance/`, `tetraloma-refcell/`, `tetraloma-element/` or `tetraloma-dims/`; nightly; every ndelement pin bump (ADR-0083)".
  - **A.10, "Conformance setup", bullet "Fixtures":** note after "refuses any other version" that on 3D cells `generate.py` bypasses Symfem's symbolic `IntegralMoment` construction to read sub-entity DOF counts directly, cross-checking 3D `p = 1, 2` against unmodified Symfem on every run (ADR-0083).
  - **A.10, "Conformance setup", bullet "CI":** add "on pushes touching `conformance/`, `tetraloma-refcell/`, `tetraloma-element/` or `tetraloma-dims/`," alongside nightly and every ndelement pin bump (ADR-0083).
  - **A.10, Listing A.1 manifest:** add `[[bin]]`, `[workspace]`, `[profile.dev] opt-level = 3`, and `[profile.dev.package."*"] opt-level = 3` (ADR-0080, ADR-0083) to match `conformance/Cargo.toml`.
  - **Section 26, Listing E1, `polyset::tabulate`:** document the basis ordering contract — Dubiner `(i, j[, k])` order on triangles and tetrahedra with degree `≤ p − 1` prefix matching `polyset(cell, p − 1)`, and x-fastest tensor order `j_0 + (p + 1)(j_1 + (p + 1) j_2)` on quadrilaterals and hexahedra (ADR-0083).
  - **Section 26, "Construction", bullet "DOFs":** state the tensor-cell moment spaces explicitly (`N1curl` hexahedron faces `Q_{p−1,p−2} × Q_{p−2,p−1}`, `RT` hexahedron faces `Q_{p−1}`, and the anisotropic interior moment spaces matching `RTCE`/`RTCF`/`NCE`/`NCF`; ADR-0083).
  - **Section 26, "Construction", bullet "The dual basis":** state that for scalar Lagrange `D_ij = l_i(ψ_j)` over `polyset` `ψ`, while for vector subspaces `D_ij = l_i(w_j)` over an `L²`-orthonormal basis `w_j` of the projected subspace (`S` in `[dim][component][polyset]`), inverted with `DenseLu` in `f64` to give `C = Yᵀ S` (ADR-0083).
- **Process documents:** `docs/adr/README.md`, add the row for ADR-0083.
- **Interfaces and tests:** no public signature changes. Follow-up code change (separate from this ADR commit, or in a small follow-up PR) adds the ordering contract to `tetraloma-refcell::polyset::tabulate` rustdoc and a unit test in `tetraloma-refcell` pinning Dubiner nesting and tensor x-fastest order (G11).
- **Plans and tasks affected:** none open; M14–M16 plans build on section 26.
- **New tasks:** none (G11's refcell rustdoc + unit test is tracked alongside M12 follow-up #186/#187 or as a small standalone PR once accepted).

## Decision

> (Recommended) Accept ADR-0083 with Option 2 (apply design edits to sections 18, 26 and A.10 with (ADR-0083) markers + docs/adr/README.md row on PR #190, and open/track the refcell polyset ordering rustdoc/unit test), 2026-11-30, said to the agent in a session.
