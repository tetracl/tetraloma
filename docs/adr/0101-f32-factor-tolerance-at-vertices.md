# ADR-0101: f32 tolerance of geometric factors through coefficients at cell vertices

Status: Accepted
Date: 2026-12-23
Decision issue: #413
Raised by: M25.T0 (#402), review findings F-F6 and F2-F1 of pull request #410

## Context

Design section 16 (**Tolerances**; ADR-0042, ADR-0044, ADR-0046) scales the tolerance of J, det J and K by max(1, A / A_ref), with A = max_d Σ_j |∂_d ψ_j| the amplification of the nodal derivatives. `cell_points_factors` evaluates J at arbitrary points through expansion coefficients instead, J = Σ_k ∂_d φ_k Σ_j C_kj x_j. Section 16 has a factor for a pull-back through coefficients, but none for derivatives through coefficients.

At cell vertices, where the ∂_d φ_k are largest, the existing CubeCL kernel misses the f32 tolerance. A temporary probe (2026-12-23, not committed) compared it with the host reference at all vertices (not the pyramid's apex) of the `Accuracy` meshes of `visit_high_order_meshes`, p = 1–8, 147 mesh blocks. Entries are the largest error divided by the tolerance, on Metal in f32:

| p | J | det J | K | K without the ball |
| --- | --- | --- | --- | --- |
| 1–3 | 0.23 | 0.36 | 0.65 | – |
| 4 | 0.85 | **1.72** | **3.54** | **1.54** |
| 5 | 0.76 | **1.42** | **1.55** | 0.72 |
| 6 | **1.18** | **3.01** | **2.67** | **1.35** |
| 7 | 0.39 | 0.63 | **18.62** | 0.37 |
| 8 | 0.42 | 0.75 | **5.80** | 0.42 |

- 2 blocks exceed the tolerance for J, 6 for det J and 10 for K, all at p ≥ 4.
- The CPU runtime gives the same maxima for J and K; det J was measured at all vertices on Metal only. CUDA was not measured.
- In f64 the largest ratio for J and K at vertices is 0.58 (CPU runtime).
- At interior Gauss points the largest f32 ratio is 0.30.
- On the ball, J is nearly singular at the vertices: κ_F(J) / TD is 158 at p = 4, about 2,300 at p = 6 and 22,800 at p = 8. In f32, K has no correct digit there at high degree (relative error 17 at p = 7).

M25.T0 therefore compares A2's vertex in f64 only.

## Options

Let A_C = max_d Σ_k |∂_d φ_k| Σ_j |C_kj| be the worst-case amplification of derivatives through coefficients. A and A_ref stay as in section 16.

1. **Keep the design as written.** f32 accuracy at vertices stays untested.
2. **Replace max(1, A / A_ref) by max(1, A / A_ref, √(A_C / A_ref)), in f32, at cell vertices, from p = 4.** Rounding errors of independent sign add roughly like the square root of the worst case. This motivates the root; the measurements support it, but it is not a proven bound. K is not compared where its tolerance reaches 1, because such a comparison checks nothing.
   - J reaches at most 0.15 of the new tolerance, det J 0.24 and K 0.38. No block fails.
   - The factor is 1.3–185. The J and det J tolerance reaches 1.2e-4 at p = 4, 1.4e-3 at p = 6 and 1.1e-2 at p = 8, on hexahedra.
   - K is skipped on 6 of the 147 blocks: the ball at p = 6–8, both node families. J and det J are still compared there.
3. **Use the worst case, max(1, A_C / A_ref).** A true bound, but the factor reaches 34,000 and J's tolerance 2.0, which accepts any result.
4. **Use A_C relative to A_C of the p = 4 equispaced element.** The factor cancels at p = 4, where K misses the tolerance 3.5 times. K still fails on 4 blocks.
5. **Use the root-sum-square amplification,** max_d (Σ_k (∂_d φ_k)² Σ_j C_kj²)^½, relative to A_ref. Tighter than option 2, but K still fails on 3 blocks.

## Recommendation

Option 2. It is the tightest option measured under which every compared block passes, and it changes nothing in f64, below degree 4, away from vertices or for factors at quadrature points.

## Changes if accepted

- **Design section 16,** **Tolerances**, at the end of the scaling bullet: "In f32, for J, det J and K evaluated through expansion coefficients (`cell_points_factors`) at cell vertices from degree 4 on, max(1, A / A_ref) becomes max(1, A / A_ref, √(A_C / A_ref)), where A_C = max_d Σ_k |∂_d φ_k| Σ_j |C_kj|; vertices are compared separately from other points, and K is not compared where its tolerance reaches 1 (ADR-0101)."
- **Interfaces:** none.
- **Tests (M25.T2):**
  - `tetraloma_testing::reference`: an amplification for A_C and the vertex scales of J and K.
  - A2 (`check_cell_points`) compares all vertices except the pyramid's apex in f32 and f64, instead of the first vertex in f64 only.
- **Plans and tasks affected:** `docs/plans/M25.md`, A2, T2 (#404) and Decisions.
- **New tasks:** none. If the native kernels or CUDA miss the new tolerance, T2 stops and reports; it does not change the factor.

## Decision

Accepted, option 2. The maintainer's words, all said to the agent in a session on 2026-12-23:

> Yes. Larger tolerances should be allowed.

on whether section 16 should allow a larger f32 tolerance for derivatives at cell vertices;

> Show me the proposed factor and ADR-0101 before merging

and, after seeing the factor, the measurements and the alternatives:

> Yes, accept ADR-0101 and merge it once CI is green
