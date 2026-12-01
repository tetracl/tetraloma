# ADR-0084: DefElement verification bridge, §18 layout and CI

Status: Accepted
Date: 2026-12-01
Decision issue: #202
Raised by: #188 (M12 gate finding G15; draft PR #201 Round 1 review: Adversarial F1, F2; Fidelity F1, F2, F3)

## Context

Appendix A.10 of `docs/design.md` states under "Oracles for elements and grid functions":

> **DefElement verification:** tetraloma is registered there after M12.

DefElement's automated verification runner (`verify.py` in `DefElement/DefElement`) is written in Python and calls each registered library's `verify()` implementation to retrieve `entity_dofs` and tabulate basis functions on DefElement reference cells. Existing verified libraries expose either a Python package (`basix`, `fiat`, `symfem`, `ndelement`) or a Julia bridge (`ferrite` via `juliacall`).

`tetraloma` has no Python bindings (`docs/design.md`, MIN-19) and is not yet published on crates.io. At the same time, `tetraloma-element` is pure host Rust depending only on `tetraloma-dims` and `tetraloma-refcell` (dependency rule 8), so a minimal standalone CLI binary outside the main workspace can expose `tetraloma-element` to DefElement with zero external crate dependencies and an ~8 s build via `cargo install --locked --git`.

Draft PR #201 implemented `tools/defelement-verify` (`tetraloma-defelement-verify`) and verified 42/42 DefElement `verify.py` examples plus 27/27 direct extra checks against `DefElement/DefElement` (`4f40dcc`) and `symfem` (`1d2ac02`). Round 1 review raised three design-level findings:

1. **§18 workspace layout and dependency rule 6 (blocking: Adversarial F1, Fidelity F1):** §18's table lists every crate inside and outside the workspace (`conformance/`, `tools/env-check`), and rule 6 gives the root `Cargo.toml` exclude list verbatim (`exclude = ["conformance", "tools/env-check"]`). Adding `tools/defelement-verify` changes both.
2. **A.10 verification mechanism and CLI contract (blocking: Fidelity F2):** Appendix A.10 does not specify the verification mechanism or external CLI interface (`--version`, `entity-dofs`, `tabulate`, text/JSON framing, axis transposition `[point][basis][component]` → `[point][component][basis]`, exit codes `0/1/2/3`), which the upstream `DefElement/DefElement` adapter will depend on.
3. **§18 CI matrix and workflow coverage (should-fix: Adversarial F2, Fidelity F3):** Because `tools/defelement-verify` is excluded from the workspace, `cargo fmt --all`, `cargo clippy --workspace`, `cargo test --workspace`, and `conformance.yml` do not build, lint, or test it. A later change to `tetraloma-element` could silently break the DefElement bridge without CI noticing.

## Options

1. **Keep the design as written.** Do not add `tools/defelement-verify` to the repository or to `Cargo.toml`'s `[workspace] exclude`. Close PR #201 without merging, and either register tetraloma on DefElement with `verification = False` (code snippets only, falling short of A.10's "DefElement verification") or defer verification until Python bindings or another external wrapper exists in a separate repository.
2. **Accept `tools/defelement-verify` in §18 and A.10, and wire its checks into the `conformance` CI job (Recommended).** Add `tools/defelement-verify` to the §18 "Workspace layout" table and rule 6 (`exclude = ["conformance", "tools/env-check", "tools/defelement-verify"]`), document the CLI bridge and its contract in Appendix A.10, and extend the `conformance` job (§18 "CI matrix" and `.github/workflows/conformance.yml`) to trigger on `tools/defelement-verify/**` and run `fmt --check`, `clippy --all-targets -D warnings`, and `cargo test` for `tools/defelement-verify/Cargo.toml` alongside `conformance/`. Keeps `tetraloma-element` free of extra dependencies (rule 8 intact), keeps the CLI contract guarded by CI on every element/refcell/dims change, and requires no new CI runner or external crates.
3. **Accept `tools/defelement-verify` in §18 and A.10 without CI changes.** Record the crate in §18 and A.10, leave `.github/workflows/conformance.yml` unchanged, and rely on manual runs of `tools/defelement-verify` tests. Avoids touching CI now, at the cost of allowing silent breakage when `tetraloma-element` evolves.

## Recommendation

Option 2. `tools/defelement-verify` has zero external dependencies, builds and tests in under 2 seconds in CI, preserves every existing dependency rule (including rule 8 on `tetraloma-element`), and mirrors `tools/env-check` cleanly. Wiring its 8 tests into the existing `conformance` job (which already triggers on `tetraloma-dims/`, `tetraloma-refcell/`, and `tetraloma-element/`) guarantees the external DefElement adapter cannot silently break.

## Changes if accepted

- Design sections:
  - `docs/design.md` §18 ("Workspace layout" table): add row for `tools/defelement-verify (outside the workspace)` depending on `tetraloma-dims`, `tetraloma-refcell`, and `tetraloma-element` (path), zero external crates.
  - `docs/design.md` §18 ("Dependency rules", rule 6): update `exclude = ["conformance", "tools/env-check"]` to `exclude = ["conformance", "tools/env-check", "tools/defelement-verify"]`.
  - `docs/design.md` §18 ("CI matrix", `conformance` row) *(Option 2 only)*: note that the `conformance` job also triggers on `tools/defelement-verify/` and runs `fmt`, `clippy`, and `test` on `tools/defelement-verify/Cargo.toml`.
  - `docs/design.md` Appendix A.10 ("Conformance setup", "CI" bullet; "Oracles for elements and grid functions", "DefElement verification" bullet): update the conformance CI trigger/checks line for `tools/defelement-verify` *(Option 2)*, and document `tools/defelement-verify` (`tetraloma-defelement-verify`), its `cargo install --locked --git` installation, its CLI subcommands (`--version`, `entity-dofs`, `tabulate`), its `[point][component][basis]` output layout, and its exit-code contract (`0` ok, `1` internal/I/O, `2` usage/malformed stdin, `3` `ElementError::Unsupported`).
  - `docs/adr/README.md`: add row for ADR-0084.
- Interfaces and tests:
  - No published crate API changes; `tools/defelement-verify` is unpublished (`publish = false`).
  - Under Option 2, PR #201 (or a follow-up commit on it) adds `tools/defelement-verify/**` to `.github/workflows/conformance.yml` paths and runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` with `--manifest-path tools/defelement-verify/Cargo.toml`.
- Plans and tasks affected:
  - Issue #188 (M12 gate G15) and draft PR #201.
- New tasks:
  - None (PR #201 carries the tool and, under Option 2, the `conformance.yml` update; upstream registration remains tracked on #188).

## Decision

> "(Recommended) Option 2: Accept ADR-0084 — record tools/defelement-verify in §18 and Appendix A.10, and wire its fmt/clippy/test checks into .github/workflows/conformance.yml (PR #201 carries conformance.yml)", 2026-12-01, said to the agent in a session.
