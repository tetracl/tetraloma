---
name: verify
description: Run tetraloma's pre-commit checks - formatting, clippy and the tests of the crates touched by the pending change. Use before every commit of code changes.
allowed-tools: Bash(cargo fmt *) Bash(cargo clippy *) Bash(cargo test *) Bash(scripts/test-cpu.sh *) Bash(scripts/remote-dev.sh *) Bash(git diff *) Bash(git status *) Bash(bash -n *) Bash(shellcheck *)
---

# Pre-commit checks

1. This is the `quick` tier of `AGENTS.md`, run before each commit of code changes.
2. Find the touched crates: list the changed paths with `git status --porcelain` and
   `git diff --name-only HEAD`, and map each path to the workspace crate that contains it.
   Changes only under `docs/`, `.agents/`, `.claude/` or to `*.md` files need no checks.
3. Run, stopping at the first failure:
    1. `cargo fmt --all -- --check` locally on the M6. If it fails, run `cargo fmt --all` and
       include the result in the commit.
    2. When hosted CI runs on the repository and `scripts/remote-dev.sh --check` succeeds
       (routine CPU offload to `a4000`, ADR-0093), offload clippy and CPU tests to `a4000`
       (falling back to the local Mac when hosted CI is unavailable, `a4000` is unconfigured or
       unreachable, or when testing macOS-specific paths):
       - `scripts/remote-dev.sh -- cargo clippy -p <crate> --all-targets -- -D warnings`
         (local fallback: `cargo clippy -p <crate> --all-targets -- -D warnings`).
       - For a CubeCL crate, when hosted CI runs, run only the tests the change adds or edits and
         the test modules of the code it changes, by name:
         `scripts/remote-dev.sh -- scripts/test-cpu.sh -p <crate> -- <filter>...`; hosted CI runs the
         rest (ADR-0100, ADR-0103). For a host-only crate, or without hosted CI, run the whole crate:
       - `scripts/remote-dev.sh -- scripts/test-cpu.sh -p <crate>` (or `--device native-cpu -- cargo test -p <crate>`
         when verifying M24–M26 native CPU paths; local fallback: `scripts/test-cpu.sh -p <crate>`
         on the Mac or `cargo test -p <crate>` on Linux, ADR-0073).
    3. If `conformance/` or `tetraloma-refcell` changed: `cargo test --manifest-path conformance/Cargo.toml`
       when BLAS/LAPACK is available locally; otherwise say it was skipped.
    4. If shell scripts under `scripts/` or workflows under `.github/workflows/` changed: `bash -n <script>` for each, and `shellcheck <script>`
       when shellcheck is installed (plus `scripts/tests/remote-dev.sh` when `scripts/remote-dev.sh` changed, and
       `scripts/tests/ci-*.sh`, `scripts/check-ci-shards.sh` and, when installed, `actionlint` when
       hosted CI's workflows or scripts changed, `scripts/tests/full-tests-due.sh` when
       `scripts/full-tests-due.sh` changed, and `scripts/full-tests.sh --check` when that script
       or a test named by degree changed).
    5. `tools/env-check/` is outside the workspace: if it changed, run the commands above with
       `--manifest-path tools/env-check/Cargo.toml`.
4. Report in at most ten lines: each command and its result, plus the first error if one failed.
   Do not commit when a check fails; fix it first, or explain why it cannot be fixed in this task.

GPU backends, MPI, remote HPC targets and the full workspace run are not part of this check; they
belong to the `full` tier before a pull request is marked ready (CUDA when the task changed
kernels) and to the `milestone` tier at the gate (`AGENTS.md`, Checks).
