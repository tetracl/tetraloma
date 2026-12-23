# ADR-0100: Hosted CI is the workspace CubeCL CPU run of a task pull request

Status: Accepted
Date: 2026-12-23
Decision issue: #411
Raised by: Maintainer question on the duration of M25.T0 (#402)

## Context

Design §§16, 17, 18 (`CI matrix`) and 25 (`Standing matrix`), with ADR-0073 and ADR-0093, have the CPU backend run on every change on the local Mac or, offloaded, on `a4000`. The `quick` tier runs all CPU tests of each touched crate before a commit, and the `full` tier runs the workspace CPU tests before the draft pull request is opened. Measured in M25.T0 (pull request #410, 2026-12-23), a task that adds only test code:

1. **The offloaded workspace run took 118 min** (13:23–15:21). Metal, local MPI and a release check ended after 51 min; the task then waited 67 min for this run alone. `tetraloma`'s integration tests took 3,131 s of it, against 504 s on Metal.
2. **The `quick` rerun of `tetraloma` after the review fixes took about 55 min.**
3. **The cause is CubeCL, not the machine.** CubeCL crates run at `--test-threads=1` (C14), and CubeCL's CPU workers spin at barriers and on queued kernels (C21, C24; `docs/cubecl-upstream.md`).
4. **Hosted CI runs the same tests.** `cpu`, `cpu-tetraloma-*` and `cpu-function-*` together cover the debug workspace suite on Linux x86-64, with the Python oracles that `a4000` skips; `scripts/check-ci-shards.sh` checks the shard coverage. The run for #410 took 40 min.
5. **The order adds to it.** Hosted CI and the first review round started only after the 118 min run, and the review fixes then required another CI run.

## Options

1. Keep the design as written. Each check-and-fix cycle of a task that touches `tetraloma` takes 2–3 h, most of it repeating hosted CI.
2. Hosted CI on the head commit is the workspace CubeCL CPU run of a task pull request. `quick` runs the affected tests of a CubeCL crate instead of the whole crate, and the draft pull request, `full`, hosted CI and the first review round start together. A CubeCL CPU failure then appears after the push instead of before it, and a review may read a commit whose tests are still running. The estimated cycle is 45–50 min.
3. Run the offloaded suite as parallel shards on separate cores of `a4000`. Untested; it needs changes to `scripts/remote-dev.sh`, takes more of a shared machine and still repeats hosted CI.

## Recommendation

Option 2.

## Changes if accepted

- Design sections: 16 (rows `Local Mac` and `A4000 workstation` of the targets table), 17 (introduction; rows `Local Mac` and `A4000 workstation`), 18 (`CI matrix`, `local` row), 25 (`Standing matrix`).
- Interfaces and tests: none. No test, tolerance, script, workflow or protected path changes. Clippy, Metal, MPI, CUDA after kernel changes and the `milestone` tier stay as they are; the gate still runs the whole CPU suite on the local Mac at `scalar` and `widest`.
- Process documents: `AGENTS.md` (Checks; rule 11, Test targets), the `implement-task` and `verify` skills, `.claude/agents/test-runner.md`, `docs/dev-environment.md` (change history).
- Plans and tasks affected: M25.T1–T3 (`docs/plans/M25.md`, full-tier note and Decisions).
- New tasks: none.

## Decision

> Please relax the rules. Propose an update for AGENTS.md and show it to me before executing it., 2026-12-23, said to the agent in a session.

> Please do. You can admin merge this after the T0 CI has finished and merged., 2026-12-23, said to the agent in a session, in answer to the proposed `AGENTS.md` text and the question whether to create this pull request with ADR-0100 marked as accepted.

Option 2 applies as written.
