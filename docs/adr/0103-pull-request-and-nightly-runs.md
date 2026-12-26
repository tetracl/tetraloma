# ADR-0103: Pull request, nightly and full-range runs

Status: Accepted
Date: 2026-12-26
Decision issue: #425
Raised by: Maintainer request to reduce churn in the development process

## Context

Design §18 (`CI matrix`) runs every hosted job on every push. §16, §17 and §25 (`Standing matrix`) name the machines and flavours every milestone keeps. Measured on hosted CI from 2026-11-26 to 2026-12-24 (539 runs, about 180,000 job-minutes) and on single runs of 2026-12-23 and 2026-12-24:

1. **Overlapping runs queue.** A run has 21 or 22 jobs, and in the 17 runs examined at most 20 jobs ran at once. A run alone takes 31 to 42 min; three runs started within three minutes took 68, 81 and 96 min.
2. **Runs on `main` repeat runs of branches.** They take 32% of the job-minutes. Of 144 finished ones, 77 tested a tree that had already been tested on its branch.
3. **Process documents run everything.** Of the 116 commits on `main` since 2026-12-01, 36 changed only ADRs, plans, reviews, other files directly in `docs/`, or agent instructions.
4. **Parallel tests run twice.** `orient_threads`, `submesh_threads`, `parallel_threads`, `io_threads::global_mesh_identical` at 2, 3, 4 and 8 ranks, and `parallel` and `eval_parallel` of tetraloma-function call the same checks on `ThreadComm` as the MPI targets. They take 36 to 37% of the about 8,500 s of tests in the `cpu-tetraloma` and `cpu-function` jobs. The compile-fail test `ui` takes another 5 to 8%.
5. **The longest jobs are `mpi-openmpi` and `cpu`** (25 to 47 min).
6. **What failed.** Since 2026-11-15 no hosted run failed in an MPI test step; three HDF5 jobs failed while installing packages. `vulkan` failed in 17 runs, more than any other job.
7. **Gates thin the matrix by hand.** The release tests at p ≥ 5 on the CubeCL CPU runtime and Metal (2 h 15 min and 1 h 48 min at the M11 gate) have mostly been cited instead of repeated since M12. The CUDA tests at p = 6–10 took 88 min at the M13 gate.
8. **What high degrees found.** A search of the reviews, ADRs, plans and commit messages found no kernel error that appears only at p ≥ 5. High degrees did expose slow compiles, memory limits and the tolerance of ADR-0101, which was worst at p = 7.

The search in item 8 sees only what was written down: an error fixed before its pull request was opened may be missing.

## Options

1. **Keep the design as written.** A pull request waits 31 to 96 min for hosted CI. Gates keep negotiating their cuts.
2. **Three sets: pull request, nightly, full range** (below). Some faults are found up to a day after a merge, or at the next full-range run, instead of before the merge.
3. **Change only the triggers:** a nightly run instead of runs on `main`, and none for process documents. This removes most of the queueing; a run alone still takes 31 to 42 min.
4. **Option 2, with cron jobs on the remote machines for the full-range runs.** They need no session, but they need an account that allows cron, a checkout that updates itself and a way to report. Whether the A4000 workstation allows this could not be checked, because it was unreachable. The maintainer preferred a record that sessions check.

## Recommendation

Option 2, with these rules.

### 1. Hosted CI

1. **Pull request set**, on every push to a branch, with a target of 20 min for a run that does not overlap another:
    - lint, clippy, the dependency and name checks, and the CPU tests of the `cpu` job, split into three jobs;
    - the `cpu-tetraloma` and `cpu-function` tests without those of item 2, in fewer shards;
    - `vulkan` and `docs`, as today;
    - Open MPI on 1–4 ranks with every target, in two jobs (ranks 1 and 4, ranks 2 and 3), with the native CPU step and the rank guard.
2. **Nightly set**, on `main` once a day if `main` changed, and by hand on any commit: everything hosted CI runs today, plus the native CPU geometry tests in release at every degree. Only here run:
    - the `mpi-mpich` job and both HDF5 jobs;
    - the `ThreadComm` copies of Context item 4. The MPI targets stay complete in the pull request set, so the checks they share still run before a merge at 1–4 ranks. A copy moves only if its MPI target covers the same cases; the task lists each pair and keeps the others in the pull request set, except the rank counts above 4 named in Context item 4 and the 16-rank cases, which run nightly;
    - `ui`, the METIS tests and `scripts/check-ci-shards.sh`.
3. **Path rules.** A branch runs a nightly part as well if it changes what the part tests:

    | Part | Paths |
    | --- | --- |
    | MPICH and HDF5 | tetraloma-comm, tetraloma-comm-testing, tetraloma-parallel, tetraloma-partition, tetraloma-io, tetraloma-mpi-tests, `scripts/mpi-test.sh` |
    | `ui` | `tetraloma/src/`, `tetraloma/tests/ui/`, the public items of the crates it re-exports |
    | METIS | tetraloma-partition |
    | `check-ci-shards.sh` | `.github/workflows/ci.yml`, the shard scripts, the test files of tetraloma and tetraloma-function |

4. **Process documents.** A branch that changes only `docs/adr/`, `docs/plans/`, `docs/reviews/`, files directly in `docs/`, `AGENTS.md`, `CLAUDE.md`, `.agents/` or `.claude/` runs only a short job with `scripts/check-name.sh`. `docs/perf/` and `docs/user/` are not on this list: tests and the book read them. The comparison is the whole branch against `main`, not the last push.
5. **`main`.** A merge starts no test jobs. The `docs` and `pages` jobs still run on `main` when the site's sources change. The nightly run saves the caches, which only `main` may save.
6. **A failed nightly run** opens an issue labelled `nightly`, or comments on the open one. The next session looks at it before it starts a task. A failure that can be reproduced on `main` is fixed before the next merge. A test that fails twice in seven days without a cause gets a task.

### 2. Degrees at a gate

1. On CUDA and Metal, the degree-dependent device tests run at p = 1, 2, 4, 5 and 8, on pyramids at p = 1–3, and `sumfact` at p = 1, 2, 4, 8, 12, 16 and 20. The native CPU backend and the host-only tests keep their full ranges.
2. The **full-range runs** cover the rest: p = 3, 6 and 7, the launch checks at p = 9 and 10, and every `sumfact` degree.
3. This is an exception to ADR-0102, which keeps a value in every range where a policy chooses another method. Of the 149 ranges of `[Gpu]` in `tetraloma-geometry/degree-policy.toml` up to p = 8, eight hold no gate degree (for example `Jacobian.Prism` in f32, `shared` at p = 6–7). In `tetraloma-function/degree-policy.toml` there is none. The full-range runs cover the eight.
4. A task that adds or enables an acceptance test still runs its whole range once on every backend its row names (ADR-0102, item 5). Acceptance criteria keep their ranges.
5. The CubeCL CPU runtime is not run again at p ≥ 5 unless a `#[cube]` kernel changes; M26 removes it (ADR-0096).

### 3. Record of the full runs

1. One pinned issue, "Full test runs", holds a table: run, date of the last pass, commit, machine. Files do not record it (`AGENTS.md`: GitHub holds the state).
2. `scripts/full-tests-due.sh` reads the issue and the changes since each recorded commit, and prints the runs that are due:

    | Run | Machine | Changes that matter | Due |
    | --- | --- | --- | --- |
    | CUDA, full range | Locust, or the A4000 workstation | kernels, launch code, tetraloma-device, the policies, the CubeCL pin | after 7 days; checked when a task starts and at a gate |
    | Metal, full range | local Mac | the same | after 7 days; checked at a gate, or when the maintainer says the Mac is free |
    | CUDA, gate degrees | as above | the same, and host code that starts launches in tetraloma-topology, tetraloma-graph, tetraloma-geometry, tetraloma-function and tetraloma | at a gate |
    | MPI on two nodes | Kathleen | tetraloma-comm, tetraloma-parallel, tetraloma-partition, tetraloma-io, tetraloma-mpi-tests, the distributed code of tetraloma and tetraloma-function | at a gate |
    | Native CPU with AVX-512 | private VM | native CPU code | at a gate |

    A run without a relevant change since its last pass is never due, and a gate cites that pass.
3. A session runs the script before it starts a task, starts a due run in the background unless one is in progress, and carries on. It records the result in the issue. If the machine is unreachable, the run stays due.
4. **A gate does not pass while a run is due.** A due run at a gate counts towards the time of ADR-0102, so it should start with the milestone's last task.

### 4. Other rules

1. A gate also needs the nightly set green on its commit. Both MPI flavours, every backend and both precisions therefore stay at every gate, by a run or by a cited pass on code that has not changed for them.
2. After a kernel task, CUDA runs once before the pull request is ready, and again only if a later fix reaches a kernel or its launch code.
3. Fixes of one review round go into one push. The limit of two rounds, and the condition for the second, stay as they are.
4. Myriad leaves the routine chain of fallbacks. It stays for multi-GPU tests, architecture comparisons and requests of the maintainer.
5. The gate reviews stay as they are: they found defects in code at M15, M20 and M24.

### Expected effect

These are estimates; the first ten pull requests after the change are compared with them, and the shards adjusted.

| | Today | Expected |
| --- | --- | --- |
| Hosted CI, one run alone | 31–42 min | 17–20 min |
| Two runs overlapping | up to 76 min | 20–25 min |
| Jobs of a pull request run | 21 | about 15 |
| A branch with process documents only | 31–96 min | a few minutes |
| Hosted job-minutes per month | about 180,000 | less than half |
| CUDA at p = 6–10 at a gate | 88 min (M13) | about 35 min |

Part of the gain in the CPU jobs ends with M26, when the CubeCL CPU runtime and its limit to one test thread go.

## Changes if accepted

- Design sections: 2 (`Development and test targets`; Fixed decision 10), 14 (when the site is built and deployed), 16 (targets table: rows Hosted CI, Locust, A4000 workstation, Private AVX-512 VM, Kathleen, Myriad), 17 (the same rows; "When the fallbacks run"), 18 (`CI matrix`: the triggers of the hosted rows, the rows cuda-v100, cuda-a100 and gh200; new rows for the nightly set and the short job), 25 (`Standing matrix`).
- Roadmap: M9h, a note that later gates use the gate degrees; M26, last acceptance bullet, "default CI" becomes the pull request and nightly sets. No other criterion changes.
- Amends ADR-0016 (two-node MPI at every review), ADR-0057 (item 1), ADR-0100 (the workspace CPU run is the pull request set plus the nightly set) and ADR-0102 (degree sets; what a gate cites).
- Interfaces and tests: no public interface, tolerance or test content changes. Protected paths (§23): none changes behaviour; `scripts/check-rank-guard.sh` stays in the pull request set.
- Process documents: `AGENTS.md` (rules 10 and 11, Merging, Checks, with a shorter Checks table); the implement-task, plan-milestone, review, verify and hpc-test skills; `.claude/agents/test-runner.md`; `docs/dev-environment.md`. They change in the task that makes them true, not in this pull request.
- Plans and tasks affected: none open. M26's plan uses these rules; its item G8 (#424, full CUDA workspace at the gate) stays.
- New tasks, before M26's plan. This section gives them the job of changing the CI workflow and the check commands (`AGENTS.md`, rule 3):
    1. **Hosted CI:** the pull request and nightly sets, the path rules, the short job and the nightly issue, in `.github/workflows/`, the shard scripts and `scripts/check-ci-shards.sh`, which then checks that every test is in the nightly set and that each test missing from the pull request set is on a list with its reason. Reports the time of three runs.
    2. **Full runs:** `scripts/full-tests-due.sh` with tests, the issue "Full test runs" with the last passes from the gate records, and the commands for the gate degrees and the full range.

## Decision

> I accept ADR-0103 as written, please apply it, 2026-12-26, said to the agent in a session.

Option 2 applies as written. Said by the maintainer to the agent in the session of 2026-12-26, before this ADR was written:

- On the time limit and nightly runs: "20 minutes is fine, and nightly runs on main are acceptable"
- On p = 1, 2, 4, 5 and 8 at gates: "Degrees. That's fine for me."
- On the record in an issue, the script and the check at gates: "Yes, I agree, please write the ADR"

Amended by ADR-0104 (2026-12-26): the table of the full runs gets the row "CUDA, MPI on 2 and 4 ranks".
