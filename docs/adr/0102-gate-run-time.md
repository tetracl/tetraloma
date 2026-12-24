# ADR-0102: The runs of a milestone gate take one hour, two at most

Status: Accepted
Date: 2026-12-24
Decision issue: #419
Raised by: Maintainer request during the M25 gate (#401)

## Context

Design §25 (`Standing matrix`), ADR-0057 and the `milestone` tier of `AGENTS.md` say what a gate runs, not how long that may take. ADR-0057 limits runs beyond the standing matrix and keeps the matrix itself whole.

Measured at the M25 gate (`1cd189e`, 2026-12-23 and 2026-12-24), with a reduced set the maintainer had approved:

| Machine, all in parallel | Time |
| --- | --- |
| Local Mac: native CPU, Metal (whole workspace), CubeCL CPU `scalar` (geometry only) | about 45 min |
| Kathleen, two nodes: MPI on 2–16 ranks | 30 min and 5 min in the queue |
| Private AVX-512 VM: native CPU, CubeCL CPU `widest` (geometry only) | about 45–50 min |
| A4000: CUDA without acceptance test A1 | 15 min |
| A4000: A1 | stopped unfinished after 2 h 30 min; estimated at over 5 h |

1. **One test set the length of the gate.** A1 ran 20 degrees in two precisions as one test. The kernels of a process are compiled one at a time, up to 11 min each. Most of that is the NVIDIA driver's compile step, which its cache saves in a later run. The GPU was idle and one CPU core busy.
2. **The gate was the first to find out.** A1 had not completed on CUDA in any task of M25. No rule asks a task to report that.
3. **The reduced set was found by hand, at the gate.** Without it, the plan's set repeats runs that already passed on the same code.

## Options

1. Keep the design as written. A gate takes as long as its slowest test, and each reduction is a separate question to the maintainer.
2. Give the gate's runs a target of one hour and a limit of two hours, with a fixed order of reductions, a list of what is never cut, and a duty of tasks to find slow tests early. Some combinations of parameter and backend are no longer run at every gate; a fault that shows only there is found later.
3. Thin the standing matrix itself, for example CUDA or two-node MPI only for milestones that change those parts. Shorter still, but a whole backend can break unnoticed between milestones. ADR-0057 rejected this.

## Recommendation

Option 2, with these rules.

1. **Time.** The gate's runs, on all machines in parallel, take one hour as a target and two hours at most. Time in a queue, the reviews and the triage do not count. The run table that rule 11 asks for gives an estimate for each machine and says how it was obtained.
2. **Order of reductions**, applied until the estimate fits:
    1. Run machines in parallel, and independent runs on one machine where it has the capacity (not on the local Mac).
    2. Cite a run that passed on the same code: no later change reaches what it tests. The record names the run and its commit.
    3. Split a long test into tests by degree, precision or cell type and spread them over processes.
    4. Thin a parameter on the slow backend only. The full range still runs on another backend at the same gate.
3. **Never cut without the maintainer's decision:** a backend, a precision, an acceptance row, an MPI flavour, or a code path that no other run of the gate reaches. A thinned parameter keeps its smallest and largest value, a value in every range where the code or a policy file chooses another method, and both sides of a known change in behaviour.
4. **Record.** The gate record lists each reduction, what covers it and what is lost. If the runs still do not fit in two hours, the gate stops and asks before it starts them.
5. **Tasks find slow tests.** A task that adds or enables an acceptance test runs it once on every backend its row names before the pull request is ready, and gives the times. A test that takes more than 10 min on a backend is split in that task. A backend that was unavailable is named in the pull request.

The A1 split (#418) is the first use of rule 2. The maintainer decided it separately; it does not depend on this ADR. Fewer degrees on CUDA were allowed too, but the split alone was enough.

## Changes if accepted

- Design sections: 25 (`Standing matrix`): at a gate, the runs are reduced and recorded by the rules of ADR-0102. This amends ADR-0057, item 1.
- Interfaces and tests: none. No tolerance, workflow or protected path changes.
- Process documents: `AGENTS.md` (below); `.agents/skills/review/SKILL.md` (gate mode, step 2: show the run table with estimates first); `.agents/skills/plan-milestone/SKILL.md` (the Verification set gives an estimate for each machine); `.agents/skills/implement-task/SKILL.md` (rule 5); `docs/dev-environment.md` (change history).
- Plans and tasks affected: none in M25; the rules apply from the M26 plan on.
- New tasks: none.

Text for `AGENTS.md`, rule 11, a new item after **Runs**:

> - **Gate time.** The runs of a gate take one hour as a target and two hours at most, on all
>   machines in parallel, without queue time and reviews (ADR-0102). Reduce them in this order: run
>   in parallel; cite a run that passed on the same code; split long tests over processes; thin a
>   parameter on the slow backend while another backend runs its full range at the same gate. Never
>   cut a backend, a precision, an acceptance row, an MPI flavour or a code path that no other run
>   reaches; a thinned parameter keeps its ends and a value for every method the code or a policy
>   chooses. Record each reduction with what covers it and what is lost. If the runs still do not
>   fit, ask before starting them. A task runs each acceptance test it adds or enables once on every
>   backend its row names, gives the times in its pull request, and splits a test that takes more
>   than 10 min.

Row `milestone` of the Checks table: "Once, at the gate" becomes "Once, at the gate, within the time and by the reductions of rule 11, Gate time".

## Decision

> Accept ADR-0102 and admin merge it, 2026-12-24, said to the agent in a session.

Option 2 applies as written.
