---
name: review
description: Review one pull request with independent read-only reviewers (task mode), or run the gate for a finished milestone (gate mode). Use when asked for a review or a gate, or from implement-task.
---

# Review

Two modes. Say which one you are running.

## Rules for both

- A reviewer gets only its brief from `references/`, the repository, the
  commit to review, the base branch, and the pull request description as a
  file. Never your reasoning or another reviewer's report.
- Reviewers are read-only and need no network. They read the change with
  `git diff <base>...<commit>` and `git show <commit>:<path>`.
- Start each reviewer in a fresh context in its own dedicated Rex window
  using the `rex` skill (`AGENTS.md`, Orchestration and Reviewers), and
  retain its full `window_id`. Once a reviewer finishes and its report has
  been collected (or if it fails or must be retried), close its dedicated
  Rex window (`rex window close <window_id>`); never close a window that
  holds unrelated panes. If neither the `rex` skill nor a read-only
  subagent is available, ask the maintainer to run the brief in a new
  session and paste the report.
- Use the reviewer model that `AGENTS.md` names (Reviewers). Say which
  model reviewed.
- Every report ends with what the reviewer read in full. If that is not
  every changed file, run it again (retrying an incomplete or failed
  reviewer run at the same commit counts as part of the existing round,
  not an additional round).
- **A report is a claim, not a result.** Check each finding against the
  code or the mathematics before you record it. A finding that does not
  hold is recorded as withdrawn, with the reason.

## Task mode

For one pull request, after the draft is open.

1. Check the pull request's existing review comments first to establish
   how many review rounds have already run (if two rounds have already
   completed, stop and obtain explicit maintainer approval in the session
   before starting another round). Then run `references/adversarial.md`
   and `references/fidelity.md` at the pull request's current commit. Give
   the fidelity reviewer the path of the task's plan section.
2. Check each finding. Post one review comment
   (`gh pr review <n> --comment --body-file <file>`) headed with the round,
   the reviewer model and the commit, and one line per finding: ID,
   severity (blocking, should-fix, note), location, what it says, status
   (confirmed, withdrawn with reason, fixed in <commit>).
3. Fix confirmed blocking and should-fix findings, push, and post the
   updated statuses.
4. If anything blocking was fixed, run one second round at the new commit.
5. Review rounds are strictly limited to 2. If a blocking finding is
   still open after the second round, say so, stop, and ask the
   maintainer before running any further round; each additional review
   round beyond 2 requires explicit maintainer approval in the session.

## Gate mode

For a milestone whose tasks are all closed, from a clean checkout of the
main branch.

1. **Check** that every task issue of the milestone is closed and that the
   nightly set is green on the gate's commit: its check `nightly` has passed
   (`gh api repos/{owner}/{repo}/commits/<commit>/check-runs?check_name=nightly`).
   If it has not run there, start it: `gh workflow run ci.yml --ref main`.
   Run `scripts/full-tests-due.sh gate`. The gate does not pass while a run
   is due or unknown.
2. **Evidence.** First show the maintainer the run table, with an estimate for
   each machine and how it was obtained, reduced by rule 11, Gate time, of
   `AGENTS.md`. If it does not fit in two hours, stop and ask. Then run the
   `milestone` check from `AGENTS.md` once, with the full runs that are due,
   and update the issue "Full test runs" (`docs/dev-environment.md`). Record
   what ran and where, the recorded pass that the gate cites for each full
   run that is not due, and each reduction with what covers it and what is
   lost.
3. **Acceptance.** For every row of the plan's acceptance table, name the
   passing test. No test may still be ignored with a `pending` marker of
   this milestone.
4. **Two independent passes** over the milestone's merged changes:
   `references/gate-record.md` and `references/gate-architecture.md`.
5. **Check** every finding of both passes.
6. **Record** `docs/reviews/<milestone>.md`: the findings with IDs, severity
   and status; the evidence; what each pass read in full, and what nobody
   read. Open a pull request with it.
7. **Triage with the maintainer.** For each confirmed finding ask: fix now,
   open an issue, draft an ADR, or accept with a reason. Carry out the
   answers and record them in the maintainer's words.
8. The maintainer closes the milestone issue. You never do.
