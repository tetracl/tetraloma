#!/usr/bin/env bash
# usage: scripts/ci-nightly-issue.sh   (the last job of ci.yml's nightly set; ADR-0103)
# Exits 0 if every job of the nightly set succeeded, else 1. With REPORT=true (a run on main) a
# failure is also reported: a comment on the open issue labelled `nightly`, or a new issue.
# Environment: RESULTS, the jobs' results as a JSON list; REPORT; GH_TOKEN; GitHub's GITHUB_*.
# Tests: scripts/tests/ci-nightly-issue.sh.
set -euo pipefail

if python3 -I -c '
import json, sys
results = json.loads(sys.argv[1])
sys.exit(not results or any(r != "success" for r in results))
' "$RESULTS"; then
    echo "ci-nightly-issue.sh: the nightly set passed"
    exit 0
fi
echo "ci-nightly-issue.sh: the nightly set did not pass: $RESULTS"
[ "${REPORT:-false}" = true ] || exit 1

url=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID
jobs=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?per_page=100" --jq \
    '[.jobs[] | select(.conclusion == "failure" or .conclusion == "cancelled" or .conclusion == "timed_out") | .name] | join(", ")') || jobs=
body="The nightly set failed on \`main\` at $GITHUB_SHA: ${jobs:-no job named}. [Run]($url).

A failure that can be reproduced on \`main\` is fixed before the next merge (ADR-0103)."
issue=$(gh issue list --repo "$GITHUB_REPOSITORY" --label nightly --state open --limit 1 --json number --jq '.[].number')
if [ -n "$issue" ]; then
    gh issue comment "$issue" --repo "$GITHUB_REPOSITORY" --body "$body"
else
    gh issue create --repo "$GITHUB_REPOSITORY" --label nightly --title "Nightly run failed" --body "$body"
fi
exit 1
