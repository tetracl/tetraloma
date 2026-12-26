#!/usr/bin/env bash
# usage: scripts/ci-changes.sh <event> <ref> <commit>
# Prints the job switches of a run of .github/workflows/ci.yml (scripts/ci-select.sh) for the GitHub
# event push, schedule or workflow_dispatch. Needs the full history (origin/main), and gh for
# schedule and for a push to main. Tests: scripts/tests/ci-changes.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -eq 3 ] || { sed -n '2p' "$0" | sed 's/^# //' >&2; exit 2; }
event=$1 ref=$2 commit=$3
repo=${GITHUB_REPOSITORY:-tetracl/tetraloma}

# The paths that differ between commits $1 and $2; a rename counts as both of its paths.
paths() { git -c core.quotePath=false diff --no-renames --name-only "$1" "$2"; }

# The commit of the last successful deployment of the site.
deployed() {
    local id sha
    while read -r id sha; do
        if [ "$(gh api "repos/$repo/deployments/$id/statuses" --jq 'any(.[]; .state == "success")')" = true ]; then
            echo "$sha"
            return
        fi
    done < <(gh api "repos/$repo/deployments?environment=github-pages&per_page=20" --jq '.[] | "\(.id) \(.sha)"')
    return 1
}

case $event:$ref in
workflow_dispatch:*)
    scripts/ci-select.sh nightly
    ;;
schedule:*)
    # Not again on a commit where the nightly set has finished, green or not: main has not changed.
    # If the question fails, the set runs.
    finished=$(gh api "repos/$repo/commits/$commit/check-runs?check_name=nightly&filter=all" \
        --jq '[.check_runs[] | select(.conclusion == "success" or .conclusion == "failure")] | length') || finished=0
    if [ "$finished" -gt 0 ]; then
        echo "ci-changes.sh: the nightly set has already run on $commit" >&2
        scripts/ci-select.sh main </dev/null
    else
        scripts/ci-select.sh nightly
    fi
    ;;
push:refs/heads/main)
    # Against the last deployment, not the last push: a push whose docs job failed or was replaced
    # by a newer one is made up for. Without a usable deployment the site is built.
    if base=$(deployed) && git merge-base --is-ancestor "$base" "$commit"; then
        changed=$(paths "$base" "$commit")
    else
        changed=docs/user/book.toml
    fi
    scripts/ci-select.sh main <<<"$changed"
    ;;
push:*)
    base=$(git merge-base origin/main "$commit")
    changed=$(paths "$base" "$commit")
    scripts/ci-select.sh branch <<<"$changed"
    ;;
*)
    echo "ci-changes.sh: unexpected event $event" >&2
    exit 2
    ;;
esac
