#!/usr/bin/env bash
# Checks scripts/ci-nightly-issue.sh with a stub of gh that records its calls.
set -euo pipefail
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/gh" <<'STUB'
#!/usr/bin/env bash
echo "$*" | head -n 1 >>"$CALLS"
case "$1 $2" in
"api "*) echo "cpu-2, vulkan" ;;
"issue list") echo "$OPEN_ISSUE" ;;
esac
STUB
chmod +x "$tmp/gh"
export PATH="$tmp:$PATH" CALLS="$tmp/calls" GITHUB_SERVER_URL=https://github.com \
    GITHUB_REPOSITORY=o/r GITHUB_RUN_ID=1 GITHUB_SHA=abc

# check <what> <results> <report> <open issue> <exit status> <last call of gh, a pattern>
check() {
    local status=0 last
    : >"$CALLS"
    RESULTS=$2 REPORT=$3 OPEN_ISSUE=$4 scripts/ci-nightly-issue.sh >/dev/null || status=$?
    last=$(tail -n 1 "$CALLS")
    # shellcheck disable=SC2053 # a pattern
    if [[ $status == "$5" && $last == $6 ]]; then
        echo "ok    $1"
    else
        echo "FAIL  $1: exit status $status, last call of gh '$last'"
        exit 1
    fi
}
check "all jobs passed" '["success","success"]' true "" 0 ""
check "failure, no open issue" '["success","failure"]' true "" 1 "issue create*--label nightly*cpu-2, vulkan*"
check "failure, open issue" '["success","failure"]' true 7 1 "issue comment 7*cpu-2, vulkan*"
check "a skipped job is not a pass" '["success","skipped"]' true "" 1 "issue create*"
check "failure outside main" '["failure"]' false "" 1 ""
check "no results" '[]' false "" 1 ""
