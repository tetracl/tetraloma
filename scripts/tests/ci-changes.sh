#!/usr/bin/env bash
# Checks scripts/ci-changes.sh on this repository's HEAD, with a stub of gh. Needs origin/main.
set -euo pipefail
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Two deployments of the site, 2 (newer) and 1, whose states are $STATE_2 and $STATE_1 (true: success).
cat >"$tmp/gh" <<'STUB'
#!/usr/bin/env bash
[ "${GH_FAILS:-0}" = 0 ] || exit 1
case $2 in
*/check-runs*) echo "$FINISHED" ;;
*/deployments\?*) printf '2 %s\n1 %s\n' "$SHA_2" "$SHA_1" ;;
*/deployments/2/*) echo "$STATE_2" ;;
*/deployments/1/*) echo "$STATE_1" ;;
esac
STUB
chmod +x "$tmp/gh"
export PATH="$tmp:$PATH" FINISHED=0 STATE_1=true STATE_2=true
head=$(git rev-parse HEAD)
# A commit that no history holds.
unknown=0000000000000000000000000000000000000001
export SHA_1=$head SHA_2=$head

# check <what> <event> <ref> <lines that the output must hold>...
check() {
    local what=$1 out line
    out=$(scripts/ci-changes.sh "$2" "$3" "$head" 2>/dev/null)
    shift 3
    for line; do
        if ! grep -xF "$line" <<<"$out" >/dev/null; then
            echo "FAIL  $what: no line $line"
            exit 1
        fi
    done
    echo "ok    $what"
}
none=(names=false pr=false docs=false ui=false metis=false shards=false nightly=false 'mpi=[]')
check "by hand" workflow_dispatch refs/heads/x nightly=true
check "schedule, main changed" schedule refs/heads/main nightly=true
FINISHED=1 check "schedule, main unchanged" schedule refs/heads/main "${none[@]}"
FINISHED=1 check "by hand, although a run has finished" workflow_dispatch refs/heads/main nightly=true
GH_FAILS=1 check "schedule, GitHub does not answer" schedule refs/heads/main nightly=true
check "merge, site deployed from this commit" push refs/heads/main "${none[@]}"
SHA_2=$unknown STATE_2=false check "merge, the newest deployment failed" push refs/heads/main docs=false
STATE_1=false STATE_2=false check "merge, no deployment succeeded" push refs/heads/main docs=true
SHA_2=$unknown check "merge, unknown deployed commit" push refs/heads/main docs=true
GH_FAILS=1 check "merge, GitHub does not answer" push refs/heads/main docs=true
check "a branch never runs the nightly set" push refs/heads/x nightly=false
