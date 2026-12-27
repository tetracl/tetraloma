#!/usr/bin/env bash
# usage: scripts/full-tests-due.sh start|gate [--commit <commit>] [--today YYYY-MM-DD]
# Prints which full runs are due (ADR-0103, "Record of the full runs"; design section 25): `start`
# before a task, `gate` at a gate. It compares the last passes in the issue "Full test runs" with the
# changes from their commits to <commit> (default HEAD). The commands of the runs are in
# docs/dev-environment.md, "Full test runs". Needs gh, and the full history.
#
# One line per run: DUE, ok (not due) or UNKNOWN (cannot be decided: treat it as due).
# Exit status: 0 nothing is due, 1 a run is due, 3 a run or the issue is unknown, 2 usage.
# Tests: scripts/tests/full-tests-due.sh.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

ISSUE=430
DAYS=7 # between two full-range runs

usage() {
    sed -n '2p' "$0" | sed 's/^# //' >&2
    exit 2
}
when=${1:-}
[[ $when == start || $when == gate ]] || usage
shift
head=HEAD today=$(date -u +%F)
while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || usage
    case $1 in
    --commit) head=$2 ;;
    --today) today=$2 ;;
    *) usage ;;
    esac
    shift 2
done
[[ $today =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || usage

known() { [[ $1 =~ ^[0-9a-f]{7,40}$ ]] && git cat-file -e "$1^{commit}" 2>/dev/null; }

if ! head=$(git rev-parse --verify --quiet "$head^{commit}"); then
    echo "UNKNOWN  unknown commit to test; fetch it first"
    exit 3
fi

# `<run>|<date>|<days since>|<commit>` of every row of the issue's table; days is `bad` for a date that
# is none or lies in the future.
if ! rows=$(gh issue view "$ISSUE" --json title,body | python3 -I -c '
import datetime, json, sys
issue = json.load(sys.stdin)
if issue["title"] != "Full test runs":
    sys.exit("wrong title")
today = datetime.date.fromisoformat(sys.argv[1])
found, names = False, set()
for line in issue["body"].splitlines():
    cells = [c.strip().strip("`").strip() for c in line.strip().strip("|").split("|")]
    if not found:
        found = cells[:3] == ["Run", "Last pass", "Commit"]
    elif not line.strip().startswith("|"):
        break  # the end of the table
    elif len(cells) != 4 or cells[0] in names:
        sys.exit("a row without four cells, or two rows of one run")
    elif not set(cells[0]) <= set("-: "):
        names.add(cells[0])
        try:
            days = (today - datetime.date.fromisoformat(cells[1])).days
        except ValueError:
            days = -1
        print(*cells[:2], days if days >= 0 else "bad", cells[2], sep="|")
if not found:
    sys.exit("no table")
' "$today"); then
    echo "UNKNOWN  cannot read the issue \"Full test runs\" (#$ISSUE): treat every run as due"
    exit 3
fi

# The changed paths ($changed) that match the regular expression $1.
paths() { grep -E "$1" <<<"$changed" || true; }

# The same, of files that hold the pattern $2 at $base or at $head.
holding() {
    { git grep -lE "$2" "$base" || true; git grep -lE "$2" "$head" || true; } | sed 's/^[^:]*://' | sort -u |
        comm -12 - <(paths "$1" | sort)
}

# CubeCL's version, from the manifest and the lock file.
cubecl() {
    git show "$1:Cargo.toml" | grep '^cubecl' || true
    git show "$1:Cargo.lock" 2>/dev/null | grep -A 1 '^name = "cubecl' || true
}

cubecl_changed() { [ "$(cubecl "$base")" = "$(cubecl "$head")" ] || echo "Cargo.toml (CubeCL)"; }

# The crates with kernels or host code that starts launches.
crates='^(tetraloma|tetraloma-(topology|graph|geometry|function))/src/'

# tetraloma-device and the policies, with the code that reads them.
policies='^tetraloma-device/(src/|build\.rs|Cargo\.toml)|^tetraloma[^/]*/(vector|degree)-policy\.toml$|^tetraloma-function/src/policy\.rs$'

# Kernels, launch code, tetraloma-device, the policies, the CubeCL pin. All of tetraloma-geometry counts:
# its other files choose the strategies and build the tables of its kernels.
kernels() {
    paths "$policies|^tetraloma-geometry/src/"
    holding "$crates" '#\[cube|LaunchPlan|launch_unchecked|::launch'
    cubecl_changed
}
launches() {
    kernels
    paths "$crates|^tetraloma-parallel/src/"
}
# The checks of the MPI targets are in the testing crates, the rank-count guard in tetraloma-testing-base.
distributed() {
    paths '^tetraloma-(comm|parallel|partition|io|comm-testing|testing-base)/(src/|build\.rs|Cargo\.toml)|^tetraloma-mpi-tests/|^scripts/mpi-test\.sh$'
    holding '^tetraloma(-function|-geometry|-graph|-topology|-testing)?/src/' 'CommDyn|CommExt|Scatterer|IndexMap|tetraloma_(comm|parallel)'
}
# GPU kernels under MPI (ADR-0104): the changes of the distributed run, tetraloma-device and the CubeCL pin.
cuda_mpi() {
    distributed
    paths '^tetraloma-device/(src/|build\.rs|Cargo\.toml|vector-policy\.toml)'
    cubecl_changed
}
# All of tetraloma-geometry counts here too: its native kernels read tables that other files build.
native() {
    local src='^tetraloma(-(device|parallel|topology|graph|geometry|function))?/src/'
    paths "$policies|^tetraloma-geometry/src/|$src.*(native|simd)"
    holding "$src" 'native|simd'
}

due=0 unknown=0 base='' changed='' changes=''
# run <name> <days between two runs> <function that prints the relevant changes>
run() {
    local name=$1 row date days count
    row=$(awk -F'|' -v name="$name" '$1 == name' <<<"$rows")
    if [ -z "$row" ] || [[ $row == "$name|none|"* ]]; then
        echo "DUE      $name: no pass is recorded"
        due=1
        return
    fi
    IFS='|' read -r _ date days base <<<"$row"
    if [[ ! $days =~ ^[0-9]+$ ]]; then
        echo "UNKNOWN  $name: the issue's date '$date' is none, or in the future"
        unknown=1
        return
    fi
    if ! known "$base"; then
        echo "UNKNOWN  $name: commit '$base' of the last pass is not here (git fetch origin)"
        unknown=1
        return
    fi
    if ! changed=$(git -c core.quotePath=false diff --no-renames --name-only "$base" "$head"); then
        echo "UNKNOWN  $name: git cannot compare ${base:0:7} with the commit to test"
        unknown=1
        return
    fi
    changes=$($3 | sort -u)
    if [ -z "$changes" ]; then
        echo "ok       $name: nothing relevant changed since ${base:0:7} ($date); cite that pass"
    elif [ "$days" -lt "$2" ]; then
        echo "ok       $name: last pass $days days ago (${base:0:7}, $date), due after $2"
    else
        count=$(wc -l <<<"$changes" | tr -d ' ')
        echo "DUE      $name: last pass ${base:0:7} ($date); changed since: $(head -n 3 <<<"$changes" | paste -sd ' ' -)$([ "$count" -le 3 ] || echo " and $((count - 3)) more")"
        due=1
    fi
}

run "CUDA, full range" "$DAYS" kernels
if [ "$when" = gate ]; then
    run "Metal, full range" "$DAYS" kernels
    run "CUDA, gate degrees" 0 launches
    run "MPI on two nodes" 0 distributed
    run "CUDA, MPI on 2 and 4 ranks" 0 cuda_mpi
    run "Native CPU with AVX-512" 0 native
fi
if [ "$unknown" = 1 ]; then
    exit 3
elif [ "$due" = 1 ]; then
    exit 1
fi
echo "nothing is due"
