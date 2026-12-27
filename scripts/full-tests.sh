#!/usr/bin/env bash
# usage: scripts/full-tests.sh gate|full <part>
#        scripts/full-tests.sh gate|full --list <part>   print the part's degree tests, run none
#        scripts/full-tests.sh --check                   check the parts against the workspace's tests
# The device tests of a gate and of the full-range runs (ADR-0103, "Degrees at a gate"; design section
# 25) on TETRALOMA_TEST_DEVICE: cuda (scripts/hpc/remote-test.sh sets it), metal-native for the Metal
# runs, or metal, the best-effort path through wgpu (ADR-0105). Each part is one command, short enough
# for one job:
#   gate workspace   CUDA: every crate but tetraloma, release. Metal: the whole workspace, debug.
#   gate tetraloma   CUDA only: tetraloma without its tests named by degree, release. Its integration
#                    tests run in a process per module, six at once, beside the compile-fail tests;
#                    then native_cpu:: and the unit tests alone, because they have tests with a time
#                    limit on the CPU runtime, which starves beside other processes (#440).
#   gate degrees     tetraloma's tests named by degree at p = 1, 2, 3, 4, 5 and 8, sumfact at p = 1, 2,
#                    4, 8, 12, 16 and 20, release. p = 3 is there for the pyramids, which have no tests
#                    of their own.
#   full degrees     the same tests at p = 3, 6 and 7, and the launch checks at p = 9 and 10, release.
#   full sumfact-f32, full sumfact-f64   every sumfact degree, release.
# On Metal the f64 tests are left out: Metal has no f64, and they would compare with the CubeCL CPU
# runtime, which does not run again at p >= 5 (ADR-0103, "Degrees at a gate", item 5).
# A test named by degree ends in ::p<degree>. The slow ones are split further, to take at most about
# 10 min on CUDA with an empty driver cache (#440): `<test>::<meshes>_<precision>::p<degree>` for the
# vector sizes and tiles, `sumfact_<precision>::<quantity>::p<degree>`. sumfact_f32 at p = 16 takes a
# little more: most of it is one kernel in NVIDIA's compiler. A test that loops over degrees itself runs
# whole, with the gate's workspace or tetraloma part.
#
# The degree parts run one process per test, because a process compiles its kernels one at a time:
# TETRALOMA_FULL_TESTS_JOBS at once (default 10 on CUDA, 1 on Metal), the slowest first, and on CUDA only
# while the GPU memory they are expected to need fits (shares below). They use the strategies of the
# policy (TETRALOMA_GEOM_STRATEGY=policy, as in M18's gate), except native_geometry:: and
# gll_simplices_and_prisms, which choose their own. An ignored test is a failure.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

GATE_PARTS="degrees"
FULL_PARTS="degrees sumfact-f32 sumfact-f64"

usage() {
    sed -n '2,4p' "$0" | sed 's/^# //' >&2
    exit 2
}

# select_tests <set> <part>: of the test names on stdin, those of a degree part.
select_tests() {
    awk -v want="$1 $2" '
        match($0, /::p[0-9]+$/) {
            p = substr($0, RSTART + 3) + 0
            if (match($0, /::sumfact_f(32|64)::/)) {
                full = "full sumfact-" substr($0, RSTART + 10, 3)
                gate = p ~ /^(1|2|4|8|12|16|20)$/
            } else {
                full = p ~ /^(1|2|4|5|8)$/ ? "" : "full degrees"
                gate = p ~ /^(1|2|3|4|5|8)$/
            }
            if (want == full || (gate && want == "gate degrees")) print
        }
    '
}

# The gate's tetraloma part, from the test names on stdin: `modules` gives its modules (`name::`), and
# `module_tests <module>` the tests of one, without those named by degree.
modules() { grep -vE '::p[0-9]+$' | sed 's/::.*/::/' | sort -u; }
module_tests() { grep "^$1" | grep -vE '::p[0-9]+$'; }

# Before each test name on stdin: the share of the GPU's memory it needs, in sixteenths, and its rank in
# the order of starting. Measured on the A4000 with its 16 GB (#440): tests at p = 8 whose meshes hold
# hexahedra need 1.4 to 6.2 GB, at p = 4 and 5 up to 1.9 GB, at p = 6 up to 2.9 GB, the launch checks at
# p = 9 and 10 up to 4.3 GB, the others less than 1 GB. Most of it is the stack of the kernels, which a
# larger GPU reserves for more threads, so the shares hold there too.
shares() {
    awk '{
        match($0, /::p[0-9]+$/)
        p = substr($0, RSTART + 3) + 0
        share = 1
        if (/::(sumfact_f(32|64)|flat_f..|surfaces_f..|solids_f..)::/) share = p >= 7 && /solids/ ? 1 : 0.5
        else if (p >= 5 || (p == 4 && /size_invariance::.*_f64/)) {
            share = p == 6 && /size_invariance::.*_f64/ ? 3 : 2
            if (/open_ended/) share = 4.5
            if (p >= 7) {
                if (/parallel/) share = 3
                if (/pull_back_recovers/) share = 2.5
                if (/two_runs|factors_match|factors_f64|hexahedra_f64/) share = 4
                if (/size_invariance::(boxes|hexahedra_f32)/) share = 6.5
            }
        }
        rank = p >= 7 || (p == 3 && /size_invariance/) ? 1 : 2
        if (share >= 4 || (/::sumfact_f/ && p == 16)) rank = 0
        print share, rank, $0
    }'
}

names() { sed -n 's/: test$//p'; }

# Runs the test $1 of the executable $TEST_EXE, or for `<module>::` its tests that are not named by
# degree, in a process of its own.
run_one() {
    local name=$1 log start=$SECONDS status=0 count=1 t args
    log=$(mktemp)
    # shellcheck disable=SC2064 # expand now
    trap "rm -f '$log'" EXIT
    args=("$name" --nocapture)
    case $name in
    *::)
        args=(--test-threads=4)
        while IFS= read -r t; do args+=("$t"); done < <("$TEST_EXE" --list --format terse | names | module_tests "$name")
        count=$((${#args[@]} - 1))
        [ "$count" -gt 0 ] || { echo "FAIL  $name has no test"; return 1; }
        ;;
    native_geometry::* | high_order::gll_simplices_and_prisms::*) ;;
    *) export TETRALOMA_GEOM_STRATEGY=${TETRALOMA_GEOM_STRATEGY:-policy} ;;
    esac
    (cd tetraloma && "$TEST_EXE" --exact "${args[@]}") >"$log" 2>&1 || status=$?
    if [ "$status" = 0 ] && grep -q "^test result: ok\. $count passed; 0 failed; 0 ignored" "$log"; then
        echo "ok    $name ($((SECONDS - start)) s$([ "$count" = 1 ] || echo ", $count tests"))"
    else
        echo "FAIL  $name ($((SECONDS - start)) s), exit status $status"
        tail -n 40 "$log"
        status=1
    fi
    return "$status"
}

# Runs the tests of `shares` on stdin, at most $1 at once and $2 sixteenths of the GPU's memory.
schedule() {
    python3 -I -c '
import subprocess, sys, time
jobs, budget = int(sys.argv[1]), float(sys.argv[2])
rows = [line.split() for line in sys.stdin]
waiting = [(float(share), name) for share, _, name in sorted(rows, key=lambda r: int(r[1]))]
running, failed = [], False
while waiting or running:
    for run in [r for r in running if r[1].poll() is not None]:
        running.remove(run)
        failed |= run[1].returncode != 0
    free = budget - sum(share for share, _ in running)
    for test in list(waiting):
        if len(running) < jobs and (test[0] <= free or not running):
            waiting.remove(test)
            free -= test[0]
            running.append((test[0], subprocess.Popen(
                ["scripts/full-tests.sh", "--run-one", test[1]], stdin=subprocess.DEVNULL)))
    time.sleep(0.2)
sys.exit(failed)
' "$1" "$2"
}

check() {
    local tmp set part t fail=0
    tmp=$(mktemp -d)
    # shellcheck disable=SC2064 # expand now
    trap "rm -rf '$tmp'" EXIT
    cargo test -p tetraloma --test integration -- --list --format terse | names | sort >"$tmp/all"
    grep -E '::p[0-9]+$' "$tmp/all" >"$tmp/degree"
    # What the gate's tetraloma part runs: the tests of its modules, and native_cpu:: by name.
    : >"$tmp/rest"
    while IFS= read -r t; do
        case $t in
        *::) module_tests "$t" <"$tmp/all" >>"$tmp/rest" ;;
        *) echo "FAIL  outside a module, so the gate's tetraloma part cannot run it: $t"; fail=1 ;;
        esac
    done < <(modules <"$tmp/all")
    sort -o "$tmp/rest" "$tmp/rest"
    grep -q '^native_cpu::' "$tmp/rest" || { echo "FAIL  the gate's tetraloma part finds no native_cpu::"; fail=1; }
    for set in gate full; do
        : >"$tmp/$set"
        for part in $([ "$set" = gate ] && echo "$GATE_PARTS" || echo "$FULL_PARTS"); do
            select_tests "$set" "$part" <"$tmp/all" >"$tmp/part"
            echo "ok    $set $part: $(wc -l <"$tmp/part" | tr -d ' ') tests"
            [ -s "$tmp/part" ] || { echo "FAIL  $set $part is empty"; fail=1; }
            cat "$tmp/part" >>"$tmp/$set"
        done
        while IFS= read -r t; do
            echo "FAIL  in two parts of $set: $t"
            fail=1
        done < <(sort "$tmp/$set" | uniq -d)
    done
    while IFS= read -r t; do
        echo "FAIL  in no part: $t"
        fail=1
    done < <(sort -u "$tmp/gate" "$tmp/full" "$tmp/rest" | comm -23 "$tmp/all" -)
    while IFS= read -r t; do
        echo "FAIL  named by degree, but in the gate's tetraloma part: $t"
        fail=1
    done < <(comm -12 "$tmp/degree" "$tmp/rest")
    # The degree parts take the tests of one executable: no other may have tests named by degree.
    while IFS= read -r t; do
        echo "FAIL  tests named by degree outside tetraloma's integration tests: $t"
        fail=1
    done < <(git grep -lE 'degree_tests!|^ *fn p[0-9]+ *\( *\) *\{|\bp[0-9]+ [0-9]+, *p[0-9]+ [0-9]+' -- '*.rs' ':!tetraloma/tests/')
    [ "$fail" = 0 ] || exit 1
    echo "PASS  $(wc -l <"$tmp/degree" | tr -d ' ') tests named by degree, $(wc -l <"$tmp/rest" | tr -d ' ') others"
}

case ${1:-} in
--check)
    [ $# -eq 1 ] || usage
    check
    exit
    ;;
--run-one) # internal, for schedule
    run_one "$2"
    exit
    ;;
gate | full) set=$1 && shift ;;
*) usage ;;
esac
list=false
if [ "${1:-}" = --list ]; then
    list=true
    shift
fi
[ $# -eq 1 ] || usage
part=$1
case "$set $part" in
"gate workspace" | "gate tetraloma") [ "$list" = false ] || usage ;;
"gate degrees" | "full degrees" | "full sumfact-f32" | "full sumfact-f64") ;;
*) usage ;;
esac

device=${TETRALOMA_TEST_DEVICE:-}
case $device in
cuda)
    jobs=10
    # The remote machines have no Python oracles.
    export TETRALOMA_SKIP_PYTHON=${TETRALOMA_SKIP_PYTHON:-1}
    ;;
metal-native | metal) jobs=1 ;;
*)
    echo "full-tests.sh: TETRALOMA_TEST_DEVICE must be cuda, metal-native or metal, not '$device'" >&2
    exit 2
    ;;
esac
jobs=${TETRALOMA_FULL_TESTS_JOBS:-$jobs}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo "full-tests.sh: TETRALOMA_FULL_TESTS_JOBS must be a positive number" >&2; exit 2; }
features=(--features "tetraloma-testing/$device")

case "$device $set $part" in
"cuda gate workspace")
    exec cargo test --release --workspace --exclude tetraloma "${features[@]}" --no-fail-fast -- --test-threads=4
    ;;
"metal-native gate workspace" | "metal gate workspace") exec cargo test --workspace "${features[@]}" --no-fail-fast ;;
"metal-native full sumfact-f64" | "metal full sumfact-f64")
    echo "full-tests.sh: Metal has no f64" >&2
    exit 2
    ;;
"metal-native gate tetraloma" | "metal gate tetraloma")
    echo "full-tests.sh: on Metal, 'gate workspace' runs tetraloma too" >&2
    exit 2
    ;;
esac

TEST_EXE=$(cargo test --release -p tetraloma "${features[@]}" --test integration --no-run --message-format=json-render-diagnostics |
    python3 -I -c '
import json, sys
for line in sys.stdin:
    m = json.loads(line) if line.startswith("{") else {}
    if m.get("executable") and m["target"]["name"] == "integration":
        print(m["executable"])')
[ -x "$TEST_EXE" ] || { echo "full-tests.sh: no test executable" >&2; exit 1; }
export TEST_EXE
all=$("$TEST_EXE" --list --format terse | names)

if [ "$part" = tetraloma ]; then
    modules=$(modules <<<"$all")
    echo "gate tetraloma on $device: $(grep -cvE '::p[0-9]+$' <<<"$all") integration tests in $(wc -l <<<"$modules" | tr -d ' ') modules"
    status=0
    log=$(mktemp)
    # shellcheck disable=SC2064 # expand now
    trap "rm -f '$log'" EXIT
    cargo test --release -p tetraloma "${features[@]}" --test compile >"$log" 2>&1 &
    others=$!
    grep -v '^native_cpu::$' <<<"$modules" | sed 's/^/2 1 /' | schedule 6 14 || status=1
    wait "$others" || status=1
    cat "$log"
    scripts/full-tests.sh --run-one native_cpu:: || status=1
    cargo test --release -p tetraloma "${features[@]}" --lib -- --test-threads=4 || status=1
    cargo test --release -p tetraloma "${features[@]}" --doc || status=1
    [ "$status" = 0 ] && echo "PASS  gate tetraloma on $device" || echo "FAIL  gate tetraloma on $device"
    exit "$status"
fi
tests=$(select_tests "$set" "$part" <<<"$all")
[[ $device != metal* ]] || tests=$(grep -v '_f64::' <<<"$tests" || true)
[ -n "$tests" ] || { echo "full-tests.sh: no test selected" >&2; exit 1; }
if [ "$list" = true ]; then
    echo "$tests"
    exit
fi
echo "$set $part on $device: $(wc -l <<<"$tests" | tr -d ' ') tests, at most $jobs at a time"
status=0
shares <<<"$tests" | schedule "$jobs" 14 || status=1
[ "$status" = 0 ] && echo "PASS  $set $part on $device" || echo "FAIL  $set $part on $device"
exit "$status"
