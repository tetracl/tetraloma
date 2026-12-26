#!/usr/bin/env bash
# usage: scripts/check-ci-shards.sh [cargo test option]...
# Checks hosted CI's pull request set and nightly set (ADR-0103) without running a test:
#   1. `.github/workflows/ci.yml` runs every shard: `cpu` shares 1-3 of scripts/ci-cpu-shard.sh,
#      `cpu-tetraloma` shards 1-11 (entries like "4,9" hold two) and `cpu-function` shards 1-3, each
#      once, and `cpu-nightly` shard `n` of both crates. Vulkan runs one representative suite
#      (`scripts/ci-vulkan.sh`, ADR-0094) rather than shards.
#   2. every test of `cargo test -p tetraloma` (lib, compile, integration and doc tests) and of
#      `cargo test -p tetraloma-function` is in the nightly set: selected by exactly one shard of
#      the pull request set or by `n` or `ui` (`TETRALOMA_SHARD_LIST=1` lists them), apart from the
#      release-only degrees below, which hosted CI does not run.
#   3. the tests missing from the pull request set are exactly those of scripts/ci-nightly-tests.txt,
#      each with a reason and, for a ThreadComm copy, an MPI target that exists.
#   4. `tetraloma`'s test targets are the library, `compile` and `integration`, and
#      `tetraloma-function`'s the library and `integration` (with doc tests); another target would be
#      in no listing.
#   5. scripts/ci-cpu-shard.sh and the jobs above cover every workspace crate once.
# It lists the tests of one build, by default debug with default features. An ignored test counts
# as selected (p = 5-8 in debug builds): the check is about selection.
# The options (for example --release) go to every cargo test. Exit status 1 on any finding.
set -eu
set -o pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

list=scripts/ci-nightly-tests.txt
# Not in hosted CI: M9h's tests at p = 5-8 (shards h5-h8), and p = 9 and 10. They are release only,
# and Metal and CUDA run them (the shard script's header).
excluded=(
    "integration high_order::open_ended_ranges_launch::p9"
    "integration high_order::open_ended_ranges_launch::p10"
)
fail=0
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# 1. The CI shard matrices, read with a YAML parser (PyYAML if available, else Ruby's Psych). Each job
# must have `strategy.matrix` with exactly one axis (no `include`, `exclude` or second axis); no other
# job may have an axis `shard`. `cpu-tetraloma` must keep the literal entry 5 and `cpu` the literal 1,
# which steps of these jobs name in their `if`.
parse_ci_jobs_json() {
    local wf=$1
    if python3 -c 'import yaml' >/dev/null 2>&1; then
        python3 - "$wf" <<'PY'
import json, sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    doc = yaml.safe_load(f)
if not isinstance(doc, dict) or not isinstance(doc.get("jobs"), dict):
    sys.stderr.write(f"FAIL  {sys.argv[1]}: missing top-level jobs mapping\n")
    sys.exit(1)
print(json.dumps({"jobs": doc["jobs"]}, default=str))
PY
    elif command -v ruby >/dev/null 2>&1; then
        ruby -ryaml -rjson -e '
            doc = YAML.safe_load(File.read(ARGV[0]), aliases: true)
            unless doc.is_a?(Hash) && doc["jobs"].is_a?(Hash)
              warn "FAIL  #{ARGV[0]}: missing top-level jobs mapping"
              exit 1
            end
            puts JSON.generate({"jobs" => doc["jobs"]})
        ' "$wf"
    else
        echo "FAIL  neither python3 PyYAML nor ruby is available to parse $wf" >&2
        return 1
    fi
}

if ! parse_ci_jobs_json .github/workflows/ci.yml >"$tmp/ci_jobs.json" ||
    ! python3 -I - .github/workflows/ci.yml "$tmp/ci_jobs.json" <<'PY'
import json, sys

path, json_path = sys.argv[1:3]
# job: (axis, every shard once, entry that a step's `if` names)
want = {
    "cpu": ("shard", ["1", "2", "3"], 1),
    "cpu-tetraloma": ("shard", [str(i) for i in range(1, 12)], 5),
    "cpu-function": ("shard", ["1", "2", "3"], None),
    "cpu-nightly": ("crate", ["tetraloma", "function"], None),
}
with open(json_path, encoding="utf-8") as f:
    jobs = json.load(f)["jobs"]
fail = False


def finding(text):
    global fail
    fail = True
    print(f"FAIL  {path}: {text}")


def matrix_of(job):
    strategy = (jobs.get(job) or {}).get("strategy") or {}
    return strategy.get("matrix")


for job in jobs:
    matrix = matrix_of(job)
    if job not in want and "shard" in json.dumps(matrix):
        finding(f"unexpected shard matrix under job '{job}'")
for job, (axis, expected, literal) in want.items():
    matrix = matrix_of(job)
    if not isinstance(matrix, dict) or list(matrix) != [axis] or not isinstance(matrix[axis], list):
        finding(f"job '{job}' must have a strategy.matrix with the one axis '{axis}', a list (got {matrix!r})")
        continue
    entries = matrix[axis]
    # cpu-tetraloma and cpu-function take several shards in one entry: "4,9", without spaces.
    grouped = job in ("cpu-tetraloma", "cpu-function")
    items = [item for entry in entries for item in (str(entry).split(",") if grouped else [str(entry)])]
    if sorted(items) != sorted(expected):
        finding(f"job '{job}': {axis}: {entries!r}: expected {' '.join(expected)}, each once")
    elif literal is not None and literal not in [e for e in entries if type(e) is int]:
        finding(f"job '{job}': {axis}: {entries!r}: a step's `if` names the entry {literal}")
    else:
        print(f"ok    ci.yml:{job}: {axis}: {entries!r}")
# The job `nightly` is green only if every job of the set is: it must need them all, `ui` among them.
rest = {"nightly", "process-documents", "pages"}
needs = set((jobs.get("nightly") or {}).get("needs") or [])
missing = sorted((set(jobs) | set(want) | {"ui"}) - rest - (needs & set(jobs)))
if missing:
    finding(f"job 'nightly' does not need, or ci.yml does not have: {', '.join(missing)}")
else:
    print(f"ok    ci.yml:nightly: needs all {len(needs)} jobs of the set")
sys.exit(1 if fail else 0)
PY
then
    fail=1
fi

cargo metadata --no-deps --format-version 1 >"$tmp/metadata.json"

# 5. The crates.
for k in 1 2 3; do scripts/ci-cpu-shard.sh --dry-run "$k" 2>&1; done >"$tmp/cpu"
if ! python3 -I - "$tmp/metadata.json" "$tmp/cpu" <<'PY'
import json, re, sys
from collections import Counter

crates = {p["name"] for p in json.load(open(sys.argv[1]))["packages"]}
runs = Counter(c for line in open(sys.argv[2]) if line.startswith("+ cargo test")
               for c in re.findall(r" -p (\S+)", line))
# tetraloma-geometry's unit and doc tests are two commands; cpu-tetraloma runs its integration tests.
expected = Counter({c: 1 for c in crates - {"tetraloma", "tetraloma-function"}})
expected["tetraloma-geometry"] = 2
if runs != expected:
    diff = {c: (runs[c], expected[c]) for c in runs.keys() | expected.keys() if runs[c] != expected[c]}
    print(f"FAIL  scripts/ci-cpu-shard.sh: crate: (runs, expected): {diff}")
    sys.exit(1)
print(f"ok    scripts/ci-cpu-shard.sh: {len(expected)} crates")
PY
then
    fail=1
fi

# 3. The list's rows: five fields, known MPI targets.
sed '/^#/d; /^$/d; s/ *| */|/g' "$list" >"$tmp/list"
if ! python3 -I - "$tmp/metadata.json" "$tmp/list" "$list" <<'PY'
import json, sys

# The targets that the pull request set runs: those that need the feature `mpi` alone.
targets = {t["name"] for p in json.load(open(sys.argv[1]))["packages"]
           if p["name"] == "tetraloma-mpi-tests" for t in p["targets"]
           if t["kind"] == ["test"] and t.get("required-features") == ["mpi"]}
fail = False
for line in open(sys.argv[2]):
    row = [f.strip() for f in line.rstrip("\n").split("|")]
    if len(row) != 5 or not all(row) or row[0] not in ("tetraloma", "tetraloma-function"):
        what = "needs a crate, a target, a test, an MPI target or -, and a reason"
    elif row[3] != "-" and row[3] not in targets:
        what = f"the pull request set runs no MPI target {row[3]}"
    else:
        continue
    print(f"FAIL  {sys.argv[3]}: {what}: {line.strip()}")
    fail = True
sys.exit(1 if fail else 0)
PY
then
    fail=1
fi

# Each listing follows a `+ cargo test` line, which names its target.
tag() {
    awk '
        /^\+ cargo test / {
            t = "integration"
            if ($0 ~ / --lib( |$)/) t = "lib"
            else if ($0 ~ / --doc( |$)/) t = "doc"
            else {
                for (i = 1; i < NF; i++) {
                    if ($i == "--test") {
                        t = $(i + 1)
                        break
                    }
                }
            }
            next
        }
        /: test$/ { sub(/: test$/, ""); print t " " $0 }
    '
}

# check_crate <crate> <shard script> <known targets> <shards of the pull request set> <shards added
# by the nightly set> <shards hosted CI does not run> [cargo test option]...
# Steps 2-4 for one crate. Reads `excluded`, the tests in no shard.
check_crate() {
    local crate=$1 script=$2 known=$3 pr=$4 added=$5 not_hosted=$6 target k set where t
    shift 6
    local features=()
    [ "$crate" != tetraloma-function ] || features=(--features bench)
    local targets
    targets=$(python3 -I -c '
import json, sys
print(",".join(sorted(" ".join(t["kind"]) + " " + t["name"] for p in json.load(open(sys.argv[1]))["packages"]
                      if p["name"] == sys.argv[2] for t in p["targets"])))
' "$tmp/metadata.json" "$crate")
    if [ "$targets" = "$known" ]; then
        echo "ok    $crate: targets $targets"
    else
        echo "FAIL  $crate: targets $targets, expected $known (update $script and this check)"
        fail=1
    fi

    for target in ${known//,/ }; do
        case $target in
        compile | integration) target="--test $target" ;;
        lib) target=--lib ;;
        *) continue ;;
        esac
        echo "+ cargo test $target"
        # shellcheck disable=SC2086 # $target is one or two words
        cargo test -p "$crate" ${features[@]+"${features[@]}"} "$@" $target -- --list --format terse
    done >"$tmp/listing"
    {
        echo "+ cargo test --doc"
        cargo test -p "$crate" ${features[@]+"${features[@]}"} "$@" --doc -- --list --format terse
    } >>"$tmp/listing"
    tag <"$tmp/listing" | sort >"$tmp/all"
    if [ ! -s "$tmp/all" ]; then
        echo "FAIL  $crate: the full listing is empty"
        fail=1
    fi

    # `<set> <shard> <target> <test>` of every selected test.
    : >"$tmp/selected"
    for k in $pr $added $not_hosted; do
        set=not-hosted
        [[ " $added " != *" $k "* ]] || set=nightly
        [[ " $pr " != *" $k "* ]] || set="pr"
        if ! TETRALOMA_SHARD_LIST=1 "$script" "$k" "$@" >"$tmp/shard"; then
            echo "FAIL  $crate: $script $k failed"
            fail=1
            continue
        fi
        tag <"$tmp/shard" | sed "s/^/$set $k /" >>"$tmp/selected"
        echo "ok    $crate shard $k ($set): $(tag <"$tmp/shard" | wc -l | tr -d ' ') tests"
    done
    [ "$crate" != tetraloma ] || printf 'not-hosted excluded %s\n' "${excluded[@]}" >>"$tmp/selected"

    cut -d ' ' -f 3- "$tmp/selected" | sort >"$tmp/names"
    while IFS= read -r t; do
        echo "FAIL  $crate: in no shard, so not in the nightly set: $t"
        fail=1
    done < <(comm -23 "$tmp/all" "$tmp/names")
    while IFS= read -r t; do
        where=$(t="$t" awk '{ k = $2; sub(/^[^ ]+ [^ ]+ /, ""); if ($0 == ENVIRON["t"]) printf " %s", k }' "$tmp/selected")
        echo "FAIL  $crate: in more than one shard ($where): $t"
        fail=1
    done < <(uniq -d "$tmp/names")
    # A selected name the full listing lacks: an exclusion that no longer exists.
    while IFS= read -r t; do
        echo "FAIL  $crate: selected but not in the full listing: $t"
        fail=1
    done < <(comm -13 "$tmp/all" <(sort -u "$tmp/names"))

    # The tests the pull request set lacks are the listed ones.
    awk '$1 != "nightly" { sub(/^[^ ]+ [^ ]+ /, ""); print }' "$tmp/selected" | sort -u >"$tmp/not-nightly"
    awk -F'|' -v crate="$crate" '$1 == crate { print $2 " " $3 }' "$tmp/list" | sort >"$tmp/listed"
    while IFS= read -r t; do
        echo "FAIL  $crate: missing from the pull request set and not in $list: $t"
        fail=1
    done < <(comm -23 "$tmp/all" "$tmp/not-nightly" | comm -23 - "$tmp/listed")
    while IFS= read -r t; do
        echo "FAIL  $crate: in $list, but no such test runs in the nightly set only: $t"
        fail=1
    done < <(comm -23 "$tmp/all" "$tmp/not-nightly" | comm -13 - "$tmp/listed")
    summary+="$(wc -l <"$tmp/all" | tr -d ' ') tests of $crate, $(wc -l <"$tmp/listed" | tr -d ' ') of them in the nightly set only; "
}

summary=
check_crate tetraloma scripts/ci-tetraloma-shard.sh "lib tetraloma,test compile,test integration" \
    "1 2 3 4 5 6 7 8 9 10 11" "n ui" "h5 h6 h7 h8" "$@"
check_crate tetraloma-function scripts/ci-function-shard.sh "lib tetraloma_function,test integration" \
    "1 2 3" "n" "" "$@"

if [ "$fail" -ne 0 ]; then
    exit 1
fi
echo "PASS  ${summary%; }"
