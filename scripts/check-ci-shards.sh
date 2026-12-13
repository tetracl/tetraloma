#!/usr/bin/env bash
# usage: scripts/check-ci-shards.sh [cargo test option]...
# Checks that the CI shard scripts still run every test of `tetraloma` and `tetraloma-function`
# once (E3), without running the tests:
#   1. `.github/workflows/ci.yml` has exactly two `shard:` matrices: `cpu-tetraloma` (shards 1-12,
#      each once; entries like "11,12" hold two) and `cpu-function` (shards 1-3, each once).
#      Vulkan runs as a single representative job (`scripts/ci-vulkan.sh`, ADR-0094) rather than
#      a shard matrix.
#   2. every test of `cargo test -p tetraloma` (lib, compile, integration and doc tests) is
#      selected by exactly one of shards 1-12, h5-h8 (p = 5-8, which hosted CI does not run) or
#      the exclusion below, by `scripts/ci-tetraloma-shard.sh` (`TETRALOMA_SHARD_LIST=1`).
#   3. `tetraloma`'s test targets are the library, `compile` and `integration` (with doc tests);
#      another target would be in no listing.
#   4. `tetraloma-function`'s test targets are the library and `integration` (with doc tests),
#      and every test of `cargo test -p tetraloma-function` is selected by exactly one of shards
#      1-3 of `scripts/ci-function-shard.sh` (`TETRALOMA_SHARD_LIST=1`).
# It lists the tests of one build, by default debug with default features. An ignored test counts
# as selected (p = 5-8 in debug builds): the check is about selection.
# The options (for example --release) go to every cargo test. Exit status 1 on any finding.
set -eu
set -o pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

shards=(1 2 3 4 5 6 7 8 9 10 11 12)
uncovered=(h5 h6 h7 h8)
fn_shards=(1 2 3)
# In no shard: p = 9 and 10, release only; Metal, CUDA and the CPU runtime run them (the shard
# script's header).
excluded=(
    "integration high_order::open_ended_ranges_launch::p9"
    "integration high_order::open_ended_ranges_launch::p10"
)
fail=0
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# 1. The CI shard matrices (`cpu-tetraloma` and `cpu-function`; vulkan runs scripts/ci-vulkan.sh since ADR-0094).
grep -E '^ +shard: \[' .github/workflows/ci.yml >"$tmp/all_matrices" || true
if [ "$(wc -l <"$tmp/all_matrices")" -ne 2 ]; then
    echo "FAIL  expected exactly 2 shard matrices in ci.yml (cpu-tetraloma and cpu-function):"
    cat "$tmp/all_matrices"
    fail=1
fi

check_job_matrix() {
    local job=$1
    shift
    printf '%s\n' "$@" | sort >"$tmp/want"
    awk -v job="$job" '
        $0 ~ ("^  " job ":[[:space:]]*$") { in_job = 1; next }
        in_job && /^  [A-Za-z0-9_-]+:/ { in_job = 0 }
        in_job && /^ +shard: \[/ { print }
    ' .github/workflows/ci.yml >"$tmp/matrices"
    if [ "$(wc -l <"$tmp/matrices")" -ne 1 ]; then
        echo "FAIL  expected exactly 1 shard matrix under ${job} in ci.yml:"
        cat "$tmp/matrices"
        fail=1
        return
    fi
    local line
    while IFS= read -r line; do
        echo "$line" | sed -e 's/.*\[//' -e 's/\].*//' | tr -d "\"' " | tr ',' '\n' |
            sort >"$tmp/got"
        if cmp -s "$tmp/want" "$tmp/got"; then
            echo "ok    ci.yml:${job}:${line}"
        else
            echo "FAIL  ci.yml:${job}:${line}: not shards $*, each once"
            fail=1
        fi
    done <"$tmp/matrices"
}

check_job_matrix cpu-tetraloma "${shards[@]}"
check_job_matrix cpu-function "${fn_shards[@]}"

# 3. The test targets (before step 2, whose listings assume them).
cargo metadata --no-deps --format-version 1 | python3 -I -c '
import json, sys
for p in json.load(sys.stdin)["packages"]:
    if p["name"] == "tetraloma":
        for t in p["targets"]:
            print(" ".join(t["kind"]), t["name"])
' | sort >"$tmp/targets"
printf '%s\n' "lib tetraloma" "test compile" "test integration" >"$tmp/known"
if cmp -s "$tmp/known" "$tmp/targets"; then
    echo "ok    targets: $(tr '\n' ',' <"$tmp/targets" | sed 's/,$//')"
else
    echo "FAIL  tetraloma's targets are not the library, \`compile\` and \`integration\` (update the shard script and this check):"
    sed 's/^/        /' "$tmp/targets"
    fail=1
fi

# 2. The tests. Each listing follows a `+ cargo test` line, which names its target.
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
for target in --lib "--test compile" "--test integration" --doc; do
    echo "+ cargo test $target"
    # shellcheck disable=SC2086 # $target is one or two words
    cargo test -p tetraloma "$@" $target -- --list --format terse
done | tag | sort >"$tmp/all"
: >"$tmp/selected"
for k in "${shards[@]}" "${uncovered[@]}"; do
    if ! TETRALOMA_SHARD_LIST=1 scripts/ci-tetraloma-shard.sh "$k" "$@" >"$tmp/shard"; then
        echo "FAIL  shard $k: scripts/ci-tetraloma-shard.sh failed"
        fail=1
        continue
    fi
    tag <"$tmp/shard" | sed "s/^/$k /" >>"$tmp/selected"
    echo "ok    shard $k: $(tag <"$tmp/shard" | wc -l | tr -d ' ') tests"
done
for e in "${excluded[@]}"; do echo "excluded $e"; done >>"$tmp/selected"
cut -d ' ' -f 2- "$tmp/selected" | sort >"$tmp/names"

comm -23 "$tmp/all" "$tmp/names" >"$tmp/missing"
uniq -d "$tmp/names" >"$tmp/dups"
comm -13 "$tmp/all" <(sort -u "$tmp/names") >"$tmp/unknown"
while IFS= read -r t; do echo "FAIL  in no shard: $t"; done <"$tmp/missing"
while IFS= read -r t; do
    where=$(t="$t" awk '{ k = $1; sub(/^[^ ]+ /, ""); if ($0 == ENVIRON["t"]) printf " %s", k }' "$tmp/selected")
    echo "FAIL  in more than one shard ($where): $t"
done <"$tmp/dups"
# A selected name the full listing lacks: an exclusion that no longer exists.
while IFS= read -r t; do echo "FAIL  selected but not in the full listing: $t"; done <"$tmp/unknown"
if [ -s "$tmp/missing" ] || [ -s "$tmp/dups" ] || [ -s "$tmp/unknown" ]; then
    fail=1
fi
if [ "$(wc -l <"$tmp/all")" -eq 0 ]; then
    echo "FAIL  the full listing is empty"
    fail=1
fi

# 4. tetraloma-function's test targets and shards 1-3 (`scripts/ci-function-shard.sh`).
cargo metadata --no-deps --format-version 1 | python3 -I -c '
import json, sys
for p in json.load(sys.stdin)["packages"]:
    if p["name"] == "tetraloma-function":
        for t in p["targets"]:
            print(" ".join(t["kind"]), t["name"])
' | sort >"$tmp/fn_targets"
printf '%s\n' "lib tetraloma_function" "test integration" >"$tmp/fn_known"
if cmp -s "$tmp/fn_known" "$tmp/fn_targets"; then
    echo "ok    tetraloma-function targets: $(tr '\n' ',' <"$tmp/fn_targets" | sed 's/,$//')"
else
    echo "FAIL  tetraloma-function's targets are not the library and \`integration\` (update scripts/ci-function-shard.sh and this check):"
    sed 's/^/        /' "$tmp/fn_targets"
    fail=1
fi

for target in --lib "--test integration" --doc; do
    echo "+ cargo test -p tetraloma-function $target"
    # shellcheck disable=SC2086 # $target is one or two words
    cargo test -p tetraloma-function "$@" $target -- --list --format terse
done | tag | sort >"$tmp/fn_all"
: >"$tmp/fn_selected"
for k in "${fn_shards[@]}"; do
    if ! TETRALOMA_SHARD_LIST=1 scripts/ci-function-shard.sh "$k" "$@" >"$tmp/fn_shard"; then
        echo "FAIL  tetraloma-function shard $k: scripts/ci-function-shard.sh failed"
        fail=1
        continue
    fi
    tag <"$tmp/fn_shard" | sed "s/^/$k /" >>"$tmp/fn_selected"
    echo "ok    tetraloma-function shard $k: $(tag <"$tmp/fn_shard" | wc -l | tr -d ' ') tests"
done
cut -d ' ' -f 2- "$tmp/fn_selected" | sort >"$tmp/fn_names"

comm -23 "$tmp/fn_all" "$tmp/fn_names" >"$tmp/fn_missing"
uniq -d "$tmp/fn_names" >"$tmp/fn_dups"
comm -13 "$tmp/fn_all" <(sort -u "$tmp/fn_names") >"$tmp/fn_unknown"
while IFS= read -r t; do echo "FAIL  tetraloma-function in no shard: $t"; done <"$tmp/fn_missing"
while IFS= read -r t; do
    where=$(t="$t" awk '{ k = $1; sub(/^[^ ]+ /, ""); if ($0 == ENVIRON["t"]) printf " %s", k }' "$tmp/fn_selected")
    echo "FAIL  tetraloma-function in more than one shard ($where): $t"
done <"$tmp/fn_dups"
while IFS= read -r t; do echo "FAIL  tetraloma-function selected but not in the full listing: $t"; done <"$tmp/fn_unknown"
if [ -s "$tmp/fn_missing" ] || [ -s "$tmp/fn_dups" ] || [ -s "$tmp/fn_unknown" ]; then
    fail=1
fi
if [ "$(wc -l <"$tmp/fn_all")" -eq 0 ]; then
    echo "FAIL  the tetraloma-function full listing is empty"
    fail=1
fi

if [ "$fail" -ne 0 ]; then
    exit 1
fi
echo "PASS  $(wc -l <"$tmp/all" | tr -d ' ') tests of tetraloma (shards ${shards[*]}, ${uncovered[*]} or exclusion; cpu-tetraloma holds ${shards[*]});" \
    "$(wc -l <"$tmp/fn_all" | tr -d ' ') tests of tetraloma-function (shards ${fn_shards[*]}; cpu-function holds ${fn_shards[*]})"
