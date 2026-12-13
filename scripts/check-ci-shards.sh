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
# Validates `.github/workflows/ci.yml` structurally:
#   - `cpu-tetraloma` and `cpu-function` must each have a single `matrix:` block containing
#     EXACTLY ONE non-comment line (`shard: [...]`) — any extra line (quoted or unquoted
#     `exclude`, `include`, extra matrix axis, block list item, or flow-style matrix) fails.
#   - No other job under `jobs:` may declare a `shard:` key (quoted or unquoted).
#   - `cpu-tetraloma`'s unflattened entries must keep literal `1` (`if: matrix.shard == 1`,
#     which runs `tetraloma-geometry --test integration`) and literal `'11,12'`
#     (`if: ... matrix.shard == '11,12'`, which runs this check).
if ! python3 -I - .github/workflows/ci.yml <<'PY'
import ast, re, sys

path = sys.argv[1]
want = {
    "cpu-tetraloma": [str(i) for i in range(1, 13)],
    "cpu-function": ["1", "2", "3"],
}
# Unflattened raw entries required by `if: matrix.shard == ...` conditions in `.github/workflows/ci.yml`.
required_raw_entries = {
    "cpu-tetraloma": [1, "11,12"],
    "cpu-function": [],
}

def strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line

with open(path, encoding="utf-8") as f:
    raw_lines = f.readlines()

in_jobs = False
cur_job = None
in_matrix = False
matrix_indent = None
matrix_count = {j: 0 for j in want}
matrix_lines = {j: [] for j in want}
fail = False

for lineno, raw in enumerate(raw_lines, 1):
    stripped = strip_yaml_comment(raw.rstrip("\r\n")).rstrip()
    if not stripped.strip():
        continue
    indent = len(stripped) - len(stripped.lstrip(" "))
    content = stripped.strip()

    if indent == 0:
        in_jobs = re.match(r'^["\']?jobs["\']?\s*:$', content) is not None
        cur_job = None
        in_matrix = False
        matrix_indent = None
        continue
    if not in_jobs:
        continue

    if indent == 2:
        m_job = re.match(r'^["\']?([A-Za-z0-9_-]+)["\']?\s*:$', content)
        cur_job = m_job.group(1) if m_job else None
        in_matrix = False
        matrix_indent = None
        continue

    if in_matrix and indent <= matrix_indent:
        in_matrix = False
        matrix_indent = None

    m_mat = re.match(r'^["\']?matrix["\']?\s*:(.*)$', content)
    if m_mat:
        rest = m_mat.group(1).strip()
        if cur_job in want:
            matrix_count[cur_job] += 1
            if rest:
                print(f"FAIL  {path}:{lineno} ({cur_job}): unsupported flow-style matrix: {content}")
                fail = True
            else:
                in_matrix = True
                matrix_indent = indent
        else:
            in_matrix = True
            matrix_indent = indent
            if rest and re.search(r'(?:^|[{,\s])["\']?shard["\']?\s*:', rest):
                print(f"FAIL  {path}:{lineno}: unexpected shard matrix under job '{cur_job}'")
                fail = True
        continue

    if in_matrix and cur_job in want:
        matrix_lines[cur_job].append((lineno, content))
        continue

    if re.search(r'(?:^|[{,\s])["\']?shard["\']?\s*:', content):
        print(f"FAIL  {path}:{lineno}: unexpected shard declaration under job '{cur_job}'")
        fail = True

for job, expected in want.items():
    if matrix_count[job] != 1:
        print(f"FAIL  {path}: expected exactly 1 matrix: block under job '{job}', found {matrix_count[job]}")
        fail = True
        continue
    entries = matrix_lines[job]
    if len(entries) != 1:
        print(f"FAIL  {path} ({job}): matrix: must contain only a single `shard: [...]` line (found {len(entries)} lines: {[c for _, c in entries]})")
        fail = True
        continue
    lineno, content = entries[0]
    m = re.match(r'^shard\s*:\s*(\[[^\]]*\])\s*$', content)
    if not m:
        print(f"FAIL  {path}:{lineno} ({job}): matrix line must be inline `shard: [...]` (got: {content})")
        fail = True
        continue
    try:
        parsed = ast.literal_eval(m.group(1))
    except (SyntaxError, ValueError):
        print(f"FAIL  {path}:{lineno} ({job}): invalid shard list literal: {content}")
        fail = True
        continue
    if not isinstance(parsed, list):
        print(f"FAIL  {path}:{lineno} ({job}): shard value is not a list: {content}")
        fail = True
        continue
    for req in required_raw_entries[job]:
        if not any(type(x) is type(req) and x == req for x in parsed):
            print(f"FAIL  {path}:{lineno} ({job}): raw shard matrix must keep literal entry {req!r} for conditional workflow steps (got: {parsed!r})")
            fail = True
    items = []
    for elem in parsed:
        if type(elem) is int:
            items.append(str(elem))
        elif isinstance(elem, str):
            parts = elem.split(",")
            if any(not p.strip() for p in parts):
                print(f"FAIL  {path}:{lineno} ({job}): empty shard in '{elem}'")
                fail = True
            else:
                items.extend(p.strip() for p in parts)
        else:
            print(f"FAIL  {path}:{lineno} ({job}): unsupported shard element {elem!r}")
            fail = True
    if sorted(items) == sorted(expected):
        print(f"ok    ci.yml:{job}:        {content}")
    else:
        print(f"FAIL  ci.yml:{job}:{lineno}: {content}: expected shards {' '.join(expected)}, each once")
        fail = True

sys.exit(1 if fail else 0)
PY
then
    fail=1
fi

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
    echo "+ cargo test -p tetraloma-function --features bench $target"
    # shellcheck disable=SC2086 # $target is one or two words
    cargo test -p tetraloma-function --features bench "$@" $target -- --list --format terse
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
