#!/usr/bin/env bash
# Checks scripts/full-tests-due.sh without network: a small repository with one commit per kind of
# change, and a stub of gh that prints the issue.
set -euo pipefail
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/repo/scripts"
cp scripts/full-tests-due.sh "$tmp/repo/scripts/"
cat >"$tmp/bin/gh" <<'STUB'
#!/usr/bin/env bash
[ "${GH_FAILS:-0}" = 0 ] || exit 1
cat "$ISSUE_FILE"
STUB
chmod +x "$tmp/bin/gh"
export PATH="$tmp/bin:$PATH" ISSUE_FILE="$tmp/issue.json"
cd "$tmp/repo"
git init -q .
# No background maintenance: it packs the object that a case below moves away.
git config maintenance.auto false
git config gc.auto 0
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.org GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.org

# commit <file> <line>: adds the line to the file and prints the commit.
commit() {
    mkdir -p "$(dirname "$1")"
    echo "$2" >>"$1"
    git add . && git commit -q -m x && git rev-parse HEAD
}
printf '[workspace.dependencies]\ncubecl = "=0.11.0"\nserde = "1"\n' >Cargo.toml
echo '#[cube(launch)]' >kernel.rs
mkdir -p tetraloma-geometry/src tetraloma/src && mv kernel.rs tetraloma-geometry/src/measure.rs
base=$(commit tetraloma/src/lib.rs 'pub fn f() {}')
docs=$(commit docs/x.md text)
host=$(commit tetraloma/src/lib.rs 'pub fn g() {}')
kernel=$(commit tetraloma-geometry/src/measure.rs 'fn k() {}')
serde=$(commit Cargo.toml 'rand = "1"')
sed 's/cubecl = .*/cubecl = "=0.12.0"/' Cargo.toml >new && mv new Cargo.toml
pin=$(commit docs/x.md more)
policy=$(commit tetraloma-function/degree-policy.toml '[Gpu]')
comm=$(commit tetraloma-comm/src/lib.rs 'fn c() {}')
simd=$(commit tetraloma-device/src/simd/neon.rs 'fn s() {}')
table=$(commit tetraloma-geometry/src/sumfact/mod.rs 'fn t() {}')
plan=$(commit tetraloma-device/src/plan.rs 'fn p() {}')
choice=$(commit tetraloma-function/src/policy.rs 'fn q() {}')
harness=$(commit tetraloma-testing/src/parallel.rs 'use tetraloma_comm::CommDyn;')
orient=$(commit tetraloma-geometry/src/orient/propagate.rs 'use tetraloma_parallel::CommDyn;')
ranks=$(commit tetraloma-comm-testing/src/world_size.rs 'fn w() {}')
guard=$(commit tetraloma-testing-base/src/lib.rs 'fn h() {}')
cube=$(commit tetraloma-function/src/eval.rs '#[cube(launch)]')
exec=$(commit tetraloma-graph/src/quality.rs 'native_exec();')
plain=$(commit tetraloma-function/src/util.rs 'fn u() {}')
vector=$(commit tetraloma-device/vector-policy.toml '[Gpu]')

# issue <run>=<date>,<commit>...: the record with these rows.
issue() {
    local row body='| Run | Last pass | Commit | Machine |\n| --- | --- | --- | --- |\n'
    for row; do
        body+="| ${row%%=*} | $(cut -d, -f1 <<<"${row#*=}") | \`$(cut -d, -f2 <<<"${row#*=}")\` | M |\\n"
    done
    printf '{"title":"Full test runs","body":"%s"}\n' "$body" >"$ISSUE_FILE"
}
# all <date> <commit>: the record with one pass for every run.
all() { issue "CUDA, full range=$1,$2" "Metal, full range=$1,$2" "CUDA, gate degrees=$1,$2" "MPI on two nodes=$1,$2" "CUDA, MPI on 2 and 4 ranks=$1,$2" "Native CPU with AVX-512=$1,$2"; }

# check <what> <exit status> <start|gate> <commit to test> <pattern the output must hold, or ! pattern>...
check() {
    local what=$1 want=$2 when=$3 head=$4 out status=0 pattern
    shift 4
    out=$(scripts/full-tests-due.sh "$when" --commit "$head" --today 2027-01-10 2>&1) || status=$?
    [ "$status" = "$want" ] || { printf 'FAIL  %s: exit status %s, expected %s\n%s\n' "$what" "$status" "$want" "$out"; exit 1; }
    for pattern; do
        case $pattern in
        "! "*) ! grep -qE -- "${pattern#! }" <<<"$out" ;;
        *) grep -qE -- "$pattern" <<<"$out" ;;
        esac || { printf 'FAIL  %s: "%s"\n%s\n' "$what" "$pattern" "$out"; exit 1; }
    done
    echo "ok    $what"
}

all 2027-01-01 "$host"
check "a kernel changed nine days after the pass" 1 start "$kernel" '^DUE +CUDA, full range: .*tetraloma-geometry/src/measure.rs' '! Metal' '! nothing is due' '! CUDA, MPI on 2 and 4 ranks'
check "at a gate, Metal too" 1 gate "$kernel" '^DUE +CUDA, full range' '^DUE +Metal, full range' '^DUE +CUDA, gate degrees' '^ok +MPI on two nodes' '^DUE +Native CPU' '^ok +CUDA, MPI on 2 and 4 ranks'
all 2027-01-03 "$host"
check "seven days are enough" 1 start "$kernel" '^DUE +CUDA, full range'
all 2027-01-04 "$host"
check "six days are too recent" 0 start "$kernel" '^ok +CUDA, full range: .*6 days' 'nothing is due'
check "a gate run has no seven days" 1 gate "$kernel" '^ok +CUDA, full range' '^DUE +CUDA, gate degrees'
all 2026-12-01 "$base"
check "no relevant change" 0 gate "$docs" '^ok +CUDA, full range: nothing relevant' '^ok +CUDA, gate degrees' 'nothing is due'
all 2026-12-01 "$docs"
check "host code matters to the gate run only" 1 gate "$host" '^ok +CUDA, full range' '^DUE +CUDA, gate degrees' '^ok +MPI'
all 2026-12-01 "$kernel"
check "another dependency" 0 gate "$serde" 'nothing is due'
all 2026-12-01 "$serde"
check "the CubeCL pin" 1 start "$pin" '^DUE +CUDA, full range: .*Cargo.toml' '! CUDA, MPI on 2 and 4 ranks'
check "the CubeCL pin at a gate" 1 gate "$pin" '^DUE +CUDA, MPI on 2 and 4 ranks: .*Cargo.toml' '^ok +MPI on two nodes'
all 2026-12-01 "$pin"
check "a policy" 1 start "$policy" '^DUE +CUDA, full range: .*degree-policy.toml'
all 2026-12-01 "$policy"
check "communication" 1 gate "$comm" '^DUE +MPI on two nodes' '^ok +CUDA, gate degrees' '^ok +Native CPU' '^DUE +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$comm"
check "native code" 1 gate "$simd" '^DUE +Native CPU' '^DUE +CUDA, full range' '^ok +MPI' '^DUE +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$simd"
check "the tables of a kernel" 1 gate "$table" '^DUE +CUDA, full range: .*sumfact/mod.rs' '^DUE +Native CPU' '^ok +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$table"
check "launch plans" 1 gate "$plan" '^DUE +CUDA, full range' '^DUE +Native CPU' '^ok +MPI' '^DUE +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$plan"
check "the choice of a strategy" 1 gate "$choice" '^DUE +CUDA, full range' '^DUE +Native CPU'
all 2026-12-01 "$choice"
check "the checks of the MPI targets" 1 gate "$harness" '^DUE +MPI on two nodes' '^ok +CUDA, gate degrees' '^DUE +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$harness"
check "distributed code in tetraloma-geometry" 1 gate "$orient" '^DUE +MPI on two nodes: .*orient/propagate.rs'
all 2026-12-01 "$orient"
check "the checks of the communicators" 1 gate "$ranks" '^DUE +MPI on two nodes' '^ok +CUDA, gate degrees'
all 2026-12-01 "$ranks"
check "the rank-count guard" 1 gate "$guard" '^DUE +MPI on two nodes' '^ok +CUDA, gate degrees' '^DUE +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$guard"
check "a kernel outside tetraloma-geometry" 1 gate "$cube" '^DUE +CUDA, full range: .*eval.rs' '^ok +Native CPU'
all 2026-12-01 "$cube"
check "native code without native in its path" 1 gate "$exec" '^DUE +Native CPU.*quality.rs' '^ok +CUDA, full range'
all 2026-12-01 "$exec"
check "neither kernel nor native code" 1 gate "$plain" '^ok +CUDA, full range' '^DUE +CUDA, gate degrees' '^ok +MPI' '^ok +Native CPU' '^ok +CUDA, MPI on 2 and 4 ranks'
all 2026-12-01 "$plain"
check "the vector policy" 1 gate "$vector" '^DUE +CUDA, MPI on 2 and 4 ranks: .*vector-policy.toml' '^DUE +CUDA, full range' '^ok +MPI on two nodes'

issue "CUDA, full range=none,none"
check "no recorded pass" 1 start "$docs" '^DUE +CUDA, full range: no pass'
issue "Metal, full range=2026-12-01,$base"
check "no row" 1 start "$docs" '^DUE +CUDA, full range: no pass'
issue "CUDA, full range=2026-13-01,$base"
check "a date that is none" 3 start "$docs" '^UNKNOWN +CUDA, full range' '! nothing is due'
issue "CUDA, full range=2027-02-01,$base"
check "a date in the future" 3 start "$docs" '^UNKNOWN +CUDA, full range'
issue "CUDA, full range=2027-01-09,$docs" "CUDA, full range=none,none"
check "two rows of one run" 3 start "$docs" 'cannot read the issue' '! nothing is due'
# shellcheck disable=SC2016 # Markdown's backticks
printf '{"title":"Full test runs","body":"| Run | Last pass | Commit | Machine |\\n| - | - | - | - |\\n| CUDA, full range | 2027-01-09 | ` %s ` | M |\\n\\n| A | B |\\n| CUDA, full range | none | none | M |\\n"}\n' "$docs" >"$ISSUE_FILE"
check "another table after it" 0 start "$docs" 'nothing is due'
all 2027-01-09 0000000000000000000000000000000000000001
check "an unknown commit" 3 start "$docs" '^UNKNOWN +CUDA, full range: .*0000000' '! nothing is due'
all 2027-01-09 --output=x
check "a commit that is none" 3 start "$docs" '^UNKNOWN +CUDA, full range' '! nothing is due'
all 2027-01-09 "$docs"
GH_FAILS=1 check "GitHub does not answer" 3 gate "$docs" 'cannot read the issue' '! nothing is due'
# A missing tree: git diff fails, and the run must not look unchanged.
tree=$(git rev-parse "$base^{tree}") && all 2026-12-01 "$base"
mv ".git/objects/${tree:0:2}/${tree:2}" "$tmp/tree"
check "git cannot compare" 3 start "$kernel" '^UNKNOWN +CUDA, full range' '! nothing is due'
mv "$tmp/tree" ".git/objects/${tree:0:2}/${tree:2}"
echo '{"title":"Another issue","body":"x"}' >"$ISSUE_FILE"
check "another issue" 3 start "$docs" 'cannot read the issue' '! nothing is due'
echo '{"title":"Full test runs","body":"x"}' >"$ISSUE_FILE"
check "an issue without the table" 3 start "$docs" 'cannot read the issue' '! nothing is due'
check "an unknown commit to test" 3 start 0000000000000000000000000000000000000001 'unknown commit' '! nothing is due'
status=0
scripts/full-tests-due.sh start --today tomorrow >/dev/null 2>&1 || status=$?
[ "$status" = 2 ] || { echo "FAIL  a --today that is none: exit status $status"; exit 1; }
echo "ok    a --today that is none"
echo "PASS"
