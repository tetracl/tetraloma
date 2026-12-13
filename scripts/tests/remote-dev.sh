#!/usr/bin/env bash
# Stubbed unit tests for scripts/remote-dev.sh (ADR-0093).
# Runs with fake ssh and rsync binaries in a temporary directory; makes no network calls.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SCRIPT="$ROOT/scripts/remote-dev.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0

pass() {
    PASS=$((PASS + 1))
    printf 'PASS: %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf 'FAIL: %s\n' "$1" >&2
}

assert_eq() {
    local name=$1 expected=$2 actual=$3
    if [ "$expected" = "$actual" ]; then
        pass "$name"
    else
        fail "$name (expected '$expected', got '$actual')"
    fi
}

assert_contains() {
    local name=$1 needle=$2 haystack=$3
    case $haystack in
        *"$needle"*) pass "$name" ;;
        *) fail "$name (missing '$needle' in output)" ;;
    esac
}

assert_status() {
    local name=$1 expected=$2
    shift 2
    local rc=0
    "$@" >/dev/null 2>&1 || rc=$?
    assert_eq "$name" "$expected" "$rc"
}

# Create fake ssh and rsync executables that execute locally against TMP.
FAKE_BIN="$TMP/bin"
mkdir -p "$FAKE_BIN"

cat >"$FAKE_BIN/rsync" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "--version" ]; then
    echo "rsync  version 3.2.7  protocol version 31"
    exit 0
fi
printf '%s\n' "$@" >"${FAKE_RSYNC_LOG:?}"
# Simulate --rsync-path mkdir and create the destination directory.
dest="${!#}"
remote_dir="${dest#*:}"
remote_dir="${remote_dir%/}"
mkdir -p "$remote_dir"
EOF
chmod +x "$FAKE_BIN/rsync"

cat >"$FAKE_BIN/ssh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" >"${FAKE_SSH_LOG:?}"
if [ "${FAKE_SSH_FAIL:-0}" = "1" ]; then
    exit 255
fi
# Run the remote `bash -s` script locally.
exec bash -s
EOF
chmod +x "$FAKE_BIN/ssh"

# Fake cargo for --check test.
cat >"$FAKE_BIN/cargo" <<'EOF'
#!/usr/bin/env bash
echo "cargo 1.99.1 (fake)"
EOF
chmod +x "$FAKE_BIN/cargo"

ENV_A4000="$TMP/targets-a4000.env"
cat >"$ENV_A4000" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$TMP/a4000-hpc
A4000_MODULES='export CUDA_PATH=/fake/cuda; export FOO_MOD=from_a4000'
EOF

ENV_OVERRIDE="$TMP/targets-override.env"
cat >"$ENV_OVERRIDE" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$TMP/a4000-hpc
A4000_MODULES='export FOO_MOD=from_a4000'
DEV_HOST=custom-dev
DEV_BASE=$TMP/custom-base
DEV_MODULES='export FOO_MOD=from_dev'
DEV_BUILD_JOBS=12
DEV_CPU_THREADS=6
DEV_TEST_THREADS=2
DEV_NICE=0
EOF

# 1. Config fallback to A4000_* (isolated under <A4000_BASE>/dev)
out=$(TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo check)
assert_contains "fallback DEV_HOST" "host=test-a4000" "$out"
assert_contains "fallback DEV_BASE isolated" "base=$TMP/a4000-hpc/dev" "$out"
assert_contains "fallback shared target" "target=$TMP/a4000-hpc/dev/target" "$out"
assert_contains "default device cpu" "device=cpu" "$out"
assert_contains "default build jobs 16" "build_jobs=16" "$out"

# 2. Explicit DEV_* overrides
out=$(TETRALOMA_TARGETS_ENV="$ENV_OVERRIDE" "$SCRIPT" --device native-cpu --dry-run -- cargo test -p tetraloma-device)
assert_contains "override DEV_HOST" "host=custom-dev" "$out"
assert_contains "override DEV_BASE" "base=$TMP/custom-base" "$out"
assert_contains "override device native-cpu" "device=native-cpu" "$out"
assert_contains "override build_jobs 12" "build_jobs=12" "$out"
assert_contains "override cpu_threads 6" "cpu_threads=6" "$out"
assert_contains "override test_threads 2" "test_threads=2" "$out"
assert_contains "override nice 0" "nice=0" "$out"

# 3. Missing config exits 125
assert_status "missing targets.env exits 125" 125 \
    env TETRALOMA_TARGETS_ENV="$TMP/nonexistent.env" "$SCRIPT" --dry-run -- cargo check

# 4. Reject GPU backends and GPU runtime features (exit 2)
assert_status "reject --device cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device cuda --dry-run -- cargo test
assert_status "reject --device metal" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device metal --dry-run -- cargo test
assert_status "reject --device vulkan" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device vulkan --dry-run -- cargo test
assert_status "reject TETRALOMA_TEST_DEVICE=cuda env" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" TETRALOMA_TEST_DEVICE=cuda "$SCRIPT" --dry-run -- cargo test
assert_status "reject --features tetraloma-testing/cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --features tetraloma-testing/cuda
assert_status "reject space-separated GPU feature" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --features "testing tetraloma-testing-base/metal"
assert_status "reject -Fcuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -Fcuda
assert_status "reject inline TETRALOMA_TEST_DEVICE=cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env TETRALOMA_TEST_DEVICE=cuda cargo test

# 5. End-to-end stubbed sync + exec (no remote venv -> TETRALOMA_SKIP_PYTHON=1)
RSYNC_LOG="$TMP/rsync.log"
SSH_LOG="$TMP/ssh.log"
# shellcheck disable=SC2016 # expressions intentionally expand in remote bash -c
out=$(
    PATH="$FAKE_BIN:$PATH" \
    FAKE_RSYNC_LOG="$RSYNC_LOG" \
    FAKE_SSH_LOG="$SSH_LOG" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    TETRALOMA_VECTOR_SIZE=widest \
    "$SCRIPT" --device cubecl-cpu -- bash -c '
        printf "pwd=%s\n" "$PWD"
        printf "target=%s\n" "$CARGO_TARGET_DIR"
        printf "jobs=%s\n" "$CARGO_BUILD_JOBS"
        printf "dev=%s\n" "$TETRALOMA_TEST_DEVICE"
        printf "vec=%s\n" "$TETRALOMA_VECTOR_SIZE"
        printf "cputhr=%s\n" "$TETRALOMA_CPU_THREADS"
        printf "testthr=%s\n" "$RUST_TEST_THREADS"
        printf "cuda_path=%s\n" "${CUDA_PATH-UNSET}"
        printf "skip_py=%s\n" "${TETRALOMA_SKIP_PYTHON-UNSET}"
        printf "mod=%s\n" "${FOO_MOD-UNSET}"
        printf "cubecl=%s\n" "$(tr "\n" " " < cubecl.toml)"
        printf "arg1=%s\narg2=%s\n" "$1" "$2"
    ' _ "hello world" "--nocapture"
)
assert_contains "remote target dir under dev base" "target=$TMP/a4000-hpc/dev/target" "$out"
assert_contains "remote build jobs 16" "jobs=16" "$out"
assert_contains "remote device cubecl-cpu" "dev=cubecl-cpu" "$out"
assert_contains "forwarded TETRALOMA_VECTOR_SIZE" "vec=widest" "$out"
assert_contains "remote cpu threads 8" "cputhr=8" "$out"
assert_contains "remote test threads 4" "testthr=4" "$out"
assert_contains "CUDA_PATH unset" "cuda_path=UNSET" "$out"
assert_contains "skip python set when no venv" "skip_py=1" "$out"
assert_contains "DEV_MODULES sourced" "mod=from_a4000" "$out"
assert_contains "cubecl.toml written" 'cubecl=[environment] path = "global" ' "$out"
assert_contains "quoted arg1 preserved" "arg1=hello world" "$out"
assert_contains "arg2 preserved" "arg2=--nocapture" "$out"

rsync_args=$(cat "$RSYNC_LOG")
assert_contains "rsync protects cubecl.toml" "P /cubecl.toml" "$rsync_args"
assert_contains "rsync excludes .git" "- /.git" "$rsync_args"
assert_contains "rsync excludes targets.env" "- /scripts/hpc/targets.env" "$rsync_args"
assert_contains "rsync respects .gitignore" ":- .gitignore" "$rsync_args"
assert_contains "rsync ssh enables ControlMaster" "ControlMaster=auto" "$rsync_args"

ssh_args=$(cat "$SSH_LOG")
assert_contains "ssh enables ControlMaster" "ControlMaster=auto" "$ssh_args"
assert_contains "ssh sets ConnectTimeout" "ConnectTimeout=15" "$ssh_args"
assert_contains "ssh clears forwardings" "ClearAllForwardings=yes" "$ssh_args"

# 6. Remote .venv present -> exports TETRALOMA_PYTHON and leaves TETRALOMA_SKIP_PYTHON unset
mkdir -p "$TMP/a4000-hpc/dev/.venv/bin"
printf '#!/usr/bin/env bash\nexit 0\n' >"$TMP/a4000-hpc/dev/.venv/bin/python"
chmod +x "$TMP/a4000-hpc/dev/.venv/bin/python"
# shellcheck disable=SC2016 # expressions intentionally expand in remote bash -c
out=$(
    PATH="$FAKE_BIN:$PATH" \
    FAKE_RSYNC_LOG="$RSYNC_LOG" \
    FAKE_SSH_LOG="$SSH_LOG" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    "$SCRIPT" --no-sync -- bash -c 'printf "py=%s skip=%s\n" "${TETRALOMA_PYTHON-UNSET}" "${TETRALOMA_SKIP_PYTHON-UNSET}"'
)
assert_contains "remote venv picked up" "py=$TMP/a4000-hpc/dev/.venv/bin/python skip=UNSET" "$out"

# 7. --no-sync skips rsync
rm -f "$RSYNC_LOG"
PATH="$FAKE_BIN:$PATH" FAKE_RSYNC_LOG="$RSYNC_LOG" FAKE_SSH_LOG="$SSH_LOG" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- true
if [ ! -e "$RSYNC_LOG" ]; then
    pass "--no-sync skips rsync"
else
    fail "--no-sync still invoked rsync"
fi

# 8. Exact non-zero remote exit code propagation
assert_status "propagates exit code 42" 42 \
    env PATH="$FAKE_BIN:$PATH" FAKE_RSYNC_LOG="$RSYNC_LOG" FAKE_SSH_LOG="$SSH_LOG" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- bash -c 'exit 42'

# 9. SSH 255 failure maps to 125
assert_status "ssh 255 maps to 125" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_RSYNC_LOG="$RSYNC_LOG" FAKE_SSH_LOG="$SSH_LOG" FAKE_SSH_FAIL=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- true

# 10. --check succeeds
out=$(
    PATH="$FAKE_BIN:$PATH" \
    FAKE_RSYNC_LOG="$RSYNC_LOG" \
    FAKE_SSH_LOG="$SSH_LOG" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    "$SCRIPT" --check
)
assert_contains "--check reports ready" "ready:" "$out"

printf 'Summary: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
