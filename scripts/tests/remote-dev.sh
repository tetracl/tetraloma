#!/usr/bin/env bash
# Stubbed unit tests for scripts/remote-dev.sh (ADR-0093).
# Uses fake ssh/rsync/cargo/rustup/flock binaries in a temporary directory; makes no network calls.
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

assert_status_and_stderr() {
    local name=$1 expected=$2 needle=$3
    shift 3
    local rc=0 err_file="$TMP/err.out" err_text
    "$@" >/dev/null 2>"$err_file" || rc=$?
    err_text=$(cat "$err_file")
    if [ "$rc" != "$expected" ]; then
        fail "$name (expected status $expected, got $rc; stderr: $err_text)"
        return
    fi
    case $err_text in
        *"$needle"*) pass "$name" ;;
        *) fail "$name (status $rc ok, but stderr missing '$needle': $err_text)" ;;
    esac
}

# Build fake executables in FAKE_BIN.
FAKE_BIN="$TMP/bin"
mkdir -p "$FAKE_BIN"

# Portable real flock implementation using Python fcntl.flock so overlap tests work on macOS and Linux.
cat >"$FAKE_BIN/flock" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
fd=$1
exec python3 -c 'import fcntl, sys; fcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX)' "$fd"
EOF
chmod +x "$FAKE_BIN/flock"

# Fake rsync: records args, supports --version, simulates tree copy (or logs overlap timestamp).
cat >"$FAKE_BIN/rsync" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "--version" ]; then
    echo "rsync  version 3.2.7  protocol version 31"
    exit 0
fi
if [ -n "${FAKE_RSYNC_LOG:-}" ]; then
    printf '%s\n' "$@" >"$FAKE_RSYNC_LOG"
fi
if [ -n "${FAKE_EVENT_LOG:-}" ]; then
    printf 'rsync-start:%s\n' "${FAKE_RUN_TAG:-run}" >>"$FAKE_EVENT_LOG"
fi
if [[ -n ${FAKE_STATE:-} ]]; then
    [[ $1 == --rsync-path=*' && exec rsync' ]] || exit 1
    guard=${1#--rsync-path=}
    eval "${guard% && exec rsync}" || exit 1
fi
[[ ${FAKE_RSYNC_FAIL:-0} != 1 ]] || exit 1
dest="${!#}"
remote_dir="${dest#*:}"
remote_dir="${remote_dir%/}"
mkdir -p "$remote_dir"
if [ -n "${FAKE_RSYNC_SLEEP:-}" ]; then
    sleep "$FAKE_RSYNC_SLEEP"
fi
if [ -n "${FAKE_EVENT_LOG:-}" ]; then
    printf 'rsync-end:%s\n' "${FAKE_RUN_TAG:-run}" >>"$FAKE_EVENT_LOG"
fi
EOF
chmod +x "$FAKE_BIN/rsync"

# Fake ssh: clears ALL forwarded AND ambient storage variables (including CI's XDG_DATA_HOME),
# tracks call count for stage-specific failure injection, and executes the remote command locally.
cat >"$FAKE_BIN/ssh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ -n "${FAKE_SSH_LOG:-}" ]; then
    printf '%s\n' "$@" >>"$FAKE_SSH_LOG"
fi
call_num=1
if [ -n "${FAKE_SSH_COUNT_FILE:-}" ]; then
    if [ -f "$FAKE_SSH_COUNT_FILE" ]; then
        call_num=$(($(cat "$FAKE_SSH_COUNT_FILE") + 1))
    fi
    printf '%d\n' "$call_num" >"$FAKE_SSH_COUNT_FILE"
fi
if [ "${FAKE_SSH_FAIL:-0}" = "1" ]; then
    exit 255
fi
if [ -n "${FAKE_SSH_FAIL_ON_CALL:-}" ] && [ "$call_num" = "$FAKE_SSH_FAIL_ON_CALL" ]; then
    exit 255
fi
# Strip -o <opt> pairs and <host> just as real ssh parses options before the remote command.
while [ $# -gt 0 ]; do
    case $1 in
        -o) shift 2 ;;
        -*) shift ;;
        *) shift; break ;;
    esac
done
if [[ ${FAKE_BLOCK_READER:-0} == 1 && "$*" == *rex-follow* ]]; then
    echo $$ >"$FAKE_STATE/reader.pid"
    exec sleep 30
fi
if [[ -n ${FAKE_STATE:-} && "$*" == *rex-follow* ]]; then
    echo $$ >"$FAKE_STATE/last-follow-ssh.pid"
fi
if [[ ${FAKE_REX_DROP:-0} == 2 && "$*" == *rex-follow* ]]; then
    echo "$6 $7" >>"$FAKE_STATE/offsets"
    case $(wc -l <"$FAKE_STATE/offsets" | tr -d ' ') in
        1) eval "$*" | awk '/^status / {printf "std"; exit} ++seen[$1] <= ($1=="stdout" ? 2 : 1) {print}'; exit 255 ;;
        2) echo malformed; exit 255 ;;
    esac
fi
if [[ ${FAKE_REX_DROP:-0} == reconnect-stdout && "$*" == *rex-follow* ]]; then
    echo "$6 $7" >>"$FAKE_STATE/closed-offsets"
    if [[ $(wc -l <"$FAKE_STATE/closed-offsets" | tr -d ' ') == 1 ]]; then
        eval "$*" | awk '$1 == "stdout" {print; printf "std"; exit}' || :
        exit 255
    fi
fi
if [[ ${FAKE_REX_DROP:-0} == invalid-stdout && "$*" == *rex-follow* ]]; then
    echo "$6 $7" >>"$FAKE_STATE/closed-offsets"
    if [[ $(wc -l <"$FAKE_STATE/closed-offsets" | tr -d ' ') == 1 ]]; then
        eval "$*" | awk '$1 == "stdout" {print; print "malformed"; exit}' || :
        exit 255
    fi
fi
if [[ ${FAKE_REX_DROP:-0} == both-stdout && "$*" == *rex-follow* ]]; then
    echo "$6 $7" >>"$FAKE_STATE/closed-offsets"
    case $(wc -l <"$FAKE_STATE/closed-offsets" | tr -d ' ') in
        1) eval "$*" | awk '$1 == "stdout" {print; printf "std"; exit}' || :; exit 255 ;;
        2) echo malformed; exit 255 ;;
    esac
fi
if [[ ${FAKE_REX_DROP:-0} == 1 && "$*" == *rex-follow* && ! -f "$FAKE_STATE/drop" ]]; then
    touch "$FAKE_STATE/drop"
    eval "$*" | head -c 10 || :
    exit 255
fi
if [[ ${FAKE_REX_OUTAGE:-0} == 1 && "$*" == *rex-follow* ]]; then exit 255; fi
# Clear forwarded & ambient storage variables so tests truly verify remote-dev.sh (Adv-F6/Adv-F9).
unset TETRALOMA_VECTOR_SIZE TETRALOMA_QUAD_TILE TETRALOMA_CPU_TEST_THREADS \
      TETRALOMA_SKIP_PYTHON TETRALOMA_PYTHON TETRALOMA_TEST_DEVICE \
      TETRALOMA_CPU_THREADS RUST_TEST_THREADS CARGO_BUILD_JOBS CARGO_TARGET_DIR \
      CUDA_PATH RUST_BACKTRACE RUST_LOG CARGO_TERM_COLOR \
      XDG_DATA_HOME XDG_CACHE_HOME XDG_CONFIG_HOME TMPDIR CARGO_HOME RUSTUP_HOME
if [ -n "${FAKE_REMOTE_HOME:-}" ]; then
    export HOME="$FAKE_REMOTE_HOME"
fi
if [ -n "${FAKE_REMOTE_PATH:-}" ]; then
    export PATH="$FAKE_REMOTE_PATH"
fi
if [ "${FAKE_LOCK_DROP_AFTER_OK:-0}" = "1" ] && [ "$call_num" = "1" ]; then
    # Run the lock script with /dev/null stdin so it prints TETRALOMA_LOCK_OK and exits immediately,
    # simulating an SSH lock disconnect right after lock acquisition (Adv-F7 / Fid-F8).
    eval "$*" </dev/null
    exit 255
fi
eval "$*"
EOF
chmod +x "$FAKE_BIN/ssh"

# Fake cargo + rustup for testing allowlisted `cargo` execution, per-arg preservation, exit codes, and --check.
cat >"$FAKE_BIN/cargo" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${FAKE_CARGO_FAIL:-0}" = "1" ]; then
    echo "error: toolchain not installed" >&2
    exit 1
fi
if [ "${1:-}" = "--version" ]; then
    echo "${FAKE_CARGO_VERSION:-cargo 1.99.1 (fake)}"
    exit 0
fi
if [ -n "${FAKE_EVENT_LOG:-}" ]; then
    printf 'cargo-start:%s\n' "${FAKE_RUN_TAG:-run}" >>"$FAKE_EVENT_LOG"
fi
if [[ -n ${FAKE_REX_DROP:-} ]]; then
    echo "begin" >&2
    if ( : >&9 ) 2>/dev/null; then echo inherited-lock >&2; fi
    if [[ $FAKE_REX_DROP == 2 ]]; then
        printf 'first-out\n%72000s\n' ''
        printf '%36000s\nlast-err\n' '' >&2
    fi
fi
if [ -n "${FAKE_CARGO_WAIT_FILE:-}" ]; then
    for ((i = 0; i < 600; i++)); do
        [ -e "$FAKE_CARGO_WAIT_FILE" ] && break
        sleep 0.05
    done
fi
if [ -n "${FAKE_CARGO_SLEEP:-}" ]; then
    sleep "$FAKE_CARGO_SLEEP"
fi
if [ -n "${FAKE_CARGO_DUMP_ENV:-}" ]; then
    printf 'pwd=%s\n' "$PWD"
    printf 'target=%s\n' "${CARGO_TARGET_DIR-UNSET}"
    printf 'jobs=%s\n' "${CARGO_BUILD_JOBS-UNSET}"
    printf 'dev=%s\n' "${TETRALOMA_TEST_DEVICE-UNSET}"
    printf 'vec=%s\n' "${TETRALOMA_VECTOR_SIZE-UNSET}"
    printf 'cputhr=%s\n' "${TETRALOMA_CPU_THREADS-UNSET}"
    printf 'testthr=%s\n' "${RUST_TEST_THREADS-UNSET}"
    printf 'cuda_path=%s\n' "${CUDA_PATH-UNSET}"
    printf 'skip_py=%s\n' "${TETRALOMA_SKIP_PYTHON-UNSET}"
    printf 'py=%s\n' "${TETRALOMA_PYTHON-UNSET}"
    printf 'mod=%s\n' "${FOO_MOD-UNSET}"
    printf 'xdg_cache=%s\n' "${XDG_CACHE_HOME-UNSET}"
    printf 'cubecl=%s\n' "$(tr '\n' ' ' < cubecl.toml)"
    printf 'argc=%d\n' "$#"
    i=1
    for a in "$@"; do
        printf 'arg[%d]=%s\n' "$i" "$a"
        i=$((i + 1))
    done
fi
if [ -n "${FAKE_EVENT_LOG:-}" ]; then
    printf 'cargo-end:%s\n' "${FAKE_RUN_TAG:-run}" >>"$FAKE_EVENT_LOG"
fi
exit "${FAKE_CARGO_EXIT:-0}"
EOF
chmod +x "$FAKE_BIN/cargo"

cat >"$FAKE_BIN/rustup" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "run" ]; then
    shift 2
    exec "$@"
fi
echo "rustup 1.29.0 (fake)"
EOF
chmod +x "$FAKE_BIN/rustup"

# Simulated remote workstation layout with network home + ~/local_disk symlink.
REMOTE_NET_HOME="$TMP/net-home"
REMOTE_NVME="$TMP/nvme-disk"
mkdir -p "$REMOTE_NET_HOME" "$REMOTE_NVME/hpc" "$REMOTE_NVME/home"
ln -s "$REMOTE_NVME" "$REMOTE_NET_HOME/local_disk"

ENV_A4000="$TMP/targets-a4000.env"
cat >"$ENV_A4000" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='export HOME=$REMOTE_NVME/home; export CARGO_HOME=$REMOTE_NVME/cargo; export RUSTUP_HOME=$REMOTE_NVME/rustup; export XDG_CACHE_HOME=$REMOTE_NVME/cache; export XDG_DATA_HOME=$REMOTE_NVME/share; export TMPDIR=$REMOTE_NVME/tmp; export CUDA_PATH=/fake/cuda; export FOO_MOD=from_a4000'
EOF

ENV_OVERRIDE="$TMP/targets-override.env"
cat >"$ENV_OVERRIDE" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='export FOO_MOD=from_a4000'
DEV_HOST=custom-dev
DEV_BASE=$REMOTE_NVME/custom-dev
DEV_MODULES='export HOME=$REMOTE_NVME/home; export FOO_MOD=from_dev'
DEV_BUILD_JOBS=12
DEV_CPU_THREADS=6
DEV_TEST_THREADS=2
DEV_NICE=0
EOF

# 1. Config fallback to A4000_* uses dot-prefixed `.dev` and prevents collisions (Adv-F2/Adv-F3/Fid-F2/Fid-F4)
out=$(TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo check)
assert_contains "fallback DEV_HOST" "host=test-a4000" "$out"
assert_contains "fallback DEV_BASE uses .dev" "base=$REMOTE_NVME/hpc/.dev" "$out"
assert_contains "fallback shared target under .dev" "target=$REMOTE_NVME/hpc/.dev/target" "$out"
assert_contains "default device cpu" "device=cpu" "$out"
assert_contains "default build jobs 16" "build_jobs=16" "$out"

ENV_COLLIDE="$TMP/targets-collide.env"
cat >"$ENV_COLLIDE" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NVME/hpc/dev
EOF
assert_status "reject non-dot DEV_BASE under A4000_BASE" 125 \
    env TETRALOMA_TARGETS_ENV="$ENV_COLLIDE" "$SCRIPT" --dry-run -- cargo check

ENV_EQUAL="$TMP/targets-equal.env"
cat >"$ENV_EQUAL" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NVME/hpc
EOF
assert_status "reject DEV_BASE equal to A4000_BASE" 125 \
    env TETRALOMA_TARGETS_ENV="$ENV_EQUAL" "$SCRIPT" --dry-run -- cargo check

ENV_SLASH="$TMP/targets-slash.env"
cat >"$ENV_SLASH" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NVME//hpc/main
EOF
assert_status "reject repeated slashes in DEV_BASE" 125 \
    env TETRALOMA_TARGETS_ENV="$ENV_SLASH" "$SCRIPT" --dry-run -- cargo check

# Symlink alias pointing into A4000_BASE/main caught on remote canonical check (Adv-F3 / Fid-F2)
ln -s "$REMOTE_NVME/hpc/main" "$REMOTE_NVME/alias-to-main"
mkdir -p "$REMOTE_NVME/hpc/main"
ENV_ALIAS="$TMP/targets-alias.env"
cat >"$ENV_ALIAS" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NVME/alias-to-main
A4000_MODULES='export HOME=$REMOTE_NVME/home'
EOF
assert_status_and_stderr "reject symlink alias into A4000_BASE branch tree" 125 "dot-prefixed namespace" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_ALIAS" "$SCRIPT" --check

# Escaping DEV_BASE/trees symlink caught before writes (Adv-F3 / Fid-F2)
mkdir -p "$REMOTE_NVME/escape-dev"
ln -s "$REMOTE_NET_HOME" "$REMOTE_NVME/escape-dev/trees"
ENV_ESCAPE="$TMP/targets-escape.env"
cat >"$ENV_ESCAPE" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NVME/escape-dev
A4000_MODULES='export HOME=$REMOTE_NVME/home'
EOF
assert_status_and_stderr "reject escaping DEV_BASE/trees symlink" 125 "lies outside DEV_BASE" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_ESCAPE" "$SCRIPT" --check

# 2. Explicit DEV_* overrides, job/thread caps, and grouped short options (Adv-F1/Adv-F5/Fid-F3/Fid-F4/Fid-F5)
out=$(TETRALOMA_TARGETS_ENV="$ENV_OVERRIDE" "$SCRIPT" --device native-cpu --dry-run -- cargo test -p tetraloma-device -j 12)
assert_contains "override DEV_HOST" "host=custom-dev" "$out"
assert_contains "override DEV_BASE" "base=$REMOTE_NVME/custom-dev" "$out"
assert_contains "override device native-cpu" "device=native-cpu" "$out"
assert_contains "override build_jobs 12" "build_jobs=12" "$out"
assert_contains "override cpu_threads 6" "cpu_threads=6" "$out"
assert_contains "override test_threads 2" "test_threads=2" "$out"
assert_contains "override nice 0" "nice=0" "$out"

ENV_TOO_MANY_JOBS="$TMP/targets-jobs.env"
cat >"$ENV_TOO_MANY_JOBS" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BUILD_JOBS=17
EOF
assert_status "reject DEV_BUILD_JOBS=17 (>16)" 125 \
    env TETRALOMA_TARGETS_ENV="$ENV_TOO_MANY_JOBS" "$SCRIPT" --dry-run -- cargo check
assert_status "reject cargo -j 17" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -j 17
assert_status "reject cargo -j=32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -j=32
assert_status "reject cargo -j32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -j32
assert_status "reject grouped cargo -qj32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -qj32
assert_status "reject cargo --jobs 20" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --jobs 20
assert_status "reject cargo --jobs=20" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --jobs=20
assert_status "reject cargo --config build.jobs=32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --config build.jobs=32
assert_status "reject cargo --config 'build . jobs=32'" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --config 'build . jobs=32'
assert_status "reject cargo --target-dir" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --target-dir /tmp/out
assert_status "reject libtest --test-threads=64" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -- --test-threads=64
assert_status "reject env CARGO_BUILD_JOBS=32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env CARGO_BUILD_JOBS=32 cargo test
assert_status "reject env CARGO_TARGET_DIR override" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env CARGO_TARGET_DIR=/tmp/out cargo test
assert_status "reject env CARGO_HOME override" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env CARGO_HOME=/tmp/cargo cargo check
assert_status "reject env TETRALOMA_CPU_THREADS=64" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env TETRALOMA_CPU_THREADS=64 cargo test
assert_status "reject env RUST_TEST_THREADS=64" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env RUST_TEST_THREADS=64 cargo test
assert_status "reject ambient TETRALOMA_CPU_TEST_THREADS=64" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" TETRALOMA_CPU_TEST_THREADS=64 "$SCRIPT" --dry-run -- cargo test
assert_status "allow cargo -qj16 and --test-threads=4 at ceiling" 0 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -qj16 -- --test-threads=4

# 3. Missing config exits 125
assert_status "missing targets.env exits 125" 125 \
    env TETRALOMA_TARGETS_ENV="$TMP/nonexistent.env" "$SCRIPT" --dry-run -- cargo check

# 4. Reject GPU, MPI, benchmark, fmt, run, grouped -qFcuda, and shell commands (Adv-F1/Adv-F6/Adv-F12/Fid-F4/Fid-F6)
assert_status "reject --device cubecl-cpu" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device cubecl-cpu --dry-run -- cargo test
assert_status "reject --device cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device cuda --dry-run -- cargo test
assert_status "reject --device metal" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device metal --dry-run -- cargo test
assert_status "reject --device vulkan" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --device vulkan --dry-run -- cargo test
assert_status "reject TETRALOMA_TEST_DEVICE=cuda env" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" TETRALOMA_TEST_DEVICE=cuda "$SCRIPT" --dry-run -- cargo test
assert_status "reject --all-features" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --all-features
assert_status "reject --features tetraloma-testing/cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --features tetraloma-testing/cuda
assert_status "reject --features mpi" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --features mpi
assert_status "reject space-separated GPU feature" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --features "testing tetraloma-testing-base/metal"
assert_status "reject -Fcuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -Fcuda
assert_status "reject -F=cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -F=cuda
assert_status "reject grouped -qFcuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -qFcuda
assert_status "reject cargo bench" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo bench
assert_status "reject cargo run (e.g. tetraloma-bench)" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo run --release -p tetraloma-bench --bin primitive_throughput
assert_status "reject cargo fmt (stays local on M6)" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo fmt --all -- --check
assert_status "reject -p tetraloma-bench" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -p tetraloma-bench
assert_status "reject -p tetraloma-mpi-tests" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -p tetraloma-mpi-tests
assert_status "reject git-dependent scripts/check-name.sh" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- scripts/check-name.sh
assert_status "reject inline TETRALOMA_TEST_DEVICE=cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env TETRALOMA_TEST_DEVICE=cuda cargo test
assert_status "reject shell-wrapped bash -c" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- bash -c 'cargo test --features cuda'
assert_status "reject sh command" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- sh -c 'true'
assert_status "reject env -S flag" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env -S 'cargo test'
assert_status "reject --check combined with command" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check -- cargo check

# 5. End-to-end stubbed sync + exec (verifying non-inherited env forwarding & exact per-arg preservation; Adv-F6/Adv-F13)
RSYNC_LOG="$TMP/rsync.log"
SSH_LOG="$TMP/ssh.log"
out=$(
    PATH="$FAKE_BIN:$PATH" \
    FAKE_RSYNC_LOG="$RSYNC_LOG" \
    FAKE_SSH_LOG="$SSH_LOG" \
    FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    FAKE_CARGO_DUMP_ENV=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    TETRALOMA_VECTOR_SIZE=widest \
    "$SCRIPT" --device native-cpu -- cargo test -p tetraloma-dims -- "hello world" "--nocapture"
)
assert_contains "remote target dir under .dev" "target=$REMOTE_NVME/hpc/.dev/target" "$out"
assert_contains "remote build jobs 16" "jobs=16" "$out"
assert_contains "remote device native-cpu" "dev=native-cpu" "$out"
assert_contains "forwarded TETRALOMA_VECTOR_SIZE (non-inherited)" "vec=widest" "$out"
assert_contains "remote cpu threads 8" "cputhr=8" "$out"
assert_contains "remote test threads 4" "testthr=4" "$out"
assert_contains "CUDA_PATH unset" "cuda_path=UNSET" "$out"
assert_contains "skip python set when no venv" "skip_py=1" "$out"
assert_contains "DEV_MODULES sourced" "mod=from_a4000" "$out"
assert_contains "cubecl.toml written" 'cubecl=[environment] path = "global" ' "$out"
assert_contains "exact arg count 6" "argc=6" "$out"
assert_contains "arg[5] preserves space" "arg[5]=hello world" "$out"
assert_contains "arg[6] preserved" "arg[6]=--nocapture" "$out"

rsync_args=$(cat "$RSYNC_LOG")
assert_contains "rsync uses content-aware -c" "-rlpDzc" "$rsync_args"
assert_contains "rsync uses --no-times" "--no-times" "$rsync_args"
assert_contains "rsync protects cubecl.toml" "P /cubecl.toml" "$rsync_args"
assert_contains "rsync excludes .git" "- /.git" "$rsync_args"
assert_contains "rsync excludes targets.env" "- /scripts/hpc/targets.env" "$rsync_args"
assert_contains "rsync respects .gitignore" ":- .gitignore" "$rsync_args"
assert_contains "rsync ssh enables ControlMaster" "ControlMaster=auto" "$rsync_args"

ssh_args=$(cat "$SSH_LOG")
assert_contains "ssh enables ControlMaster" "ControlMaster=auto" "$ssh_args"
assert_contains "ssh sets ConnectTimeout" "ConnectTimeout=15" "$ssh_args"
assert_contains "ssh clears forwardings" "ClearAllForwardings=yes" "$ssh_args"

# 6. Content-aware rsync test with real rsync (equal-size edit at identical timestamp; Adv-F4)
if command -v rsync >/dev/null 2>&1; then
    RSYNC_MAJOR=$(rsync --version 2>/dev/null | sed -n 's/.*version \([0-9][0-9]*\)\..*/\1/p' | head -n 1)
    if [ -n "$RSYNC_MAJOR" ] && [ "$RSYNC_MAJOR" -ge 3 ]; then
        SRC_DIR="$TMP/sync-src"
        DST_DIR="$TMP/sync-dst"
        mkdir -p "$SRC_DIR" "$DST_DIR"
        printf 'alpha' >"$SRC_DIR/f.txt"
        touch -t 202601010000.00 "$SRC_DIR/f.txt"
        rsync -rlpDzc --no-times --omit-dir-times --delete "$SRC_DIR/" "$DST_DIR/"
        assert_eq "real rsync initial copy" "alpha" "$(cat "$DST_DIR/f.txt")"
        printf 'bravo' >"$SRC_DIR/f.txt"
        touch -t 202601010000.00 "$SRC_DIR/f.txt"
        rsync -rlpDzc --no-times --omit-dir-times --delete "$SRC_DIR/" "$DST_DIR/"
        assert_eq "real rsync detects equal-size same-mtime edit" "bravo" "$(cat "$DST_DIR/f.txt")"
    fi
fi

# 7. Storage local_disk enforcement: missing/broken root, outside paths, relative paths (Adv-F2/Adv-F11/Fid-F1/Fid-F10)
HOME_NO_LOCAL="$TMP/home-no-local"
mkdir -p "$HOME_NO_LOCAL"
assert_status_and_stderr "reject missing ~/local_disk" 125 "local_disk is missing or broken" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$HOME_NO_LOCAL" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check

HOME_BROKEN_LOCAL="$TMP/home-broken-local"
mkdir -p "$HOME_BROKEN_LOCAL"
ln -s "$TMP/nonexistent-nvme" "$HOME_BROKEN_LOCAL/local_disk"
assert_status_and_stderr "reject dangling ~/local_disk symlink" 125 "local_disk is missing or broken" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$HOME_BROKEN_LOCAL" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check

ENV_BAD_DISK="$TMP/targets-bad-disk.env"
cat >"$ENV_BAD_DISK" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NET_HOME/bad-dev
DEV_MODULES='export HOME=$REMOTE_NVME/home'
EOF
assert_status_and_stderr "reject DEV_BASE outside ~/local_disk" 125 "lies outside ~/local_disk" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_BAD_DISK" "$SCRIPT" --check

ENV_BAD_CACHE="$TMP/targets-bad-cache.env"
cat >"$ENV_BAD_CACHE" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_MODULES='export HOME=$REMOTE_NVME/home; export CARGO_HOME=$REMOTE_NET_HOME/.cargo'
EOF
assert_status_and_stderr "reject CARGO_HOME outside ~/local_disk" 125 "CARGO_HOME" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_BAD_CACHE" "$SCRIPT" --check

ENV_REL_TMP="$TMP/targets-rel-tmp.env"
cat >"$ENV_REL_TMP" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_MODULES='export HOME=$REMOTE_NVME/home; export TMPDIR=scratch'
EOF
assert_status_and_stderr "reject nonexistent relative TMPDIR without hanging" 125 "must be an absolute path" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_REL_TMP" "$SCRIPT" --check

# 8. Python oracle validation: invalid file, directory, valid explicit file, and .venv (Adv-F9/Fid-F11)
ENV_BAD_PY="$TMP/targets-bad-py.env"
cat >"$ENV_BAD_PY" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='export HOME=$REMOTE_NVME/home'
DEV_PYTHON=$REMOTE_NVME/does-not-exist/python
EOF
assert_status_and_stderr "reject invalid explicit DEV_PYTHON (with Python diagnostic)" 125 "DEV_PYTHON" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_BAD_PY" "$SCRIPT" --no-sync -- cargo check

mkdir -p "$REMOTE_NVME/py-dir"
ENV_DIR_PY="$TMP/targets-dir-py.env"
cat >"$ENV_DIR_PY" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='export HOME=$REMOTE_NVME/home'
DEV_PYTHON=$REMOTE_NVME/py-dir
EOF
assert_status_and_stderr "reject directory-valued DEV_PYTHON" 125 "not an executable file" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_DIR_PY" "$SCRIPT" --no-sync -- cargo check

printf '#!/usr/bin/env bash\nexit 0\n' >"$REMOTE_NVME/explicit-python"
chmod +x "$REMOTE_NVME/explicit-python"
ENV_GOOD_PY="$TMP/targets-good-py.env"
cat >"$ENV_GOOD_PY" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='export HOME=$REMOTE_NVME/home'
DEV_PYTHON=$REMOTE_NVME/explicit-python
EOF
out=$(
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_DUMP_ENV=1 \
    TETRALOMA_TARGETS_ENV="$ENV_GOOD_PY" "$SCRIPT" --no-sync -- cargo check
)
assert_contains "valid explicit DEV_PYTHON sets TETRALOMA_PYTHON" "py=$REMOTE_NVME/explicit-python" "$out"
assert_contains "valid explicit DEV_PYTHON leaves SKIP_PYTHON unset" "skip_py=UNSET" "$out"

mkdir -p "$REMOTE_NVME/hpc/.dev/.venv/bin"
printf '#!/usr/bin/env bash\nexit 0\n' >"$REMOTE_NVME/hpc/.dev/.venv/bin/python"
chmod +x "$REMOTE_NVME/hpc/.dev/.venv/bin/python"
out=$(
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_DUMP_ENV=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo check
)
assert_contains "remote venv sets TETRALOMA_PYTHON" "py=$REMOTE_NVME/hpc/.dev/.venv/bin/python" "$out"
assert_contains "remote venv leaves SKIP_PYTHON unset" "skip_py=UNSET" "$out"

# 9. --no-sync skips rsync
rm -f "$RSYNC_LOG"
PATH="$FAKE_BIN:$PATH" FAKE_RSYNC_LOG="$RSYNC_LOG" FAKE_SSH_LOG="$SSH_LOG" \
    FAKE_REMOTE_HOME="$REMOTE_NET_HOME" TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    "$SCRIPT" --no-sync -- cargo check >/dev/null
if [ ! -e "$RSYNC_LOG" ]; then
    pass "--no-sync skips rsync"
else
    fail "--no-sync still invoked rsync"
fi

# 10. Exit codes: 42 -> 42, remote 255 -> 255, lock-stage SSH 255 -> 125, exec-stage SSH 255 -> 125 (Adv-F7/Fid-F6/Fid-F12)
assert_status "propagates exit code 42" 42 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_EXIT=42 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test
assert_status "propagates remote exit code 255 verbatim" 255 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_EXIT=255 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test
assert_status "maps lock-stage SSH transport 255 to 125" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_SSH_FAIL=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test

SSH_COUNT="$TMP/ssh-count"
rm -f "$SSH_COUNT"
assert_status_and_stderr "maps execution-stage SSH transport 255 to 125" 125 "cannot reach" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    FAKE_SSH_COUNT_FILE="$SSH_COUNT" FAKE_SSH_FAIL_ON_CALL=2 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test

# 11. --check: working cargo, failing cargo, mismatched standalone cargo (no rustup), missing flock (Adv-F10/Fid-F7)
out=$(
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check
)
assert_contains "--check reports ready with cargo version" "ready: base=$REMOTE_NVME/hpc/.dev cargo=cargo 1.99.1 (fake)" "$out"

assert_status "--check fails when pinned cargo fails" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_FAIL=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check

NO_RUSTUP_BIN="$TMP/no-rustup-bin"
mkdir -p "$NO_RUSTUP_BIN"
for tool in bash sh mkdir rm test cat tr sed grep base64 nice readlink pwd sleep; do
    tpath=$(command -v "$tool" || true)
    [ -n "$tpath" ] && ln -sf "$tpath" "$NO_RUSTUP_BIN/$tool"
done
ln -sf "$FAKE_BIN/cargo" "$NO_RUSTUP_BIN/cargo"
ln -sf "$FAKE_BIN/flock" "$NO_RUSTUP_BIN/flock"
assert_status_and_stderr "--check rejects mismatched standalone cargo without rustup" 125 "does not match pinned toolchain" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    FAKE_REMOTE_PATH="$NO_RUSTUP_BIN" FAKE_CARGO_VERSION="cargo 1.80.0 (old)" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check

NO_FLOCK_BIN="$TMP/no-flock-bin"
mkdir -p "$NO_FLOCK_BIN"
for tool in bash sh mkdir rm test cat tr sed grep base64 nice readlink pwd sleep; do
    tpath=$(command -v "$tool" || true)
    [ -n "$tpath" ] && ln -sf "$tpath" "$NO_FLOCK_BIN/$tool"
done
ln -sf "$FAKE_BIN/cargo" "$NO_FLOCK_BIN/cargo"
ln -sf "$FAKE_BIN/rustup" "$NO_FLOCK_BIN/rustup"
assert_status_and_stderr "fails when remote flock is missing (--check)" 125 "flock not found" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_REMOTE_PATH="$NO_FLOCK_BIN" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check
assert_status_and_stderr "fails when remote flock is missing (run)" 125 "flock not found" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_REMOTE_PATH="$NO_FLOCK_BIN" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo check

# 12. Noisy DEV_MODULES stdout banner does not break handshake or hang cleanup (Adv-F8 / Fid-F9)
ENV_NOISY="$TMP/targets-noisy.env"
cat >"$ENV_NOISY" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='echo "module banner on stdout"; export HOME=$REMOTE_NVME/home'
EOF
assert_status "noisy DEV_MODULES stdout does not break lock handshake" 0 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_NOISY" "$SCRIPT" --no-sync -- cargo check

# 13. Lock disconnect immediately after acquisition aborts with 125 (Adv-F7 / Fid-F8)
rm -f "$SSH_COUNT"
assert_status_and_stderr "aborts with 125 if lock session disconnects after LOCKED" 125 "remote lock lost" \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    FAKE_SSH_COUNT_FILE="$SSH_COUNT" FAKE_LOCK_DROP_AFTER_OK=1 FAKE_CARGO_SLEEP=0.3 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo check

# 14. Concurrent overlapping invocations serialize sync+exec under one mandatory flock (Adv-F1 / Fid-F1)
EVENT_LOG="$TMP/events.log"
: >"$EVENT_LOG"
(
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
        FAKE_EVENT_LOG="$EVENT_LOG" FAKE_RUN_TAG="A" FAKE_RSYNC_SLEEP=0.3 FAKE_CARGO_SLEEP=0.3 \
        TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" -- cargo check >/dev/null
) &
p1=$!
sleep 0.1
(
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
        FAKE_EVENT_LOG="$EVENT_LOG" FAKE_RUN_TAG="B" FAKE_RSYNC_SLEEP=0.1 FAKE_CARGO_SLEEP=0.1 \
        TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" -- cargo check >/dev/null
) &
p2=$!
wait "$p1" "$p2"
events=$(tr '\n' ' ' <"$EVENT_LOG")
case $events in
    "rsync-start:A rsync-end:A cargo-start:A cargo-end:A rsync-start:B rsync-end:B cargo-start:B cargo-end:B "* | \
    "rsync-start:B rsync-end:B cargo-start:B cargo-end:B rsync-start:A rsync-end:A cargo-start:A cargo-end:A "*)
        pass "concurrent runs serialize sync+exec without overlap"
        ;;
    *)
        fail "concurrent runs overlapped: $events"
        ;;
esac

# 15. Only explicitly configured hosts use Rex. Simulate a dropped SSH reader
# after it has dispatched the command, then check that it ran exactly once.
cp "$ROOT/scripts/hpc/tests/fake-bin/rex" "$FAKE_BIN/rex"
touch "$TMP/login" "$TMP/active"
for sock in login active; do
    actual=$(
        SSH_AUTH_SOCK="$TMP/active"
        if [[ $sock == login ]]; then unset SSH_AUTH_SOCK; fi
        # shellcheck source=/dev/null
        . "$ROOT/scripts/hpc/lib/rex.sh"
        # A sandbox may deny binding a UNIX socket. Stub only the file type.
        # shellcheck disable=SC2317,SC2329 # both called by rex_configure
        launchctl() { [[ $* == "getenv SSH_AUTH_SOCK" ]] && echo "$TMP/login"; }
        # shellcheck disable=SC2317,SC2329
        rex_has_socket() { [[ -f $1 ]]; }
        PATH="$FAKE_BIN:$PATH" TETRALOMA_REX_HOSTS="test" rex_configure test || exit 1
        echo "${SSH_AUTH_SOCK:-}")
    assert_eq "agent socket $sock" "$TMP/$sock" "$actual"
done
PATH="$FAKE_BIN:$PATH" FAKE_STATE="$TMP" FAKE_BLOCK_READER=1 \
    python3 "$ROOT/scripts/rex-follow.py" test "" ignored "$TMP/marker" &
follower=$!
for _ in {1..100}; do [[ -s $TMP/reader.pid ]] && break; sleep 0.05; done
kill "$follower"
wait "$follower" || :
if [[ ! -s $TMP/reader.pid ]] || kill -0 "$(<"$TMP/reader.pid")" 2>/dev/null; then
    fail "SSH missing or orphaned"
else
    pass "reader reaped SSH"
fi
assert_status "unavailable Rex fails check" 125 env PATH="$FAKE_BIN:$PATH" FAKE_STATE="$TMP" \
    FAKE_REMOTE_HOME="$REMOTE_NET_HOME" TETRALOMA_TARGETS_ENV="$ENV_A4000" TETRALOMA_REX_HOSTS=test-a4000 FAKE_REX_FAIL=1 "$SCRIPT" --check
rex_dev() {
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_STATE="$TMP" \
        FAKE_EVENT_LOG="$TMP/rex-events" FAKE_CARGO_DUMP_ENV=1 \
        TETRALOMA_REX_HOSTS="test-a4000 custom-dev" TETRALOMA_TARGETS_ENV="$1" \
        "$SCRIPT" -- cargo test -- "filter with spaces"
}
FAKE_CARGO_EXIT=255 FAKE_REX_DROP=1 rex_dev "$ENV_A4000" >"$TMP/result" 2>"$TMP/err.out" && rc=0 || rc=$?
assert_eq "Rex preserves command exit 255" 255 "$rc"
assert_contains "reports full IDs" "session:" "$(cat "$TMP/err.out")"
assert_contains "reader reconnected" "reconnect" "$(cat "$TMP/err.out")"
assert_eq "no lost or duplicated output" 1 "$(grep -c 'filter with spaces' "$TMP/result" || :)"
assert_eq "no command replay" 1 "$(grep -c cargo-start "$TMP/rex-events")"
FAKE_SHARED=1 assert_status "second configured target" 0 rex_dev "$ENV_OVERRIDE"
assert_eq "both sessions closed" 2 "$(grep -c '^closed ' "$TMP/rex.log" || :)"
assert_eq "dedicated session removed" 1 "$(grep -c ' kill$' "$TMP/rex.log")"
assert_eq "shared session retains other panes" 1 "$(grep -c ' block$' "$TMP/rex.log")"

# Disconnect while the compiler holds the lock and start a competing sync.
# Neither the temporary reader nor its replacement owns the lock.
: >"$TMP/rex-events"
rm -f "$TMP/drop"
FAKE_REX_DROP=1 FAKE_RUN_TAG=A FAKE_CARGO_SLEEP=1 rex_dev "$ENV_A4000" >"$TMP/a" 2>"$TMP/ea" &
first=$!
for _ in {1..150}; do
    grep -q 'cargo-start:A' "$TMP/rex-events" && break
    sleep 0.05
done
FAKE_RUN_TAG=B rex_dev "$ENV_A4000" >"$TMP/b" 2>"$TMP/eb"
wait "$first"
assert_eq "Rex lock covers transfer and execution during reconnect" \
    "rsync-start:A rsync-end:A cargo-start:A cargo-end:A rsync-start:B rsync-end:B cargo-start:B cargo-end:B " \
    "$(tr '\n' ' ' <"$TMP/rex-events")"
assert_contains "recovered output includes the final argument" "filter with spaces" "$(cat "$TMP/a")"
FAKE_RSYNC_FAIL=1 assert_status "failed sync cannot start the command" 125 rex_dev "$ENV_A4000"
assert_eq "no extra command after failed sync" 2 "$(grep -c cargo-start "$TMP/rex-events")"
assert_eq "no staged scripts after cleanup" "" "$(find "$REMOTE_NVME" -name 'rex.??????????' -print)"
FAKE_REX_DROP=2 rex_dev "$ENV_A4000" >"$TMP/data" 2>"$TMP/diag" && rc=0 || rc=$?
assert_eq "recovered on third connection" 0 "$rc"
assert_eq "nonzero offsets for both retries" 2 "$(grep -Ec '^[1-9][0-9]* [1-9][0-9]*$' "$TMP/offsets" || :)"
assert_eq "independent offsets" 2 "$(awk '$1 != $2 {n++} END {print n}' "$TMP/offsets")"
assert_eq "resumed stdout once" 1 "$(grep -c 'filter with spaces' "$TMP/data" || :)"
assert_eq "first stdout once" 1 "$(grep -c '^first-out$' "$TMP/data" || :)"
assert_eq "last stderr once" 1 "$(grep -c '^last-err$' "$TMP/diag" || :)"
assert_eq "resumed stderr once" 1 "$(grep -c '^begin$' "$TMP/diag" || :)"
assert_eq "worker alone owns lock" 0 "$(grep -c inherited-lock "$TMP/diag" || :)"
assert_eq "no cleanup chatter" 0 "$(grep -c '^closed ' "$TMP/data" || :)"
FAKE_REX_FAIL=1 assert_status "Rex failure does not silently change runners" 125 rex_dev "$ENV_A4000"
assert_eq "no execution after Rex failure" 3 "$(grep -c cargo-start "$TMP/rex-events")"
FAKE_CARGO_EXIT=42 rex_dev "$ENV_A4000" 2>"$TMP/closed" | true && rc=0 || rc=$?
assert_eq "closed local pipe preserves result" 42 "$rc"
assert_eq "closed local pipe does not reconnect" 0 "$(grep -c reconnecting "$TMP/closed" || :)"

# A longer outage loses the reader only. Keep the worker and its evidence
# for manual recovery, and never dispatch the command a second time.
: >"$TMP/rex-events"
rm -f "$TMP/drop"
FAKE_REX_OUTAGE=1 FAKE_REX_DROP=1 rex_dev "$ENV_A4000" >"$TMP/lost" 2>"$TMP/lost.err" && rc=0 || rc=$?
assert_eq "lost monitoring returns 125" 125 "$rc"
assert_contains "lost monitoring identifies retained session" "Retaining session:" "$(cat "$TMP/lost.err")"
assert_eq "exactly two reader retries" 2 "$(grep -c reconnecting "$TMP/lost.err")"
assert_eq "lost monitoring does not replay command" 1 "$(grep -c cargo-start "$TMP/rex-events")"
assert_eq "remote result remains available" 0 "$(find "$REMOTE_NVME" -name status -exec cat {} \;)"

# 16. Closed stderr in scripts/rex-follow.py must not abort reconnect or
# invalid-frame diagnostics, lose the completion marker, or replay work (#389).
run_closed_stderr_follow() {
    local label=$1 drop_mode=$2 stderr_mode=$3 stdout_mode=$4
    local wdir="$TMP/follow-$label" marker="$TMP/marker-$label" out_file="$TMP/out-$label"
    mkdir -p "$wdir"
    : >"$TMP/closed-offsets"
    touch "$wdir/ready"
    # Simulate a Rex worker that consumes "start" once and writes >32 KiB stdout
    # plus stderr and status 42 so the first drop lands at a nonzero offset.
    bash -c '
        echo $$ >"$1/pid"
        for _ in {1..200}; do [[ -e "$1/start" ]] && break; sleep 0.05; done
        [[ -e "$1/start" ]] || exit 0
        echo run >>"$1/runs"
        printf "first-chunk\n%40000s\nsecond-chunk\n" "" >"$1/stdout.tmp"
        mv "$1/stdout.tmp" "$1/stdout"
        printf "remote-stderr-line\n" >"$1/stderr.tmp"
        mv "$1/stderr.tmp" "$1/stderr"
        echo 42 >"$1/status.tmp"
        mv "$1/status.tmp" "$1/status"
    ' _ "$wdir" &
    local wpid=$!
    for _ in {1..100}; do [[ -s "$wdir/pid" ]] && break; sleep 0.02; done
    local rc=0
    PATH="$FAKE_BIN:$PATH" FAKE_STATE="$TMP" FAKE_REX_DROP="$drop_mode" \
        python3 - "$ROOT/scripts/rex-follow.py" "$wdir" "$marker" "$out_file" "$stderr_mode" "$stdout_mode" <<'PY' || rc=$?
import os, subprocess, sys
script, wdir, marker, out_file, stderr_mode, stdout_mode = sys.argv[1:]
close_fds_after = []
if stderr_mode == "broken-pipe":
    r_err, w_err = os.pipe()
    os.close(r_err)
    err_arg = w_err
    close_fds_after.append(w_err)
elif stderr_mode == "closed-fd":
    err_arg = None
else:
    raise ValueError(stderr_mode)
if stdout_mode == "broken-pipe":
    r_out, w_out = os.pipe()
    os.close(r_out)
    out_arg = w_out
    close_fds_after.append(w_out)
else:
    out_fh = open(out_file, "wb")
    out_arg = out_fh

def preexec():
    if stderr_mode == "closed-fd":
        os.close(2)

try:
    proc = subprocess.run(
        [sys.executable, script, "test-a4000", "", wdir, marker],
        stdout=out_arg,
        stderr=err_arg,
        preexec_fn=preexec if stderr_mode == "closed-fd" else None,
    )
finally:
    for fd in close_fds_after:
        os.close(fd)
    if stdout_mode != "broken-pipe":
        out_fh.close()
sys.exit(proc.returncode)
PY
    kill "$wpid" 2>/dev/null || :
    wait "$wpid" 2>/dev/null || :
    assert_eq "closed stderr ($label) preserves status 42" 42 "$rc"
    assert_eq "closed stderr ($label) writes completion marker" 42 "$(cat "$marker" 2>/dev/null || :)"
    assert_eq "closed stderr ($label) resumes at nonzero stdout offset" 1 \
        "$(awk 'NR >= 2 && $1 == 32768 && $2 == 0 {found=1} END {print found+0}' "$TMP/closed-offsets")"
    assert_eq "closed stderr ($label) does not replay worker" 1 \
        "$(if [[ -f "$wdir/runs" ]]; then wc -l <"$wdir/runs" | tr -d ' '; else echo 0; fi)"
    if [[ $stdout_mode != broken-pipe ]]; then
        if cmp -s "$wdir/stdout" "$out_file"; then
            pass "closed stderr ($label) preserves exact stdout without duplication"
        else
            fail "closed stderr ($label) stdout differed from worker output"
        fi
    fi
}

run_closed_stderr_follow "reconnect-pipe" "reconnect-stdout" "broken-pipe" "file"
run_closed_stderr_follow "invalid-pipe" "invalid-stdout" "broken-pipe" "file"
run_closed_stderr_follow "both-closed-fd" "both-stdout" "closed-fd" "file"
run_closed_stderr_follow "both-pipes-closed" "reconnect-stdout" "broken-pipe" "broken-pipe"

# 17. Outer CPU runner signals (SIGINT, SIGTERM, SIGHUP) during execution and
# worker disappearance before writing status (#389).
find "$REMOTE_NVME/hpc/.dev/.locks" -maxdepth 1 -name 'rex.??????????' -exec rm -rf {} +

dev_lock_held() {
    python3 - "$1" <<'PY'
import fcntl, sys
with open(sys.argv[1], "a+") as fh:
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(0)
    fcntl.flock(fh, fcntl.LOCK_UN)
    sys.exit(1)
PY
}

# Run the outer scripts/remote-dev.sh with default signal dispositions (so SIGINT
# is not ignored as in a non-interactive background subshell), wait until cargo
# starts inside the Rex worker, verify dev.lock is held, then either signal the
# outer runner (INT/TERM/HUP) or SIGKILL the remote worker (VANISH).
run_outer_rex_action() {
    local action=$1 shared=$2 exit_code=$3 gate=$4 err_file=$5 meta_file=$6
    rm -f "$gate" "$TMP/last-follow-ssh.pid"
    : >"$TMP/sig-events"
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_STATE="$TMP" \
        FAKE_EVENT_LOG="$TMP/sig-events" FAKE_RUN_TAG="$action" \
        FAKE_CARGO_WAIT_FILE="$gate" FAKE_CARGO_EXIT="$exit_code" FAKE_SHARED="$shared" \
        TETRALOMA_REX_HOSTS="test-a4000" TETRALOMA_TARGETS_ENV="$ENV_A4000" \
        python3 - "$SCRIPT" "$TMP/sig-events" "$REMOTE_NVME/hpc/.dev/.locks" "$action" "$err_file" "$meta_file" <<'PY'
import fcntl, glob, os, signal, subprocess, sys, time

script, event_log, locks_dir, action, err_file, meta_file = sys.argv[1:]
dev_lock = os.path.join(locks_dir, "dev.lock")

def lock_is_held():
    with open(dev_lock, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh, fcntl.LOCK_UN)
        return False

def restore_signals():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)

with open(err_file, "wb") as err_fh:
    proc = subprocess.Popen(
        [script, "--", "cargo", "test"],
        stdout=subprocess.DEVNULL,
        stderr=err_fh,
        preexec_fn=restore_signals,
    )
    deadline = time.monotonic() + 15.0
    started = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            with open(event_log) as fh:
                if f"cargo-start:{action}\n" in fh.read():
                    started = True
                    break
        except OSError:
            pass
        time.sleep(0.05)

    held_before = 1 if (started and lock_is_held()) else 0
    rex_dirs = sorted(glob.glob(os.path.join(locks_dir, "rex.??????????")))
    worker_dir = rex_dirs[-1] if rex_dirs else ""
    status_before = 1 if (worker_dir and os.path.exists(os.path.join(worker_dir, "status"))) else 0

    if started:
        if action == "INT":
            os.kill(proc.pid, signal.SIGINT)
        elif action == "TERM":
            os.kill(proc.pid, signal.SIGTERM)
        elif action == "HUP":
            os.kill(proc.pid, signal.SIGHUP)
        elif action == "VANISH":
            with open(os.path.join(worker_dir, "pid")) as pf:
                wpid = int(pf.read().strip())
            os.kill(wpid, signal.SIGKILL)
        else:
            raise ValueError(action)
    else:
        proc.kill()

    try:
        rc = proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait()

with open(meta_file, "w") as mf:
    mf.write(f"rc={rc}\nheld_before={held_before}\nstatus_before={status_before}\nworker_dir={worker_dir}\n")
PY
}

DEV_LOCK="$REMOTE_NVME/hpc/.dev/.locks/dev.lock"
rc=0
held_before=0
status_before=0
worker_dir=""

release_gate() {
    local gate=$1 tag=$2 i
    touch "$gate"
    for ((i = 0; i < 40; i++)); do
        grep -q "^cargo-end:$tag$" "$TMP/sig-events" && return 0
        sleep 0.05
    done
}

# 17a. SIGINT during execution: exits 130, closes dedicated session, cleans staging, releases lock, reaps SSH.
closed_before=$(grep -c '^closed ' "$TMP/rex.log" || :)
kill_before=$(grep -c ' kill$' "$TMP/rex.log" || :)
run_outer_rex_action INT 0 0 "$TMP/gate-int" "$TMP/sig-int.err" "$TMP/sig-int.meta"
# shellcheck source=/dev/null
. "$TMP/sig-int.meta"
assert_eq "SIGINT: lock held during execution" 1 "$held_before"
assert_eq "SIGINT: outer runner exits 130" 130 "$rc"
assert_eq "SIGINT: dedicated session closed" $((closed_before + 1)) "$(grep -c '^closed ' "$TMP/rex.log" || :)"
assert_eq "SIGINT: dedicated session used kill" $((kill_before + 1)) "$(grep -c ' kill$' "$TMP/rex.log" || :)"
assert_eq "SIGINT: staged dir cleaned up" "" "$(find "$REMOTE_NVME/hpc/.dev/.locks" -maxdepth 1 -name 'rex.??????????' -print)"
if dev_lock_held "$DEV_LOCK"; then
    fail "SIGINT: dev.lock still held after interrupt"
else
    pass "SIGINT: dev.lock released"
fi
if [[ ! -s "$TMP/last-follow-ssh.pid" ]] || kill -0 "$(<"$TMP/last-follow-ssh.pid")" 2>/dev/null; then
    fail "SIGINT: follow SSH child missing or orphaned"
else
    pass "SIGINT: follow SSH child reaped"
fi
release_gate "$TMP/gate-int" INT

# 17b. SIGTERM during execution (shared session): exits 143, closes only runner pane, cleans staging, releases lock.
closed_before=$(grep -c '^closed ' "$TMP/rex.log" || :)
block_before=$(grep -c ' block$' "$TMP/rex.log" || :)
run_outer_rex_action TERM 1 0 "$TMP/gate-term" "$TMP/sig-term.err" "$TMP/sig-term.meta"
# shellcheck source=/dev/null
. "$TMP/sig-term.meta"
assert_eq "SIGTERM: lock held during execution" 1 "$held_before"
assert_eq "SIGTERM: outer runner exits 143" 143 "$rc"
assert_eq "SIGTERM: shared session pane closed" $((closed_before + 1)) "$(grep -c '^closed ' "$TMP/rex.log" || :)"
assert_eq "SIGTERM: shared session kept other panes" $((block_before + 1)) "$(grep -c ' block$' "$TMP/rex.log" || :)"
assert_eq "SIGTERM: staged dir cleaned up" "" "$(find "$REMOTE_NVME/hpc/.dev/.locks" -maxdepth 1 -name 'rex.??????????' -print)"
if dev_lock_held "$DEV_LOCK"; then
    fail "SIGTERM: dev.lock still held after termination"
else
    pass "SIGTERM: dev.lock released"
fi
if [[ ! -s "$TMP/last-follow-ssh.pid" ]] || kill -0 "$(<"$TMP/last-follow-ssh.pid")" 2>/dev/null; then
    fail "SIGTERM: follow SSH child missing or orphaned"
else
    pass "SIGTERM: follow SSH child reaped"
fi
release_gate "$TMP/gate-term" TERM

# 17c. SIGHUP during execution: exits 129, retains session, staging dir and dev.lock until worker completes.
closed_before=$(grep -c '^closed ' "$TMP/rex.log" || :)
run_outer_rex_action HUP 0 7 "$TMP/gate-hup" "$TMP/sig-hup.err" "$TMP/sig-hup.meta"
# shellcheck source=/dev/null
. "$TMP/sig-hup.meta"
assert_eq "SIGHUP: lock held during execution" 1 "$held_before"
assert_eq "SIGHUP: outer runner exits 129" 129 "$rc"
assert_contains "SIGHUP: reports retained session" "Retaining session:" "$(cat "$TMP/sig-hup.err")"
assert_eq "SIGHUP: remote session not closed" "$closed_before" "$(grep -c '^closed ' "$TMP/rex.log" || :)"
assert_eq "SIGHUP: staged dir retained" "$worker_dir" "$(find "$REMOTE_NVME/hpc/.dev/.locks" -maxdepth 1 -name 'rex.??????????' -print)"
if dev_lock_held "$DEV_LOCK"; then
    pass "SIGHUP: dev.lock retained by live worker"
else
    fail "SIGHUP: dev.lock released prematurely while worker still running"
fi
if [[ ! -s "$TMP/last-follow-ssh.pid" ]] || kill -0 "$(<"$TMP/last-follow-ssh.pid")" 2>/dev/null; then
    fail "SIGHUP: follow SSH child missing or orphaned"
else
    pass "SIGHUP: follow SSH child reaped"
fi
touch "$TMP/gate-hup"
for ((i = 0; i < 100; i++)); do
    [[ -f "$worker_dir/status" ]] && break
    sleep 0.05
done
assert_eq "SIGHUP: detached worker writes final status 7" 7 "$(cat "$worker_dir/status" 2>/dev/null || :)"
assert_eq "SIGHUP: detached worker ran command once" 1 "$(grep -c '^cargo-start:HUP$' "$TMP/sig-events" || :)"
for ((i = 0; i < 100; i++)); do
    dev_lock_held "$DEV_LOCK" || break
    sleep 0.05
done
if dev_lock_held "$DEV_LOCK"; then
    fail "SIGHUP: dev.lock still held after detached worker completed"
else
    pass "SIGHUP: dev.lock released after detached worker completed"
fi
rm -rf "$worker_dir"

# 17d. Worker disappears (SIGKILL) before writing status: exits 125, reports loss, cleans up, releases lock.
closed_before=$(grep -c '^closed ' "$TMP/rex.log" || :)
run_outer_rex_action VANISH 0 0 "$TMP/gate-vanish" "$TMP/sig-vanish.err" "$TMP/sig-vanish.meta"
# shellcheck source=/dev/null
. "$TMP/sig-vanish.meta"
assert_eq "vanished worker: lock held before kill" 1 "$held_before"
assert_eq "vanished worker: no status file existed before kill" 0 "$status_before"
assert_eq "vanished worker: outer runner exits 125" 125 "$rc"
assert_contains "vanished worker: reports worker loss" "Rex worker disappeared without a result" "$(cat "$TMP/sig-vanish.err")"
assert_eq "vanished worker: dead session closed" $((closed_before + 1)) "$(grep -c '^closed ' "$TMP/rex.log" || :)"
assert_eq "vanished worker: staged dir cleaned up" "" "$(find "$REMOTE_NVME/hpc/.dev/.locks" -maxdepth 1 -name 'rex.??????????' -print)"
if dev_lock_held "$DEV_LOCK"; then
    fail "vanished worker: dev.lock still held after worker loss"
else
    pass "vanished worker: dev.lock released"
fi
release_gate "$TMP/gate-vanish" VANISH

# 18. Help output matches the runner's managed Rex mode and unchanged unlisted-host behavior (#388).
help_out=$(TETRALOMA_TARGETS_ENV="$TMP/nonexistent.env" "$SCRIPT" --help)
short_help_out=$(TETRALOMA_TARGETS_ENV="$TMP/nonexistent.env" "$SCRIPT" -h)
assert_eq "-h matches --help" "$help_out" "$short_help_out"
assert_contains "help documents TETRALOMA_REX_HOSTS" "TETRALOMA_REX_HOSTS" "$help_out"
assert_contains "help documents --check readiness without starting Rex session" "starts no Rex session" "$help_out"
assert_contains "help documents pre-dispatch sync failure" "Pre-dispatch" "$help_out"
assert_contains "help documents post-dispatch reconnection" "reconnects up to twice" "$help_out"
assert_contains "help documents status 125 recovery" "capture -s <session> -b <pane> --trim" "$help_out"
assert_contains "help documents explicit cancellation" "SIGINT" "$help_out"
assert_contains "help documents SIGHUP retention" "SIGHUP" "$help_out"
assert_contains "help distinguishes CUDA monitor pane from CPU worker" "scripts/hpc/remote-test.sh a4000" "$help_out"
assert_contains "help documents unlisted hosts unchanged" "absent from TETRALOMA_REX_HOSTS" "$help_out"

printf 'Summary: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
