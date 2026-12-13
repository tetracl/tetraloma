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

# Build fake executables in FAKE_BIN.
FAKE_BIN="$TMP/bin"
mkdir -p "$FAKE_BIN"

# Portable real flock implementation using Python fcntl.flock so overlap tests work on macOS and Linux.
cat >"$FAKE_BIN/flock" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${FAKE_NO_FLOCK:-0}" = "1" ]; then
    exit 127
fi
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

# Fake ssh: clears forwarded/ambient variables (so forwarding assertions cannot pass by inheritance),
# logs args, and executes the remote command locally against TMP.
cat >"$FAKE_BIN/ssh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ -n "${FAKE_SSH_LOG:-}" ]; then
    printf '%s\n' "$@" >>"$FAKE_SSH_LOG"
fi
if [ "${FAKE_SSH_FAIL:-0}" = "1" ]; then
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
# Clear forwarded variables so tests truly verify remote-dev.sh generated exports (Adv-F6).
unset TETRALOMA_VECTOR_SIZE TETRALOMA_QUAD_TILE TETRALOMA_CPU_TEST_THREADS \
      TETRALOMA_SKIP_PYTHON TETRALOMA_PYTHON TETRALOMA_TEST_DEVICE \
      TETRALOMA_CPU_THREADS RUST_TEST_THREADS CARGO_BUILD_JOBS CARGO_TARGET_DIR \
      CUDA_PATH RUST_BACKTRACE RUST_LOG CARGO_TERM_COLOR
if [ -n "${FAKE_REMOTE_HOME:-}" ]; then
    export HOME="$FAKE_REMOTE_HOME"
fi
if [ -n "${FAKE_REMOTE_PATH:-}" ]; then
    export PATH="$FAKE_REMOTE_PATH"
fi
eval "$*"
EOF
chmod +x "$FAKE_BIN/ssh"

# Fake cargo + rustup for testing allowlisted `cargo` execution, exit codes, and --check.
cat >"$FAKE_BIN/cargo" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${FAKE_CARGO_FAIL:-0}" = "1" ]; then
    echo "error: toolchain not installed" >&2
    exit 1
fi
if [ "${1:-}" = "--version" ]; then
    echo "cargo 1.99.1 (fake)"
    exit 0
fi
if [ -n "${FAKE_EVENT_LOG:-}" ]; then
    printf 'cargo-start:%s\n' "${FAKE_RUN_TAG:-run}" >>"$FAKE_EVENT_LOG"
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
    printf 'args=%s\n' "$*"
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

# 1. Config fallback to A4000_* uses dot-prefixed `.dev` (disjoint from remote-test.sh; Adv-F2/Fid-F4)
out=$(TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo check)
assert_contains "fallback DEV_HOST" "host=test-a4000" "$out"
assert_contains "fallback DEV_BASE uses .dev" "base=$REMOTE_NVME/hpc/.dev" "$out"
assert_contains "fallback shared target under .dev" "target=$REMOTE_NVME/hpc/.dev/target" "$out"
assert_contains "default device cpu" "device=cpu" "$out"
assert_contains "default build jobs 16" "build_jobs=16" "$out"

# Verify remote-test.sh collision rejection: non-dot child of A4000_BASE (like <A4000_BASE>/dev) is rejected.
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

# 2. Explicit DEV_* overrides & 16-job ceiling (Adv-F5 / Fid-F5)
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
assert_status "reject cargo --jobs 20" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --jobs 20
assert_status "reject cargo --jobs=20" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --jobs=20
assert_status "reject cargo --config build.jobs=32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --config build.jobs=32
assert_status "reject env CARGO_BUILD_JOBS=32" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env CARGO_BUILD_JOBS=32 cargo test
assert_status "allow cargo -j 16 at ceiling" 0 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -j 16

# 3. Missing config exits 125
assert_status "missing targets.env exits 125" 125 \
    env TETRALOMA_TARGETS_ENV="$TMP/nonexistent.env" "$SCRIPT" --dry-run -- cargo check

# 4. Reject GPU backends, GPU runtime features, --all-features, -F=cuda, and disallowed/shell commands (Adv-F3 / Fid-F2)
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
assert_status "reject space-separated GPU feature" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test --features "testing tetraloma-testing-base/metal"
assert_status "reject -Fcuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -Fcuda
assert_status "reject -F=cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- cargo test -F=cuda
assert_status "reject inline TETRALOMA_TEST_DEVICE=cuda" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env TETRALOMA_TEST_DEVICE=cuda cargo test
assert_status "reject shell-wrapped bash -c" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- bash -c 'cargo run --manifest-path tools/env-check/Cargo.toml --features cuda'
assert_status "reject sh command" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- sh -c 'true'
assert_status "reject env -S flag" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --dry-run -- env -S 'cargo test'
assert_status "reject --check combined with command" 2 \
    env TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check -- cargo check

# 5. End-to-end stubbed sync + exec (verifying env forwarding with fake ssh clearing ambient env; Adv-F6)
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
    "$SCRIPT" --device cubecl-cpu -- cargo test -p tetraloma-dims -- "hello world" "--nocapture"
)
assert_contains "remote target dir under .dev" "target=$REMOTE_NVME/hpc/.dev/target" "$out"
assert_contains "remote build jobs 16" "jobs=16" "$out"
assert_contains "remote device cubecl-cpu" "dev=cubecl-cpu" "$out"
assert_contains "forwarded TETRALOMA_VECTOR_SIZE (non-inherited)" "vec=widest" "$out"
assert_contains "remote cpu threads 8" "cputhr=8" "$out"
assert_contains "remote test threads 4" "testthr=4" "$out"
assert_contains "CUDA_PATH unset" "cuda_path=UNSET" "$out"
assert_contains "skip python set when no venv" "skip_py=1" "$out"
assert_contains "DEV_MODULES sourced" "mod=from_a4000" "$out"
assert_contains "cubecl.toml written" 'cubecl=[environment] path = "global" ' "$out"
assert_contains "args preserved" "args=test -p tetraloma-dims -- hello world --nocapture" "$out"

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
        # Equal-size edit with identical timestamp.
        printf 'bravo' >"$SRC_DIR/f.txt"
        touch -t 202601010000.00 "$SRC_DIR/f.txt"
        rsync -rlpDzc --no-times --omit-dir-times --delete "$SRC_DIR/" "$DST_DIR/"
        assert_eq "real rsync detects equal-size same-mtime edit" "bravo" "$(cat "$DST_DIR/f.txt")"
    fi
fi

# 7. Storage local_disk enforcement (Fid-F3)
ENV_BAD_DISK="$TMP/targets-bad-disk.env"
cat >"$ENV_BAD_DISK" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_BASE=$REMOTE_NET_HOME/bad-dev
DEV_MODULES='export HOME=$REMOTE_NVME/home'
EOF
assert_status "reject DEV_BASE outside ~/local_disk" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_BAD_DISK" "$SCRIPT" --check

ENV_BAD_CACHE="$TMP/targets-bad-cache.env"
cat >"$ENV_BAD_CACHE" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
DEV_MODULES='export HOME=$REMOTE_NVME/home; export CARGO_HOME=$REMOTE_NET_HOME/.cargo'
EOF
assert_status "reject CARGO_HOME outside ~/local_disk" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_BAD_CACHE" "$SCRIPT" --check

# 8. Explicit invalid DEV_PYTHON fails with 125 instead of silently skipping (Adv-F9)
ENV_BAD_PY="$TMP/targets-bad-py.env"
cat >"$ENV_BAD_PY" <<EOF
A4000_HOST=test-a4000
A4000_BASE=$REMOTE_NVME/hpc
A4000_MODULES='export HOME=$REMOTE_NVME/home'
DEV_PYTHON=$REMOTE_NVME/does-not-exist/python
EOF
assert_status "reject invalid explicit DEV_PYTHON" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_BAD_PY" "$SCRIPT" --no-sync -- cargo check

# 9. Remote .venv present -> exports TETRALOMA_PYTHON and leaves TETRALOMA_SKIP_PYTHON unset
mkdir -p "$REMOTE_NVME/hpc/.dev/.venv/bin"
printf '#!/usr/bin/env bash\nexit 0\n' >"$REMOTE_NVME/hpc/.dev/.venv/bin/python"
chmod +x "$REMOTE_NVME/hpc/.dev/.venv/bin/python"
out=$(
    PATH="$FAKE_BIN:$PATH" \
    FAKE_RSYNC_LOG="$RSYNC_LOG" \
    FAKE_SSH_LOG="$SSH_LOG" \
    FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    FAKE_CARGO_DUMP_ENV=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    "$SCRIPT" --no-sync -- cargo check
)
assert_contains "remote venv sets TETRALOMA_PYTHON" "py=$REMOTE_NVME/hpc/.dev/.venv/bin/python" "$out"
assert_contains "remote venv leaves SKIP_PYTHON unset" "skip_py=UNSET" "$out"

# 10. --no-sync skips rsync
rm -f "$RSYNC_LOG"
PATH="$FAKE_BIN:$PATH" FAKE_RSYNC_LOG="$RSYNC_LOG" FAKE_SSH_LOG="$SSH_LOG" \
    FAKE_REMOTE_HOME="$REMOTE_NET_HOME" TETRALOMA_TARGETS_ENV="$ENV_A4000" \
    "$SCRIPT" --no-sync -- cargo check >/dev/null
if [ ! -e "$RSYNC_LOG" ]; then
    pass "--no-sync skips rsync"
else
    fail "--no-sync still invoked rsync"
fi

# 11. Exact exit-code propagation: 42 -> 42, remote 255 -> 255, SSH failure 255 -> 125 (Adv-F7 / Fid-F6)
assert_status "propagates exit code 42" 42 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_EXIT=42 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test
assert_status "propagates remote exit code 255 verbatim" 255 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_EXIT=255 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test
assert_status "maps SSH transport 255 to 125" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_SSH_FAIL=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo test

# 12. --check passes on working cargo and fails on broken cargo or missing flock (Adv-F8 / Adv-F1)
out=$(
    PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check
)
assert_contains "--check reports ready with cargo version" "ready: base=$REMOTE_NVME/hpc/.dev cargo=cargo 1.99.1 (fake)" "$out"

assert_status "--check fails when pinned cargo fails" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_CARGO_FAIL=1 \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check

# Create a minimal bin dir without flock to verify mandatory flock check.
NO_FLOCK_BIN="$TMP/no-flock-bin"
mkdir -p "$NO_FLOCK_BIN"
for tool in bash sh mkdir rm test cat tr sed grep base64 nice readlink pwd; do
    tpath=$(command -v "$tool" || true)
    [ -n "$tpath" ] && ln -sf "$tpath" "$NO_FLOCK_BIN/$tool"
done
ln -sf "$FAKE_BIN/cargo" "$NO_FLOCK_BIN/cargo"
ln -sf "$FAKE_BIN/rustup" "$NO_FLOCK_BIN/rustup"
assert_status "fails when remote flock is missing (--check)" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_REMOTE_PATH="$NO_FLOCK_BIN" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --check
assert_status "fails when remote flock is missing (run)" 125 \
    env PATH="$FAKE_BIN:$PATH" FAKE_REMOTE_HOME="$REMOTE_NET_HOME" FAKE_REMOTE_PATH="$NO_FLOCK_BIN" \
    TETRALOMA_TARGETS_ENV="$ENV_A4000" "$SCRIPT" --no-sync -- cargo check

# 13. Concurrent overlapping invocations serialize sync+exec under one mandatory flock (Adv-F1 / Fid-F1)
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
# Either A completely finished (rsync+cargo) before B started rsync, or B completely finished before A.
case $events in
    "rsync-start:A rsync-end:A cargo-start:A cargo-end:A rsync-start:B rsync-end:B cargo-start:B cargo-end:B "* | \
    "rsync-start:B rsync-end:B cargo-start:B cargo-end:B rsync-start:A rsync-end:A cargo-start:A cargo-end:A "*)
        pass "concurrent runs serialize sync+exec without overlap"
        ;;
    *)
        fail "concurrent runs overlapped: $events"
        ;;
esac

printf 'Summary: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
