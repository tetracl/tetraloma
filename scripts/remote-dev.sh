#!/usr/bin/env bash
# Fast remote CPU build, clippy and test offload helper (ADR-0093).
#
# Syncs the working tree incrementally to a remote dev directory under ~/local_disk (defaulting
# to the configured a4000 workstation) and runs a CPU-only command synchronously over SSH,
# streaming output live and returning the command's exit status. GPU runs stay exclusively on
# scripts/hpc/remote-test.sh (CUDA) or the local Mac (Metal).
#
# Usage:
#   scripts/remote-dev.sh [--device cpu|native-cpu|cubecl-cpu] [--no-sync] [--dry-run] [--check] -- <command> [args...]
#
# Configuration:
#   Reads scripts/hpc/targets.env (or $TETRALOMA_TARGETS_ENV). Optional DEV_* keys override the
#   a4000 defaults:
#     DEV_HOST          SSH host alias (default: A4000_HOST)
#     DEV_BASE          remote base dir for dev trees/target (default: <A4000_BASE>/dev)
#     DEV_MODULES       shell setup lines before running command (default: A4000_MODULES)
#     DEV_PYTHON        optional remote Python oracle path (else <DEV_BASE>/.venv/bin/python or TETRALOMA_SKIP_PYTHON=1)
#     DEV_BUILD_JOBS    CARGO_BUILD_JOBS cap on shared node (default: 16)
#     DEV_CPU_THREADS   TETRALOMA_CPU_THREADS cap on shared node (default: 8)
#     DEV_TEST_THREADS  RUST_TEST_THREADS cap on shared node (default: 4)
#     DEV_NICE          nice increment on shared node (default: 10; 0 disables nice)
#
# Exit statuses:
#   2    usage error or disallowed GPU backend/feature
#   125  runner error (missing config, rsync/ssh failure, unreachable host)
#   *    remote command's exit status
set -u
set -o pipefail

DEV_PROG=remote-dev.sh
DEV_DIR=$(cd "$(dirname "$0")" && pwd)
DEV_ROOT=$(cd "$DEV_DIR/.." && pwd)
DEV_UID=$(id -u)
DEV_SSH_OPTS="-o BatchMode=yes -o ClearAllForwardings=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ControlMaster=auto -o ControlPersist=10m -o ControlPath=/tmp/tdev-${DEV_UID}-%C"

dev_msg() {
    printf '%s: %s\n' "$DEV_PROG" "$*" >&2
}

dev_die() {
    local status=$1
    shift
    dev_msg "$*"
    exit "$status"
}

usage() {
    cat <<'EOF'
usage: scripts/remote-dev.sh [--device cpu|native-cpu|cubecl-cpu] [--no-sync] [--dry-run] [--check] -- <command> [args...]

Incrementally syncs the working tree to the configured remote CPU dev host (default: a4000
under <A4000_BASE>/dev, isolated from remote-test.sh CUDA trees) and runs <command>
synchronously over SSH with a persistent shared CARGO_TARGET_DIR.

  --device <dev>  TETRALOMA_TEST_DEVICE for the command: cpu, native-cpu or cubecl-cpu
                  (default: ${TETRALOMA_TEST_DEVICE:-cpu}; GPU backends are rejected)
  --no-sync       skip incremental rsync before running the command
  --dry-run       validate config and print the sync/ssh plan without executing
  --check         verify config, SSH reachability and remote base directory, then exit
  -h, --help      show this help text

Settings: scripts/hpc/targets.env (or $TETRALOMA_TARGETS_ENV). See scripts/hpc/targets.example.env.
Exit status: remote command's exit status; 2 on usage/backend error; 125 on runner/SSH/sync error.
EOF
}

is_uint() {
    case $1 in
        '' | *[!0-9]*) return 1 ;;
    esac
    return 0
}

is_pos_int() {
    is_uint "$1" && [ $((10#$1)) -ge 1 ]
}

validate_device() {
    case $1 in
        cpu | native-cpu | cubecl-cpu) return 0 ;;
        cuda | metal | metal-native | vulkan | hip | rocm | wgpu)
            dev_die 2 "GPU backend '$1' is not allowed in $DEV_PROG; use scripts/hpc/remote-test.sh for CUDA or the local Mac for Metal"
            ;;
        *)
            dev_die 2 "unknown or disallowed --device '$1' (allowed: cpu, native-cpu, cubecl-cpu)"
            ;;
    esac
}

check_feature_list() {
    local list=$1 item
    local IFS=', 	'
    for item in $list; do
        [ -n "$item" ] || continue
        case $item in
            cuda | cuda-cpp | metal | metal-native | vulkan | hip | rocm | wgpu | \
            */cuda | */cuda-cpp | */metal | */metal-native | */vulkan | */hip | */rocm | */wgpu)
                dev_die 2 "GPU runtime feature '$item' is not allowed in $DEV_PROG; use scripts/hpc/remote-test.sh for CUDA or the local Mac for Metal"
                ;;
        esac
    done
}

validate_command() {
    local expect_features=0 arg val
    for arg in "$@"; do
        if [ "$expect_features" -eq 1 ]; then
            check_feature_list "$arg"
            expect_features=0
            continue
        fi
        case $arg in
            --features | -F)
                expect_features=1
                ;;
            --features=*)
                check_feature_list "${arg#--features=}"
                ;;
            -F*)
                check_feature_list "${arg#-F}"
                ;;
            TETRALOMA_TEST_DEVICE=*)
                val=${arg#TETRALOMA_TEST_DEVICE=}
                validate_device "$val"
                ;;
        esac
    done
}

load_config() {
    local cfg_file
    cfg_file=${TETRALOMA_TARGETS_ENV:-$DEV_ROOT/scripts/hpc/targets.env}
    if [ ! -f "$cfg_file" ]; then
        dev_die 125 "no settings file $cfg_file: copy scripts/hpc/targets.example.env to scripts/hpc/targets.env and configure A4000_* or DEV_*"
    fi
    # shellcheck source=/dev/null # personal git-ignored settings
    . "$cfg_file" || dev_die 125 "cannot read settings file $cfg_file"

    DEV_HOST=${DEV_HOST:-${A4000_HOST:-}}
    if [ -z "${DEV_BASE:-}" ] && [ -n "${A4000_BASE:-}" ]; then
        DEV_BASE="${A4000_BASE%/}/dev"
    fi
    DEV_BASE=${DEV_BASE:-}
    DEV_MODULES=${DEV_MODULES:-${A4000_MODULES:-}}
    DEV_PYTHON=${DEV_PYTHON:-}
    DEV_BUILD_JOBS=${DEV_BUILD_JOBS:-16}
    DEV_CPU_THREADS=${DEV_CPU_THREADS:-8}
    DEV_TEST_THREADS=${DEV_TEST_THREADS:-4}
    DEV_NICE=${DEV_NICE:-10}

    [ -n "$DEV_HOST" ] || dev_die 125 "$cfg_file sets neither DEV_HOST nor A4000_HOST"
    [ -n "$DEV_BASE" ] || dev_die 125 "$cfg_file sets neither DEV_BASE nor A4000_BASE"

    case $DEV_HOST in
        *[[:space:]]* | -*)
            dev_die 125 "DEV_HOST '$DEV_HOST' is not a valid SSH host alias"
            ;;
    esac
    case $DEV_BASE in
        *[[:space:]]* | *[\'\"\$\`\\]*)
            dev_die 125 "DEV_BASE '$DEV_BASE' must not contain spaces, quotes, \$, \` or \\"
            ;;
        / | /. | /.. | */./* | */../* | */. | */..)
            dev_die 125 "DEV_BASE '$DEV_BASE' is not a usable base directory"
            ;;
        /*) ;;
        *)
            dev_die 125 "DEV_BASE '$DEV_BASE' must be an absolute path"
            ;;
    esac
    printf '%s\n' "$DEV_BASE" | grep -Eqx '/[A-Za-z0-9._/+-]+' ||
        dev_die 125 "DEV_BASE '$DEV_BASE' contains unsupported path characters"
    DEV_BASE=${DEV_BASE%/}

    is_pos_int "$DEV_BUILD_JOBS" || dev_die 125 "DEV_BUILD_JOBS must be a positive integer, got '$DEV_BUILD_JOBS'"
    is_pos_int "$DEV_CPU_THREADS" || dev_die 125 "DEV_CPU_THREADS must be a positive integer, got '$DEV_CPU_THREADS'"
    is_pos_int "$DEV_TEST_THREADS" || dev_die 125 "DEV_TEST_THREADS must be a positive integer, got '$DEV_TEST_THREADS'"
    is_uint "$DEV_NICE" || dev_die 125 "DEV_NICE must be a non-negative integer, got '$DEV_NICE'"
}

resolve_tree_name() {
    local branch sha
    branch=$(git -C "$DEV_ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null) || {
        sha=$(git -C "$DEV_ROOT" rev-parse --short=12 HEAD 2>/dev/null) ||
            dev_die 125 "$DEV_ROOT is not a git working tree with a commit"
        branch="detached-$sha"
    }
    TREE_NAME=$(printf '%s' "$branch" | tr '/' '_' | tr -c 'A-Za-z0-9._-' '_')
    case $TREE_NAME in
        '' | .*)
            dev_die 125 "branch '$branch' gives no usable remote tree name"
            ;;
    esac
    REMOTE_TREE="$DEV_BASE/trees/$TREE_NAME"
}

check_rsync() {
    local major
    command -v rsync >/dev/null 2>&1 ||
        dev_die 125 "rsync not found; install rsync 3.x (brew install rsync)"
    major=$(rsync --version 2>/dev/null | sed -n 's/.*version \([0-9][0-9]*\)\..*/\1/p' | head -n 1)
    case $major in
        '' | 0 | 1 | 2)
            dev_die 125 "$(command -v rsync) is not rsync 3.x; install rsync 3.x and put it first on PATH"
            ;;
    esac
}

build_check_script() {
    printf 'set -euo pipefail\n'
    printf 'DEV_BASE=%q\n' "$DEV_BASE"
    printf 'REMOTE_TREE=%q\n' "$REMOTE_TREE"
    printf 'DEV_MODULES=%q\n' "$DEV_MODULES"
    cat <<'EOF'
if [ -n "$DEV_MODULES" ]; then
    eval "$DEV_MODULES"
fi
if [ -d "${HOME:-}/.cargo/bin" ]; then
    PATH="$HOME/.cargo/bin:$PATH"
    export PATH
fi
mkdir -p "$DEV_BASE/trees" "$DEV_BASE/target" "$DEV_BASE/.locks"
command -v cargo >/dev/null 2>&1 || { echo "remote-dev.sh: cargo not found on remote host" >&2; exit 125; }
cargo_ver="installed (rust-toolchain.toml)"
if [ -f "$REMOTE_TREE/rust-toolchain.toml" ]; then
    cargo_ver=$(cd "$REMOTE_TREE" && cargo --version 2>/dev/null || echo "$cargo_ver")
elif ver=$(cargo --version 2>/dev/null); then
    cargo_ver=$ver
fi
printf 'ready: base=%s cargo=%s\n' "$DEV_BASE" "$cargo_ver"
EOF
}

build_exec_script() {
    local arg var val
    printf 'set -u\n'
    printf 'REMOTE_TREE=%q\n' "$REMOTE_TREE"
    printf 'DEV_BASE=%q\n' "$DEV_BASE"
    printf 'TREE_NAME=%q\n' "$TREE_NAME"
    printf 'DEV_MODULES=%q\n' "$DEV_MODULES"
    printf 'DEV_PYTHON=%q\n' "$DEV_PYTHON"
    printf 'DEV_DEVICE=%q\n' "$OPT_DEVICE"
    printf 'DEV_BUILD_JOBS=%q\n' "$DEV_BUILD_JOBS"
    printf 'DEV_CPU_THREADS=%q\n' "$DEV_CPU_THREADS"
    printf 'DEV_TEST_THREADS=%q\n' "$DEV_TEST_THREADS"
    printf 'DEV_NICE=%q\n' "$DEV_NICE"

    # Forward selected local test-control environment variables when explicitly set.
    for var in TETRALOMA_VECTOR_SIZE TETRALOMA_QUAD_TILE TETRALOMA_CPU_TEST_THREADS \
        TETRALOMA_SKIP_PYTHON RUST_BACKTRACE RUST_LOG CARGO_TERM_COLOR; do
        val=${!var-}
        if [ -n "${!var+x}" ]; then
            printf 'export %s=%q\n' "$var" "$val"
        fi
    done

    printf 'DEV_CMD=()\n'
    for arg in "$@"; do
        printf 'DEV_CMD+=(%q)\n' "$arg"
    done

    cat <<'EOF'
if [ -n "$DEV_MODULES" ]; then
    if ! eval "$DEV_MODULES"; then
        echo "remote-dev.sh: DEV_MODULES failed on remote host" >&2
        exit 125
    fi
fi
if [ -d "${HOME:-}/.cargo/bin" ]; then
    PATH="$HOME/.cargo/bin:$PATH"
    export PATH
fi
unset CUDA_PATH
mkdir -p "$DEV_BASE/.locks" "$DEV_BASE/target" "$REMOTE_TREE" || exit 125

export CARGO_TARGET_DIR="$DEV_BASE/target"
export CARGO_BUILD_JOBS="$DEV_BUILD_JOBS"
export TETRALOMA_TEST_DEVICE="$DEV_DEVICE"
export TETRALOMA_CPU_THREADS="$DEV_CPU_THREADS"
export RUST_TEST_THREADS="$DEV_TEST_THREADS"

if [ -z "${TETRALOMA_SKIP_PYTHON+x}" ]; then
    if [ -n "$DEV_PYTHON" ] && [ -x "$DEV_PYTHON" ]; then
        export TETRALOMA_PYTHON="$DEV_PYTHON"
    elif [ -x "$DEV_BASE/.venv/bin/python" ]; then
        export TETRALOMA_PYTHON="$DEV_BASE/.venv/bin/python"
    else
        export TETRALOMA_SKIP_PYTHON=1
        echo "remote-dev.sh: no remote Python oracle venv; setting TETRALOMA_SKIP_PYTHON=1" >&2
    fi
fi

# Keep CubeCL's environment database under XDG_CACHE_HOME (below ~/local_disk on a4000).
if [ ! -f "$REMOTE_TREE/cubecl.toml" ]; then
    printf '[environment]\npath = "global"\n' >"$REMOTE_TREE/cubecl.toml" || exit 125
fi

exec 9>"$DEV_BASE/.locks/tree-$TREE_NAME.lock" || exit 125
if command -v flock >/dev/null 2>&1; then
    flock 9 || exit 125
fi

cd "$REMOTE_TREE" || exit 125
if [ "$DEV_NICE" -gt 0 ] && command -v nice >/dev/null 2>&1; then
    nice -n "$DEV_NICE" -- "${DEV_CMD[@]}" </dev/null
else
    "${DEV_CMD[@]}" </dev/null
fi
EOF
}

OPT_DEVICE=${TETRALOMA_TEST_DEVICE:-cpu}
OPT_NO_SYNC=0
OPT_DRY_RUN=0
OPT_CHECK=0

while [ $# -gt 0 ]; do
    case $1 in
        --)
            shift
            break
            ;;
        --device)
            [ $# -ge 2 ] || dev_die 2 "--device requires a value"
            OPT_DEVICE=$2
            shift 2
            ;;
        --device=*)
            OPT_DEVICE=${1#--device=}
            shift
            ;;
        --no-sync)
            OPT_NO_SYNC=1
            shift
            ;;
        --dry-run)
            OPT_DRY_RUN=1
            shift
            ;;
        --check)
            OPT_CHECK=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            dev_die 2 "unexpected argument '$1' (put the remote command after --)"
            ;;
    esac
done

validate_device "$OPT_DEVICE"
load_config
resolve_tree_name

if [ "$OPT_CHECK" -eq 1 ]; then
    [ $# -eq 0 ] || dev_die 2 "--check takes no command"
    check_script=$(build_check_script)
    if [ "$OPT_DRY_RUN" -eq 1 ]; then
        printf 'check: host=%s base=%s tree=%s\n' "$DEV_HOST" "$DEV_BASE" "$REMOTE_TREE"
        exit 0
    fi
    # shellcheck disable=SC2086 # DEV_SSH_OPTS is an option list
    ssh $DEV_SSH_OPTS "$DEV_HOST" bash -s <<<"$check_script"
    rc=$?
    if [ "$rc" -eq 255 ]; then
        dev_die 125 "cannot reach $DEV_HOST over ssh. Open the shared connection (ssh $DEV_HOST true) and try again."
    fi
    exit "$rc"
fi

[ $# -gt 0 ] || dev_die 2 "no command given after --"
validate_command "$@"

if [ "$OPT_DRY_RUN" -eq 1 ]; then
    printf 'host=%s\nbase=%s\ntree=%s\ntarget=%s\ndevice=%s\nno_sync=%s\nbuild_jobs=%s\ncpu_threads=%s\ntest_threads=%s\nnice=%s\n' \
        "$DEV_HOST" "$DEV_BASE" "$REMOTE_TREE" "$DEV_BASE/target" "$OPT_DEVICE" \
        "$OPT_NO_SYNC" "$DEV_BUILD_JOBS" "$DEV_CPU_THREADS" "$DEV_TEST_THREADS" "$DEV_NICE"
    printf 'cmd='
    printf '%q ' "$@"
    printf '\n'
    exit 0
fi

if [ "$OPT_NO_SYNC" -eq 0 ]; then
    check_rsync
    rsync -az --delete \
        --filter='P /cubecl.toml' --filter='- /cubecl.toml' \
        --filter='- /.git' \
        --filter='- /scripts/hpc/targets.env' \
        --filter=':- .gitignore' \
        -e "ssh $DEV_SSH_OPTS" \
        --rsync-path="mkdir -p $REMOTE_TREE && rsync" \
        "$DEV_ROOT/" "$DEV_HOST:$REMOTE_TREE/" ||
        dev_die 125 "rsync to $DEV_HOST:$REMOTE_TREE failed (check ssh $DEV_HOST true)"
fi

exec_script=$(build_exec_script "$@")
# shellcheck disable=SC2086 # DEV_SSH_OPTS is an option list
ssh $DEV_SSH_OPTS "$DEV_HOST" bash -s <<<"$exec_script"
rc=$?
if [ "$rc" -eq 255 ]; then
    dev_die 125 "cannot reach $DEV_HOST over ssh. Open the shared connection (ssh $DEV_HOST true) and try again."
fi
exit "$rc"
