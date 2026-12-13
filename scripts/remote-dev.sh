#!/usr/bin/env bash
# Fast remote CPU build, clippy and test offload helper (ADR-0093).
#
# Holds one mandatory remote flock across an incremental content-aware rsync and a synchronous
# SSH execution of an allowlisted CPU command under ~/local_disk (defaulting to the configured
# a4000 workstation under <A4000_BASE>/.dev, a dot-prefixed namespace that remote-test.sh rejects
# and skips). GPU runs stay exclusively on scripts/hpc/remote-test.sh (CUDA) or the local Mac
# (Metal).
#
# Usage:
#   scripts/remote-dev.sh --check [--dry-run]
#   scripts/remote-dev.sh [--device cpu|native-cpu|cubecl-cpu] [--no-sync] [--dry-run] -- <command> [args...]
#
# Configuration:
#   Reads scripts/hpc/targets.env (or $TETRALOMA_TARGETS_ENV). Optional DEV_* keys override the
#   a4000 defaults:
#     DEV_HOST          SSH host alias (default: A4000_HOST)
#     DEV_BASE          remote base dir for dev trees/target (default: <A4000_BASE>/.dev)
#     DEV_MODULES       shell setup lines before running command (default: A4000_MODULES)
#     DEV_PYTHON        optional remote Python oracle path (must be executable if set; when unset,
#                       uses <DEV_BASE>/.venv/bin/python if present, else sets TETRALOMA_SKIP_PYTHON=1)
#     DEV_BUILD_JOBS    CARGO_BUILD_JOBS cap on shared node (default: 16; max: 16 per ADR-0037)
#     DEV_CPU_THREADS   TETRALOMA_CPU_THREADS cap on shared node (default: 8)
#     DEV_TEST_THREADS  RUST_TEST_THREADS cap on shared node (default: 4)
#     DEV_NICE          nice increment on shared node (default: 10; 0 disables nice)
#
# Exit statuses:
#   2    usage error, disallowed command, GPU backend/feature, or job-limit override
#   125  runner error (missing/invalid config, storage/flock check, rsync/ssh failure)
#   *    remote command's exact exit status (including 255)
set -u
set -o pipefail

DEV_PROG=remote-dev.sh
DEV_DIR=$(cd "$(dirname "$0")" && pwd)
DEV_ROOT=$(cd "$DEV_DIR/.." && pwd)
DEV_UID=$(id -u)
DEV_SSH_OPTS="-o BatchMode=yes -o ClearAllForwardings=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ControlMaster=auto -o ControlPersist=10m -o ControlPath=/tmp/tdev-${DEV_UID}-%C"
DEV_MAX_BUILD_JOBS=16

LOCK_TMP=""
LOCK_PID=""
LOCK_HELD=0

dev_msg() {
    printf '%s: %s\n' "$DEV_PROG" "$*" >&2
}

dev_die() {
    local status=$1
    shift
    dev_msg "$*"
    exit "$status"
}

# shellcheck disable=SC2329 # invoked indirectly via EXIT/INT/TERM traps
release_lock() {
    if [ "$LOCK_HELD" -eq 1 ]; then
        LOCK_HELD=0
        printf 'UNLOCK\n' >&3 2>/dev/null || true
    fi
    exec 3>&- 2>/dev/null || true
    exec 4<&- 2>/dev/null || true
    if [ -n "$LOCK_PID" ]; then
        wait "$LOCK_PID" 2>/dev/null || true
        LOCK_PID=""
    fi
    if [ -n "$LOCK_TMP" ]; then
        rm -rf "$LOCK_TMP" 2>/dev/null || true
        LOCK_TMP=""
    fi
}

trap release_lock EXIT
trap 'release_lock; exit 130' INT
trap 'release_lock; exit 143' TERM

usage() {
    cat <<'EOF'
usage:
  scripts/remote-dev.sh --check [--dry-run]
  scripts/remote-dev.sh [--device cpu|native-cpu|cubecl-cpu] [--no-sync] [--dry-run] -- <command> [args...]

Holds a mandatory remote flock across a content-aware incremental rsync and synchronous SSH
execution on the configured remote CPU dev host (default: a4000 under <A4000_BASE>/.dev,
isolated from remote-test.sh CUDA trees) with a persistent shared CARGO_TARGET_DIR.

  --device <dev>  TETRALOMA_TEST_DEVICE for the command: cpu, native-cpu or cubecl-cpu
                  (default: ${TETRALOMA_TEST_DEVICE:-cpu}; GPU backends are rejected)
  --no-sync       skip incremental rsync before running the command
  --dry-run       validate config and print the sync/ssh plan without executing
  --check         verify config, SSH reachability, local_disk storage, flock and pinned cargo
  -h, --help      show this help text

Allowed commands (optionally preceded by `env VAR=VAL...`):
  cargo, scripts/test-cpu.sh, scripts/check-workspace-deps.sh,
  scripts/check-foundation-names.sh, scripts/check-name.sh,
  scripts/check-ci-shards.sh, scripts/ci-tetraloma-shard.sh,
  scripts/tests/remote-dev.sh

Settings: scripts/hpc/targets.env (or $TETRALOMA_TARGETS_ENV). See scripts/hpc/targets.example.env.
Exit status: remote command's exact exit status; 2 on usage/policy error; 125 on runner error.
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

validate_jobs_value() {
    local src=$1 val=$2
    is_pos_int "$val" || dev_die 2 "$src requires a positive integer job count, got '$val'"
    if [ $((10#$val)) -gt "$DEV_BUILD_JOBS" ]; then
        dev_die 2 "$src ($val) exceeds the shared-workstation build job limit ($DEV_BUILD_JOBS; max $DEV_MAX_BUILD_JOBS per ADR-0037)"
    fi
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

is_allowed_command() {
    case $1 in
        cargo | \
        scripts/test-cpu.sh | ./scripts/test-cpu.sh | \
        scripts/check-workspace-deps.sh | ./scripts/check-workspace-deps.sh | \
        scripts/check-foundation-names.sh | ./scripts/check-foundation-names.sh | \
        scripts/check-name.sh | ./scripts/check-name.sh | \
        scripts/check-ci-shards.sh | ./scripts/check-ci-shards.sh | \
        scripts/ci-tetraloma-shard.sh | ./scripts/ci-tetraloma-shard.sh | \
        scripts/tests/remote-dev.sh | ./scripts/tests/remote-dev.sh)
            return 0
            ;;
    esac
    return 1
}

validate_env_assignment() {
    local assign=$1 name val
    name=${assign%%=*}
    val=${assign#*=}
    case $name in
        TETRALOMA_TEST_DEVICE)
            validate_device "$val"
            ;;
        CARGO_BUILD_JOBS)
            validate_jobs_value "CARGO_BUILD_JOBS" "$val"
            ;;
        CUDA_PATH)
            dev_die 2 "setting CUDA_PATH is not allowed in $DEV_PROG"
            ;;
    esac
}

validate_command() {
    local expect_features=0 expect_jobs=0 expect_config=0 after_sep=0 arg val cmd_bin=""

    # Optional leading `env VAR=VAL...` prefix (no env flags that could smuggle shells/args).
    if [ "${1:-}" = "env" ]; then
        shift
        while [ $# -gt 0 ]; do
            case $1 in
                -*)
                    dev_die 2 "env flag '$1' is not allowed in $DEV_PROG; pass only VAR=VAL assignments before an allowed command"
                    ;;
                *=*)
                    validate_env_assignment "$1"
                    shift
                    ;;
                *)
                    break
                    ;;
            esac
        done
    fi

    [ $# -gt 0 ] || dev_die 2 "no command given after env assignments"
    cmd_bin=$1
    if ! is_allowed_command "$cmd_bin"; then
        dev_die 2 "command '$cmd_bin' is not allowed in $DEV_PROG (use cargo or an allowlisted CPU script; GPU/HPC runs use scripts/hpc/remote-test.sh)"
    fi
    shift

    for arg in "$@"; do
        if [ "$expect_features" -eq 1 ]; then
            check_feature_list "$arg"
            expect_features=0
            continue
        fi
        if [ "$expect_jobs" -eq 1 ]; then
            validate_jobs_value "--jobs" "$arg"
            expect_jobs=0
            continue
        fi
        if [ "$expect_config" -eq 1 ]; then
            case $arg in
                *build.jobs*)
                    dev_die 2 "overriding build.jobs via --config is not allowed in $DEV_PROG (max $DEV_BUILD_JOBS per ADR-0037)"
                    ;;
            esac
            expect_config=0
            continue
        fi
        if [ "$after_sep" -eq 1 ]; then
            continue
        fi
        case $arg in
            --)
                after_sep=1
                ;;
            --all-features)
                dev_die 2 "--all-features is not allowed in $DEV_PROG (enables GPU runtime features); pass explicit CPU features"
                ;;
            --features | -F)
                expect_features=1
                ;;
            --features=*)
                check_feature_list "${arg#--features=}"
                ;;
            -F=*)
                check_feature_list "${arg#-F=}"
                ;;
            -F*)
                check_feature_list "${arg#-F}"
                ;;
            --jobs | -j)
                expect_jobs=1
                ;;
            --jobs=*)
                validate_jobs_value "--jobs" "${arg#--jobs=}"
                ;;
            -j=*)
                validate_jobs_value "-j" "${arg#-j=}"
                ;;
            -j*)
                validate_jobs_value "-j" "${arg#-j}"
                ;;
            --config)
                expect_config=1
                ;;
            --config=*)
                case ${arg#--config=} in
                    *build.jobs*)
                        dev_die 2 "overriding build.jobs via --config is not allowed in $DEV_PROG (max $DEV_BUILD_JOBS per ADR-0037)"
                        ;;
                esac
                ;;
        esac
    done

    [ "$expect_features" -eq 0 ] || dev_die 2 "--features/-F requires a value"
    [ "$expect_jobs" -eq 0 ] || dev_die 2 "--jobs/-j requires a value"
    [ "$expect_config" -eq 0 ] || dev_die 2 "--config requires a value"
}

load_config() {
    local cfg_file a4000_clean rel
    cfg_file=${TETRALOMA_TARGETS_ENV:-$DEV_ROOT/scripts/hpc/targets.env}
    if [ ! -f "$cfg_file" ]; then
        dev_die 125 "no settings file $cfg_file: copy scripts/hpc/targets.example.env to scripts/hpc/targets.env and configure A4000_* or DEV_*"
    fi
    # shellcheck source=/dev/null # personal git-ignored settings
    . "$cfg_file" || dev_die 125 "cannot read settings file $cfg_file"

    DEV_HOST=${DEV_HOST:-${A4000_HOST:-}}
    if [ -z "${DEV_BASE:-}" ] && [ -n "${A4000_BASE:-}" ]; then
        # Dot-prefixed `.dev` cannot collide with scripts/hpc/remote-test.sh branch trees
        # (sync.sh rejects branch tree names starting with `.` and skips dotfiles in pruning).
        DEV_BASE="${A4000_BASE%/}/.dev"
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

    # Prevent collision with scripts/hpc/remote-test.sh trees under A4000_BASE.
    if [ -n "${A4000_BASE:-}" ]; then
        a4000_clean=${A4000_BASE%/}
        if [ "$DEV_BASE" = "$a4000_clean" ]; then
            dev_die 125 "DEV_BASE ('$DEV_BASE') must not equal A4000_BASE; use a disjoint directory such as $a4000_clean/.dev"
        fi
        case $DEV_BASE in
            "$a4000_clean"/*)
                rel=${DEV_BASE#"$a4000_clean"/}
                case $rel in
                    .* ) ;;
                    *)
                        dev_die 125 "DEV_BASE ('$DEV_BASE') under A4000_BASE must use a dot-prefixed namespace (e.g. $a4000_clean/.dev) so it cannot collide with remote-test.sh branch trees"
                        ;;
                esac
                ;;
        esac
    fi

    is_pos_int "$DEV_BUILD_JOBS" || dev_die 125 "DEV_BUILD_JOBS must be a positive integer, got '$DEV_BUILD_JOBS'"
    if [ $((10#$DEV_BUILD_JOBS)) -gt "$DEV_MAX_BUILD_JOBS" ]; then
        dev_die 125 "DEV_BUILD_JOBS ($DEV_BUILD_JOBS) exceeds the shared-workstation ceiling of $DEV_MAX_BUILD_JOBS (ADR-0037)"
    fi
    is_pos_int "$DEV_CPU_THREADS" || dev_die 125 "DEV_CPU_THREADS must be a positive integer, got '$DEV_CPU_THREADS'"
    is_pos_int "$DEV_TEST_THREADS" || dev_die 125 "DEV_TEST_THREADS must be a positive integer, got '$DEV_TEST_THREADS'"
    is_uint "$DEV_NICE" || dev_die 125 "DEV_NICE must be a non-negative integer, got '$DEV_NICE'"
}

read_pinned_toolchain() {
    PINNED_TOOLCHAIN=""
    if [ -f "$DEV_ROOT/rust-toolchain.toml" ]; then
        PINNED_TOOLCHAIN=$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' \
            "$DEV_ROOT/rust-toolchain.toml" | head -n 1)
    fi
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

# Shared remote preamble: evaluates DEV_MODULES, enforces ~/local_disk residency (ADR-0037)
# before writing anything, and relocates XDG/TMPDIR caches under DEV_BASE if unset.
emit_remote_env_preamble() {
    printf 'DEV_BASE=%q\n' "$DEV_BASE"
    printf 'REMOTE_TREE=%q\n' "$REMOTE_TREE"
    printf 'DEV_MODULES=%q\n' "$DEV_MODULES"
    cat <<'EOF'
ORIG_HOME=${HOME:-}
LOCAL_DISK_ROOT=""
if [ -n "$ORIG_HOME" ] && [ -d "$ORIG_HOME/local_disk" ]; then
    LOCAL_DISK_ROOT=$(cd "$ORIG_HOME/local_disk" && pwd -P) || {
        echo "remote-dev.sh: cannot resolve ~/local_disk on remote host" >&2
        exit 125
    }
fi

canon_path() {
    local p=$1 tail="" base dir
    while [ ! -d "$p" ] && [ "$p" != "/" ] && [ "$p" != "." ]; do
        base=${p##*/}
        tail="/$base$tail"
        dir=${p%/*}
        [ -n "$dir" ] || dir="/"
        p=$dir
    done
    if [ -d "$p" ]; then
        p=$(cd "$p" && pwd -P) || return 1
    fi
    if [ "$p" = "/" ]; then
        printf '%s\n' "${tail:-/}"
    else
        printf '%s%s\n' "$p" "$tail"
    fi
}

require_under_local_disk() {
    local label=$1 path=$2 resolved
    [ -n "$LOCAL_DISK_ROOT" ] || return 0
    resolved=$(canon_path "$path") || {
        echo "remote-dev.sh: cannot resolve $label ($path) on remote host" >&2
        exit 125
    }
    case $resolved in
        "$LOCAL_DISK_ROOT" | "$LOCAL_DISK_ROOT"/*) return 0 ;;
        *)
            echo "remote-dev.sh: $label ($resolved) lies outside ~/local_disk ($LOCAL_DISK_ROOT); refusing to write outside local_disk (ADR-0037)" >&2
            exit 125
            ;;
    esac
}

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

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DEV_BASE/cache}"
export XDG_DATA_HOME="${XDG_DATA_HOME:-$DEV_BASE/share}"
export TMPDIR="${TMPDIR:-$DEV_BASE/tmp}"

require_under_local_disk "DEV_BASE" "$DEV_BASE"
require_under_local_disk "HOME" "${HOME:-$ORIG_HOME}"
require_under_local_disk "CARGO_HOME" "${CARGO_HOME:-${HOME:-$ORIG_HOME}/.cargo}"
require_under_local_disk "RUSTUP_HOME" "${RUSTUP_HOME:-${HOME:-$ORIG_HOME}/.rustup}"
require_under_local_disk "XDG_CACHE_HOME" "$XDG_CACHE_HOME"
require_under_local_disk "XDG_DATA_HOME" "$XDG_DATA_HOME"
require_under_local_disk "TMPDIR" "$TMPDIR"
EOF
}

build_check_script() {
    printf 'set -u\n'
    printf 'PINNED_TOOLCHAIN=%q\n' "$PINNED_TOOLCHAIN"
    emit_remote_env_preamble
    cat <<'EOF'
command -v flock >/dev/null 2>&1 || {
    echo "remote-dev.sh: flock not found on remote host (required for safe synchronization)" >&2
    exit 125
}
command -v cargo >/dev/null 2>&1 || {
    echo "remote-dev.sh: cargo not found on remote host" >&2
    exit 125
}
mkdir -p "$DEV_BASE/trees" "$DEV_BASE/target" "$DEV_BASE/.locks" \
    "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$TMPDIR" || exit 125

if [ -n "$PINNED_TOOLCHAIN" ] && command -v rustup >/dev/null 2>&1; then
    if ! cargo_ver=$(rustup run "$PINNED_TOOLCHAIN" cargo --version 2>&1); then
        echo "remote-dev.sh: pinned toolchain '$PINNED_TOOLCHAIN' unusable on remote host: $cargo_ver" >&2
        exit 125
    fi
elif [ -f "$REMOTE_TREE/rust-toolchain.toml" ]; then
    if ! cargo_ver=$(cd "$REMOTE_TREE" && cargo --version 2>&1); then
        echo "remote-dev.sh: cargo --version failed in $REMOTE_TREE: $cargo_ver" >&2
        exit 125
    fi
else
    if ! cargo_ver=$(cargo --version 2>&1); then
        echo "remote-dev.sh: cargo --version failed on remote host: $cargo_ver" >&2
        exit 125
    fi
fi

printf 'ready: base=%s cargo=%s\n' "$DEV_BASE" "$cargo_ver"
EOF
}

build_lock_script() {
    printf 'set -u\n'
    emit_remote_env_preamble
    cat <<'EOF'
command -v flock >/dev/null 2>&1 || {
    echo "remote-dev.sh: flock not found on remote host (required for safe synchronization)" >&2
    exit 125
}
mkdir -p "$DEV_BASE/.locks" "$DEV_BASE/target" "$REMOTE_TREE" \
    "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$TMPDIR" || exit 125
exec 9>"$DEV_BASE/.locks/dev.lock" || exit 125
flock 9 || exit 125
printf 'LOCKED\n'
IFS= read -r _ || true
EOF
}

acquire_remote_lock() {
    local lock_script b64 remote_cmd status_line rc
    lock_script=$(build_lock_script)
    b64=$(printf '%s' "$lock_script" | base64 | tr -d '\n')
    remote_cmd="bash -c 'if printf QQ== | base64 -d >/dev/null 2>&1; then d=-d; else d=-D; fi; eval \"\$(printf %s $b64 | base64 \$d)\"'"

    LOCK_TMP=$(mktemp -d) || dev_die 125 "cannot create temporary lock directory"
    mkfifo "$LOCK_TMP/ctl" "$LOCK_TMP/rdy" || dev_die 125 "cannot create lock FIFOs"
    exec 3<>"$LOCK_TMP/ctl"
    exec 4<>"$LOCK_TMP/rdy"

    (
        local ssh_rc=0
        # shellcheck disable=SC2086,SC2029 # DEV_SSH_OPTS is an option list; remote_cmd expands locally
        ssh $DEV_SSH_OPTS "$DEV_HOST" "$remote_cmd" || ssh_rc=$?
        printf 'EXIT:%d\n' "$ssh_rc"
    ) <"$LOCK_TMP/ctl" >"$LOCK_TMP/rdy" &
    LOCK_PID=$!

    if ! IFS= read -r status_line <&4; then
        dev_die 125 "failed to acquire remote lock on $DEV_HOST"
    fi
    case $status_line in
        LOCKED)
            LOCK_HELD=1
            ;;
        EXIT:*)
            rc=${status_line#EXIT:}
            if [ "$rc" = "255" ]; then
                dev_die 125 "cannot reach $DEV_HOST over ssh. Open the shared connection (ssh $DEV_HOST true) and try again."
            fi
            dev_die 125 "remote lock/storage setup failed on $DEV_HOST (status $rc)"
            ;;
        *)
            dev_die 125 "unexpected lock handshake from $DEV_HOST: $status_line"
            ;;
    esac
}

build_exec_script() {
    local arg var val
    printf 'set -u\n'
    printf 'RUN_ID=%q\n' "$RUN_ID"
    printf 'DEV_PYTHON=%q\n' "$DEV_PYTHON"
    printf 'DEV_DEVICE=%q\n' "$OPT_DEVICE"
    printf 'DEV_BUILD_JOBS=%q\n' "$DEV_BUILD_JOBS"
    printf 'DEV_CPU_THREADS=%q\n' "$DEV_CPU_THREADS"
    printf 'DEV_TEST_THREADS=%q\n' "$DEV_TEST_THREADS"
    printf 'DEV_NICE=%q\n' "$DEV_NICE"
    emit_remote_env_preamble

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
export CARGO_TARGET_DIR="$DEV_BASE/target"
export CARGO_BUILD_JOBS="$DEV_BUILD_JOBS"
export TETRALOMA_TEST_DEVICE="$DEV_DEVICE"
export TETRALOMA_CPU_THREADS="$DEV_CPU_THREADS"
export RUST_TEST_THREADS="$DEV_TEST_THREADS"

if [ -n "$DEV_PYTHON" ]; then
    if [ ! -x "$DEV_PYTHON" ]; then
        echo "remote-dev.sh: DEV_PYTHON '$DEV_PYTHON' is not an executable on the remote host" >&2
        exit 125
    fi
    if [ -z "${TETRALOMA_SKIP_PYTHON+x}" ]; then
        export TETRALOMA_PYTHON="$DEV_PYTHON"
    fi
elif [ -z "${TETRALOMA_SKIP_PYTHON+x}" ]; then
    if [ -x "$DEV_BASE/.venv/bin/python" ]; then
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

cd "$REMOTE_TREE" || exit 125
cmd_rc=0
if [ "$DEV_NICE" -gt 0 ] && command -v nice >/dev/null 2>&1; then
    nice -n "$DEV_NICE" -- "${DEV_CMD[@]}" </dev/null || cmd_rc=$?
else
    "${DEV_CMD[@]}" </dev/null || cmd_rc=$?
fi

# Distinguish a remote command genuinely exiting 255 from an SSH transport failure (255).
if [ "$cmd_rc" -eq 255 ]; then
    : >"$DEV_BASE/.locks/exit255-$RUN_ID"
fi
exit "$cmd_rc"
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
read_pinned_toolchain
resolve_tree_name

if [ "$OPT_CHECK" -eq 1 ]; then
    [ $# -eq 0 ] || dev_die 2 "--check takes no command"
    if [ "$OPT_DRY_RUN" -eq 1 ]; then
        printf 'check: host=%s base=%s tree=%s toolchain=%s\n' \
            "$DEV_HOST" "$DEV_BASE" "$REMOTE_TREE" "${PINNED_TOOLCHAIN:-unset}"
        exit 0
    fi
    check_script=$(build_check_script)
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
fi

# Hold one mandatory remote flock across both rsync and command execution.
acquire_remote_lock

if [ "$OPT_NO_SYNC" -eq 0 ]; then
    # Content-aware (--checksum) without --times so equal-length same-second edits are always
    # transferred and receive a fresh remote mtime that invalidates Cargo's fingerprint, while
    # unchanged files keep their existing remote mtimes for incremental rebuilds.
    rsync -rlpDzc --no-times --omit-dir-times --delete \
        --filter='P /cubecl.toml' --filter='- /cubecl.toml' \
        --filter='- /.git' \
        --filter='- /scripts/hpc/targets.env' \
        --filter=':- .gitignore' \
        -e "ssh $DEV_SSH_OPTS" \
        "$DEV_ROOT/" "$DEV_HOST:$REMOTE_TREE/" ||
        dev_die 125 "rsync to $DEV_HOST:$REMOTE_TREE failed (check ssh $DEV_HOST true)"
fi

RUN_ID="$$-$(date +%s)"
exec_script=$(build_exec_script "$@")
# shellcheck disable=SC2086 # DEV_SSH_OPTS is an option list
ssh $DEV_SSH_OPTS "$DEV_HOST" bash -s <<<"$exec_script"
rc=$?

if [ "$rc" -eq 255 ]; then
    marker="$DEV_BASE/.locks/exit255-$RUN_ID"
    # shellcheck disable=SC2086,SC2029 # DEV_SSH_OPTS is an option list; marker expands locally
    if ssh $DEV_SSH_OPTS "$DEV_HOST" "test -f $marker && rm -f $marker" </dev/null >/dev/null 2>&1; then
        exit 255
    fi
    dev_die 125 "cannot reach $DEV_HOST over ssh. Open the shared connection (ssh $DEV_HOST true) and try again."
fi
exit "$rc"
