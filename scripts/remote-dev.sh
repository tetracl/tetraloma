#!/usr/bin/env bash
# Fast remote CPU build, clippy and test offload helper (ADR-0093; managed Rex sessions in #383).
#
# Holds one mandatory remote flock (DEV_BASE/.locks/dev.lock) across an incremental content-aware
# rsync and execution of an allowlisted CPU development command (defaulting to the configured a4000
# workstation under <A4000_BASE>/.dev on ~/local_disk, a dot-prefixed namespace that
# scripts/hpc/remote-test.sh rejects and skips; other CPU hosts such as the private AVX-512 VM
# override defaults via DEV_*). GPU runs stay exclusively on scripts/hpc/remote-test.sh (CUDA) or
# the local Mac (Metal); CPU benchmarks, cargo fmt and MPI are rejected here.
#
# Remote Rex sessions (TETRALOMA_REX_HOSTS; see docs/dev-environment.md, "Remote Rex sessions"):
#   - Unlisted hosts keep the synchronous SSH lock and execution path unchanged (aborts with 125 on
#     lock loss).
#   - When DEV_HOST is listed in TETRALOMA_REX_HOSTS (space-separated SSH aliases matching
#     registered Rex labels, with no silent fallback to plain SSH), scripts/remote-dev-rex.sh runs
#     the CPU worker itself inside a fresh dedicated remote Rex session ("CPU rex.<id>") and prints
#     the full session and pane IDs. Unlike scripts/hpc/remote-test.sh a4000, which submits a
#     detached CUDA job and opens only a separate Rex log-monitor pane ("CUDA <job id>") while
#     keeping timeout, cancellation and results under the HPC runner, this CPU worker owns
#     DEV_BASE/.locks/dev.lock from before rsync through command completion and executes the job.
#   - Readiness: neither --check nor --dry-run starts a remote Rex session. For listed hosts,
#     --check additionally verifies local rex/python3 (preserving SSH_AUTH_SOCK or trying macOS
#     launchctl getenv SSH_AUTH_SOCK), `rex -S <host> ls` reachability, and remote python3.
#   - Pre-dispatch failure: if staging, launch, locking or rsync fails before dispatch, the command
#     is never started and the client exits 125 (cleanup closes a started session/pane and removes
#     the staged dir; an uncertain launch prints a check message; an undispatched worker times out
#     after 30 minutes after letting an active rsync finish via sync.lock).
#   - Post-dispatch reconnection and status 125 recovery: once sync succeeds (or with --no-sync),
#     scripts/rex-follow.py dispatches the command once and streams stdout/stderr with independent
#     byte offsets. After dispatch, the remote worker and lock survive SSH drops while the client
#     reconnects up to twice (3 attempts total) without replaying the command. If monitoring still
#     fails, the client exits 125 and retains the remote session, pane and DEV_BASE/.locks/rex.*
#     job dir (stdout, stderr, status) for recovery via
#     `rex -S <host> capture -s <session> -b <pane> --trim` before retrying.
#   - Cleanup and explicit cancellation: normal completion (including nonzero command exit / test
#     failure) and explicit SIGINT (130) or SIGTERM (143) stop the local reader, ask Rex to close
#     the dedicated session (or only the runner pane if unrelated panes exist), and remove the
#     staged dir; if Rex is unreachable during cleanup, the printed IDs identify what to close.
#     SIGHUP (129) after dispatch retains the remote session for recovery.
#
# Usage:
#   scripts/remote-dev.sh --check [--dry-run]
#   scripts/remote-dev.sh [--device cpu|native-cpu|cubecl-cpu] [--no-sync] [--dry-run] -- <command> [args...]
#
# Configuration:
#   Reads scripts/hpc/targets.env (or $TETRALOMA_TARGETS_ENV). Optional keys override defaults:
#     TETRALOMA_REX_HOSTS    space-separated SSH aliases (matching Rex labels) that use managed
#                            remote Rex sessions (hosts absent from this list use plain SSH)
#     DEV_HOST               SSH host alias (default: A4000_HOST)
#     DEV_BASE               remote base dir for dev trees/target (default: <A4000_BASE>/.dev)
#     DEV_MODULES            shell setup lines before running command (default: A4000_MODULES)
#     DEV_PYTHON             optional remote Python oracle executable file (must exist and be
#                            executable if set; when unset, uses <DEV_BASE>/.venv/bin/python if
#                            present, else sets TETRALOMA_SKIP_PYTHON=1)
#     DEV_BUILD_JOBS         CARGO_BUILD_JOBS cap on shared node (default: 16; max: 16 per ADR-0037)
#     DEV_CPU_THREADS        TETRALOMA_CPU_THREADS cap on shared node (default: 8)
#     DEV_TEST_THREADS       RUST_TEST_THREADS / --test-threads cap (default: 4)
#     DEV_NICE               nice increment on shared node (default: 10; 0 disables nice)
#     DEV_REQUIRE_LOCAL_DISK require ~/local_disk residency (default: 1; forced 1 on A4000_HOST)
#
# Exit statuses:
#   2    usage error, disallowed command/subcommand, GPU/MPI feature, or resource-limit override
#   125  runner error (missing/invalid config, Rex/Python/storage/flock/toolchain check, lock loss,
#        pre-dispatch staging/launch/sync failure, lost post-dispatch monitoring with retained Rex
#        session and job dir, or worker loss without status)
#   129  SIGHUP in Rex mode (cleans up before dispatch; retains remote session after dispatch)
#   130  explicit SIGINT (stops and cleans up the Rex session/pane, or releases the SSH lock)
#   143  explicit SIGTERM (stops and cleans up the Rex session/pane, or releases the SSH lock)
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

# shellcheck disable=SC2317,SC2329 # invoked indirectly via EXIT/INT/TERM traps
release_lock() {
    local i=0
    if [ "$LOCK_HELD" -eq 1 ]; then
        LOCK_HELD=0
        printf 'UNLOCK\n' >&3 2>/dev/null || true
    fi
    exec 3>&- 2>/dev/null || true
    exec 4<&- 2>/dev/null || true
    if [ -n "$LOCK_PID" ]; then
        while kill -0 "$LOCK_PID" 2>/dev/null && [ "$i" -lt 20 ]; do
            sleep 0.05
            i=$((i + 1))
        done
        if kill -0 "$LOCK_PID" 2>/dev/null; then
            kill -TERM "$LOCK_PID" 2>/dev/null || true
            sleep 0.1
            kill -KILL "$LOCK_PID" 2>/dev/null || true
        fi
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

Holds a mandatory remote flock across a content-aware incremental rsync and execution on the
configured remote CPU dev host (default: a4000 under <A4000_BASE>/.dev, isolated from
remote-test.sh CUDA trees) with a persistent shared CARGO_TARGET_DIR. Hosts absent from
TETRALOMA_REX_HOSTS use a synchronous SSH lock and execution; listed hosts run the CPU worker
in a managed remote Rex session.

  --device <dev>  TETRALOMA_TEST_DEVICE for the command: cpu, native-cpu or cubecl-cpu
                  (default: ${TETRALOMA_TEST_DEVICE:-cpu}; GPU backends are rejected)
  --no-sync       skip incremental rsync before running the command
  --dry-run       validate config/command and print the plan without starting SSH or Rex
  --check         verify config, SSH, local_disk storage (when required), flock and pinned cargo
                  (plus local rex/python3, `rex -S <host> ls` and remote python3 for
                  TETRALOMA_REX_HOSTS; starts no Rex session)
  -h, --help      show this help text

Remote Rex mode (when DEV_HOST is listed in TETRALOMA_REX_HOSTS):
  - Opens one dedicated remote Rex session for the CPU worker (holding DEV_BASE/.locks/dev.lock
    from before rsync through completion) and prints the full session and pane IDs. Unlike the
    separate CUDA log-monitor pane opened by `scripts/hpc/remote-test.sh a4000` for detached
    GPU jobs, the CPU worker here executes the command and owns the lock.
  - Pre-dispatch failure: if staging, launch, locking or rsync fails before dispatch, the command
    is never started and the client exits 125 (cleanup closes a started session/pane and removes
    staged files; an uncertain launch prints a check message; an undispatched worker times out
    after 30 minutes after letting an active rsync finish).
  - Post-dispatch reconnection: once sync succeeds (or with --no-sync), the worker and lock
    survive SSH drops; the client reconnects up to twice with independent stdout/stderr byte
    offsets without replaying the command. If monitoring still fails, it exits 125 and retains
    the session, pane and DEV_BASE/.locks/rex.* job dir (stdout, stderr, status) for recovery
    via `rex -S <host> capture -s <session> -b <pane> --trim` before retrying.
  - Cancellation and cleanup: normal completion (including test failure) and explicit SIGINT
    (130) or SIGTERM (143) ask Rex to close the dedicated session (or only the runner pane if
    unrelated panes exist) and remove the staged dir; SIGHUP (129) after dispatch retains the
    remote session. Hosts absent from TETRALOMA_REX_HOSTS keep the synchronous SSH path unchanged.

Allowed commands (optionally preceded by `env VAR=VAL...` for allowlisted dev vars):
  cargo {check,clippy,test,build,doc,metadata,tree}
  scripts/test-cpu.sh, scripts/check-workspace-deps.sh,
  scripts/check-foundation-names.sh, scripts/check-ci-shards.sh,
  scripts/ci-tetraloma-shard.sh

Settings: scripts/hpc/targets.env (or $TETRALOMA_TARGETS_ENV; see scripts/hpc/targets.example.env
and docs/dev-environment.md, "Remote Rex sessions").
Exit status: remote command's exact exit status (including 255); 2 on usage/policy error;
125 on runner error (including Rex/readiness failure, pre-dispatch sync failure, lock loss, or
lost post-dispatch monitoring with retained session); 130/143 on SIGINT/SIGTERM (129 on SIGHUP
in Rex mode).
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

validate_cap_value() {
    local src=$1 val=$2 limit=$3 reason=$4
    is_pos_int "$val" || dev_die 2 "$src requires a positive integer, got '$val'"
    if [ $((10#$val)) -gt "$limit" ]; then
        dev_die 2 "$src ($val) exceeds the configured limit ($limit; $reason)"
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
            mpi | ptscotch | parmetis | gpu-aware-cuda | \
            */mpi | */ptscotch | */parmetis | */gpu-aware-cuda)
                dev_die 2 "MPI/distributed feature '$item' is not allowed in $DEV_PROG (no MPI here; use hosted CI, the local Mac or Kathleen, and scripts/hpc/remote-test.sh for MPI on CUDA)"
                ;;
        esac
    done
}

check_package_name() {
    case $1 in
        tetraloma-bench | tetraloma-mpi-tests)
            dev_die 2 "package '$1' is not allowed in $DEV_PROG (no CPU benchmarks or MPI here, ADR-0037 and ADR-0093; use scripts/hpc/remote-test.sh for MPI on CUDA)"
            ;;
    esac
}

is_allowed_script() {
    case $1 in
        scripts/test-cpu.sh | ./scripts/test-cpu.sh | \
        scripts/check-workspace-deps.sh | ./scripts/check-workspace-deps.sh | \
        scripts/check-foundation-names.sh | ./scripts/check-foundation-names.sh | \
        scripts/check-ci-shards.sh | ./scripts/check-ci-shards.sh | \
        scripts/ci-tetraloma-shard.sh | ./scripts/ci-tetraloma-shard.sh)
            return 0
            ;;
    esac
    return 1
}

is_allowed_cargo_subcommand() {
    case $1 in
        check | clippy | test | build | doc | metadata | tree) return 0 ;;
        *) return 1 ;;
    esac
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
            validate_cap_value "CARGO_BUILD_JOBS" "$val" "$DEV_BUILD_JOBS" "max $DEV_MAX_BUILD_JOBS per ADR-0037"
            ;;
        TETRALOMA_CPU_THREADS)
            validate_cap_value "TETRALOMA_CPU_THREADS" "$val" "$DEV_CPU_THREADS" "shared-node cap"
            ;;
        RUST_TEST_THREADS | TETRALOMA_CPU_TEST_THREADS)
            validate_cap_value "$name" "$val" "$DEV_TEST_THREADS" "shared-node cap"
            ;;
        TETRALOMA_VECTOR_SIZE | TETRALOMA_QUAD_TILE | TETRALOMA_SKIP_PYTHON | \
        RUST_BACKTRACE | RUST_LOG | CARGO_TERM_COLOR | \
        CARGO_PROFILE_DEV_OPT_LEVEL | CARGO_PROFILE_DEV_DEBUG)
            ;;
        *)
            dev_die 2 "env assignment '$name=...' is not allowlisted in $DEV_PROG (storage and unmanaged environment overrides are rejected)"
            ;;
    esac
}

validate_libtest_args() {
    local expect_tt=0 arg
    for arg in "$@"; do
        if [ "$expect_tt" -eq 1 ]; then
            validate_cap_value "--test-threads" "$arg" "$DEV_TEST_THREADS" "shared-node cap"
            expect_tt=0
            continue
        fi
        case $arg in
            --test-threads)
                expect_tt=1
                ;;
            --test-threads=*)
                validate_cap_value "--test-threads" "${arg#--test-threads=}" "$DEV_TEST_THREADS" "shared-node cap"
                ;;
        esac
    done
    [ "$expect_tt" -eq 0 ] || dev_die 2 "--test-threads requires a value"
}

validate_command() {
    local expect_features=0 expect_jobs=0 expect_pkg=0 expect_other_val=0 after_sep=0
    local arg cmd_bin="" subcmd="" chars ch rest

    # Optional leading `env VAR=VAL...` prefix (allowlisted vars only; no env flags).
    if [ "${1:-}" = "env" ]; then
        shift
        while [ $# -gt 0 ]; do
            case $1 in
                -*)
                    dev_die 2 "env flag '$1' is not allowed in $DEV_PROG; pass only allowlisted VAR=VAL assignments before an allowed command"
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
    shift

    if [ "$cmd_bin" = "cargo" ]; then
        [ $# -gt 0 ] || dev_die 2 "cargo requires a subcommand (allowed: check, clippy, test, build, doc, metadata, tree)"
        subcmd=$1
        if ! is_allowed_cargo_subcommand "$subcmd"; then
            dev_die 2 "cargo subcommand '$subcmd' is not allowed in $DEV_PROG (allowed: check, clippy, test, build, doc, metadata, tree; no bench, run, fmt or toolchain overrides)"
        fi
        shift
    elif ! is_allowed_script "$cmd_bin"; then
        dev_die 2 "command '$cmd_bin' is not allowed in $DEV_PROG (use cargo or an allowlisted CPU script; GPU/HPC runs use scripts/hpc/remote-test.sh)"
    fi

    while [ $# -gt 0 ]; do
        arg=$1
        shift
        if [ "$expect_features" -eq 1 ]; then
            check_feature_list "$arg"
            expect_features=0
            continue
        fi
        if [ "$expect_jobs" -eq 1 ]; then
            validate_cap_value "--jobs" "$arg" "$DEV_BUILD_JOBS" "max $DEV_MAX_BUILD_JOBS per ADR-0037"
            expect_jobs=0
            continue
        fi
        if [ "$expect_pkg" -eq 1 ]; then
            check_package_name "$arg"
            expect_pkg=0
            continue
        fi
        if [ "$expect_other_val" -eq 1 ]; then
            expect_other_val=0
            continue
        fi
        if [ "$after_sep" -eq 1 ]; then
            validate_libtest_args "$arg" "$@"
            return 0
        fi
        case $arg in
            --)
                after_sep=1
                ;;
            --all-features)
                dev_die 2 "--all-features is not allowed in $DEV_PROG (enables GPU/MPI features); pass explicit CPU features"
                ;;
            --config | --config=*)
                dev_die 2 "--config overrides are not allowed in $DEV_PROG (protects shared-node build.jobs and storage settings)"
                ;;
            --target-dir | --target-dir=*)
                dev_die 2 "--target-dir is not allowed in $DEV_PROG (CARGO_TARGET_DIR is managed under DEV_BASE/target)"
                ;;
            --features)
                expect_features=1
                ;;
            --features=*)
                check_feature_list "${arg#--features=}"
                ;;
            --jobs)
                expect_jobs=1
                ;;
            --jobs=*)
                validate_cap_value "--jobs" "${arg#--jobs=}" "$DEV_BUILD_JOBS" "max $DEV_MAX_BUILD_JOBS per ADR-0037"
                ;;
            --package)
                expect_pkg=1
                ;;
            --package=*)
                check_package_name "${arg#--package=}"
                ;;
            --manifest-path | --test | --bin | --example | --profile | --target | --color | --message-format | --exclude | --format-version | --edge | --depth | --prefix | --invert | --prune)
                expect_other_val=1
                ;;
            --*)
                ;;
            -*)
                # Walk single-dash / grouped short options explicitly (handles -qFcuda, -qj32, -F=cuda, -pfoo, etc.).
                chars=${arg#-}
                [ -n "$chars" ] || continue
                while [ -n "$chars" ]; do
                    ch=${chars%"${chars#?}"}
                    rest=${chars#?}
                    case $ch in
                        F)
                            if [ -n "$rest" ]; then
                                check_feature_list "${rest#=}"
                            else
                                expect_features=1
                            fi
                            break
                            ;;
                        j)
                            if [ -n "$rest" ]; then
                                validate_cap_value "-j" "${rest#=}" "$DEV_BUILD_JOBS" "max $DEV_MAX_BUILD_JOBS per ADR-0037"
                            else
                                expect_jobs=1
                            fi
                            break
                            ;;
                        p)
                            if [ -n "$rest" ]; then
                                check_package_name "${rest#=}"
                            else
                                expect_pkg=1
                            fi
                            break
                            ;;
                        q | v | r | h | V)
                            chars=$rest
                            ;;
                        *)
                            dev_die 2 "unsupported short option '-$ch' in '$arg' (use explicit long options in $DEV_PROG)"
                            ;;
                    esac
                done
                ;;
        esac
    done

    [ "$expect_features" -eq 0 ] || dev_die 2 "--features/-F requires a value"
    [ "$expect_jobs" -eq 0 ] || dev_die 2 "--jobs/-j requires a value"
    [ "$expect_pkg" -eq 0 ] || dev_die 2 "--package/-p requires a value"
    [ "$expect_other_val" -eq 0 ] || dev_die 2 "option requires a value"
}

load_config() {
    local cfg_file a4000_clean rel
    cfg_file=${TETRALOMA_TARGETS_ENV:-$DEV_ROOT/scripts/hpc/targets.env}
    if [ ! -f "$cfg_file" ]; then
        dev_die 125 "no settings file $cfg_file: copy scripts/hpc/targets.example.env to scripts/hpc/targets.env and configure A4000_* or DEV_*"
    fi
    # shellcheck source=/dev/null # personal git-ignored settings
    . "$cfg_file" || dev_die 125 "cannot read settings file $cfg_file"

    A4000_BASE_CFG=${A4000_BASE:-}
    DEV_HOST=${DEV_HOST:-${A4000_HOST:-}}
    if [ -z "${DEV_BASE:-}" ] && [ -n "${A4000_BASE_CFG:-}" ]; then
        # Dot-prefixed `.dev` cannot collide with scripts/hpc/remote-test.sh branch trees
        # (sync.sh rejects branch tree names starting with `.` and skips dotfiles in pruning).
        DEV_BASE="${A4000_BASE_CFG%/}/.dev"
    fi
    DEV_BASE=${DEV_BASE:-}
    DEV_MODULES=${DEV_MODULES:-${A4000_MODULES:-}}
    DEV_PYTHON=${DEV_PYTHON:-}
    DEV_BUILD_JOBS=${DEV_BUILD_JOBS:-16}
    DEV_CPU_THREADS=${DEV_CPU_THREADS:-8}
    DEV_TEST_THREADS=${DEV_TEST_THREADS:-4}
    DEV_NICE=${DEV_NICE:-10}
    DEV_REQUIRE_LOCAL_DISK=${DEV_REQUIRE_LOCAL_DISK:-1}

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
        *//*)
            dev_die 125 "DEV_BASE '$DEV_BASE' must not contain repeated slashes"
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

    # On a4000, ~/local_disk residency is mandatory (ADR-0037).
    if [ -n "${A4000_HOST:-}" ] && [ "$DEV_HOST" = "$A4000_HOST" ]; then
        DEV_REQUIRE_LOCAL_DISK=1
    fi
    case $DEV_REQUIRE_LOCAL_DISK in
        0 | 1) ;;
        *) dev_die 125 "DEV_REQUIRE_LOCAL_DISK must be 0 or 1, got '$DEV_REQUIRE_LOCAL_DISK'" ;;
    esac

    # Local pre-check against collision with scripts/hpc/remote-test.sh trees under A4000_BASE
    # (also enforced remotely on canonical paths in emit_remote_env_preamble).
    if [ -n "$A4000_BASE_CFG" ]; then
        a4000_clean=${A4000_BASE_CFG%/}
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

    # Validate forwarded ambient concurrency cap if set in the caller's environment.
    if [ -n "${TETRALOMA_CPU_TEST_THREADS+x}" ]; then
        validate_cap_value "TETRALOMA_CPU_TEST_THREADS" "$TETRALOMA_CPU_TEST_THREADS" "$DEV_TEST_THREADS" "shared-node cap"
    fi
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

# Shared remote preamble: evaluates DEV_MODULES (routing any setup stdout to stderr so protocol
# handshakes stay clean), enforces mandatory ~/local_disk residency (ADR-0037) on DEV_BASE,
# derived paths and all caches, and checks canonical CUDA-tree isolation before any write.
emit_remote_env_preamble() {
    printf 'DEV_BASE=%q\n' "$DEV_BASE"
    printf 'A4000_BASE_CFG=%q\n' "$A4000_BASE_CFG"
    printf 'REMOTE_TREE=%q\n' "$REMOTE_TREE"
    printf 'DEV_MODULES=%q\n' "$DEV_MODULES"
    printf 'DEV_REQUIRE_LOCAL_DISK=%q\n' "$DEV_REQUIRE_LOCAL_DISK"
    cat <<'EOF'
ORIG_HOME=${HOME:-}
LOCAL_DISK_ROOT=""
if [ "$DEV_REQUIRE_LOCAL_DISK" = "1" ]; then
    if [ -z "$ORIG_HOME" ] || [ ! -d "$ORIG_HOME/local_disk" ]; then
        echo "remote-dev.sh: ~/local_disk is missing or broken on remote host (required by ADR-0037)" >&2
        exit 125
    fi
    LOCAL_DISK_ROOT=$(cd "$ORIG_HOME/local_disk" && pwd -P) || {
        echo "remote-dev.sh: cannot resolve ~/local_disk on remote host" >&2
        exit 125
    }
elif [ -n "$ORIG_HOME" ] && [ -d "$ORIG_HOME/local_disk" ]; then
    LOCAL_DISK_ROOT=$(cd "$ORIG_HOME/local_disk" && pwd -P) || {
        echo "remote-dev.sh: cannot resolve ~/local_disk on remote host" >&2
        exit 125
    }
fi

canon_path() {
    local p=$1 tail="" base dir
    case $p in
        /*) ;;
        *) return 1 ;;
    esac
    # Collapse repeated slashes without relying on GNU readlink -m (works on Linux and macOS).
    while :; do
        case $p in
            *//*) p=${p//\/\//\/} ;;
            *) break ;;
        esac
    done
    [ "$p" = "/" ] || p=${p%/}
    while [ ! -d "$p" ] && [ "$p" != "/" ]; do
        base=${p##*/}
        tail="/$base$tail"
        dir=${p%/*}
        [ -n "$dir" ] || dir="/"
        if [ "$dir" = "$p" ]; then
            return 1
        fi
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

require_absolute_and_under() {
    local label=$1 path=$2 root=$3 root_name=$4 resolved
    case $path in
        /*) ;;
        *)
            echo "remote-dev.sh: $label ('$path') must be an absolute path" >&2
            exit 125
            ;;
    esac
    resolved=$(canon_path "$path") || {
        echo "remote-dev.sh: cannot resolve $label ($path) on remote host" >&2
        exit 125
    }
    [ -n "$root" ] || return 0
    case $resolved in
        "$root" | "$root"/*) return 0 ;;
        *)
            echo "remote-dev.sh: $label ($resolved) lies outside $root_name ($root); refusing to write outside $root_name (ADR-0037)" >&2
            exit 125
            ;;
    esac
}

if [ -n "$DEV_MODULES" ]; then
    if ! eval "$DEV_MODULES" >&2; then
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

CANON_DEV_BASE=$(canon_path "$DEV_BASE") || {
    echo "remote-dev.sh: cannot resolve DEV_BASE ($DEV_BASE)" >&2
    exit 125
}

# Canonical collision check against A4000_BASE (catches symlinks and unnormalised aliases).
if [ -n "$A4000_BASE_CFG" ]; then
    CANON_A4000_BASE=$(canon_path "$A4000_BASE_CFG") || {
        echo "remote-dev.sh: cannot resolve A4000_BASE ($A4000_BASE_CFG)" >&2
        exit 125
    }
    if [ "$CANON_DEV_BASE" = "$CANON_A4000_BASE" ]; then
        echo "remote-dev.sh: canonical DEV_BASE ($CANON_DEV_BASE) equals A4000_BASE; refusing to collide with remote-test.sh" >&2
        exit 125
    fi
    case $CANON_DEV_BASE in
        "$CANON_A4000_BASE"/*)
            rel_dev=${CANON_DEV_BASE#"$CANON_A4000_BASE"/}
            case $rel_dev in
                .*) ;;
                *)
                    echo "remote-dev.sh: canonical DEV_BASE ($CANON_DEV_BASE) inside A4000_BASE must use a dot-prefixed namespace (e.g. .dev)" >&2
                    exit 125
                    ;;
            esac
            ;;
    esac
fi

require_absolute_and_under "DEV_BASE" "$DEV_BASE" "$LOCAL_DISK_ROOT" "~/local_disk"
require_absolute_and_under "DEV_BASE/trees" "$DEV_BASE/trees" "$CANON_DEV_BASE" "DEV_BASE"
require_absolute_and_under "REMOTE_TREE" "$REMOTE_TREE" "$CANON_DEV_BASE" "DEV_BASE"
require_absolute_and_under "DEV_BASE/target" "$DEV_BASE/target" "$CANON_DEV_BASE" "DEV_BASE"
require_absolute_and_under "DEV_BASE/.locks" "$DEV_BASE/.locks" "$CANON_DEV_BASE" "DEV_BASE"
require_absolute_and_under "HOME" "${HOME:-$ORIG_HOME}" "$LOCAL_DISK_ROOT" "~/local_disk"
require_absolute_and_under "CARGO_HOME" "${CARGO_HOME:-${HOME:-$ORIG_HOME}/.cargo}" "$LOCAL_DISK_ROOT" "~/local_disk"
require_absolute_and_under "RUSTUP_HOME" "${RUSTUP_HOME:-${HOME:-$ORIG_HOME}/.rustup}" "$LOCAL_DISK_ROOT" "~/local_disk"
require_absolute_and_under "XDG_CACHE_HOME" "$XDG_CACHE_HOME" "$LOCAL_DISK_ROOT" "~/local_disk"
require_absolute_and_under "XDG_DATA_HOME" "$XDG_DATA_HOME" "$LOCAL_DISK_ROOT" "~/local_disk"
require_absolute_and_under "TMPDIR" "$TMPDIR" "$LOCAL_DISK_ROOT" "~/local_disk"
EOF
}

build_check_script() {
    printf 'set -u\n'
    if [[ -n $REX_TARGET ]]; then
        echo 'command -v python3 >/dev/null || { echo "Rex requires python3" >&2; exit 125; }'
    fi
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
else
    if ! cargo_ver=$(cargo --version 2>&1); then
        echo "remote-dev.sh: cargo --version failed on remote host: $cargo_ver" >&2
        exit 125
    fi
fi

if [ -n "$PINNED_TOOLCHAIN" ]; then
    case $cargo_ver in
        "cargo $PINNED_TOOLCHAIN" | "cargo $PINNED_TOOLCHAIN."*) ;;
        "cargo $PINNED_TOOLCHAIN "*) ;;
        *)
            echo "remote-dev.sh: remote cargo '$cargo_ver' does not match pinned toolchain '$PINNED_TOOLCHAIN'" >&2
            exit 125
            ;;
    esac
fi

printf 'ready: base=%s cargo=%s\n' "$DEV_BASE" "$cargo_ver"
EOF
}

build_lock_script() {
    printf 'set -u\n'
    printf 'LOCK_NONCE=%q\n' "$LOCK_NONCE"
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
printf 'TETRALOMA_LOCK_OK:%s\n' "$LOCK_NONCE"
IFS= read -r _ || true
EOF
}

acquire_remote_lock() {
    local lock_script b64 remote_cmd status_line rc
    LOCK_NONCE="$$-$(date +%s)"
    lock_script=$(build_lock_script)
    b64=$(printf '%s' "$lock_script" | base64 | tr -d '\n')
    remote_cmd="bash -c 'if printf QQ== | base64 -d >/dev/null 2>&1; then d=-d; else d=-D; fi; eval \"\$(printf %s $b64 | base64 \$d)\"'"

    LOCK_TMP=$(mktemp -d) || dev_die 125 "cannot create temporary lock directory"
    mkfifo "$LOCK_TMP/ctl" "$LOCK_TMP/rdy" || dev_die 125 "cannot create lock FIFOs"
    exec 3<>"$LOCK_TMP/ctl"
    exec 4<>"$LOCK_TMP/rdy"

    (
        # Close parent read-write FIFO descriptors inside the subshell so closing FD 3 in the
        # parent reliably delivers EOF to the remote lock holder (Adv-F8 / Fid-F9).
        exec 3>&- 4<&-
        ssh_rc=0
        # shellcheck disable=SC2086,SC2029 # DEV_SSH_OPTS is an option list; remote_cmd expands locally
        ssh $DEV_SSH_OPTS "$DEV_HOST" "$remote_cmd" || ssh_rc=$?
        printf '%d\n' "$ssh_rc" >"$LOCK_TMP/dead"
        printf 'EXIT:%d\n' "$ssh_rc"
    ) <"$LOCK_TMP/ctl" >"$LOCK_TMP/rdy" &
    LOCK_PID=$!

    if ! IFS= read -r status_line <&4; then
        dev_die 125 "failed to acquire remote lock on $DEV_HOST"
    fi
    case $status_line in
        "TETRALOMA_LOCK_OK:$LOCK_NONCE")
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

check_lock_alive() {
    if [ -f "$LOCK_TMP/dead" ] || ! kill -0 "$LOCK_PID" 2>/dev/null; then
        return 1
    fi
    return 0
}

# Supervise a child operation while the remote flock session stays alive; if the lock session
# disconnects before or during the operation, terminate the child and return 125 (Adv-F7 / Fid-F8).
run_while_locked() {
    local child crc=0
    check_lock_alive || {
        dev_msg "remote lock lost on $DEV_HOST before starting operation"
        return 125
    }
    "$@" &
    child=$!
    while kill -0 "$child" 2>/dev/null; do
        if ! check_lock_alive; then
            kill -TERM "$child" 2>/dev/null || true
            sleep 0.1
            kill -KILL "$child" 2>/dev/null || true
            wait "$child" 2>/dev/null || true
            dev_msg "remote lock lost on $DEV_HOST during operation; aborted"
            return 125
        fi
        sleep 0.05
    done
    wait "$child" || crc=$?
    if ! check_lock_alive; then
        dev_msg "remote lock lost on $DEV_HOST during operation"
        return 125
    fi
    return "$crc"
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
    if [ ! -f "$DEV_PYTHON" ] || [ ! -x "$DEV_PYTHON" ]; then
        echo "remote-dev.sh: DEV_PYTHON '$DEV_PYTHON' is not an executable file on the remote host" >&2
        exit 125
    fi
    if [ -z "${TETRALOMA_SKIP_PYTHON+x}" ]; then
        export TETRALOMA_PYTHON="$DEV_PYTHON"
    fi
elif [ -z "${TETRALOMA_SKIP_PYTHON+x}" ]; then
    if [ -f "$DEV_BASE/.venv/bin/python" ] && [ -x "$DEV_BASE/.venv/bin/python" ]; then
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
if [ "$cmd_rc" -eq 255 ] && [[ $RUN_ID != rex-* ]]; then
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

# shellcheck source=/dev/null
. "$DEV_DIR/hpc/lib/rex.sh"

if [ "$OPT_CHECK" -eq 1 ]; then
    [ $# -eq 0 ] || dev_die 2 "--check takes no command"
    if [ "$OPT_DRY_RUN" -eq 1 ]; then
        printf 'check: host=%s base=%s tree=%s toolchain=%s\n' \
            "$DEV_HOST" "$DEV_BASE" "$REMOTE_TREE" "${PINNED_TOOLCHAIN:-unset}"
        exit 0
    fi
    rex_configure "$DEV_HOST" || dev_die 125 "invalid Rex configuration"
    if [[ -n $REX_TARGET ]]; then
        rex -S "$REX_TARGET" ls >/dev/null || dev_die 125 "Rex unavailable"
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

# shellcheck disable=SC2317,SC2329 # called through run_while_locked and by the Rex runner
dev_sync() {
    # Content-aware (--checksum) without --times so equal-length same-second edits are always
    # transferred and receive a fresh remote mtime that invalidates Cargo's fingerprint, while
    # unchanged files keep their existing remote mtimes for incremental rebuilds.
    exec rsync "$@" -rlpDzc --no-times --omit-dir-times --delete \
        --filter='P /cubecl.toml' --filter='- /cubecl.toml' \
        --filter='- /.git' \
        --filter='- /scripts/hpc/targets.env' \
        --filter=':- .gitignore' \
        -e "ssh $DEV_SSH_OPTS" \
        "$DEV_ROOT/" "$DEV_HOST:$REMOTE_TREE/"
}

rex_configure "$DEV_HOST" || dev_die 125 "invalid Rex configuration"
if [ -n "$REX_TARGET" ]; then
    # shellcheck source=/dev/null
    . "$DEV_DIR/remote-dev-rex.sh"
    rex_dev_run "$@"
fi

# Hold one mandatory remote flock across both rsync and command execution.
acquire_remote_lock
if [ "$OPT_NO_SYNC" -eq 0 ]; then
    run_while_locked dev_sync || dev_die 125 "rsync to $DEV_HOST:$REMOTE_TREE failed (check ssh $DEV_HOST true)"
fi

RUN_ID="$$-$(date +%s)"
exec_script=$(build_exec_script "$@")
# shellcheck disable=SC2317,SC2329 # invoked indirectly via run_while_locked
run_exec_ssh() {
    # shellcheck disable=SC2086 # DEV_SSH_OPTS is an option list
    ssh $DEV_SSH_OPTS "$DEV_HOST" bash -s <<<"$exec_script"
}
rc=0
run_while_locked run_exec_ssh || rc=$?

if [ "$rc" -eq 255 ]; then
    marker="$DEV_BASE/.locks/exit255-$RUN_ID"
    # shellcheck disable=SC2086,SC2029 # DEV_SSH_OPTS is an option list; marker expands locally
    if ssh $DEV_SSH_OPTS "$DEV_HOST" "test -f $marker && rm -f $marker" </dev/null >/dev/null 2>&1; then
        exit 255
    fi
    dev_die 125 "cannot reach $DEV_HOST over ssh. Open the shared connection (ssh $DEV_HOST true) and try again."
fi
exit "$rc"
