#!/usr/bin/env bash
# usage: scripts/ci-function-shard.sh <k>[,<k>...] [cargo test option]...   (k: 1-3)
# Runs shards k of `cargo test -p tetraloma-function` in hosted CI, where the whole crate took
# ~46 min inside `ci/cpu` under bare `cargo test` (CubeCL C14 server-thread contention on 4 vCPUs).
# Shards 1-3 together run every test of tetraloma-function once (lib, integration, doc), with
# `--features bench` enabled to match `cargo test --workspace` feature unification via
# `tetraloma-bench`:
#   1. --lib, --doc, and integration modules: policy::, dofmap::, space::, strategies::
#   2. integration modules: eval::, eval_parallel::
#   3. integration modules: integrate::, parallel::
# Non-doc test targets run with `--test-threads=${TETRALOMA_CPU_TEST_THREADS:-1}` to avoid C14
# spin-contention on CubeCL's single CPU server thread.
# With TETRALOMA_SHARD_LIST=1 the shards list their tests instead of running them
# (libtest's --list; scripts/check-ci-shards.sh checks that they cover the suite).
set -eu
set -o pipefail
export LC_ALL=C

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
cd "$(dirname "$SCRIPT_PATH")/.."

usage() {
    sed -n '2,14p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,14p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//'
    exit 0
fi

raw_shards=${1:-}
if ! [[ "$raw_shards" =~ ^[1-3](,[1-3])*$ ]]; then
    usage
fi
shards=${raw_shards//,/ }
shift

for arg in "$@"; do
    if [ "$arg" = "--" ]; then
        echo "ci-function-shard.sh: do not pass '--' (use TETRALOMA_CPU_TEST_THREADS for test threads)" >&2
        exit 2
    fi
done

threads=${TETRALOMA_CPU_TEST_THREADS:-1}
case $threads in
    '' | *[!0-9]* | 0*)
        echo "ci-function-shard.sh: TETRALOMA_CPU_TEST_THREADS must be a positive integer, got '$threads'" >&2
        exit 2
        ;;
esac

list_mode=0
case ${TETRALOMA_SHARD_LIST:-0} in
    '' | 0) list_mode=0 ;;
    1) list_mode=1 ;;
    *)
        echo "ci-function-shard.sh: TETRALOMA_SHARD_LIST must be 0 or 1, got '${TETRALOMA_SHARD_LIST}'" >&2
        exit 2
        ;;
esac

# run_target <target-args...> -- [libtest-filters...]
# Enables `--features bench` so `bench::tests::*` matches `cargo test --workspace` feature
# unification via `tetraloma-bench`.
# In normal mode, appends `--test-threads=$threads` after `--`.
# In TETRALOMA_SHARD_LIST=1 mode, appends `--list --format terse` without running tests.
run_target() {
    echo "+ cargo test -p tetraloma-function --features bench $*"
    if [ "$list_mode" -eq 1 ]; then
        case " $* " in
        *" -- "*) cargo test -p tetraloma-function --features bench "$@" --list --format terse ;;
        *) cargo test -p tetraloma-function --features bench "$@" -- --list --format terse ;;
        esac
        return
    fi
    case " $* " in
    *" -- "*) cargo test -p tetraloma-function --features bench "$@" --test-threads="$threads" ;;
    *) cargo test -p tetraloma-function --features bench "$@" -- --test-threads="$threads" ;;
    esac
}

run_doc() {
    echo "+ cargo test -p tetraloma-function --features bench $*"
    if [ "$list_mode" -eq 1 ]; then
        cargo test -p tetraloma-function --features bench "$@" -- --list --format terse
        return
    fi
    cargo test -p tetraloma-function --features bench "$@"
}

for k in $shards; do
    case $k in
    1)
        run_target "$@" --lib
        run_doc "$@" --doc
        run_target "$@" --test integration -- policy:: dofmap:: space:: strategies::
        ;;
    2)
        run_target "$@" --test integration -- eval:: eval_parallel::
        ;;
    3)
        # `parallel::` is a substring of `eval_parallel::`, which shard 2 owns.
        run_target "$@" --test integration -- integrate:: parallel:: --skip eval_parallel::
        ;;
    esac
done
