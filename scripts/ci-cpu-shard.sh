#!/usr/bin/env bash
# usage: scripts/ci-cpu-shard.sh [--dry-run] <1|2|3>
# Runs one of the three shares of hosted CI's job `cpu` (ADR-0103): the CPU tests of every workspace
# crate but tetraloma, tetraloma-function and tetraloma-geometry's integration tests, which the jobs
# cpu-tetraloma and cpu-function run. scripts/test-cpu.sh runs host-only crates in parallel and
# CubeCL crates at `--test-threads=1` (C14).
#   1. the host-only crates (the job also runs the lint and dependency checks);
#   2. tetraloma-bench and the crates whose feature `bench` it enables: tetraloma-topology, and
#      tetraloma-geometry's unit and doc tests;
#   3. every other crate, so that a new crate has a place, and the serial examples (ADR-0060,
#      item 6; halo_exchange runs in the mpi jobs) in the debug build.
# --dry-run prints the test commands (scripts/check-ci-shards.sh checks that they cover the crates).
set -euo pipefail
cd "$(dirname "$0")/.."

dry=()
if [ "${1:-}" = --dry-run ]; then
    dry=(--dry-run)
    shift
fi
host_only=(parmetis-sys ptscotch-sys tetraloma-comm tetraloma-comm-testing tetraloma-dims
    tetraloma-element tetraloma-partition tetraloma-refcell)
bench=(tetraloma-bench tetraloma-topology)
other_jobs=(tetraloma tetraloma-function tetraloma-geometry)

run() {
    echo "+ $*" >&2
    [ "${#dry[@]}" -gt 0 ] || "$@"
}

args=()
case "$#:${1:-}" in
1:1)
    for c in "${host_only[@]}"; do args+=(-p "$c"); done
    scripts/test-cpu.sh ${dry[@]+"${dry[@]}"} "${args[@]}"
    ;;
1:2)
    for c in "${bench[@]}"; do args+=(-p "$c"); done
    scripts/test-cpu.sh ${dry[@]+"${dry[@]}"} "${args[@]}"
    run cargo test -p tetraloma-geometry --features bench --lib -- --test-threads=1
    run cargo test -p tetraloma-geometry --features bench --doc
    ;;
1:3)
    for c in "${host_only[@]}" "${bench[@]}" "${other_jobs[@]}"; do args+=(--exclude "$c"); done
    scripts/test-cpu.sh ${dry[@]+"${dry[@]}"} "${args[@]}"
    TETRALOMA_EXAMPLES_PROFILE=debug run scripts/run-examples.sh --serial
    ;;
*)
    sed -n '2p' "$0" | sed 's/^# //' >&2
    exit 2
    ;;
esac
