#!/usr/bin/env bash
# usage: scripts/ci-select.sh branch|main|nightly  (changed paths on stdin, one per line)
# Chooses the jobs of a run of .github/workflows/ci.yml (ADR-0103, "Hosted CI") and prints them as
# `name=value` lines for $GITHUB_OUTPUT:
#   branch   a push to a branch; the paths are those the whole branch changes against main. Process
#            documents only: the short job. Otherwise the pull request set, and each nightly part
#            whose subject the branch changes.
#   main     a merge; the paths are those changed since the site was last deployed. No test job;
#            docs and pages if a source of the site changed.
#   nightly  the nightly set: every job (stdin is not read).
#
# names    the short job (scripts/check-name.sh only)
# pr       cpu, cpu-tetraloma, cpu-function and vulkan
# docs     the docs job
# mpi      the matrix of the mpi job, a JSON list ([] for none)
# ui, metis, shards   tetraloma's compile-fail test, the METIS tests, scripts/check-ci-shards.sh with
#          scripts/full-tests.sh --check
# nightly  the jobs only the nightly set has
# Tests: scripts/tests/ci-select.sh.
set -euo pipefail

mode=${1:-}
names=false pr=false docs=false mpich_hdf5=false ui=false metis=false shards=false nightly=false
case $mode in
nightly)
    pr=true docs=true mpich_hdf5=true ui=true metis=true shards=true nightly=true
    ;;
main)
    while IFS= read -r path; do
        case $path in
        # The book, the example programs it includes, the API's crates and what builds them.
        docs/user/* | tetraloma*/src/* | tetraloma*/README.md | tetraloma*/Cargo.toml) docs=true ;;
        tetraloma-examples/examples/* | ptscotch-sys/* | parmetis-sys/*) docs=true ;;
        Cargo.toml | Cargo.lock | rust-toolchain.toml) docs=true ;;
        scripts/build-site.sh | scripts/doc_audit.py | scripts/install-doc-tools.sh) docs=true ;;
        .github/workflows/ci.yml | .github/workflows/pages.yml) docs=true ;;
        esac
    done
    ;;
branch)
    names=true
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        case $path in
        docs/adr/* | docs/plans/* | docs/reviews/* | AGENTS.md | CLAUDE.md | .agents/* | .claude/*) continue ;;
        docs/*/*) ;;
        docs/*) continue ;;
        esac
        names=false pr=true docs=true
        # The path rules of ADR-0103, "Hosted CI", item 3. The jobs with HDF5 are also the only ones
        # that test the VTKHDF writer and the MPI examples.
        case $path in
        tetraloma-comm/* | tetraloma-comm-testing/* | tetraloma-parallel/* | tetraloma-partition/* | \
            tetraloma-io/* | tetraloma-mpi-tests/* | scripts/mpi-test.sh | \
            tetraloma/src/vtk.rs | tetraloma/tests/io_threads.rs | \
            tetraloma-examples/* | scripts/run-examples.sh) mpich_hdf5=true ;;
        esac
        case $path in
        # The public items of the crates tetraloma re-exports (tetraloma-refcell through
        # tetraloma-geometry): any of their sources. The expected messages depend on the toolchain.
        tetraloma/src/* | tetraloma/tests/ui/* | tetraloma/tests/compile.rs | rust-toolchain.toml | \
            tetraloma-comm/src/* | tetraloma-device/src/* | tetraloma-dims/src/* | \
            tetraloma-element/src/* | tetraloma-function/src/* | tetraloma-geometry/src/* | \
            tetraloma-graph/src/* | tetraloma-parallel/src/* | tetraloma-partition/src/* | \
            tetraloma-refcell/src/* | tetraloma-topology/src/*) ui=true ;;
        esac
        case $path in
        tetraloma-partition/*) metis=true ;;
        # What the check reads: the shards and the tests they share out, the crates and test targets.
        .github/workflows/ci.yml | scripts/ci-*-shard.sh | scripts/ci-nightly-tests.txt | \
            scripts/ci-select.sh | scripts/check-ci-shards.sh | scripts/test-cpu.sh | \
            scripts/full-tests.sh | \
            tetraloma/tests/* | tetraloma-function/tests/* | Cargo.toml | tetraloma/Cargo.toml | \
            tetraloma-function/Cargo.toml | tetraloma-mpi-tests/Cargo.toml) shards=true ;;
        esac
    done
    ;;
*)
    sed -n '2p' "$0" | sed 's/^# //' >&2
    exit 2
    ;;
esac

mpi=
if [ "$pr" = true ]; then
    mpi='{"mpi":"openmpi","part":"tests","ranks":"1 4"},{"mpi":"openmpi","part":"tests","ranks":"2 3"}'
fi
if [ "$mpich_hdf5" = true ]; then
    mpi+=',{"mpi":"mpich","part":"tests","ranks":"1 2 3 4"}'
    mpi+=',{"mpi":"mpich","part":"hdf5","ranks":"1 2 3 4"},{"mpi":"openmpi","part":"hdf5","ranks":"1 2 3 4"}'
fi

cat <<EOF
names=$names
pr=$pr
docs=$docs
ui=$ui
metis=$metis
shards=$shards
nightly=$nightly
mpi=[$mpi]
EOF
