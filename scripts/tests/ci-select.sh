#!/usr/bin/env bash
# Checks scripts/ci-select.sh on example change lists (ADR-0103, "Hosted CI", items 1-5).
set -euo pipefail
cd "$(dirname "$0")/../.."

fail=0
# check <what> <mode> <expected jobs> [path]...
# The jobs are the switches that are true, with the matrix `mpi` as openmpi (the pull request set's
# two jobs) or all-mpi (with MPICH and HDF5).
check() {
    local what=$1 mode=$2 want=$3 got
    shift 3
    got=$(printf '%s\n' "$@" | scripts/ci-select.sh "$mode" | python3 -I -c '
import json, sys
jobs = dict(line.rstrip("\n").split("=", 1) for line in sys.stdin)
mpi = sorted((m["mpi"], m["part"], m["ranks"]) for m in json.loads(jobs.pop("mpi")))
openmpi = [("openmpi", "tests", "1 4"), ("openmpi", "tests", "2 3")]
rest = [("mpich", "hdf5", "1 2 3 4"), ("mpich", "tests", "1 2 3 4"), ("openmpi", "hdf5", "1 2 3 4")]
names = {(): [], tuple(openmpi): ["openmpi"], tuple(sorted(openmpi + rest)): ["all-mpi"]}
print(*[k for k, v in jobs.items() if v == "true"], *names.get(tuple(mpi), [f"mpi={mpi}"]))')
    if [ "$got" = "$want" ]; then
        echo "ok    $what: ${want:-none}"
    else
        echo "FAIL  $what: expected '$want', got '$got'"
        fail=1
    fi
}

set_pr="pr docs"
# Process documents, each kind and all together: the short job.
check "ADR" branch names docs/adr/0103-x.md
check "plan" branch names docs/plans/M26.md
check "review" branch names docs/reviews/M25.md
check "file in docs/" branch names docs/design.md
check "agent instructions" branch names AGENTS.md CLAUDE.md .agents/skills/review/SKILL.md .claude/agents/test-runner.md
check "branch without a change" branch names
# Not process documents.
check "docs/perf" branch "$set_pr openmpi" docs/perf/data/x.csv
check "docs/user" branch "$set_pr openmpi" docs/user/src/README.md
check "README" branch "$set_pr openmpi" README.md
check "process document and code" branch "$set_pr openmpi" docs/adr/0103-x.md tetraloma-bench/src/lib.rs
check "code before process document" branch "$set_pr openmpi" tetraloma-bench/src/lib.rs docs/adr/0103-x.md
check "crate document" branch "$set_pr openmpi" tetraloma-bench/docs/x.md
# MPICH and HDF5.
check "MPICH, HDF5 and shard check" branch "$set_pr shards all-mpi" tetraloma-mpi-tests/Cargo.toml
check "VTKHDF writer" branch "$set_pr ui all-mpi" tetraloma/src/vtk.rs
check "VTKHDF tests" branch "$set_pr shards all-mpi" tetraloma/tests/io_threads.rs
check "MPI examples" branch "$set_pr all-mpi" tetraloma-examples/examples/parallel_io.rs
check "the examples' runner" branch "$set_pr all-mpi" scripts/run-examples.sh
for path in tetraloma-comm/tests/a.rs tetraloma-comm-testing/src/a.rs tetraloma-parallel/Cargo.toml \
    tetraloma-io/tests/a.rs tetraloma-mpi-tests/tests/comm.rs scripts/mpi-test.sh; do
    check "MPICH and HDF5: $path" branch "$set_pr all-mpi" "$path"
done
check "MPICH, HDF5 and METIS" branch "$set_pr metis all-mpi" tetraloma-partition/tests/a.rs
# ui.
check "ui: tetraloma/src" branch "$set_pr ui openmpi" tetraloma/src/mesh.rs
check "ui: re-exported crate" branch "$set_pr ui openmpi" tetraloma-topology/src/cell_block.rs
check "ui: re-exported crate with MPI" branch "$set_pr ui metis all-mpi" tetraloma-partition/src/lib.rs
check "ui: re-exported through tetraloma-geometry" branch "$set_pr ui openmpi" tetraloma-refcell/src/lib.rs
check "ui: toolchain" branch "$set_pr ui openmpi" rust-toolchain.toml
check "ui: its own files" branch "$set_pr ui shards openmpi" tetraloma/tests/ui/fail/a.rs
check "not ui: tests of a re-exported crate" branch "$set_pr openmpi" tetraloma-topology/tests/a.rs
# The shard check.
for path in .github/workflows/ci.yml scripts/ci-cpu-shard.sh scripts/ci-tetraloma-shard.sh \
    scripts/ci-function-shard.sh scripts/ci-nightly-tests.txt scripts/check-ci-shards.sh scripts/full-tests.sh \
    scripts/test-cpu.sh tetraloma/tests/gmsh.rs tetraloma-function/tests/eval.rs Cargo.toml \
    tetraloma/Cargo.toml tetraloma-function/Cargo.toml; do
    check "shard check: $path" branch "$set_pr shards openmpi" "$path"
done
check "not the shard check: other script" branch "$set_pr openmpi" scripts/ci-vulkan.sh
# main: the site only.
check "merge of code outside the site" main "" tetraloma/tests/gmsh.rs docs/design.md scripts/mpi-test.sh
check "merge of a process document" main "" docs/adr/0103-x.md
check "merge of the book" main docs docs/user/src/README.md
check "merge of an API source" main docs docs/design.md tetraloma/src/mesh.rs
check "merge of an example program" main docs tetraloma-examples/examples/devices.rs
# The nightly set: every job.
check "nightly" nightly "pr docs ui metis shards nightly all-mpi"

[ "$fail" -eq 0 ] && echo "PASS  ci-select.sh"
exit "$fail"
