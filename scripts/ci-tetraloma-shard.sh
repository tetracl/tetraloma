#!/usr/bin/env bash
# usage: scripts/ci-tetraloma-shard.sh <k>[,<k>...] [cargo test option]...   (k: 1-11, n, ui, h5-h8)
# Runs shards k of `cargo test -p tetraloma` in hosted CI, where the whole suite took 52-59 min in
# one job (M8 review). Shards 1-11 are the pull request set; `n` (the tests that
# scripts/ci-nightly-tests.txt lists for the target `integration`) and `ui` (trybuild, --test
# compile) are added in the nightly set (ADR-0103). Together they run every test of tetraloma once,
# doc tests included. In release builds the M9h tests at p = 5-8 are in shards h5-h8 (one degree
# each), and are ignored in debug builds. Hosted CI does not run h5-h8: on lavapipe p = 6 took
# 33 min and p = 7 and 8 over an hour each; Metal and CUDA run p = 5-8 (maintainer, 2026-11-14).
# tetraloma's integration tests are one executable (tests/main.rs, a module per file), so its
# tests share a process: the CPU runtime's threads and the compiled kernels
# (nextest's process per test made the suite five times slower). Shards select modules by name:
# a libtest filter matches anywhere in a test's path, so `gmsh::` would also match a module
# `gmsh` nested in another; none is. io_threads' global_mesh_identical tests are one per rank
# count, and M9h's one per degree (`<test>::p<p>` or `<test>::<part>::p<p>`, `degree_tests!`), so that shards can share them
# out by their times (docs/plans/M9h.md, T12). .github/workflows/ci.yml groups the shards into jobs.
#   1-2. io_threads: the global_mesh_identical tests of $gmi;
#   3, 8, 9, 11. (M9h tests only);
#   4.   the rest of io_threads, gmsh and parallel_threads;
#   5.   the doc tests;
#   6.   the library and the other modules;
#   7.   submesh_threads and orient_threads;
#   10.  submesh;
#   and in shards 2, 3, 6 and 8-11 the M9h tests of $ho at p = 1-4; h5-h8 those at p = 5-8
#   plus high_order::gll_simplices_and_prisms::p5..p8 (M11 gate G6, release only).
# high_order::open_ended_ranges_launch (p = 9 and 10; release only, M9h review) is in no shard:
# like p = 5-8 it runs on Metal, CUDA and the local CPU runtime, not in hosted CI.
# The options (for example --release --features tetraloma-testing/vulkan) go to every cargo test.
# With TETRALOMA_SHARD_LIST=1 the shards list their tests instead of running them
# (libtest's --list; scripts/check-ci-shards.sh checks that they cover the suite).
set -eu
set -o pipefail
SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
cd "$(dirname "$SCRIPT_PATH")/.."

usage() {
    sed -n '2p' "$SCRIPT_PATH" | sed 's/^# //' >&2
    exit 2
}
shards=${1:-}
shards=${shards//,/ }
[ -n "$shards" ] || usage
for k in $shards; do
    case $k in
    [1-9] | 1[01] | n | ui | h[5-8]) ;;
    *) usage ;;
    esac
done
shift

# The tests of shard n, which the other shards leave out.
nightly=()
skip_nightly=()
while IFS= read -r t; do
    nightly+=("$t")
    skip_nightly+=(--skip "$t")
done < <(awk -F' *[|] *' '$1 == "tetraloma" && $2 == "integration" { print $3 }' scripts/ci-nightly-tests.txt)
[ "${#nightly[@]}" -gt 0 ] || { echo "ci-tetraloma-shard.sh: scripts/ci-nightly-tests.txt lists no test" >&2; exit 1; }

gmi=(
    [1]="global_mesh_identical_subset::ranks_5 global_mesh_identical_subset::ranks_6"
    [2]="global_mesh_identical_subset::ranks_7 global_mesh_identical::ranks_1"
)
# M9h's tests, one per degree (`<test>::p<p>`), and those at p = 1-4 of each shard.
sizes=high_order_invariance::vector_size_invariance
tiles=high_order_invariance::tile_invariance
twice=high_order_invariance::two_runs_are_bitwise_identical
factors=high_order::factors_match_host_reference
pull_back=high_order::pull_back_recovers_reference_points
parallel=parallel_threads::high_order_parallel_invariance
# The vector sizes and tiles have a test per group of meshes and precision too (#440):
# `<test>::<part>::p<p>`. The shards take all parts of a degree, and the vector sizes on large meshes
# (from p = 3) with the other vector sizes.
large=high_order_invariance::large_vector_size_invariance
# tests_of <test>::p<p>...: the names of these tests, with every part of those that have parts.
tests_of() {
    local t p group
    for t in "$@"; do
        p=${t##*::}
        case ${t%::*} in
        "$sizes" | "$tiles")
            for group in flat surfaces surface_normals solids hexahedra; do
                echo "${t%::*}::${group}_f32::$p ${t%::*}::${group}_f64::$p"
            done
            if [[ $t == "$sizes"::* && $p != p[12] ]]; then
                echo "$large::boxes_f32::$p $large::boxes_f64::$p"
            fi
            ;;
        *) echo "$t" ;;
        esac
    done
}
ho_tests=("$sizes" "$tiles" "$twice" "$factors" "$pull_back" "$parallel")
gll_high_order=high_order::gll_simplices_and_prisms
open_ended=high_order::open_ended_ranges_launch
ho=(
    [2]="$sizes::p1"
    [3]="$sizes::p2 $tiles::p1 $tiles::p2 $twice::p1 $twice::p2"
    [6]="$factors::p1 $factors::p2 $factors::p3 $factors::p4 $pull_back::p1 $pull_back::p2"
    [8]="$sizes::p4"
    [9]="$parallel::p2 $parallel::p3 $tiles::p3 $tiles::p4"
    [10]="$twice::p3 $twice::p4 $pull_back::p3 $pull_back::p4"
    [11]="$sizes::p3"
)
# The modules of shards 4, 7 and 10.
named=(io_threads gmsh parallel_threads submesh_threads submesh orient_threads)
run() {
    echo "+ cargo test -p tetraloma $*"
    if [ -z "${TETRALOMA_SHARD_LIST:-}" ]; then
        cargo test -p tetraloma "$@"
        return
    fi
    # Listing mode (scripts/check-ci-shards.sh): the tests this call would run, one per line.
    case " $* " in
    *" -- "*) cargo test -p tetraloma "$@" --list --format terse ;;
    *) cargo test -p tetraloma "$@" -- --list --format terse ;;
    esac
}
for k in $shards; do
    # This shard's M9h tests (bash 3.2: no empty arrays under set -u), split into words.
    mine=()
    # shellcheck disable=SC2086,SC2207 # the names hold no spaces or glob characters
    [[ $k != [1-9]* ]] || mine=($(tests_of ${ho[k]:-}))
    case $k in
    1 | 2)
        exact=()
        for t in ${gmi[$k]}; do exact+=("io_threads::$t"); done
        run "$@" --test integration -- --exact "${exact[@]}" ${mine[@]+"${mine[@]}"}
        ;;
    4)
        run "$@" --test integration -- io_threads:: gmsh:: parallel_threads:: \
            --skip io_threads::global_mesh_identical --skip "$parallel" "${skip_nightly[@]}"
        ;;
    5)
        run "$@" --doc
        ;;
    6)
        skip=()
        for m in "${named[@]}"; do skip+=(--skip "$m::"); done
        skip+=(--skip "$open_ended" --skip "$gll_high_order")
        # Every M9h test but this shard's (none of the nightly tests is in these modules).
        for t in "${ho_tests[@]}"; do
            for p in 1 2 3 4 5 6 7 8; do
                for name in $(tests_of "$t::p$p"); do
                    [[ " ${mine[*]-} " == *" $name "* ]] || skip+=(--skip "$name")
                done
            done
        done
        run "$@" --lib
        run "$@" --test integration -- "${skip[@]}"
        ;;
    7)
        run "$@" --test integration -- submesh_threads:: orient_threads:: "${skip_nightly[@]}"
        ;;
    3 | 8 | 9 | 11)
        run "$@" --test integration -- --exact ${mine[@]+"${mine[@]}"}
        ;;
    10)
        run "$@" --test integration -- submesh:: ${mine[@]+"${mine[@]}"}
        ;;
    n)
        run "$@" --test integration -- --exact "${nightly[@]}"
        ;;
    ui)
        run "$@" --test compile
        ;;
    h[5-8])
        names=()
        for t in "${ho_tests[@]}"; do
            for name in $(tests_of "$t::p${k#h}"); do names+=("$name"); done
        done
        names+=("$gll_high_order::p${k#h}")
        run "$@" --test integration -- --exact "${names[@]}"
        ;;
    esac
done
