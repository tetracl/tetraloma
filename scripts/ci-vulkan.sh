#!/usr/bin/env bash
# Minimum-acceptable hosted CI Vulkan test suite (ADR-0094).
#
# Runs a single representative suite under Mesa lavapipe (TETRALOMA_TEST_DEVICE=vulkan)
# covering every GPU kernel family (device primitives, scatterer, topology, geometry factors &
# GLL->equispaced, graph coarsening, function spaces/dofmaps/evaluation/integration, mesh
# construction/submesh/pull-back/orient, and serial book examples) without host-only crates,
# proptests, multi-rank ThreadComm loops, or full high-degree sweeps.
#
# Usage:
#   scripts/ci-vulkan.sh [--list] [cargo test option]...
#
# Options:
#   --list   list matched tests per filter and fail if any filter matches zero tests (no execution)
#
# Additional arguments (for example `--release`) are forwarded to every `cargo test` invocation.
set -eu
set -o pipefail

cd "$(dirname "$0")/.."

LIST_ONLY=0
CARGO_OPTS=()
while [ $# -gt 0 ]; do
    case $1 in
        --list)
            LIST_ONLY=1
            shift
            ;;
        -h | --help)
            sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            CARGO_OPTS+=("$1")
            shift
            ;;
    esac
done

if [ "$LIST_ONLY" -eq 0 ]; then
    if [ -n "${TETRALOMA_TEST_DEVICE:-}" ] && [ "$TETRALOMA_TEST_DEVICE" != "vulkan" ]; then
        echo "ci-vulkan.sh: TETRALOMA_TEST_DEVICE must be 'vulkan' (got '$TETRALOMA_TEST_DEVICE')" >&2
        exit 2
    fi
    export TETRALOMA_TEST_DEVICE=vulkan
fi

TOTAL_MATCHED=0

# run_suite <crate> <vulkan-feature> <target-flag> <target-arg> [filters...]
# Note: when <target-arg> is "-", <target-flag> is a single flag such as --lib; otherwise two args.
run_suite() {
    local crate=$1 feat=$2 tflag=$3 targ=$4
    shift 4
    local base_cmd=(cargo test -p "$crate")
    if [ "$LIST_ONLY" -eq 0 ]; then
        base_cmd+=(--features "$feat")
    fi
    if [ "${#CARGO_OPTS[@]}" -gt 0 ]; then
        base_cmd+=("${CARGO_OPTS[@]}")
    fi
    if [ "$targ" = "-" ]; then
        base_cmd+=("$tflag")
    else
        base_cmd+=("$tflag" "$targ")
    fi

    # Verify every filter matches at least one test so renamed tests never silently drop coverage.
    local filter listing count
    if [ $# -eq 0 ]; then
        listing=$("${base_cmd[@]}" -- --list --format terse)
        count=$(printf '%s\n' "$listing" | grep -c ': test$' || true)
        if [ "$count" -eq 0 ]; then
            echo "ci-vulkan.sh: FAIL: $crate ($tflag $targ) matched 0 tests" >&2
            exit 1
        fi
        printf 'ci-vulkan.sh: %s (%s): %d test(s)\n' "$crate" "${targ#-}" "$count" >&2
        TOTAL_MATCHED=$((TOTAL_MATCHED + count))
    else
        for filter in "$@"; do
            listing=$("${base_cmd[@]}" -- "$filter" --list --format terse)
            count=$(printf '%s\n' "$listing" | grep -c ': test$' || true)
            if [ "$count" -eq 0 ]; then
                echo "ci-vulkan.sh: FAIL: $crate filter '$filter' matched 0 tests" >&2
                exit 1
            fi
            printf 'ci-vulkan.sh: %s [%s]: %d test(s)\n' "$crate" "$filter" "$count" >&2
            TOTAL_MATCHED=$((TOTAL_MATCHED + count))
        done
    fi

    if [ "$LIST_ONLY" -eq 1 ]; then
        return 0
    fi

    echo "+ ${base_cmd[*]} -- $*" >&2
    if [ $# -eq 0 ]; then
        "${base_cmd[@]}"
    else
        "${base_cmd[@]}" -- "$@"
    fi
}

# 1. Foundation primitives (10^6 elements) + Scatterer forward/reverse (~6.5 s on lavapipe)
run_suite tetraloma-foundation-tests tetraloma-testing-base/vulkan --test integration

# 2. Device primitive determinism (all 12 primitives) + buffer limits & f64 capability (~25 s)
run_suite tetraloma-device tetraloma-testing-base/vulkan --test integration \
    determinism:: \
    buffer_limits::

# 3. Device graph coarsening (matching, two-hop, contraction, quality, launch plans; ~7.5 s)
run_suite tetraloma-graph tetraloma-testing-base/vulkan --test integration

# 4. Topology entity creation, connectivity and permutation info (~10 s)
run_suite tetraloma-topology tetraloma-testing/vulkan --test integration \
    entities::entities_match_the_host_reference \
    permutation::fixture_permutations_on_both_id_paths

# 5. Geometry E-vectors, factors (X, J, K, det J, facet normals, measure) and GLL->equispaced (~20 s)
run_suite tetraloma-geometry tetraloma-testing/vulkan --test integration \
    factors:: \
    equispaced::

# 6. Function spaces, dofmaps, folded signs, eval, complex eval, eval_at, facets and integrate_basis (~50 s)
run_suite tetraloma-function tetraloma-testing/vulkan --test integration \
    dofmap::continuous_lagrange_dofs_agree_at_physical_interpolation_points \
    dofmap::continuous_signs_dense_determinism_and_empty_blocks \
    eval::geometry_view_matches_physical_points_minus_origin \
    eval::evaluate_at_matches_evaluate_and_is_deterministic \
    eval::complex_evaluate_matches_real_and_imag_bitwise \
    eval::evaluate_facets_matches_host_reference_and_rejects_missing_cell
run_suite tetraloma-function tetraloma-testing/vulkan --lib - \
    integrate::tests::integrate_basis_loops_vector_size_invariance

# 7. End-to-end mesh construction, topology counts, volume, boundary submesh, pull-back and orient (~40 s)
run_suite tetraloma tetraloma-testing/vulkan --test integration \
    topology_counts:: \
    unit_volume:: \
    submesh::ball_boundary_normals_point_outward \
    pull_back::recovers_reference_points \
    orient::outward_recovers_flipped_sphere

# 8. Serial book examples end-to-end (incl. custom_kernel, VTK/Gmsh output; ~6.5 s)
run_suite tetraloma-examples tetraloma-testing/vulkan --test examples

printf 'ci-vulkan.sh: ok (%d tests across 8 device suites)\n' "$TOTAL_MATCHED" >&2
