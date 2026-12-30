#!/usr/bin/env bash
# Minimum-acceptable hosted CI Vulkan test suite (ADR-0094).
#
# Runs a single representative suite under Mesa lavapipe (TETRALOMA_TEST_DEVICE=vulkan)
# covering every GPU kernel family (SPIR-V backend guard and M0 elementwise add, device primitives,
# release-only gather/scatter safety checks, foundation 1-4 rank ThreadComm scatterer, topology,
# geometry factors & GLL->equispaced, graph coarsening & host-checked quality, function
# spaces/dofmaps/evaluation/integration, the strategies and cooperative trees that only GPUs run,
# failed launches (taint_buffer), mesh construction/submesh/pull-back/orient, and serial book
# examples) without host-only crates, proptests, broader mesh/function multi-rank ThreadComm
# sweeps, or full high-degree sweeps.
#
# Usage:
#   scripts/ci-vulkan.sh [--list [--gpu FEATURE]] [cargo test option]...
#
# Options:
#   --list              list matched runnable (non-ignored) test names per filter and fail if any
#                       filter has zero runnable tests (no execution)
#   --gpu FEATURE       with --list only, inspect the selection in a build with another GPU feature, on
#                       hosts without Vulkan (for example metal-native on macOS)
#
# Additional arguments (for example `--release`) are forwarded to every `cargo test` invocation.
set -eu
set -o pipefail
export LC_ALL=C

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
cd "$(dirname "$SCRIPT_PATH")/.."

LIST_ONLY=0
GPU=vulkan
IS_RELEASE=0
EXPECT_PROFILE=0
CARGO_OPTS=()
while [ $# -gt 0 ]; do
    if [ "$EXPECT_PROFILE" -eq 1 ]; then
        [ "$1" != "release" ] || IS_RELEASE=1
        EXPECT_PROFILE=0
        CARGO_OPTS+=("$1")
        shift
        continue
    fi
    case $1 in
        --list)
            LIST_ONLY=1
            shift
            ;;
        --gpu)
            [ $# -ge 2 ] || { echo "ci-vulkan.sh: --gpu needs a feature" >&2; exit 2; }
            GPU=$2
            shift 2
            ;;
        --release | -r)
            IS_RELEASE=1
            CARGO_OPTS+=("$1")
            shift
            ;;
        --profile)
            EXPECT_PROFILE=1
            CARGO_OPTS+=("$1")
            shift
            ;;
        --profile=release)
            IS_RELEASE=1
            CARGO_OPTS+=("$1")
            shift
            ;;
        -h | --help)
            sed -n '2,22p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            CARGO_OPTS+=("$1")
            shift
            ;;
    esac
done

if [ "$GPU" != vulkan ] && [ "$LIST_ONLY" -eq 0 ]; then
    echo "ci-vulkan.sh: --gpu may only be used with --list" >&2
    exit 2
fi

if [ "$LIST_ONLY" -eq 0 ]; then
    if [ -n "${TETRALOMA_TEST_DEVICE:-}" ] && [ "$TETRALOMA_TEST_DEVICE" != "vulkan" ]; then
        echo "ci-vulkan.sh: TETRALOMA_TEST_DEVICE must be 'vulkan' (got '$TETRALOMA_TEST_DEVICE')" >&2
        exit 2
    fi
    export TETRALOMA_TEST_DEVICE=vulkan
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

TOTAL_MATCHED=0

# list_runnable <output-file> -- <cargo-test-cmd...> [-- <filter>]
# Writes sorted non-ignored test names to <output-file>; fails if cargo fails.
list_runnable() {
    local out=$1
    shift
    local all_raw ign_raw
    all_raw=$("$@" --list --format terse)
    ign_raw=$("$@" --ignored --list --format terse)
    printf '%s\n' "$all_raw" | awk '/: test$/ { sub(/: test$/, ""); print }' | sort >"$TMP/all"
    printf '%s\n' "$ign_raw" | awk '/: test$/ { sub(/: test$/, ""); print }' | sort >"$TMP/ign"
    comm -23 "$TMP/all" "$TMP/ign" >"$out"
}

# run_suite <crate> <vulkan-feature> <target-flag> <target-arg> [filters...]
# Note: when <target-arg> is "-", <target-flag> is a single flag such as --lib; otherwise two args.
run_suite() {
    local crate=$1 feat=$2 tflag=$3 targ=$4
    shift 4
    local base_cmd=(cargo test -p "$crate" --features "${feat%/*}/$GPU")
    if [ "${#CARGO_OPTS[@]}" -gt 0 ]; then
        base_cmd+=("${CARGO_OPTS[@]}")
    fi
    if [ "$targ" = "-" ]; then
        base_cmd+=("$tflag")
    else
        base_cmd+=("$tflag" "$targ")
    fi

    # Verify every filter has at least one runnable (non-ignored) test so renamed or ignored tests
    # never silently drop Vulkan coverage.
    local filter count
    if [ $# -eq 0 ]; then
        list_runnable "$TMP/run" "${base_cmd[@]}" --
        count=$(wc -l <"$TMP/run" | tr -d ' ')
        if [ "$count" -eq 0 ]; then
            echo "ci-vulkan.sh: FAIL: $crate ($tflag $targ) matched 0 runnable tests" >&2
            exit 1
        fi
        if [ "$LIST_ONLY" -eq 1 ]; then
            sed "s/^/$crate /" "$TMP/run"
        fi
        printf 'ci-vulkan.sh: %s (%s): %d runnable test(s)\n' "$crate" "${targ#-}" "$count" >&2
        TOTAL_MATCHED=$((TOTAL_MATCHED + count))
    else
        for filter in "$@"; do
            list_runnable "$TMP/run" "${base_cmd[@]}" -- "$filter"
            count=$(wc -l <"$TMP/run" | tr -d ' ')
            if [ "$count" -eq 0 ]; then
                echo "ci-vulkan.sh: FAIL: $crate filter '$filter' matched 0 runnable tests" >&2
                exit 1
            fi
            if [ "$LIST_ONLY" -eq 1 ]; then
                sed "s/^/$crate /" "$TMP/run"
            fi
            printf 'ci-vulkan.sh: %s [%s]: %d runnable test(s)\n' "$crate" "$filter" "$count" >&2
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

# 1. SPIR-V backend guard (catches wgpu<spirv> -> wgpu<wgsl> fallback) + M0 elementwise add (~1 s)
run_suite tetraloma-testing tetraloma-testing/vulkan --test integration \
    backend::test_client_matches_requested_backend \
    elementwise_add::elementwise_add_f32 \
    elementwise_add::elementwise_add_f64

# 1b. A tainted buffer reports the error of its failed launch, and the scatterer discards it (~1 s)
run_suite tetraloma-testing-base tetraloma-testing-base/vulkan --lib - \
    tests::taint_buffer_marks_target_without_poisoning_device
run_suite tetraloma-parallel tetraloma-testing-base/vulkan --lib - \
    scatterer::tests::deferred_errors::

# 2. Foundation primitives (10^6 elements) + 1-4 rank ThreadComm Scatterer forward/reverse (~6.5 s)
run_suite tetraloma-foundation-tests tetraloma-testing-base/vulkan --test integration \
    primitives::primitives_match_host_references_at_1e6 \
    scatter::scatter_matches_host_reference_on_thread_ranks

# 3. Device primitive determinism (all 12 primitives), buffer limits, group trees & release-only gather/scatter safety (~25 s)
DEVICE_FILTERS=(
    determinism::
    buffer_limits::
    group_tree::group_tree_is_independent_of_units_per_group
)
if [ "$IS_RELEASE" -eq 1 ]; then
    DEVICE_FILTERS+=(
        primitives_prop::gather_out_of_range_masks_to_zero
        primitives_prop::scatter_duplicate_is_memory_safe
    )
fi
run_suite tetraloma-device tetraloma-testing-base/vulkan --test integration "${DEVICE_FILTERS[@]}"

# 4. Device graph coarsening (matching, two-hop, contraction, launch plans) + host-checked quality (~8 s)
run_suite tetraloma-graph tetraloma-testing-base/vulkan --test integration
run_suite tetraloma-graph tetraloma-testing-base/vulkan --lib - \
    quality::tests::quality_empty_isolated_disconnected_and_weighted

# 5. Topology entity creation, connectivity and permutation info (~10 s)
run_suite tetraloma-topology tetraloma-testing/vulkan --test integration \
    entities::entities_match_the_host_reference \
    permutation::fixture_permutations_on_both_id_paths

# 6. Geometry E-vectors, factors (X, J, K, det J, facet normals, measure), GLL->equispaced, and the
# forced `shared` and `cooperative` strategies against the policy's kernels (~20 s and the strategies)
run_suite tetraloma-geometry tetraloma-testing/vulkan --test integration \
    factors:: \
    equispaced:: \
    strategy::record_strategies_shows_the_policy \
    strategy::gpu::forced_shared_matches_the_kernels_it_stages_for \
    strategy::gpu::forced_cooperative_is_independent_of_units_per_group

# 7. Function spaces, dofmaps, folded signs, eval, complex eval, eval_at, facets and integrate_basis (~110 s)
run_suite tetraloma-function tetraloma-testing/vulkan --test integration \
    dofmap::continuous_lagrange_dofs_agree_at_physical_interpolation_points \
    dofmap::continuous_signs_dense_determinism_and_empty_blocks \
    eval::geometry_view_matches_physical_points_minus_origin \
    eval::evaluate_at_matches_evaluate_and_is_deterministic \
    eval::complex_evaluate_matches_real_and_imag_bitwise \
    eval::evaluate_facets_matches_host_reference_and_rejects_missing_cell \
    strategies::record_strategies_tracks_actual_launches
run_suite tetraloma-function tetraloma-testing/vulkan --lib - \
    integrate::tests::integrate_basis_validation_flipped_and_multichunk \
    integrate::tests::gpu:: \
    eval::tests::gpu::

# 8. End-to-end mesh construction, topology counts, volume, boundary submesh, pull-back and orient (~40 s)
run_suite tetraloma tetraloma-testing/vulkan --test integration \
    topology_counts:: \
    unit_volume:: \
    submesh::ball_boundary_normals_point_outward \
    pull_back::recovers_reference_points \
    orient::outward_recovers_flipped_sphere

# 9. Serial book examples end-to-end (incl. custom_kernel, VTK/Gmsh output; ~6.5 s)
run_suite tetraloma-examples tetraloma-testing/vulkan --test examples

printf 'ci-vulkan.sh: ok (%d runnable tests across 9 device suites)\n' "$TOTAL_MATCHED" >&2
