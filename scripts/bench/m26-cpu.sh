#!/usr/bin/env bash
# The CPU records of M26 (docs/plans/M26.md, T2; ADR-0106), one stage per call, each writing
# `m26-cpu-*-<target>*.json` into the output directory.
#
# Usage: scripts/bench/m26-cpu.sh STAGE --target NAME [--out-dir DIR] [--policy FILE]
#            [--seeds LIST] [-- SWEEP_OPTIONS...]
#        scripts/bench/m26-cpu.sh annotate RESULTS_DIR FILE...
#   STAGE:
#     vector           the native vector grid, two processes (seeds 1 and 2)
#     cubecl-vector    every kind on CubeCL CPU at its own policy
#     degree           native degree families: `loops` and `sumfact` where both are candidates,
#                      `loops` elsewhere; needs --policy
#     cubecl-degree    the same families on CubeCL CPU at its own policies
#     function         native function families; needs --policy
#     cubecl-function  the same families on CubeCL CPU
#   --target: m3max, locust, kathleen, or avx512-vm for trials.
#   --out-dir: default the job's results directory in a scripts/hpc job, else target/m26.
#   --policy: the vector policy decided from the vector records, for the native stages.
#   --seeds: the processes of the vector stage, default "1 2"; one job may run one of them.
#   After `--`: further options of the sweep (a filter for a trial run).
#   annotate: after a scripts/hpc job has been fetched, adds the runner's node-load snapshots of
#       its RESULTS_DIR to the records in the FILEs that this job wrote.
#
# On Kathleen every process is bound to one socket (ADR-0020). In a scripts/hpc job on a clean
# tree the records carry the job's commit. A sweep resumes an existing file, except the vector
# stages. Runs under bash 3.2 (macOS).
set -euo pipefail

cd "$(dirname "$0")/../.."

die() {
    echo "m26-cpu.sh: $*" >&2
    exit 2
}

stage=${1:-}
[[ -n "$stage" ]] || die "a stage is required"
shift
bins=${CARGO_TARGET_DIR:-target}/release

if [[ $stage == annotate ]]; then
    [[ $# -ge 2 ]] || die "usage: annotate RESULTS_DIR FILE..."
    results=$1
    shift
    cargo build --release -p tetraloma-bench --bins
    for file in "$@"; do
        sweep=${file##*/}
        sweep=${sweep#m26-cpu-}
        sweep=${sweep#cubecl-}
        "$bins/${sweep%%-*}_sweep" annotate --node-load "$results" "$file"
    done
    exit 0
fi

target=""
out_dir=""
policy=""
seeds="1 2"
while [[ $# -gt 0 ]]; do
    case $1 in
        --)
            shift
            break
            ;;
        --target | --out-dir | --policy | --seeds)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case $1 in
                --target) target=$2 ;;
                --out-dir) out_dir=$2 ;;
                --policy) policy=$2 ;;
                --seeds) seeds=$2 ;;
            esac
            shift 2
            ;;
        *) die "unknown option $1" ;;
    esac
done
[[ -n "$target" ]] || die "--target NAME is required"
if [[ -z "$out_dir" ]]; then
    if [[ -n "${TETRALOMA_MPI_TEST_DIR:-}" ]]; then
        out_dir=$(dirname "$TETRALOMA_MPI_TEST_DIR")
    else
        out_dir=target/m26
    fi
fi
bind=()
if [[ $target == kathleen ]]; then
    bind=(numactl --physcpubind=0-19 --membind=0)
fi
if [[ -n "${TETRALOMA_HPC_COMMIT:-}" && -z "${TETRALOMA_BENCH_COMMIT:-}" ]]; then
    [[ "${TETRALOMA_HPC_DIRTY:-}" == no ]] || die "the job's tree is dirty; record a clean commit"
    export TETRALOMA_BENCH_COMMIT=$TETRALOMA_HPC_COMMIT
fi

case $stage in
    vector | degree | function) export TETRALOMA_TEST_DEVICE=native-cpu ;;
    cubecl-vector | cubecl-degree | cubecl-function) export TETRALOMA_TEST_DEVICE=cpu ;;
    *) die "unknown stage $stage" ;;
esac
under=()
case $stage in
    degree | function)
        [[ -f "$policy" ]] || die "$stage needs --policy FILE"
        under=(--vector-policy "$policy")
        ;;
    *) [[ -z "$policy" ]] || die "$stage runs at the live policy" ;;
esac

cargo build --release -p tetraloma-bench --bins
mkdir -p "$out_dir"
file=$out_dir/m26-cpu-$stage-$target
start=$SECONDS
echo "$stage on $target: $(uptime)"

# run BINARY OPTIONS...: one process of a sweep.
run() {
    local bin=$1
    shift
    ${bind[@]+"${bind[@]}"} "$bins/$bin" --target "$target" "$@"
    echo "$stage: $((SECONDS - start)) s, $(uptime)"
}

families=EVector,Points,Jacobian,DetJ,Pinv,Normals,FacetNormals,PullBack
degree=(--node-families equispaced --sizes 1000000 --runs 5 --iterations 9 --resume
    --out "$file.json" ${under[@]+"${under[@]}"})

# alone STRATEGY OPTIONS...: every degree family with one strategy. FacetNormals on intervals in
# f32 at p = 8 takes 10^5 points: 10^6 exceed the resolution of f32 (ADR-0063).
alone() {
    local strategy=$1
    shift
    run degree_sweep "${degree[@]}" --strategies "$strategy" --degrees 1,4,8 \
        --cells Triangle,Quadrilateral,Tetrahedron,Hexahedron,Prism --families "$families" "$@"
    run degree_sweep "${degree[@]}" --strategies "$strategy" --degrees 1,3 --cells Pyramid \
        --families "$families" "$@"
    run degree_sweep "${degree[@]}" --strategies "$strategy" --degrees 1,4,8 --cells Interval \
        --families "${families/FacetNormals,/}" "$@"
    local facets=(--strategies "$strategy" --cells Interval --families FacetNormals)
    run degree_sweep "${degree[@]}" "${facets[@]}" --degrees 1,4 "$@"
    run degree_sweep "${degree[@]}" "${facets[@]}" --degrees 8 --types f64 "$@"
    run degree_sweep "${degree[@]}" "${facets[@]}" --degrees 8 --types f32 --sizes 100000 "$@"
}

case $stage in
    vector)
        for seed in $seeds; do
            run vector_sweep --grid --seed "$seed" --out "$file-s$seed.json" "$@"
        done
        ;;
    cubecl-vector) run vector_sweep --policy --out "$file.json" "$@" ;;
    degree)
        # `sumfact` against `loops`, interleaved, where it is a candidate; then `loops` alone.
        # shellcheck disable=SC2054 # the commas belong to the option values
        both=(--strategies loops,sumfact --interleave --degrees 1,2,3,4,5,6,7,8)
        run degree_sweep "${degree[@]}" "${both[@]}" --cells Quadrilateral \
            --families Points,Jacobian,DetJ,Pinv,Normals,FacetNormals,PullBack "$@"
        run degree_sweep "${degree[@]}" "${both[@]}" --cells Hexahedron,Prism \
            --families Points,Jacobian,DetJ,Pinv,FacetNormals,PullBack "$@"
        alone loops "$@"
        ;;
    cubecl-degree) alone policy "$@" ;;
    function)
        run function_sweep --strategies loops --sizes 1000000 --runs 5 --resume \
            --out "$file.json" "${under[@]}" "$@"
        ;;
    cubecl-function)
        run function_sweep --policy --sizes 1000000 --runs 5 --resume \
            --out "$file.json" "$@"
        ;;
esac
