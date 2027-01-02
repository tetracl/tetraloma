#!/usr/bin/env bash
# The M15 function-evaluation sweep (docs/plans/M15.md, T7a & T8; ADR-0087) under a time limit
# per process: one `function_sweep` process per (cell, degree) with every applicable family and
# scalar type, so the meshes and spaces are built once per process, all writing to one JSON file
# with `--resume`. A process stopped by its limit is followed by one process per (family, type)
# without a record, each under the limit of one configuration; after a single-configuration
# timeout, `function_sweep --stopped-after` records the remaining configurations as
# `too slow to compile` or `too slow`.
#
# Usage: scripts/bench/function-sweep.sh --out FILE [--timeout SECONDS] [--bind COMMAND]
#            [--families LIST] [--cells LIST] [--degrees LIST] [--types LIST]
#            [-- FUNCTION_SWEEP_OPTIONS...]
#   --out: the JSON file of the records; an existing file is resumed.
#   --timeout: time limit of one (family, cell, degree, type) configuration in seconds
#       (default 1800); a (cell, degree) process gets it once per configuration it runs.
#   --bind: a command prefix for the sweep, e.g. 'numactl --physcpubind=0-19 --membind=0' on
#       one Kathleen socket (ADR-0020).
#   --families, --cells, --degrees, --types: comma-separated filters (defaults: all 5 M15
#       families, all 7 cells, protocol degrees 1,4,8 / pyramids 1,3 / DofTransform 2,4,8,
#       f32 and f64).
#   After `--`: further function_sweep options (--target, --sizes, --strategies, --skip,
#       --fallback-reason, --runs, ...), passed to every process.
#
# The backend is TETRALOMA_TEST_DEVICE (cpu by default), built with the matching tetraloma-testing
# feature. On CUDA (`TETRALOMA_TEST_DEVICE=cuda`), exports `CUDA_CACHE_DISABLE=1` so records
# capture first-use compile times with `kernel_cache: disabled`. Runs under bash 3.2 (macOS).
set -euo pipefail

cd "$(dirname "$0")/../.."

die() {
    echo "function-sweep.sh: $*" >&2
    exit 2
}

families=FunctionGather,DofTransform,FunctionEval,FunctionEvalComplex,FunctionAccumulate
cells=Interval,Triangle,Quadrilateral,Tetrahedron,Hexahedron,Prism,Pyramid
degrees=""
types=f32,f64
time_limit=1800
bind=""
out=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --)
            shift
            break
            ;;
        --families | --cells | --degrees | --types | --timeout | --bind | --out)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case $1 in
                --families) families=$2 ;;
                --cells) cells=$2 ;;
                --degrees) degrees=$2 ;;
                --types) types=$2 ;;
                --timeout) time_limit=$2 ;;
                --bind) bind=$2 ;;
                --out) out=$2 ;;
            esac
            shift 2
            ;;
        *) die "unknown option $1" ;;
    esac
done
[[ -n "$out" ]] || die "--out FILE is required"
[[ "$time_limit" =~ ^[1-9][0-9]*$ ]] || die "--timeout '$time_limit' is not a positive integer"
command -v timeout >/dev/null || die "timeout not found"

device=${TETRALOMA_TEST_DEVICE:-cpu}
case $device in
    cpu | native-cpu) features=() ;;
    cuda | metal-native | metal | vulkan) features=(--features "tetraloma-testing/$device") ;;
    *) die "TETRALOMA_TEST_DEVICE '$device' is not cpu, native-cpu, cuda, metal-native, metal or vulkan" ;;
esac
if [[ $device == cuda ]]; then
    export CUDA_CACHE_DISABLE=1
fi
if [[ -n "${TETRALOMA_HPC_COMMIT:-}" && -z "${TETRALOMA_BENCH_COMMIT:-}" ]]; then
    [[ "${TETRALOMA_HPC_DIRTY:-}" == no ]] || die "the job's tree is dirty; record a clean commit"
    export TETRALOMA_BENCH_COMMIT=$TETRALOMA_HPC_COMMIT
fi

cargo build --release -p tetraloma-bench --bin function_sweep ${features[@]+"${features[@]}"}
bin=${CARGO_TARGET_DIR:-target}/release/function_sweep
[[ -x "$bin" ]] || die "$bin not built"
mkdir -p "$(dirname "$out")"
logs=${out%.json}.logs
mkdir -p "$logs"

IFS=, read -r -a family_list <<<"$families"
IFS=, read -r -a cell_list <<<"$cells"
IFS=, read -r -a type_list <<<"$types"
explicit_degrees=0
if [[ -n "$degrees" ]]; then
    explicit_degrees=1
    IFS=, read -r -a degree_list <<<"$degrees"
else
    degree_list=(1 2 3 4 8)
fi

family_runs_at() {
    local fam=$1 cell=$2 deg=$3
    if [[ $fam == DofTransform ]]; then
        [[ $cell == Tetrahedron ]] || return 1
        if [[ $explicit_degrees -eq 1 ]]; then
            [[ $deg -ge 2 && $deg -le 8 ]]
        else
            [[ $deg -eq 2 || $deg -eq 4 || $deg -eq 8 ]]
        fi
        return $?
    fi
    if [[ $cell == Pyramid ]]; then
        if [[ $explicit_degrees -eq 1 ]]; then
            [[ $deg -ge 1 && $deg -le 3 ]]
        else
            [[ $deg -eq 1 || $deg -eq 3 ]]
        fi
        return $?
    fi
    if [[ $explicit_degrees -eq 1 ]]; then
        [[ $deg -ge 1 && $deg -le 8 ]]
    else
        [[ $deg -eq 1 || $deg -eq 4 || $deg -eq 8 ]]
    fi
}

groups=()
for cell in "${cell_list[@]}"; do
    for degree in "${degree_list[@]}"; do
        configs=()
        for family in "${family_list[@]}"; do
            family_runs_at "$family" "$cell" "$degree" || continue
            for type in "${type_list[@]}"; do
                configs+=("$family:$type")
            done
        done
        [[ ${#configs[@]} -eq 0 ]] || groups+=("$cell $degree ${configs[*]}")
    done
done

# run <limit> <log> <filters...>: one function_sweep process under <limit> seconds; sets rc.
run() {
    local limit=$1 log=$2
    shift 2
    rc=0
    # shellcheck disable=SC2086 # $bind is a command prefix
    timeout -k 30 "$limit" $bind "$bin" "$@" "${options[@]+"${options[@]}"}" --out "$out" \
        --resume 2> >(tee "$log" >&2) || rc=$?
}

options=("$@")
processes=0
stopped=0
failed=0
for i in "${!groups[@]}"; do
    read -r cell degree configs <<<"${groups[$i]}"
    read -r -a configs <<<"$configs"
    group_families=$(printf '%s\n' "${configs[@]%%:*}" | awk '!seen[$0]++' | paste -sd, -)
    group_types=$(printf '%s\n' "${configs[@]##*:}" | awk '!seen[$0]++' | paste -sd, -)
    limit=$((time_limit * ${#configs[@]}))
    group=$cell-p$degree
    echo "[$((i + 1))/${#groups[@]}] $cell p=$degree, ${#configs[@]} configurations ($SECONDS s)"
    processes=$((processes + 1))
    run "$limit" "$logs/$group.log" --families "$group_families" --cells "$cell" \
        --degrees "$degree" --types "$group_types"
    if [[ $rc -eq 0 ]]; then
        rm -f "$logs/$group.log"
        continue
    fi
    if [[ $rc -eq 124 || $rc -eq 137 ]]; then
        echo "$group: stopped after $limit s; the rest one configuration a process"
        stopped=$((stopped + 1))
    else
        echo "$group: function_sweep exited with $rc (log $logs/$group.log);" \
            "the rest one configuration a process"
        failed=$((failed + 1))
    fi
    for config in "${configs[@]}"; do
        family=${config%%:*}
        type=${config##*:}
        cfg=$family-$cell-p$degree-$type
        filters=(--families "$family" --cells "$cell" --degrees "$degree" --types "$type")
        processes=$((processes + 1))
        run "$time_limit" "$logs/$cfg.log" "${filters[@]}"
        if [[ $rc -eq 124 || $rc -eq 137 ]]; then
            echo "$cfg: stopped after $time_limit s"
            stopped=$((stopped + 1))
            "$bin" "${filters[@]}" "${options[@]+"${options[@]}"}" --out "$out" \
                --stopped-after "$time_limit" ||
                die "$cfg: cannot record the stopped configurations"
        elif [[ $rc -ne 0 ]]; then
            echo "$cfg: function_sweep exited with $rc (log $logs/$cfg.log)"
            failed=$((failed + 1))
        else
            rm -f "$logs/$cfg.log"
        fi
    done
done
echo "function-sweep.sh: ${#groups[@]} (cell, degree) groups in $processes processes," \
    "$stopped stopped, $failed failed; records in $out"
[[ $failed -eq 0 ]] || exit 1
