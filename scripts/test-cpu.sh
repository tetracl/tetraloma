#!/usr/bin/env bash
# Runs workspace CPU-runtime tests without CubeCL C14 thread-oversubscription collapse
# (ADR-0073; used on the local Mac and in hosted Linux CI `ci/cpu`):
#   - host-only crates (no `cubecl` or `cubecl-*` in their resolved dependency graph) run at
#     default libtest parallelism;
#   - CubeCL-dependent crates run with `--test-threads=${TETRALOMA_CPU_TEST_THREADS:-1}`.
#   - Under remote-dev.sh, eligible Linux test binaries use up to four disjoint
#     groups of four cores with one libtest thread per group (cpu-processes.py).
# (On Locust aarch64, `--test-threads=1` previously hit C17, now worked around via `client.sync()`.)
#
# Usage: scripts/test-cpu.sh [--dry-run] [--with-rdeps] [--print-cubecl]
#                            ([-p CRATE]... | [--exclude CRATE]...) [CARGO-TEST-ARGS...] [-- LIBTEST-ARGS...]
#   -p / --package CRATE  limit the run to the named workspace crate(s) (repeat per crate); default: whole workspace.
#   --exclude CRATE       exclude a workspace crate from a whole-workspace run (repeat per crate, e.g.
#                         `--exclude tetraloma --exclude tetraloma-geometry`; incompatible with -p).
#   --with-rdeps          expand `-p` crates to transitive reverse workspace deps (default-feature graph).
#   --print-cubecl        print `-p CRATE` args for the selected CubeCL crates on stdout and exit.
#   --dry-run             print the commands without running cargo test.
#
# Notes:
#   - Rejects `--workspace`, `--all`, attached `-pCRATE`, and `-- --test-threads`.
#   - Package-qualified `--features pkg/feat` or `--test NAME` require matching `-p CRATE`.
#   - Set `TETRALOMA_CPU_TEST_THREADS` (default: 1) to change CubeCL libtest thread count.
set -euo pipefail

script_path="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$script_path")/.."

dry_run=0
with_rdeps=0
print_cubecl=0
packages=()
excludes=()
cargo_args=()
libtest_args=()
after_sep=0

while [[ $# -gt 0 ]]; do
    if [[ $after_sep -eq 1 ]]; then
        case "$1" in
            --test-threads | --test-threads=*)
                echo "test-cpu.sh: set TETRALOMA_CPU_TEST_THREADS instead of passing '$1'" >&2
                exit 2
                ;;
        esac
        libtest_args+=("$1")
        shift
        continue
    fi
    case "$1" in
        --dry-run)
            dry_run=1
            shift
            ;;
        --with-rdeps)
            with_rdeps=1
            shift
            ;;
        --print-cubecl)
            print_cubecl=1
            shift
            ;;
        -p | --package)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "test-cpu.sh: $1 requires a crate name" >&2
                exit 2
            fi
            packages+=("$2")
            shift 2
            ;;
        --package=*)
            pkg=${1#--package=}
            if [[ -z "$pkg" ]]; then
                echo "test-cpu.sh: --package requires a crate name" >&2
                exit 2
            fi
            packages+=("$pkg")
            shift
            ;;
        -p*)
            echo "test-cpu.sh: use '-p CRATE' with a space, not '$1'" >&2
            exit 2
            ;;
        --exclude)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "test-cpu.sh: --exclude requires a crate name" >&2
                exit 2
            fi
            excludes+=("$2")
            shift 2
            ;;
        --exclude=*)
            exc=${1#--exclude=}
            if [[ -z "$exc" ]]; then
                echo "test-cpu.sh: --exclude requires a crate name" >&2
                exit 2
            fi
            excludes+=("$exc")
            shift
            ;;
        --workspace | --all)
            echo "test-cpu.sh: '$1' is not supported (omit -p for the whole workspace, optionally with --exclude)" >&2
            exit 2
            ;;
        --)
            after_sep=1
            shift
            ;;
        -h | --help)
            sed -n '1d; /^#/!q; p' "$script_path" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            cargo_args+=("$1")
            shift
            ;;
    esac
done

if [[ $with_rdeps -eq 1 && ${#packages[@]} -eq 0 ]]; then
    echo "test-cpu.sh: --with-rdeps requires at least one -p CRATE" >&2
    exit 2
fi

if [[ ${#excludes[@]} -gt 0 && ${#packages[@]} -gt 0 ]]; then
    echo "test-cpu.sh: --exclude cannot be combined with -p/--package" >&2
    exit 2
fi

if [[ $print_cubecl -eq 0 && -n "${TETRALOMA_TEST_DEVICE:-}" && "${TETRALOMA_TEST_DEVICE}" != "cpu" ]]; then
    echo "test-cpu.sh: CPU-runtime script called with TETRALOMA_TEST_DEVICE=${TETRALOMA_TEST_DEVICE} (unset it or set it to cpu)" >&2
    exit 2
fi

threads=${TETRALOMA_CPU_TEST_THREADS:-1}
if ! [[ "$threads" =~ ^[1-9][0-9]*$ ]]; then
    echo "test-cpu.sh: TETRALOMA_CPU_TEST_THREADS must be a positive integer, got '$threads'" >&2
    exit 2
fi

# Classify selected workspace members into host-only vs CubeCL-dependent via reverse BFS from all
# `cubecl` / `cubecl-*` packages in the default-feature resolved graph (cycle-safe, order-independent).
classified=$(cargo metadata --format-version 1 | python3 -I -c '
from collections import deque
import json, sys

meta = json.load(sys.stdin)
members = set(meta["workspace_members"])
pkgs = {p["id"]: p for p in meta["packages"]}
nodes = {n["id"]: n["dependencies"] for n in meta["resolve"]["nodes"]}

with_rdeps = sys.argv[1] == "1"
num_pkg = int(sys.argv[2])
requested = sys.argv[3 : 3 + num_pkg]
excluded = sys.argv[3 + num_pkg :]

# Build reverse dependency edges over the resolved graph.
rdeps = {pid: [] for pid in nodes}
for pid, deps in nodes.items():
    for dep in deps:
        if dep in rdeps:
            rdeps[dep].append(pid)

# Reverse BFS from every cubecl / cubecl-* package to find every package that reaches CubeCL.
reaches_cubecl = set()
queue = deque()
for pid in nodes:
    name = pkgs[pid]["name"]
    if name == "cubecl" or name.startswith("cubecl-"):
        reaches_cubecl.add(pid)
        queue.append(pid)
while queue:
    cur = queue.popleft()
    for parent in rdeps.get(cur, ()):
        if parent not in reaches_cubecl:
            reaches_cubecl.add(parent)
            queue.append(parent)

by_name = {pkgs[pid]["name"]: pid for pid in members}
if requested:
    selected_ids = set()
    for name in requested:
        if name not in by_name:
            sys.stderr.write(f"test-cpu.sh: unknown workspace crate: {name}\n")
            sys.exit(2)
        selected_ids.add(by_name[name])
    if with_rdeps:
        q = deque(selected_ids)
        while q:
            cur = q.popleft()
            for parent in rdeps.get(cur, ()):
                if parent in members and parent not in selected_ids:
                    selected_ids.add(parent)
                    q.append(parent)
    selected = sorted(pkgs[pid]["name"] for pid in selected_ids)
else:
    excluded_set = set()
    for name in excluded:
        if name not in by_name:
            sys.stderr.write(f"test-cpu.sh: unknown workspace crate: {name}\n")
            sys.exit(2)
        excluded_set.add(name)
    selected = sorted(name for name in by_name.keys() if name not in excluded_set)
    if not selected:
        sys.stderr.write("test-cpu.sh: --exclude excluded every workspace crate\n")
        sys.exit(2)

for name in selected:
    kind = "cubecl" if by_name[name] in reaches_cubecl else "host"
    print(f"{kind} {name}")
' "$with_rdeps" "${#packages[@]}" ${packages[@]+"${packages[@]}"} ${excludes[@]+"${excludes[@]}"})

host_crates=()
cubecl_crates=()
while IFS=' ' read -r kind name; do
    [[ -n "$kind" ]] || continue
    if [[ "$kind" == "host" ]]; then
        host_crates+=("$name")
    else
        cubecl_crates+=("$name")
    fi
done < <(printf '%s\n' "$classified")

if [[ ${#host_crates[@]} -eq 0 && ${#cubecl_crates[@]} -eq 0 ]]; then
    echo "test-cpu.sh: no workspace crates selected (classification output was empty or unreadable)" >&2
    exit 2
fi

if [[ $print_cubecl -eq 1 ]]; then
    out=()
    for c in ${cubecl_crates[@]+"${cubecl_crates[@]}"}; do
        out+=(-p "$c")
    done
    if [[ ${#out[@]} -gt 0 ]]; then
        printf '%s\n' "${out[*]}"
    fi
    exit 0
fi

no_fail_fast=0
for arg in ${cargo_args[@]+"${cargo_args[@]}"}; do
    if [[ "$arg" == "--no-fail-fast" ]]; then
        no_fail_fast=1
        break
    fi
done

run_cmd() {
    echo "+ $*" >&2
    if [[ $dry_run -eq 0 ]]; then
        "$@"
    fi
}

status=0
if [[ ${#host_crates[@]} -gt 0 ]]; then
    cmd=(cargo test)
    for c in "${host_crates[@]}"; do cmd+=(-p "$c"); done
    cmd+=(${cargo_args[@]+"${cargo_args[@]}"})
    if [[ ${#libtest_args[@]} -gt 0 ]]; then
        cmd+=(-- "${libtest_args[@]}")
    fi
    if run_cmd "${cmd[@]}"; then
        :
    else
        status=$?
        if [[ $no_fail_fast -eq 0 ]]; then
            exit "$status"
        fi
    fi
fi

if [[ ${#cubecl_crates[@]} -gt 0 ]]; then
    cmd=(cargo test)
    for c in "${cubecl_crates[@]}"; do cmd+=(-p "$c"); done
    cmd+=(${cargo_args[@]+"${cargo_args[@]}"})
    # A Cargo runner preserves the workspace feature union and test selection.
    # Keep local, filtered, custom-runner and non-default builds unchanged.
    if [[ ${TETRALOMA_REMOTE_CPU:-0} == 1 && $threads == 1 &&
          ${RUST_TEST_THREADS:-1} != 1 && $script_path != *[[:space:]]* &&
          ${#cargo_args[@]} == 0 && ${#libtest_args[@]} == 0 &&
          -z ${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER:-} ]]; then
        runner="python3 -I $(dirname "$script_path")/cpu-processes.py"
        # Preserve the default compile-only example targets. Restrict the
        # runner to test binaries, since rustdoc with a runner executes
        # merged doctests in-process instead of isolating them as usual.
        run_cmd "${cmd[@]}" --no-run || exit $?
        run_cmd env "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=$runner" \
            "${cmd[@]}" --tests -- --test-threads=1 || exit $?
        cmd+=(--doc)
    fi
    cmd+=(-- --test-threads="$threads" ${libtest_args[@]+"${libtest_args[@]}"})
    if run_cmd "${cmd[@]}"; then
        :
    else
        status=$?
    fi
fi

exit "$status"
