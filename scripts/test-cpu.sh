#!/usr/bin/env bash
# Runs the workspace's tests on the native CPU backend (ADR-0073; used on the local Mac and in hosted
# Linux CI `ci/cpu`), at libtest's default parallelism: the tests of a process share its worker pool.
#
# Usage: scripts/test-cpu.sh [--dry-run] [--with-rdeps] [--print-cubecl]
#                            ([-p CRATE]... | [--exclude CRATE]...) [CARGO-TEST-ARGS...] [-- LIBTEST-ARGS...]
#   -p / --package CRATE  limit the run to the named workspace crate(s) (repeat per crate); default: whole workspace.
#   --exclude CRATE       exclude a workspace crate from a whole-workspace run (repeat per crate, e.g.
#                         `--exclude tetraloma --exclude tetraloma-geometry`; incompatible with -p).
#   --with-rdeps          expand `-p` crates to transitive reverse workspace deps (default-feature graph).
#   --print-cubecl        print `-p CRATE` args for the selected crates that depend on CubeCL (the ones with
#                         tests on a GPU) on stdout and exit.
#   --dry-run             print the commands without running cargo test.
#
# Notes:
#   - Rejects `--workspace`, `--all`, attached `-pCRATE`, and `-- --test-threads`.
#   - Package-qualified `--features pkg/feat` or `--test NAME` require matching `-p CRATE`.
#   - Set `TETRALOMA_CPU_TEST_THREADS` to limit the test threads.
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
            awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$script_path"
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

if [[ $print_cubecl -eq 0 ]]; then
    case "${TETRALOMA_TEST_DEVICE:-cpu}" in
        cpu | native-cpu) ;;
        *)
            echo "test-cpu.sh: expected cpu or native-cpu, got $TETRALOMA_TEST_DEVICE" >&2
            exit 2
            ;;
    esac
fi

threads=${TETRALOMA_CPU_TEST_THREADS:-}
if [[ -n "$threads" && ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
    echo "test-cpu.sh: TETRALOMA_CPU_TEST_THREADS must be a positive integer, got '$threads'" >&2
    exit 2
fi

# The selected workspace members, one a line; with --print-cubecl only those that reach a `cubecl` or
# `cubecl-*` package in the default-feature resolved graph.
selected=$(cargo metadata --format-version 1 | python3 -I -c '
from collections import deque
import json, sys

meta = json.load(sys.stdin)
members = set(meta["workspace_members"])
pkgs = {p["id"]: p for p in meta["packages"]}
nodes = {n["id"]: n["dependencies"] for n in meta["resolve"]["nodes"]}

with_rdeps = sys.argv[1] == "1"
only_cubecl = sys.argv[2] == "1"
num_pkg = int(sys.argv[3])
requested = sys.argv[4 : 4 + num_pkg]
excluded = sys.argv[4 + num_pkg :]

# Build reverse dependency edges over the resolved graph.
rdeps = {pid: [] for pid in nodes}
for pid, deps in nodes.items():
    for dep in deps:
        if dep in rdeps:
            rdeps[dep].append(pid)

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

if only_cubecl:
    names = {pid: pkgs[pid]["name"] for pid in nodes}
    reaches = {pid for pid, n in names.items() if n == "cubecl" or n.startswith("cubecl-")}
    q = deque(reaches)
    while q:
        for parent in rdeps.get(q.popleft(), ()):
            if parent not in reaches:
                reaches.add(parent)
                q.append(parent)
    selected = [name for name in selected if by_name[name] in reaches]

print("\n".join(selected))
' "$with_rdeps" "$print_cubecl" "${#packages[@]}" ${packages[@]+"${packages[@]}"} ${excludes[@]+"${excludes[@]}"})

cmd=(cargo test)
while IFS= read -r name; do
    [[ -z "$name" ]] || cmd+=(-p "$name")
done <<<"$selected"
if [[ $print_cubecl -eq 1 ]]; then
    [[ ${#cmd[@]} -eq 2 ]] || printf '%s\n' "${cmd[*]:2}"
    exit 0
fi
if [[ ${#cmd[@]} -eq 2 ]]; then
    echo "test-cpu.sh: no workspace crates selected" >&2
    exit 2
fi
cmd+=(${cargo_args[@]+"${cargo_args[@]}"})
[[ -z "$threads" ]] || libtest_args=(--test-threads="$threads" ${libtest_args[@]+"${libtest_args[@]}"})
[[ ${#libtest_args[@]} -eq 0 ]] || cmd+=(-- "${libtest_args[@]}")

echo "+ ${cmd[*]}" >&2
[[ $dry_run -eq 1 ]] || "${cmd[@]}"
