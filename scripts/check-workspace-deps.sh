#!/usr/bin/env bash
# Fails if:
# - workspace members directly depend on external SIMD crates or use rayon outside tetraloma-device;
# - tracked Rust sources use core::arch or std::arch outside tetraloma-device/src/simd/;
# - the default build of the workspace depends on ndelement, BLAS/LAPACK or MPI
#   (docs/design.md, "Dependency rules" 5 and 6; M0 acceptance);
# - any crate in the --no-cubecl list depends on any cubecl crate across normal, build and dev
#   dependencies (rules 8 and 9; M11 A13, M18 A2);
# - any crate in the --no-mesh list depends on a mesh crate of rule 9 across normal, build and dev
#   dependencies (M18 A1, T7);
# - any crate in the --element-only list depends anywhere in its normal or build dependency tree
#   on any crate outside {tetraloma-dims, tetraloma-refcell} (rule 8; M11 G11);
# - any crate in the --foundation-only list depends in its normal dependencies on a workspace
#   crate outside {tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-comm-testing,
#   tetraloma-testing-base} (M18 A6);
# - the workspace contains cubecl-cpu, behind any feature (rule 4; M26 A4);
# - the workspace contains cubecl-llvm, llvm-sys, pliron-llvm or tracel-llvm-bundler with the
#   default features, or behind any feature other than cuda and hip (rule 4; M26 A4, ADR-0106).
#   Development dependencies count in both checks;
# - the packages `cubecl` and `cubecl-*`, except cubecl-hip-sys, have more than one version, or one
#   of them is there twice, from two sources (M27 A1, ADR-0109);
# - a package `tetraleaf*` is in the graph (M27 A1). Both checks count all features and development
#   dependencies.
#
# Usage: scripts/check-workspace-deps.sh [--no-cubecl CRATE]... [--no-mesh CRATE]...
#                                        [--element-only CRATE]... [--foundation-only CRATE]...
#                                        [CARGO-TREE-ARGS...]
#        scripts/check-workspace-deps.sh --self-test
#   --no-cubecl CRATE        add CRATE to the cubecl-free list (repeatable; default:
#                            tetraloma-element, tetraloma-comm, tetraloma-partition); e.g.
#                            `--no-cubecl tetraloma-geometry` must fail.
#   --no-mesh CRATE          add CRATE to the mesh-free list (repeatable; default:
#                            tetraloma-comm, tetraloma-device, tetraloma-parallel,
#                            tetraloma-partition, tetraloma-graph); e.g. `--no-mesh tetraloma-topology` must fail.
#   --element-only CRATE     add CRATE to the rule-8 allowlist check (repeatable; default:
#                            tetraloma-element); e.g. `--element-only tetraloma-topology` and
#                            `--element-only tetraloma-comm` must fail.
#   --foundation-only CRATE  add CRATE to the foundation-only list (repeatable; default:
#                            tetraloma-foundation-tests); e.g. `--foundation-only tetraloma-testing`
#                            must fail.
#   --self-test              run built-in self-tests (direct and transitive dev-dependency-only
#                            `--no-mesh` negative controls, and the CubeCL CPU and LLVM packages
#                            behind optional features, two CubeCL versions and Tetraleaf, on
#                            ephemeral manifests) and exit.
#   Extra arguments go to the workspace `cargo tree`; e.g. `--features tetraloma-mpi-tests/mpi`
#   must fail.
#
# Exit status: 0 if no forbidden crate is found (or self-tests pass), 3 if one is, anything else
# on an error.
set -euo pipefail

script_path="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$script_path")/.."

# Default lists; enabling tasks add their crates here.
no_cubecl_crates=("tetraloma-element" "tetraloma-comm" "tetraloma-partition")
no_mesh_crates=("tetraloma-comm" "tetraloma-device" "tetraloma-parallel" "tetraloma-partition" "tetraloma-graph")
element_only_crates=("tetraloma-element")
foundation_only_crates=("tetraloma-foundation-tests")
tree_args=()
self_test=0
explicit_opt=0
self_test_tmp=""
self_test_active_err=""

has_item() {
    local needle=$1 item
    shift
    for item in "$@"; do [[ "$item" == "$needle" ]] && return 0; done
    return 1
}

fmt_list() {
    [[ $# -gt 0 ]] || { printf 'none'; return; }
    local out=$1 item; shift
    for item in "$@"; do out+=", $item"; done
    printf '%s' "$out"
}

add_opt() {
    local opt=$1 val=$2
    [[ -n "$val" ]] || { echo "check-workspace-deps: $opt requires a crate name" >&2; exit 2; }
    explicit_opt=1
    case "$opt" in
        --no-cubecl) has_item "$val" ${no_cubecl_crates[@]+"${no_cubecl_crates[@]}"} || no_cubecl_crates+=("$val") ;;
        --no-mesh) has_item "$val" ${no_mesh_crates[@]+"${no_mesh_crates[@]}"} || no_mesh_crates+=("$val") ;;
        --element-only) has_item "$val" ${element_only_crates[@]+"${element_only_crates[@]}"} || element_only_crates+=("$val") ;;
        --foundation-only) has_item "$val" ${foundation_only_crates[@]+"${foundation_only_crates[@]}"} || foundation_only_crates+=("$val") ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-cubecl | --no-mesh | --element-only | --foundation-only)
            [[ $# -ge 2 ]] || add_opt "$1" ""
            add_opt "$1" "$2"
            shift 2
            ;;
        --no-cubecl=* | --no-mesh=* | --element-only=* | --foundation-only=*)
            add_opt "${1%%=*}" "${1#*=}"
            shift
            ;;
        --self-test)
            self_test=1
            shift
            ;;
        -h | --help)
            awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$script_path"
            exit 0
            ;;
        *)
            tree_args+=("$1")
            shift
            ;;
    esac
done

failed=0
report_hits() {
    local msg=$1 hits=$2
    [[ -n "$hits" ]] || return 0
    echo "check-workspace-deps: $msg:" >&2
    while IFS= read -r dep; do echo "  $dep" >&2; done <<<"$hits"
    failed=1
}

mesh_re='^(tetraloma|tetraloma-(dims|refcell|topology|geometry|io|element|function))$'
check_no_mesh_crate() {
    local crate=$1
    shift
    local deps
    deps=$(cargo tree ${1+"$@"} -p "$crate" --all-features --target all -e normal,build,dev --prefix none --format '{p}' |
        awk -v self="$crate" 'NF && $1 != self { print $1 }' | sort -u)
    report_hits "$crate depends on mesh crates (rule 9)" "$(grep -E "$mesh_re" <<<"$deps" || true)"
}

# The features of all workspace members except the implicit `default` and those named cuda or hip,
# whose CubeCL backends compile through LLVM, as MEMBER/FEATURE. A feature of another name that turns
# cuda or hip on is in the list, so that it fails.
non_llvm_features() {
    cargo metadata --no-deps --format-version 1 "$@" | python3 -I -c '
import json, sys
meta = json.load(sys.stdin)
members = set(meta["workspace_members"])
print(",".join(sorted(
    package["name"] + "/" + feature
    for package in meta["packages"] if package["id"] in members
    for feature in package["features"]
    if feature not in ("default", "cuda", "hip")
)))
'
}

# check_no_llvm CARGO-ARGS...: rule 4 on the workspace that the arguments name.
llvm_re='^(cubecl-llvm|llvm-sys|pliron-llvm|tracel-llvm-bundler)$'
check_no_llvm() {
    workspace_packages() {
        cargo tree --workspace --target all -e normal,build,dev --prefix none --format '{p}' "$@" |
            awk 'NF { print $1 }' | sort -u
    }
    local all default features others
    all=$(workspace_packages --all-features "$@")
    report_hits "the workspace depends on the CubeCL CPU runtime (rule 4)" \
        "$(grep -x 'cubecl-cpu' <<<"$all" || true)"
    default=$(workspace_packages "$@")
    report_hits "the default features bring in LLVM (rule 4)" \
        "$(grep -E "$llvm_re" <<<"$default" || true)"
    features=$(non_llvm_features "$@")
    [[ -n "$features" ]] || return 0
    others=$(workspace_packages --features "$features" "$@")
    report_hits "a feature other than cuda and hip brings in LLVM (rule 4)" \
        "$(grep -E "$llvm_re" <<<"$others" || true)"
}

# check_graph CARGO-ARGS...: one CubeCL version, one copy of each CubeCL crate, and no Tetraleaf, in the
# whole graph of the workspace that the arguments name, with all features and development dependencies
# (M27 A1). Two sources of one version are two copies, whose types do not match.
# cubecl-hip-sys, the bindings to ROCm, has ROCm's version and does not count.
check_graph() {
    local packages cubecl
    # A package prints as `NAME vVERSION`, then its source in brackets unless that is crates.io, and
    # perhaps the markers `(proc-macro)` and `(*)`, which are no part of its identity. Hosted CI sets
    # CARGO_TERM_COLOR=always, which would put colour codes around `(*)`.
    packages=$(cargo tree --color never --workspace --target all --all-features -e normal,build,dev --prefix none \
        --format '{p}' "$@" |
        sed -e 's/ (\*)$//' -e 's/ (proc-macro)//' | awk 'NF' | sort -u)
    cubecl=$(grep -E '^cubecl(-[^ ]*)? ' <<<"$packages" | grep -v '^cubecl-hip-sys ' || true)
    if [[ $(awk 'NF { print $2 }' <<<"$cubecl" | sort -u | wc -l) -gt 1 ||
        -n $(awk 'NF { print $1 }' <<<"$cubecl" | sort | uniq -d) ]]; then
        report_hits "the workspace depends on more than one CubeCL version, or on two copies of a CubeCL crate (M27 A1)" "$cubecl"
    fi
    report_hits "the workspace depends on Tetraleaf (M27 A1)" \
        "$(awk '$1 ~ /^tetraleaf/ { print $1 }' <<<"$packages" | sort -u)"
}

# Scan whole files so that splitting a path across lines does not bypass the check.
simd_violations() {
    git ls-files -z -- '*.rs' ':(exclude)tetraloma-device/src/simd/**' |
        python3 -c '
import os, pathlib, re, sys
# A grouped use can contain earlier, nested imports. A semicolon
# ends the declaration, even when rustfmt has wrapped it across lines.
arch = re.compile(r"\b(?:core|std)\s*::\s*(?:arch\b|\{[^;]*\barch\b)")
for name in sys.stdin.buffer.read().split(b"\0"):
    if name:
        path = pathlib.Path(os.fsdecode(name))
        if arch.search(path.read_text(encoding="utf-8")):
            print(path)
'
}

# Cargo metadata lists declarations for all targets, dependency kinds and optional
# features. "name" is the original package name even for a renamed dependency.
direct_violations() {
    cargo metadata --no-deps --format-version 1 --manifest-path "$1" |
        python3 -I -c '
import json, sys
meta = json.load(sys.stdin)
members = set(meta["workspace_members"])
simd = {"pulp", "wide", "simdeez", "packed_simd", "packed_simd_2", "safe_arch", "vsimd", "multiversion"}
for pkg in meta["packages"]:
    if pkg["id"] not in members:
        continue
    for dep in pkg["dependencies"]:
        name = dep["name"]
        if name in simd or (name in {"rayon", "rayon-core"} and pkg["name"] != "tetraloma-device"):
            print(pkg["name"], name)
'
}

cleanup_self_test() {
    local rc=$?
    if [[ "$rc" -ne 0 && -n "$self_test_active_err" && -s "$self_test_active_err" ]]; then
        cat "$self_test_active_err" >&3
    fi
    [[ -z "$self_test_tmp" ]] || rm -rf "$self_test_tmp"
}

# expect_llvm ROOT WANT PACKAGE FEATURES [KIND]: rule 4 on an ephemeral workspace in ROOT, whose
# crate `probe` has the path package PACKAGE as an optional dependency (or, with KIND dev, as a
# development dependency) and the [features] lines FEATURES. WANT is `accept` or `reject`.
expect_llvm() {
    local root=$1 want=$2 pkg=$3 features=$4 kind=${5:-optional} err="$1/err" got=accept
    mkdir -p "$root/probe/src" "$root/fake/src"
    : >"$root/probe/src/lib.rs"
    : >"$root/fake/src/lib.rs"
    printf '[workspace]\nresolver = "3"\nmembers = ["probe"]\nexclude = ["fake"]\n' >"$root/Cargo.toml"
    printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2024"\n' "$pkg" >"$root/fake/Cargo.toml"
    {
        printf '[package]\nname = "probe"\nversion = "0.1.0"\nedition = "2024"\n\n'
        if [[ "$kind" == dev ]]; then
            printf '[dev-dependencies]\n%s = { path = "../fake" }\n' "$pkg"
        else
            printf '[dependencies]\n%s = { path = "../fake", optional = true }\n' "$pkg"
        fi
        printf '\n[features]\n%b\n' "$features"
    } >"$root/probe/Cargo.toml"
    failed=0
    check_no_llvm --manifest-path "$root/Cargo.toml" --offline 2>"$err" || { cat "$err" >&2; exit 1; }
    [[ "$failed" -eq 0 ]] || got=reject
    if [[ "$got" != "$want" ]] || { [[ "$want" == reject ]] && ! grep -qx "  $pkg" "$err"; }; then
        echo "check-workspace-deps: self-test failed: $pkg with features '$features' ($kind): $got, expected $want" >&2
        cat "$err" >&2
        exit 1
    fi
}

# The negative controls of rule 4, one job per package. They need no registry, so each job has a
# cargo home of its own and does not wait for the lock of the shared one.
self_test_llvm() {
    local pkg pid status=0 pids=()
    (
        root="$self_test_tmp/cubecl-cpu"
        export CARGO_HOME="$root/cargo-home"
        # The CubeCL CPU runtime is rejected behind any feature, cuda included.
        expect_llvm "$root" reject cubecl-cpu 'cpu = ["dep:cubecl-cpu"]'
        expect_llvm "$root" reject cubecl-cpu 'cuda = ["dep:cubecl-cpu"]'
        expect_llvm "$root" reject cubecl-cpu 'default = ["dep:cubecl-cpu"]'
        expect_llvm "$root" reject cubecl-cpu '' dev
    ) &
    pids+=($!)
    for pkg in cubecl-llvm llvm-sys pliron-llvm tracel-llvm-bundler; do
        (
            root="$self_test_tmp/$pkg"
            export CARGO_HOME="$root/cargo-home"
            expect_llvm "$root" accept "$pkg" "cuda = [\"dep:$pkg\"]"
            expect_llvm "$root" accept "$pkg" "hip = [\"dep:$pkg\"]"
            # No feature of another name may bring them in, not even by way of cuda.
            expect_llvm "$root" reject "$pkg" "cuda = [\"dep:$pkg\"]\ngpu = [\"cuda\"]"
            expect_llvm "$root" reject "$pkg" "cuda = [\"dep:$pkg\"]\nvulkan = [\"cuda\"]"
            expect_llvm "$root" reject "$pkg" "default = [\"cuda\"]\ncuda = [\"dep:$pkg\"]"
            expect_llvm "$root" reject "$pkg" "vulkan = [\"dep:$pkg\"]"
            expect_llvm "$root" reject "$pkg" "cuda = []\nmetal-native = [\"dep:$pkg\"]"
            expect_llvm "$root" reject "$pkg" '' dev
        ) &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    [[ "$status" -eq 0 ]] || exit 1
}

# expect_graph WANT HIT DEPENDENCIES [PACKAGE VERSION]...: the two M27 checks on an ephemeral workspace
# whose crate `probe` has the manifest lines DEPENDENCIES on the path packages PACKAGE, in fake/PACKAGE.
# WANT is `accept` or `reject`; a rejection must name HIT.
expect_graph() {
    local want=$1 hit=$2 dependencies=$3 root="$self_test_tmp/graph" err got=accept
    shift 3
    rm -rf "$root"
    mkdir -p "$root/probe/src"
    : >"$root/probe/src/lib.rs"
    printf '[workspace]\nresolver = "3"\nmembers = ["probe"]\nexclude = ["fake"]\n' >"$root/Cargo.toml"
    printf '[package]\nname = "probe"\nversion = "0.1.0"\nedition = "2024"\n\n%b\n' "$dependencies" \
        >"$root/probe/Cargo.toml"
    while [[ $# -gt 0 ]]; do
        mkdir -p "$root/fake/$1/src"
        : >"$root/fake/$1/src/lib.rs"
        printf '[package]\nname = "%s"\nversion = "%s"\nedition = "2024"\n' "$1" "$2" >"$root/fake/$1/Cargo.toml"
        shift 2
    done
    err="$root/err"
    failed=0
    check_graph --manifest-path "$root/Cargo.toml" ${graph_args[@]+"${graph_args[@]}"} 2>"$err" ||
        { cat "$err" >&2; exit 1; }
    [[ "$failed" -eq 0 ]] || got=reject
    if [[ "$got" != "$want" ]] || { [[ "$want" == reject ]] && ! awk -v hit="  $hit" '$0 == hit || index($0, hit " ") == 1 { found = 1 } END { exit !found }' "$err"; }; then
        echo "check-workspace-deps: self-test failed: '$dependencies': $got, expected $want" >&2
        cat "$err" >&2
        exit 1
    fi
}

self_test_graph() {
    local graph_args=(--offline)
    local core='cubecl-core = { path = "../fake/cubecl-core"' cubecl='cubecl = { path = "../fake/cubecl" }'
    expect_graph accept '' "[dependencies]\n$cubecl\n$core }" cubecl 0.11.4 cubecl-core 0.11.4
    # `cubecl` itself counts, and so do optional and development dependencies.
    expect_graph reject 'cubecl-core v0.11.0' "[dependencies]\n$cubecl\n$core }" cubecl 0.11.4 cubecl-core 0.11.0
    expect_graph reject 'cubecl v0.11.0' "[dependencies]\n$cubecl\n$core, optional = true }" \
        cubecl 0.11.0 cubecl-core 0.11.4
    expect_graph reject 'cubecl-core v0.11.0' "[dependencies]\n$cubecl\n[dev-dependencies]\n$core }" \
        cubecl 0.11.4 cubecl-core 0.11.0
    # A package that only contains the name is no CubeCL crate.
    expect_graph accept '' "[dependencies]\n$cubecl\nmy-cubecl = { path = \"../fake/my-cubecl\" }" \
        cubecl 0.11.4 my-cubecl 0.1.0
    expect_graph accept '' "[dependencies]\n$cubecl\ncubecl-hip-sys = { path = \"../fake/cubecl-hip-sys\" }" \
        cubecl 0.11.4 cubecl-hip-sys 7.14.0
    # The same version from two sources is two crates. Cargo fetches the second one from a local
    # repository, which --offline forbids; the cargo home is the self-test's own.
    local repo="$self_test_tmp/cubecl-core-git"
    mkdir -p "$repo/src"
    : >"$repo/src/lib.rs"
    printf '[package]\nname = "cubecl-core"\nversion = "0.11.4"\nedition = "2024"\n' >"$repo/Cargo.toml"
    git -C "$repo" init -q
    git -C "$repo" add -A
    git -C "$repo" -c user.name=self-test -c user.email=self-test@localhost -c commit.gpgsign=false commit -q -m probe
    graph_args=()
    CARGO_HOME="$self_test_tmp/graph-cargo-home" expect_graph reject 'cubecl-core v0.11.4' \
        "[dependencies]\n$core }\nsecond = { package = \"cubecl-core\", git = \"file://$repo\" }" cubecl-core 0.11.4
    graph_args=(--offline)
    expect_graph reject tetraleaf "[dependencies]\ntetraleaf = { path = \"../fake/tetraleaf\", optional = true }" \
        tetraleaf 0.1.0
    expect_graph reject tetraleaf-core "[dev-dependencies]\ntetraleaf-core = { path = \"../fake/tetraleaf-core\" }" \
        tetraleaf-core 0.1.0
}

run_self_test() {
    exec 3>&2
    trap cleanup_self_test EXIT
    self_test_tmp=$(mktemp -d "${TMPDIR:-/tmp}/check-workspace-deps-self-test.XXXXXX")

    mkdir -p \
        "$self_test_tmp/tetraloma-dims/src" \
        "$self_test_tmp/dev-helper/src" \
        "$self_test_tmp/dev-direct-probe/src" \
        "$self_test_tmp/dev-transitive-probe/src" \
        "$self_test_tmp/clean-probe/src"
    cat >"$self_test_tmp/Cargo.toml" <<'TOML'
[workspace]
resolver = "3"
members = ["tetraloma-dims", "dev-helper", "dev-direct-probe", "dev-transitive-probe", "clean-probe"]
TOML
    cat >"$self_test_tmp/tetraloma-dims/Cargo.toml" <<'TOML'
[package]
name = "tetraloma-dims"
version = "0.1.0"
edition = "2024"
TOML
    cat >"$self_test_tmp/dev-helper/Cargo.toml" <<'TOML'
[package]
name = "dev-helper"
version = "0.1.0"
edition = "2024"

[dependencies]
tetraloma-dims = { path = "../tetraloma-dims" }
TOML
    cat >"$self_test_tmp/dev-direct-probe/Cargo.toml" <<'TOML'
[package]
name = "dev-direct-probe"
version = "0.1.0"
edition = "2024"

[dev-dependencies]
tetraloma-dims = { path = "../tetraloma-dims" }
TOML
    cat >"$self_test_tmp/dev-transitive-probe/Cargo.toml" <<'TOML'
[package]
name = "dev-transitive-probe"
version = "0.1.0"
edition = "2024"

[dev-dependencies]
dev-helper = { path = "../dev-helper" }
TOML
    cat >"$self_test_tmp/clean-probe/Cargo.toml" <<'TOML'
[package]
name = "clean-probe"
version = "0.1.0"
edition = "2024"
TOML
    local pkg
    for pkg in tetraloma-dims dev-helper dev-direct-probe dev-transitive-probe clean-probe; do
        : >"$self_test_tmp/$pkg/src/lib.rs"
    done

    local manifest="$self_test_tmp/Cargo.toml" probe normal_deps err_file
    for probe in dev-direct-probe dev-transitive-probe; do
        normal_deps=$(cargo tree --manifest-path "$manifest" --offline -p "$probe" \
            --all-features --target all -e normal,build --prefix none --format '{p}' |
            awk -v self="$probe" 'NF && $1 != self { print $1 }' | sort -u)
        if [[ -n "$normal_deps" ]]; then
            echo "check-workspace-deps: self-test setup error: $probe has normal/build deps: $normal_deps" >&2
            exit 1
        fi
        failed=0
        err_file="$self_test_tmp/$probe.err"
        self_test_active_err="$err_file"
        check_no_mesh_crate "$probe" --manifest-path "$manifest" --offline 2>"$err_file"
        self_test_active_err=""
        if [[ "$failed" -ne 1 ]] || ! grep -qx '  tetraloma-dims' "$err_file"; then
            echo "check-workspace-deps: self-test failed: $probe dev-dependency on tetraloma-dims was not caught" >&2
            cat "$err_file" >&2
            exit 1
        fi
    done

    failed=0
    err_file="$self_test_tmp/clean-probe.err"
    self_test_active_err="$err_file"
    check_no_mesh_crate clean-probe --manifest-path "$manifest" --offline 2>"$err_file"
    self_test_active_err=""
    if [[ "$failed" -ne 0 ]] || grep -q '^check-workspace-deps:' "$err_file"; then
        echo "check-workspace-deps: self-test failed: clean-probe was rejected" >&2
        cat "$err_file" >&2
        exit 1
    fi

    self_test_llvm
    self_test_graph

    # --no-deps needs no registry access, even with renamed, optional,
    # build-only and development dependencies in these ephemeral manifests.
    cat >>"$self_test_tmp/clean-probe/Cargo.toml" <<'TOML'

[dependencies]
parallel = { package = "rayon", version = "1", optional = true }
rayon-core = "1"
[build-dependencies]
wide = "1"
[dev-dependencies]
vectors = { package = "packed_simd_2", version = "1" }
TOML
    mkdir -p "$self_test_tmp/tetraloma-device/src"
    : >"$self_test_tmp/tetraloma-device/src/lib.rs"
    cat >"$self_test_tmp/tetraloma-device/Cargo.toml" <<'TOML'
[package]
name = "tetraloma-device"
version = "0.1.0"
edition = "2024"

[dependencies]
rayon = "1"
wide = "1"
TOML
    # Add the registry dependencies only after the offline cargo tree checks.
    cat >"$manifest" <<'TOML'
[workspace]
resolver = "3"
members = ["clean-probe", "tetraloma-device"]
TOML
    local violations
    violations=$(direct_violations "$manifest" | sort)
    if [[ "$violations" != $'clean-probe packed_simd_2\nclean-probe rayon\nclean-probe rayon-core\nclean-probe wide\ntetraloma-device wide' ]]; then
        echo "check-workspace-deps: unexpected direct dependency violations: $violations" >&2
        exit 1
    fi

    # Check both path spellings, a multiline import, and the exact allowlist boundary.
    (
        cd "$self_test_tmp"
        git init -q
        mkdir -p tetraloma-device/src/{simd,simd_extra}
        echo 'use core::arch::aarch64::*;' >tetraloma-device/src/simd/neon.rs
        echo 'use std::arch::x86_64::*;' >tetraloma-device/src/simd_extra/bad.rs
        printf 'use core ::\n arch::aarch64::*;\n' >clean-probe/src/lib.rs
        echo 'use core::{any, arch::x86_64};' >clean-probe/src/group.rs
        echo 'use std::{alloc::{self, Layout}, arch};' >clean-probe/src/nested.rs
        git add -- '*.rs'
        local hits
        hits=$(simd_violations)
        [[ "$hits" == $'clean-probe/src/group.rs\nclean-probe/src/lib.rs\nclean-probe/src/nested.rs\ntetraloma-device/src/simd_extra/bad.rs' ]] || {
            echo "check-workspace-deps: unexpected SIMD violations: $hits" >&2
            exit 1
        }
    )
    echo "check-workspace-deps: self-test ok"
}

if [[ "$self_test" -eq 1 ]]; then
    if [[ "$explicit_opt" -ne 0 || ${#tree_args[@]} -gt 0 ]]; then
        echo "check-workspace-deps: --self-test takes no other arguments" >&2
        exit 2
    fi
    run_self_test
    exit 0
fi

direct_hits=$(direct_violations Cargo.toml)
report_hits "forbidden direct SIMD or rayon dependency (rule 3)" "$direct_hits"

simd_hits=$(simd_violations)
report_hits "host intrinsics outside tetraloma-device/src/simd/ (rule 3)" "$simd_hits"

forbidden='^(ndelement|.*(blas|lapack|mkl|netlib).*|accelerate-src|mpi(-.*)?)$'
crates=$(cargo tree --workspace --target all -e normal,build,dev --prefix none --format '{p}' ${tree_args[@]+"${tree_args[@]}"} |
    awk 'NF { print $1 }' | sort -u)
report_hits "the workspace build depends on" "$(grep -E "$forbidden" <<<"$crates" || true)"

check_no_llvm
check_graph

for crate in ${no_cubecl_crates[@]+"${no_cubecl_crates[@]}"}; do
    deps=$(cargo tree -p "$crate" --all-features --target all -e normal,build,dev --prefix none --format '{p}' |
        awk 'NF { print $1 }' | sort -u)
    report_hits "$crate depends on cubecl" "$(grep -E '^cubecl(-.*)?$' <<<"$deps" || true)"
done

for crate in ${no_mesh_crates[@]+"${no_mesh_crates[@]}"}; do
    check_no_mesh_crate "$crate"
done

element_allowed_re='^tetraloma-(dims|refcell)$'
for crate in ${element_only_crates[@]+"${element_only_crates[@]}"}; do
    deps=$(cargo tree -p "$crate" --all-features --target all -e normal,build --prefix none --format '{p}' |
        awk -v self="$crate" 'NF && $1 != self { print $1 }' | sort -u)
    report_hits "$crate has disallowed normal/build dependencies (rule 8)" \
        "$(grep -Ev "$element_allowed_re" <<<"$deps" | grep . || true)"
done

foundation_allowed_re='^tetraloma-(comm|device|parallel|comm-testing|testing-base)$'
if [[ ${#foundation_only_crates[@]} -gt 0 ]]; then
    ws_crates=$(cargo tree --workspace --depth 0 --prefix none --format '{p}' | awk 'NF { print $1 }' | sort -u)
    for crate in "${foundation_only_crates[@]}"; do
        deps=$(cargo tree -p "$crate" --all-features --target all -e normal --prefix none --format '{p}' |
            awk -v self="$crate" 'NF && $1 != self { print $1 }' | sort -u)
        ws_deps=$(awk 'NR == FNR { ws[$1] = 1; next } ($1 in ws) { print $1 }' \
            <(printf '%s\n' "$ws_crates") <(printf '%s\n' "$deps"))
        report_hits "$crate has disallowed workspace normal dependencies" \
            "$(grep -Ev "$foundation_allowed_re" <<<"$ws_deps" | grep . || true)"
    done
fi

[[ "$failed" -eq 0 ]] || exit 3

echo "check-workspace-deps: ok ($(wc -l <<<"$crates" | tr -d ' ') crates, none forbidden; no CubeCL CPU runtime; LLVM only with cuda or hip; free of cubecl: $(fmt_list ${no_cubecl_crates[@]+"${no_cubecl_crates[@]}"}); free of mesh: $(fmt_list ${no_mesh_crates[@]+"${no_mesh_crates[@]}"}); element-only: $(fmt_list ${element_only_crates[@]+"${element_only_crates[@]}"}); foundation-only: $(fmt_list ${foundation_only_crates[@]+"${foundation_only_crates[@]}"}))"
