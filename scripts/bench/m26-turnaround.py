#!/usr/bin/env python3
"""Turnaround of the native CPU backend and of CubeCL CPU (docs/plans/M26.md, T2, step 5).

Usage: scripts/bench/m26-turnaround.py --out FILE [--runs N] [--only first-result|test-suite]

`first-result`: the wall time of a new `degree_sweep --launch-only` process, which builds a mesh
of 10^4 points, evaluates its Jacobians twice and checks them; N processes a backend (default 5),
the backends alternating. CubeCL CPU keeps no kernel cache on disk, so every process compiles.

`test-suite`: the wall time of `scripts/test-cpu.sh`, once a backend, after its tests are built.

FILE gets a JSON array of records `{what, backend, times_s, commit}`; a record of the same `what`
is replaced. The tree must be clean.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
BACKENDS = ["native-cpu", "cpu"]


def timed(command, backend, **options):
    """The wall time of `command` on `backend`, in seconds."""
    env = dict(os.environ, TETRALOMA_TEST_DEVICE=backend)
    start = time.monotonic()
    subprocess.run(command, cwd=ROOT, env=env, check=True, **options)
    return time.monotonic() - start


def first_result(runs):
    subprocess.run(
        ["cargo", "build", "--release", "-p", "tetraloma-bench", "--bin", "degree_sweep"],
        cwd=ROOT,
        check=True,
    )
    binary = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    command = [binary / "release" / "degree_sweep", "--launch-only"]
    command += ["--vector-sizes", "policy", "--strategies", "policy", "--families", "Jacobian"]
    command += ["--cells", "Hexahedron", "--degrees", "2", "--types", "f64"]
    times = {backend: [] for backend in BACKENDS}
    for _ in range(runs):
        for backend in BACKENDS:
            quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
            times[backend].append(timed(command, backend, **quiet))
    return times


# Not timed: the tests of the records themselves, which need this measurement, and the tests that
# launch a custom CubeCL kernel, which the native backend does not run.
SKIPPED = [
    "records_and_reports_cover_every_platform",
    "cpu_policies_follow_the_records_and_gpu_sections_are_unchanged",
    "custom_kernel_runs",
    "elementwise_add",
]


def test_suite():
    # Both backends run the same test binaries; build them outside the timing.
    suite = ["scripts/test-cpu.sh"]
    env = dict(os.environ, TETRALOMA_TEST_DEVICE="cpu")
    subprocess.run(suite + ["--no-run"], cwd=ROOT, env=env, check=True)
    suite += ["--"] + [word for name in SKIPPED for word in ("--skip", name)]
    quiet = {"stdout": subprocess.DEVNULL}
    return {b: [timed(suite, b, **quiet)] for b in BACKENDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--only", choices=["first-result", "test-suite"])
    args = parser.parse_args()
    git = {"cwd": ROOT, "check": True, "capture_output": True, "text": True}
    if subprocess.run(["git", "status", "--porcelain"], **git).stdout.strip():
        sys.exit("m26-turnaround.py: the tree is not clean")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], **git).stdout.strip()
    measured = {}
    if args.only != "test-suite":
        measured["first-result"] = first_result(args.runs)
    if args.only != "first-result":
        measured["test-suite"] = test_suite()
    old = json.loads(args.out.read_text()) if args.out.exists() else []
    records = [r for r in old if r["what"] not in measured]
    for what, times in measured.items():
        for backend, times_s in times.items():
            record = {"what": what, "backend": backend, "times_s": times_s, "commit": commit}
            records.append(record)
            print(what, backend, " ".join(f"{t:.3f}" for t in times_s))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
