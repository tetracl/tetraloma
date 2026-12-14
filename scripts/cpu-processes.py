"""Cargo target runner for the remote CubeCL CPU test group only.

Cargo still builds and selects the targets, features and working directory.
Use several copies of one libtest executable so each has its own CubeCL server.
"""

import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile


def cpu_groups(allowed, siblings, limit):
    """Allocate four distinct physical cores per process, up to 16 total."""
    physical = {}
    for cpu in sorted(allowed):
        physical.setdefault(siblings(cpu), cpu)
    cores = list(physical.values())
    count = min(limit, 4, len(cores) // 4)
    return [cores[i * 4:i * 4 + 4] for i in range(count)]


def available_groups():
    def siblings(cpu):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        return (topology / "thread_siblings_list").read_text().strip()

    if not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        return []
    try:
        return cpu_groups(os.sched_getaffinity(0), siblings, int(os.environ["RUST_TEST_THREADS"]))
    except (KeyError, OSError, ValueError):
        return []


def test_names(listing):
    names = []
    for line in listing.splitlines():
        if not line.endswith(": test") or line.startswith("-"):
            return None
        name = line[:-len(": test")]
        if not name or name in names:
            return None
        names.append(name)
    return names or None


def serial(cmd):
    os.execv(cmd[0], cmd)


def run(cmd):
    # Never reinterpret filters, doctests, examples, trybuild or harness-free targets.
    binary = Path(cmd[0]).name
    if cmd[1:] != ["--test-threads=1"] or not re.fullmatch(
        r"(integration|tetraloma(?:_device|_function|_geometry|_graph)?)-[0-9a-f]+", binary
    ):
        return serial(cmd)
    groups = available_groups()
    if len(groups) < 2:
        return serial(cmd)
    listing = subprocess.run([cmd[0], "--list", "--format", "terse"],
                             stdout=subprocess.PIPE, text=True, check=False)
    if listing.returncode:
        return serial(cmd)
    names = test_names(listing.stdout)
    if not names or len(names) < 2 * len(groups):
        return serial(cmd)

    # Stripe the sorted list so consecutive cases (degrees and rank counts)
    # land on different workers. Include ignored names and leave libtest in
    # charge of their status. Keep each process's diagnostics together.
    workers = []
    status = 0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for i, cpus in enumerate(groups):
                subset = names[i::len(groups)]
                mask = ",".join(map(str, cpus))
                log = Path(tmp) / str(i)
                print(f"{binary} group {i+1}/{len(groups)}: {len(subset)} tests on CPUs {mask}",
                      file=sys.stderr, flush=True)
                with log.open("wb") as out:
                    child = subprocess.Popen(["taskset", "-c", mask, *cmd, "--exact", *subset],
                                             stdout=out, stderr=subprocess.STDOUT)
                workers.append((child, log))
            for child, log in workers:
                code = child.wait()
                with log.open("rb") as output:
                    shutil.copyfileobj(output, sys.stdout.buffer)
                sys.stdout.flush()
                if code and not status:
                    status = code if code > 0 else 128 - code
    finally:
        for child, _ in workers:
            if child.poll() is None:
                child.kill()
                child.wait()
    return status


def main(cmd):
    # Termination must unwind run() to reap workers before giving up the lock.
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGHUP, stop)
    signal.signal(signal.SIGTERM, stop)
    return run(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
