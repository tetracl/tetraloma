---
name: hpc-test
description: Use the private AVX-512 VM first for suitable non-MPI CPU verification via scripts/remote-dev.sh and standalone benchmarks in a VM shell. Run tetraloma tests on the UCL remote targets through scripts/hpc/remote-test.sh — Locust for every CUDA run (kernel tasks, milestone gates, benchmarks); the A4000 workstation as the first CUDA fallback (routine CPU dev offload uses scripts/remote-dev.sh instead, ADR-0093); Myriad V100/A100 only for multi-GPU tests, architecture comparisons and requests of the maintainer; Kathleen for prescribed AVX-512 benchmarks, larger or hardware-specific jobs, VM fallback and MPI beyond four ranks or across two nodes. Use for every CUDA test run, the full runs of ADR-0103 and 8-rank MPI runs.
argument-hint: "[target] [-- command]"
---

Run a test command on a remote target and report the result. Arguments: $ARGUMENTS

## 1. Choose the target

- **`locust`** unless one of the cases below applies. It is the CUDA platform for every run:
  after kernel changes, at every milestone gate, for the full-range runs, and for benchmarks. No
  queue, and a build takes about a minute (ADR-0014). After a kernel task run it once before the
  pull request is ready, and again only if a later fix reaches a kernel or its launch code
  (ADR-0103).
- **`a4000`** (one RTX A4000, sm_86, x86-64; no scheduler, shared CPU; ADR-0037), the
  fallback:
    - when Locust is unreachable, or a run fails because another user occupies its GPU (the
      `node load:` line names another user's GPU process);
    - a Locust failure or result that looks architecture-dependent, to compare (sm_86).

  Never for CPU benchmarks. It has one GPU (`--gpus 2` is rejected), which up to 4 MPI ranks
  share (`--ranks 4`; ADR-0104).
  State the reason in one line when you choose it. All software for tetraloma on the workstation
  lives under `~/local_disk`, never in its network home.
- **`myriad-v100`** or **`myriad-a100`**, no routine fallback (ADR-0103), only:
    - multi-GPU tests (`--gpus 2` on V100, `--gpus 4` on A100; Locust has one GPU; the
      GPU-aware transport is deferred, ADR-0059);
    - a Locust failure or result that looks architecture-dependent, to compare (sm_70, sm_80);
    - a change to CUDA-version- or architecture-specific code (CUDA paths of tetraloma-device,
      and, once it is built, the GPU-aware transport);
    - the user asked for it.

  State the reason in one line when you choose `myriad-v100` or `myriad-a100`.
- **Private AVX-512 VM** first for non-MPI CPU correctness checks otherwise assigned to
  Kathleen, including gate verification, when the unchanged job fits 7 vCPUs and about 30 GiB
  RAM (ADR-0097). Also prefer it for standalone CPU benchmarks that need no prescribed platform. Follow the VM instructions below. Routine A4000 offload stays unchanged.
- **`kathleen`** (Slurm, whole nodes of 2 × 20-core Xeon Gold 6248, AVX-512) for CPU
  benchmarks that require that platform, larger or machine-specific jobs, checks the VM cannot run
  (say why), and MPI runs beyond 4 ranks. A milestone gate also runs the MPI tests on two
  Kathleen nodes when `scripts/full-tests-due.sh gate` reports them due (ADR-0016, ADR-0103). Never more than two nodes per job:
  `--nodes 1` (default, QoS `singlenode`, at most 6 h) or `--nodes 2` (`test` up to 1 h, else
  `small`); `--ranks N` on two nodes spreads the ranks over both. If its jobs stay pending
  because the nodes are drained or reserved (`ReqNodeNotAvail`; maintenance), cancel them and
  tell the maintainer.
- **`myriad-cpu`** (a CPU-only D node, `-ac allow=D`; 36 cores, Xeon Gold 6240; never a GPU
  node) only when the maintainer asks (ADR-0103). The job sets
  `TETRALOMA_TEST_DEVICE=cpu`, and the runner rejects `--gpus` for this target.

If the user named a target, use it.

## 2. Choose the command and resources

- The command from the task's plan section, the plan's acceptance table or Verification set, or
  the check tier of `AGENTS.md` that asks for the run. For GPU jobs the runner sets `TETRALOMA_TEST_DEVICE=cuda`;
  add `--features tetraloma-testing/cuda` (or `--features tetraloma-testing-base/cuda` when
  running foundation crates alone: `tetraloma-device`, `tetraloma-parallel`,
  `tetraloma-graph`, `tetraloma-foundation-tests`; docs/dev-environment.md, "Test commands").
  `tools/env-check/` runs with `cargo run --release --manifest-path tools/env-check/Cargo.toml --features cuda`.
  On `myriad-cpu` (and `kathleen`) the job sets `TETRALOMA_TEST_DEVICE=cpu`; add no CUDA feature.
- The full runs of ADR-0103 (gate degrees and full range on CUDA): one job per part of
  `scripts/full-tests.sh`, with the options, times and rules for the record issue of
  `docs/dev-environment.md`, "Full test runs".
- `myriad-cpu`: always `--cores 36`. The CPU runtime's threads follow the job's slots, so a
  smaller request runs the CPU runtime on fewer threads (and shares the node with other jobs).
- MPI on CUDA on 2 and 4 ranks (ADR-0104): at a gate when `scripts/full-tests-due.sh gate` reports it
  due, and once before the pull request of a task that changes tetraloma-comm or
  tetraloma-parallel is ready. The ranks share the one GPU:
  `scripts/hpc/remote-test.sh locust --gpus 1 --ranks 4 --time 02:00:00 -- TETRALOMA_SKIP_PYTHON=1 scripts/mpi-test.sh 2 4`,
  on `a4000` with the same options.
- `--gpus 2` for multi-GPU tests on V100 (`--gpus 4` on A100); `--ranks N`
  for MPI runs; `--time 01:00:00` unless the test needs longer.
- Benchmarks (tetraloma-bench, from M3s) on Myriad: `--cores 36` so the node's CPU is not shared,
  and a longer `--time`; never draw SIMD conclusions from a job with fewer slots (the prologue's
  `slots:` and `cpus:` lines show what the job had). Copy the JSON results from `target/hpc/<target>/<job id>/` to `docs/perf/data/`
  only when the task's plan section asks for it.
- Benchmarks on Kathleen (ADR-0020): one whole node, but bind the benchmark binary to socket 0
  and its memory: build it first, then run it under `numactl --physcpubind=0-19 --membind=0`
  (20 threads, one per core). Across both sockets the timings depend on thread placement.
  Test suites and MPI runs keep the whole node unbound. A Myriad D node (2 × 18 cores) is two
  sockets as well: bind a benchmark there to socket 0 the same way, with the CPU list of node 0
  from `numactl --hardware` in the job, and record it.
- Benchmarks on Myriad, when the maintainer asks (`myriad-cpu`, `myriad-v100`, `myriad-a100`): pass
  `--fallback-reason "<why>"` to `vector_sweep` and `mesh_throughput`; `perf_record` rejects
  Myriad records without one (ADR-0014, ADR-0016).
- Minimum runs (ADR-0057): run what the plan names, once. Do not add sweeps, sizes, degrees
  or targets. Do not repeat a passing run. Repeat a run only when its timing is invalid (the
  node is not idle) or lies within the noise of a decision threshold. Benchmarks use the
  candidate protocol of docs/design.md, "Benchmarks".
- Benchmarks or timings on Locust or `a4000`: neither has a scheduler, and both are shared with
  other users. Use the result only if the summary's `node load:` line is `idle` before and after
  the run; otherwise discard it and repeat the run later (ADR-0002, ADR-0037). Benchmark records
  come from Locust, never from `a4000`.

## 3. Run

**Private VM tests.** Follow "Private AVX-512 VM" in `docs/dev-environment.md`. Verify
the selected host with `--dry-run` and check readiness with
`TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh --check`. Use the plan's CPU backend
and command, for example

```sh
TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh --device native-cpu -- cargo test --release -p tetraloma-device --lib --test integration simd::
```

The VM profile sets `TETRALOMA_EXPECT_SIMD_TIER=avx512` remotely. The runner holds
a lock for one synchronous run. Report the commit, tree state, command and result
directly, with no scheduler ID. Report test failures as failures. Use the existing
Kathleen route for infrastructure or capacity problems and preserve the tier
assertion on fallback. A passing VM check needs no repeat.
**Private VM benchmarks.** For an eligible standalone benchmark, follow the locked
VM shell procedure in `docs/dev-environment.md`. The development runner rejects
benchmark commands. Check for competing load before and after. Report the VM,
commit, backend and thread count. Compare only on the same VM, discard contended
timings and keep §8 policy and named hardware runs on their prescribed platforms.

**Cluster and GPU targets.**

```sh
scripts/hpc/remote-test.sh <target> [options] -- <command>
```

- Runs that wait in a queue can take a long time. Run the command in the background and continue
  with work that does not depend on it; check the result before starting a task that does.
- At most two scheduler jobs (Myriad, Kathleen) at a time; check with `scripts/hpc/status.sh`.
  A Kathleen job takes at most two nodes.
  Locust and `a4000` runs are independent of them: one run on each may go in parallel with the
  scheduler jobs.
- Submit Myriad jobs one after the other, never at the same moment: they sync into one remote
  tree and race (rsync exit code 23). Locust syncs to its own host and is not affected.
- Cancel jobs you no longer need with `scripts/hpc/cancel.sh <job id>`, and leave none queued
  at the end of a session.

## 4. Report

For cluster and GPU jobs, report the target, job id, commit (and whether the tree was dirty), the command, the result, and
the first failure from the runner's summary. On Locust and `a4000` also report the `node load:` line. The full logs are in `target/hpc/<target>/<job id>/`;
read them only as far as needed to locate a failure.

## 5. When it goes wrong

| Symptom | Meaning and action |
| --- | --- |
| SSH asks for a password or times out | The shared connection is closed or the VPN is down. Ask the user to run `ssh myriad true` (or `ssh locust true`, `ssh kathleen true`); do not retry more than twice. |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | Only with `cuda-cpp` (NVRTC; the default `cuda` path picks the PTX version for the driver, ADR-0001): the CUDA toolkit is newer than the node's driver. Use the toolkit recorded in docs/dev-environment.md. |
| A V100 build or load failure after loading a CUDA 13 toolkit | CUDA 13 dropped sm_70. Use CUDA 12.x. |
| Exit status 124 | The run exceeded `--max-wait` and was deleted. Report it; resubmit only if the queue was the cause. |
| Locust unavailable, or its GPU occupied by another user | Run on `a4000` instead and say why. If that is unavailable or busy too, record it; a full run then stays due (ADR-0103), and a gate waits for it. |
