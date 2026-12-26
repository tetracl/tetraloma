# ADR-0104: MPI tests on CUDA instead of Metal

Status: Accepted
Date: 2026-12-26
Decision issue: #433
Raised by: Maintainer question during #428

## Context

`AGENTS.md` (Checks) runs `TETRALOMA_TEST_DEVICE=metal scripts/mpi-test.sh 1 2 3 4` on the local Mac after every change to a distributed crate. Gates since M11 ran or cited it. The maintainer sees no application that would run Metal with MPI.

1. **What only this run does.** It is the only regular run with GPU kernels under a real MPI library:

    | Run | GPU kernels | Real MPI |
    | --- | --- | --- |
    | Hosted CI, Open MPI and MPICH, 1–4 ranks | no | yes |
    | Kathleen, two nodes, up to 16 ranks | no | yes |
    | `ThreadComm` tests on Metal, CUDA and software Vulkan | yes | no |
    | MPI on Metal, 1–4 ranks | yes, f32 | yes |
    | MPI on CUDA | in no regular run | |

2. **What is special about GPUs there.** The halo exchange in `tetraloma-parallel/src/scatterer.rs` synchronises device buffers before the ranks agree on an error, which the native CPU backend does not need. `ThreadComm` reaches this code, but its ranks are threads of one process. Under MPI every rank is a process with its own GPU client, and the host-staged buffers go through the MPI library.
3. **CUDA with MPI is the real case,** and it has worked: on Locust the MPI targets passed on 2 ranks at M0, and 22 of 22 runs on 1 and 2 ranks at M9 (job 20261107185411-2220928). Both ranks shared the one GPU.
4. **What Metal costs.** 6 to 10.5 min per run in the reviews of M11 to M19, and the workarounds for Open MPI on macOS. The gate reviews record no failure that only this run found. The search covers what was written down.
5. **Machines.** Locust has one GPU, which another user can occupy, as on 2026-12-26. The A4000 workstation has no MPI library, and `scripts/hpc/remote-test.sh` rejects `--ranks` for it (ADR-0037). A check on 2026-12-26 found its GPU in the default compute mode, which lets several processes use it, 241 GB of free memory and a system libclang 14. Myriad has nodes with several GPUs, but is no routine fallback (ADR-0103).

Two processes on one GPU take turns: at M10 a kernel took about 315 µs instead of 17 µs (ADR-0062). That matters for timings, not for correctness.

## Options

1. **Keep the design as written.** GPU code under MPI stays covered, in f32, on a platform nobody is expected to use this way. CUDA with MPI stays untested.
2. **Drop the MPI tests on Metal, with no replacement.** The cheapest. No regular run then has GPU kernels under real MPI.
3. **Replace them with CUDA on 2 and 4 ranks,** on Locust or the A4000 workstation. This tests the real case, in f32 and f64. It needs Open MPI on the workstation and a change of the runner. It runs at gates and after some tasks, not on every change.
4. **Replace them with software Vulkan on 2 ranks in hosted CI.** It would run on every branch and need no shared machine. Nobody has tried it: the software driver uses all cores of the runner in each rank, and it is not a driver that users run. It could be added to option 3 later.

## Recommendation

Option 3, with these rules.

1. **The run.** `scripts/hpc/remote-test.sh locust --gpus 1 --ranks 4 -- scripts/mpi-test.sh 2 4`: every target of tetraloma-mpi-tests on 2 and on 4 ranks, which share the GPU. On 2 ranks each rank has one neighbour. On 4 ranks a rank can exchange with several neighbours at once, and some pairs of ranks can share nothing. Its time today is not known, and 4 ranks on one GPU have not been tried. The task measures both counts, checks that the memory of the workstation's GPU (16 GB) is enough for 4 processes, and splits the run by rank count or by `TETRALOMA_MPI_TESTS` if it does not fit the runner's limit.
2. **Machines.** Locust first. The A4000 workstation is the fallback, with Open MPI installed below `~/local_disk` in its Spack environment, in the version of Locust if it builds. Myriad stays a target for multi-GPU tests.
3. **When.** At a gate where it is due. `scripts/full-tests-due.sh` gets the row "CUDA, MPI on 2 and 4 ranks". The changes that matter are those of "MPI on two nodes", tetraloma-device and the CubeCL pin. A task that changes tetraloma-comm or tetraloma-parallel runs it once before its pull request is ready.
4. **The Mac keeps MPI for the CPU:** the native CPU backend on 1–4 ranks, and until M26 the CubeCL CPU runtime on 1 rank.
5. **Order.** The MPI tests on Metal stop when the CUDA run has passed on Locust or on the workstation and the issue "Full test runs" records the pass, not before.
6. `scripts/mpi-test.sh` still accepts `metal`, for diagnosis.

**What is lost.** GPU kernels under real MPI on 3 ranks: `ThreadComm` runs this count with GPU kernels, and hosted CI runs it with MPI. GPU code under MPI before every merge: a fault can be found at the gate instead, except after the tasks of rule 3. Metal with MPI is then untested, and the user book says so.

**What it does not test.** One GPU per rank, and GPU-aware MPI (deferred, ADR-0059).

## Changes if accepted

- Design sections: 14 (the book's MPI programs run under `mpirun` on the CPU and on CUDA, there on 2 and 4 ranks); 16 (targets table: rows Local Mac, Locust, A4000 workstation); 17 (the same rows: "MPI up to 4 ranks" on the Mac becomes "CPU MPI up to 4 ranks", and "no MPI" goes from the A4000 row; "When the fallbacks run"); 18 (`CI matrix`: rows local and gh200); 25 (`Standing matrix`: CUDA with MPI on 2 and 4 ranks at a gate where it is due).
- Roadmap: M26, last acceptance bullet: "local Mac CPU/Metal/MPI (1–4 ranks)" becomes "local Mac CPU, Metal and CPU MPI (1–4 ranks)", and CUDA MPI on 2 and 4 ranks is added.
- Amends ADR-0034 (the local MPI rule), ADR-0037 and ADR-0093 (no MPI on the workstation), and ADR-0103 (the table of the full runs).
- Interfaces and tests: no public interface, tolerance or test content changes. Protected paths (§23): none changes behaviour; the MPI rank guard stays in the pull request set.
- Process documents, in the task that makes them true: `AGENTS.md` (rule 11, Test targets; Checks, `full` and `milestone`); the hpc-test and review skills; `.claude/agents/test-runner.md`; `docs/dev-environment.md`; the book's chapters on devices and MPI.
- Plans and tasks affected: none open. #428 does not depend on this. M26's plan uses these rules.
- New task, before M26's gate. This section gives it the job of changing the check commands and the runner (`AGENTS.md`, rule 3). **CUDA MPI on 2 and 4 ranks:** Open MPI on the workstation; `--ranks` up to 4 for `a4000` in `scripts/hpc/remote-test.sh` and its tests; the new row of `scripts/full-tests-due.sh` with tests, and its row in the issue; one run on Locust and one on the workstation with their times, where a machine that cannot be reached is named; then the end of the MPI tests on Metal in the documents above.

## Decision

> I accept ADR-0104 as written, please apply it, 2026-12-26, said to the agent in a session.

Option 3 applies as written.
