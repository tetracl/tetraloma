# Development environment

This file records the development and test targets of tetraloma: how to reach them, how jobs run there, and the versions found on them. Milestone E0 fills in every field marked *(E0)* and keeps the file current afterwards. The rules for when each target is used are in `docs/design.md`, section 17, "Development environment and test targets", and in `AGENTS.md`, rule 11.

Personal details (user ids, host names that are not public, project codes) never go in this file. They live in `scripts/hpc/targets.env`, which git ignores.

## Targets

| Target | Hardware | Access | Role |
| --- | --- | --- | --- |
| Local Mac (`local`): M6 Mac mini | Apple M6, macOS 27.2, arm64; 24 GB; 12 cores in three performance levels (2 Super, 4 Performance, 6 Efficiency) | local | Claude Code; native CPU backend (f32, f64) and Metal (f32) on every change; MPI on the CPU on 1–4 ranks (ADR-0104), with the hwloc workaround (Notes on the local Mac) |
| Myriad V100 | E and F nodes: 36 cores (Xeon Gold 6140 or 6240), 192 GB RAM, 2 × V100 (compute capability 7.0) | SGE: `-l gpu=N` with `-ac allow=EF` | multi-GPU tests, architecture comparisons and requests of the maintainer; no routine fallback (ADR-0014, ADR-0103) |
| Myriad A100 | L nodes: 36 cores, 192 GB RAM, 4 × A100 40 GB (compute capability 8.0) | SGE: `-l gpu=N` with `-ac allow=L` | second CUDA architecture; as the V100 (no CUDA 13: Myriad's driver supports CUDA 12.4) |
| Myriad CPU (`myriad-cpu`) | D nodes: 36 cores (Xeon Gold 6240, AVX-512), 192 GB RAM, no GPU | SGE: `-ac allow=D`, no `-l gpu`; `--cores 36` for the whole node; the job sets `TETRALOMA_TEST_DEVICE=cpu` | CPU-only runs that the maintainer asks for (ADR-0016, ADR-0103) |
| Private AVX-512 VM | Ice Lake, 7 vCPUs, about 30 GiB RAM, 800 GiB data volume | SSH via `scripts/remote-dev.sh` | first choice for suitable non-MPI CPU checks and standalone benchmarks previously on Kathleen (ADR-0097) |
| Kathleen (`kathleen`) | 190 diskless nodes: 2 × 20 cores (Xeon Gold 6248, Cascade Lake, AVX-512), 192 GB RAM, Omni-Path; RHEL 9.6 | Slurm (runner kind `slurm`), whole nodes, at most two per job (`--nodes 1` or `2`); QoS `singlenode`, `test` or `small`; the job sets `TETRALOMA_TEST_DEVICE=cpu` | CPU checks beyond the VM's capacity or when unavailable, prescribed CPU benchmarks (CpuSimd512); MPI beyond 4 ranks; two-node MPI at a gate when it is due (ADR-0016, ADR-0097, ADR-0103) |
| Locust | NVIDIA GH200 Grace Hopper: Grace aarch64 CPU, Hopper GPU (compute capability 9.0) | UCL ARC experimental system; SSH to the node itself (alias `locust`, keys); open multi-user node without a scheduler (runner kind `direct`) | CUDA platform for every run: after every task that changes kernels, at every milestone gate, for the full-range runs, and for benchmarks (ADR-0014, ADR-0103); MPI on CUDA on 2 and 4 ranks (ADR-0104); aarch64 host and Hopper GPU |
| A4000 workstation (`a4000`) | Departmental workstation: one NVIDIA RTX A4000 16 GB (compute capability 8.6), AMD Ryzen Threadripper 3970X (32 cores, 64 threads, AVX2), 251 GB RAM; Ubuntu 22.04 | SSH to the node (alias in `targets.env`, keys); open multi-user node without a scheduler (runner kind `direct`, plus `scripts/remote-dev.sh`) | routine `quick`/`full` CPU build, `clippy` and CPU test offload from the local Mac (ADR-0093); first CUDA fallback and fourth architecture (ADR-0037), also for MPI on CUDA on 2 and 4 ranks (ADR-0104); no CPU benchmarks |
| Hosted CI | GitHub Actions, `ubuntu-24.04` x86-64 runners (the MPICH jobs: `ubuntu-26.04`) | automatic | native CPU backend, Vulkan (software), MPICH and Open MPI, conformance |

The design names the local machine by role, "the local Mac"; this file names the current one (ADR-0034). **From 2026-12-21 until about 2027-01-09 the M6 Mac mini is not available, and the local Mac is the M3 Max again** (macOS 27.3, 64 GB, 40 GPU cores): Metal and other local runs of this time are from it, and records name it. Until 2026-11-01 it was an Apple M3 Max (64 GB, 12 performance and 4 efficiency cores); its records below stay as history.

Myriad also has U and V nodes with 4 × A100 80 GB. The runner uses L nodes unless a test needs the larger memory.

The project was renamed to tetraloma in E1 (ADR-0066). The directories on the remote targets (the runner's bases, the Kathleen, Locust and A4000 roots, `partition-libs/` and the Myriad LLVM build) keep their pre-rename names until a cleanup after E1 (plan E1, question 3); `targets.env` names them, and this file shows the names a new setup uses.

## One-time setup (you, before E0)

1. **Accounts.**
    - **Myriad:** every UCL Research Computing account includes Myriad. Apply through the Research Computing sign-up process if you do not have one.
    - **Locust:** one of UCL ARC's experimental "Project Contender" systems. Request access from ARC (James Legg) with a short statement of use, for example "portability and performance testing of a GPU mesh library on Grace Hopper". ARC says these systems are not meant for large production runs.

2. **SSH keys.** Create a key on the local Mac if you have none (`ssh-keygen -t ed25519`) and install it on Myriad (`ssh-copy-id myriad`) and on Locust. Off campus, the UCL SSH gateway accepts keys only.

3. **SSH configuration.** Add host aliases to `~/.ssh/config`. Connection sharing lets Claude's non-interactive commands reuse one authenticated connection:

    ```text
    Host ucl-gateway
        HostName ssh-gateway.ucl.ac.uk
        User <ucl-id>

    Host myriad
        HostName myriad.rc.ucl.ac.uk
        User <ucl-id>
        # Off campus without the UCL VPN:
        # ProxyJump ucl-gateway
        ControlMaster auto
        ControlPath ~/.ssh/cm-%r@%h:%p
        ControlPersist 8h
        ServerAliveInterval 60
        ConnectTimeout 15

    Host locust
        HostName <host name from ARC>
        User <ucl-id>
        # ProxyJump ucl-gateway, if ARC requires it
        ControlMaster auto
        ControlPath ~/.ssh/cm-%r@%h:%p
        ControlPersist 8h
        ServerAliveInterval 60
        ConnectTimeout 15
    ```

    At the start of a working day, open the shared connections once in a terminal, answering any password or second-factor prompt: `ssh myriad true` and `ssh locust true`. Claude cannot answer prompts.

4. **Local tools on the local Mac.**

    | Tool | Install | Used for |
    | --- | --- | --- |
    | Xcode command-line tools | `xcode-select --install` | compilers, Metal |
    | rustup | rustup.rs; `rust-toolchain.toml` then installs Rust 1.99 | everything |
    | Claude Code ≥ 2.1.286 | as documented by Anthropic | the workflow |
    | Open MPI or MPICH (one of them) | Homebrew | local MPI runs; hosted CI covers the other |
    | rsync 3.x | Homebrew (the rsync that ships with macOS may lack the filter options the runner uses) | the remote-test runner |
    | Gmsh, one pinned version: the PyPI wheel `gmsh==4.15.2` | `.venv/bin/pip install gmsh==4.15.2` (`scripts/check-local-tools.sh` checks the pin) | the M4 fixture corpus (`scripts/fixtures/gmsh/generate.py`) |
    | The M5 Python oracles, pinned: `vtk==9.7.1` and `meshio==5.3.5` (ADR-0024) | in `.venv`, see below (`scripts/check-local-tools.sh` checks the pins) | `scripts/oracles/vtk_oracle.py` (the M5 VTK tests) and `scripts/fixtures/vtk/generate.py` (the VTK-written reference cells) |
    | Basix, one pinned version: `fenics-basix==0.11.0` (ADR-0071) | `.venv/bin/pip install fenics-basix==0.11.0` (`scripts/check-local-tools.sh` checks the pin) | the M11 Basix oracle fixtures (`scripts/fixtures/element/generate.py`) |
    | Symfem, one pinned version: `symfem==2025.12.0` (ADR-0080) | `.venv/bin/pip install symfem==2025.12.0` (`scripts/check-local-tools.sh` checks the pin) | the M12 Symfem DOF-count oracle fixture (`scripts/fixtures/element/generate.py`) |
    | HDF5 built with MPI, 1.10.10 to 2.2.0 | Homebrew (`hdf5-mpi`, 2.2.0 on the Mac mini); builds with the `hdf5` feature set `HDF5_DIR=/opt/homebrew/opt/hdf5-mpi` (`scripts/check-local-tools.sh` checks it) | M8 VTKHDF output (Parallel I/O (M8)) |
    | Scotch with PT-Scotch 7.0.14, and METIS (5.1.0) | Scotch: `scripts/hpc/build-partition-libs.sh <prefix>` (`<prefix>/scotch-7.0.14`); Homebrew's `scotch` (7.0.18 on the Mac mini) may stay installed but is not used (ADR-0034); METIS: Homebrew (`metis`) | M7's `scotch` and `ptscotch` features; the `metis` feature builds its own METIS |
    | Accelerate (macOS; OpenBLAS on Linux), and network access to codeberg.org | with the Xcode command-line tools; Linux: `libopenblas-dev` | the conformance crate (`conformance/`, the pinned ndelement commit) |
    | mdBook 0.5.3 and mdbook-katex 0.10.0 | `scripts/install-doc-tools.sh` (`cargo install --locked` into `~/.cargo/bin`) | the user book and its checks (User documentation (D1)) |

    **Python environment.** One virtual environment at the repository root, `.venv` (git-ignored), holds every pinned Python package:

    ```sh
    python3.14 -m venv .venv      # vtk 9.7.1 has no wheel for Python 3.15 (Homebrew's python3)
    .venv/bin/pip install vtk==9.7.1 meshio==5.3.5 gmsh==4.15.2 fenics-basix==0.11.0 symfem==2025.12.0
    scripts/check-local-tools.sh    # checks the five pins
    ```

    pip needs pypi.org and files.pythonhosted.org. Inside Claude Code's sandbox the filtering proxy breaks pip's certificate check, so the install runs outside it. Every git worktree needs its own `.venv`, or `TETRALOMA_PYTHON`. `scripts/setup-worktree.sh` does all of this in a new worktree, with the pins of `scripts/check-local-tools.sh`, and also copies the git-ignored `scripts/hpc/targets.env` from the main checkout; it keeps existing files.

    The M5 tests run `scripts/oracles/vtk_oracle.py` with `TETRALOMA_PYTHON`, else `<repo>/.venv/bin/python`. A missing interpreter, or one without the pinned versions, fails the test with the install command; `TETRALOMA_SKIP_PYTHON=1` skips the oracle checks instead and says so (ADR-0024, item 11). Remote CUDA runs set `TETRALOMA_SKIP_PYTHON=1`: the targets have no VTK, and the oracles check host-side files. meshio reads only the inline-base64 VTU files of these tests (ADR-0025).

5. **Runner configuration.** After E0 has created `scripts/hpc/targets.example.env`, copy it to `scripts/hpc/targets.env` and fill in your aliases and paths.

## Myriad reference

From the UCL Research Computing documentation; E0 checks each item against the live system.

- **Scheduler:** SGE. Submit with `qsub`; monitor with `qstat` and `qstat -j <id>`; read errors with `qexplain <id>`; delete with `qdel <id>`; list finished jobs with `jobhist` (module `userscripts`); list node types with `nodetypes`.
- **GPU requests:** `#$ -l gpu=1`, `gpu=2` or `gpu=4`. Restrict to V100 with `#$ -ac allow=EF` and to A100 40 GB with `#$ -ac allow=L`. Keep these options inside the job script rather than on the command line, so `scriptfor <id>` shows them.
- **Other requests:** wall-clock time with `#$ -l h_rt=H:M:S`; memory per core with `#$ -l mem=…`.
- **Limits:** 72 hours of wall-clock time for 1 core and 48 hours for 2–36 cores. Home is also scratch, with a 1 TB quota (`gquota`).
- **Login nodes:** for managing files, compiling and short tests (under 15 minutes). Everything else runs as a job.
- **MPI with GPUs:** runs within a single node only.
- **Building against `libcuda`:** UCL notes that code linking against `libcuda` must be built on a GPU node. CubeCL does not link it: cudarc loads `libcuda` and NVRTC at run time, so builds need no driver library. cudarc does read the CUDA version at build time, from `nvcc --version`; without `nvcc` it silently assumes the newest CUDA it knows (13.x, feature `fallback-latest`). Every CUDA build must therefore run with the toolkit module loaded, as in the job.

### Checked by E0 (T6, 2026-10-17 and 18)

- **Login nodes:** Red Hat Enterprise Linux 7.9, kernel 3.10, glibc 2.17, bash 4.2, rsync 3.1.2, git 2.32 (module, loaded by default). Rust comes from rustup in the remote home (installed without changing `PATH`; the runner adds `~/.cargo/bin`), and the fetch step installs the toolchain of `rust-toolchain.toml`.
- **Compute nodes:** the V100 E nodes run the same RHEL 7.9 (glibc 2.17) and have no internet access (probe job: Xeon Gold 6240 with AVX-512, Tesla V100-PCIE-32GB, driver 550.127.05 = CUDA 12.4). Apptainer 1.2.4 is installed on login and compute nodes, in setuid mode; user namespaces are disabled, so images cannot be built from definition files on Myriad.
- **SSH:** key-only logins through the gateway work non-interactively (`BatchMode=yes`); each connection takes about 2 s without connection sharing.
- **Node types (`nodetypes`):** 16 E nodes (36 cores, 188 GB) and 6 L nodes (36 cores, 188 GB); no F nodes are listed. Also 1 U and 2 V nodes (48 cores, 251 GB), D, B and T nodes.
- **Modules:** CUDA up to 12.2.2 (`cuda/12.2.2/gnu-10.2.0`, which sets `CUDA_PATH`); no CUDA 13 module. NVIDIA HPC SDK up to 24.5. GCC up to 10.2.0 (`compilers/gnu/10.2.0` with `gcc-libs/10.2.0`); clang only 8.0.0. Open MPI 4.1.1 (gnu-4.9.2, the default) and 4.0.5 (gnu-10.2.0); Intel MPI up to 2021.11. Environment Modules 5.3.1.
- **Default environment:** the Intel 2018 compilers and Intel MPI are loaded by default, so the job's module lines start with `module purge`. `/usr/bin/cc` stays GCC 4.8.5 even with the GNU module loaded, and rustc links with `cc` by default; the module lines therefore set `CC=gcc`, `CXX=g++` and `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=gcc`. The shell function `module` is defined by the login shell but not exported, so the runner sources `$MODULESHOME/init/bash` in `bash -s` sessions and in jobs.
- **SGE requests:** `gpu` (per job), `memory` (`-l mem=…`, consumable per slot), `tmpfs` (per job, default 10G) and `h_rt`. Parallel environments include `smp` (one node) and `mpi`. The runner uses `-pe smp {cores}` for `--cores` and `--ranks` (GPU MPI runs stay within one node) and `-l mem=4G` per slot, so `--cores 36` asks for 144 GB of the 188 GB of a node.
- **Fetch step:** `cargo fetch`, then `cargo check` with the command's features on the login node, which runs the build scripts; jobs build offline in their own target directory. With `XDG_DATA_HOME` set as below, the LLVM bundle comes from the Spack build and nothing is downloaded.
- **Filesystem:** writing many small files into home (myriadfs) from a compute node is very slow: Spack's install of LLVM's headers took over two hours, against about 20 min for compiling LLVM on node-local disk.
- **Smoke run:** `remote-test.sh myriad-v100 --cores 8 -- cargo run --release --manifest-path tools/env-check/Cargo.toml --features cuda` passed on 2026-10-18 (job 172549): `ptx_sm70`, CUDA 12.2 toolkit ≤ driver 12.4, compiler path `llvm`, f32, f64 and histogram checks pass. Queue wait 450 s, build 1829 s on 8 cores from a clean target directory, command 396 s. The checks took 26–147 s each because the kernel caches were new and on myriadfs; see "Kernel caches".
- **Kernel caches (E0 T7, jobs 175329 and 175391):** on myriadfs, a new entry in the CUDA driver's JIT cache (`~/.nv/ComputeCache`) costs about 2 min per kernel, and creating CubeCL's cache database (`~/.cache/cubecl`, CubeCL's fallback when no `Cargo.toml` lies above the working directory) about 3 min. With both on the job's node-local `$TMPDIR` (a 10 GB tmpfs), env-check takes 1.9 s, the same as with the JIT cache disabled. The job script therefore sets `CUDA_CACHE_PATH` and `XDG_CACHE_HOME` below `$TMPDIR` and records them in the prologue (`kernel caches:`). Once the repository has a workspace `Cargo.toml` (M0), CubeCL 0.11 keeps its database in `<outermost Cargo.toml dir>/target/environment` instead, which is on myriadfs again (for env-check too, whose manifest lies inside the tree). No environment variable moves it; a `cubecl.toml` does, and the innermost one on the walk up from the working directory wins. Every job therefore writes `<tree>/cubecl.toml` with `[environment] path = "global"`, which puts the database in `$XDG_CACHE_HOME/cubecl`, below `$TMPDIR`; the prologue records it (`cubecl database=`). The file's content is the same for every job, so V100 and A100 jobs sharing a tree cannot point each other at another node's `$TMPDIR`. `/cubecl.toml` is git-ignored, so the sync neither copies nor deletes it (M0 T6).
- **MPI:** the Open MPI 4.0.5 module built with GCC 10 needs `numactl/2.0.12`, `binutils/2.36.1/gnu-10.2.0` and `ucx/1.9.0/gnu-10.2.0`. rsmpi's bindgen needs libclang; the only one on Myriad is LLVM 8 (`llvm/8.0.0/gnu-4.9.2`), which the module lines pass with `LIBCLANG_PATH` and `CLANG_PATH` without loading that module, whose `bin/` and `LIBRARY_PATH` would come before the Spack-built LLVM. bindgen 0.72 asks for libclang 9 or newer, but the bindings it generates with libclang 8 work for env-check. This Open MPI is not CUDA-aware (relevant for M10).
- **Acceptance (E0 T7, 2026-10-18):** `scripts/hpc/acceptance.sh myriad-v100` passed in two runs from the same sources: `gpus2` (job 175401), then `turnaround nvrtc fail max-wait` (jobs 175462–175496). The failing command exited 3 and its error was the summary's first failure. The `--max-wait 00:02:00` run was deleted while still queued, with exit status 124. `status.sh` was empty afterwards.
- **A100 acceptance (E0 T8, 2026-10-18 and 19):** `scripts/hpc/acceptance.sh myriad-a100` passed in two runs from the same env-check sources, after one warm-up job that built the A100 target directory (job 177336, 8 cores): `turnaround nvrtc fail max-wait` (jobs 177590–186144), then `gpus2` (job 186145), whose first attempt (job 178649) was deleted after its 4 h `--max-wait` in the queue. The L nodes run the same system, driver (550.127.05) and module lines as the E nodes, with Xeon Gold 6240 CPUs. `status.sh` was empty afterwards.

### Myriad CPU-only D nodes (`myriad-cpu`, M3s T7)

- **Target:** `scripts/hpc/remote-test.sh myriad-cpu --cores 36 -- <command>`. The job script (`jobs/myriad-cpu.sh`) asks for `-ac allow=D` and no `-l gpu`; the runner rejects `--gpus` and exports `TETRALOMA_TEST_DEVICE=cpu`. The target shares Myriad's host, base directory (one tree per branch, with its own `target/myriad-cpu/`), cores and memory requests with the V100; its module lines are the V100's login-node lines (no CUDA module) and `MYRIAD_CPU_CUDA_PATH` is empty.
- **Slots:** the CPU backend's threads follow the job's slots (E0: 8 hardware threads in an 8-slot job), so CPU work always asks for `--cores 36`; without `--cores` the runner prints a note and the job has one slot. `--cores 36` with `-l mem=4G` asks for 144 GB of the node's 192 GB. The prologue records `slots:` and `cpus:` (`nproc` without the OMP variables, the online CPUs, and `OMP_NUM_THREADS`).
- **Smoke job:** none has run. Job 10224 (2026-10-24, `--cores 36 --time 02:00:00`, `cargo test --release -p tetraloma-device`) and a second job with `--cores 8` (10309) were still queued that evening, when Kathleen took over the CPU-only runs (ADR-0016); both were cancelled with `cancel.sh` before they started. `myriad-cpu` has therefore not run a job live: the first fallback run doubles as its smoke check, and a failure there is a runner bug to fix before its results count.

### CubeCL's LLVM on Myriad (ADR-0004)

**Out of date since M27.T1.** CubeCL 0.11.4 uses tracel-llvm-bundler 23.1.0-5; the LLVM on Myriad is laid out for 23.1.0-3, as described below. Before Myriad is next used, change the version in `scripts/hpc/spack/`, build LLVM again and run env-check there (ADR-0110, point 6).

cubecl-cuda (both `cuda` and `cuda-cpp`) and cubecl-hip need cubecl-llvm, whose build script downloads a prebuilt LLVM (tracel-llvm-bundler 23.1.0-3: LLVM 23.1.0) that needs glibc ≥ 2.34. On Myriad the same LLVM version is built with Spack and laid out where the bundler looks for it: `$XDG_DATA_HOME/tracel/tracel-llvm-23.1.0-3/` with the sentinel file `.tracel-llvm-installed`, which makes the bundler skip its download. The binaries link with LLD, because RHEL 7's GNU ld 2.27 resolves archives in one pass and misses LLVM symbols that only pliron-llvm uses.

1. On a Myriad login node, in the runner's tree: `bash scripts/hpc/spack/setup.sh`. It installs Spack 1.2.2 in `~/spack` if missing, renders the environment into `~/tetraloma-llvm` (`TETRALOMA_LLVM_ROOT`), concretizes and fetches every source.
2. `cd ~/tetraloma-llvm && qsub build-llvm.sh`: a CPU-only job (36 cores, `h_rt` 6 h) that installs LLVM and lld, creates the bundler layout and `lld-bin/ld.lld`, and prints `llvm-config`. Progress is in `progress-<job id>.txt`.
3. In `targets.env`, LOGIN_MODULES and MODULES export `XDG_DATA_HOME=$HOME/tetraloma-llvm/xdg PATH=$HOME/tetraloma-llvm/lld-bin:$PATH` after loading GCC 10.

The Spack build matches the bundle: LLVM 23.1.0, Release, static, RTTI, no assertions, targets X86, NVPTX and AMDGPU, 122 LLVM and 6 lld libraries; `llvm-config --system-libs` is `-lrt -ldl -lpthread -lm`. Binaries need at most `GLIBC_2.16` and, at run time, GCC 10's `libstdc++` (`gcc-libs/10.2.0`). Spack builds its own Python and Perl (RHEL 7's are too old or depend on module variables) and uses Myriad's GCC 10.2 and cmake 4.1.2.

## Remote Rex sessions

On the Mac, register each supported SSH alias as the same label in Rex
(`rex hosts add ALIAS ssh://ALIAS`). Confirm the label in `rex hosts list`.
Use the git-ignored `scripts/hpc/targets.env` to select the A4000 and private VM
aliases. Set `TETRALOMA_REX_HOSTS` to the two space-separated aliases under
the `# Rex SSH sessions` comment. Keep that setting outside the VM conditional.
The runners preserve an existing SSH agent socket. If it is missing, they
try the macOS login agent for their own processes. They install nothing.

- The Mac needs Rex and Python 3. The remote machines need Rex, and CPU
  workers need Python 3, Bash, flock and the usual Linux command-line tools.
  Only use matching Rex and SSH destinations. A fresh session appears on
  the selected remote host for each run. The runner prints the full session
  and pane IDs. Readiness checks and dry runs do not start a session.
- For CPU builds and tests, use the usual `scripts/remote-dev.sh` commands.
  The Rex worker holds the same exclusive lock from before sync through
  command completion. The synchronous SSH client dispatches the command
  after rsync succeeds and follows stdout and stderr. Losing SSH during
  staging or sync can abort preparation. A worker that never receives its
  start signal times out after 30 minutes, allowing an active sync to finish.
- After dispatch, an interrupted connection leaves the worker and lock on
  the remote machine. The client reconnects up to twice using independent
  byte offsets for stdout and stderr. The command runs once. An explicit
  interrupt or termination asks Rex to stop the run. If monitoring fails
  entirely, the client exits with 125 and prints the session ID, pane ID and
  remote job directory. Before retrying, use `rex -S ALIAS capture -s SESSION_ID -b PANE_ID --trim`
  and inspect the job directory under `DEV_BASE/.locks/`. A completed job
  has `stdout`, `stderr` and `status` files. Collect the result, then close
  the dedicated session with `rex -S ALIAS kill SESSION_ID` after checking
  its layout. Close just the runner pane if the session contains other work.
- The A4000 CUDA fallback still runs through `scripts/hpc/remote-test.sh a4000`.
  A separate Rex pane follows the job log. The detached job, its timeout,
  cancellation and results stay under the HPC runner. Use `scripts/hpc/status.sh`
  if contact is lost. Locust, Kathleen, Myriad and hosts absent from the
  private list keep their existing workflows.
- Normal completion collects results and closes the dedicated session,
  including on test failure. Cleanup leaves any unrelated panes alone.
  If Rex cannot be reached during cleanup, use the printed IDs once access
  returns. Never retry a submission solely because a connection failed.

## Private AVX-512 VM (ADR-0097)

Use the VM first for non-MPI CPU correctness checks that would otherwise
run on Kathleen, including AVX-512 gate checks. Allow room for the OS and
compiler within seven vCPUs and about 30 GiB of usable RAM (no swap).
Keep the requested input sizes, precision, thread-count cases and test filters.
Use Kathleen directly for MPI assigned to it, prescribed benchmark runs,
Cascade Lake or NUMA requirements, or jobs that exceed this capacity.
If the VM is unavailable or the runner cannot execute the requested command,
record why and use Kathleen. A failed test is a finding. A passing run needs no duplicate.

### Configuration

The VM runs Ubuntu 26.04 on virtual Ice Lake CPUs with AVX-512F/BW/DQ/VL.
Keep the SSH alias and absolute paths in the git-ignored
`scripts/hpc/targets.env`. Add this block after the ordinary settings,
replacing the angle-bracket placeholders. The switch applies to one command.
Without it, the A4000 profile still handles routine development offload.

```sh
if [ "${TETRALOMA_AVX512_VM:-0}" = 1 ]; then
    DEV_HOST='<private SSH alias>'
    DEV_BASE='<absolute project root on the data volume>/dev'
    DEV_MODULES='. <absolute project root on the data volume>/env.sh && export TETRALOMA_EXPECT_SIMD_TIER=avx512'
    DEV_PYTHON="$DEV_BASE/.venv/bin/python"
    DEV_BUILD_JOBS=6
    DEV_CPU_THREADS=7
    DEV_TEST_THREADS=1
    DEV_NICE=0
    DEV_REQUIRE_LOCAL_DISK=0
fi
```

The VM uses its own data mount. Its `env.sh` checks the mount before use,
sets `HOME`, `CARGO_HOME`, `RUSTUP_HOME`, `XDG_CACHE_HOME` and `TMPDIR`
on that volume and prepends Cargo's bin directory to `PATH`. Install the
toolchain in `rust-toolchain.toml` with rustfmt and Clippy, C/C++ build
tools, CMake, Clang, pkg-config, rsync and flock. Use Python 3.14 for
`dev/.venv` with the pins in `scripts/check-local-tools.sh` and Linux
runtime libraries for VTK and Gmsh. The runner locks the VM across sync
and execution, with one source tree per branch and a shared Cargo target.

### Running a check

From a configured worktree, confirm that `--dry-run` selects the private
host and seven CPU threads before `--check`. An old copy of the settings
can still select the A4000. The SIMD test checks the active tier against
the value exported by the remote profile. For other suites keep the
requested CPU backend and replace the Cargo arguments with the plan's.

```sh
TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh --dry-run -- cargo test -p tetraloma-device
TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh --check
TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh -- cargo test --release -p tetraloma-device --lib --test integration simd::
```

### Standalone CPU benchmarks on the VM

Prefer the VM for a non-MPI benchmark if its resource needs fit and a
same-VM comparison answers the question. Keep policy measurements and
prescribed platform comparisons on the machines in §8, including the
one-socket Kathleen series. The development runner rejects benchmarks.

1. On the Mac, run `expected=$(git rev-parse HEAD)` and
   `git archive --format=tar -o "${TMPDIR:-/tmp}/$expected.tar" "$expected"`.
   Transfer this archive into the private project root by SFTP.
   Record the commit ID and use a separate file for each concurrent transfer.
2. In an interactive Bash shell on the private VM, start in that project root.
   Set `archive` to the transferred file, `expected` to the recorded commit,
   and `backend` to the plan's CPU selector. The example builds the primitive
   throughput binary. Substitute the planned binary and its arguments.
   Inspect load with `vmstat` before and after timing (ignore the first,
   cumulative sample). Proceed only when idle. Reject results with competing
   work or CPU steal during measurement.

   ```bash
   (
       set -eu
       . ./env.sh
       root=$PWD
       mkdir -p dev/.locks
       exec 9>dev/.locks/dev.lock
       flock -n 9
       test "$(git get-tar-commit-id < "$archive")" = "$expected"
       tree=$(mktemp -d "$root/bench.XXXXXXXX")
       # Fresh mtimes prevent stale builds when comparing older commits.
       tar -mxf "$archive" -C "$tree"
       cd "$tree"
       export TETRALOMA_TEST_DEVICE="$backend" TETRALOMA_CPU_THREADS=7
       export TETRALOMA_BENCH_COMMIT="$expected" TETRALOMA_HPC_TARGET=avx512-vm
       export CARGO_TARGET_DIR="$root/bench-target" CARGO_BUILD_JOBS=6
       cargo build --release -p tetraloma-bench --bin primitive_throughput
       vmstat 1 3
       printf 'Idle and ready to measure? [y/N] '
       read -r ready
       test "$ready" = y
       stop_monitor() {
           kill "$monitor" 2>/dev/null || true
           wait "$monitor" 2>/dev/null || true
       }
       vmstat 1 9>&- > "$tree/load.log" &
       monitor=$!
       trap stop_monitor EXIT
       trap 'exit 1' INT TERM HUP
       "$CARGO_TARGET_DIR/release/primitive_throughput" --out "$tree/result.json"
       stop_monitor
       trap - EXIT INT TERM HUP
       vmstat 1 3
       printf 'Review %s/load.log before using %s/result.json\n' "$tree" "$tree"
   )
   ```

3. Record the VM label, CPU model, commit, backend, threads, inputs, repetitions
   and load observations with the result. Compare only runs on the same VM
   under matching conditions. Never label this as a Kathleen result.

## Kathleen reference (`kathleen`, M3s T19, ADR-0016)

Set up on 2026-10-24. The fmm project's `tools/kathleen/README.md` and `machine.md` (in its own repository) hold the measured machine facts this target relies on.

- **Target:** `scripts/hpc/remote-test.sh kathleen [--nodes 1|2] [--ranks N] [--time HH:MM:SS] -- <command>`. Jobs take whole nodes: one node under QoS `singlenode` (at most 6 h), two nodes under `test` (up to 1 h, high priority) or `small` (beyond 1 h, at most 48 h). The runner rejects `--gpus`, more than two nodes and more than 40 ranks per node; it ignores `--cores`. With `--ranks N` on two nodes it exports `TETRALOMA_MPIRUN_FLAGS=--map-by node`, so `scripts/mpi-test.sh` spreads the ranks over both nodes. Slurm job ids are digits, like SGE's: `cancel.sh` tries the SGE targets first, then the Slurm ones.
- **Job script** (`jobs/kathleen.sh`): `--ntasks-per-node=40` (a slot per core for `mpirun`), output to `results/slurm-<id>.log` (moved to `results/<id>/slurm.log`). Before the shared part it unsets the batch step's `SLURM_STEP_ID=-5` (otherwise Open MPI 4.1 aborts every MPI singleton that `cargo test` starts), puts Open MPI's session directories on `/dev/shm`, sets `PSM2_TID=0` (PSM2's TID path corrupted data between nodes in the fmm project's runs), and binds the batch shell to the first hardware thread of each physical core (Slurm gives it all 80 threads; the CPU backend takes one thread per CPU it may use). `TMPDIR` stays Slurm's private per-job `/tmp` (RAM; the nodes are diskless), which also holds the kernel caches.
- **Layout:** a root of its own, `<scratch>/tetraloma` (`/scratch/scratch/<user>/tetraloma`), next to other projects' roots and independent of them: `src/` (the runner's base, one tree per branch), `rust/cargo` and `rust/rustup`, `home/` (stand-in `HOME`), `cache/`, `share/` (the tracel-llvm bundle), `config/`, `state/`, `tmp/` (`TMPDIR` on the login node). Home and Scratch share one 250 GiB quota (159 GiB in use by other projects on 2026-10-24): keep one tree.
- **Settings** (`targets.env`, git-ignored): `KATHLEEN_LOGIN_MODULES` and `KATHLEEN_MODULES` are one single-quoted line: `module purge`; `ucl-stack/2026-03`, `compilers/gcc/12.3.0/gcc-12.3.0`, `mpi/openmpi/4.1.6/gcc-12.3.0`, `cmake/3.30.5/gcc-12.3.0` and the hidden `llvm/17.0.6/gcc-12.3.0-zzkohqr` (libclang for rsmpi's bindgen); `HOME`, the XDG directories, `CARGO_HOME` and `RUSTUP_HOME` below the root, `TMPDIR` below it on the login node only; `unset RUSTUP_TOOLCHAIN`; cargo on `PATH`; `LIBCLANG_PATH=$(llvm-config --libdir)`; `CC` and `CXX` back to the gcc module's (the llvm module sets clang); the gcc module's `lib64` first on `LD_LIBRARY_PATH` (CubeCL's prebuilt LLVM needs its libstdc++). `CUDA_PATH`, `CORES_REQUEST` and `MEM_REQUEST` are empty.
- **One-time setup** (login node, downloads only): create the root's directories, then install rustup into it with `CARGO_HOME`, `RUSTUP_HOME` and `HOME` set as above: `sh rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain none`. The runner's fetch step installs the toolchain of `rust-toolchain.toml`, fetches the crates and downloads the LLVM bundle (the prebuilt bundle works on RHEL 9). Done on 2026-10-24: rustup 1.29.2; the first fetch installed Rust 1.99 and the bundle.
- **Smoke jobs:** the first one-node job (608316, 2026-10-24, `cargo test --release -p tetraloma-device`) stayed pending with `ReqNodeNotAvail`: every node had failed the health check and was drained or draining ahead of the `rdss-upgrade` maintenance from 2026-10-27 08:00. It was cancelled with `cancel.sh`, which exercised the Slurm cancel path. Kathleen accepted jobs again on 2026-10-26: the one-node smoke job 608431 (`nproc` 40; `cargo test --release -p tetraloma-device` passed) and the two-node job 608438 (`--ranks 4`, `scripts/mpi-test.sh 2 4` passed under Open MPI 4.1.6) both passed.
- **Partitioner libraries** (M7 T7): Kathleen has no Scotch, METIS or ParMETIS module. `scripts/hpc/remote-test.sh kathleen -- scripts/hpc/build-partition-libs.sh` builds them in a job from pinned, checksummed sources (the compute nodes reach the internet) into `src/partition-libs/` beside the trees: Scotch 7.0.14 with PT-Scotch (threaded, `MPI_THREAD_MULTIPLE` off, so without `SCOTCH_PTHREAD_MPI`; ADR-0029 item 13) in `scotch-7.0.14/`, and ParMETIS 4.0.3 with the METIS 5.1.0 of its tarball (static `libmetis.a`, also linked into `libparmetis.so`) in `parmetis-4.0.3/`, all with Open MPI 4.1.6 and gcc 12.3.0. The script skips a library whose stamp matches, so rerunning it costs nothing. `KATHLEEN_MODULES` ends with the exports the script prints: `SCOTCH_DIR`, `PARMETIS_DIR` and `METIS_DIR` (the ParMETIS prefix), `CPATH` (for the `scotch` feature's scotch-sys), `LIBRARY_PATH` and `LD_LIBRARY_PATH`. The login node's fetch step checks the crates with the command's `--features`, so a command that names `--features mpi` of a sys crate fails there until the libraries exist: build them first with the bare command above. First build 2026-10-31 (job 615731, about 1 min); the M7 acceptance targets passed at 4 and 8 ranks on one node with `TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=5 --bind-to core"` (jobs 615735, 615753).
- **Benchmarks** (ADR-0020): bind tetraloma-bench runs to socket 0 and its memory, one thread per physical core, on the whole node the job reserves: build first, then run the binary under `numactl --physcpubind=0-19 --membind=0` (CPUs 0–19 are socket 0's first hardware threads in the job's CPU set; the CPU backend then runs 20 threads). The `numactl` module is loaded with the MPI module. Across both sockets the unpinned threads make a configuration's time depend on their placement (up to 4× between runs, M3s T16). Test suites and MPI runs keep the whole node. A command names its outputs `results/$JOB_ID/…`, which the runner copies back.
- **Login-node fetch step** (ADR-0034): the runner's `cargo check` on the login node builds with `CARGO_BUILD_JOBS=8`. At cargo's default of 80 jobs, `rust-lld` died with SIGBUS ("ld terminated with signal 7") linking build scripts into `target/kathleen-login` on Lustre, three times in a row from a fresh tree on 2026-11-01; quota, space and memory were not the cause, and 8 jobs pass.

When a CubeCL upgrade changes the bundler version, add the new LLVM version to `scripts/hpc/spack/repo/spack_repo/gridcl/packages/llvm/package.py` and to the spec in `spack.yaml.in`, update `bundle=` in `build-llvm.sh`, rebuild, and re-run env-check on Myriad. If the bundle can no longer be reproduced, ADR-0004 names an Apptainer image as the fallback.

## Locust reference

Checked by E0 T9 on 2026-10-18.

- **Access:** SSH to the node itself (alias `locust`), with keys; non-interactive commands work through the shared connection. There is no scheduler: the runner's `direct` kind starts each job detached under `timeout` and tracks it with a pid file on the node. The node is shared and interactive.
- **Storage:** the home directory's quota is shared, so nothing goes there. Everything lives in the user's directory on the data disk, `/data/<user id>`, and the runner's trees are in `/data/<user id>/tetraloma-hpc` (`LOCUST_BASE`). `/data` had 179 GB free (91% used).
- **Environment:** Locust has no site modules. The jobs reuse a Spack environment that the maintainer built there for another project (Spack 1.2.2: CUDA 12.6.3 and Open MPI 5.0.10, with the system GCC 11.4.1 and clang/libclang 17.0.6), that project's rustup and cargo homes and the downloaded `tracel-llvm` bundle for aarch64 (23.1.0-5 since M27.T1); RHEL 9's glibc is new enough for the bundle, so no Spack-built LLVM is needed (unlike Myriad, ADR-0004). LOCUST_LOGIN_MODULES and LOCUST_MODULES in `targets.env` are the same lines: they point `HOME`, the XDG directories, `TMPDIR`, `CUDA_CACHE_PATH`, `CARGO_HOME` and `RUSTUP_HOME` at the data disk; unset `RUSTUP_TOOLCHAIN` (the other project pins Rust 1.99.0, and `rust-toolchain.toml` must decide); put cargo and the Spack view on `PATH` and `LD_LIBRARY_PATH`; export `CUDARC_CUDA_VERSION=12060`, `LIBCLANG_PATH=/usr/lib64` and `CARGO_BUILD_JOBS=32` (half of the shared node); keep Open MPI's shared-memory backing files in `TMPDIR`; and set the linker below. `CUDA_PATH` is the Spack view. If that Spack environment changes, re-run `scripts/hpc/acceptance.sh locust`.
- **Linker:** with the system's GNU ld 2.35.2, binaries that link CubeCL's LLVM fail with undefined `LLVMOrc*` symbols (archive order, as on Myriad). `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS` links with the toolchain's `rust-lld` through rustup's `gcc-ld` wrapper of the `1.99` toolchain; change the toolchain name there when `rust-toolchain.toml` changes. `RUSTDOCFLAGS` repeats the same flags, because rustdoc ignores the target's `RUSTFLAGS` and doctests otherwise link with GNU ld and fail in the same way (M0 T2).
- **GPU:** one GH200, so `--gpus 1` is the maximum; the MPI tests on 2 and 4 ranks run every rank on GPU 0 (ADR-0104). The driver's JIT cache and CubeCL's cache database go below `TMPDIR` on the data disk (`kernel caches:` in the prologue).
- **CUDA tools (M9h T2, 2026-11-08):** the driver was 565.57.01 (CUDA 12.7); since 2026-12-05 at the latest it is 620.70.06 (CUDA 13.5), whose `nvidia-smi` names the two versions `KMD Version` and `CUDA UMD Version`. The Spack view puts CUDA 12.6.3's `ptxas`, `cuobjdump`, `nvdisasm`, `compute-sanitizer` and Nsight Compute 2024.3 (`ncu`) on `PATH`; other toolkits lie in `/usr/local/cuda-*` and `/opt/nvidia`. cubecl-cuda's default LLVM path emits PTX 8.5 for this driver (`PtxVersion::for_driver`), which `ptxas` 12.6 compiles. `ncu` cannot profile: the driver restricts GPU performance counters to administrators (`RmProfilingAdminOnly: 1`; `ERR_NVGPUCTRPERM`). `scripts/bench/cuda-resources.sh` therefore reads registers, spill and stack (local memory) per thread from `ptxas -v` on the PTX dumped under `CUBECL_CUDA_DUMP_PTX` (ADR-0042, item 6); `--sanitize` runs each configuration under `compute-sanitizer`, which names a failing driver call. For first-use compile times set `CUDA_CACHE_DISABLE=1`: `CUDA_CACHE_PATH` points the driver's JIT cache at the data disk. While a Locust or a4000 job runs, `scripts/hpc/status.sh` shows the last line of its `output.log` as progress (`cuda-resources.sh` prints `[k/N]` before each configuration). **Driver update (seen 2026-11-14, M9h T11a):** the driver is now 620.70.06 (`nvidia-smi` prints `CUDA UMD Version: 13.5`), so cubecl-cuda emits PTX 9.3, which the Spack view's `ptxas` 12.6 rejects (`Unsupported .version 9.3`); `/usr/local/cuda-13.5/bin/ptxas` matches it, and `cuda-resources.sh` takes it through `PTXAS` and refuses a `ptxas` older than the driver. The Spack toolkit (12.6.3, `CUDARC_CUDA_VERSION=12060`) still builds and runs tetraloma under the new driver.
- **Acceptance:** `scripts/hpc/acceptance.sh locust` passed every step (jobs 20261018214145-3501138 to 20261018214423-3506568). The failing command exited 3 and its error was the summary's first failure; the `--max-wait 00:02:00` run was stopped on the node after 120 s, with exit status 124. The final `status.sh` check listed only the Myriad A100 job of T8, which was running at the same time; nothing was left on Locust.
- **Node load (ADR-0002):** both snapshots were `idle` only for the third turnaround run and the NVRTC run. Every other run was `busy` because of the 1-minute load average alone (2.1 to 5.1), left over from this runner's preceding build or job; other users' processes used at most 0.7 cores and no other process used the GPU. That rule counted the runner's own earlier work; since ADR-0005 the load average is recorded only, and the idle rule looks at other users' CPU use (sampled over 5 s) and the GPU.

## A4000 workstation reference (`a4000`, ADR-0037)

- **Access:** SSH to the node itself; the alias is `A4000_HOST` in `targets.env`. There is no scheduler: the runner's `direct` kind starts each job as on Locust, with the node-load snapshots before and after. The node is shared, and other users' jobs can take most of its CPU: during the acceptance run, other users' processes used 35 to 66 of its 64 hardware threads, while the GPU was free.
- **Storage:** home is a network file system (94% full), so nothing for tetraloma goes there. Everything lives below one root on the node's local NVMe disk, reached as `~/local_disk` (about 500 GB free): the runner's trees (`A4000_BASE`), the rustup and cargo homes, the Spack installation and environment, `TMPDIR`, the XDG directories and the kernel caches. The job lines also point `HOME` there, so nothing a tool writes below `~` reaches the network home.
- **Environment:** the system has CUDA 11.8 only, no MPI, and libclang 14, which rsmpi's bindgen uses. Spack 1.2.2 (cloned below the root, with `SPACK_USER_CONFIG_PATH` and `SPACK_USER_CACHE_PATH` below it too) holds the environment `envs/a4000` with `cuda@12.6.3` and, since #435, `openmpi@5.0.10 ~cuda ~fortran`, the versions on Locust (added with `spack add`, `concretize` and `install`, which left the CUDA package unchanged); the job lines put its view on `PATH` and `LD_LIBRARY_PATH`, set `CUDA_PATH` to it and export `CUDARC_CUDA_VERSION=12060`. rustup was installed with no default toolchain; `rust-toolchain.toml` installs Rust 1.99 on the first build. The system GCC 11.4 and GNU ld 2.38 link CubeCL's LLVM without the `rust-lld` workaround of Locust and Myriad. Builds use `CARGO_BUILD_JOBS=16`, a quarter of the node. The setup took about 12 GB.
- **GPU:** one RTX A4000, so `--gpus 2` is rejected; up to 4 MPI ranks share it (`--ranks`, ADR-0104). The driver (580.178.04) supports CUDA 13.0. f64 runs at a small fraction of the f32 rate, which matters for timings, not for the tests.
- **Acceptance (2026-11-03):** `scripts/hpc/acceptance.sh a4000` passed every step (turnaround, nvrtc, fail, max-wait; jobs 20261103121906-319381 to 20261103124155-339430; no gpus2 step). env-check reported `ptx_sm86`, CUDA toolkit 12.6 not newer than the driver's 13.0, f64 and u64 support, and the NVRTC path passing. The first turnaround run took 116 s (build 102 s from a cold target directory, command 7 s); the next two 52 s and 46 s, with 0 to 3 s from submission to start. Every snapshot was `busy` because of other users' CPU use, so no timing from these runs counts (ADR-0002). With Open MPI, the `gpus2` step passed as well (#435, 2026-12-27, job 20261227122426-1645484): a 2-rank allreduce, both ranks on GPU 0; the MPI is not CUDA-aware.
- **Routine CPU dev offload (`scripts/remote-dev.sh`, ADR-0093):** for fast `quick`/`full` CPU builds, `clippy` and CPU tests off the M6 Mac mini when hosted CI runs, `scripts/remote-dev.sh` defaults to `A4000_HOST`, `<A4000_BASE>/.dev` (a dot-prefixed namespace that `scripts/hpc/remote-test.sh` rejects and skips, keeping trees under `trees/<tree>`, a persistent shared `CARGO_TARGET_DIR` at `target/`, and locks under `.locks/`, validated to stay strictly under `~/local_disk`), and `A4000_MODULES`. It holds one mandatory remote `flock` continuously across content-aware `rsync` (`-rlpDzc --no-times`) and execution under `nice -n 10` (synchronous `ControlMaster` SSH on hosts absent from `TETRALOMA_REX_HOSTS`, or a managed remote Rex CPU worker session with reconnectable streaming when listed; see "Remote Rex sessions"), enforces `DEV_BUILD_JOBS <= 16` (including Cargo `-j`/`--jobs` overrides), caps `TETRALOMA_CPU_THREADS=8` and `RUST_TEST_THREADS=4`, validates explicit `DEV_PYTHON` or sets `TETRALOMA_SKIP_PYTHON=1` when unset with no remote `.venv`, restricts execution to allowlisted CPU commands, and rejects GPU backends and GPU-enabling features so all CUDA runs stay on `scripts/hpc/remote-test.sh`. Optional `DEV_*` keys in `scripts/hpc/targets.env` override defaults within those limits.

## Recorded by E0

| Item | M6 Mac mini (2026-11-02, ADR-0034) | M3 Max (until 2026-11-01) | Myriad V100 | Myriad A100 | Locust |
| --- | --- | --- | --- | --- | --- |
| SSH alias and scheduler kind | local | local | `myriad`, `sge` | `myriad`, `sge` | `locust`, `direct` |
| OS and architecture | macOS 27.2 (26B123), arm64 | macOS 27.0.1 (26A434), arm64 | Red Hat Enterprise Linux 7.9 (kernel 3.10, glibc 2.17), x86_64 | Red Hat Enterprise Linux 7 (kernel 3.10.0-1160.147.1.el7), x86_64 | Red Hat Enterprise Linux 9.3 (kernel 5.14.0-362.18.1.el9_3.aarch64+64k, 64 KiB pages), aarch64 |
| Rust toolchain | 1.99.1 (58cf8f9c3 2026-10-13), from `rust-toolchain.toml` | 1.99.1 (58cf8f9c3 2026-10-13), from `rust-toolchain.toml` (ADR-0003) | 1.99.1 (58cf8f9c3 2026-10-13), rustup in the remote home, from `rust-toolchain.toml` | 1.99.1 (58cf8f9c3 2026-10-13), the same rustup install and fetch step as the V100 | 1.99.1 (58cf8f9c3 2026-10-13), rustup on the data disk (`RUSTUP_HOME` shared with another project), from `rust-toolchain.toml` |
| Module lines for jobs | – | – | `module purge; module load gcc-libs/10.2.0 compilers/gnu/10.2.0; export CC=gcc CXX=g++ CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=gcc; export XDG_DATA_HOME=$HOME/tetraloma-llvm/xdg PATH=$HOME/tetraloma-llvm/lld-bin:$PATH; module load numactl/2.0.12 binutils/2.36.1/gnu-10.2.0 ucx/1.9.0/gnu-10.2.0 mpi/openmpi/4.0.5/gnu-10.2.0; export LIBCLANG_PATH=/shared/ucl/apps/llvm/8.0.0/gnu-4.9.2/lib CLANG_PATH=/shared/ucl/apps/llvm/8.0.0/gnu-4.9.2/bin/clang; module load cuda/12.2.2/gnu-10.2.0` (login node: the same without the CUDA module) | the same as the V100 (`cuda/12.2.2/gnu-10.2.0`, Myriad's newest CUDA module) | no site modules; environment lines in `targets.env` (see "Locust reference"), the same on the node for the fetch step and the job |
| CUDA toolkit and `CUDA_PATH` | – | – | 12.2.2 (`version.json`: 12.2.20230823), `CUDA_PATH=/shared/ucl/apps/cuda/12.2.2/gnu-10.2.0`; both compiler paths pass: LLVM (`cuda`) and NVRTC (`cuda-cpp`) | 12.2.2 (`version.json`: 12.2.20230823), `CUDA_PATH=/shared/ucl/apps/cuda/12.2.2/gnu-10.2.0`, the newest toolkit available that the driver supports (no CUDA 13: the driver supports CUDA 12.4); both compiler paths pass: LLVM (`cuda`) and NVRTC (`cuda-cpp`) | 12.6.3 from Spack (`version.json`: 12.6.20241114), `CUDA_PATH` = the Spack view; both compiler paths pass: LLVM (`cuda`) and NVRTC (`cuda-cpp`) |
| Driver version and its CUDA version (`nvidia-smi`) | – | – | 550.127.05, CUDA 12.4; toolkit 12.2 ≤ driver 12.4 | 550.127.05, CUDA 12.4; toolkit 12.2 ≤ driver 12.4 | 565.57.01, CUDA 12.7; toolkit 12.6 ≤ driver 12.7 |
| Compute capability (env-check) | – | – | 7.0 (`ptx_sm70`, same as `nvidia-smi`) | 8.0 (`ptx_sm80`, same as `nvidia-smi`); A100-PCIE-40GB | 9.0 (`ptx_sm90`, same as `nvidia-smi`) |
| f64 and u64 support (env-check) | CPU: f64 and u64; Metal: u64, no f64 (f64 checks reported unsupported); u32 atomic add on both | CPU: f64 and u64; Metal: u64, no f64 (f64 checks reported unsupported); u32 atomic add on both | f64 and u64; u32 atomic add; f32 (sizes 1, 4), f64 (1, 2) and the histogram match the host bitwise on both GPUs and both compiler paths | f64 and u64; u32 atomic add; f32 (sizes 1, 4), f64 (1, 2) and the histogram match the host bitwise on both compiler paths | f64 and u64; u32 atomic add; f32 (sizes 1, 4), f64 (1, 2) and the histogram match the host bitwise on both compiler paths |
| `max_page_size`, `max_bindings` | CPU: 24 GiB (the memory size), 2^32 − 1; Metal: 2^32 − 4 B, 28 | CPU: 2^36 B (64 GiB), 2^32 − 1; Metal: 2^32 − 4 B, 28 | 8 518 139 904 B (7.9 GiB), 1024; plane size 32; IO-optimized sizes f32 4, f64 2 | 10 571 317 248 B (9.8 GiB), 1024; plane size 32; IO-optimized sizes f32 4, f64 2 | 25 501 368 320 B (23.75 GiB), 1024; plane size 32; IO-optimized sizes f32 4, f64 2 |
| CPU runtime: `load_width`, vector registers, hardware threads | 128 bits, 32, 12; plane size 1; IO-optimized sizes f32 16, f64 8 (Metal: 4, 2; plane size 32) | 128 bits, 32, 16; plane size 1; IO-optimized sizes f32 16, f64 8 (Metal: 4, 2; plane size 32) | 512 bits, 32, 8 (the job's 8 slots); plane size 1; IO-optimized sizes f32 16, f64 8; all checks pass (job 175485) | 512 bits, 32, 8 (the job's 8 slots); plane size 1; IO-optimized sizes f32 16, f64 8; all checks pass (job 177595) | 128 bits, 32, 72; plane size 1; IO-optimized sizes f32 16, f64 8; all checks pass (job 20261018213942-3492085) |
| CPU model and SIMD extensions | Apple M6, 2 Super, 4 Performance and 6 Efficiency cores (`hw.nperflevels` 3); NEON (AdvSIMD with FP16, BF16, I8MM, DotProd), SME and SME2, no SVE | Apple M3 Max, 12 P-cores and 4 E-cores; NEON (AdvSIMD with FP16, BF16, I8MM, DotProd), no SVE | Xeon Gold 6240 (every job so far, E nodes); AVX-512 (F, CD, BW, DQ, VL, VNNI), AVX2, FMA | Xeon Gold 6240 (every job so far, L nodes); AVX-512 (F, CD, BW, DQ, VL, VNNI), AVX2, FMA | Grace (Neoverse-V2), 72 cores, one thread each; NEON (AdvSIMD with FP16, RDM, DotProd, FHM, I8MM, BF16), SVE and SVE2 (with AES, PMULL, BitPerm, SHA3, SM4, I8MM, BF16) |
| MPI implementation and version | Open MPI 5.0.11 (Homebrew, hwloc 2.15.0); 4-rank allreduce passes with the hwloc workaround | Open MPI 5.0.10 (Homebrew); 4-rank allreduce passes | Open MPI 4.0.5 (`mpi/openmpi/4.0.5/gnu-10.2.0`, UCX 1.9.0); with `--gpus 2 --ranks 2` the 2-rank allreduce passes and rank 0 on GPU 0 and rank 1 on GPU 1 both pass (job 175401) | Open MPI 4.0.5 (`mpi/openmpi/4.0.5/gnu-10.2.0`, UCX 1.9.0); with `--gpus 2 --ranks 2` the 2-rank allreduce passes and rank 0 on GPU 0 and rank 1 on GPU 1 both pass (job 186145) | Open MPI 5.0.10 (Spack); with `--gpus 1 --ranks 2` the 2-rank allreduce passes and ranks 0 and 1, both on GPU 0, pass (job 20261018214311-3504481) |
| CUDA-aware MPI available | – | – | no (`ompi_info`: `mpi_built_with_cuda_support` false) | no (`ompi_info`: `mpi_built_with_cuda_support` false) | no (`ompi_info`: `mpi_built_with_cuda_support` false) |
| Internet access on compute nodes | – | – | no (`curl` to crates.io times out) | no (`curl` to crates.io times out) | yes (`curl` to crates.io) |
| Clean build time of env-check | 91 s on Rust 1.99.1 (`--release --features cpu,metal,mpi`) | 81 s on Rust 1.99.1 (`--release --features cpu,metal,mpi`) | 1829 s on 8 cores (job 172549, `--release --features cuda`); after a feature change 178 s on 8 cores (`cuda-cpp,cpu`) and 952 s on 1 core (`cuda`) | 5428 s on 8 cores (job 177336, `--release --features cuda`); after a feature change 44 s on 8 cores (`cuda-cpp,cpu`) | 85 s with 32 build jobs (job 20261018213942-3492085, `--release --features cuda,cpu`); after a feature change 7 s (`cuda-cpp`) |
| Queue wait and run time (median of 3) | – | – | 1 GPU: queue 153 s, run 28 s (jobs 175462, 175480, 175482 on 2026-10-18; the first rebuilt CubeCL, 987 s); 2 GPUs: queue 7525 s (job 175401) | 1 GPU: queue 183 s, run 41 s (jobs 177590, 177591, 177593 on 2026-10-18; no rebuild); the first job of the target waited 6383 s (job 177336); 2 GPUs: queue 2762 s (job 186145; an earlier 2-GPU job, 178649, was deleted after 4 h in the queue) | no queue: start 1 s, run 3 s (jobs 20261018214145-3501138, …214159-3501789, …214212-3502445 on 2026-10-18; no rebuild, command 2 s each) |
| Gmsh, `vtk`, `meshio`, `fenics-basix`, `symfem`, Claude Code versions | Gmsh 4.15.2-git (Homebrew, unpinned); pinned wheel `gmsh==4.15.2`, `vtk==9.7.1`, `meshio==5.3.5`, `fenics-basix==0.11.0` and `symfem==2025.12.0` in `.venv` (Python 3.14.10); Claude Code 2.1.308 | Gmsh 4.15.2-git (Homebrew, unpinned); pinned wheel `gmsh==4.15.2` in `.venv` for the M4 corpus; vtk 9.7.1 and meshio 5.3.5 in `.venv` (Python 3.14.7); Claude Code 2.1.295 | – | – | – |

Re-run env-check on a target after its maintenance window or a module change, and update this table.

### Notes on the local Mac

- `scripts/check-local-tools.sh` checks and prints the local tool versions.
- **Mac mini (from 2026-11-02, ADR-0034):**
    - env-check at 10^7 elements, release build: CPU f32 add 28 ms at vector size 1 and 8 ms at 16, f64 add 29 ms at 1 and 12 ms at 8, u32 atomic histogram 56 ms; Metal f32 add 39 ms at 1 and 21 ms at 4, histogram 14 ms. After M7 (2026-11-02), debug `cargo test --workspace` took 938 s including the build, the Metal run 400 s, `TETRALOMA_VECTOR_SIZE=scalar` 414 s and `widest` 537 s; after M8–M10c and D1, bare `cargo test --workspace` at default `--test-threads=12` grew to ~113 min (`tetraloma` integration 93 min; Metal 12 min), and on 16 thread-heavy integration tests (`submesh_threads:: orient_threads:: scatter_threads::`) `--test-threads=1` cut wall time from 849.68 s (9,797.99 s user, 14 tests > 60 s) to 341.15 s (3,766.84 s user, 0 tests > 60 s, 2.49× faster), so local Mac CPU runs use `scripts/test-cpu.sh` (`--test-threads=1` on CubeCL crates; ADR-0073). The 4-rank `partition_quality` on the 10^6-cell box peaks at 1.06–1.13 GB resident per rank; 24 GB holds the local MPI runs without swapping.
    - **hwloc.** hwloc 2.15.0's darwin backend never finishes topology discovery on the M6's three performance levels (https://github.com/open-mpi/hwloc/issues/852), so `lstopo` and every Open MPI `MPI_Init`, singletons included, spin at 100% CPU. `HWLOC_COMPONENTS=-darwin` avoids it; hwloc then reports 12 PUs and no cores, so Open MPI's by-core mapping needs `--map-by slot` (with `--oversubscribe`) or `--map-by slot --host localhost:4` (without). `scripts/mpi-test.sh` applies both itself on such Macs. Other MPI commands set them on the command line: `HWLOC_COMPONENTS=-darwin` for `cargo test` with any feature that enables MPI (for example `mpi` on tetraloma-comm, tetraloma-parallel, tetraloma-io, tetraloma or the sys crates, `ptscotch`/`parmetis` on tetraloma-partition or tetraloma, or the forwarding `…-testing*/mpi` features), and also `TETRALOMA_MPIRUN_FLAGS="--map-by slot --host localhost:4"` for env-check's `mpi_allreduce_of_rank_ids`. Nothing is set globally (maintainer, 2026-11-02). A process spinning in `MPI_Init` is this bug: `sample <pid> 1` shows `hwloc_look_darwin`. Remove the workaround once Homebrew ships a fixed hwloc.
    - **Performance levels.** `hw.perflevel0` is "Super" (2 cores), `hw.perflevel1` "Performance" (4), `hw.perflevel2` "Efficiency" (6). The performance-core count is every level except the last, 6 (ADR-0034): tetraloma-device's `cube_dim` for `cpu_units = performance`, and the host records of env-check (schema version 2, `perf_levels`) and tetraloma-bench (`cores.levels`), which list every level by name.
    - **Python.** Homebrew's `python3` is 3.15, for which vtk 9.7.1 has no wheel; `.venv` uses `python3.14` (`scripts/setup-worktree.sh` picks it).
    - **Homebrew** (`/opt/homebrew`) belongs to the account that set up the machine, not to the account Claude runs as; `brew install`, `upgrade` and `uninstall` need that account or a change of owner.
- **M3 Max (until 2026-11-01):** env-check at 10^7 elements, release build, launch and read-back: CPU f32 add 38 ms at vector size 1 and 11 ms at 16, f64 add 34 ms at 1 and 15 ms at 8, u32 atomic histogram 170 ms; Metal f32 add 64 ms at 1 and 26 ms at 4, histogram 19 ms. Every check matches the host result bitwise.
- On Metal through wgpu, `identity.fingerprint` is `spirv_0_0`: CubeCL 0.11 names every wgpu fingerprint `spirv_{vendor}_{device}`, whatever the shader language.
- **Scotch 7.0.14, not Homebrew's 7.0.18** (ADR-0034). Homebrew's Scotch 7.0.18 is not deterministic even in ADR-0031's context: `partition_threads`' Scotch tests and the M7 MPI targets fail, while 7.0.14 passes. Builds and runs therefore use the 7.0.14 from `scripts/hpc/build-partition-libs.sh` (`<prefix>/scotch-7.0.14`; on the Mac mini `<prefix>` is `~/projects/partition-libs`):
    - Build: `SCOTCH_DIR=<prefix>/scotch-7.0.14 CPATH=<prefix>/scotch-7.0.14/include:/opt/homebrew/include LIBRARY_PATH=<prefix>/scotch-7.0.14/lib:/opt/homebrew/lib`. scotch-sys's build script adds only `/usr/include/scotch`, so `CPATH` and `LIBRARY_PATH` must name the prefix.
    - Run: `DYLD_LIBRARY_PATH=<prefix>/scotch-7.0.14/lib`. While Homebrew's `scotch` is installed, the link still records Homebrew's `libscotch.7.0.dylib`, because cubecl-llvm's build script puts `-L /opt/homebrew/lib` first; dyld then loads 7.0.14 by the same leaf name (same 7.0 ABI; that directory holds only Scotch's libraries). MPI runs add `-x DYLD_LIBRARY_PATH=<prefix>/scotch-7.0.14/lib` to `TETRALOMA_MPIRUN_FLAGS`: SIP strips `DYLD_*` when a script starts through `/usr/bin/env bash`.
    - Check: `DYLD_PRINT_LIBRARIES=1 <test binary> --list 2>&1 | grep scotch`. A run that loads 7.0.18 fails the determinism checks.
    - Uninstalling or unlinking Homebrew's `scotch` (no formula depends on it) would make `DYLD_LIBRARY_PATH` unnecessary.
- Homebrew's Scotch is threaded (`SCOTCH_PTHREAD`) and by default may use non-deterministic threaded algorithms, so a fixed seed alone does not reproduce a partition. `Scotch` runs in a context with `SCOTCH_OPTIONNUMDETERMINISTIC` set (M7 T4).
- ParMETIS has no Homebrew formula: `scripts/hpc/build-partition-libs.sh <prefix>` builds it (and Scotch 7.0.14) into a user prefix with Homebrew's cmake and Open MPI, in about 3 min. The macOS libraries carry absolute install names, so they need no `DYLD_LIBRARY_PATH`. cmake 4 needs `CMAKE_POLICY_VERSION_MINIMUM=3.5` for ParMETIS's 2.8-era CMakeLists; the script passes it.
- Claude Code's Bash sandbox blocks Metal and `sysctl`: inside it, env-check finds no Metal device and records the CPU model and SIMD flags as unknown. Metal runs and the env-check host record need a command run outside the sandbox (`/sandbox` manages this).

## Hosted CI

GitHub Actions runs on the repository's GitHub copy (M0). Every job uses `ubuntu-24.04` and the toolchain of `rust-toolchain.toml`, except the MPICH jobs (`mpi-mpich`, `mpi-mpich-hdf5`), which run on `ubuntu-26.04` with Ubuntu's MPICH 4.3.2 and its parallel HDF5 1.14.6 (E2, ADR-0068). Ubuntu 24.04's MPICH 4.2.0 (`4.2.0-5build3`) is built with PMIx, which its hydra launcher (`mpirun`) does not serve, so every process of `mpirun -n N` started as a singleton, its own world of one rank (Launchpad bug 2072338; Debian fixed it in `4.2.0-5.1`, Ubuntu 24.04 never got the fix). The MPICH runs had passed on one rank per process since the jobs moved to `ubuntu-24.04`; the first real multi-rank run (E2, run 44793542209) passed without changes. The mpi jobs' cargo caches and the `.deb` caches of `.github/actions/apt-install` carry the runner image in their keys, so 24.04 and 26.04 never share one. `Swatinem/rust-cache` caches the cargo registry and the dependencies in `target/` (not the workspace crates); caches are saved by the nightly set on `main` only, and other branches restore them, because all workflows share 10 GB per repository and larger caches evicted each other on every run. The ci workflow builds tests without debug info (`CARGO_PROFILE_DEV_DEBUG=0`). The workspace crates build at opt-level 1 in debug builds, with debug assertions and overflow checks on (`Cargo.toml`, `[profile.dev]`; dependencies at 2): unoptimised host code dominated the test times (M7 review). The ci and ptscotch workflows set it from the M7 review on (`CARGO_PROFILE_DEV_OPT_LEVEL=1`), local builds from M9h; set `CARGO_PROFILE_DEV_OPT_LEVEL=0` for a debugger session. Locally, kernel compilation rather than host code dominates the geometry tests (tetraloma-geometry's integration tests: 301 s at opt-level 0, 290 s at 1, M9h). Local test runs go one at a time: the 44 thread-rank tests of tetraloma's integration binary took 1,213 s in one process at `--test-threads=4` (1,281 s at the default 12), but 3,972 s as two concurrent processes of 21 and 23 tests (Mac mini, M9h). System packages come through `.github/actions/apt-install`, which caches the downloaded `.deb` files per package list and week (saved from `main` only) and runs `scripts/ci-apt-install.sh`: two attempts of 4 min, then one without a limit. The runners' mirror sometimes serves large packages (the ROCm libraries libfabric pulls into the MPI and PT-Scotch installs) at a crawl, for 10–30 min. Actions are pinned by commit SHA.

| Workflow | Jobs | Trigger | System packages |
| --- | --- | --- | --- |
| `.github/workflows/ci.yml` | the pull request set and the nightly set, below | pushes to a branch: the pull request set and path rules; pushes to `main`: docs and pages when the site's sources changed since the last deployment; daily at 01:17 UTC if no nightly run has finished on `main`'s commit, and manual: the nightly set | MPI jobs: `mpich libmpich-dev libhdf5-mpich-dev` or `openmpi-bin libopenmpi-dev libhdf5-openmpi-dev`, and `libclang-dev`, plus the pinned Python oracles; docs: the packages of ptscotch.yml; vulkan: `mesa-vulkan-drivers vulkan-tools`; cpu-tetraloma: the pinned Python oracles, `vtk==9.7.1 meshio==5.3.5`, with pip into `.venv` |
| `.github/workflows/pages.yml` | deploy (called by ci.yml's job pages; `pages: write`, `id-token: write`, environment `github-pages`, one deployment at a time) | pushes to `main`, through ci.yml | – |
| `.github/workflows/conformance.yml` | conformance | the nightly set; pushes to a branch touching `conformance/`, `tetraloma-refcell/`, `tetraloma-element/` or `tetraloma-dims/`; manual | `libopenblas-dev` |
| `.github/workflows/ptscotch.yml` | ptscotch-metis, ptscotch-parmetis (the two feature sets of ADR-0033): the sys crates and the threading probe; tetraloma-partition, `partition_threads` and the partitioner doc examples; the M7 MPI targets at 3 and 4 ranks | the nightly set; pushes to a branch touching `tetraloma-partition/`, `tetraloma-graph/`, `ptscotch-sys/`, `parmetis-sys/`, `tetraloma/src/pipeline/dual_graph.rs`, `tetraloma/src/builder.rs`, `tetraloma-mpi-tests/`, `tetraloma-testing/src/partition.rs`, `tetraloma-testing/src/meshes/boxes.rs` or `scripts/mpi-test.sh`; manual | `libscotch-dev libptscotch-dev libmetis-dev libparmetis-dev openmpi-bin libopenmpi-dev libclang-dev` |

### The pull request set and the nightly set (ADR-0103)

The job `select` chooses the jobs of a run with `scripts/ci-changes.sh` (the event and the changed paths) and `scripts/ci-select.sh` (the rules); their tests are `scripts/tests/ci-changes.sh` and `scripts/tests/ci-select.sh`. A branch is compared as a whole with `main`, not by its last push. The workflows conformance and ptscotch are not chosen by `select` on a branch: they run on each push that touches their paths, so look for their last run on an earlier commit of the branch.

| Job | Runs | Set |
| --- | --- | --- |
| process-documents | `scripts/check-name.sh` | alone, on a branch that changes only `docs/adr/`, `docs/plans/`, `docs/reviews/`, files directly in `docs/`, `AGENTS.md`, `CLAUDE.md`, `.agents/` or `.claude/` |
| cpu-1 to cpu-3 | the shares of `scripts/ci-cpu-shard.sh`: every crate but tetraloma, tetraloma-function and tetraloma-geometry's integration tests; cpu-1 also format, shellcheck, clippy, rustdoc, and the name and dependency checks | pull request |
| cpu-tetraloma (5 jobs) | shards 1–11 of `scripts/ci-tetraloma-shard.sh`; tetraloma-geometry's integration tests next to shard 5 | pull request |
| cpu-function (2 jobs) | shards 1–3 of `scripts/ci-function-shard.sh` | pull request |
| mpi-openmpi-1,4 and -2,3 | every MPI target on these rank counts, on the native CPU backend; the rank-count guard in the first | pull request |
| vulkan, docs | `scripts/ci-vulkan.sh --release`; `scripts/check-user-docs.sh`, the book's and the API's doctests | pull request |
| mpi-mpich, mpi-mpich-hdf5, mpi-openmpi-hdf5 | the MPI targets under MPICH; tetraloma-io, the VTKHDF tests and the MPI examples with `hdf5` | nightly; branches that change tetraloma-comm, tetraloma-comm-testing, tetraloma-parallel, tetraloma-partition, tetraloma-io, tetraloma-mpi-tests, tetraloma-examples, `tetraloma/src/vtk.rs`, `tetraloma/tests/io_threads.rs`, `scripts/mpi-test.sh` or `scripts/run-examples.sh` |
| ui | tetraloma's compile-fail test | nightly; branches that change `tetraloma/src/`, the test's files, `src/` of a crate that tetraloma re-exports, or `rust-toolchain.toml` |
| metis | the partitioner tests with METIS | nightly; branches that change tetraloma-partition |
| shards | `scripts/check-ci-shards.sh`, `scripts/full-tests.sh --check` | nightly; branches that change `ci.yml`, the shard scripts, `scripts/full-tests.sh`, `scripts/ci-select.sh`, `scripts/ci-nightly-tests.txt`, `scripts/test-cpu.sh`, the test files or manifest of tetraloma or tetraloma-function, the manifest of tetraloma-mpi-tests, or the root `Cargo.toml` |
| cpu-nightly-tetraloma, -function | shard `n`: the tests of `scripts/ci-nightly-tests.txt` | nightly |
| native-release | tetraloma-geometry, tetraloma-function, and tetraloma's `native_geometry::` and `parallel_threads::`, on the native CPU backend in release at every degree | nightly |
| conformance, ptscotch | the two workflows of these names | nightly; pushes to a branch that touch their paths |
| nightly | green only if every job of the set passed; on `main` a failure opens an issue labelled `nightly`, or comments on the open one | nightly |

A new test is in the pull request set unless `scripts/ci-nightly-tests.txt` lists it with its reason. A `ThreadComm` test may be listed only if an MPI target runs the same check with at least the same cases.

`gh workflow run ci.yml --ref <branch or tag>` starts the nightly set on the head of that branch or tag. For another commit, tag it first; a tag starts no run. Only a run on `main` saves the caches.

## Test commands

Fixed by M0; the verify skill, the test-runner and the hpc-test skill use them.

| Purpose | Command |
| --- | --- |
| workspace, native CPU backend (local Mac and hosted CI `cpu`) | `scripts/test-cpu.sh` (ADR-0073; `-p CRATE`, `--with-rdeps` and `--exclude CRATE` scope to selected crates; `TETRALOMA_CPU_TEST_THREADS` limits the test threads) |
| routine CPU offload (`a4000`, ADR-0093) | `scripts/remote-dev.sh --check`; `scripts/remote-dev.sh -- cargo clippy -p <crate> --all-targets -- -D warnings`; `scripts/remote-dev.sh -- scripts/test-cpu.sh -p <crate>` (rejects GPU backends) |
| workspace, native CPU backend (bare) | `cargo test --workspace` |
| Metal (local Mac, unsandboxed), CubeCL's native runtime (ADR-0105) | `TETRALOMA_TEST_DEVICE=metal-native cargo test --workspace --features tetraloma-testing/metal-native` |
| Metal through wgpu, best effort: only the test of #432, once on the M6 Mac mini when it is the local Mac again (does the fault depend on the machine?), and once after a change of the CubeCL pin or an answer to tracel-ai/cubecl#2637 (ADR-0105); then check the warning in the book ("Compute devices", Metal) against the result | `TETRALOMA_TEST_DEVICE=metal TETRALOMA_GEOM_STRATEGY=policy cargo test --release -p tetraloma --features tetraloma-testing/metal --test integration -- --exact high_order_invariance::vector_size_invariance::surfaces_f32::p8` |
| device order of the examples in a build with both Metal runtimes (local Mac; after a change of tetraloma-examples' `device` or `devices::open`; no workspace run links both) | `cargo test -p tetraloma-examples --features metal-native,metal --lib devices::` |
| Vulkan (hosted CI; minimum-acceptable suite, ADR-0094) | `scripts/ci-vulkan.sh --release` (full workspace on Vulkan: `TETRALOMA_TEST_DEVICE=vulkan cargo test --workspace --features tetraloma-testing/vulkan`) |
| CUDA (the runner sets `TETRALOMA_TEST_DEVICE=cuda`) | `scripts/hpc/remote-test.sh <target> -- cargo test --release --workspace --features tetraloma-testing/cuda` |
| CPU backend on Locust | `scripts/hpc/remote-test.sh locust -- env TETRALOMA_TEST_DEVICE=cpu cargo test --release --workspace` |
| AVX-512 correctness (VM first, ADR-0097) | `TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh -- cargo test --release -p tetraloma-device --lib --test integration simd::` |
| CPU backend on a Kathleen node (large jobs or fallback, AVX-512; the runner sets `TETRALOMA_TEST_DEVICE=cpu`) | `scripts/hpc/remote-test.sh kathleen -- cargo test --release --workspace` |
| CPU backend on a Myriad D node (when the maintainer asks; the runner sets `TETRALOMA_TEST_DEVICE=cpu`) | `scripts/hpc/remote-test.sh myriad-cpu --cores 36 -- cargo test --release --workspace` |
| MPI on two Kathleen nodes (at a gate, when due: Full test runs) | `scripts/hpc/remote-test.sh kathleen --nodes 2 --ranks 16 -- 'TETRALOMA_SKIP_PYTHON=1 TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=5 --bind-to core" scripts/mpi-test.sh 2 4 8 16'` |
| MPI on the CPU (local Mac: Local MPI runs, below) | `scripts/mpi-test.sh 1 2 3 4` (every target) |
| MPI on CUDA on 2 and 4 ranks, which share one GPU (at a gate, when due, and after a change of tetraloma-comm or tetraloma-parallel; ADR-0104) | `scripts/hpc/remote-test.sh locust --gpus 1 --ranks 4 --time 02:00:00 -- TETRALOMA_SKIP_PYTHON=1 scripts/mpi-test.sh 2 4` |
| the book's MPI programs on CUDA on 2 and 4 ranks, which share one GPU (after a change of tetraloma-examples' `device`, `devices::open` or an MPI program, or of the MPI part of `scripts/run-examples.sh`; #443); each rank prints its device, which must be `cuda` | `scripts/hpc/remote-test.sh locust --gpus 1 --ranks 4 -- 'scripts/run-examples.sh --mpi --ranks 2 --features cuda && scripts/run-examples.sh --mpi --ranks 4 --features cuda'` |
| rank-count guard (a singleton launch must fail, and every rank of `-n N` with `TETRALOMA_EXPECT_RANKS=N+1`; default N = 2) | `scripts/check-rank-guard.sh [--ranks N]` |
| rank-count guard on two Kathleen nodes (the variable reaches the second node) | `scripts/hpc/remote-test.sh kathleen --nodes 2 --ranks 16 -- 'TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=5 --bind-to core" scripts/check-rank-guard.sh --ranks 16'` (16 ranks of 5 cores need both 40-core nodes) |
| Hosted CI runs every crate, and every test of `tetraloma` and `tetraloma-function` is in the nightly set, each one missing from the pull request set with its reason (lists the tests, runs none; E3, ADR-0103) | `scripts/check-ci-shards.sh` |
| full runs: which are due; one part of a gate or of the full range (ADR-0103; Full test runs) | `scripts/full-tests-due.sh start` or `gate`; `scripts/full-tests.sh gate\|full <part>` |
| the parts of `scripts/full-tests.sh` select every test of tetraloma's `integration` executable (lists the tests, runs none) | `scripts/full-tests.sh --check` |
| one test file (a crate's integration tests are one executable, `integration`, with a module per file; `tetraloma`'s `trybuild` UI test is its own target `compile`) | `cargo test -p tetraloma --test integration io_threads::`; `cargo test -p tetraloma --test compile` |
| MPI on CUDA (Myriad V100, when asked; both ranks use GPU 0 until per-rank selection) | `scripts/hpc/remote-test.sh myriad-v100 --gpus 2 --ranks 2 -- scripts/mpi-test.sh` |
| conformance | `cargo test --manifest-path conformance/Cargo.toml` |
| dependency check | `scripts/check-workspace-deps.sh` |
| GPU kernel bodies (`#[cube]` items outside tests) equal those of a base commit, by default M25's gate commit, except the listed removals (M26, A5; needs that commit in the clone) | `scripts/check-kernel-bodies.py [--base <commit>]` |
| lint (hosted cpu job) | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps` |

**Scope of the full tier (ADR-0073, ADR-0100).** Hosted CI on the head commit is the workspace CPU run of a task pull request. Two cases differ:

- *Host-only change:* every path in `git diff --name-only <base>...HEAD` lies inside host-only workspace crates (no CubeCL crate, root `Cargo.toml`, `Cargo.lock` or workspace script), and hosted CI runs. If every path is under `<crate>/tests/` or `<crate>/*.md`, except fixture and data directories that other crates read (such as `tetraloma-refcell/tests/fixtures/`), run the CPU tests of `-p <touched>...` and no Metal. Otherwise run the CPU tests of `--with-rdeps -p <touched>...`, and Metal on the CubeCL crates among them: `metal_pkgs=$(scripts/test-cpu.sh --with-rdeps --print-cubecl -p <touched>...); [ -z "$metal_pkgs" ] || TETRALOMA_TEST_DEVICE=metal-native cargo test $metal_pkgs --features tetraloma-testing/metal-native` (`--features tetraloma-testing-base/metal-native` when none of them depends on `tetraloma-testing`). The CPU tests may run on `a4000` (`scripts/remote-dev.sh`). Metal and the macOS CPU tests run in full at every gate.
- *No hosted CI:* run `scripts/test-cpu.sh` on `a4000` or the Mac.

**Feature paths when running crates below the mesh alone (M18 T7, ADR-0074; updated ADR-0078, ADR-0086).** Runs of `--workspace` or of any crate that depends on `tetraloma-testing` keep `--features tetraloma-testing/<backend>`, because `tetraloma-testing` forwards it to `tetraloma-testing-base`. When running only device-using crates below the mesh (`-p tetraloma-device`, `-p tetraloma-parallel`, `-p tetraloma-graph`, `-p tetraloma-foundation-tests`), cargo accepts only features of the selected crates or their dependencies:

- GPU backends for `tetraloma-device`, `tetraloma-parallel`, `tetraloma-graph` or `tetraloma-foundation-tests` alone: `--features tetraloma-testing-base/<backend>` (for example `TETRALOMA_TEST_DEVICE=metal-native cargo test -p tetraloma-device -p tetraloma-parallel -p tetraloma-graph -p tetraloma-foundation-tests --features tetraloma-testing-base/metal-native`, or `--features tetraloma-testing-base/cuda` on CUDA).

MPI runs of any crate (`--features mpi`, `ptscotch`, `parmetis`) need no extra `…-testing*/mpi` feature: `CommDyn::raw` defaults to `None` (ADR-0078).

`scripts/hpc/remote-test.sh` runs everything after `--` as one shell command line (`bash -c`). Pass a compound command as one quoted argument, `-- 'A && B'`, not as `-- bash -c 'A && B'`.

`scripts/mpi-test.sh` takes its rank counts from its arguments, else `TETRALOMA_RANKS`, else 1–4. `TETRALOMA_MPIRUN_FLAGS` adds launcher flags and `TETRALOMA_MPI_TEST_TIMEOUT` sets the per-run limit (600 s); each run's output and the build's `build.json` are in `TETRALOMA_MPI_TEST_DIR` (default `target/mpi-test/`; `scripts/hpc` jobs set `<results>/mpi-test`, so two jobs in one tree keep theirs apart, and the runner copies them back with the job's results); `TETRALOMA_MPI_FEATURES` adds tetraloma-mpi-tests features and `TETRALOMA_MPI_PROFILE=release` builds the release profile (debug otherwise). A `TETRALOMA_TEST_DEVICE` that names a GPU backend adds the tetraloma-testing feature of the same name to the build, so inside `scripts/hpc` jobs the ranks open CUDA. The build uses the debug profile by default; on Myriad debug builds rely on the root `Cargo.toml`'s `[profile.dev.package.buildid]` override (buildid 1.0.5 otherwise aborts on an overflow), which separate cargo roots such as env-check and conformance do not inherit. Every rank opens `Device::cuda(0)` for now; choosing the node-local GPU per rank (`local_gpu_index` in the API walkthrough) is a follow-up.

### Full test runs (ADR-0103)

The issue "Full test runs" (#430, pinned) records the last pass of six runs. `scripts/full-tests-due.sh start` (before a task) and `scripts/full-tests-due.sh gate` (at a gate) compare it with the changes since then and print the runs that are due. Exit status: 0 nothing is due, 1 a run is due, 3 it cannot tell (the issue cannot be read, or a commit is unknown: `git fetch origin`); treat a run it cannot judge as due. Tests, without network: `scripts/tests/full-tests-due.sh`.

| Run | Command, one job per part |
| --- | --- |
| CUDA, full range | `scripts/hpc/remote-test.sh locust --time 02:00:00 -- scripts/full-tests.sh full <part>` with `degrees`, `sumfact-f32`, `sumfact-f64` |
| Metal, full range | `TETRALOMA_TEST_DEVICE=metal-native scripts/full-tests.sh full <part>` with `degrees`, `sumfact-f32` (Metal has no f64) |
| CUDA, gate degrees | `scripts/hpc/remote-test.sh locust --time 02:00:00 -- scripts/full-tests.sh gate <part>` with `workspace`, `tetraloma`, `degrees` |
| MPI on two nodes | the row "MPI on two Kathleen nodes" above |
| CUDA, MPI on 2 and 4 ranks | the row "MPI on CUDA on 2 and 4 ranks" above (ADR-0104) |
| Native CPU with AVX-512 | `TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh -- cargo test --release -p tetraloma-device -p tetraloma-parallel -p tetraloma-foundation-tests -p tetraloma-topology -p tetraloma-graph -p tetraloma-geometry -p tetraloma-function`, and the same with `-p tetraloma --test integration -- native_geometry:: native_cpu:: graph_coarsen:: high_order` |

A gate also runs Metal: `TETRALOMA_TEST_DEVICE=metal-native scripts/full-tests.sh gate <part>` with `workspace` (debug, the command of the `full` tier) and `degrees`. It is not in the record, because every change runs Metal.

- **Degrees.** The degree parts take tetraloma's tests named by degree (`…::p<degree>`). At a gate: p = 1, 2, 4, 5 and 8, and p = 3 because the pyramids have no tests of their own; `sumfact` at p = 1, 2, 4, 8, 12, 16 and 20. The full range: p = 3, 6 and 7, the launch checks at p = 9 and 10, and every `sumfact` degree. A test that loops over degrees itself, such as `strategies_agree_across_degrees_and_cells` of tetraloma-function, runs whole at a gate. `scripts/full-tests.sh --check` proves that no test is in neither set.
- **Strategies.** The degree parts run the strategies of the policy (`TETRALOMA_GEOM_STRATEGY=policy`), as M18's gate and most later ones did on CUDA (C18), and M24's on Metal; `native_geometry::` and `gll_simplices_and_prisms` choose their own. The debug run of the workspace on Metal takes every strategy at p = 1–4. This holds for every gate and full-range run. The maintainer's decision, said to the agent in a session on 2026-12-26: "yes, policy strategies only". What is lost: the forced strategies (`direct`, `loops`, `sumfact`, `shared`, `cooperative`) of these tests at p ≥ 5, and on CUDA at every degree. A task that changes the kernels of a strategy the policy does not choose runs them itself.
- **Processes** (#440). Each test named by degree runs in a process of its own, because a process compiles its kernels one at a time. On CUDA up to ten run at once, and a test starts only while the GPU memory that it is expected to need fits: `shares` in `scripts/full-tests.sh` holds the measured needs, in sixteenths of the GPU. Update it when a test runs out of memory (`CUDA_ERROR_OUT_OF_MEMORY`). The gate's `tetraloma` part runs a process per module, six at once, and then `native_cpu::` and the unit tests alone. On the Mac one test runs at a time. `TETRALOMA_FULL_TESTS_JOBS` changes the number for the degree parts.
- **Driver cache** (#440). NVIDIA's driver keeps the compiled kernels in a cache of 1 GiB by default and drops the oldest ones beyond that. The gate's `degrees` part alone fills 740 MiB, so the parts of a full run dropped each other's kernels: `sumfact_f32::p16` took 100 s in one job and 2,794 s two hours later. The jobs set `CUDA_CACHE_MAXSIZE` to 4 GiB, NVIDIA's maximum.
- **`sumfact` at p = 16** (#440) is slow because of NVIDIA's compiler, not of our code. The kernels grow evenly with the degree, but the time of `ptxas` 12.6 for the f32 Jacobian on the hexahedron (sm_86) peaks there: 142, 145, 256, 36, 44 and 74 s at p = 14, 15, 16, 17, 18 and 20. `ptxas` 13.5 has a lower peak at the same place (98 s).
- **Times** (#440, 2026-12-27, builds included). CUDA on the A4000, idle: gate `degrees` 34 min and `tetraloma` 11 min, each with an empty driver cache, and `workspace` 43 min after them (another job of the same user ran beside it), together 87 min; full range `degrees` 25 min with an empty cache, then `sumfact-f64` 18 min and `sumfact-f32` 21 min. Before #440 they took 56, 24, 42, 52, 34 and 51 min. On Locust gate `degrees` takes 24 min with an empty cache and 17 min with a filled one. Metal on the local Mac, native runtime (ADR-0105): gate `degrees` 13 min, `workspace` 38 min; full range `degrees` 8 min, `sumfact-f32` 2 min with the build.
- **Tests over 10 min** (#440) on the A4000 with an empty cache: `sumfact_f32` at p = 16 (`k`, `det_j`, `facet_normals`, `j`: 10 to 13 min), `vector_size_invariance::surfaces_f32` at p = 7 (13 min) and p = 8 (10.4 min), and `::flat_f32::p7` (10.4 min). On the surface at p = 8 nearly all of the time is NVIDIA's compiler on one kernel, the pull-back on quadrilaterals, once per vector size; a split by vector size would compile the reference at size 1 twice.
- **MPI on CUDA** (#435, 2026-12-27; ADR-0104). The ranks share one GPU, and all open GPU 0. On Locust, idle, the 25 targets take 445 s on 2 ranks and 382 s on 4, 16 min with the build; `high_order_parallel` takes 293 s and 236 s of it. On the A4000, idle, 567 s and 452 s, 20 min with the build (385 s and 283 s), with at most 5.6 GB of its 16 GB of GPU memory in use. One job fits the runner's limit on both. `TETRALOMA_SKIP_PYTHON=1` is needed, because `vtk_parallel` runs the VTK oracle.
- **Native CPU with AVX-512** (#462, 2026-12-30). On the private VM the second command takes 43 min with its build, 41 min of them for the tests. Without tetraloma's 179 `high_order` tests both commands together took 21 min. The same 179 tests take 6.5 min on the A4000 workstation (AVX2, 8 threads).
- **Starting a run.** If Locust is unavailable or its GPU occupied, use `a4000`. Look at the comments of the issue first: another session may have started the run. Comment with the run, the commit and the machine, and run from a detached worktree at that commit (Lessons in `AGENTS.md`).
- **Recording it.** When every part has passed, edit the run's row in the issue: date (UTC), full commit, machine. The commit must be on `main`; for a run on a branch take the commit of `main` with the same tested code. A failed part changes nothing in the table: say so in the comment. If the machine is unreachable, the run stays due.

### MPI and multi-rank tests (M6)

- **Selecting targets.** `TETRALOMA_MPI_TESTS` takes comma-separated target names of `tetraloma-mpi-tests` (`allreduce_smoke`, `comm`, `parallel_invariance`, `scatter`, `determinism`, `locality`; M7's `partition_quality`, `partition_seed`, `partition_build`, built only with `TETRALOMA_MPI_FEATURES`; M8's `gmsh_parallel`, `vtk_parallel`, `read_memory`, and `vtkhdf_parallel`, built only with `TETRALOMA_MPI_FEATURES=hdf5`) and runs only those, for example `TETRALOMA_MPI_TESTS=comm,scatter scripts/mpi-test.sh 1 2`. An unknown name is an error.
- **Rank-count guard (E2, ADR-0068).** `scripts/mpi-test.sh`, `scripts/run-examples.sh` and `scripts/bench/halo-exchange.sh` export the rank count of each run as `TETRALOMA_EXPECT_RANKS` to every rank (Open MPI: `-x TETRALOMA_EXPECT_RANKS`; MPICH's hydra forwards the environment). `tetraloma_mpi_tests::run`, the MPI examples (`halo_exchange`, `distributed_mesh`, `parallel_io`; `tetraloma_examples::check_world_size`) and tetraloma-bench's `halo_exchange` compare it with their world size first (`tetraloma_testing::check_world_size`) and fail at once on every rank, before any collective, with `rank-count guard: world size 1, but TETRALOMA_EXPECT_RANKS=4 ranks were requested …`. Unset means no check, so direct `mpirun` runs and users' runs are unaffected; an empty or non-positive value is an error. This message means the launcher did not start one world of N ranks: usually an `mpirun` from another MPI than the one the program links, or Ubuntu 24.04's MPICH (Hosted CI). `scripts/check-rank-guard.sh` checks the guard itself: `allreduce_smoke` and `halo_exchange` under `mpirun -n 1` with `TETRALOMA_EXPECT_RANKS=2` must fail with that message, and with `=1` pass; then `allreduce_smoke` under `mpirun -n N` (`--ranks N`, default 2) with `TETRALOMA_EXPECT_RANKS=N+1` must fail with the message from every rank, which shows that the launcher forwards the variable to every rank (with `--map-by node`, to every node). A rank without the variable would wait in the allreduce until the time limit.
- **Abort hook.** Every target runs through `tetraloma_mpi_tests::run`, which installs a panic hook that prints the panic and calls `MPI_Abort` (rsmpi's safe `Communicator::abort`). A failed check or a `todo!()` on one rank therefore ends the whole job with a non-zero status, instead of leaving the other ranks waiting in their next collective until the time limit.
- **`ThreadComm`.** `tetraloma_testing::ThreadComm` is an in-process communicator with one thread per rank: `ThreadComm::run(n, |comm| …)` runs the closure on `n` ranks and returns the results in rank order. It runs multi-rank code in `cargo test --workspace` without MPI (`tetraloma/tests/{parallel_threads,build_on_threads,index_map_threads,scatter_threads,partition_threads,tags_threads}.rs`); the acceptance checks themselves are in `tetraloma_testing::parallel`, shared by the ThreadComm tests and the MPI targets. Each rank thread opens its own `test_client()`. Concurrent rank threads in one process are capped in FIFO order at a quarter of the hardware threads on the CPU backend and half on GPU backends, at least one (`TETRALOMA_THREAD_COMM_BUDGET=<n>` overrides the budget). A panic on one rank stops the others at their next communication, and `run` resumes the first panic, so a failed rank never hangs the test. The `tetraloma_device::testing::with_*` overrides are thread-local and do not reach the rank threads: set them inside the closure, or use `TETRALOMA_VECTOR_SIZE`.
- **Local MPI runs on the local Mac** use the native CPU backend on 1–4 ranks, with the command of the row "MPI on the CPU" above. The MPI tests on Metal ended with #435: MPI on CUDA covers GPU kernels under MPI (ADR-0104). `scripts/mpi-test.sh` still accepts `metal-native` and `metal`, for diagnosis (unsandboxed). macOS has no affinity mask, so `scripts/mpi-test.sh` divides the performance cores among the ranks through `TETRALOMA_CPU_THREADS` when that is unset (`scripts/mpi-cpu.sh`). On the Mac mini, see the hwloc note in "Notes on the local Mac".
- **Binding ranks.** Each rank's CPU backend starts one thread per CPU it may use unless `TETRALOMA_CPU_THREADS` is set, and without explicit binding a rank may use every core of its socket or node. Multi-rank CPU runs therefore bind each rank to its share of the cores. In hosted CI the MPI jobs bind one hardware thread per rank (`-bind-to hwthread` under MPICH, `--use-hwthread-cpus --bind-to hwthread` under Open MPI, through `TETRALOMA_MPIRUN_FLAGS`); unbound, `parallel_invariance` took 454 s on 3 ranks against 14 s on 2 and exceeded the limit on 4. On Kathleen, bind each rank to its share of a node's 40 cores with `TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=<40 / ranks per node> --bind-to core"`, set in the command so that it replaces the runner's `--map-by node`: `PE=5` for 16 ranks on two nodes. Unbound, the M6 review run exceeded the 600 s limit at 8 and 16 ranks (job 614434); bound, it passed in 217 s (job 614468).

### Partitioners (M7)

- **Features.** tetraloma's `metis` (METIS on rank 0; the `metis` crate builds its own METIS, no system library), `scotch` (Scotch on rank 0, system `libscotch` through scotch-sys), `ptscotch` (PT-Scotch through ptscotch-sys) and `parmetis` (ParMETIS through parmetis-sys) forward to tetraloma-partition (ADR-0029). `ptscotch` and `parmetis` imply `mpi`. `metis` and `parmetis` exclude each other (`compile_error!`, ADR-0033), so the partitioner tests run in two sets: `metis,scotch,ptscotch` and `scotch,ptscotch,parmetis`. The sys crates' own feature `mpi` is off by default, so `cargo test --workspace` needs none of the libraries.
- **Finding the libraries.** ptscotch-sys looks in `SCOTCH_DIR` (`include/`, `lib/`), else `/usr/include/scotch`, `/usr/include`, `/usr/local` and `/opt/homebrew`; parmetis-sys in `PARMETIS_DIR`, and for `metis.h` in `METIS_DIR`, else beside `parmetis.h`, else the system paths. scotch-sys (the `scotch` feature) adds only `/usr/include/scotch`, so on the local Mac it needs `CPATH` and `LIBRARY_PATH` naming Scotch 7.0.14 (Notes on the local Mac).
- **Libraries.** Local Mac: Scotch 7.0.14 (with PT-Scotch) and ParMETIS from `scripts/hpc/build-partition-libs.sh <prefix>`, with `PARMETIS_DIR` = `METIS_DIR` = `<prefix>/parmetis-4.0.3`, and Homebrew's `metis`; Homebrew's Scotch 7.0.18 is not used (Notes on the local Mac, ADR-0034). The M3 Max used Homebrew's Scotch 7.0.14. Kathleen: the same script in a job (Kathleen reference), with the exports in `KATHLEEN_MODULES`. Hosted CI: Ubuntu's packages (the ptscotch workflow).
- **Test commands** (local Mac; `S=<prefix>/scotch-7.0.14`, and `SCOTCH_ENV` stands for `SCOTCH_DIR=$S CPATH=$S/include:/opt/homebrew/include LIBRARY_PATH=$S/lib:/opt/homebrew/lib DYLD_LIBRARY_PATH=$S/lib`; for `parmetis` add the two variables above; with `ptscotch` or `parmetis` also `HWLOC_COMPONENTS=-darwin` on the Mac mini):

  | Purpose | Command |
  | --- | --- |
  | partitioner crates, METIS set | `SCOTCH_ENV cargo test -p tetraloma-partition -p tetraloma --features tetraloma/metis,tetraloma/scotch,tetraloma/ptscotch` |
  | partitioner crates, ParMETIS set | `… cargo test -p tetraloma-partition -p tetraloma --features tetraloma/scotch,tetraloma/ptscotch,tetraloma/parmetis` |
  | M7 MPI targets (local Mac, native CPU) | `SCOTCH_ENV TETRALOMA_MPIRUN_FLAGS="-x DYLD_LIBRARY_PATH=$S/lib" TETRALOMA_TEST_DEVICE=native-cpu TETRALOMA_MPI_FEATURES=partitioners,metis TETRALOMA_MPI_TESTS=partition_quality,partition_seed,partition_build scripts/mpi-test.sh 1 2 3 4`, and with `partitioners,parmetis` |
  | M7 MPI targets on one Kathleen node | `scripts/hpc/remote-test.sh kathleen --ranks 8 --time 01:00:00 -- 'TETRALOMA_MPI_FEATURES=partitioners,metis TETRALOMA_MPI_TESTS=partition_quality,partition_seed,partition_build TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=5 --bind-to core" scripts/mpi-test.sh 4 8'` |

  `TETRALOMA_MPI_FEATURES` adds features of tetraloma-mpi-tests to the build: `partitioners` (Scotch and PT-Scotch) with `metis` (the acceptance run) or `parmetis`.

### Parallel I/O (M8)

- **HDF5.** The `hdf5` feature (tetraloma, tetraloma-io, tetraloma-mpi-tests) builds hdf5-metno 0.15.1 against HDF5 1.10.10 to 2.2.0; hdf5-metno-sys reads `HDF5_DIR/include` and `HDF5_DIR/lib`. With `mpi` as well, VTKHDF files are written collectively through HDF5's MPI-IO driver, which needs an HDF5 built with MPI (`H5_HAVE_PARALLEL`); without `mpi` rank 0 writes the gathered pieces (ADR-0035, rule 8). Local Mac: Homebrew's `hdf5-mpi` (2.2.0, against Homebrew's Open MPI), `HDF5_DIR=/opt/homebrew/opt/hdf5-mpi`. Hosted CI: Ubuntu's `libhdf5-mpich-dev` (1.14.6 on Ubuntu 26.04) and `libhdf5-openmpi-dev` (1.10.10 on 24.04), whose headers and libraries lie in separate trees, so the mpi jobs link them under one `HDF5_DIR` in `$RUNNER_TEMP`. Kathleen and Locust need no HDF5: bullets 3–4 run on the local Mac and in CI. Reading back: HDF5 opens files without close-on-exec, so a process started while a file is open keeps its lock; the oracle runs with `HDF5_USE_FILE_LOCKING=FALSE` (T9).
- **Test files.** The M8 checks write into `$TETRALOMA_M8_TMP`, else `<repo>/target/m8-tmp`, which ranks on two Kathleen nodes share (their `/tmp` is node-local RAM). `read_memory` reads `$TETRALOMA_M8_BOX` if set, else a small box that rank 0 writes (the smoke run of every `scripts/mpi-test.sh`); `cargo run --release -p tetraloma-testing --bin gen-gmsh-box -- 119 target/m8/box119.msh` writes the 10^7-cell box (about 460 MB) in a separate process before the measured run.
- **Memory run (bullet 2).** Release build (`TETRALOMA_MPI_PROFILE=release`), `Block`, no ghosts, f64 on the CPU, 8 ranks on one Kathleen node, with glibc's mmap threshold fixed at 1 MiB: `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=1048576:glibc.malloc.trim_threshold=1048576`, forwarded to the ranks with `-x GLIBC_TUNABLES` (ADR-0036). With glibc's default, dynamic threshold the peak resident memory also counts memory tetraloma has freed and glibc keeps resident (about 190 MiB per rank on this box), so the bound measures the allocator instead of tetraloma.
- **Users of tetraloma on Linux do not need the setting** (ADR-0036). Nothing leaks without it: the memory glibc keeps stays with the process and later allocations reuse it, but a read's peak resident memory is higher than what tetraloma holds. For runs near a node's memory limit, set the same `GLIBC_TUNABLES` (and forward it to the ranks), tune glibc otherwise, or use another global allocator in the application.
- **Test commands:**

  | Purpose | Command |
  | --- | --- |
  | VTKHDF, gather path (local Mac) | `HDF5_DIR=/opt/homebrew/opt/hdf5-mpi cargo test -p tetraloma-io --features hdf5`; `HDF5_DIR=/opt/homebrew/opt/hdf5-mpi cargo test -p tetraloma --features hdf5 --test integration io_threads::vtkhdf` |
  | M8 MPI targets (local Mac, native CPU) | `HDF5_DIR=/opt/homebrew/opt/hdf5-mpi TETRALOMA_TEST_DEVICE=native-cpu TETRALOMA_MPI_FEATURES=hdf5 TETRALOMA_MPI_TESTS=gmsh_parallel,vtk_parallel,vtkhdf_parallel,read_memory scripts/mpi-test.sh 1 2 3 4` |
  | Bullet 1 at 5–8 ranks on one Kathleen node | `scripts/hpc/remote-test.sh kathleen --ranks 8 --time 01:00:00 -- 'TETRALOMA_SKIP_PYTHON=1 TETRALOMA_MPI_TESTS=gmsh_parallel TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=5 --bind-to core" scripts/mpi-test.sh 5 6 7 8'` |
  | Bullet 2 on one Kathleen node | `scripts/hpc/remote-test.sh kathleen --ranks 8 --time 01:00:00 -- 'cargo run --release -p tetraloma-testing --bin gen-gmsh-box -- 119 target/m8/box119.msh && TETRALOMA_M8_BOX=target/m8/box119.msh TETRALOMA_MPI_PROFILE=release TETRALOMA_MPI_TEST_TIMEOUT=1800 TETRALOMA_MPI_TESTS=read_memory GLIBC_TUNABLES=glibc.malloc.mmap_threshold=1048576:glibc.malloc.trim_threshold=1048576 TETRALOMA_MPIRUN_FLAGS="--map-by node:PE=5 --bind-to core -x GLIBC_TUNABLES" scripts/mpi-test.sh 8'` |

  `GLIBC_TUNABLES` in the command applies to `mpirun` and, through `-x`, to every rank. The box goes to the remote tree's `target/` on Lustre: Kathleen's nodes are diskless.

### User documentation (D1)

- **Tools.** `scripts/install-doc-tools.sh` installs the pinned book tools, mdBook 0.5.3 and mdbook-katex 0.10.0, with `cargo install --locked` into `~/.cargo/bin`, and skips a tool already at its pin; `--check` installs nothing and fails unless both are at their pins. Not the newest mdBook 0.5.4: mdbook-katex 0.10.0 is built against mdBook 0.5.3 and logs a `WARN` under any other mdBook, which the checks reject (plan D1, question 5 and Deviations log). KaTeX's stylesheet and fonts are committed in `docs/user/src/katex/`, so the build needs no network.
- **Local flags.** The site and the API doctests use the site's features (`tetraloma/mpi,tetraloma/hdf5,tetraloma/scotch,tetraloma/ptscotch,tetraloma/metis,tetraloma/tetrabridge`; ADR-0067, rule 2, and ADR-0110), so `scripts/check-user-docs.sh` needs MPI, a parallel HDF5 and Scotch with PT-Scotch. On the local Mac: `HDF5_DIR=/opt/homebrew/opt/hdf5-mpi` (Parallel I/O (M8)), `SCOTCH_ENV` of Partitioners (M7) (Scotch 7.0.14 from `<prefix>/scotch-7.0.14`, with `DYLD_LIBRARY_PATH`), and on the Mac mini `HWLOC_COMPONENTS=-darwin` for `cargo test --doc` with the site's features (Notes on the local Mac). `--parmetis` also needs `PARMETIS_DIR` = `METIS_DIR` = `<prefix>/parmetis-4.0.3`. `<prefix>` is the partition-library prefix of Notes on the local Mac. The book alone (`mdbook build docs/user`) and the book's doctests need none of these; the `hdf5` feature of tetraloma-examples needs `HDF5_DIR`.
- **Output.** The site goes to `site/` (`TETRALOMA_SITE_DIR` overrides it): the book at `site/`, the API of the thirteen library crates at `site/api/`. `mdbook build docs/user` alone writes `docs/user/book/`. Both are git-ignored. The checks write their report to `target/user-docs/report.txt` and the build logs to `target/user-docs/logs/` (`mdbook.log`, `rustdoc-<crate>.log`, `doctest-list.log`). The cargo steps take the lock `target/user-docs.lock`; remove it if a killed run left it behind.
- **Commands:**

  | Purpose | Command |
  | --- | --- |
  | install or check the tools | `scripts/install-doc-tools.sh`; `scripts/install-doc-tools.sh --check` |
  | build the book only | `mdbook build docs/user` |
  | every check of ADR-0067, rule 7: build the site, then audit it | `scripts/check-user-docs.sh` (with the local flags above) |
  | the checks again on the last build, without cargo | `scripts/check-user-docs.sh --no-build` |
  | the API checks (developer citations, book links, examples) of one crate | `scripts/check-user-docs.sh --no-build --audit-only <crate>` |
  | the second audit: tetraloma-partition with `parmetis` | `scripts/check-user-docs.sh --parmetis` (with `PARMETIS_DIR` and `METIS_DIR`) |
  | print every failure, not only the counts | add `--verbose` |
  | build the site without the checks: the book at `site/`, the API of the thirteen crates at `site/api/` | `scripts/build-site.sh` |
  | the book's doctests (native CPU backend) | `cargo test -p tetraloma-examples --doc` |
  | regenerate the figures (`docs/user/src/figures/`; the test `figures_are_generated` compares them) | `cargo run -p tetraloma-examples --bin figures` |
  | one program of the book | `scripts/run-examples.sh --example <name>`; on Metal with `--features metal-native` (unsandboxed). An MPI program runs under `mpirun` on `--ranks <n>` (default 2), and the script adds the feature `mpi` and the hwloc workaround itself; `--features hdf5` (with `HDF5_DIR`) adds the VTKHDF part of `parallel_io`. `--serial` or `--mpi` without `--example` runs every serial or MPI program. |

  Hosted CI runs the same script in the `docs` job, and the `pages` workflow deploys the site from `main` (D1 T2; docs/design.md, "CI matrix").

## Troubleshooting

From `IMPLEMENTATION.md` of the earlier workflow (ADR-0069).

| Symptom | Fix |
| --- | --- |
| The skills are missing in Claude Code | `ls -l .claude/skills` must show one link per skill to `../../.agents/skills/<name>`; a link created during a session needs `/reload-skills` or a restart |
| A subagent is not found | Restart Claude Code; a new `agents` directory is only picked up at session start |
| A subagent's worktree lacks recent commits | Check that `.claude/settings.json` still sets `worktree.baseRef` to `"head"` |
| An agent stops following a skill late in a long session | Start a fresh session and say "Continue."; compaction keeps only the start of an invoked skill |
| Too many permission prompts | Add allow rules to `.claude/settings.local.json` (personal) or `.claude/settings.json` (shared) |
| A test needs a tool you do not have | The test-runner reports it as unavailable; CI or a remote target covers it |
| A remote run hangs at SSH or asks for a password | The shared connection is closed or the VPN is down: run `ssh myriad true` (or the target's alias) in a terminal |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` on a remote target | Only with `cuda-cpp` (NVRTC): the CUDA toolkit is newer than the node's driver; use the toolkit recorded above (ADR-0001) |
| A V100 build or load failure after loading a CUDA 13 toolkit | V100 jobs need CUDA 12.x |
| Remote jobs left in the queue | `scripts/hpc/status.sh`, then `scripts/hpc/cancel.sh <job id>` |
| The plan and the code disagree | The pull requests' deviations and the ADRs explain why (for milestones before M11, the plan's Deviations log); if they do not, ask a reviewer to compare them |

## Change history

| Date | Change |
| --- | --- |
| 2026-10-17 | Created with the targets and the Myriad reference; E0 fills in the rest. |
| 2026-10-18 | Myriad checks of E0 T6; CubeCL's LLVM on Myriad from Spack (ADR-0004); Rust 1.99 (ADR-0003). |
| 2026-10-18 | Myriad V100 column (E0 T7): acceptance, Open MPI, kernel caches on node-local scratch. |
| 2026-10-18 | Locust column and reference (E0 T9): acceptance, environment on the data disk, node-load results. |
| 2026-10-19 | Myriad A100 column (E0 T8); target roles after ADR-0006. |
| 2026-10-19 | Record closed (E0 T10): no open E0 fields; the hosted CI provider is chosen in M0. |
| 2026-10-19 | M0: hosted CI on GitHub Actions, test commands, Locust doctest linker (`RUSTDOCFLAGS`), CubeCL's database under `$TMPDIR` via `cubecl.toml`. |
| 2026-10-19 | M0 review: MPI on CUDA row (Myriad V100); `mpi-test.sh` links the `TETRALOMA_TEST_DEVICE` backend and needs no `jq`; debug profile and the buildid overflow override. |
| 2026-10-24 | M3s T7: Myriad CPU-only target `myriad-cpu` (D nodes, ADR-0014): target row, reference section and test command; prologue line `cpus:`. |
| 2026-10-24 | M3s T19: Kathleen target `kathleen` (Slurm, ADR-0016): target row, reference section, test commands; `myriad-cpu` becomes the CPU fallback. |
| 2026-10-27 | M5 T1: pinned Python oracles `vtk==9.7.1` and `meshio==5.3.5` in `.venv` (ADR-0024, ADR-0025): setup, `TETRALOMA_PYTHON` and `TETRALOMA_SKIP_PYTHON`; hosted CI installs them in the cpu and vulkan jobs. |
| 2026-10-30 | M6 T16: MPI and multi-rank tests: `TETRALOMA_MPI_TESTS`, the abort hook, `ThreadComm`, and local MPI runs on the M3 Max (CPU runtime on 1 rank, Metal on 1–4). |
| 2026-10-30 | M6 final run: multi-rank CPU MPI runs bind their ranks: one hardware thread per rank in hosted CI, `--map-by node:PE=… --bind-to core` on Kathleen. |
| 2026-10-31 | Homebrew Scotch and METIS on the M3 Max; `CPATH` and `LIBRARY_PATH` for the `scotch` feature (M7 T4). |
| 2026-10-31 | M7 T7: `scripts/hpc/build-partition-libs.sh` builds Scotch/PT-Scotch and ParMETIS (with its METIS) on Kathleen and the M3 Max; Kathleen's settings export their paths. |
| 2026-10-31 | M7 T10: partitioner features, library lookup and test commands; the ptscotch workflow runs both feature sets of ADR-0033. |
| 2026-11-02 | ADR-0034: the local Mac is the M6 Mac mini (M3 Max kept as history): targets, local tools, E0 record column, notes (hwloc workaround, performance levels, Python 3.14, Scotch 7.0.14 instead of Homebrew's 7.0.18), local partitioner commands. |
| 2026-11-03 | ADR-0037: the A4000 workstation `a4000` as the first CUDA fallback: target row, reference section, acceptance. |
| 2026-11-03 | M8 T11: Parallel I/O (M8): HDF5 setup (`HDF5_DIR`), test files (`TETRALOMA_M8_TMP`, `TETRALOMA_M8_BOX`), `TETRALOMA_MPI_PROFILE`, the memory run's glibc setting and the users' note (ADR-0036), M8 test commands; the mpi jobs install Ubuntu's parallel HDF5 and run the `hdf5` steps; `check-local-tools.sh` checks a parallel HDF5. |
| 2026-11-04 | M8 review: hosted CI's cpu-tetraloma sets `TETRALOMA_IO_THREADS_SUBSET=1` (the full corpus in f32 and f64 took 55 min of the job). |
| 2026-11-04 | Hosted CI under 20 min (it took 52–59 min, cpu-tetraloma): cpu-tetraloma in six shards and vulkan in five jobs (`scripts/ci-tetraloma-shard.sh`; `io_threads`' `global_mesh_identical` and `global_mesh_identical_subset` are one test per rank count), each MPI's `hdf5` steps in a job of their own. vulkan no longer passes `--nocapture`. ptscotch builds without debug info: its 2.5 GB cache had pushed the apt caches out of the 10 GB, and one MPI job then spent 21 min downloading packages. One cargo test per shard: under cargo-nextest (a process per test) tetraloma's suite ran five times slower. |
| 2026-11-05 | M8 follow-ups, remote runner: commands see `TETRALOMA_HPC_TREE` and `TETRALOMA_MPI_TEST_DIR=<results>/mpi-test` (`mpi-test.sh` no longer shares `target/mpi-test/` between jobs, and greps `build.json` with `-a`); a Locust or a4000 job kills its whole process group when its command ends or is cancelled, so no GPU process outlives it; the after-run load probe waits `TETRALOMA_HPC_LOAD_SETTLE` seconds (15); each poll and the collection of results get `TETRALOMA_HPC_POLL_LIMIT` seconds (120) to answer, so a stale SSH connection ends the runner with status 125 instead of hanging. |
| 2026-11-05 | Smaller builds and a shorter local suite. The integration tests of tetraloma, tetraloma-device, tetraloma-geometry, tetraloma-io, tetraloma-refcell, tetraloma-topology and tetraloma-testing are one executable per crate (`tests/main.rs`, `[[test]] name = "integration"`; a file's tests are `<file>::...`), and debug builds keep line tables for workspace crates and no debug info for dependencies: a clean `cargo test --workspace --no-run` makes 33 executables instead of 79 and takes 4.8 GB instead of 12 GB and 108 s instead of 168 s (each feature combination is a build of its own; this worktree's target/ had grown to 183 GiB during M8). `scripts/ci-tetraloma-shard.sh` selects modules of the one executable. `ThreadComm::run` limits the rank threads of a process to half the hardware threads: CubeCL's device-channel clients spin while the queue is full (docs/cubecl-upstream.md, C14), and `io_threads` took 808 s with the hardware threads as the limit, 311 s with half and 287 s with a quarter. `io_threads::global_mesh_identical` reads the corpus subset by default (`TETRALOMA_IO_THREADS_FULL=1`: the full corpus, which `gmsh_parallel` reads under MPI at 1–4 and 8 ranks, ADR-0035), and the 5–7 rank tests no longer read a second time with `Block` named when the default is `Block`. `cargo test -p tetraloma` on the CPU runtime: 18 min including the build (tetraloma's part of the 45-min suite before). Hosted CI no longer sets `TETRALOMA_IO_THREADS_SUBSET`. |
| 2026-11-07 | Hosted CI back under 20 min after M9 (cpu-tetraloma-6 took 37 min and cpu 25 min): cpu-tetraloma in eight shards, M9's `submesh_threads` and `submesh` in shard 7 and `orient_threads` in shard 8 (`scripts/ci-tetraloma-shard.sh`); vulkan runs shards 5–8 in one job. tetraloma-geometry's integration tests (8 min, the orient tests of M9) moved from cpu to cpu-tetraloma-1, the shortest shard. Thread tests slow each other down: in one shard with M9's, `scatter_threads::consistency` took 20 min. |
| 2026-11-08 | M9h T2: CUDA tools on Locust (`ptxas`, `compute-sanitizer`; `ncu` refused by the driver), `scripts/bench/cuda-resources.sh`; `status.sh` shows a running direct job's last output line. |
| 2026-11-14 | Hosted CI after M9h (M9h's tests took cpu-tetraloma-4 and -6 to 26–28 min): M9h's tests are one test per degree (`<test>::p<p>`); cpu-tetraloma in eleven shards, p = 1–4 shared over shards 2, 3, 6, 9, 10 and 11, `submesh` in shard 10, `vector_size_invariance` at p = 3 and 4 alone in shard 11 (next to it, submesh's and io_threads' tests ran two to ten times slower on lavapipe); shards h5–h8 hold p = 5–8 (release only), which hosted CI does not run: on lavapipe p = 5 took 20 min, p = 6 33 min and p = 7 and 8 over an hour each (maintainer, 2026-11-14). vulkan has a 40-min timeout, so a runaway job keeps its log. On a branch, builds without the main-branch cache add about 6.5 min to cpu (26 min on the branch, about 18 on main) and 6.5–7.5 min to each vulkan job; the 20 min are for main. Job times vary by up to half between runs of the same tests (vulkan-other: 17.4 and 24.4 min). |
| 2026-11-20 | E1 (ADR-0066): the project, its crates, `TETRALOMA_*` variables, the runner internals (`.tetraloma-hpc/`) and the CI jobs (`cpu-tetraloma`) carry the name tetraloma; the repository moved to github.com/tetracl/tetraloma. Remote directories keep their old names until the cleanup after E1 (Targets). |
| 2026-11-20 | E2 (ADR-0068): the MPICH jobs run on `ubuntu-26.04` (MPICH 4.3.2, parallel HDF5 1.14.6), since Ubuntu 24.04's MPICH starts every process as a singleton (Launchpad bug 2072338); the rank-count guard (`TETRALOMA_EXPECT_RANKS`, `scripts/check-rank-guard.sh`); the MPI jobs run `halo_exchange` on 1–4 ranks; the runner image is part of the mpi jobs' cargo cache keys and of the apt `.deb` cache keys. |
| 2026-11-20 | D1 T1 (ADR-0067): User documentation (D1): the pinned book tools (mdBook 0.5.3, mdbook-katex 0.10.0), local flags, output and commands of the book and its checks; local tools row. |
| 2026-11-21 | E3: `high_order_invariance::vector_size_invariance` at p = 4 moves from shard 11 to a shard 12 of `scripts/ci-tetraloma-shard.sh`, with a job vulkan-12: p = 3 and p = 4 in one process on lavapipe took 885 s on main's run 44833612710 and over 30 min on the next, 44833632046, whose vulkan-11 hit the 40-min limit (kept, so a runaway job ends with its log). cpu-tetraloma runs shards 11 and 12 in one job (7 min together), followed by `scripts/check-ci-shards.sh`, which lists the shards' tests through the script's listing mode (`TETRALOMA_SHARD_LIST=1`) and fails on a test in no shard or in two, and on a CI matrix that lacks a shard; cpu runs shellcheck on the two shard scripts. |
| 2026-11-21 | Agent workflow (ADR-0069): rules now in `AGENTS.md`; the troubleshooting table moved here from `IMPLEMENTATION.md`. |
| 2026-11-22 | `ThreadComm::run` rank-thread budget made FIFO-fair with default `(cores / 4).max(1)` on the CPU runtime (keeping `(cores / 2).max(1)` on GPU backends), overrideable via `TETRALOMA_THREAD_COMM_BUDGET` (C14). |
| 2026-11-22 | `tetraloma/tests/compile.rs` (`trybuild`) moved out of `integration` into its own `[[test]] name = "compile"` target (`scripts/ci-tetraloma-shard.sh` shard 5 and `scripts/check-ci-shards.sh` updated). |
| 2026-11-22 | ADR-0073: local Mac CPU test runner `scripts/test-cpu.sh` (`--test-threads=1` on CubeCL crates, `--with-rdeps` mechanical scoping, measured 2.49× speedup 849.68 s → 341.15 s on 16 integration tests) and full-tier scoping for host-only changes. |
| 2026-11-22 | M11 T1: `fenics-basix==0.11.0` pinned in `.venv` and `scripts/check-local-tools.sh` for the Basix element fixtures (`scripts/fixtures/element/generate.py`); `conformance.yml` triggers on `tetraloma-element/` and runs `export-fixtures --check`. |
| 2026-11-26 | M18 T7 (ADR-0074): test support below the mesh lives in `tetraloma-comm-testing` and `tetraloma-testing-base` (re-exported by `tetraloma-testing`); foundation crates dev-depend on them directly, so runs of foundation crates alone name `tetraloma-testing-base/<backend>`, `tetraloma-testing-base/mpi` or `tetraloma-comm-testing/mpi`. |
| 2026-11-27 | ADR-0078 (#131): `CommDyn::raw` defaults to `None`, so `ThreadComm` drops its `raw` override and `dep:mpi` leaves `tetraloma-comm-testing`, `tetraloma-testing-base` and `tetraloma-testing`; MPI runs no longer need `tetraloma-testing/mpi`, `tetraloma-testing-base/mpi` or `tetraloma-comm-testing/mpi`. |
| 2026-11-28 | M12 T1 (ADR-0080): `symfem==2025.12.0` pinned in `.venv` and `scripts/check-local-tools.sh` for the Symfem DOF-count fixture (`scripts/fixtures/element/generate.py`); `conformance/` adds `tetraloma-element` and `[profile.dev]` / `[profile.dev.package."*"]` `opt-level = 3` for M12 A2. |
| 2026-12-13 | ADR-0093: routine `quick`/`full` CPU build, `clippy` and CPU test offload from the local Mac to `a4000` via `scripts/remote-dev.sh` (stubbed tests in `scripts/tests/remote-dev.sh`, checked in hosted CI `cpu`). |
| 2026-12-13 | ADR-0094: replace 10-job Vulkan CI matrix with a single representative `vulkan` job (`scripts/ci-vulkan.sh --release`, Mesa lavapipe) covering every GPU kernel family; `scripts/check-ci-shards.sh` checks the `cpu-tetraloma` shard matrix. |
| 2026-12-13 | Shorten hosted `ci/cpu` (~76–85 min, 60% in `tetraloma-function` under C14 thread contention): `scripts/test-cpu.sh` gains `--exclude`, `ci/cpu` runs CubeCL crates at `--test-threads=1` and excludes `tetraloma-function`, and `cpu-function-1..3` runs `scripts/ci-function-shard.sh` at `--test-threads=1` (verified by `scripts/check-ci-shards.sh`). |
| 2026-12-15 | ADR-0097 adds the private AVX-512 VM for suitable non-MPI CPU tests and standalone benchmarks. |
| 2026-12-17 | Remote Rex sessions (#382, #383; see "Remote Rex sessions"): opt-in `TETRALOMA_REX_HOSTS` in `scripts/hpc/targets.env` (template in `scripts/hpc/targets.example.env`). For listed hosts, `scripts/remote-dev.sh` (`--check` verifies local `rex`/`python3`, `rex -S <host> ls` and remote `python3` without starting a session) runs the CPU worker and its exclusive `flock` inside a dedicated remote Rex session (`scripts/remote-dev-rex.sh`, `scripts/rex-follow.py`), aborts and cleans up on pre-dispatch sync failure (with a 30-minute worker wait timeout that lets an active sync finish), reconnects up to twice with independent `stdout`/`stderr` byte offsets after dispatch without replaying the command, exits 125 while retaining the session and `DEV_BASE/.locks/rex.*` directory for recovery if monitoring fails, and cleans up on completion or explicit `SIGINT`/`SIGTERM` while leaving unrelated panes alone (`SIGHUP` after dispatch retains the session); separately, `scripts/hpc/remote-test.sh a4000` opens a Rex log-monitor pane (`tail -n +1 -F output.log`) while keeping the detached CUDA job, timeout, cancellation and result collection under the HPC runner. Unlisted hosts (including Locust, Kathleen and Myriad) keep their existing workflows unchanged. |
| 2026-12-23 | ADR-0100: hosted CI is the workspace CubeCL CPU run of a task pull request; `quick` runs the affected tests of a CubeCL crate; `full`, hosted CI and the first review round start together. |
| 2026-12-24 | ADR-0102: the runs of a gate take one hour as a target and two hours at most; order of reductions, what is never cut, and acceptance tests run once on every named backend in their task. |
| 2026-12-26 | ADR-0103 (#427): hosted CI in a pull request set and a nightly set, chosen by `scripts/ci-select.sh`; the `ThreadComm` tests that MPI targets cover move to the nightly set (`scripts/ci-nightly-tests.txt`); a merge starts no test job; process documents run a short job. |
| 2026-12-26 | ADR-0103 (#428): `scripts/full-tests.sh` runs the gate degrees and the full range in parts; the issue "Full test runs" and `scripts/full-tests-due.sh` say which runs are due; Myriad leaves the routine fallbacks. |
| 2026-12-27 | ADR-0104 (#435): MPI on CUDA on 2 and 4 ranks on Locust or the A4000 workstation, which gets Open MPI and `--ranks` up to 4; its row in `scripts/full-tests-due.sh`; the MPI tests on Metal end. |
| 2026-12-27 | ADR-0105 (#438): the Metal runs use CubeCL's native runtime, `metal-native`; Metal through wgpu, `metal`, is best effort, without a required run. |
| 2026-12-27 | #440: the GPU jobs set `CUDA_CACHE_MAXSIZE` to 4 GiB; the slow degree tests are split by meshes, precision and quantity; `scripts/full-tests.sh` starts them by the GPU memory they need and runs the gate's `tetraloma` part in a process per module. |
| 2026-12-28 | #443: the book's MPI programs run on CUDA on 2 and 4 ranks, which share the GPU; `scripts/run-examples.sh` starts 2 ranks by default on CUDA too. |
| 2026-12-30 | M26.T3 (ADR-0096): CubeCL's CPU runtime is gone; the CPU tests run on the native CPU backend, which `TETRALOMA_TEST_DEVICE` unset, `cpu` and `native-cpu` name. `scripts/test-cpu.sh` runs every crate at libtest's default parallelism, the MPI tests run once per rank count, `scripts/ci-vulkan.sh` runs GPU-only tests, and `scripts/check-kernel-bodies.py` compares the GPU kernels with a base commit. |
| 2027-01-02 | M27.T1 (ADR-0109, ADR-0110): CubeCL 0.11.4 in every pin, with tracel-llvm-bundler 23.1.0-5; Myriad's LLVM waits. `scripts/bench/degree-sweep.sh` and `function-sweep.sh` accept `metal-native`. `scripts/check-workspace-deps.sh` also rejects two CubeCL versions and Tetraleaf. env-check reads the `nvidia-smi` header of driver 620, which Locust has. |
