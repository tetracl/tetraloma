# ADR-0093: Offload routine CPU builds and tests to the A4000 Threadripper workstation

Status: Accepted
Date: 2026-12-13
Decision issue: #325
Raised by: Maintainer request (2026-12-13, ahead of M23–M26)

## Context

Under the current design (`docs/design.md` §16, §17, §18 `CI matrix`, §25 `Standing matrix`) and ADR-0073, coding agents run on the local M6 Mac mini (12 cores, 24 GB RAM, macOS arm64) and execute `quick` (`cargo clippy`, per-crate CPU tests) and `full` (`cargo clippy --workspace`, CPU tests, Metal) builds and tests locally on the Mac.

Three practical constraints motivate offloading routine CPU compilation and testing off the M6 Mac mini ahead of M23–M26:

1. **M6 Mac mini resource ceiling and CubeCL CPU turnaround.** Full workspace CPU runs take ~35–45 min through `scripts/test-cpu.sh` (ADR-0073, ADR-0092), `AGENTS.md` restricts the Mac to one local `cargo test` at a time to avoid stalling CubeCL CPU tests, and 24 GB RAM limits concurrent builds or multi-worktree development.
2. **Existing departmental `a4000` workstation capacity (ADR-0037).** The project already has `a4000` configured in `scripts/hpc/targets.env` (AMD Ryzen Threadripper 3970X: 32 cores / 64 threads, AVX2+FMA, 251 GB RAM, Ubuntu 22.04, local NVMe under `~/local_disk`, Rust 1.99 already installed). Under ADR-0037 its role is limited to first CUDA fallback and architecture comparisons through `scripts/hpc/remote-test.sh`.
3. **Why `scripts/hpc/remote-test.sh` is ill-suited for tight edit-compile-test loops.** `remote-test.sh` is designed for queued HPC/GPU runs and structured result archiving: every invocation runs a login-node `cargo fetch` + `cargo check` step, records two 5 s node-load snapshots before and after the command, polls on a 30 s interval, and locks the branch's CUDA tree. That adds ~15–60 s of wrapper overhead per invocation, making it awkward for `quick` (`clippy` / single-crate `cargo test`) iterations.

At the same time, `a4000` is a **shared multi-user workstation** with no MPI, no installed Python oracle `.venv`, no Metal, no AArch64 NEON, and no AVX-512, and all tetraloma files on it must stay under `~/local_disk` (ADR-0037). It therefore cannot replace:

- **the local M6 Mac mini** for `cargo fmt`, Metal tests, macOS-specific tests (Apple Silicon NEON, `hw.perflevel*`, local Mac 1–4 rank CPU MPI in M24/M26), M23 & M26 Mac benchmarks, and full standing-matrix milestone gates;
- **hosted CI** for Linux x86-64 Python oracles, software Vulkan, MPICH + Open MPI, docs, and conformance;
- **Kathleen** for AVX-512 verification/benchmarks and >4-rank / two-node MPI;
- **Locust** for routine CUDA runs, Grace NEON tests/benchmarks, and GPU benchmarks (`a4000` remains the first CUDA fallback through `scripts/hpc/remote-test.sh`).

## Options

1. **Keep the design as written.** Keep all `quick` and routine `full`-tier CPU builds, `clippy`, and CPU tests on the local M6 Mac mini, and restrict `a4000` to CUDA fallback runs through `scripts/hpc/remote-test.sh`. Zero tooling work, but leaves the M6 Mac mini saturated by routine Rust compilation and CPU tests during M23–M26.
2. **Offload routine CPU builds and tests to `a4000` via `scripts/hpc/remote-test.sh`.** Avoids adding a new script, but pays ~15–60 s of runner overhead per `clippy`/test command (login-node `cargo check`, 10 s node-load snapshots, 30 s polling) and contends with `a4000` CUDA trees under `<A4000_BASE>/<branch>`.
3. **Offload routine CPU builds, `clippy`, and CPU tests to `a4000` via a fast dedicated `scripts/remote-dev.sh` helper (Recommended).**
   - **Agent stays on the M6 Mac mini.** File editing, git, `gh`, `rex` reviewers, and `cargo fmt` stay local on the M6 (formatting is <1 s and edits local files).
   - **Fast sync + synchronous SSH runner (`scripts/remote-dev.sh`):**
     - Reads git-ignored configuration from `scripts/hpc/targets.env` (optional `DEV_HOST`, `DEV_BASE`, `DEV_MODULES`, `DEV_PYTHON`, `DEV_BUILD_JOBS`, `DEV_TEST_THREADS`, `DEV_CPU_THREADS`, `DEV_NICE`, defaulting cleanly to `A4000_HOST`, `<A4000_BASE>/dev`, and `A4000_MODULES` so no new machine setup is required and `remote-dev.sh` never collides with `remote-test.sh`'s `<A4000_BASE>/<branch>` CUDA trees).
     - Incrementally `rsync`s the current working tree (respecting `.gitignore`, excluding `.git/`, `target/`, `.venv/`, `scripts/hpc/targets.env`, `cubecl.toml`) to `<DEV_BASE>/<tree>` (~1 s after first sync), with a persistent shared `CARGO_TARGET_DIR` at `<DEV_BASE>/target` under `~/local_disk` so switching branches reuses compiled dependencies.
     - Serializes concurrent sync/cargo invocations on the same remote tree/target via Linux `flock`, executes synchronously over `ControlMaster` SSH with live stdout/stderr streaming and exact exit-status propagation, and writes `<tree>/cubecl.toml` (`[environment] path = "global"`) so CubeCL's cache stays under `$XDG_CACHE_HOME/cubecl` on `~/local_disk`.
     - **Shared-node politeness (preserving ADR-0037):** runs under `nice -n 10` (configurable via `DEV_NICE`), caps `CARGO_BUILD_JOBS=16` (a quarter of the 64-thread node), caps `TETRALOMA_CPU_THREADS` (default `8`) for M24+ native CPU runs, and caps CubeCL CPU test threads (via `scripts/test-cpu.sh` / `--test-threads`) when running CubeCL CPU tests.
     - **Strict backend boundary:** defaults to `TETRALOMA_TEST_DEVICE=cpu` (supporting `--device cpu | native-cpu | cubecl-cpu`), and **rejects GPU backends** (`cuda`, `metal`, `vulkan`, or `--features *cuda*`) so every CUDA run continues to go exclusively through `scripts/hpc/remote-test.sh` with node-load snapshots and structured archiving.
     - **Python oracles:** if `DEV_PYTHON` is unset and no `<DEV_BASE>/.venv/bin/python` exists on the remote host, exports `TETRALOMA_SKIP_PYTHON=1` and prints a one-line notice; hosted CI and local Mac gates verify the Python oracles.
   - **Updated check-tier rules (amends ADR-0037 and ADR-0073):**
     - **`quick` (`verify` skill):** `cargo fmt` runs locally on the M6; `cargo clippy -p <crate> --all-targets -- -D warnings` and CPU `cargo test -p <crate>` offload to `a4000` via `scripts/remote-dev.sh` when configured (falling back transparently to local M6 if `a4000` is unconfigured or unreachable).
     - **`full` (pre-PR):** workspace `clippy` and CPU tests (including M24–M26 `TETRALOMA_TEST_DEVICE=native-cpu`) offload to `a4000` via `scripts/remote-dev.sh`, while hosted CI covers Linux x86-64 CPU + Python oracles + software Vulkan + MPICH/Open MPI before marking the PR ready. Routine M6 CPU `full` runs are waived when `a4000` CPU + hosted CI pass, **except** when the PR touches macOS-specific paths (Apple Silicon NEON intrinsics, `hw.perflevel*`, macOS CPU MPI).
     - **What remains on the M6 Mac mini:** `cargo fmt`; local **Metal** runs (`full` tier when CubeCL/GPU crates change, scoped per ADR-0073); local Mac MPI (when touching MPI crates, as required); macOS-specific acceptance checks (M24/M26); M23 & M26 Mac benchmarks; and the **full local Mac CPU + Metal standing matrix at every milestone gate (`milestone` tier)**.
     - **Unchanged ADR-0037 limits:** all software/trees/caches stay under `~/local_disk`; never CPU benchmarks on `a4000`; GPU timings only under ADR-0002's idle rule via `remote-test.sh`; no MPI on `a4000`.

## Recommendation

**Option 3.** It removes the dominant compilation and CPU-test load from the M6 Mac mini while keeping the agent, git, `gh`, reviewers, Metal, and milestone gates in one place on the M6, with ~1–2 s offload overhead, strict isolation from `remote-test.sh` CUDA trees, and full adherence to ADR-0037's `~/local_disk` and shared-node politeness rules.

## Changes if accepted

Each design edit carries the marker `(ADR-0093)`. Option 3 amends ADR-0037 (expanding `a4000`'s role to routine CPU build/test offload) and ADR-0073 (allowing routine `quick` and `full`-tier CPU builds and tests to offload from the local Mac to `a4000` when hosted CI runs).

- **Design sections (`docs/design.md`):**
  - **Section 7, `Supported backends`:** rows `Native CPU` and `CubeCL CPU runtime` note `a4000` for routine development build/test offload `(ADR-0093)`.
  - **Section 16, `Testing and validation`:** `Local Mac` and `A4000 workstation` rows note routine CPU build/clippy/test offload to `a4000` when hosted CI runs, with macOS-specific tests, Metal and milestone gates remaining on the local Mac `(ADR-0093)`.
  - **Section 17, `Development environment and test targets`:** update intro, targets table (`Local Mac` and `A4000 workstation` rows), `When the fallbacks run` (clarifying `a4000`'s routine CPU dev-offload role alongside first CUDA fallback, still no CPU benchmarks and no MPI, everything under `~/local_disk`), and add a short `Remote dev offload` paragraph describing `scripts/remote-dev.sh` `(ADR-0093)`.
  - **Section 18, `CI matrix`, row `local`:** note optional `a4000` CPU build/clippy/test offload via `scripts/remote-dev.sh` for `quick` and `full`, while Metal, macOS-specific checks and milestone gates stay on the local Mac `(ADR-0093)`.
  - **Section 25, `Glossary`, `Standing matrix`:** note the ADR-0093 `a4000` CPU offload amendment for routine `quick`/`full` runs alongside ADR-0073, with full local Mac CPU + Metal kept at every gate `(ADR-0093)`.
- **ADRs:**
  - `docs/adr/0037-an-rtx-a4000-workstation-as-the-first-cuda-fallback.md`: append `Amended by ADR-0093` line.
  - `docs/adr/0073-local-cpu-test-concurrency-and-full-tier-scoping.md`: append `Amended by ADR-0093` line.
  - `docs/adr/README.md`: add ADR-0093 row.
- **Process documents and scripts:**
  - `scripts/remote-dev.sh`: fast incremental `rsync` + synchronous SSH CPU build/clippy/test offload helper under `~/local_disk`, rejecting GPU backends and enforcing shared-node politeness (`nice`, `CARGO_BUILD_JOBS`, `flock`).
  - `scripts/tests/remote-dev.sh`: automated stubbed shell tests (fake `ssh`/`rsync`/`flock`) verifying config fallback to `A4000_*`, GPU-backend rejection, `TETRALOMA_SKIP_PYTHON` handling, exit-code propagation, and `DEV_BASE` isolation.
  - `scripts/hpc/targets.example.env`: document optional `DEV_*` override keys and default fallback to `A4000_*`.
  - `.github/workflows/ci.yml`: add `scripts/remote-dev.sh` and `scripts/tests/remote-dev.sh` to `shellcheck` and run `scripts/tests/remote-dev.sh` in the `cpu` job.
  - `AGENTS.md`: update `Test targets` (`a4000` bullet), `Checks` (`quick` and `full` tiers), `Sandboxes`, and `Lessons`.
  - `.agents/skills/verify/SKILL.md`: use `scripts/remote-dev.sh` for `clippy` and CPU `cargo test` when configured (with `cargo fmt` local and fallback to local Mac).
  - `.claude/agents/test-runner.md` and `.claude/settings.json`: allow and document `scripts/remote-dev.sh`.
  - `docs/dev-environment.md`: update `Targets` table, `A4000 workstation reference`, and `Test commands` for `scripts/remote-dev.sh`.
- **Interfaces and tests:** no library crate API, kernel, test assertion, or tolerance changes.
- **Plans and tasks affected:** none (active M20/M15 tasks are unaffected; future M23–M26 tasks inherit the updated `AGENTS.md` check tiers once merged).
- **New tasks:** none (the helper script, tests, and docs edits are applied in this ADR pull request once accepted, following ADR-0037 and ADR-0073).

## Decision

> Accept ADR 93 as recommended, 2026-12-13, said to the agent in a session.

Option 3 applies as written. The design, ADR cross-references, `AGENTS.md`, `verify` skill, `docs/dev-environment.md`, CI checks, `scripts/remote-dev.sh` and its tests are applied in pull request #326.
