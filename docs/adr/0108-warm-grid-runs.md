# ADR-0108: Warm runs in the CPU grid and older comparison records

Status: Accepted
Date: 2026-12-31
Decision issue: #465
Raised by: #459 (pull request #464)

## Context

#459 measured the native CPU backend again after M26. Section 8, "Benchmarks", did not fit in two places.

**1. The order of the grid decided some of its times.** Section 8 times the vector candidates of the Cpu class "in five rounds, each one batched run of every configuration of the entry in a seeded shuffled order". An entry mixes sizes of 10^6 and 10^7 items. Since ADR-0107 the native backend reuses freed memory, so a run at 10^6 straight after one at 10^7 can get fresh memory, which the system maps page by page while the kernel runs. A run repeats its call until it has lasted 20 ms, so a kernel that takes longer than that is timed with a single call, and the whole time is affected.

The grid from `8b43191`, runs of GeomFactors at 10^6 items, time relative to the fastest run of the same configuration in the same process:

| Platform, type | After a run at 10^6, median (share above 1.5) | After a run at 10^7, median (share above 1.5) |
| --- | --- | --- |
| Mac (M3 Max), f32 | 1.00 (0%) | 1.73 (86%) |
| Mac (M3 Max), f64 | 1.01 (0%) | 2.26 (86%) |
| Locust, f32 | 1.03 (2%) | 1.68 (78%) |
| Locust, f64 | 1.01 (0%) | 2.05 (89%) |
| Kathleen, f32 | 1.00 (0%) | 2.29 (53%) |
| Kathleen, f64 | 1.00 (0%) | 3.02 (71%) |

The seed of the shuffle therefore decided which of two times a median showed. The medians of two processes differed by up to 3.48, where the decision rule works with a bound of 1.25. M26's records have the same defect (up to 3.40).

With one untimed call of the configuration before each timed run (commit `f3115e3`), 1 of the 1,620 runs of GeomFactors at 10^6 was above 1.5, and the two processes differ by at most 1.81 over all kinds. The entry of GeomFactors in f64 changed from vector size 4, 16 KiB blocks and all threads to vector size 8, 4 KiB blocks and performance cores. The grid took 46 min instead of 33 on the Mac, 22 instead of 20 on Locust, and about 76 on Kathleen.

**2. The comparison cannot come from the same commit.** Section 8 says that M26 measures CubeCL CPU "on the same platforms, sizes and commit". M26 then removed that runtime (ADR-0096). Every later measurement of the native backend is newer than the records it is compared with.

For #459 the maintainer decided both points in the session on 2026-12-31: to add the untimed call and measure again, and to accept the native records from one commit next to the CubeCL CPU records from exactly `04ad3f3`.

## Options

1. **Keep the design as written.** The next measurement may follow the text and lose the untimed call, and its reader finds a comparison across two commits that the design excludes.
2. **Describe both (recommended).** One untimed call before each timed run costs up to one more call per run, which matters only for kernels that take longer than 20 ms.
3. **Shuffle each size on its own.** No extra calls, but the first runs of each size stay affected, and the grid no longer spreads slow changes of the machine over both sizes.
4. **Free the kept memory before each run.** Every run then takes fresh memory. This is reproducible too, but it times the mapping of pages, which a program that calls a kernel repeatedly does not pay.

## Recommendation

Option 2.

1. On the Cpu class, each batched run of the vector grid follows one untimed call of the same configuration. The number of rounds, the shuffled order, the two processes and the decision rules do not change.
2. The degree and function sweeps do not change. They time one size at a time.
3. The CubeCL CPU records of M26 stay at `04ad3f3` as the baseline of every later comparison. All native records of one measurement still come from one clean commit.

## Changes if accepted

Each edit of the design carries `(ADR-0108)`.

- **Design sections:** 8, "Benchmarks": **Native CPU backend**, *Vectors* (the untimed call) and *Comparison* (the baseline); **What it reports** (the untimed call).
- **Markers of ADR-0106** that the gate of M26 found missing (finding G6, `docs/reviews/M26.md`; the maintainer decided there to add them with the next ADR): section 7, `Device limits` (**Units per cube**, **Plane size**) and `Device primitives` (no plane operations); section 17, **Remote dev offload**; section 29, **Strategies** (the cooperative strategy) and **Determinism**. No other word changes there.
- **Roadmap:** none.
- **Earlier ADRs:** amends ADR-0065 (item 1, timing) for the native CPU backend, and ADR-0106 (item 5, comparison).
- **Interfaces and tests:** none beyond #464, which has the untimed call (`protocol::warm_timed_run`) and the check of the two commits (`m26_cpu_record`).
- **Plans and tasks affected:** #459; it does not wait for this ADR.
- **New tasks:** none.

## Decision

> When drafted accept the ADR as recommended and admin merge it, 2026-12-31, said to the agent in a session.

Option 2 applies as recommended.
