---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

**The clock is the plan.** Start a timer the moment your window opens and check it before every decision. Wall-clock time is the single resource that cannot be recovered — budget it explicitly, in milestones, rather than spending it wherever curiosity points. Every 100 s of unmeasured improvement is 100 s that counts against the time-weighted objective at full weight.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Time-budgeted session plan (check the clock at every step)

Measured evidence from prior independent runs of this task family, in every round so far: the dominant objective loss is **(a) wall-clock time before the first scored keeper, and (b) long stretches with zero official submissions while you develop "the next big thing" internally**. A session that scored its first passing candidate at ~12 min reached a normalized AUC of 0.18–0.21 while a session that first scored at ~19.5 min ended at 0.37 — and one prior session that first scored at ~28 min ended at 0.51 despite finding the *faster final kernel*. The late-start sessions lost 1000–1600 s of full-reference-weight dead time, worth far more than a better endpoint recovered. Just as damaging: both latest sessions had multi-thousand-second internal-development gaps (736 s → 2733 s in one, 1649 s → deadline in the other) during which the official scorer saw nothing — one of them stalled at a 36x-worse endpoint because the entire second half of its window produced no submission. Apply this schedule. It is guidance for allocating time, not per-command limits — the only enforced cap is the 3600 s total.

| Elapsed | Milestone | If you are behind |
|---|---|---|
| 0–8 min | Read contract files (reference, starter, `task.yml`, scorer usage). Build the cost model on paper: shapes, FLOPs, bytes, arithmetic intensity of the ranked spec. NO exploratory profiling of the reference — its measured baseline is handed to you. | Cap reading at 8 min hard; the specs are small public YAML/Python files, not a codebase to memorize. |
| **≤15 min** | **Candidate #1 officially scored and passing.** A minutes-to-write library-level variant of the starter (different backend call, equivalent formulation, layout change, or a within-tolerance precision knob). | If candidate #1 is still uncompilable at 12 min, submit the highest-value candidate you can make pass *right now* — even a trivial one — then continue. Your first keeper's value is dominated by *being scored early*, not by being fast. |
| 15–45 min | 2–4 more candidates from different families (see the playbook ladder). One official score per candidate, no idle gaps between them. | Batch small tweaks instead of one-at-a-time attribution. |
| 45 min–~60 min | Mid-session checkpoint: you must hold a **scored best well below the baseline**. If not, re-plan — you are likely stuck in one failing family; switch. | — |
| 60 min–deadline | Keep proposing, scoring and recording candidates. Once the best is mature, shift effort toward micro-optimization of it (tiling, layout, block structure, vectorization, precision where the tolerance allows) and toward *re-visiting* earlier-discarded families with what you've since learned. | — |
| last ~5 min | Stop new work; final confirmation run of the best candidate and cleanup. | — |

Operating rules that keep the schedule honest:

- **The 15-minute rule.** Have at least one officially scored passing candidate by 15 minutes after session start. If at 12 minutes you have nothing submission-ready, write the simplest correct candidate you can (a backend/layout/precision variant of the starter), submit it, and only then return to the ambitious approach.
- **Pick candidate #1 as "minutes to write, low failure risk" — not as your best idea.** A mature-library reformulation is a keeper's job, not a showcase. The big algorithmic bet is candidate #2 or #3, *after* a keeper is on the board.
- **Timebox reading and planning to minutes, not hours.** The whole public contract is a handful of small files. Prior runs lost 20+ minutes to re-reading files and "understanding the environment" before writing any code.
- **Score one candidate at a time, officially, and never wait idle.** Each official bench run takes well under a minute of wall clock in this harness. The moment a candidate passes locally, submit it officially.
- **Dead air is a bug.** If you notice you have gone >15 minutes without submitting anything to the official scorer, stop and submit the best current code now, then resume improving. **Long internal-development gaps are the single most repeated failure mode across every measured round**: sessions disappear into building/perfecting one ambitious candidate for 30+ minutes with zero scored attempts, then either run out of window or deliver a 36x-worse endpoint. The fix is mechanical: while the ambitious candidate is still half-written, submit *checkpoint* versions of it (or of the current best with one safe tweak) at regular intervals. An officially scored checkpoint that is only 2x better than baseline is strictly better than a perfect candidate that never gets scored.
- **Don't stop while there is time.** "Found a speedup", "feel stuck" and "no headroom left" are all reasons to keep going, not to stop. If out of ideas, micro-optimize the current best or revisit a discarded family.

## Loop to run (repeat until the deadline)

1. **Estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline, per the schedule above.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **First keeper, then depth.** Candidate #1 is a correct, minutes-to-write library-level reformulation. After it is scored, go for the **algorithmic complexity break**: pick candidates by the cost model's biggest gap-to-roofline, not by ease of incremental tweaking. On compute-heavy specs the largest observed wins came from changing the algorithm class (e.g. direct conv → FFT), not from tuning constants; two-digit factors are available when the reference is far from the roofline.
- **Numerical tolerance is a resource — decide it by measurement, not by default.** The tolerance (rtol/atol 1e-3 vs an fp32 reference) can admit big wins (TF32-class shortcuts; FFT reformulations), but error scales with the reduction length, so **run a numeric probe at the ranked shape before committing to any transform/accumulate dtype**. Observed on this task family: at a per-output reduction of ~10^5 terms, bf16/fp16 paths landed far outside 1e-3 and fp32 im2col+GEMM was marginal, but *both* wrong extremes were observed: naive "fp32 is always safe" fails on long reductions, AND "long reductions need float64" is also false — one session measured fp32 FFT error at ~0.68 of the tolerance budget (0 violating elements) while float64 was 1.4–1.7x slower, and rode fp32 to a 36x better endpoint; another session defaulted to float64 and stalled. The rule is: **probe fp32 at the ranked shape first; use float64 only when the probe actually fails**; if neither precision works, block the computation (blocked float64 stays well inside tolerance) — trading memory for exactness, not accuracy for speed.
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Compile time is your time.** JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. A failed attempt is cheap (~20–60 s official wall time); a wrong-but-passing attempt discovered late is expensive. Don't over-avoid failing — an attempt that fails fast still teaches you the mechanism.
- **Measure in isolation.** If your own GPU probes/experiments run while an official score is taken, the score can be inflated several-fold (one session measured 20 ms on a contaminated run and 8.95 ms for the identical file on a quiet GPU). Finish or pause your own probes before every official bench run, and re-run suspicious scores before believing them.

## What NOT to do

- Don't spend the opening quarter of the window on analysis, planning, environment inspection, or perfecting your first candidate. Prior sessions lost 27–28 minutes this way; even partial speedups scored early beat perfect ones scored late under the time-weighted objective.
- **Don't disappear into long internal development.** No stretch of >15 minutes without an official submission is acceptable while the clock runs — submit checkpoint candidates instead. The best final kernel is worthless to the endpoint if it is still unscored at the deadline.
- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline.
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.
- Don't pick transform/accumulate precision by rule of thumb on long-reduction shapes — probe it at the ranked shape (fp32 first, float64 as fallback, blocking if both fail).

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.
