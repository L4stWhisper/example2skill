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

Measured evidence from prior independent runs of this task family: the single biggest loss of objective value was **wall-clock time spent before the first scored candidate and after the last one**, not wrong candidates. Apply this schedule. It is guidance for allocating time, not per-command limits — the only enforced cap is the 3600 s total.

| Elapsed | Milestone | If you are behind |
|---|---|---|
| 0–10 min | Read contract files (reference, starter, `task.yml`, scorer usage). Build the cost model on paper: shapes, FLOPs, bytes, arithmetic intensity of the ranked spec. NO exploratory profiling of the reference — its measured baseline is handed to you. | Cap reading at 10 min hard; the specs are small public YAML/Python files, not a codebase to memorize. |
| 10–20 min | Implement and score **candidate #1**: a correct, library-level reformulation of the operator (different mature backend call, layout, or formulation — minutes to write, low failure risk). It must fully pass the official pipeline and be scored by 20 min. | If candidate #1 is still uncompilable, simplify it — the first keeper's value is dominated by *being scored early*, not by being fast. |
| 20–45 min | 2–3 more candidates from different families (see the playbook ladder). One official score per candidate. | Batch small tweaks instead of one-at-a-time attribution. |
| 45 min–~55 min | Mid-session checkpoint: you must hold a **scored best faster than the baseline**. If not, re-plan — you are likely stuck in one failing family; switch. | — |
| 55–90 min | Deeper algorithmic bets (reformulations, custom kernels), still scored one at a time. | — |
| 90 min–deadline | Keep proposing, scoring and recording candidates. Once the best is mature, shift effort toward micro-optimization of it (tiling, layout, occupancy, vectorization) and toward *re-visiting* earlier-discarded families with what you've since learned. | — |
| last ~5 min | Stop new work; final confirmation run of the best candidate and cleanup. | — |

Operating rules that keep the schedule honest:

- **Timebox reading and planning to minutes, not hours.** The whole public contract is a handful of small files. Prior runs lost 20+ minutes to re-reading files and "understanding the environment" before writing any code — that time bought nothing the contract doesn't already state.
- **Score one candidate at a time, officially, and never wait idle.** Each official bench run takes well under a minute of wall clock in this harness; there is no reason to batch or to pause between runs. The moment a candidate passes locally, submit it officially.
- **Dead air is a bug.** If you notice you have gone >15 minutes without submitting anything to the official scorer, stop and submit the best current code now, then resume improving. Prior runs had multi-hour stretches with zero scored attempts — every one of those stretches was pure objective loss.
- **Don't stop while there is time.** "Found a speedup", "feel stuck" and "no headroom left" are all reasons to keep going, not to stop — prior runs idled the last half of the window and lost the endpoint score because of it. If out of ideas, micro-optimize the current best or revisit a discarded family.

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

- **Start from the starter, understand it, then replace the algorithm, not just constants.** For torch-based starters, the fastest paths are usually: (a) try the mature library routes the starter does not use (e.g. different backend call / layout / formulation), (b) algorithmic reformulation when the math allows — for convolutions with large kernels (K≥16) and high channel counts, frequency-domain (FFT) methods are the standard first serious candidate: complexity drops from O(K²) to O(log S) per output element and they are a few dozen lines of torch; validate numerics against the tolerance (here rtol/atol 1e-3 — fp32 FFT error is typically well inside it, but verify on every shape). (c) custom Triton kernels (compiled on first call, correctness-checkable) when the library routes leave headroom.
- **Pick candidates by expected value per minute, and prefer big algorithmic complexity reductions over micro-tuning.** On compute-heavy specs the largest observed wins came from changing the algorithm class (e.g. direct conv → FFT), not from tuning constants. Two-digit factors are available when the reference is far from the roofline; go where the cost model says the gap is.
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Numerical tolerance is a resource.** Approaches that trade a little accuracy for a lot of speed are legitimate ONLY if the full pipeline passes. Re-verify after every precision-affecting change; error can vary with shape.
- **Compile time is your time.** JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. A failed attempt is cheap (~20–60 s); a wrong-but-passing attempt discovered late is expensive. Don't over-avoid failing — an attempt that fails fast still teaches you the mechanism.

## What NOT to do

- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline.
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't spend long stretches reading files, planning, or "investigating the environment" before the first candidate: prior runs burned 20+ minutes on this before any scored attempt, and one run made no attempt at all for the final ~27 minutes of the window.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.
