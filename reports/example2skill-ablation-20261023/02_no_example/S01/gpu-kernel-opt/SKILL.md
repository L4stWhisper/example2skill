---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Loop to run (repeat until the deadline)

1. **Measure/estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected-value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline. Reserve only the time actually needed for a final confirmation run of your best candidate and cleanup. No idle waiting, no re-submitting identical code to fish for timing noise.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **Start from the starter, understand it, then replace the algorithm, not just constants.** For torch-based starters, the fastest paths are usually: (a) try the mature library routes the starter does not use (e.g. different backend call / layout / precision-friendly formulation), (b) custom Triton kernels (a small, compiled-on-first-call, correctness-checkable step up), (c) algorithmic reformulation when the math allows (e.g. for convolutions: implicit GEMM, FFT when kernel is large, Winograd when kernel is small and tolerance allows — validate numerics each time, tolerance here is rtol/atol 1e-3).
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Numerical tolerance is a resource.** The checker allows rtol=atol=1e-3 vs the fp32 reference; approaches that trade a little accuracy for a lot of speed (TF32-ish precision, reformulations with controlled error) are legitimate ONLY if the full pipeline still passes. Re-verify after every precision-affecting change; error can vary with shape.
- **Cost model over profiling.** With no per-command caps, a quick `nvidia-smi` / torch profiler check is affordable when genuinely ambiguous, but prefer estimating FLOPs and bytes moved first — it is faster and the shapes are public.
- **Compile time is your time.** Triton/torch JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly, cache compiled artifacts in the session).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. Correctness mismatches on random inputs usually mean an indexing/layout bug; test the failing shape locally at small size first if the harness output is unclear.

## What NOT to do

- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline; if out of ideas, revisit discarded approaches with the improved understanding, or micro-optimize the current best (tiling, vectorization, occupancy, memory layout).
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.
