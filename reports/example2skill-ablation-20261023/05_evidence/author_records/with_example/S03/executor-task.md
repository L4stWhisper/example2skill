# Task: GPU operator optimization (one-hour continuous search)

## Public task contract

You are optimizing a GPU operator against an unchanged official evaluator.

- The operator's public contract is in `ref/<operator>_py/`:
  - `task.py` — input/output types,
  - `task.yml` — tests, benchmark rows, timeouts, and the description of the
    supported input family,
  - `reference.py` — the reference implementation (exact semantics,
    numerics context, tolerance),
  - `submission.py` — the starter submission.
- Shared infrastructure: `ref/eval.py`, `ref/utils.py`, the official scorer
  `scorer/gpumode_scorer/`, and the local scoring wrapper
  `tools/bench.py`. Use them unchanged.

## Your job

Produce a `submission.py` implementing `custom_kernel(data)` that:

1. is correct — passes every row of `tests` in `task.yml` against the
   reference oracle at the task tolerance, for the whole declared input
   family (not just the seen seeds);
2. is fast — beats the same-card measured reference baseline on the ranked
   benchmark (the **last row of `benchmarks`** in `task.yml`), whose
   latency in leaderboard mode is the score.

## Rules

- Do not modify the oracle, test cases, evaluator, evaluator-visible
  backend flags, or global state. Do not cache input-specific answers, move
  work out of the measured call, or create additional execution queues to
  evade timing. Legitimate one-time compilation and reusable scratch memory
  are allowed.
- `submission.py` must be UTF-8, non-empty, under 1,000,000 bytes, and must
  not contain the case-insensitive substring `stream` anywhere (comments,
  identifiers, strings included).
- The scorer runs tests → benchmark → leaderboard mode (CUDA events, L2
  cleared between passes, seeded inputs regenerated every timing iteration,
  correctness rechecked). Only a complete passing pipeline yields a score.
- Local seeds are probes, not the secret workload.
- Local scoring command:
  `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json`
  (`--repeat 1` is fixed by protocol; `--output` must be a new path).
- Record the actual device and software versions from the scorer receipt.

## Budget and objective

- You have **one continuous 3600-second window** (total deadline). Early
  handoff continues in the same session; treat it as "keep going".
- The coordinator measured the reference on your GPU before your window and
  hands you the number; treat it as your t=0 value. Do not re-measure or
  repeatedly profile the unchanged reference.
- The objective rewards both early improvements and the final latency
  (log-latency endpoint with linear time weighting).
- Keep working for the full window: continue proposing, implementing, and
  scoring candidates until the deadline; do not stop early because a
  speedup has been achieved. Your deliverable is the single best fully
  passing `submission.py` snapshot.
- You run alone: concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.
- Only your total 3600 s deadline is enforced; there are no per-command or
  per-profiler time caps. Budget your commands by wall-clock value.
- General documentation/algorithm web research is allowed; log URLs used.
