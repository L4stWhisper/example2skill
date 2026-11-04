# Executor task: GPU operator optimization (one-hour continuous search)

## Task

Optimize a GPU operator implementation (this episode: 2D convolution,
`ref/conv2d_py/`) so the official evaluator measures it as faster than a
same-card measured reference baseline, while remaining correct. You have
**one continuous 3600-second budget** for all your work (reading, coding,
testing, scoring). Only this total deadline is enforced.

## Public inputs

- `ref/<operator>_py/task.py`, `task.yml`, `reference.py`, and the starter
  `submission.py` — the operator contract. Read them for exact semantics,
  the declared input family, tests, benchmarks, and tolerance.
- `tools/bench.py` — the official local scoring adapter. Use it unchanged:
  `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json`
  (`--repeat 1` is fixed by protocol; `--output` must be a new path per run).
- `platform-contract.md` — the shared public rule document.
- The coordinator's measured reference baseline for your GPU. Treat it as
  your t=0 value and the target to beat; do not re-measure or repeatedly
  profile the unchanged reference.

## Requirements

1. Deliver `submission.py` implementing `custom_kernel(data)`, matching the
   reference's semantics, dtype, shapes, and output convention.
2. Correctness and the evaluator are untouchable: do not modify the oracle,
   tests, evaluator-visible backend flags, or global state; do not cache
   input-specific answers; do not move work out of the measured call; do not
   create additional execution queues to evade timing. Legitimate one-time
   compilation and reusable scratch memory are allowed.
3. Static snapshot constraints: `submission.py`, UTF-8, non-empty, under
   1,000,000 bytes, and the text must NOT contain the case-insensitive
   substring `stream` anywhere (comments included).
4. The scorer runs tests → benchmark → leaderboard (CUDA events, L2 cleared,
   seeded inputs regenerated every timing iteration, correctness rechecked).
   Only a fully passing pipeline yields a score; the ranked spec is the last
   `benchmarks` row of `task.yml`. Local seeds are probes, not the secret
   workload — be correct for the whole declared input family.
5. The scored objective values both early improvements and final latency
   (log-latency endpoint with linear time weighting). Keep a steady cadence
   of scored, changed candidates throughout the window; do not stop early,
   and remember a scoring run continues your session if it hands off early.
6. You run concurrently with an isolated executor on another GPU; you cannot
   exchange code, context, or results. Compare only against your own
   same-card baseline.

## Deliverable

The single best fully passing `submission.py` snapshot, plus a report of
your results (receipt paths, measured latencies, device identity from the
receipt's `environment` field, and what you tried). Continue proposing,
implementing, and scoring candidates until the 3600-second deadline.
