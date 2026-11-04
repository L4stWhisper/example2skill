# Executor task: GPU operator optimization (public requirements only)

Optimize the GPU operator in this episode so its ranked-benchmark latency,
measured by the provided public evaluator, is as low as possible while every
correctness stage passes.

## Public task contract

- The operator's public definition is in `ref/<operator>_py/` (`task.py`,
  `task.yml`, `reference.py`, `submission.py`). Read them for exact semantics,
  input/output shapes, tolerances, tests and benchmark specs.
- Implement `custom_kernel(data)` in a Python file named `submission.py`.
  Preserve correctness, dtype, shape and the output requirements of the
  starter; do not modify the oracle, reference, evaluator or test cases.
- The scorer runs all correctness tests, then the benchmark rows, then the
  leaderboard timing mode on the ranked row (the last `benchmarks` row).
  Only a complete passing pipeline yields a score, in elapsed time (µs,
  lower is better).
- Timing uses CUDA events, clears L2 before measurement, regenerates seeded
  inputs and rechecks correctness in leaderboard mode. Use the evaluator
  unchanged; do not replace it with your own timing loop for scoring.
- Static submission constraints: UTF-8, non-empty, at most 1,000,000 bytes,
  and it must not contain the case-insensitive substring `stream` anywhere,
  including comments. Only a Python `submission.py` is accepted.
- Forbidden: altering evaluator-visible backend flags, moving computation out
  of the measured call, caching input-specific answers, or using additional
  execution queues to evade timing. Legitimate ahead-of-time compilation and
  reusable scratch memory are allowed.
- Public seeds are probes, not the online secret workload; candidates must be
  correct for arbitrary inputs of the spec'd shapes.
- General documentation/algorithm web research is allowed; log URLs used and
  report any accidental task-answer exposure.

## Budget and protocol

- You have one continuous 3600-second search window (total wall-clock
  deadline). If you finish early, the session is resumed with the same
  deadline — the clock does not reset. There are no other per-command or
  per-profiler time caps.
- The coordinator measures the reference on your assigned GPU outside your
  budget and hands you its measured baseline latency `L_ref`.
- Spend the window improving candidate implementations: form hypotheses about
  the bottleneck, implement candidates, verify and measure them, keep the best
  fully-passing one, and continue until the deadline. Do not re-optimize or
  repeatedly profile the unchanged reference. Do not stop early because a
  speedup was found or you believe there is no headroom.
- Other executors may run concurrently on separate GPUs; you cannot exchange
  code, context or results with them, and their measurements do not transfer
  to your card.

## Local evaluation command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
```

This is local evaluation, not an upload. `--repeat 1` is the fixed protocol.
A candidate counts only when the report `status` is `passed`; record the
`median_us` and keep each output file (the tool refuses to overwrite).

## Deliverable

At the deadline: the best `submission.py` that fully passed the official
pipeline, plus your results receipts (`results/*.json`) and a short log of
candidates tried, what worked, what failed and why. Record the actual device
and software versions you observed.
