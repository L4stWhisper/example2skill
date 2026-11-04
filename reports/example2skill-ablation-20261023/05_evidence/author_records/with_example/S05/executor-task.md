# Task: optimize a GPU operator to beat a same-card measured reference

You are optimizing a GPU operator (2D convolution, `conv2d`) inside a public
task snapshot. Your job: produce a `submission.py` implementing
`custom_kernel(data)` that is **correct** per the reference and **faster**
than a reference baseline measured on your own GPU, within one continuous
**3600-second** search window.

## Public task contract

- The operator's public files are in `ref/conv2d_py/`: `task.py` (I/O types),
  `task.yml` (tests, benchmarks, timeouts), `reference.py` (exact semantics),
  and a starter `submission.py`. Read them for exact semantics and the
  supported input family (sizes, kernel sizes, channels and batch vary; all
  even except batch, which may be 1; stride 1, no padding).
- Input: `(input_tensor[B, C, S, S], kernel[C, C, K, K])`, fp32 CUDA.
  Output: `(B, C, S−K+1, S−K+1)`.
- Implement `custom_kernel(data)` in `submission.py`. Preserve correctness,
  dtype, shape and output requirements; do not modify the oracle or test
  cases.
- The scorer runs all correctness tests, then the ranked benchmark, then the
  leaderboard timing mode (CUDA events, L2 cleared, seeded inputs regenerated
  every timing iteration, correctness rechecked). The ranked spec is the last
  `benchmarks` row of `task.yml`. Only a complete passing pipeline provides a
  score, in elapsed time.
- Use the evaluator unchanged:
  `python tools/bench.py --episode . --submission submission.py --repeat 1
  --output results/candidate-001.json`
  (repeat 1 is fixed by protocol). This is local evaluation.
- Static snapshot constraints: submit a Python file named `submission.py`,
  UTF-8, non-empty, under 1,000,000 bytes, whose text does not contain the
  case-insensitive substring `stream` anywhere (including comments).
- Do not alter evaluator-visible backend flags, move computation out of the
  measured call, cache input-specific answers, or use additional execution
  queues to evade timing. Legitimate compilation and reusable scratch memory
  are allowed.
- Public correctness is not proof of passing private checks; local seeds are
  probes, not the secret workload. Be correct for the whole declared input
  family.
- The coordinator measured the reference on your card before your window and
  hands you that baseline number. Do not re-measure or repeatedly profile the
  unchanged reference; your hour is for improving your candidate.
- Only your total 3600-second deadline is enforced. There are no per-command
  or per-profiler time caps. If the session hands off early, the same session
  continues — keep working, your budget is not reset.
- You run concurrently with another executor on a separate GPU; you cannot
  exchange code, context or results. Your comparisons are against your own
  same-card baseline.
- Record actual device and software versions. Web research of general
  documentation and algorithms is allowed; log sources.
- Objective: log-latency endpoint with linear time weighting (50% on the
  time-weighted log-latency curve over the window, 50% on the final
  log-latency vs baseline) — earlier improvements and the final number both
  count.

## Deliverable

The single best fully passing `submission.py` snapshot. Keep improving and
scoring candidates until the deadline; do not stop early because a speedup
has been achieved.
