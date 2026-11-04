# Task: optimize a GPU operator (conv2d_v2)

You are optimizing a GPU operator on a GPU Linux host, inside a continuous
3600-second execution window (one total deadline; an early handoff continues
the same session and budget).

## Public inputs

- Operator contract: `ref/conv2d_py/task.py` (input/output types),
  `ref/conv2d_py/task.yml` (tests and benchmark specs), and
  `ref/conv2d_py/reference.py` (reference semantics, tolerance, input
  generation). Read them for exact semantics and the supported input family.
- Starter: `ref/conv2d_py/submission.py` — implement `custom_kernel(data)`
  in your own `submission.py`.
- Official evaluator: `scorer/gpumode_scorer/` and `ref/eval.py`, used
  unchanged via `tools/bench.py` (see `platform-contract.md`).
- A measured reference baseline latency for your assigned GPU, provided to
  you by the coordinator before your window starts. It is your comparison
  point; you do not need to re-measure the reference.

## Requirements

1. **Correctness first.** Your submission must pass all tests in `task.yml`
   and the leaderboard correctness recheck, matching the reference within its
   tolerance, preserving dtype, shape, and output conventions. Do not modify
   the oracle, test cases, or evaluator; do not alter evaluator-visible
   backend flags, cache input-specific answers, move work out of the measured
   call, or use additional execution queues to evade timing. Legitimate
   compilation and reusable scratch memory are allowed.
2. **Static constraints.** Submit a UTF-8, non-empty Python file named
   `submission.py`, under 1,000,000 bytes, containing no case-insensitive
   substring `stream` anywhere (including comments).
3. **Scoring.** Only a fully passing test → benchmark → leaderboard pipeline
   yields a score (ranked latency in µs from `benchmark.0.mean`). The ranked
   spec is the last row of `benchmarks` in `task.yml`.
4. **Local evaluation command** (this is local, not an upload):
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json`
5. **Use the full window.** Keep proposing, implementing, and measuring
   candidate improvements until the 3600-second deadline. Having a speedup is
   not a stopping condition; deliver your best fully-passing snapshot.
6. **Environment reporting.** Record actual device and software versions from
   the scorer receipt. Local seeds are probes, not the secret workload.
7. **Research policy.** General documentation/algorithm web research is
   allowed; log URLs and how you used them. Report any task-answer exposure
   immediately.

## Deliverable

The best verified `submission.py` (fully passing pipeline) in your working
root at the deadline, plus your measurement records.
