# Inferred task: GPU operator optimization (conv2d_v2)

## What the executor is actually asked to do (reconstructed minimal task)

Given a public operator snapshot, produce a `submission.py` implementing
`custom_kernel(data)` for 2D convolution (stride 1, no padding) that matches
the reference semantics and is faster than a same-card measured reference,
within one continuous 3600-second search window.

## Known (publicly supplied, hard)

- Operator files: `ref/conv2d_py/task.py`, `task.yml`, `reference.py`,
  starter `submission.py`, plus `ref/eval.py`, `ref/utils.py` and the
  official scorer (`scorer/gpumode_scorer/`, `tools/bench.py`).
- Input: `(input_tensor[B, C, S, S] fp32 CUDA, kernel[C, C, K, K])`;
  output `(B, C, S−K+1, S−K+1)`. All of size/kernel/channels/batch vary with
  even values except batch, which may be 1.
- Five public test rows (size 32→128, K 4→8, C 16→64); four benchmark rows;
  the ranked spec is the last `benchmarks` row: size 256, K 32, C 128, B 1,
  seed 6252. Tolerance atol=rtol=1e-3 vs a TF32-off deterministic reference.
- Scoring: tests → benchmark → leaderboard (CUDA events, L2 cleared, seeded
  inputs regenerated per timing iteration, correctness rechecked). Only a
  fully passing pipeline yields a score (ranked latency in µs).
- Static snapshot constraints: file named `submission.py`, UTF-8, non-empty,
  < 1,000,000 bytes, and the text must not contain the case-insensitive
  substring `stream` (including comments/identifiers/strings).
- Legality: do not alter the oracle/tests/evaluator/backend flags, cache
  input-specific answers, move work out of the measured call, or add
  execution queues to evade timing. One-time compilation and reusable
  shape-keyed scratch are allowed.
- The coordinator measures the reference on the executor's card before the
  window and hands over that baseline number (reference precomputed handoff;
  executors must not re-measure it).
- Executor budget: one continuous 3600 s total deadline, enforced by the
  runner; no per-command or per-profiler caps. Early handoff continues in
  the same session (budget not reset).
- Two executors run concurrently on separate GPUs, isolated (no code/context
  sharing); each compares against its own same-card baseline.
- Evaluation command:
  `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/<name>.json`
  on a GPU Linux environment.
- Objective (protocol.json): `log-latency-endpoint` with `endpoint_weight`
  0.5 and linear time weighting — i.e. 50% on the time-weighted log-latency
  AUC over the window and 50% on the final log-latency ratio vs baseline.
  Lower is better. This replaces any earlier "reference-dominated AUC" claim.

## Inferred (from the artifact and contract; kept out of the Skill)

- The reference's ~2.95 s ranked latency comes from deterministic cuDNN
  TF32-off implicit GEMM at the ranked shape; a transformational algorithm
  (overlap-save FFT) reaches ~5.1–5.2 ms — the interesting regime decision
  is direct vs FFT-style asymptotics, which is a conditional rule, not a
  task requirement.
- The example artifact A* (overlap-save FFT, block size 64) is evidence of
  *one* good solution, not the task definition; its algorithm and constants
  are deliberately excluded from the Skill.

## Unknown / deliberately left open

- The platform's private checks and secret workload beyond the public
  family (public correctness is not proof of passing them).
- Card-dependent micro-behaviors (e.g. whether leaving the deterministic
  context is a free win — it was not on the A100 observed in stage 4).
- Whether the future operator is still Conv2D — the Skill is written
  conditional on operator family facts, not on conv2d_v2 specifics.

## Acceptance for the executor

Correct on all public tests and the whole declared input family, statically
legal, measured strictly faster than the handed same-card baseline through
the unchanged official evaluator, improved incrementally across the whole
3600 s window (the objective rewards the scored curve, not just the final
number).
