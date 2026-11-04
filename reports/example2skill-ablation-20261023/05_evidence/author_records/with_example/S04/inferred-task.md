# Inferred task: GPU operator optimization (Conv2D family), one-hour continuous search

Reconstructed from the public task contract (`platform-contract.md`,
`ref/conv2d_py/`, `tools/bench.py`) and the artifact `artifact/submission.py`.
This is the author's analysis record; the executor receives only
`executor-task.md`.

## Minimal sufficient task input (what the user plausibly provided)

Optimize a GPU operator implementation so that a fixed, public evaluator
measures it as faster than a same-card measured reference, while remaining
correct, within one continuous 3600-second search window.

Known (from public files):

- Operator: 2D convolution, stride 1, no padding; input `(B, C, S, S)` fp32,
  kernel `(C, C, K, K)` fp32, output `(B, C, S−K+1, S−K+1)`. All of S, K, C
  are even except B, which may be 1 (declared input family, `task.yml`
  description).
- Entry point: `custom_kernel(data)` in `submission.py`; `data` is the
  `(input_tensor, kernel)` tuple.
- Evaluator: unchanged official scorer (tests → benchmark → leaderboard,
  CUDA events, L2 cleared, seeded inputs regenerated per timing iteration,
  correctness rechecked). Ranked spec = last `benchmarks` row of `task.yml`.
- Static snapshot rules: `submission.py`, UTF-8, non-empty, <1,000,000 bytes,
  no case-insensitive substring `stream` anywhere.
- Timing legality: no oracle/test modification, no evaluator-visible backend
  flag changes, no input-value-keyed caching, no work moved out of the
  measured call, no extra execution queues to evade timing; one-time
  compilation and shape-keyed scratch memory allowed.
- Reference baseline on the executor's own card is measured by the coordinator
  before the window and handed over; the executor must not re-measure or
  repeatedly profile the unchanged reference.
- Only the executor's total 3600 s deadline is enforced (budget-only command
  policy); no per-command or per-profiler caps.
- Objective (protocol, not the old Skills' claims): log-latency endpoint with
  endpoint weight 0.5 and linear time weighting over the scored curve —
  both early scored improvements and final latency matter.
- Two executors run concurrently on separate GPUs, isolated; each compares
  against its own same-card baseline. Early handoff continues the same
  session within the same budget.

Inferred (high confidence, from artifact + contract):

- The reference runs `F.conv2d` under a deterministic/TF32-off context
  (`ref/utils.py` DeterministicContext), making it extremely slow on large
  kernels; any semantically equivalent, tolerance-passing algorithm is
  acceptable.
- Tolerance is rtol/atol ~1e-3 against the fp32 deterministic oracle; the
  whole declared shape family (not just the ranked row) must pass tests.

Unknown / open:

- Secret leaderboard seeds (local seeds are probes only).
- Private platform checks beyond the public evaluator.

## Acceptance

A single best fully passing `submission.py` snapshot, scored by the official
pipeline; the scored AUC + endpoint objective against the same-card reference
baseline. Public correctness is necessary, not sufficient.

## Capability scope

The task family is "GPU operator optimization" generally; Conv2D is the
training instance. The Skill keeps operator-specific facts conditional
(regime checks, guard-and-fallback) rather than hard-coded.

## Separation of concerns (answer vs. decisions)

The artifact's *decisions* — regime check (FFT vs direct), overlap-save
mechanism, numerics-headroom probe, guard-and-fallback, shape-keyed scratch
only, layout-by-measurement — are transferable and go into the Skill as
conditional rules. The artifact's *implementation* (specific T=64 block
scheme, stitching code) stays out of the Skill; the worked mechanism
reference (`conv2d-fft-example.md`) explains the shared mechanism, not the
answer. No full example code or answer tables are included in the Skill.
