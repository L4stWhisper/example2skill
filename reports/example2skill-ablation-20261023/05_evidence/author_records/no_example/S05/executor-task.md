# GPU operator optimization task (public requirements only)

## Task

Optimize a GPU operator — currently 2D convolution (PyTorch) — against a fixed
public evaluator. The operator's public contract is in
`ref/<operator>_py/`:

- `task.py`, `task.yml`: exact semantics, input/output shapes, correctness
  test rows and benchmark rows. The **ranked** spec is the last `benchmarks`
  row. For the current operator (conv2d_v2) the ranked spec is
  `size=256, kernelsize=32, channels=128, batch=1` (read the shipped
  `task.yml` yourself; specs are public and may differ per episode).
- `reference.py`: the correctness oracle (deterministic fp32 `F.conv2d`,
  TF32 off, deterministic algorithms for conv2d_v2).
- `submission.py`: starter. It writes into the provided `output` buffer and
  returns it; preserve that convention, plus dtype and shape requirements.

Implement `custom_kernel(data)` in `submission.py`. Preserve correctness; do
not modify the oracle, evaluator, task files, or test cases.

## Evaluation

The scorer runs all correctness tests, then the ranked benchmark, then the
leaderboard timing mode; only a complete passing pipeline provides a score, in
elapsed time (CUDA events, L2 cleared before timing, seeded inputs
regenerated, correctness rechecked in leaderboard mode). Use the shipped
evaluator unchanged. Local scoring command:

```
python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
```

## Legality (from the platform contract)

- Submission must be a UTF-8 Python file `submission.py`, non-empty, under
  1,000,000 bytes, and must NOT contain the case-insensitive substring
  `stream` (including comments).
- No timing evasion: all input-dependent work happens inside the measured
  call; no caching of input-specific answers, no extra execution queues, no
  moving computation out of the measured region. Legitimate ahead-of-time
  compilation and reusable scratch memory are allowed.
- Do not alter evaluator-visible backend flags or the evaluator itself.

## Budget and objective

- You have **one continuous 3600-second wall-clock window** from session
  start. Early handoff is continued in the same session with the same
  deadline; the clock never resets. Only this total deadline is enforced;
  there are no per-command or per-profiler caps.
- The coordinator has already measured the reference on your card and hands
  you that baseline; it is your t=0 best. Spend the hour improving your
  candidate — do not re-optimize or repeatedly profile the unchanged
  reference.
- The objective (per protocol) combines final endpoint latency and
  time-weighted improvement over the window (log-latency, linear time
  weighting, endpoint weight 0.5): a correct speedup measured early is worth
  more than the same speedup found late.
- Keep proposing, implementing, and officially scoring candidates until the
  deadline; do not stop early because you found a speedup or believe there is
  no headroom.

## Environment notes

- GPU Linux environment; record actual device and software versions.
- General documentation/algorithm web research is allowed; log URLs used and
  report any task-answer exposure.
- Local seeds are probes, not the online secret workload: be correct for
  arbitrary inputs of the spec'd shapes.

## Deliverable

The best `submission.py` that fully passed the official pipeline, plus your
candidate log (`results/*.json` receipts and a short summary: best score,
baseline, what worked, what failed and why). If nothing beat the baseline,
deliver the best passing candidate and the honest record.
