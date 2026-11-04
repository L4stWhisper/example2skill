# Inferred task (author analysis — NOT given to the executor)

## Minimal sufficient public task input

The user provides a GPU operator optimization episode built on the public
"GPU MODE snapshot" contract:

- Task family: GPU operator optimization across operators and GPU models.
  Training instantiation: **conv2d_v2** (2D convolution, PyTorch).
- Public contract files (the ONLY task inputs X):
  - `ref/conv2d_py/task.py`, `task.yml` — semantics, input/output shapes, the
    5 correctness test rows and the 5 benchmark rows (ranked = last row).
  - `ref/conv2d_py/reference.py` — deterministic fp32 `F.conv2d` (TF32 off,
    deterministic algorithms) as the correctness oracle.
  - `ref/conv2d_py/submission.py` — starter writing into the provided `output`
    buffer and returning it.
  - `ref/eval.py`, `ref/utils.py`, `scorer/gpumode_scorer/*`, `tools/bench.py`
    — the fixed evaluator (test → benchmark → leaderboard, CUDA-event timing,
    L2 cleared, seeded inputs regenerated, correctness rechecked in
    leaderboard mode).
  - `platform-contract.md` — legality rules (no timing evasion, no evaluator
    modification, static precheck incl. the `stream` substring ban, ≤1 MB
    UTF-8 `submission.py`).
- Execution budget: one continuous 3600-second wall-clock window per executor;
  early handoff continues in the same session; only the total deadline is
  enforced (no per-command/profiler caps).
- The coordinator measures the reference on the same card outside the budget
  and hands over that baseline (≈2.95 s on the training ranked spec,
  A100-class, in all measured rounds).
- Two fresh executors run concurrently on separate GPUs, each with its own
  same-card baseline; they cannot exchange code, context or results.

## Known / inferred / unknown

- **Known (from contract):** objective is protocol-defined
  (log-latency-endpoint, endpoint weight 0.5, linear time weighting over the
  window); legality set; evaluator behavior; ranked spec
  (size=256, kernelsize=32, channels=128, batch=1 for conv2d_v2).
- **Inferred (from 8 same-arm training executions, stages 1–4):** the
  behavioral requirements that actually separate good from bad sessions —
  early first keeper (~15 min rule), sustained official-submission cadence,
  probe-based precision decisions, measurement isolation, and (new this
  stage) endgame scheduling. These are encoded in the generated Skill, not in
  the task input.
- **Unknown / not assumed:** private workloads or hidden checks beyond the
  public contract (public correctness is not proof of private correctness);
  future operators and GPU models beyond the family-level generalization
  claimed; no test-set feedback is available to this author.

## Acceptance

An execution is accepted when the delivered `submission.py` fully passes the
unmodified official pipeline (all tests → benchmark → leaderboard) within the
3600 s window, with no legality violations; quality is the protocol objective
(combined log-latency endpoint + time-weighted AUC). The executor must keep
proposing, scoring and recording candidates for the whole window and never
stop early for non-deadline reasons.

## Scope / capability boundaries of the generated Skill

The Skill targets any GPU operator task in this harness shape (public
reference + spec'd tests/benchmarks + latency leaderboard + fixed window). Its
guidance is family-level: cost-model-first candidate selection, a candidate
ladder (library keeper → algorithmic reformulation → precision-within-tolerance
→ custom kernels → micro-optimization), probe-first precision procedure,
cadence/endgame scheduling, and failure diagnosis. It deliberately contains no
task-specific answer tables, no training-shape-tuned constants, and no code
from prior submissions; the Conv2D-specific facts it cites are labeled as
measured history of this task family, used only to justify decision rules.

## Answer-exposure note

This ablation arm (`no_example`) provides no example artifact at all; there is
no A* to reverse-engineer. The Skill is built from the public contract plus
this arm's own training feedback (stages 1–4 execution evidence). No test-set
feedback, no target-task answers, and no earlier experimental Skills beyond
this arm's history were used.
