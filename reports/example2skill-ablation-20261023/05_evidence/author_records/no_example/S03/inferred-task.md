# Inferred task (author analysis — not given to the executor)

## Task family

GPU operator optimization. A public "GPU MODE"-style snapshot provides, per
operator: `ref/<operator>_py/{task.py, task.yml, reference.py, submission.py}`,
a shared `ref/eval.py` + `utils.py`, a scorer (`scorer/gpumode_scorer/`),
`tools/bench.py`, and `platform-contract.md`. The executor implements
`custom_kernel(data)` in `submission.py` to minimize ranked-benchmark latency
of the operator while passing the full correctness pipeline.

Training task: `conv2d_v2` — valid 2D convolution (no padding, stride 1),
input `(B, C, H, W)`, kernel `(C, C, K, K)`, output `(B, C, H-K+1, W-K+1)`.
Ranked spec (last `benchmarks` row): size=256, kernelsize=32, channels=128,
batch=1. Public tolerance rtol=atol=1e-3 vs an fp32 deterministic reference.

## Known / inferred / unknown

- Known (public contract): semantics, shapes, tests, benchmark rows, timeouts,
  tolerance, scorer behavior (CUDA events, L2 clear, seeded input regeneration,
  correctness recheck in leaderboard mode), static precheck (UTF-8, <1 MB, no
  case-insensitive `stream` substring), legality rules (no timing evasion, no
  evaluator modification), bench command and `--repeat` flags.
- Inferred from protocol.json: the experiment's objective is a combined
  log-latency metric — 0.5 weight on the final endpoint log-latency ratio plus
  0.5 on the linearly time-weighted mean log-latency ratio over a single
  continuous 3600 s window; the coordinator pre-measures the reference baseline
  on the same card and hands it over; early handoff resumes the same session;
  no per-command caps exist (removed 120/300/30 s caps must not be encoded).
- Unknown: private/online checks beyond the public snapshot (local seeds are
  probes); other operators and GPU models in the family (the Skill must stay
  operator- and device-generic; the conv2d_v2 spec facts are labeled as
  training-task facts only).

## Acceptance

A candidate counts only if the complete pipeline (all tests → benchmarks →
leaderboard) passes via `tools/bench.py` unchanged. Deliverable: best passing
`submission.py` plus receipts. The executor must keep proposing and scoring
candidates until the 3600 s deadline (require_full_window).

## Scope of the generated Skill

The Skill guides any GPU-operator episode with this contract shape: read the
public contract fast, bank an early correct keeper, then iterate
cost-model-driven candidates (library route → algorithmic reformulation →
precision within tolerance → custom kernels → micro-optimization), diagnose
failures by symptom, budget wall-clock explicitly, never stop early. It must
not carry the example answer, training-shape constants, or fabricated caps.

## Answers deliberately NOT placed in X or the Skill

The FFT solution family, the float64-precision finding, block sizes, and all
measured latencies from history remain out of the reconstructed task input.
Two of these findings are generalized into conditional decision rules
(reduction-length → precision; early keeper before deep bets) because they are
mechanism-level, shape-generic lessons from training feedback — this is the
sanctioned use of history, unlike encoding the answer itself.
