---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured PyTorch reference within a continuous 3600-second search window: understand the contract, form cost-model hypotheses, implement and verify candidates with the official scorer, keep the best passing snapshot, and never stop early.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`, `task.yml`,
`reference.py`, starter `submission.py`), an unchanged official evaluator, and a
measured reference baseline for your GPU, provided by the coordinator. Your job
is to produce a `submission.py` implementing `custom_kernel(data)` that is
correct and faster than that baseline. You have **one continuous 3600-second
deadline** for all your work. Read this Skill fully before starting; keep it
open as a checklist.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference semantics,
  dtype, shape, and the write-into-provided-output convention if the starter
  uses one. Never modify the oracle, test cases, evaluator-visible backend
  flags, or global state; never cache input-specific answers; never move work
  out of the measured call; never create additional execution queues to evade
  timing. Legitimate one-time compilation and reusable scratch memory are
  allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow", "queue0" is fine but
  avoid "stream" spelling entirely; also avoid `torch.cuda.stream` APIs.
- **Scoring pipeline:** the scorer runs tests → ranked benchmark → leaderboard
  mode (CUDA events, L2 cleared, seeded inputs regenerated, correctness
  rechecked). Only a fully passing leaderboard run yields a score: the ranked
  latency in µs (`benchmark.0.mean` ns / 1000). The ranked spec is the **last
  row of `benchmarks`** in `task.yml` (plus all `tests` rows for correctness).
  Local seeds are probes, not the secret workload — your kernel must be
  correct and fast for the whole declared input family, not just seen seeds.
- **Reference baseline:** the coordinator measured the reference on your card
  before your window; treat that number as your t=0 value and the target to
  beat. Do not re-measure or repeatedly profile the unchanged reference — the
  hour is for improving the candidate.
- **Timing of your work:** only your total 3600s deadline is enforced. There
  are no per-command or per-profiler time caps; budget commands yourself by
  wall-clock value, not by artificial limits.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs:
   sizes, kernel sizes, channels, batches), `reference.py` (exact semantics,
   tolerance), and the starter. Note the *whole declared input family* — the
   description text usually states the ranges (e.g. even sizes, batch may be
   1).
2. Confirm the scoring command works on the starter or a trivial correct
   variant before investing in optimization:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/baseline-check.json`
   (protocol uses repeat 1; do not change it). This both validates your
   environment and gives a first latency receipt. If it fails, fix the
   environment/contract issue first — correctness infrastructure beats speed.
3. Record GPU identity (the scorer log includes torch/CUDA/cudnn versions) in
   your notes for later interpretation.

## Phase 1 — First candidate fast (target: a correct, probably-beating baseline
within the first ~25% of the window)

The objective rewards early improvements: any fully-passing candidate latency
becomes your best-so-far from its feedback time onward. So get *one* correct
improvement on the board early, then iterate.

Decision order for the first candidate — pick by expected (benefit ×
probability) / cost, measured against the reference's cost profile:

- **Try the strongest pre-existing backend first when it is contract-legal.**
  For Conv2D-class operators, `torch.nn.functional.conv2d` with
  `torch.backends.cudnn.benchmark = True` (a one-time legal flag set inside
  your module import, not a modification of evaluator state mid-timing) often
  beats the default heuristic path cheaply. Verify it actually changes the
  executed path; if the reference already saturates the best backend, expect
  little gain here.
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernels K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost ~ B·(#blocks)·(C·S²log S) + B·S²·C² for the
  spectral channel mixing. For K ≥ 16 and moderate C the FFT route wins by a
  lot; for small K (≤ 4–8) it usually loses to cuDNN. When the regime is
  ambiguous, prototype the cheaper one first and measure.
- **Do not chase custom CUDA/Triton first.** A hand-written kernel can win but
  has the highest implementation and debugging cost; reserve it for after a
  correct fast baseline exists and profiling shows backend ops are the
  bottleneck (not, e.g., layout copies you can remove).

Every candidate must be **guarded**: check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation (`F.conv2d` etc.) on any mismatch, so correctness tests for
unanticipated shapes always pass. A fast path for the ranked family plus a
correct general path is a valid, safe submission shape.

## Phase 2 — Iterate until the deadline (the rest of the window)

Loop with explicit hypotheses. Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because tensor is non-contiguous
   after permute; making the FFT batched over the natural layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file.
3. **Verify correctness cheaply first** (run the scorer once; it runs all
   tests before timing, so a failed test is an early cheap signal). Diagnose
   failures by the mechanism the algorithm relies on (e.g. FFT circular
   contamination → check block-valid trimming; tolerance → check error growth
   with transform size and accumulate order).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not against hope: single-run latencies
   carry noise; treat small (< ~5%) deltas as uncertain and prefer to keep the
   simpler candidate unless repeated evidence says otherwise.
5. **Update the plan**: if a family of ideas is exhausted or clearly losing,
   switch family (algorithm / layout / precision within tolerance / schedule /
   implementation technology), don't over-polish one point.

Where the remaining time usually goes, in expected-value order:

- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per shape (with legal reusable buffers keyed by shape, not
  input values): transform plans, padded kernels, block indices.
- **Batch and fuse.** Replace per-sample loops with batched ops; remove
  intermediate `.contiguous()` copies by choosing layouts the library likes
  (e.g. place transform axes last for batched FFTs).
- **Tune instance parameters by measurement, not by taste.** Block/transform
  sizes, tile sizes, and even "power-of-two vs minimal" choices interact with
  the library and GPU; sweep a few values with the scorer when a parameter
  plausibly moves ≥ 10%.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers; re-submitting identical code hoping for noise.
- Profiling with hand-rolled timing loops instead of the official scorer for
  accept/reject decisions (fine for coarse A/B triage only).
- Letting a compile failure fall back silently and then reporting the fallback
  speed as the optimization's speed — always check which path executed (log
  once outside timing, or assert on the fast-path condition).
- Spending the last minutes on a risky rewrite. Reserve only the actually
  needed time for one final full verification of your chosen snapshot.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further optimization
  exists.** Continue proposing, implementing, and measuring candidates until
  the 3600-second deadline. If genuinely out of ideas, revisit: parameter
  sweeps you skipped, alternative algorithms at other points of the shape
  family, the non-ranked shapes' correctness guards, or a cleaner
  implementation of the current winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer behavior,
  the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct convolution,
  with the shared mechanism (not answers) explained.
