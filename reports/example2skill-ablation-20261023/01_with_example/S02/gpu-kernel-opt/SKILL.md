---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured reference within a continuous 3600-second search window; validate scoring infra and numerics before the first scored run, land a correct improvement early, then keep iterating measured hypotheses until the deadline.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`,
`task.yml`, `reference.py`, starter `submission.py`), an unchanged official
evaluator, and a measured reference baseline for your GPU, provided by the
coordinator. Your job is to produce a `submission.py` implementing
`custom_kernel(data)` that is correct and faster than that baseline. You have
**one continuous 3600-second deadline** for all your work. Read this Skill
fully before starting; keep it open as a checklist.

The objective rewards **both** early improvements and the final latency
(log-latency endpoint with time weighting). In observed one-hour runs of this
task family, executors that reached their first passing improvement around
20+ minutes lost substantial score even when the final number was good. Your
timeline targets: **scoring infra validated by ~10 min; first correct
improvement on the board by ~15–20 min; then iterate for the rest of the
hour.** Do not spend the first half hour reading or prototyping without any
scored, passing candidate.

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
  identifiers, and strings. Choose names like "flow"/"queue0"; avoid that
  spelling entirely.
- **Scoring pipeline:** the scorer runs tests → benchmark → leaderboard mode
  (CUDA events, L2 cleared, **seeded inputs regenerated every timing
  iteration**, correctness rechecked). Only a fully passing leaderboard run
  yields a score: the ranked latency in µs. The ranked spec is the **last row
  of `benchmarks`** in `task.yml`. Local seeds are probes, not the secret
  workload — be correct for the whole declared input family.
- **The measured call sees fresh inputs every iteration.** Input and weight
  tensors are regenerated per timing iteration. Consequences: (a) any cache
  keyed on input *values* (e.g. a weight-derived spectrum or plan) never hits
  during scoring — design the fast path to rebuild weight-derived transforms
  *inside* the measured call, cheaply, and cache only *shape-keyed* scratch;
  (b) do not spend tuning effort on the "cached weights" code path — observed
  runs measured 3.3 ms cached vs 5.4 ms fresh-weights on the same code, and
  only the fresh-weights number is real.
- **Reference baseline:** the coordinator measured the reference on your card
  before your window; treat that number as your t=0 value and the target to
  beat. Do not re-measure or repeatedly profile the unchanged reference.
- **Timing of your work:** only your total 3600s deadline is enforced. There
  are no per-command or per-profiler time caps; budget commands yourself by
  wall-clock value.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient and validate (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs),
   `reference.py` (**exact semantics and numerics context** — note whether the
   reference runs under a deterministic/TF32-off context, and the tolerance),
   and the starter. Note the *whole declared input family* from the
   description text (e.g. even sizes, batch may be 1).
2. **Do not submit the starter as a scored candidate.** In observed runs the
   starter failed the oracle outright: it left TF32 at its default while the
   reference ran TF32-off deterministic, so its output mismatched and the
   scored attempt was wasted (~10–20 min of window in one run). Instead:
3. **Write a trivially correct baseline candidate** (e.g. the reference
   computation, with TF32 pinned off at import if the reference does so) and
   **verify it locally against the reference oracle** on 2–3 declared shapes
   *before* the first scored run:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-001.json`
   (repeat 1 is fixed by protocol; do not change it). This validates your
   environment, the scoring command, and your numerics match in one step.
   Only then start optimizing.
4. Record GPU identity (the scorer receipt's `environment` field) for your
   report.

## Phase 1 — First improvement fast (target: passing + beating baseline by ~15–25% of the window)

Decision order for the first fast candidate — pick by expected
(benefit × probability) / cost, measured against the reference's cost profile:

- **Understand why the reference is slow before choosing a weapon.** If the
  reference runs under a deterministic/TF32-off context, the plain library
  path with normal (non-deterministic) fp32 settings may already be much
  faster while staying within tolerance — a near-free first win. Check
  numerics headroom (see below) before relying on it.
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernel K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost is ~independent of K (see
  [references/conv2d-fft-example.md](references/conv2d-fft-example.md)). For
  K ≥ 16 and moderate C the FFT route wins by orders of magnitude; for small
  K (≤ 4–8) it usually loses to the library. In observed runs on exactly this
  family, both executors independently converged on overlap-save FFT and beat
  the reference by 300–550× — the regime check is worth doing first.
- **Do not chase custom CUDA/Triton first.** Highest implementation and
  debugging cost; reserve for after a correct fast baseline exists and
  profiling shows the library ops themselves are the bottleneck.

**Numerics headroom rule (before any precision-reducing idea):** compute the
worst-case error/tolerance ratio `max|err| / (atol + rtol·|ref|)` on the
ranked shape for the proposed numeric route, against the reference oracle,
*before* implementing it fully. In observed runs, TF32 looked like an
82,000× win on paper but measured error ratio 432 against tolerance 1e-3 —
correctness-fatal, and multi-term TF32 splits did not save it. The chosen FFT
route had worst ratio 0.76 with margin on every declared shape. Prefer
algorithms whose error is the same order as the oracle's own fp32 rounding.

**Guard every fast path:** check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation on any mismatch — and also on any unexpected exception inside
the fast path. A fast path for the ranked family plus a correct general path
is a valid, safe submission shape. Fast-path selection must not depend on
input *values* (only shapes), or the guard becomes an input-specific cache.

## Phase 2 — Iterate until the deadline (the rest of the window)

Loop with explicit hypotheses. Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because the tensor is
   non-contiguous after permute; using the NCHW-native layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file.
3. **Verify correctness cheaply first** — the scorer runs all tests before
   timing, so a failed test is an early cheap signal. Diagnose by the
   mechanism the algorithm relies on (FFT circular contamination →
   overlap-save tail trimming; tolerance → transform-size error growth).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not hope: single-run latencies carry
   noise; treat < ~5% deltas as ties and keep the simpler candidate.
5. **Never submit identical code twice.** Observed runs wasted two ~40 s
   scored slots resubmitting unchanged code (and one landed 26 s before the
   deadline, risking final acceptance). Score only changed code. If you
   believe a delta was noise, the response is a *different* candidate or a
   parameter change, never a resubmission.
6. **Update the plan**: if a family of ideas is exhausted or clearly losing,
   switch family (algorithm / layout / precision within tolerance /
   schedule / implementation technology), don't over-polish one point.

Where the remaining time usually goes, in expected-value order (all
confirmed by observed runs on this family):

- **Cut work inside the measured call given fresh weights every iteration.**
  Rebuild weight-derived transforms as cheaply as possible (e.g. two 1-D
  FFTs instead of one 2-D; avoid transposes; fold the flip into the padding).
- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per *shape* (legal reusable buffers keyed by shape):
  padded buffers, block index arithmetic, output stitching templates.
- **Layout choices are measured facts, not taste.** In observed runs,
  channels-last block layout cost ~2.4 ms extra transpose vs NCHW-native on
  the same algorithm; nobody could have predicted it without measuring.
- **Tune instance parameters by measurement.** Transform/tile/block sizes
  moved latency 10–45% in observed sweeps. Once a correct fast path exists,
  sweep a few values of any parameter that plausibly moves ≥ 10%, with a safe
  heuristic default (e.g. next 2^a·3^b·5^c ≥ 2K−1) for untuned shapes.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Submitting the unchanged starter or unverified code as a scored candidate.
- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers (see the no-duplicate-submission rule).
- Profiling with hand-rolled timing loops for accept/reject decisions (fine
  for coarse A/B triage only).
- Letting a compile failure fall back silently and reporting the fallback's
  speed as the optimization's speed — always check which path executed.
- Spending the last minutes on a risky rewrite. Reserve the actually needed
  time for one final full verification of your chosen snapshot; if time
  remains, produce small *changed* candidates.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further optimization
  exists.** In observed runs the winning snapshot landed in the final minutes.
  Continue proposing, implementing, and measuring candidates until the
  3600-second deadline. If out of ideas, revisit: parameter sweeps you
  skipped, alternative algorithms at other points of the shape family,
  correctness-guard tightening, or a cleaner implementation of the current
  winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer behavior,
  the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct convolution,
  with the shared mechanism (not answers) explained.
