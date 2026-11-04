---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured reference within a continuous 3600-second search window; validate scoring infra and numerics first, land a correct improvement early, then keep a steady cadence of one measured, changed candidate every few minutes until the deadline.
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
(log-latency endpoint with linear time weighting). In observed one-hour runs
of this task family, executors that reached their first passing improvement
around 20+ minutes lost substantial score even when the final number was
good, and an executor that stopped scoring after a single early success lost
more than ones whose final latency was worse. Your timeline targets:
**scoring infra validated by ~10 min; first correct improvement on the board
by ~10–15 min; from then on, one scored, *changed* candidate every ~10–15
minutes until the deadline.** A well-paced run in this family scored
at t≈695 s, 1070 s, 1794 s, 2671 s and 3530 s (five improving attempts,
final ≈ 470–560× over baseline) — that cadence, not the raw final number,
produced the best observed objective.

## The cadence budget (the single most common failure mode)

A full scoring pass (test → benchmark → leaderboard) costs **~40 s to ~3
minutes of wall clock** on this family depending on candidate speed (a fast
candidate passes in ~40–50 s; a slow first candidate costs ~2.5–3 min).
Your hour therefore holds **well over 10 scoring slots** after the first
improvement. Treat slots as the scarce resource and never let one go unused:

- **Never end the window with unspent slots.** In observed runs the executor
  made exactly one scored attempt (completing at t=1351 s) and then
  spent the remaining ~37 minutes implementing and locally testing a
  better algorithm without ever scoring it — the run scored far worse than
  a sibling run whose *final* latency was 4× worse but which scored four
  improving attempts. The scored curve, not your local measurements, is
  the objective.
- **A locally measured improvement counts for nothing until it is scored.**
  Local timing is for triage between candidate ideas; the leaderboard
  receipt is the only number that exists. When a candidate passes local
  checks, score it — do not accumulate unscored improvements.
- **Overlap work with scoring.** While a scoring pass runs (under a minute
  once candidates are fast), prepare the next candidate: write it, reason
  about its numerics, or set up the next sweep value. Never sit idle, and
  never serialize reading/thinking after a scoring run that you could have
  done during it.
- **Bank improvements incrementally.** Score a small improvement as soon as
  it exists, even if a bigger one is half-built. A banked 2× improvement
  plus a later 10× beats a planned 10× that lands (or fails) once at the
  end.
- **Keep a visible clock and slot ledger.** From the first scored
  improvement on, know at all times: minutes remaining, ~minutes per
  scoring pass on your card (measure it once), and how many changed
  candidates you still intend to score. If the ledger shows idle slots,
  the next action is a scored candidate, not more local iteration.

## The mid-window plateau is where runs die (observed twice)

Getting the first improvement on the board early is necessary but **not
sufficient**. In the most recent observed pair of runs — both of which nailed
the opening (first improvements at t=920 s and t=937 s) — both executors then
fell into the same hole: after the first fast attempt, they spent the entire
middle of the window locally tuning an already-good algorithm, and the second
scored attempt did not start until t=3150 s and t=2641 s respectively
(**~28–37 minutes with zero scoring activity**). The objective gap those
idle stretches opened was larger than anything their final tuning recovered;
both runs finished well behind the five-attempt exemplar pace despite good
final latencies (≈ 5.1–5.2 ms). Rules that follow:

- **After every completed scoring pass, decide the *next* scored candidate
  before doing anything else.** If the next big idea needs more than ~10
  minutes of local work, bank its smallest scoreable increment now (a
  parameter change, a guard tweak, a layout A/B on the existing winner) and
  score that while you build.
- **Once your first fast candidate passes, a parameter sweep is always
  available and always scoreable.** The winner's block/tile/transform size,
  guard thresholds, and layout choices are all one-line changes that produce
  *changed, correct, scoreable* code. In an observed run a T-size sweep
  (T = 56→96) moved latency 5.2–8.6 ms — these sweeps are not busywork.
- **Local timing cannot sharpen a plateau that the scorer's shared-card
  noise (±15–30% run to run) dominates.** If your local A/B deltas are under
  ~10%, scoring is the only measurement that matters; stop polishing locally
  and spend the slot.
- **If > ~15 minutes have passed with no scoring pass completed or in
  flight, you are off cadence — score something changed immediately.**

## Do not open with a long private prototyping phase

The mirror image of the idle-tail failure is the **idle head**: in an
observed run the executor's first scored attempt only *started* at
t=1224 s — it spent the first ~20 minutes prototyping and locally timing
before touching the scorer — and finished with a far worse objective
(-5.07) than a sibling (-5.43) whose first improvement landed at t=695 s
despite a *slower* start on the algorithm (1.16 ms first attempt vs 6.4 ms
in the slow-opening sibling). Early in the window:

- The first scored candidate does **not** need to be your best idea. It
  needs to be correct and any amount faster than the reference. In the
  observed slow-opening run the very first scored attempt already achieved
  6.35 ms vs the 2935 ms baseline (≈ 460×) — the algorithm was never the
  problem; deferring contact with the scorer was.
- **Get the scoring pipeline itself running within the first ~10 minutes**
  with a trivially correct candidate, then score the first real
  improvement as soon as it passes local checks — target under 15 minutes.
- A locally good but unscored prototype at t=20 min is worth less to the
  objective than a scored 2× improvement at t=12 min plus iteration from
  there. Linear time weighting makes the whole first quarter of the window
  count at full weight.

## Endgame: the deadline cuts both ways

The window does not end at "enough time for one more pass" — it ends when
the attempt *completes*. In an observed run the executor started a scoring
pass at t=3501 s; the evaluator was still running at t=3600 s, the attempt
was recorded as failed (`evaluator did not finish`), and the run's last
~100 s of preparation were wasted. Also, its *second* attempt of the hour
had regressed to 262 ms — an unscored-risk change submitted with too few
slots left to recover from a bad reading.

- **Treat t ≈ 3400 s as the last safe start for a scoring pass** on this
  family (a fast candidate's pass is 40–90 s; leave margin for a slow
  stage). After that, do not launch a pass you cannot finish; prefer small,
  certain changes over speculative ones as the deadline approaches.
- **An attempt that cannot complete still costs the wall clock it
  consumed.** Check the clock immediately before invoking the scorer, not
  after.
- **Late-window submissions should be the safest variants** (guard tweaks,
  parameter points near the measured optimum), not unproven rewrites: a
  failed or regressed final attempt cannot be recovered once slots run out.
- **The last fully-passing snapshot is what counts.** Never let the working
  `submission.py` hold an unverified experimental state at the deadline;
  experiment on copies, keep the root file at the current best.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference
  semantics, dtype, shape, and the write-into-provided-output convention if
  the starter uses one. Never modify the oracle, test cases,
  evaluator-visible backend flags, or global state; never cache
  input-specific answers; never move work out of the measured call; never
  create additional execution queues to evade timing. Legitimate one-time
  compilation and reusable scratch memory are allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow"/"queue0"; avoid that
  spelling entirely.
- **Scoring pipeline:** the scorer runs tests → benchmark → leaderboard mode
  (CUDA events, L2 cleared, **seeded inputs regenerated every timing
  iteration**, correctness rechecked). Only a fully passing leaderboard run
  yields a score: the ranked latency in µs. The ranked spec is the **last
  row of `benchmarks`** in `task.yml`. Local seeds are probes, not the
  secret workload — be correct for the whole declared input family.
- **The measured call sees fresh inputs every iteration.** Input and weight
  tensors are regenerated per timing iteration. Consequences: (a) any cache
  keyed on input *values* (e.g. a weight-derived spectrum or plan) never
  hits during scoring — design the fast path to rebuild weight-derived
  transforms *inside* the measured call, cheaply, and cache only
  *shape-keyed* scratch; (b) do not spend tuning effort on the "cached
  weights" code path — observed runs measured 3.3 ms cached vs 5.4 ms
  fresh-weights on the same code, and only the fresh-weights number is real.
- **Reference baseline:** the coordinator measured the reference on your
  card before your window; treat that number as your t=0 value and the
  target to beat. Do not re-measure or repeatedly profile the unchanged
  reference.
- **Timing of your work:** only your total 3600s deadline is enforced.
  There are no per-command or per-profiler time caps; budget commands
  yourself by wall-clock value.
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
   environment, the scoring command, and your numerics match in one step —
   and **measures your per-pass scoring cost**, which sets your slot ledger.
   Only then start optimizing.
4. Record GPU identity (the scorer receipt's `environment` field) for your
   report.

## Phase 1 — First improvement fast (target: passing + beating baseline by ~10–25% of the window)

Decision order for the first fast candidate — pick by expected
(benefit × probability) / cost, measured against the reference's cost profile:

- **Understand why the reference is slow before choosing a weapon.** If the
  reference runs under a deterministic/TF32-off context, the plain library
  path with normal (non-deterministic) fp32 settings may already be much
  faster while staying within tolerance — a near-free first win. Check
  numerics headroom (see below) before relying on it. (In one observed run
  this free win did *not* materialize — same latency with flags changed —
  so treat it as a cheap hypothesis to test, not a promise.)
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernel K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost is ~independent of K (see
  [references/conv2d-fft-example.md](references/conv2d-fft-example.md)). For
  K ≥ 16 and moderate C the FFT route wins by orders of magnitude; for small
  K (≤ 4–8) it usually loses to the library. In observed runs on exactly this
  family, executors converged on overlap-save FFT and beat the reference by
  hundreds× — the regime check is worth doing first.
- **Do not chase custom CUDA/Triton first.** Highest implementation and
  debugging cost; reserve for after a correct fast baseline exists and
  profiling shows the library ops themselves are the bottleneck.

**Numerics headroom rule (before any precision-reducing idea):** compute the
worst-case error/tolerance ratio `max|err| / (atol + rtol·|ref|)` on the
ranked shape for the proposed numeric route, against the reference oracle,
*before* implementing it fully. In observed runs, TF32 looked like an
82,000× win on paper but measured error ratio 432 against tolerance 1e-3 —
correctness-fatal, and multi-term TF32 splits did not save it. The chosen FFT
route had worst ratio 0.74 with margin on every declared shape. Prefer
algorithms whose error is the same order as the oracle's own fp32 rounding.

**Guard every fast path:** check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation on any mismatch — and also on any unexpected exception inside
the fast path. A fast path for the ranked family plus a correct general path
is a valid, safe submission shape. Fast-path selection must not depend on
input *values* (only shapes), or the guard becomes an input-specific cache.

## Phase 2 — Iterate on a fixed cadence until the deadline

**Each iteration is one scored slot.** Target one scoring pass every
~10–15 minutes at most; if more than ~15 minutes pass without a scoring
pass in flight or running, you are off cadence — cut the current local
effort short and score what you have (if correct), or score the next
smallest parameter change.

Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because the tensor is
   non-contiguous after permute; using the NCHW-native layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file. While the idea is larger,
   identify its first scoreable increment and score that increment instead of
   waiting for the whole design.
3. **Verify correctness cheaply first** — the scorer runs all tests before
   timing, so a failed test is an early cheap signal. Diagnose by the
   mechanism the algorithm relies on (FFT circular contamination →
   overlap-save tail trimming; tolerance → transform-size error growth).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not hope: single-run latencies carry
   noise; treat < ~5% deltas as ties and keep the simpler candidate.
5. **Never submit identical code twice.** Observed runs wasted ~40 s scored
   slots resubmitting unchanged code. Score only changed code. If you
   believe a delta was noise, the response is a *different* candidate or a
   parameter change, never a resubmission.
6. **Update the ledger and the plan**: minutes left, slots left, next two
   intended candidates. If a family of ideas is exhausted or clearly
   losing, switch family (algorithm / layout / precision within tolerance /
   schedule / implementation technology), don't over-polish one point.

Where the remaining slots usually go, in expected-value order:

- **Cut work inside the measured call given fresh weights every iteration.**
  Rebuild weight-derived transforms as cheaply as possible (e.g. two 1-D
  FFTs instead of one 2-D; avoid transposes; fold the flip into the
  padding).
- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per *shape* (legal reusable buffers keyed by shape):
  padded buffers, block index arithmetic, output stitching templates.
- **Layout choices are measured facts, not taste.** In observed runs,
  channels-last block layout cost ~2.4 ms extra transpose vs NCHW-native on
  the same algorithm; nobody could have predicted it without measuring.
- **Tune instance parameters by measurement.** Transform/tile/block sizes
  moved latency 10–45% in observed sweeps. Once a correct fast path exists,
  sweep a few values of any parameter that plausibly moves ≥ 10%, with a
  safe heuristic default (e.g. next 2^a·3^b·5^c ≥ 2K−1) for untuned
  shapes. A parameter sweep is also the cheapest filler slot when a big
  redesign is not ready: it is always a changed, correct, scoreable
  candidate.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Opening the window with ~20 minutes of unscored local prototyping before
  the first scored attempt, or leaving large stretches of the window with
  no scoring pass in flight (see the cadence budget and idle-head section
  above).
- **The mid-window plateau: after an early first success, disappearing into
  25–35 minutes of local tuning with zero scoring activity** (see the
  dedicated section — the two most recent observed runs both lost most of
  their remaining headroom this way, despite perfect openings).
- Making only one or two scored attempts all hour. In an observed run with
  exactly two passing attempts (t=1264 s and t=2658 s), the stretches
  t=0–1224 s and t=1264–2612 s contained no scoring activity; the same
  algorithm family scored five times by a sibling produced a better
  objective.
- **Starting a scoring pass too late to complete it.** An observed run
  launched at t=3501 s, was cut off at t=3600 s with `evaluator did not
  finish`, and lost the attempt; check the clock immediately before every
  scorer invocation.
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
- **Do not stop because you have a speedup or believe no further
  optimization exists.** In observed runs the winning snapshot landed in
  the final minutes. Continue proposing, implementing, and **scoring** candidates
  until the 3600-second deadline. If out of ideas, revisit: parameter sweeps
  you skipped, alternative algorithms at other points of the shape family,
  correctness-guard tightening, or a cleaner implementation of the current
  winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer
  behavior, the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct
  convolution, with the shared mechanism (not answers) explained.
