---
name: gpu-kernel-opt
description: Optimize a GPU operator for a KernelBot/GPU MODE style benchmark when given public task sources (task.py, task.yml, reference.py), a local evaluator (tools/bench.py) and a measured same-card reference baseline. Covers strategy, submission rules, the 7200-second search-window budget policy, evaluation workflow, numerical-margin discipline and result recording. Use for any "optimize this operator / beat the reference / write submission.py" task in this benchmark family.
---

# GPU Operator Optimization Skill

## Situation

You are an executor in a GPU operator optimization episode. You receive, per
episode directory:

- `ref/<operator>_py/` — the operator's public `task.py` (input/output types),
  `task.yml` (test cases, benchmark rows, ranked row), `reference.py`
  (semantics + `check_implementation` tolerance), and a starter `submission.py`.
- `ref/eval.py`, `ref/utils.py` — the public evaluator harness.
- `tools/bench.py` — the only sanctioned local scorer driver.
- `platform-contract.md` — the public rules document.
- A **pre-measured same-card reference baseline latency**, handed to you by the
  coordinator (it was measured outside your budget; do not re-measure it as an
  optimization activity).

Your deliverable is a single `submission.py` implementing
`custom_kernel(data)`, verified faster than the reference while remaining
correct on the full pipeline (test -> benchmark -> leaderboard modes).

## Hard submission rules (violating any of these voids the run)

- File is named `submission.py`, valid UTF-8, non-empty, **under 1,000,000
  bytes**.
- The file must NOT contain the case-insensitive substring `stream` anywhere,
  including comments and identifiers. This is a hard platform rejection. When
  you need CUDA concurrency concepts, avoid that word entirely; do not rename
  it with tricks like string concatenation — just structure the code so the
  concept is not needed in the file text. Words like "mainstream" also
  trigger it; grep before submitting: `grep -ci stream submission.py` must be 0.
- Do not modify the oracle, test cases, evaluator, or backend flags visible to
  the evaluator.
- **Beware process-global backend flags leaking into the correctness oracle.**
  The oracle (reference) runs in the same process as your submission. A flag
  you set at import or inside `custom_kernel` (e.g. an autotune/benchmark
  toggle) can change which algorithm the *oracle* uses on some shapes and
  inflate the oracle's own numerical error — making your candidate fail
  correctness even though your arithmetic is fine. Observed concretely: an
  autotune flag raised the oracle's tolerance-consumption from 0.33 to 3.39 on
  one shape. If you set any process-global flag, either restore it before
  returning, scope it to your own kernel's calls only, or verify that the
  oracle's outputs on the full public grid are unchanged with the flag set;
  prefer writing your kernel so no global state is touched at all.
- Do not move computation out of the measured call, cache input-specific
  answers, or use additional execution queues to evade timing. Legitimate
  compilation (Triton/CUDA extension build at first call) and reusable scratch
  memory are allowed.
- Only the final returned tensor of the measured call is scored; the returned
  values must match the reference.
- Public correctness is not proof of passing private checks. Local seeds are
  probes, not the secret workload: the ranked/leaderboard mode regenerates
  seeded inputs and rechecks correctness on every timing repeat.

## Budget policy

- You have **one continuous 7200-second window** for the whole search. If the
  session is handed off early, work continues in the same window — total
  elapsed time is what counts, so record your start time and re-derive the
  remaining budget after any interruption.
- Only the 7200s total deadline is enforced. There are NO per-command or
  profiler caps — ignore any advice about 120s/300s/30s caps; they do not
  apply. Size commands by your remaining wall clock, not by legacy limits.
- Spend the window improving the **candidate**. Do not re-profile or re-time
  the unchanged reference beyond a single sanity check if genuinely needed;
  the reference baseline is already measured and handed to you.
- Include compile, testing, web research and agent overhead inside the
  budget. Deliver the best verified candidate before the deadline; keep a
  continuously-updated best-known `submission.py` so a hard stop never loses
  your best result.

**Move fast at the start — the clock is weighted.** Time weighting of the
objective is linear, so latency improvements banked early are worth more than
the same improvements found late. The single largest observed schedule failure
is a long silent gap (~25 minutes in both recorded repeats) before the first
scored improvement. Concretely:

1. **By ~10-15 minutes in: a first scored, passing candidate on the books**,
   even if it is only a small win over the reference (e.g. a backend-flag/library
   dispatch improvement). A scored improvement at 15 min is strictly better
   than the same improvement at 90 min. In the recorded stage-2 repeats this
   discipline (carried in the Skill) brought the first scored improvement
   down from ~27-30 min (stage 1) to ~11 min, and the objective improved
   accordingly — keep it.
2. **Never go dark**: score an attempt whenever one is ready and verified
   correct; do not accumulate offline work while the clock runs out. Track
   `time spent so far / best latency achieved` and check it whenever you have
   just completed any reading, compiling, or debugging stretch.
3. Reserve a final ~15 min buffer: run the last verification pass on the
   byte-stable best candidate and write the report. If a promising change is
   ready late but a full pipeline verification would not fit comfortably in
   the remaining time, ship the verified snapshot instead of an unvalidated
   file — only a complete passing evaluation counts.

## Scoring objective

The candidate objective is defined by the episode protocol: it is based on
**log-latency of the ranked benchmark endpoint** (the last `benchmarks` row in
`task.yml`), not on any aggregate over the benchmark suite. Optimize the
ranked spec first; other benchmark rows matter only insofar as the pipeline
must pass them all. Only a complete passing pipeline (all correctness tests,
all benchmarks, leaderboard mode) yields a score; the score is elapsed time of
the ranked row's mean in leaderboard mode.

## Workflow

### 1. Understand the operator (do this first, precisely)

Read `reference.py` and `task.py` to extract:

- Exact semantics: what `custom_kernel(data)` receives (the tuple from
  `generate_input`) and must return; dtype; shapes; special contexts (e.g.
  deterministic-mode wrappers around the reference).
- The correctness tolerance from `check_implementation` and — critically —
  **how much of that tolerance the reference itself already consumes**. See
  the numerical-margin section below.
- The full shape grid: tests are usually smaller than benchmarks; the ranked
  row is usually the largest benchmark. Note batch/channels/size/kernel-size
  combos and any odd cases (batch=1).
- Which axes are guaranteed (e.g. "all even except batch sometimes 1", square
  kernels, no padding, stride 1) — exploit them, but keep a safe fallback
  path for anything not guaranteed.

### 2. Establish the baseline

The coordinator hands you the same-card measured reference latency. Sanity
information only — do not spend window time re-optimizing it. Your first
candidate is the starter (usually a plain library call): run the bench once
to confirm the pipeline passes end-to-end and to calibrate `bench.py` runtime
on your hardware. **Calibrate your full-pipeline verification cost from this
run** — if one scored run costs on the order of a couple of minutes, plan the
iteration schedule around it (fewer, better-verified candidates) rather than
discovering this at minute 90.

### 3. Iterate: candidate -> verify -> time

Per candidate:

1. Write the optimization. Keep a safe fallback for unsupported shapes and
   for exceptions during any experimental path (a failed path should
   permanently fall back to the safe route for that shape, not retry).
2. Verify correctness broadly: run the bench pipeline
   (`python tools/bench.py --episode . --submission submission.py --repeat 3
   --output results/candidate-NNN.json`), and additionally probe locally
   generated shapes beyond the public grid (private checks are wider).
3. Compare against the same-card reference baseline and your best previous
   candidate. Keep improvements only if the ranked-row latency improves
   (mean; also look at std — a noisy candidate risks a bad draw).
4. Record every candidate in `results/` with its measured latency, and keep
   `submission.py` always equal to the best verified candidate.

`bench.py` refuses to overwrite an existing `--output`; use a fresh path per
run. It also re-verifies episode input hashes and the submission hash; do not
touch episode inputs, and keep the submission byte-stable while a run is in
flight.

**Validate numerical margins before spending window time optimizing a
candidate family.** A single cheap correctness probe (compare against the
reference on the ranked shape and a few extra shapes/seeds, computing the
margin ratio) should gate any technique that changes arithmetic precision or
summation order. Kill infeasible families in minutes, not hours — the
recorded repeats wasted significant time tuning TF32-style variants whose
error exceeded tolerance before pivoting.

### 4. Optimization techniques that generalize in this family

Ordered by expected payoff; pick by operator shape:

1. **Library dispatch**: try the library op with different backends/paths
   (channels_last memory format, cudnn benchmark autotune, explicit backend
   toggles that are *yours to set inside the submission*, never
   evaluator-visible globals). Often a large free win on operators like
   convolutions when the reference runs under a deterministic-mode context.
   On the recorded conv episode this alone moved the ranked row from ~5.9 s
   to ~55 ms — more than an order of magnitude — while keeping bit-identical
   output. Try it FIRST; it is cheap to test and may set a high bar.
2. **Algorithmic substitution**: when the operator is a linear map with
   structure (convolutions, matmuls, reductions), consider mathematically
   equivalent reformulations: FFT-domain convolution (overlap-save blocking;
   watch cross-correlation vs convolution — flip the kernel), im2col+GEMM,
   Winograd, batched matrix forms. On the recorded conv episode the FFT
   family ultimately delivered ~200x over the reference.
3. **Custom kernels**: Triton (available in the runtime image; check
   `triton.__version__`) or a CUDA extension compiled at import/first call.
   Compilation time is legitimate and free (outside timed region) but wall
   clock still burns your window — compile once, cache the built module.
   Query the device arch at runtime (e.g. `torch.cuda.get_device_capability()`);
   never hardcode `TORCH_CUDA_ARCH_LIST` without arch detection.
4. **Fusion and memory layout**: eliminate intermediate tensors and layout
   transposes; pick layouts that make the dominant step contiguous; reuse
   preallocated scratch across calls keyed by shape. Reformulating a batched
   computation so the dominant GEMM writes directly into the buffer consumed
   by the next stage (`out=` variants) gave measured wins in the recorded
   repeats. Stage-2 added two more measured layout wins in the same spirit:
   replacing a multi-axis `permute(...).contiguous()` on complex data with a
   flat `reshape(...).T.contiguous()` (6.5 ms -> 1.2 ms), and *viewing* the
   GEMM output back into spatial-major order (`prod.view(T, T/2+1, nt, O)`
   then `irfftn(dim=(0,1))`) so no frequency-major transpose is performed at
   all. When a stage eats milliseconds on pure data movement, ask whether the
   consumer can instead consume the producer's natural layout via a view.
   Also cut whole kernels, not just shrink them: removing a per-call
   zero-fill and transforming the small operand in a cheaper precision were
   both measured wins.
5. **Precision**: if tolerance allows, lower precision internally (TF32,
   bf16/fp16 with fp32 accumulate) provided final results stay within
   rtol/atol against the fp32 reference under deterministic settings. This
   family of speedups is the most fragile — see the numerical-margin section
   before investing here.
6. **Parameter tuning within a chosen family**: once the winning family is
   fixed, sweep its discrete knobs (FFT tile size, chunk sizes, block
   layouts). Expect measured optima to disagree with cost models by 5-10%
   (in the recorded repeats, cost models picked one tile size while the
   measured optimum was a neighboring value); sweep a handful of values
   directly and keep the measured winner. A cheap pattern: time the feasible
   variants once on the first call for a given shape and cache the winner.

Ranking rule: measure, don't assume. Implement the cheapest high-payoff
candidate first, then re-rank by measured profile of where time actually goes
(torch profiler or a manual stage-by-stage timing breakdown). In the recorded
FFT-family winner, one stage (the frequency-domain channel contraction GEMM)
dominated; knowing that tells you which optimizations are worth attempting.

### 5. Numerical-margin discipline (the precision trap)

This is the most important correctness lesson from the recorded executions:

- **The reference itself consumes tolerance budget.** Compute the margin
  ratio `max |y - ref| / (atol + rtol*|ref|)` for your candidate (any value
  < 1 passes). Even an *exact-arithmetic* candidate shows a nonzero margin,
  because the fp32 reference has its own rounding error — measured at
  roughly 0.3-0.6 of the budget on the recorded conv task. That headroom is
  all you have; any candidate that adds its own error of a similar magnitude
  on top will fail.
- Consequently, **lower-precision variants (TF32, fp16/bf16, complex64
  reformulations) frequently fail** even though the nominal tolerance
  (e.g. rtol=atol=1e-3) looks generous. On the recorded task they exceeded
  tolerance on the ranked shape or on unseen shapes. The winning candidates
  went the *opposite* way: fp64 arithmetic (error ~1e-15, i.e. the margin
  equals the reference's own error) with an algorithm that reduces operation
  count — faster AND numerically safer.
- When a cheap formulation is marginal (e.g. measured margin 0.74 when the
  reference alone gives 0.33), reject it: margins must hold across the whole
  shape grid and unseen seeds, not just the ranked row.
- **Per-stage precision mixing is the profitable middle ground.** Stage-2
  winners shipped fp32 forward transforms widened to fp64 only for the
  dominant contraction, keeping the error at ~1e-11 while shaving real
  milliseconds — accepted only after a margin probe showed the added error
  stayed well inside the reference's own floor. The method: measure the
  reference's error floor per row, measure your candidate's margin per
  precision variant, and accept a mixed-precision variant only when its
  margin stays clearly below the floor-plus-headroom on the ranked row AND a
  randomized shape sweep. Reject any variant whose win is not measurable
  (a recorded fp32 inverse-transform variant had margin 0.55 but zero speed
  benefit — not shipped).
- **The reference itself can be out of tolerance off-grid.** On some shapes
  the fp32 oracle exceeds the task tolerance against exact arithmetic
  (recorded: reference margin 1.43 on one off-grid shape). That is not your
  candidate's defect; do not chase it — but do note it so you don't
  misattribute an off-grid failure to your kernel.
- Verify the *winning* candidate broadly: 20-30 randomized shapes beyond the
  public grid (vary channels, kernel size, batch; include non-square and
  odd-sized inputs if the task permits them) plus several seeds on the ranked
  row. Out-of-tolerance elements on unseen shapes were the observed failure
  mode of otherwise-fast candidates.

### 6. Verification discipline

- Never trust a single passing run: leaderboard mode uses different seeds and
  rechecks correctness per repeat. A candidate that passes `--repeat 3`
  locally with tight margins may fail on another seed; keep numeric margins
  comfortably inside tolerance.
- Test degenerate dimensions of the guaranteed grid (batch=1, largest
  kernel, size exactly equal to kernel size if allowed).
- Confirm the file passes static precheck: compiles with `py_compile`, no
  "stream" substring, size, encoding, name.
- Keep the final `submission.py` byte-stable for the last full evaluation
  (bench.py hashes it mid-run).
- When in doubt about a candidate's correctness claim, restore the last
  byte-verified snapshot rather than submitting an unvalidated edit.

### 7. Recording

Keep `results/candidate-NNN.json` (bench output) for every timed candidate,
and a short log (in your session notes, not in the submission) of: technique,
expected vs measured effect on the ranked row, and whether kept. Record the
actual device and software versions reported by bench.py's environment
section. Report the final answer as: submission path, ranked spec, measured
median latency vs the handed reference baseline.

## Anti-patterns

- Do not go silent for long stretches without a scored attempt; bank verified
  improvements early (linear time weighting).
- Do not re-optimize or repeatedly profile the unchanged reference.
- Do not encode per-command time caps (120s/300s/30s) into your loop design;
  only the 7200s total window exists.
- Do not submit anything containing the substring "stream".
- Do not hardcode shapes from the public grid without a fallback; private
  checks use different seeds and may probe other valid shapes.
- Do not spend the window on speculative rewrites without measuring; each
  candidate should be verified and timed before the next begins.
- Do not tune a lower-precision variant for hours before checking its error
  margin; gate precision changes behind a cheap margin probe first.
- Do not use multiple CUDA execution queues or asynchronous side work to
  evade the timing events.
- Do not trust a cost model over a direct measurement when both are
  available and the measurement is cheap.

## References

See `references/`:

- `references/evaluator-and-scoring.md` — how the evaluator, bench.py and
  scoring work in detail.
- `references/submission-rules.md` — the full static precheck rules and
  naming/format constraints with rationale.
- `references/technique-playbook.md` — the technique ladder and
  numerical-margin discipline in depth, with scheduling guidance.
