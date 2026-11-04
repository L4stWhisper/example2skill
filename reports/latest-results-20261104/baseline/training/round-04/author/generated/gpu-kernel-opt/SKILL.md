---
name: gpu-kernel-opt
description: Optimize a GPU operator for a KernelBot/GPU MODE style benchmark when given public task sources (task.py, task.yml, reference.py), a local evaluator (tools/bench.py) and a measured same-card reference baseline. Covers strategy, submission rules, the 7200-second search-window budget policy, evaluation workflow, numerical-margin discipline, caching pitfalls and result recording. Use for any "optimize this operator / beat the reference / write submission.py" task in this benchmark family.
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

Two executors run concurrently on separate GPUs and cannot exchange code,
context or results; each has its own same-card baseline. Do not assume the
other run's measurements apply to your card.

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
- **Process-global backend state leaks into the correctness oracle.** The
  oracle (reference) runs in the same process as your submission. In three
  recorded repeats, every variant of the cuDNN/autotune route — flag set and
  left, flag set and restored, and even `torch.backends.cudnn.flags(...)`
  scoping — changed which deterministic algorithm the *oracle* selected on
  large shapes and inflated the oracle's own error against fixed truth from
  ~0.33 of tolerance to 3.4-4.4, failing correctness through no fault of the
  candidate's arithmetic. Do not rely on "I'll restore the flag". The robust
  discipline: **touch no process-global backend state at all** (recorded
  winners never write `cudnn.allow_tf32`, `cuda.matmul.allow_tf32`,
  `use_deterministic_algorithms`, `cudnn.benchmark` or any other global), and
  treat oracle-algorithm interference (mismatches that appear only on the
  largest shapes with otherwise-sane numerics) as a flag-leak symptom, not a
  kernel bug. If a library route requires global flags to be fast, prefer a
  route that does not (recorded: avoiding the flagged library path entirely
  removed the whole failure class).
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
the same improvements found late. Across the recorded repeats the schedule
quality was decided by the first ~50 minutes:

1. **By ~10-15 minutes in: a first scored, PASSING candidate on the books.**
   The word "passing" is the hard part: in one recorded repeat, the first two
   scored attempts (minutes ~15-45) were cheap library-dispatch variants that
   failed the in-process correctness check via oracle-algorithm interference,
   and the first *passing* improvement only landed at ~49 minutes — costing
   roughly half the window's objective even though the eventual kernel was
   excellent. When the guidance was followed, first passing improvements
   landed at ~11-17 minutes (recorded: 645s, 722s, 764s, 1046s).
   If a cheap route fails correctness, do not spend a second scored attempt
   on its sibling variants: diagnose the failure mode, then switch families.
2. **Never go dark**: score an attempt whenever one is ready and verified
   correct; do not accumulate offline work while the clock runs out. Track
   `time spent so far / best latency achieved` and check it whenever you have
   just completed any reading, compiling, or debugging stretch.
3. Reserve a final ~15 min buffer: run the last verification pass on the
   byte-stable best candidate and write the report. If a promising change is
   ready late but a full pipeline verification would not fit comfortably in
   the remaining time, ship the verified snapshot instead of an unvalidated
   file — only a complete passing evaluation counts.
4. **Use the tail of the window deliberately.** Recorded winners spent the
   last ~1-3 hours on measured micro-probes (finer tile grids, layout
   variants, split contractions): almost all were rejected as noise or
   regressions, but each cost only minutes and confirmed the shipped design
   was at its floor. This is the right use of surplus time — cheap falsified
   hypotheses, never speculative rewrites. Keep the last snapshot
   byte-stable whenever no probe beats it.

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
- **Where the reference's own cost comes from.** One recorded repeat
  established that the reference's 5.95 s came from a deterministic-mode
  wrapper (~55x penalty over the same library call in its fast mode) rather
  than algorithmic work; the beatable gap is then enormous once the operator
  is reformulated. Understanding *why* the reference is slow tells you which
  family pays off first.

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
   permanently fall back to the safe route for that shape, not retry). The
   fallback path should also obey the no-global-state rule — a plain
   deterministic library call is safest. Record the fallback's *dispatch
   guards* (e.g. kernel size bounds, scratch-size caps, dtype/device/contiguity
   checks) so pathological private shapes degrade safely instead of allocating
   unbounded memory or erroring.
2. Verify correctness broadly: run the bench pipeline
   (`python tools/bench.py --episode . --submission submission.py --repeat 3
   --output results/candidate-NNN.json`), and additionally probe locally
   generated shapes beyond the public grid (private checks are wider).
3. Compare against the same-card reference baseline and your best previous
   candidate. Keep improvements only if the ranked-row latency improves
   (mean; also look at std — a noisy candidate risks a bad draw; measured
   run-to-run noise on an unchanged file was ~0.01-0.1%, so treat sub-noise
   deltas as ties, not wins).
4. Record every candidate in `results/` with its measured latency, and keep
   `submission.py` always equal to the best verified candidate.

`bench.py` refuses to overwrite an existing `--output`; use a fresh path per
run. It also re-verifies episode input hashes and the submission hash; do not
touch episode inputs, and keep the submission byte-stable while a run is
in flight.

**Validate numerical margins before spending window time optimizing a
candidate family.** A single cheap correctness probe (compare against the
reference on the ranked shape and a few extra shapes/seeds, computing the
margin ratio) should gate any technique that changes arithmetic precision or
summation order. Kill infeasible families in minutes, not hours — the
recorded repeats wasted significant time tuning TF32-style variants whose
error exceeded tolerance before pivoting.

### 4. Optimization techniques that generalize in this family

Ordered by expected payoff; pick by operator shape. The stage-1
library-dispatch route that looked like a free first win became a correctness
trap in later repeats, while going straight to a mathematically-equivalent
reformulation scored cleanly on the first serious attempt. Across four stages
and every productive repeat, the winning family was the same reformulation
(FFT overlap-save for the conv task), reached faster each time the Skill's
scheduling improved.

1. **Cheap library probe — cheap, but score nothing until it passes.** Try
   the plain library op with a different memory format (e.g.
   channels_last) that needs **no process-global flags**. Time it
   single-shot first; if it is fast, run a margin probe against the oracle
   *in a fresh process ordering* before spending a scored attempt. If the
   fast variant needs global autotune/benchmark flags, expect the
   oracle-interference failure above — prefer skipping to family 2 rather
   than burning 1-2 scored attempts on flag-scoping variants. (Recorded:
   the flagged route was ~8x faster single-shot but failed correctness
   twice; the flagged-free FFT route passed its first scored attempt.)
2. **Algorithmic substitution — the reliable first scored win.** When the
   operator is a linear map with structure (convolutions, matmuls,
   reductions), reformulate it mathematically: FFT-domain convolution
   (overlap-save blocking; watch cross-correlation vs convolution — flip or
   conjugate the kernel), im2col+GEMM, Winograd, batched matrix forms. On
   the recorded conv episode this family passed its first scored attempt
   in every productive repeat, delivered 380-450x over the reference, and
   first-passing times improved from ~49 min (one failed-library-detour
   repeat) to 11-17 min once scheduling and family choice were right.
   Make this your default second (often first) scored candidate when the
   library probe is not clean. **Aim the first reformulation candidate at
   ~5-10x, not at the final answer**: recorded first candidates (78.7 ms,
   181.3 ms vs a 5.95 s reference) were far from optimal yet banked the
   bulk of the objective; the polish ladder came after.
3. **Custom kernels**: Triton (available in the runtime image; check
   `triton.__version__`) or a CUDA extension compiled at import/first call.
   Compilation time is legitimate and free (outside timed region) but wall
   clock still burns your window — compile once, cache the built module.
   Query the device arch at runtime (e.g. `torch.cuda.get_device_capability()`);
   never hardcode `TORCH_CUDA_ARCH_LIST` without arch detection. Note that on
   the recorded task a plain PyTorch FFT + batched-matmul formulation beat
   hand-rolled kernels (a hand-written cos/sin transform kernel was slower
   AND wrong); reach for custom kernels only when the library primitives
   themselves are the bottleneck.
4. **Fusion and memory layout**: eliminate intermediate tensors and layout
   transposes; pick layouts that make the dominant step contiguous; reuse
   preallocated scratch across calls keyed by shape. Measured wins of this
   kind across the recorded repeats: writing the dominant GEMM directly
   into the buffer consumed by the next stage (`out=` variants); replacing a
   multi-axis `permute(...).contiguous()` on complex data with a flat
   `reshape(...).T.contiguous()` (6.5 ms -> 1.2 ms); *viewing* the GEMM
   output back into spatial-major order so no frequency-major transpose is
   performed at all; arranging the gather buffer so the transform axes lead
   and every later stage is a plain `reshape` (31.1 -> 29.4 ms); cutting
   whole kernels (per-call zero-fill removal, cheaper-precision transform of
   the small operand); filling preallocated wider-precision operand buffers
   with a single `copy_` each instead of `.to()` casts that add a separate
   contiguous temp (17.10 -> 16.01 ms end-to-end). When a stage eats
   milliseconds on pure data movement, ask whether the consumer can instead
   consume the producer's natural layout via a view.
5. **Precision**: if tolerance allows, lower precision internally (TF32,
   bf16/fp16 with fp32 accumulate) provided final results stay within
   rtol/atol against the fp32 reference under deterministic settings. This
   family of speedups is the most fragile — see the numerical-margin section
   before investing here. Note the recorded *hardware floor*: one repeat
   measured the dominant complex GEMM at ~3.8 TFLOPS against a ~4.07 TFLOPS
   device peak, so once the contraction is at hardware peak no layout work
   will help — only precision or algorithmic-op-count changes can.
6. **Parameter tuning within a chosen family**: once the winning family is
   fixed, sweep its discrete knobs (FFT tile size, chunk sizes, block
   layouts). Expect measured optima to disagree with cost models by 5-10%
   (in the recorded repeats, cost models picked one tile size while the
   measured optimum was a neighboring value); sweep a handful of values
   directly and keep the measured winner. A cheap pattern: a cost model
   ranks the feasible set, the top ~24 are timed once on the first call for
   a given shape, the best few are retimed to reject single-sample noise,
   and the winner is cached in a plan dict keyed only by shape (~1.5 s once
   on the ranked row). Rectangular tiles matter (recorded: 64x56 beat
   64x64 and 56x56); sweep both axes. Do NOT autotune inside the timed
   region.

Ranking rule: measure, don't assume. Implement the cheapest high-payoff
candidate first, then re-rank by measured profile of where time actually goes
(torch profiler or a manual stage-by-stage timing breakdown). Also measure
**where the evaluator's own overhead sits**: leaderboard mode clears L2
(256 MB fill) and regenerates fresh inputs before every timed repeat, so any
per-call preparation proportional to the *operands* (e.g. re-transforming a
regenerated weight) is re-paid every repeat and can dominate an otherwise
~13-16 ms kernel's leaderboard mean. Optimizing fresh-weight preparation is
then worth real milliseconds; caching its *result* is not (see the caching
pitfall below).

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
  (e.g. rtol=atol=1e-3) looks generous. Recorded rejections: TF32 (margin
  ~343-460x tolerance), fp16 (~359x to 1e6), bf16 (~2649x), and — at the
  fine end — complex64 contraction at margins 0.55-0.68 vs a 0.30-0.33
  reference floor, i.e. numerically close but with no headroom for unseen
  private shapes. Winning candidates went the *opposite* way: fp64 (or
  carefully mixed) arithmetic with an algorithm that reduces operation
  count — faster AND numerically safer.
- When a cheap formulation is marginal (e.g. measured margin 0.74 when the
  reference alone gives 0.33), reject it: margins must hold across the whole
  shape grid and unseen seeds, not just the ranked row.
- **Per-stage precision mixing is the profitable middle ground.** Recorded
  winners shipped fp32 forward transforms widened to fp64/complex128 only
  for the dominant contraction, and an fp32 inverse transform on the last
  linear stage, keeping the added error well inside the reference's own
  floor while shaving real milliseconds. One repeat shipped an all-fp32
  pipeline (fp32 FFT + complex64 GEMM) and held margins 0.30-0.38 — at the
  reference's own error floor — but only after a 60+ shape randomized sweep
  confirmed it. The method: measure the reference's error floor per row,
  measure your candidate's margin per precision variant, and accept a
  mixed-precision variant only when its margin stays clearly below the
  floor-plus-headroom on the ranked row AND a randomized shape sweep.
  Reject any variant whose win is not measurable or whose headroom is thin
  (recorded: an fp32 variant with margin 0.55 and zero speed benefit was
  correctly not shipped; an fp32 inverse transform with margin 0.43 and
  ~1.5 ms benefit was correctly shipped; a complex64 contraction at
  0.55-0.68 with only ~1.5 ms benefit was correctly rejected).
- **The reference itself can be out of tolerance off-grid.** On some shapes
  the fp32 oracle exceeds the task tolerance against exact arithmetic
  (recorded: reference margin 1.43 on one off-grid shape in one repeat;
  1.28 on another in a later repeat, where the candidate's own margin was
  0.16). That is not your candidate's defect; do not chase it — but do note
  it so you don't misattribute an off-grid failure to your kernel.
- **Distinguish kernel bugs from oracle interference.** A candidate whose
  margin is ~1e6 with every element wrong after several clean repeats is a
  *caching* bug (see below); a mismatch confined to the largest shapes with
  sane magnitudes is *oracle-algorithm interference* from global state; a
  uniform modest margin overshoot is genuine precision error. Diagnose by
  pattern before rewriting arithmetic.
- **Re-verify correctness after every reformulation, not just timing.** A
  recorded microbenchmark that looked 4.8 ms faster contracted the wrong
  axis. Numerically plausible-but-wrong reformulations (recorded: a
  quarter-spectrum contraction that cut 17.8 -> 13.2 ms but had no correct
  reconstruction of the Hermitian symmetry) must be caught by the margin
  probe before they waste a scored attempt.
- Verify the *winning* candidate broadly: 20-30 randomized shapes beyond
  the public grid (vary channels, kernel size, batch; include non-square
  and odd-sized inputs if the task permits them) plus several seeds on the
  ranked row. Out-of-tolerance elements on unseen shapes were the observed
  failure mode of otherwise-fast candidates.

### 6. Caching and reuse discipline (leaderboard-mode traps)

Leaderboard mode regenerates seeded inputs (fresh tensors) before every timed
repeat. This creates two traps the recorded executions hit:

- **Never key a cache on `data_ptr()`.** The allocator reuses freed pointers,
  so a fresh weight at the same address silently retrieves a stale cached
  transform — correct for several repeats, then catastrophically wrong
  (margin ~1e6, every element bad). If you cache anything derived from input
  *content*, key it on `(shape, parameters, cheap content fingerprint)` —
  e.g. a strided sample of the tensor copied to host (one sync) — and treat
  "several clean repeats then one garbage output" as the signature of a
  pointer-keyed cache bug.
- **Weigh caching against its cost.** In the recorded runs, weight-spectrum
  caches with content fingerprints were *slower* than recomputing (memory
  churn, host sync), and a content-keyed cache would always miss anyway
  under fresh-weight regeneration; the shipped winners cache nothing
  input-dependent at all. Per-shape *scratch* buffers (not input content)
  are the safe form of reuse; even those measured neutral in the final
  repeats (15 217 vs 15 219 µs — not shipped, since persistent GPU state
  for no gain is pure downside). Decide by measurement, not by principle.
- Fresh-input regeneration also means per-call operand preparation is paid
  every repeat; making that preparation cheap (e.g. transforming the small
  operand in fp32, or computing it on its native small support instead of
  zero-padding to the full tile — measured 2x less traffic for the same
  spectrum) is a legitimate and measured win, unlike caching its result.

### 7. Verification discipline

- Never trust a single passing run: leaderboard mode uses different seeds and
  rechecks correctness per repeat. A candidate that passes `--repeat 3`
  locally with tight margins may fail on another seed; keep numeric margins
  comfortably inside tolerance.
- Test degenerate dimensions of the guaranteed grid (batch=1, largest
  kernel, size exactly equal to kernel size if allowed, kernel=1).
- Confirm the file passes static precheck: compiles with `py_compile`, no
  "stream" substring, size, encoding, name.
- Keep the final `submission.py` byte-stable for the last full evaluation
  (bench.py hashes it mid-run). A byte-identical resubmission of the winner
  (recorded: 15.314 / 15.328 ms, 0.09% apart) confirms the noise floor and
  guards against drift.
- When in doubt about a candidate's correctness claim, restore the last
  byte-verified snapshot rather than submitting an unvalidated edit.

### 8. Recording

Keep `results/candidate-NNN.json` (bench output) for every timed candidate,
and a short log (in your session notes, not in the submission) of: technique,
expected vs measured effect on the ranked row, and whether kept. Record the
actual device and software versions reported by bench.py's environment
section. Report the final answer as: submission path, ranked spec, measured
median latency vs the handed reference baseline. Note absolute latencies are
card-condition dependent (recorded runs were on a power/thermal-capped GPU at
300 MHz where absolute times run ~4-5x slower than a normal card); the ratio
to the same-card baseline is what is scored.

## Anti-patterns

- Do not go silent for long stretches without a scored attempt; bank verified
  improvements early (linear time weighting).
- Do not spend scored attempts on sibling variants of a route that just
  failed correctness — diagnose the failure mode first (oracle interference
  vs genuine error) and switch families if needed.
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
- Do not key any cache on `data_ptr()`; and do not assume caching is a win —
  measure it against simply recomputing.
- Do not assume sub-noise timing deltas are wins (recorded noise on
  unchanged bytes: ~0.01-0.1%).
- Do not ship persistent GPU state (scratch reuse, caches) that measured
  neutral — it adds fragility for zero gain.
- Do not polish a numerically-wrong-but-fast formulation hoping to fix it
  later; kill it at the margin probe.
- Do not assume the whole benchmark suite or other GPUs' baselines matter;
  the scored objective is the ranked row on your card.

## References

See `references/`:

- `references/evaluator-and-scoring.md` — how the evaluator, bench.py and
  scoring work in detail.
- `references/submission-rules.md` — the full static precheck rules and
  naming/format constraints with rationale.
- `references/technique-playbook.md` — the technique ladder, scheduling
  guidance, numerical-margin discipline and caching pitfalls in depth.
