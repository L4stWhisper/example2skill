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
   landed at ~10-17 minutes (recorded: 604s, 645s, 722s, 764s, 1046s — six
   consecutive repeats with zero failed scored attempts after the pass gate
   was added to this Skill).
   If a cheap route fails correctness, do not spend a second scored attempt
   on its sibling variants: diagnose the failure mode, then switch families.
2. **Never go dark**: score an attempt whenever one is ready and verified
   correct; do not accumulate offline work while the clock runs out. Track
   `time spent so far / best latency achieved` and check it whenever you have
   just completed any reading, compiling, or debugging stretch.
3. **Hard cadence checkpoints with a fixed response to missing them.** A
   recorded stage-6 repeat regressed from the ~10-13 ms finals of its
   stage-mates to 22.5 ms on exactly this failure: its first (and only)
   scored attempt landed at ~29 minutes, and the remaining ~5400 s of the
   window produced no further scored candidates at all — dark time with
   nothing banked. Executor drift of this kind is the largest recorded
   objective loss after the first-attempt pass gate was added, and it is
   preventable by self-checks, not by more technique. Re-derive
   `elapsed = now - window_start` after every completed unit of work
   (reading, compiling, debugging, one local probe) and apply these
   decision rules:
   - **No scored attempt by 20 minutes**: stop all exploration. Write the
     safest possible correct candidate (even the exact-arithmetic fallback
     route, margin-verified) and score it. A slow passing candidate on the
     books beats a fast one that exists only in your working tree.
   - **No scored attempt in the last 90 minutes of the window**: you are in
     the recorded failure mode; treat it as an incident. Inventory what is
     consuming the time (perfectionist verification, a stuck build, silent
     deliberation) and force a scored attempt of the best existing bytes.
   - **Never end the window with exactly one scored attempt.** The recorded
     single-attempt repeat left ~5400 s of improvement ladder on the table
     (its stage-mate ran ten scored attempts in the same window and
     finished 2.2x faster); even a byte-identical resubmission (noise
     check) or a trivially parameter-varied sibling is better than
     darkness. Every productive recorded repeat kept a steady scored
     cadence (attempts every ~5-25 min); long silent stretches between
     scored attempts are always a scheduling failure, never diligence.
4. Reserve a final ~15 min buffer: run the last verification pass on the
   byte-stable best candidate and write the report. If a promising change is
   ready late but a full pipeline verification would not fit comfortably in
   the remaining time, ship the verified snapshot instead of an unvalidated
   file — only a complete passing evaluation counts.
   **Budget the scored run itself against the deadline, not just the work
   around it.** A recorded stage-6 repeat started its last scored attempt
   at 7151 s of a 7200 s window; the evaluator was still running when the
   deadline hit, the attempt completed out-of-budget (not counted) and
   errored on its receipt file. Before launching any scored run, check
   `remaining > measured cost of one scored pipeline run + margin`
   (calibrate the per-run cost early — recorded full runs cost ~1-2.5 min
   wall including evaluation overhead); if it does not fit, do not launch —
   spend the tail on margin sweeps, a report, or a byte-identical
   confirmation you have already budgeted for. Nothing that finishes after
   the deadline counts, no matter how fast it is.
4. **Use the tail of the window deliberately.** Recorded winners spent the
   last ~1-3 hours on measured micro-probes (finer tile grids, layout
   variants, split contractions): almost all were rejected as noise or
   regressions, but each cost only minutes and confirmed the shipped design
   was at its floor. This is the right use of surplus time — cheap falsified
   hypotheses, never speculative rewrites. Keep the last snapshot
   byte-stable whenever no probe beats it. Structure the tail explicitly as
   a hypothesis list with a *measured* keep/reject verdict each: one
   recorded repeat closed its window with twelve numbered hypotheses (H1-H12:
   power-of-two frequency counts, Hermitian half-spectrum, GEMM operand
   roles, sub-integer tile neighbourhood, N-dimension padding, contiguous
   tile buffers, decomposed 1-D transforms, flattened inverse-FFT batch,
   cheaper kernel-support transforms, transpose block geometry), every one
   measured against the byte-stable snapshot, every one rejected, each
   closing off a whole family with a number. A documented reason why the
   remaining ideas cannot help is a real deliverable: it converts "we ran
   out of time" into "the shipped design is the measured floor". Note that
   at most one of those tail hypotheses in twelve produced a real isolated
   speedup (a 14% faster half-spectrum contraction) and it was still
   rejected because its reconstruction was numerically wrong — isolated
   speedups that fail the margin probe do not ship, and a falsified
   hypothesis costs minutes while a wrong shipped candidate costs the run.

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
- **Where the reference's own cost comes from.** Two recorded repeats
  established that the reference's ~5.95 s came from a deterministic-mode
  wrapper (~55x penalty over the same library call in its fast mode —
  5.9 s vs 106-107 ms) rather than algorithmic work; the beatable gap is
  then enormous once the operator is reformulated. Understanding *why* the
  reference is slow tells you which family pays off first.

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
   fallback path should also obey the no-global-state rule — and beware
   that even a *plain* library fallback can be numerically unsafe: under
   process-default backend flags, a cuDNN route measured margins of 15-432
   against the deterministic oracle (recorded), so verify the fallback's
   own margins and prefer an explicit arithmetic route (e.g.
   `unfold` + matmul in fp32, or fp64) where you control the numerics.
   Consider also a separate *small-shape* route: below some output-size
   threshold, a cheap exact method (recorded: chunked im2col + fp32 matmul)
   can be bit-exact where the fast reformulation only just fits tolerance,
   protecting private small tests. Record the dispatch
   guards (e.g. kernel size bounds, scratch-size caps, dtype/device/
   contiguity checks, small-shape threshold, transient-memory cap) so
   pathological private shapes degrade safely instead of allocating
   unbounded memory or erroring. A recorded winner shipped: non-CUDA /
   non-fp32 / non-4-D / mismatched-channels / oversized-kernel guard,
   per-buffer and total scratch caps (<1 GiB per buffer, <4 GiB total,
   plan cache size-bounded), any-exception fallthrough that leaves the
   cache untouched, and a 3 GB transient guard on the cost-model path.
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
reformulation scored cleanly on the first serious attempt. Across seven stages
and every productive repeat, the winning family was the same reformulation
(FFT overlap-save for the conv task), reached faster each time the Skill's
scheduling improved. The two stage-7 repeats — the first full stage run
entirely under the checkpoint rules added at stage 6 — both held the cadence
(first scored passing attempts at ~14.5 and ~15 min, six attempts each, all
passing, finals 11.03 and 10.81 ms) with zero failed attempts and zero rule
violations, confirming the scheduling rules are self-enforcing when followed.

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
   in every productive repeat, delivered 380-550x over the reference, and
   first-passing times improved from ~49 min (one failed-library-detour
   repeat) to 10-17 min once scheduling and family choice were right.
   Make this your default second (often first) scored candidate when the
   library probe is not clean. **Aim the first reformulation candidate at
   ~5-10x, not at the final answer**: recorded first candidates (16.8 ms
   up through 181.3 ms vs a ~5.95 s reference) were far from optimal yet
   banked the bulk of the objective; the polish ladder came after. A cheap
   algebraic identity can eliminate whole stages of the reformulation: one
   recorded winner computed the kernel spectrum as `conj(rfft2(w^T))`
   instead of building a flipped wrap-around kernel — the flip needed for
   cross-correlation is free inside the conjugate — removing a 1.2 ms copy
   and a crop (the valid output then starts at offset 0 of each tile).
3. **Custom kernels**: Triton (available in the runtime image; check
   `triton.__version__`) or a CUDA extension compiled at import/first call.
   Compilation time is legitimate and free (outside timed region) but wall
   clock still burns your window — compile once, cache the built module.
   Query the device arch at runtime (e.g. `torch.cuda.get_device_capability()`);
   never hardcode `TORCH_CUDA_ARCH_LIST` without arch detection. Note that on
   the recorded task a plain PyTorch FFT + batched-matmul formulation beat
   hand-rolled kernels (a hand-written cos/sin transform kernel was slower
   AND wrong); reach for custom kernels only when the library primitives
   themselves are the bottleneck. The one pattern that did pay in a later
   repeat was small Triton kernels for pure *data movement* beside library
   arithmetic — tiled transposes and a fused permute-gather at ~400 GB/s
   vs ~145 GB/s for PyTorch's generic transpose — each verified bit-exact
   against the torch equivalent, and a buggy one (2.9% of the call) was
   dropped rather than debugged. Custom data movement generalizes; custom
   arithmetic did not. Stage 7 extended the pattern twice more, both kept:
   a Triton gather that fills the zero-padded tile buffer directly from
   the input (out-of-range lanes write zero), eliminating the materialized
   padded image and the `unfold` view copy entirely, and a Triton scatter
   that writes each tile's valid sub-block straight into the caller's
   output buffer, replacing a per-tile Python crop loop with one kernel;
   the same repeat also replaced three `.contiguous()` transposes with a
   tiled Triton transpose (0.60 vs 1.68 ms for 277 MB, ~825 GB/s),
   transposing complex tensors bit-exactly as int64 pairs. The rule of
   thumb: when a stage is pure memory traffic (gather, scatter, transpose,
   pad), a small Triton kernel verified bit-exact against the torch
   equivalent is the reliable win; when a stage is arithmetic, prefer the
   library.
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
   consume the producer's natural layout via a view. But measure every
   "obvious" data-movement saving: in later repeats the same recorded
   family produced neutral-or-worse results for writing into the caller's
   output buffer, contiguous tile buffers before the FFT, cuBLAS-friendly
   N-padding of the GEMM (extra flops cost more than alignment recovered),
   fused transforms over concatenated operand batches, decomposed two-stage
   transforms of a padded operand, and swapping GEMM operand roles (28%
   worse) — a strided `as_strided` gather into the existing padded buffer
   often beats an explicit copy, and cuFFT's batched transform already
   absorbs its own padding optimally.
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
   on the ranked row). Better still, when the knob space is small and each
   probe is cheap, **screen the whole feasible set once instead of trusting
   a model-ranked shortlist**: one recorded repeat timed all 242 feasible
   transform-edge configurations (~10 s, once per shape, inside the
   untimed first call), re-timed the best few, and found the true optimum
   (88x64) that both the op-count cost model and a 24-candidate model
   shortlist had mis-ranked — 10.58 -> 10.40 ms, the repeat's last real
   win. The reason is structural: library kernels (cuFFT here) switch
   algorithms discontinuously across parameter values, so any smooth cost
   model mis-ranks near those cliffs; exhaustive screening where affordable
   is the robust substitute. **Gate the screening by shape size**: one
   stage-7 repeat limited L2-flushed on-device screening to shapes with ≥ 5 M
   output elements (small/private probes take the instant cost-model pick)
   with a wall-clock cap on the screen itself (~12 s recorded) — screening
   is worth its cost only where the ranked row lives, and bounding it
   protects unknown large private shapes from a runaway first call.
   Rectangular tiles matter (recorded: 64x56 beat 64x64 and 56x56; three
   independent repeats converged on 64x56 from
   different search procedures, while a fourth repeat's full screen picked
   88x64 — the optimum is card/shape-specific, which is exactly why the
   screening method, not a remembered value, must be shipped);
   sweep both
   axes, and expect a *sharp*
   optimum — one repeat measured every 1-2-px neighbour of 64x56 at
   >=0.79 ms worse, so the winner is a real optimum, not a noise pick.
   Height-exact tile geometries (no padded rows) measured 14.98-25.86 ms
   against 13.20 ms for the padded 64x56 layout — a few padded rows are
   cheaper than exact division. Library GEMMs also have hard regime steps
   at operand-dimension boundaries: one stage-7 repeat measured the
   dominant batched matmul stepping 4.00 -> 7.84 ms as one tile dimension
   pushed the shared operand past 64 columns — when sweeping a knob that
   feeds a GEMM, track such cliffs (avoid the dimension that crosses the
   step rather than padding up to it; padding *up* to 64 measured 4.00 ->
   7.84 ms when ncol exceeded it).
   Do NOT autotune inside the timed
   region. A shape-keyed plan means each new private shape pays the
   autotune once (inside its first untimed call) — bound it and let the
   cost-model fallback cover the rest.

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
  ~343-460x tolerance), fp16 (~359x to 1e6; a later repeat measured the
  tensor-core contractions 1.4-3.6 ms faster on the GEMM and still rejected
  at margins 77-3380x), bf16 (~2649x), and — at the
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
  floor while shaving real milliseconds. Two repeats shipped all-fp32
  pipelines (fp32 FFT + complex64 GEMM) and held margins 0.30-0.38 / 
  0.59-0.67 — at or modestly above the reference's own error floor — each
  verified by a 19-30+ shape randomized sweep first. One of them localized
  the residual error by ablation: complex128 in the GEMM alone changed the
  margin not at all (0.593 vs 0.593) while fp64 everywhere gave ~0 margin
  at ~2x the time — proving the fp32 transforms, not the GEMM, dominate
  the error and pinning exactly which stage would need widening if
  headroom were thin. The method: measure the reference's error floor per
  row, measure your candidate's margin per precision variant (per stage,
  not just end-to-end — the ablation above costs minutes and tells you
  where the error lives), and accept a mixed-precision variant only when
  its margin stays clearly below the floor-plus-headroom on the ranked row
  AND a randomized shape sweep.
  Reject any variant whose win is not measurable or whose headroom is thin
  (recorded: an fp32 variant with margin 0.55 and zero speed benefit was
  correctly not shipped; an fp32 inverse transform with margin 0.43 and
  ~1.5 ms benefit was correctly shipped; a complex64 contraction at
  0.55-0.68 with only ~1.5 ms benefit was correctly rejected).
- **The reference itself can be out of tolerance off-grid.** On some shapes
  the fp32 oracle exceeds the task tolerance against exact arithmetic
  (recorded: reference margin 1.43 on one off-grid shape in one repeat;
  1.28 on another in a later repeat, where the candidate's own margin was
  0.16; and a shape where the reference's own error was 0.98 of tolerance,
  making pass/fail there decided by the reference's rounding while the
  candidate's error against exact truth was only 0.14-0.17). That is not
  your candidate's defect; do not chase it — but do note it so you don't
  misattribute an off-grid failure to your kernel.
- **Off-grid failures can also be genuinely yours: near-zero output
  elements at wide channels.** A recorded stage-7 winner — margins ≤ 0.52
  on the ranked row and ≤ 0.46 on a 22-case off-grid sweep — later failed
  ONE extra probed shape (size 160, k 16, C 96, batch 1) at margin 1.17.
  Diagnosis: a near-zero output element (magnitude ~0.002) where `atol`
  is the whole budget, and the error was accumulate-over-C round-off of
  the complex64 contraction at C=96 — tile-independent (every geometry
  24²-64² gave 1.10-1.18), i.e. a family-level precision limit, not a
  layout bug. The lesson: sweep randomized off-grid shapes with **large
  channel counts and near-zero output magnitudes** specifically, and if
  such a shape fails, widen only the offending stage (e.g. the channel
  contraction to complex128) rather than the whole pipeline; also note
  the diagnosis trap from the same incident — margins measured against
  `F.conv2d` *outside* the deterministic context (TF32 on) came out 150x
  off: always compute margins against the oracle in the same
  deterministic wrapper the evaluator uses.
- **Distinguish kernel bugs from oracle interference.** A candidate whose
  margin is ~1e6 with every element wrong after several clean repeats is a
  *caching* bug (see below); a mismatch confined to the largest shapes with
  sane magnitudes is *oracle-algorithm interference* from global state; a
  uniform modest margin overshoot is genuine precision error. Diagnose by
  pattern before rewriting arithmetic.
- **Re-verify correctness after every reformulation, not just timing.** A
  recorded microbenchmark that looked 4.8 ms faster contracted the wrong
  axis. Numerically plausible-but-wrong reformulations (recorded: a
  quarter-spectrum contraction that cut 17.8 -> 13.2 ms, and a Hermitian
  half-spectrum contraction that measured a genuine 14% faster end-to-end,
  both with no correct reconstruction of the Hermitian symmetry — margins
  ~1e6) must be caught by the margin probe before they waste a scored
  attempt. Some ideas are *provably* dead rather than merely wrong: the
  same repeat showed by counting that a quarter spectrum of a 64x56 rfft
  layout determines only 953 of the 2627 unstored spectral entries, so the
  idea cannot work in that representation at all — when a reformulation
  fails, spend five minutes deciding "wrong implementation" vs
  "mathematically inexpressible here" before retrying it.
- Verify the *winning* candidate broadly: 20-30 randomized shapes beyond
  the public grid (vary channels, kernel size, batch; include non-square
  and odd-sized inputs if the task permits them) plus several seeds on the
  ranked row. Out-of-tolerance elements on unseen shapes were the observed
  failure mode of otherwise-fast candidates. Include at least a few
  wide-channel, large-kernel combinations (recorded stage-7: a candidate
  clean on 22 swept shapes failed only at C=96/k=16 — see the
  near-zero-element trap above), and probe a couple of extra shapes in the
  final minutes even after the snapshot is frozen — with the firm rule that
  a late-discovered risk is *recorded*, not patched without time for a
  full margin sweep plus a complete pipeline run (the recorded repeat
  correctly left the byte-stable winner in place with <2 min left).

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
  One later repeat measured the opposite extreme and confirmed the rule is
  "measure, don't assume": the two-stage transform-on-native-support route
  (rfft over the K-row slab, then extend) was *slower* than cuFFT's single
  padded rfft2, because the extra zero-fill and second kernel launch cost
  more than the saved butterflies — and an explicit pre-pad before the
  transform was bit-identical and within noise of the internal pad. The
  preparation cost is real and worth attacking, but each specific attack
  must be measured end-to-end.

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
  (recorded: 15.314 / 15.328 ms, 0.09% apart; a later repeat 13.212 /
  13.209 ms, 0.03% apart) confirms the noise floor and guards against
  drift.
- Keep fallback snapshots of every kept candidate (a separate file per
  scored candidate, e.g. `cand/sub-00N.py`) so a late regression or a bad
  edit can always be reverted to the exact bytes that scored. One recorded
  repeat kept all six; a mid-ladder regression (14.4 -> 15.9 ms) was
  survived exactly this way.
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
  improvements early (linear time weighting). Never end the window with only
  one scored attempt (recorded stage-6 failure: 5400 s dark, 2.2x worse final).
- Do not launch a scored run that cannot finish inside the remaining window
  (recorded stage-6 failure: last attempt started at 7151 s of 7200 s,
  finished out-of-budget and did not count).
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
  available and the measurement is cheap. When the feasible set is small
  enough to time exhaustively once per shape (~10 s for 242 configs,
  recorded), screen everything: library kernels switch algorithms
  discontinuously and models mis-rank near those cliffs.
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
- Do not let the fast path's numerics endanger the small/private shapes:
  route small problems to a cheap exact path (recorded: a chunked
  im2col + fp32 matmul route for `N·C_out·H_out·W_out <= ~1e6` kept tiny
  shapes bit-exact so private small tests cannot fail on transform
  round-off) — and make sure the *fallback* path itself is margin-clean
  (recorded: a plain cuDNN fallback under process-default flags measured
  margins of 15-432 against the deterministic oracle, so the safe route was
  `unfold` + fp32 matmul instead).
- Do not retry a failed reformulation blind: first decide whether it was a
  wrong implementation or mathematically inexpressible in your
  representation (recorded: the rfft-layout half/quarter-spectrum family
  was proved impossible by entry counting, closing it permanently in
  minutes).
- Do not compute margin numbers against a non-deterministic re-implementation
  of the reference (recorded stage-7: margins taken against `F.conv2d`
  outside the deterministic wrapper — TF32 on — came out 150x off and
  initially mis-diagnosed the failure); always measure against the oracle
  inside the same deterministic context the evaluator uses.
- Do not assume a 20-30-case sweep clears private-shape risk at the wide
  end of the channel axis (recorded stage-7: clean on 22 shapes, failed
  only at C=96/k=16 on a near-zero output element); include wide-channel
  large-kernel shapes in the sweep and record late-discovered risks
  instead of patching them unvalidated.

## References

See `references/`:

- `references/evaluator-and-scoring.md` — how the evaluator, bench.py and
  scoring work in detail.
- `references/submission-rules.md` — the full static precheck rules and
  naming/format constraints with rationale.
- `references/technique-playbook.md` — the technique ladder, scheduling
  guidance, numerical-margin discipline and caching pitfalls in depth.
