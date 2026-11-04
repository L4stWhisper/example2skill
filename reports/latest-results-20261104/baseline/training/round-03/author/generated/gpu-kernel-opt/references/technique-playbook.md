# Technique playbook and scheduling

Derived from recorded same-arm executions (stage-1 through stage-3 conv2d
history, seven independent 7200s repeats on A100 GPUs, one of which was an
infrastructure-cancelled retry episode that produced no attempts). Evidence
summaries only; no task answers are encoded here.

## What the recorded executions actually did

Stage-1 repeats (Skill without scheduling guidance):

- Repeat A: 3 scored attempts. Library-dispatch candidate scored at ~30 min
  (5.96 s -> 55 ms), FFT-fp64 candidate at ~105 min (36 ms), final adaptive
  tile sweep at ~114 min (28.9 ms).
- Repeat B: 6 scored attempts. First scored at ~27 min (1.03 s, fp64
  im2col+GEMM), then a steady climb through 1-D FFT (84 ms), 2-D
  overlap-save (30.7 ms), per-chunk kernel transform (27.4 ms), GEMM `out=`
  fusion (26.7 ms), power-of-two FFT length + widened tile (25.8 ms).

Stage-2 repeats (Skill with early-scoring and margin-gate guidance): first
scored improvement at ~11 min in both repeats (vs ~27-30 min in stage 1),
then 6-7 scored attempts climbing from 55 ms to ~17 ms — ~350x over the
reference; combined log-objective improved from about -4.2 to -5.4. Same
winning family (FFT overlap-save, fp64 contraction, plain-library fallback),
reached faster and polished further with per-stage precision mixing and
layout views.

Stage-3 repeats (Skill with the oracle-interference warning added):

- Repeat A: 18 scored attempts, final 28.4 ms (~210x, objective -4.16), but
  the first *passing* improvement landed at ~49 min — the two cheapest
  "library dispatch first" attempts (channels_last + cudnn.benchmark, then a
  flag-scoped variant) both failed correctness via oracle-algorithm
  interference (see below). After the pivot to FFT overlap-save, every
  scored attempt passed, and the second half of the window produced a clean
  ladder: 91.9 ms -> 37.7 -> 34.5 (complex bmm) -> 31.1 (fp32 kernel prep +
  fp64 contraction) -> 29.4 (tile-last layout) -> 28.4 ms (fp32 inverse
  transform).
- Repeat B (retry episode after an infrastructure transport failure): no
  scored attempts at all; the run fell back to the reference wrapper. Treat
  this as infrastructure variance, not Skill evidence — but note that the
  retry episode produced *zero* attempts in a full window, which the
  scheduling rules below are designed to make impossible for a live
  executor (a first scored candidate by minute 10-15 requires starting
  candidate work immediately, before any long reading phase).

## Scheduling: the first-scored-attempt gap is the biggest cost

Stage-1 repeats show ~25-30 minutes of window burned before the first scored
improvement. Stage-2 repeats, run with the early-scoring rules below in the
Skill, first improved at ~645s (~11 min) in both repeats. Stage-3 repeat A
regressed to ~2945s because its first two scored attempts *failed
correctness* — early scoring only banks objective when the attempt passes.
Keep the rules, and add the pass gate:

1. First scored PASSING candidate by ~10-15 minutes, even a modest one. If
   your cheap first idea fails correctness, do not score its sibling
   variants; diagnose and switch families (stage-3: two failed
   library-dispatch attempts cost ~35 min before the FFT route passed on
   its first try).
2. Score whenever a verified candidate exists; never batch up offline work.
3. Track elapsed-vs-best-latency continuously.
4. A ~15 min end buffer for final verification of the byte-stable winner.
5. A full scored pipeline run is not free (~2 min in the recorded runs).
   Calibrate this early and let it set your cadence: fewer, well-verified
   attempts beat a pile of half-verified edits.

## Technique ladder, with measured evidence

1. **Cheap library probe — gated.** A memory-format-only variant (no global
   flags) is worth a single-shot timing and an in-process margin probe
   before scoring. In stage 1 this route was the big free win (5.96 s -> 55
   ms); in stage 3 the same route with `cudnn.benchmark=True` failed
   correctness twice — set, restored, and even scoped with
   `torch.backends.cudnn.flags(...)` — because the flag changed the
   *oracle's* algorithm choice (its margin vs fixed truth rose 0.33 -> 4.36)
   even though the candidate's own arithmetic was bit-identical to the
   reference. If the fast library variant needs global flags, skip to 2.
2. **Algorithmic substitution — the reliable first scored win.** FFT
   overlap-save was the winning family in every productive repeat (~200x),
   and in stage 3 it passed its first scored attempt (91.9 ms) and every
   attempt after it. For structure-bearing linear operators, reformulate
   before writing custom kernels and before fighting library flags.
3. **Custom kernels (Triton/CUDA)** remain available but were not needed in
   the recorded wins; a hand-rolled cos/sin matmul kernel transform was
   both slower than the FFT (13.1 vs 11.3 ms) and mismatched. Try custom
   kernels only when the library primitives themselves are the bottleneck.
4. **Layout/fusion polish** gives the last 5-20%: `out=` GEMM writes into
   the frequency buffer, chunked kernel transforms to shrink temporaries,
   power-of-two FFT lengths with slightly widened tiles, flat
   `reshape(...).T.contiguous()` instead of 4-D `permute(...).contiguous()`
   on complex data (6.5 ms -> 1.2 ms), viewing the GEMM output so no
   frequency-major transpose happens at all, gather buffers whose transform
   axes lead so every later stage is a plain `reshape` (31.1 -> 29.4 ms),
   cutting whole kernels (per-call zero-fill removal, cheaper-precision
   transform of the small operand). Ask whether the consumer can consume
   the producer's natural layout via a view before writing any transpose.
5. **Parameter sweeps within the family**: measured optima beat cost models
   (model said tile 64, measured optimum 56; another repeat's model-free
   sweep picked 32/64-with-widened-tile; stage 3 swept the window length
   40...256 and 56 won on fresh-weight timing). Sweep a handful of values;
   or time the feasible variants once per shape on first call and cache the
   winner (amortized over repeats; costs ~1-3 s once). Do NOT autotune at
   run time inside the timed region.

## Numerical-margin discipline (precision trap)

Measured facts from the recorded task (tolerance rtol=atol=1e-3):

- The fp32 reference itself consumed 0.33-0.65 of the tolerance budget
  (ranked row ~0.33; wide-channel rows up to ~0.6; stable across seeds).
- Therefore: TF32 (ratio ~460), fp16 (~359), bf16 (~2649), complex64 FFT
  (0.74), fp32 im2col+GEMM (0.74) all failed or were rejected as unsafe.
- The winning move was fp64 arithmetic with a lower-operation-count
  algorithm: candidate error ~1e-15, so the margin equals the reference's
  own error — maximum speed AND maximum safety.
- **Per-stage precision mixing**, gated per variant by margin probes, is
  the profitable middle ground. Shipped examples: fp32 forward transforms
  (image tiles, small/kernel operand) widened to complex128 only for the
  dominant contraction (error ~1e-11, real ms saved); fp32 inverse transform
  on the last linear stage (margin 0.379 -> 0.432 on the ranked shape, all
  public rows 0.01-0.43, ~1.5 ms saved). Correctly rejected: an fp32
  inverse variant with margin 0.55 and zero speed benefit; a complex64
  contraction at margin 0.589; fp32 data-path transforms at 0.52-0.58 with
  only ~15% speedup and doubled risk on unseen shapes.
- The fp32 reference itself can exceed tolerance on off-grid shapes
  (recorded: reference margin 1.43 vs exact arithmetic on one shape) — an
  off-grid failure there is not a candidate defect; do not chase it.
- Verification grid for the winner: 20-30 randomized shapes (varying
  channels, kernel, batch; non-square, odd sizes, sizes not multiple of the
  tile) plus multiple seeds on the ranked row; stage-3's winner held worst
  margin 0.078 on a 90-case systematic sweep plus a 40-case randomized
  sweep, and 0.56 on a deliberate kernel-above-window edge case — all
  inside tolerance.

Generalization: compute the margin ratio `max|y-ref| / (atol + rtol*|ref|)`
for EVERY candidate early; treat the reference's own error as an unavoidable
floor; only accept techniques whose added error is small relative to the
remaining headroom; and verify the winner across a wide randomized shape
grid, not just the public one.

## Failure diagnosis by symptom

- Mismatch only on the largest shapes, magnitudes sane, candidate
  arithmetic verified exact: **oracle-algorithm interference** from
  process-global backend state you (or a flag you set) introduced. Remove
  the flag route entirely; scoping/restoring does not reliably help.
- Several clean repeats then a fully wrong output (margin ~1e6, every
  element bad): **stale cache**, almost always a `data_ptr()` key colliding
  after the allocator reuses a freed pointer on regenerated inputs. Key on
  content, or cache nothing input-dependent.
- Uniform modest margin overshoot: genuine precision error — gate with a
  margin probe, raise precision on the offending stage only.
- Off-grid-only failure where the reference itself is out of tolerance vs
  exact arithmetic: not your defect; note and move on.

## Caching and reuse (leaderboard-mode facts)

- Leaderboard mode regenerates seeded inputs before every timed repeat and
  re-checks correctness after each one; the evaluator also clears 256 MB of
  L2 per repeat. Measured consequence: a ~16.5 ms single-call pipeline
  scores ~28-31 ms, and a ~1 ms weight-preparation step costs ~13 ms in
  leaderboard mode because it is re-run per fresh weight.
- Pointer-keyed caches are wrong (see above). Content-fingerprint caches
  (strided host-side sample, one sync) are correct but measured *slower*
  than recomputing in the recorded runs (memory churn); the shipped winner
  caches nothing input-dependent.
- Per-shape scratch-buffer reuse (no input content) measured neutral to
  slightly positive (~0.1 ms); it is the safe form of reuse and the best
  remaining lead if a search is resumed.
- Making per-call operand preparation cheap (fp32 transform of the small
  operand) is a legitimate win under fresh-input regeneration, unlike
  caching its result.

## Pitfalls observed

- Wasted hours tuning reduced-precision variants that were always going to
  fail tolerance — gate precision work behind a margin probe.
- A microbenchmark that looked 4.8 ms was mathematically wrong (contracted
  the wrong axis); always re-verify correctness after reformulations, not
  just timing.
- Unvalidated last-minute improvements must not replace a byte-verified
  snapshot — only complete passing evaluations count.
- Cost models mispredict discrete-knob optima by enough to matter (5-10%);
  measure.
- Backend-flag routes inside the submission are a trap even when scoped:
  stage 2 saw the autotune flag inflate oracle error (0.33 -> 3.39); stage 3
  saw set, restored AND `cudnn.flags(...)`-scoped variants all fail the same
  way (0.33 -> 4.36). Touch no global backend state; avoid library paths
  whose speed depends on it.
- Sub-noise deltas are not wins: byte-identical reruns measured 0.01-0.1%
  apart; treat smaller differences as ties.
- Writing into the caller's output buffer measured neutral; a direct padded
  gather (no intermediate padded image) measured slower — "obvious" data-
  movement savings must be measured, not assumed.
