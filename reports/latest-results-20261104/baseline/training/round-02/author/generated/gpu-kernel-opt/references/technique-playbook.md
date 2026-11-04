# Technique playbook and scheduling

Derived from recorded same-arm executions (stage-1 and stage-2 conv2d
history, four independent 7200s repeats on A100 GPUs). Evidence summaries
only; no task answers are encoded here.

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

## Scheduling: the first-scored-attempt gap is the biggest cost

Stage-1 repeats show ~25-30 minutes of window burned before the first scored
improvement (attempts started at ~1500-1650s). Stage-2 repeats, run with the
early-scoring rules below in the Skill, first improved at ~645s (~11 min) in
both repeats — direct evidence the rules work. Keep them:

1. First scored passing candidate by ~10-15 minutes, even a modest one.
2. Score whenever a verified candidate exists; never batch up offline work.
3. Track elapsed-vs-best-latency continuously.
4. A ~15 min end buffer for final verification of the byte-stable winner.

Note also that a full scored pipeline run is not free (~2 min in the
recorded runs). Calibrate this early and let it set your cadence: fewer,
well-verified attempts beat a pile of half-verified edits.

## Technique ladder, with measured evidence

1. **Library dispatch first.** Cheap to try; on a reference running under a
   deterministic context it can be an order of magnitude (5.96 s -> 55 ms
   measured) while staying bit-identical. It also calibrates the bench.
2. **Algorithmic substitution second.** FFT overlap-save was the winning
   family in both repeats (~200x). For structure-bearing linear operators,
   reformulate before writing custom kernels.
3. **Custom kernels (Triton/CUDA)** remain available but were not needed in
   the recorded wins; try them when the library + algorithmic routes
   plateau.
4. **Layout/fusion polish** gives the last 5-20%: `out=` GEMM writes into
   the frequency buffer, chunked kernel transforms to shrink temporaries,
   power-of-two FFT lengths with slightly widened tiles. Stage-2 measured
   wins in the same vein: a flat `reshape(...).T.contiguous()` instead of a
   4-D `permute(...).contiguous()` on complex data (6.5 ms -> 1.2 ms);
   viewing the GEMM output as `(T, T/2+1, nt, O)` and calling
   `irfftn(dim=(0,1))` so no frequency-major transpose happens at all;
   cutting whole kernels (per-call zero-fill removal, cheaper-precision
   transform of the small operand). Ask whether the consumer can consume
   the producer's natural layout via a view before writing any transpose.
5. **Parameter sweeps within the family**: measured optima beat cost models
   (model said tile 64, measured optimum 56; another repeat's model-free
   sweep picked 32/64-with-widened-tile). Sweep a handful of values; or time
   the feasible variants once per shape on first call and cache the winner
   (amortized over repeats; costs ~1-3 s once).

## Numerical-margin discipline (precision trap)

Measured facts from the recorded task (tolerance rtol=atol=1e-3):

- The fp32 reference itself consumed 0.33-0.65 of the tolerance budget
  (ranked row ~0.33; wide-channel rows up to ~0.6; stable across seeds).
- Therefore: TF32 (ratio >1 on most rows), fp16, complex64 FFT (0.74),
  fp32 im2col+GEMM (0.74) all failed or were rejected as unsafe.
- The winning move was fp64 arithmetic with a lower-operation-count
  algorithm: candidate error ~1e-15, so the margin equals the reference's
  own error — maximum speed AND maximum safety.
- Stage-2 refinement: **per-stage precision mixing**, gated per variant by
  margin probes. fp32 forward transforms (image tiles, small operand)
  widened to complex128 only for the dominant contraction shipped with error
  ~1e-11 and clear speed wins; the fp32 inverse-transform variant had an
  acceptable margin but zero measured benefit and was not shipped. TF32
  (ratio ~460), fp16 (~359), bf16 (~2649), complex64 throughout (too close
  to the floor) all stayed rejected.
- The fp32 reference itself can exceed tolerance on off-grid shapes
  (recorded: reference margin 1.43 vs exact arithmetic on one shape) — an
  off-grid failure there is not a candidate defect; do not chase it.
- Verification grid for the winner: 20-30 randomized shapes (varying
  channels, kernel, batch; non-square, odd sizes, sizes not multiple of the
  tile) plus multiple seeds on the ranked row; stage-2 winners held worst
  margins ~0.33-0.64 with zero out-of-tolerance elements.

Generalization: compute the margin ratio `max|y-ref| / (atol + rtol*|ref|)`
for EVERY candidate early; treat the reference's own error as an unavoidable
floor; only accept techniques whose added error is small relative to the
remaining headroom; and verify the winner across a wide randomized shape
grid, not just the public one.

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
- One executor's flag-setting (cudnn autotune inside the submission) sped up
  the reference's own correctness re-checks too, leaving more timing budget —
  setting submission-local backend flags can have compounding benefits, but
  never touch evaluator-visible globals.
- **Update from stage 2, superseding the previous item's optimism:** the
  same autotune flag, left set process-globally, also changed which
  algorithm the correctness oracle used on some shapes and inflated the
  oracle's own error (margin 0.33 -> 3.39 on one shape) — the candidate
  failed correctness through no fault of its own arithmetic and the flag had
  to be removed (the apparent speedup turned out to be noise anyway). Any
  process-global flag you set must be restored before returning, or scoped
  so the oracle never runs under it; the safest submission touches no
  global state at all.
