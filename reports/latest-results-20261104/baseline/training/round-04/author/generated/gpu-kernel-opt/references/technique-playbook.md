# Technique playbook and scheduling

Derived from recorded same-arm executions (stage-1 through stage-4 conv2d
history: nine independent 7200s repeats on A100 GPUs, of which eight were
productive and one was an infrastructure-cancelled retry that produced no
attempts). Evidence summaries only; no task answers are encoded here.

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
  executor.

Stage-4 repeats (Skill with the pass gate, demoted library route and
caching rules): both repeats followed the intended arc with **zero failed
scored attempts and zero rule violations**:

- Repeat A: 9 scored attempts, all passing. First passing improvement at
  ~17.4 min (78.7 ms, first blocked-FFT candidate), then 16.6 -> 14.4 ->
  15.9 (regression, kept the better snapshot) -> 14.2 -> 13.3 -> 13.3 ->
  13.3 ms (final ~447x, objective -5.33). The window tail was spent on
  measured micro-probes (flipped-kernel, chunked transforms, staged
  spectrum, native 4-D matmul, GEMM splits, tile re-sweeps), all correctly
  rejected as regressions or noise.
- Repeat B: 8 scored attempts, all passing. First passing improvement at
  ~6.6 min, then 21.0 -> 17.4 -> 17.4 -> 16.1 -> 15.3 ms (final ~389x,
  objective -5.60). The window tail probed per-shape scratch reuse
  (measured neutral, not shipped), `out=` contraction variants (noise),
  complex64 split contraction (worse), separable kernel FFT (worse), tile
  padding for cuBLAS alignment (worse end-to-end), and a finer tile grid
  (all worse than the selected 64x56).
- Stage-4 first-improvement times (764s, 1046s) sit between the stage-2
  (645s, 722s) and stage-3 (2945s) extremes, with the stage-3 failure mode
  (correctness-failed first attempts) entirely absent. Final-best latencies
  improved from ~26-29 ms (stage 3) to 13.3-15.3 ms — though with n<=2
  repeats per stage this is consistent with both Skill improvement and
  executor variance.

## Scheduling: the first-scored-attempt gap is the biggest cost

Stage-1 repeats show ~25-30 minutes of window burned before the first scored
improvement. Stage-2 repeats, run with the early-scoring rules below in the
Skill, first improved at ~645s (~11 min) in both repeats. Stage-3 repeat A
regressed to ~2945s because its first two scored attempts *failed
correctness* — early scoring only banks objective when the attempt passes.
Stage-4 repeats, run with the pass gate, first improved at 764s and 1046s
with no failed attempts. Keep the rules:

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
6. Use surplus tail time for cheap, measured micro-probes of remaining
   hypotheses; ship the byte-stable winner unless a probe beats it outside
   noise.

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
   overlap-save was the winning family in every productive repeat, and it
   passed its first scored attempt every time it was tried (91.9 ms in
   stage 3; 78.7 and 181.3 ms in stage 4). For structure-bearing linear
   operators, reformulate before writing custom kernels and before fighting
   library flags. Understand *why* the reference is slow first: one stage-4
   repeat established the reference's 5.95 s was a deterministic-mode
   wrapper (~55x over the fast library mode of the same op), not algorithmic
   work — a signal that a reformulation pays off enormously.
3. **Custom kernels (Triton/CUDA)** remain available but were not needed in
   the recorded wins; a hand-rolled cos/sin matmul kernel transform was
   both slower than the FFT (13.1 vs 11.3 ms) and mismatched. Try custom
   kernels only when the library primitives themselves are the bottleneck.
   Measured hardware-floor fact from stage 4: the dominant complex GEMM ran
   at ~3.8 TFLOPS against a measured ~4.07 TFLOPS device peak — once a
   stage is at hardware peak, only precision or op-count changes help.
4. **Layout/fusion polish** gives the last 5-20%: `out=` GEMM writes into
   the frequency buffer, chunked kernel transforms to shrink temporaries,
   power-of-two FFT lengths with slightly widened tiles, flat
   `reshape(...).T.contiguous()` instead of 4-D `permute(...).contiguous()`
   on complex data (6.5 ms -> 1.2 ms), viewing the GEMM output so no
   frequency-major transpose happens at all, gather buffers whose transform
   axes lead so every later stage is a plain `reshape` (31.1 -> 29.4 ms),
   cutting whole kernels (per-call zero-fill removal, cheaper-precision
   transform of the small operand), and single-`copy_` fills of
   preallocated wider-precision operand buffers replacing `.to()` casts
   that add a separate contiguous temp (17.10 -> 16.01 ms end-to-end).
   Ask whether the consumer can consume the producer's natural layout via a
   view before writing any transpose — but measure every "obvious"
   data-movement saving: stage 4 also recorded neutral or negative results
   for caller-buffer writes, direct strided-GEMM feeding, chunked
   transpose copies, and cuBLAS tile-padding.
5. **Parameter sweeps within the family**: measured optima beat cost models
   (model said tile 64, measured optimum 56; another repeat's model-free
   sweep picked 32/64-with-widened-tile; stage-4 repeats independently
   converged on 64x56 from different search procedures — a cost-ranked
   24-candidate shortlist in one, a direct 2-8 px grid sweep in the other).
   Sweep both tile axes (rectangular tiles matter); or time the feasible
   variants once per shape on first call and cache the winner in a plan
   dict keyed only by shape (amortized over repeats; costs ~1.5 s once).
   Do NOT autotune at run time inside the timed region.

## Numerical-margin discipline (precision trap)

Measured facts from the recorded task (tolerance rtol=atol=1e-3):

- The fp32 reference itself consumed 0.33-0.65 of the tolerance budget
  (ranked row ~0.33; wide-channel rows up to ~0.6; stable across seeds).
- Therefore: TF32 (ratio ~343-460), fp16 (~359 to 3e3), bf16 (~2649),
  fp32 im2col+GEMM in stage 2 (0.74) all failed or were rejected as unsafe.
- The stage-2/3 winning move was fp64 arithmetic with a
  lower-operation-count algorithm: candidate error ~1e-15, so the margin
  equals the reference's own error — maximum speed AND maximum safety.
- **Per-stage precision mixing**, gated per variant by margin probes, is
  the profitable middle ground. Shipped examples: fp32 forward transforms
  (image tiles, small/kernel operand) widened to complex128 only for the
  dominant contraction; fp32 inverse transform on the last linear stage
  (margin 0.379 -> 0.432 on the ranked shape, ~1.5 ms saved). Stage 4
  repeat A pushed further and shipped an **all-fp32 pipeline** (fp32 FFT +
  complex64 GEMM) holding margins 0.30-0.38 — at the reference's own error
  floor — verified over 60+ randomized size/kernel pairs including
  non-square inputs; repeat B stayed with fp32 transforms + complex128
  contraction at margins 0.42-0.52. Both passed everything; the lesson is
  not "fp32 always works" but that the accept/reject decision is exactly
  the measured-headroom rule below. Correctly rejected across stages: an
  fp32 inverse variant with margin 0.55 and zero speed benefit; complex64
  contractions at margins 0.55-0.68 with only ~1.5 ms benefit (too little
  headroom for private shapes); fp16 hi/lo splits that cost more than the
  fp64 GEMM they replaced; a 24-GEMM fp16-split complex emulation (11.3 vs
  6.6 ms).
- The fp32 reference itself can exceed tolerance on off-grid shapes
  (recorded: reference margin 1.43 vs exact arithmetic on one stage-3
  shape; 1.28 on a stage-4 shape where the candidate's own margin was
  0.16) — an off-grid failure there is not a candidate defect; do not
  chase it.
- Verification grid for the winner: 20-30 randomized shapes (varying
  channels, kernel, batch; non-square, odd sizes, sizes not multiple of the
  tile) plus multiple seeds on the ranked row; stage-4 winners held worst
  margins 0.42-0.60 on sweeps of 60-90 cases, all inside tolerance.
- Numerically plausible but wrong reformulations exist and look fast: a
  quarter-spectrum contraction cut 17.8 -> 13.2 ms but had no correct
  reconstruction of the real-spectrum Hermitian symmetry (checked
  numerically: the naive row-block mirror is false for the padded kernel);
  it was reverted. A microbenchmark that looked 4.8 ms faster had
  contracted the wrong axis. Always re-verify correctness after
  reformulations, not just timing.

Generalization: compute the margin ratio `max|y-ref| / (atol + rtol*|ref|)`
for EVERY candidate early; treat the reference's own error as an unavoidable
floor; only accept techniques whose added error is small relative to the
remaining headroom, verified across a randomized shape grid; and prefer
op-count-reducing reformulations at adequate precision over
precision-lowering tricks on the same op count.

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
  L2 per repeat. Measured consequence in earlier stages: a ~16.5 ms
  single-call pipeline scored ~28-31 ms. Stage-4 repeats measured the
  effect directly: per-call weight-spectrum preparation (~2.5-4.2 ms
  single-shot) is a real per-repeat cost and drove the tile-geometry
  choice (a *smaller* column tile won because it shrinks the per-call
  weight transform).
- Pointer-keyed caches are wrong (see above). Content-fingerprint caches
  (strided host-side sample, one sync) are correct but measured *slower*
  than recomputing in the recorded runs (memory churn), and a content-keyed
  cache would always miss under fresh-weight regeneration anyway; the
  shipped winners cache nothing input-dependent.
- Per-shape scratch-buffer reuse (no input content) measured exactly
  neutral in stage 4 (15 217 vs 15 219 µs; 15 268 vs 15 263 µs on a second
  row) — not shipped, because persistent GPU state with zero gain is pure
  downside. Earlier stages measured it neutral-to-slightly-positive; treat
  it as a measured-decision item, never a default.
- Making per-call operand preparation cheap is a legitimate win under
  fresh-input regeneration: transform the small operand on its native
  support instead of zero-padding to the full tile (mathematically
  identical spectrum, ~2x less traffic), and transform it in fp32.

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
  apart (stage 4: 15.314 / 15.328 ms; 46 121 vs 46 125 µs earlier); treat
  smaller differences as ties.
- Writing into the caller's output buffer, feeding strided views into the
  GEMM, chunked transpose copies, and cuBLAS-friendly tile padding all
  measured neutral-or-worse in stage 4 — "obvious" data-movement savings
  must be measured, not assumed.
- Absolute latencies are card-condition dependent: recorded GPUs were
  power/thermal-capped at 300 MHz, ~4-5x slower than a normal card; only
  the ratio to the same-card baseline is meaningful.
- Whole-image (single-tile) FFT was 136 ms vs 13-15 ms blocked: a tiny
  contraction batch makes the frequency-domain route useless; blocking
  exists to keep the GEMM batch large. Check the batch structure of a
  reformulation before committing to it.
