# Technique playbook and scheduling

Derived from recorded same-arm executions (stage-1 through stage-7 conv2d
history: fifteen independent 7200s repeats on A100 GPUs, of which fourteen were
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

Stage-5 repeats (Skill with stage-4's tail guidance, fallback-guard detail
and updated precision data) — both again with zero failed scored attempts:

- Repeat A: 7 scored attempts, all passing. First passing improvement at
  ~10 min (16.77 ms, first FFT overlap-save candidate), then 13.11 ->
  12.20 -> 11.58 -> 11.23 -> 11.00 -> 10.81 ms (final ~552x, objective
  -5.96). The rest of the window ran twelve numbered hypotheses (H1-H12)
  against the byte-stable snapshot, all measured, all rejected — closing
  the tile grid (power-of-two nfreq, sub-integer neighbourhood, exact-
  height geometries), GEMM orientation and N-padding, operand layouts,
  FFT decompositions, kernel-support transforms and transpose geometry,
  each with a number.
- Repeat B: 6 scored attempts, all passing. First scored candidate ~12 min
  (16.78 ms), then 13.74 -> 13.72 -> 13.25 -> 13.21 -> 13.21 ms (the last
  a byte-identical noise-floor confirmation; final ~450x). ~20 in-budget
  measured variants rejected. Two structural findings: the quarter-spectrum
  contraction was *proved* impossible on an rfft layout by entry counting
  (a 64x56 quarter spectrum determines only 953 of the 2627 unstored
  entries), and the fallback route itself was margin-audited — a plain
  cuDNN fallback under process-default flags measured margins 15-432
  against the deterministic oracle, so it was replaced by unfold + fp32
  matmul at margins <=0.12. Small problems were routed to a chunked
  im2col + matmul path so private small shapes stay bit-exact.
- Stage-5 first-improvement times (604s, ~12 min) match the stage-2/4
  band; final bests 10.8-13.2 ms continue the stage trend (26-29 ->
  13.3-15.3 -> 10.8-13.2 ms). Same n<=2 caveat: mechanism, not causal
  attribution.

Stage-6 repeats (Skill with stage-5's numbered-hypothesis tail and
fallback-guard detail) — the technique content held (same winning family,
first candidates 146.4 ms and 16.8 ms, both passing), but the two repeats
diverged on schedule:

- Repeat A: 10 counted scored attempts, all passing. First passing
  improvement ~14 min (146.4 ms), ladder 12.07 -> 11.03 -> 10.60 -> ...
  -> 10.37 ms, final 10.365 ms (~575x, objective -5.59, normalized AUC
  0.126). The tail ran a hypothesis ladder to H21 (recorded rejections:
  channels_last cuDNN at margin 432, tile-major GEMM layouts, Triton
  TF32/bf16 complex GEMMs at rel err 8.6e-4 / 6.1e-3, cost-model-only
  tile choice 15-20% slower, merged batched rfft2 neutral, half-spectrum
  contraction proved inexpressible) plus full-edge screening (242 configs
  -> 88x64, the last real win) and a Triton transpose-block retune
  (32x128, 10.40 -> 10.37 ms). An eleventh attempt launched at 7151 s
  finished out-of-budget and did not count (deadline rule below).
- Repeat B: 1 scored attempt in the whole window. Started ~29 min (16.8
  ms, passing — same family as every productive first candidate), then
  ~5400 s with no further scored candidates. Final 22.47 ms (objective
  -4.88, normalized AUC 0.253). No technical failure is recorded anywhere
  in its artifacts; the window was simply not used after the first
  attempt. This is the recorded cost of cadence drift: 2.2x worse final
  latency and ~0.7 nats of combined objective versus the identical Skill
  on the identical task.

Stage-7 repeats (first stage run entirely under the stage-6 checkpoint
rules) — both repeats held the cadence, with zero failed scored attempts
and zero rule violations:

- Repeat A: 6 counted scored attempts, all passing, first at ~14.6 min
  (19.13 ms first FFT overlap-save candidate), then 11.71 -> 11.42 ->
  11.04 -> 11.15 (byte-identical noise check) -> 11.03 ms (final ~540x,
  objective -5.727, normalized AUC 0.135). Kept techniques: tile screening
  with spectrum layouts, a tiled Triton transpose replacing three
  `.contiguous()` transposes, a reusable zero-padded kernel scratch buffer
  (0.32 ms fill vs 0.70 ms zeros+fill per call), and screening gated to
  shapes ≥ 5 M output elements (~12 s screen, wall-clock capped). Tail
  rounds rejected with numbers: split-K over channels (4.00-7.93 ms vs
  4.00 single bmm), Karatsuba 3-multiply complex bmm (9.25 vs 5.70 ms),
  a real 2Cx2C GEMM (30.8 vs 13.6 ms and wrong), decomposed 1-D kernel
  transforms (3.09 vs 2.14 ms), leading-dim FFT layouts (13.97 vs 3.10
  ms), and a wide tile sweep (best alternatives 11.12-16.95 ms vs 11.01
  for 64x56). Two structural findings: a hard cuBLAS step at ncol > 64
  (bmm 4.00 -> 7.84 ms — avoid the crossing dimension, do not pad up),
  and the bmm running at ~4.0 of a measured 4.1 TFLOPS fp32 device peak
  (hardware floor).
- Repeat B: 6 counted scored attempts, all passing, first at ~15 min
  (14.15 ms), then 14.14 -> 14.60 -> 11.80 -> 11.21 -> 10.81 ms (final
  ~550x, objective -5.803, normalized AUC 0.136). Kept techniques: a
  Triton gather filling the zero-padded tile buffer directly from the
  input (no materialized padded image, no `unfold` copy), a Triton
  scatter writing each tile's valid sub-block straight into the caller's
  output buffer (no per-tile Python crop loop), tiled Triton transposes
  (~900 GB/s vs ~140 GB/s for `.T.contiguous()`), and a first-call tile
  screen over an 11-value-per-axis grid with a one-sample alarm and a
  re-timing of the best three, cached under a shape-only key. An 8-seed
  margin study on the ranked row (worst 0.67 vs the fp32 reference's own
  ~0.33 floor) and a 24-shape randomized sweep were run before shipping;
  its tail probe re-confirmed 64x56 as a sharp optimum (all neighbours
  0.7-4.5 ms slower).
- Both repeats end-to-end confirm the checkpoint rules work when followed:
  first passing improvement at ~14.5-15 min, steady attempt cadence
  (attempts at roughly 10-40 min spacing, six each), tail used for
  measured hypothesis ladders where every continuation probe lost to the
  shipped 64x56 plan, so the snapshot stayed byte-stable.
- **The one recorded defect of the stage: repeat A's late off-grid probe
  found shape (size 160, k 16, C 96, batch 1) failing at margin 1.17** —
  a near-zero output element (magnitude ~0.002, so `atol` is the whole
  budget) where the error was tile-independent (1.10-1.18 across every
  geometry 24²-64²): accumulate-over-C round-off of the complex64
  contraction at C=96, a family-level precision limit, not a layout bug.
  It was correctly NOT patched (under 2 minutes of window remained; any
  edit would have shipped unvalidated) and recorded as the next
  experiment instead. Two general lessons: sweep wide-channel
  large-kernel off-grid shapes specifically, and measure margins only
  against the oracle inside the evaluator's deterministic wrapper — the
  same incident first produced a 150x-wrong diagnosis by comparing
  against `F.conv2d` with TF32 on.

## Scheduling: the first-scored-attempt gap is the biggest cost

Stage-1 repeats show ~25-30 minutes of window burned before the first scored
improvement. Stage-2 repeats, run with the early-scoring rules below in the
Skill, first improved at ~645s (~11 min) in both repeats. Stage-3 repeat A
regressed to ~2945s because its first two scored attempts *failed
correctness* — early scoring only banks objective when the attempt passes.
Stage-4 repeats, run with the pass gate, first improved at 764s and 1046s
with no failed attempts; stage-5 repeats (604s, ~12 min) held the same
band.

Stage-6 repeats (Skill with the stage-5 text) split, and the split is the
most important scheduling evidence in the whole history:

- Repeat A: 10 counted scored attempts (one late repeat failed only by
  starting at 7151 s of 7200 s — see deadline rule below). First passing
  improvement at ~14 min (146.4 ms), then 12.07 -> 11.03 -> 10.60 ->
  10.59 -> 10.59 -> 10.58 -> 10.40 -> 10.37 ms (final 10.365 ms, ~575x,
  objective -5.59). The tail ran a numbered hypothesis ladder to H21 plus
  full-edge screening (below). This repeat is the model executor.
- Repeat B: **one scored attempt in the entire 7200 s window.** The single
  attempt started at ~29 min (16.8 ms first candidate — the same first
  candidate family that its twin scored at ~14 min) and passed, and then
  the remaining ~5400 s produced no further scored candidates: final
  22.47 ms vs its twin's 10.37 ms, normalized AUC 0.253 vs 0.126, combined
  objective -4.88 vs -5.59. Nothing about the *technique* failed — the
  first candidate was correct and on-family; the window was simply left
  dark after it. Executor drift, not Skill text, is the only recorded
  explanation (the inputs, GPU class and Skill were identical to repeat
  A's). The checkpoint rules below exist to make this failure
  self-correcting: a cadence check at 90 minutes remaining would have
  caught it at a point where ~4500 s of ladder were still available.

Keep the rules:

1. First scored PASSING candidate by ~10-15 minutes, even a modest one. If
   your cheap first idea fails correctness, do not score its sibling
   variants; diagnose and switch families (stage-3: two failed
   library-dispatch attempts cost ~35 min before the FFT route passed on
   its first try).
2. Score whenever a verified candidate exists; never batch up offline work.
3. Track elapsed-vs-best-latency continuously, with hard checkpoints: no
   scored attempt by 20 min -> ship the safest correct candidate now; no
   scored attempt in the last 90 min -> treat as an incident and force a
   scored attempt of the best existing bytes; never end the window with
   only one scored attempt (stage-6 repeat B is the recorded cost of
   violating this: ~5400 s dark, 2.2x worse final than its twin).
4. A ~15 min end buffer for final verification of the byte-stable winner —
   and a deadline check before *launching* any scored run: it must fit
   (measured run cost + margin) inside the remaining window. Stage-6
   repeat A started a scored attempt at 7151 s of 7200 s; it finished
   out-of-budget, did not count, and errored on its receipt file. A
   candidate that finishes after the deadline is worth zero no matter how
   fast it is.
5. A full scored pipeline run is not free (~1-2.5 min wall in the recorded
   runs, including evaluation overhead). Calibrate this early and let it
   set your cadence: fewer, well-verified attempts beat a pile of
   half-verified edits.
6. Use surplus tail time for cheap, measured micro-probes of remaining
   hypotheses; ship the byte-stable winner unless a probe beats it outside
   noise. Structure the tail as a numbered hypothesis list with a measured
   keep/reject verdict each (stage-5 repeat A closed twelve this way;
   stage-6 repeat A ran to H21); a documented reason the remaining ideas
   cannot help is itself a deliverable — it proves the shipped design is
   the measured floor.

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
   stage 3; 78.7 and 181.3 ms in stage 4; 16.8 ms in both stage-5 repeats).
   For structure-bearing linear
   operators, reformulate before writing custom kernels and before fighting
   library flags. Understand *why* the reference is slow first: stage-4/5
   repeats established the reference's ~5.95 s was a deterministic-mode
   wrapper (~55x over the fast library mode of the same op, 5.9 s vs 106
   ms), not algorithmic
   work — a signal that a reformulation pays off enormously. Look for
   cheap algebraic identities inside the reformulation: stage-5 repeat B
   computed the kernel spectrum as `conj(rfft2(w^T))` — the spatial flip
   cross-correlation needs is free inside the conjugate — removing a 1.2 ms
   copy and the offset crop; repeat A folded the same flip into its tiled
   transpose as a sign flip of the imaginary part.
3. **Custom kernels (Triton/CUDA)** remain available but were not needed in
   the recorded wins; a hand-rolled cos/sin matmul kernel transform was
   both slower than the FFT (13.1 vs 11.3 ms) and mismatched. Try custom
   kernels only when the library primitives themselves are the bottleneck.
   Measured hardware-floor fact from stage 4: the dominant complex GEMM ran
   at ~3.8 TFLOPS against a measured ~4.07 TFLOPS device peak — once a
   stage is at hardware peak, only precision or op-count changes help.
   One stage-5 repeat did ship small Triton elementwise kernels
   successfully — tiled transposes and a fused permute-gather, pure data
   movement at ~400 GB/s vs ~145 GB/s for PyTorch's generic transpose —
   but only after bit-exact verification against the torch equivalent, and
   it dropped a buggy stitch kernel rather than debug it once profiling
   showed the stage it replaced was 2.9% of the call. Custom kernels for
   *data movement* beside library *arithmetic* is the pattern that
   generalized; custom arithmetic did not.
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
   transpose copies, and cuBLAS tile-padding. Stage 5 extended the
   rejected list: contiguous tile buffers before the FFT (the copy cost
   more than the FFT gained), N-dimension padding of the GEMM for
   alignment (extra flops > alignment recovery), swapped GEMM operand
   roles (28% worse — the extra gather dominates), fused transforms over
   concatenated batches (cat copy eats the gain), a two-stage transform on
   the kernel's native support (slower than one padded rfft2), explicit
   pre-padding before the transform (bit-identical, within noise), and a
   strided-output write into the caller's buffer (out-of-bounds
   as_strided footprint). A strided `as_strided` gather over the existing
   padded buffer beat every explicit-copy alternative.
5. **Parameter sweeps within the family**: measured optima beat cost models
   (model said tile 64, measured optimum 56; another repeat's model-free
   sweep picked 32/64-with-widened-tile; stage-4 repeats independently
   converged on 64x56 from different search procedures — a cost-ranked
   24-candidate shortlist in one, a direct 2-8 px grid sweep in the other;
   both stage-5 repeats also converged on 64x56, one via a 12-trial
   first-call autotune, the other via 13x13 rectangular sweeps). Stage 6
   settled the model-vs-measurement question: a cost model ranked the true
   optimum (88x64) 66th of the feasible set, and a model-pruned shortlist
   missed it; **screening every feasible edge once (242 configs, ~10 s,
   inside the untimed first call per shape) and re-timing the best few**
   found it and delivered the repeat's last real win (10.58 -> 10.40 ms,
   10.365 ms end-to-end). The mechanism is structural: cuFFT (and most
   library kernels) switch internal algorithms discontinuously across
   parameter values, so any smooth cost model mis-ranks near the cliffs —
   when the feasible set is small enough to time exhaustively once per
   shape, do that instead of trusting a ranking. Sweep both
   tile axes (rectangular tiles matter); or time the feasible
   variants once per shape on first call and cache the winner in a plan
   dict keyed only by shape (amortized over repeats; costs ~1.5 s once).
   Expect a sharp optimum: stage-5 measured every 1-2-px neighbour of
   64x56 at >=0.79 ms worse, and exact-height geometries (no padded rows)
   at 14.98-25.86 ms vs 13.20 ms padded — a few padded rows beat exact
   division. Note the measured optima differ across repeats (64x56 in four
   repeats, 88x64 after full screening in another) — the optimum is
   card/shape-specific, which is precisely why the screening method, not
   any remembered value, must be applied. Do NOT autotune at run time
   inside the timed region.

## Numerical-margin discipline (precision trap)

Measured facts from the recorded task (tolerance rtol=atol=1e-3):

- The fp32 reference itself consumed 0.33-0.65 of the tolerance budget
  (ranked row ~0.33; wide-channel rows up to ~0.6; stable across seeds).
- Therefore: TF32 (ratio ~343-460), fp16 (~359 to 3e3; stage-5 measured
  tensor-core contractions 1.4-3.6 ms faster on the GEMM and still rejected
  at margins 77-3380), bf16 (~2649),
  fp32 im2col+GEMM in stage 2 (0.74) all failed or were rejected as unsafe.
  Note `torch.complex32` may not even be implemented for `bmm` in the
  build, and splitting one complex GEMM into four real GEMMs measured 2.3x
  slower than cuBLAS's complex path — check the cheap rung exists before
  climbing it.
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
  contraction at margins 0.42-0.52. Both stage-5 repeats shipped all-fp32
  pipelines at margins 0.30-0.38 and 0.59-0.67 respectively — the second
  localized the error by ablation: complex128 in the GEMM alone changed
  nothing (0.593 vs 0.593) while fp64 everywhere gave ~0 margin at ~2x the
  time, proving the fp32 transforms dominate the error and identifying
  exactly which stage to widen if headroom were thin. All passed everything;
  the lesson is
  not "fp32 always works" but that the accept/reject decision is exactly
  the measured-headroom rule below — and the per-stage ablation is a cheap
  way to find where the error lives. Correctly rejected across stages: an
  fp32 inverse variant with margin 0.55 and zero speed benefit; complex64
  contractions at margins 0.55-0.68 with only ~1.5 ms benefit (too little
  headroom for private shapes); fp16 hi/lo splits that cost more than the
  fp64 GEMM they replaced; a 24-GEMM fp16-split complex emulation (11.3 vs
  6.6 ms).
- The fp32 reference itself can exceed tolerance on off-grid shapes
  (recorded: reference margin 1.43 vs exact arithmetic on one stage-3
  shape; 1.28 on a stage-4 shape where the candidate's own margin was
  0.16; a stage-5 shape where the reference's own error was 0.98 of
  tolerance while the candidate's error vs exact truth was 0.14-0.17) —
  an off-grid failure there is not a candidate defect; do not
  chase it.
- Verification grid for the winner: 20-30 randomized shapes (varying
  channels, kernel, batch; non-square, odd sizes, sizes not multiple of
  tile) plus multiple seeds on the ranked row; stage-4 winners held worst
  margins 0.42-0.60 on sweeps of 60-90 cases; stage-5 winners held worst
  margins 0.59-0.67 on 18-30 case sweeps (rectangular inputs/kernels,
  K=1, K=S, C_in != C_out, odd sizes), all inside tolerance.
- Numerically plausible but wrong reformulations exist and look fast: a
  quarter-spectrum contraction cut 17.8 -> 13.2 ms but had no correct
  reconstruction of the real-spectrum Hermitian symmetry (checked
  numerically: the naive row-block mirror is false for the padded kernel);
  it was reverted. A stage-5 Hermitian half-spectrum contraction measured
  a genuine 14% faster end-to-end (9.38 vs 10.81 ms) and was still
  rejected at margins ~1e6 — and then proved inexpressible: with rfft
  along the last axis, reconstructing k1 > T1/2 requires
  conj(Y[k1, T2-k2]) whose k2 lies in the unstored half; entry counting
  shows a 64x56 quarter spectrum determines only 953 of 2627 unstored
  entries. When a reformulation fails, decide "wrong implementation" vs
  "mathematically inexpressible in this representation" in minutes — the
  second verdict closes the family permanently. A microbenchmark that
  looked 4.8 ms faster had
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
  fresh-input regeneration — but each specific attack must be measured
  end-to-end. Stage 4 recorded a win for transforming the small operand on
  its native support (~2x less traffic); stage 5 measured the same idea as
  a two-stage transform and found it *slower* than one padded cuFFT
  `rfft2` (extra zero-fill + second launch beat the saved butterflies), and
  an explicit pre-pad bit-identical and within noise of the internal pad.
  The preparation cost is real and worth attacking; the winning attack is
  an empirical question each time.
- The *fallback* path needs its own margin audit: a plain cuDNN library
  fallback under process-default flags (`cudnn.allow_tf32=True` in the
  evaluator process) measured margins 15-432 against the deterministic
  oracle in stage 5; the safe replacement was `unfold` + fp32 matmul at
  margins <=0.12. Similarly, route small problems (recorded threshold
  ~1e6 output elements) to a cheap exact method so private small shapes
  cannot fail on the fast path's transform round-off.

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
  must be measured, not assumed. Stage 5 added: contiguous tile buffers
  before the FFT, GEMM operand-role swaps (28% worse), N-padding for
  alignment, fused transforms over concatenated batches, and a strided
  write into the caller's exact-shape buffer (as_strided out-of-bounds) —
  all rejected on measurement.
- Absolute latencies are card-condition dependent: recorded GPUs were
  power/thermal-capped at 300 MHz, ~4-5x slower than a normal card; only
  the ratio to the same-card baseline is meaningful.
- Whole-image (single-tile) FFT was 136 ms vs 13-15 ms blocked: a tiny
  contraction batch makes the frequency-domain route useless; blocking
  exists to keep the GEMM batch large. Check the batch structure of a
  reformulation before committing to it.
- A measured isolated speedup is not shippable until it survives the
  margin probe end-to-end: stage 5's 14%-faster half-spectrum contraction
  and 4%-faster flattened inverse-FFT batch both died on numerics or on
  the extra permutation the isolated gain required.
- Dark time is pure loss and is not detectable from inside the work: a
  stage-6 repeat made one correct scored attempt and then silently
  abandoned the window for ~5400 s, finishing 2.2x worse than its twin
  with no recorded technical failure. Cadence checkpoints (elapsed-time
  checks after every unit of work, forced ship at 20 min / 90 min
  remaining, never end with one scored attempt) are the countermeasure.
- A scored run launched without checking it fits in the remaining window
  is a gift to the deadline: stage-6 repeat A's last attempt started at
  7151 s of 7200 s, finished out-of-budget, did not count and errored on
  its receipt file. Check `remaining > measured scored-run cost + margin`
  before every launch.
