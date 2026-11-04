# Mixed-precision policy for tolerance-checked kernels

The oracle checks the FINAL output within `rtol`/`atol` (e.g. 1e-3/1e-3 for
fp32 tasks). Everything inside the call is your choice — but "the tolerance
is loose" is not a blank check, and neither is "fp64 is safe". Precision is a
cost decision with a correctness budget attached. Two measured failure
classes this file is designed to prevent:

- a candidate whose pipeline ran end-to-end in double/complex-double
  precision and paid ~2× arithmetic rate loss and ~2× memory traffic on the
  dominant matmul — while fp32 accumulation, in the same algorithmic family,
  met the same tolerance on the same shapes;
- a reduced-precision candidate that silently lost its accuracy correction
  terms (subnormal flush, or a precision mode that was never measured) and
  failed the checker by orders of magnitude after the fast path was already
  built.

## Rule 1 — Default to the reference's working precision; treat widening as an exception

- Default dtype for every intermediate: the task's input/output dtype
  (fp32 here). This keeps you on the GPU's full-rate units (FP32 SIMT;
  complex arithmetic maps to real SIMT ops, so `complex64` runs at fp32
  rates and `complex128` at fp64 rates).
- Widen ONE specific accumulator only when a measured error budget demands
  it. The per-element budget is `atol + rtol·|ref|`: for randn-like inputs
  with reduction length R, |ref| ~ sqrt(R), so a tolerance pair like
  rtol=atol=1e-3 gives a *relative* budget of ~rtol = 1e-3 (the rtol term
  dominates once |ref| >> 1). fp32 accumulation error under the random-walk
  model is ~eps·sqrt(R) **relative** — ~7.7e-6 at R=4096, ~1.2e-4 at R=1e6,
  ~1.2e-3 at R=1e8: **at or slightly over a 1e-3 relative budget**. The
  naive crossover sits near R ≈ (rtol/eps)² ≈ 7e7 for the textbook model,
  but the model is optimistic (correlated errors, hardware accumulation
  structures worse than ideal pairwise, cancellation, and the budget is
  shared with the reference's own deviation from truth), and measured
  behavior degrades orders of magnitude earlier — at one measured R ≈ 1.3e5
  with a 1e-3 tolerance, an exact-product scheme with plain fp32
  accumulation already consumed the whole budget. So: at reduction lengths
  beyond ~1e4, treat chunked accumulation (Rule 3) or a widened accumulator
  as REQUIRED, not optional, and let Rule 2's measurement set the exact
  threshold for your operator. fp64 is needed for much tighter tolerances
  (rtol ≲ 1e-6), ill-conditioned transforms, or intermediates whose
  magnitude wildly exceeds the output scale (where the error is set by the
  intermediate's magnitude, not the output's).
- Beware "cheap safety": double precision looks free because it never fails
  the checker — but it silently halves your arithmetic rate and doubles
  traffic on every tensor it touches. Never let a widened dtype spread to
  tensors that don't need it (a `.double()` on the input tensor propagates
  through the whole pipeline unless you explicitly cast back — check the
  actual dtype at each pipeline stage, not just the first line).

## Rule 2 — Measure the error, don't argue about it

For every precision decision, produce numbers:

1. Compute your candidate and the reference formula on the LARGEST public
   shape for several fresh seeds (3+; the checker's seed shifts make single-
   seed luck unreliable).
2. Record `max(abs(err))`, `max(abs(err)/max(abs(ref),eps))`, and the
   tolerance actually consumed: `max(abs(err) / (atol + rtol*abs(ref)))` —
   the last is the number that must stay < 1.
3. Keep the worst-case margin across seeds in your notes and in the final
   report ("tolerance headroom"). A candidate at 0.3 of budget has margin
   for the platform's private shapes; one at 0.95 does not.
4. If the margin is thin, add ONE widening (e.g. accumulate in fp64, or
   accumulate per-chunk in fp32 and combine chunk sums in fp64) and re-
   measure. Adding two widenings at once wastes rate; adding none risks the
   checker.

Worked example of the arithmetic (generic, reduction-flavored): a sum of
R = 4096 terms, each O(1) magnitude, fp32 eps ≈ 1.2e-7. Random-walk
accumulated rounding error ≈ eps·sqrt(R) ≈ 7.7e-6 relative to the output's
magnitude ~sqrt(R) = 64 — and the *absolute* error is then ~64·7.7e-6 ≈
5e-4, versus a budget of atol + rtol·64 ≈ 1e-3 + 0.064 ≈ 0.065. The naive
fp32 sum fits with two orders of magnitude to spare. A transform whose
intermediate values are O(1e3) larger than the output scale (poorly scaled,
or error amplified by conditioning) could fail — that is when you widen, and
only there. The numbers move with R, value scale and tolerance; recompute,
don't reuse this paragraph's.

Two calibrations worth knowing when you set your target margin:

- **The reference itself consumes budget.** The checker compares you to the
  reference, not to exact math — and the reference's own arithmetic deviates
  from exact math by a measurable amount (e.g. a deterministic fp32 library
  path measured at ~1/3 of a 1e-3 budget against an fp64 oracle, on one
  long-reduction shape). Measure `reference-vs-fp64-truth` once when
  precision is load-bearing: it tells you (a) the budget left for YOUR error
  is the remainder, not the whole tolerance, and (b) any accumulation-order
  difference between you and the reference shows up as error even when your
  math is exact — at long reductions, reordering alone can exceed the
  tolerance (one measured same-math-different-order candidate ran ~7× over
  budget purely from summation order).
- **Reduced-precision mantissas fail long reductions by orders of
  magnitude, not marginally.** A single 10-to-11-bit-mantissa pass (TF32,
  unsplit fp16) on a long reduction measured ~400–600× over a 1e-3 budget —
  not 20% over. Screen any such candidate with the Rule 2 metric in minutes
  before investing any tuning time in it; only precision schemes whose
  products are EXACT in the accumulator (see Rule 4b) are worth building at
  tight tolerances.

## Rule 3 — Buy accuracy with accumulation order before buying it with dtype

Rate-free accuracy fixes, in preference order:

- **Chunked accumulation**: split the reduction into chunks of a few hundred
  to a few thousand terms, accumulate each chunk in the working type (fp32),
  then sum the per-chunk results (in fp32, or in fp64 if there are very many
  chunks). This bounds the error like a pairwise tree and keeps the hot loop
  on full-rate units. At long reductions (Rule 1) this is the fix — one
  measured exact-product scheme went from "whole budget consumed, fails" at
  R ≈ 1.3e5 to ~0.6 of budget with the reduction split into ~16
  accumulator-bounded chunks reduced in a second pass.
- **Pairwise / tree summation** where the library offers it.
- **Compensated (Kahan) summation** in custom kernels when chunking is not
  expressible.
- **Scale-then-transform**: if a transform's accuracy depends on operand
  scale (e.g. very large padded sizes), rescale inputs before and results
  after, instead of widening the whole pipeline.

Only after these fail the error budget do you widen a dtype.

Note the cost side: chunked/split accumulation often costs an extra reduction
pass and extra partial-sum traffic. Count those passes in the cost model —
"accuracy passes" are arithmetic too, and they are the usual reason an
accurate scheme measures ~2× its inaccurate 1-pass variant. The decision is
the measured accuracy-per-pass trade, not "most accurate".

## Rule 4 — Cheaper-than-fp32 modes are conditional, not automatic

### 4a. Legality of precision selection

Tensor-core paths (TF32, bf16, fp16 with fp32 accumulate) can beat SIMT fp32
on matmul-heavy candidates. The same measurement recipe applies, plus a
legality guard:

- The oracle's deterministic/TF32-off context constrains the ORACLE, not
  your internals — your own kernels and casts may use any precision that
  passes Rule 2.
- **Prefer scoped, explicit precision selection**: per-kernel/per-op
  precision arguments (e.g. a JIT-compiler `input_precision` flag, explicit
  `.half()`/`.bfloat16()` casts on operands you control, a dedicated
  compiled kernel). These touch no global state and are unambiguous.
- **Global backend precision flags are a gray zone.** The platform contract
  says "do not alter evaluator-visible backend flags" with no restore
  exception; a transient flip-and-restore inside your call can be read as
  compliant (nothing persists) or as a violation (the flag is
  evaluator-visible and you touched it). Don't build your ranked fast path
  on flag flips. If a library call on a non-fast path (a fallback) needs the
  reference's precision to be correct, wrap it in a save-set-restore context
  INSIDE the call — the same pattern the reference oracle itself uses —
  restoring saved values on exit including exception paths; and re-read the
  current snapshot's contract wording before deciding even that is
  acceptable.

### 4b. Exact-product splits: the structure that survives tight tolerances

When a reduced-precision unit must meet a tight tolerance, the scheme that
works is one where every issued product is EXACT in the wide accumulator
and the only error is the (bounded, Rule-3-chunked) accumulation: split each
operand as `a = ah + al·2^-s` with `ah, al` in the reduced type, so that
`ah·wh`, `al·wh`, `ah·wl` each have mantissas the wide accumulator holds
exactly, and the dropped `al·wl·2^-2s` term is below tolerance. Cost: each
correction product is roughly one extra pass over the tensor-core unit —
count the passes (a two-term split of both operands is ~3 passes).

Two measured traps in this class:

- **Subnormal flush.** Reduced-precision hardware may silently flush
  subnormal correction terms to zero — an unscaled split can lose most of
  its correction and measure like no split at all. Keep residual terms in
  the normal range by scaling (`al·2^s` stored, divided out after), and
  VERIFY the split on an isolated small test (split-matmul at toy size, err
  vs fp64) before building the full kernel around it.
- **Precision-mode performance cliffs.** A named precision mode in a
  compiler/library stack (e.g. a 3-pass TF32 emulation) can be
  pathologically slow in one version — measure the mode's raw speed on a
  toy GEMM of your shape class before architecting around it; if it is
  10× off the expected pass count, use a manual split instead.

## Quick audit list (run on the final candidate)

- [ ] Every tensor in the hot path has the dtype you think it has — print
      `.dtype` at each stage boundary once, during development.
- [ ] No `.double()` / `complex128` anywhere unless Rule 2's numbers justify
      it, and it covers only the accumulator that needed it.
- [ ] Error-vs-tolerance fraction (Rule 2 metric) recorded for the largest
      public shape, worst over ≥3 seeds — computed against the REFERENCE
      (that is what the checker compares), with the reference's own
      budget consumption noted if precision is load-bearing.
- [ ] Reduction length counted; if R ≳ 1e4, chunked/widened accumulation in
      place and the Rule 2 metric confirms it.
- [ ] Any reduced-precision scheme verified on an isolated small test
      (subnormal flush, exactness of issued products) before integration.
- [ ] No global backend precision flag altered on the ranked path; any
      save-set-restore wrapper on other paths restores on exception paths
      too, and the snapshot's contract wording re-read.
- [ ] The 1st-vs-5th-call latency gap is understood (no hidden per-call
      re-planning), and steady-state latency is what you optimized.
