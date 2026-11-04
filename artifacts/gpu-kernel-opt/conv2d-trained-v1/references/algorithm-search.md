# Algorithm search: enumerating decompositions before committing

When an operator admits more than one decomposition (which axes to
transform, tile, unfold, or fold into a GEMM), the family choice dominates
everything you do afterwards — tiling, layouts and parameter sweeps only
move you within a family. This file is the discipline for choosing.

## 1. Name the reduction, then count every decomposition of it

Write the operator's output element as a sum over a reduction index set.
Example shapes of the pattern (illustrative, not a prescription):

- convolution: `out[b,co,y,x] = sum_{ci,ky,kx} w[co,ci,ky,kx] * x[b,ci,y+ky,x+kx]`
  — reduction set `{ci, ky, kx}`;
- a matmul-like op: reduction over the shared contraction axis;
- channel-only reductions (small) vs spatial reductions (large).

The reduction set is your design space. Each subset of it can, in principle,
be handled by a different mechanism — folded into a GEMM contraction,
absorbed by a transform, left as explicit spatial iteration, or handled by
blocking/tiling. Enumerate the combinations BEFORE falling in love with the
first one you can implement. For a three-part reduction like `{ci, ky, kx}`
that means at minimum considering: all three in the GEMM-like contraction;
one axis transformed away with the rest contracted; two axes transformed
with only channels contracted; pure spatial loops; unfold-into-GEMM for
everything. Each is a different cost profile, not a different speed of the
same idea.

## 2. Cost terms per family (count them on the ranked shape)

For every candidate decomposition, write down four numbers before writing
any code:

1. **Arithmetic**: count of MACs in the dominant multiply structure, in the
   units the hardware executes (a complex multiply-accumulate is ~4 real
   MACs and possibly 3 real multiplies via Karatsuba; a transform of length
   N along one axis costs ~5·N·log2(N) real FLOPs per line). Multiply by the
   number of lines/planes transformed.
2. **Memory traffic**: bytes of every intermediate actually written and read
   back, including padding, permutes/`.contiguous()` copies, dtype casts
   (each cast of a big tensor is a full read+write at the wider of the two
   widths).
3. **Rate lookup**: convert arithmetic to time using THIS device's rate for
   the dtype used (fp32/complex64 SIMT ≈ full rate; fp64/complex128 ≈ half
   or worse on consumer/Ampere-class cards; tensor-core modes separately).
   Convert traffic to time at the device's bandwidth. Take the max as the
   estimate; add per-launch overhead × launch count.
4. **Workspace**: peak extra memory, computed at a blocking you have chosen
   deliberately — see §2.5 before using this number to reject anything.

A worked arithmetic comparison on an illustrative shape (invented numbers,
the point is the method; recompute on your shape, don't reuse these): H = W
= 128, K = 16, C = 64, B = 1. Output side length n_out = 128 − 16 + 1 =
113.

- **Decomposition A — transform both spatial axes**: the reduction left for
  the per-frequency mixing is channels only, R_A = C = 64. The dominant
  multiply structure runs once per frequency cell per output batch. A real
  2-D transform of linear size N has N·(N/2+1) frequency cells (~144·73 ≈
  1.05e4 for N ≈ 144, the padded transform size ≈ 128+K rounded to a fast
  length), so MACs_A ≈ C² · N · (N/2+1) ≈ 64² · 1.05e4 ≈ 4.3e7 complex MACs
  of channel mixing, plus the transforms of the input planes and the
  per-plane output inverse transforms (~5·N·log2(N)·lines each).
- **Decomposition B — transform one spatial axis only**: the other kernel
  axis stays inside the reduction, R_B = C·K = 1024, paid once per
  frequency bin of the transformed axis: MACs_B ≈ C²·K·(n_out·(N'/2+1)) —
  with N' ≈ 128+K that is ≈ 64²·16·113·73 ≈ 5.4e8, i.e. roughly a factor of
  K more channel-mixing work than A (transform sizes shift the exact ratio;
  the order of magnitude does not).

Same "transform-domain family", one design axis apart (which reduction
components the transform absorbs), and the arithmetic differs by an order of
magnitude. Counting the reduction set up front makes this visible BEFORE you
implement either one — and note it also means a slow transform-domain
prototype does NOT indict the family until you check WHICH reduction it is
actually performing.

Then sanity-check the winner against the measured starter time: if your
model says a candidate is 10× faster than the starter but it measures
slower, your cost model missed a term (usually: a hidden copy, a
wrong-dtype intermediate, or a library call silently materializing
workspace) — profile and find it, don't rationalize it.

### 2.5 Elimination rules: when a family may be dropped without measuring it

The cost model's job is to RANK effort, not to close doors. These rules
decide when an estimate is strong enough to eliminate a family without a
prototype. They exist because paper eliminations are where the large losses
hide: a mispriced term or an unexamined parameter can kill the winning
family before any code is written, and the loss is invisible — you never see
the measurement you didn't take.

1. **Compute a per-family lower-bound estimate first — all families, always.**
   Convert each family's dominant arithmetic and traffic terms to
   milliseconds at this device's rates (§2). Write the numbers down next to
   each other. This takes minutes and produces the comparison the rest of
   these rules consume. An enumeration without numbers is not an
   elimination, it is a preference.
2. **The kill threshold is ~an order of magnitude, applied to the
   lower bound.** A family is eliminable on paper only when its estimated
   time is >10× your best measured candidate AND that estimate is a true
   lower bound — every free parameter set optimistically (best plausible
   blocking, best plausible precision, no copies). Inside the decade,
   measurement is cheaper than the risk of being wrong: prototypes at
   library-op fidelity cost roughly one idea + one screening run each.
3. **Free parameters invalidate naive estimates.** Blocking factor,
   transform length, precision mode and layout are parameters, not
   properties of the family. An estimate computed at one blocking of a
   family whose blocking is free is an estimate of ONE point in the family,
   not of the family. Before eliminating, check whether the parameter that
   hurts the estimate can be moved: smaller blocks cut workspace ~linearly;
   different transform lengths trade transform cost against mixing cost;
   precision moves the rate. If the family's best-case estimate lands
   within the decade, it must be measured.
4. **Workspace is a parameter, not a verdict.** A decomposition whose
   naive blocking appears to exceed device memory often has a smaller
   blocking with the same asymptotics — tiling over output pixels or blocks
   is usually free arithmetic-wise (slight redundancy at the boundaries).
   Compute workspace at the smallest sensible blocking before dropping a
   family for memory. Reject on measured out-of-memory during a prototype,
   or on a proven minimum (every blocking exceeds the budget after §2.5.3),
   never on a paper figure computed at one blocking.
5. **Record what you dropped and why.** One line per family in your notes:
   the estimate, the parameters assumed, the reason. If the session ends
   far from the target, this list is the first place to look — and it is
   the evidence that distinguishes "explored and measured" from "assumed".

### 2.6 Worked example of an elimination decision

Illustrative numbers, the method is the point. Suppose the ranked shape is
compute-dominated (measured: a library GEMM-shaped baseline achieves a
sizeable fraction of peak), and your enumeration produced:

- Family D (direct/implicit-GEMM): dominant term ~5e12 FLOPs at the
  tensor-core rate the device actually sustains for this dtype (measured on
  a same-shaped library GEMM, not the spec peak) → ~34 ms.
- Family T (transform-domain): dominant term ~1.4e9 complex MACs ≈ 1.1e10
  real FLOPs at the fp32 SIMT rate → well under a millisecond, plus
  transform traffic.

Family T's estimate sits well BELOW family D's measured time — inside the
decade on the favorable side, and further from it than the kill threshold —
so rule §2.5.2 does not license elimination. A naive workspace figure ("the
full padded spectrum of the whole input is tens of GB") does not change that
under §2.5.4, because the spectrum can be computed block-by-block; the
estimate should be redone at the blocking that fits, not taken at the naive
one. The correct action is: prototype T at library-op fidelity (the
transforms and the batched products are all library calls), screen it, and
only then decide. Had T's best-case estimate been 100× slower than D's
measured time even at optimal blocking and precision, dropping it on paper
would have been sound.

## 3. Library-first instantiation of each family

Each enumerated family should have a "cheapest correct prototype": assembled
from existing library ops (unfold/`as_strided` views, matmul/bmm, FFT ops,
pooling primitives — whatever maps), zero hand-written kernels, minimal
layout optimization. If a family cannot be prototyped correctly from library
ops in reasonable time, that is itself evidence about its implementation
risk.

The prototype must be end-to-end on the ranked shape — every family's
dominant cost term only shows up at full shape. A family that cannot be
made correct on the ranked shape cannot be raced.

## 4. The two-prototype race

Before deepening any one family:

1. Correctness-anchor: the starter or reference formula, measured — this is
   the baseline and the fallback path.
2. Implement the cheapest correct prototype of each of the (2–3) most
   plausible families from your enumeration. "Most plausible" is decided by
   the §2.5 elimination rules — estimates first, kill only beyond the
   decade, free parameters re-examined — not by familiarity or by which
   family the operator's textbook presentation favors.
3. Push each through correctness (largest public shape, several seeds), then
   one official scorer run each (or a screened hand-timing first if scorer
   runs are expensive, but final selection is always the official run).
4. Rank by the cost-model terms as MEASURED, and reconcile the ranking with
   your paper arithmetic (§2). Any family whose measured time is dominated
   by a term you didn't model — copy, cast, launch count — fix that term
   before rejecting the family.
5. Only the surviving family earns deep work: tiling, layouts, parameter
   sweeps, custom kernels for its dominant step.

Divergent prototypes are cheap (each ≈ one idea + one benchmark run);
deepening the wrong family is expensive (days of tuning you throw away).
When two families tie within noise, prefer the one with the simpler
correctness story and fewer intermediates.

## 5. Parameter discipline within the winning family

- Blocking factors, transform sizes, tile shapes and chunk sizes are
  parameters you sweep on the ranked shape, not constants you believe. A
  sweep is: small grid (3–5 values per parameter), one official run each,
  pick by median, record the spread.
- Prefer sizes that keep library kernels on fast paths (highly composite
  transform lengths, alignment-friendly tiles) before adding exotic ones;
  measure the difference rather than assuming it.
- Every parameter must have a guard: if the shape regime changes (kernel
  larger than input, tiny channels), the code must fall back to a correct
  path rather than index-error.
