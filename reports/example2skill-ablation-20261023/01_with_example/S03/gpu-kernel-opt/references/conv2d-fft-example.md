# Worked conditional decision: FFT-based Conv2D vs direct convolution

This reference explains a *decision rule and its mechanism*, derived from one
example solution on the Conv2D task family. It is not a universal answer: the
rule tells you how to choose, and how to verify the choice on your card.

## The cost comparison

For a batch B, C in/out channels, input S×S, square kernel K (stride 1, no
padding), valid output (S−K+1)²:

- **Direct** (cuDNN or hand-rolled): ~ B·C²·(S−K+1)²·K² multiply-adds. Cost
  grows with K², so large kernels are quadratically expensive.
- **FFT (overlap-save blocks)**: with transform size T ≥ K (commonly the next
  power of two ≥ K, often 64 covers K ≤ 32 nicely), each T×T block costs
  O(C·T² log T) for the forward real FFT and the spectral mixing over
  frequency bins costs ~ T²·C² per block-position-group (batched as one
  `bmm` contracting channels). Cost is nearly **independent of K** once
  T is fixed.

Rule of thumb to *test*, not to assume: for K ≥ 16 and moderate C, the FFT
route wins substantially; for K ≤ 4 it usually loses to cuDNN. In between,
measure. The crossover depends on GPU FFT throughput, C, and S — that is
exactly why the submission must guard the fast path and fall back to
`F.conv2d` for shapes outside the regime you verified.

## Mechanism notes that make an FFT Conv2D correct

These are the standard traps; each is a correctness requirement, not a tuning
choice:

1. **Cross-correlation vs convolution.** `F.conv2d` cross-correlates; the
   frequency-domain product computes circular convolution. Flip the kernel
   spatially (both axes) before transforming.
2. **Circular contamination.** A T×T circular convolution of a T×T block with
   a K×T-spectrum yields only T−K+1 valid samples per axis: the first K−1
   are wrap-around contaminated. Use overlapping blocks advancing by
   T−K+1 (overlap-save) and keep only the valid tail of each block.
3. **Real FFT layout.** `rfft2` of a T×T real block gives T×(T/2+1) complex
   values. Contract over channels per frequency bin with a batched matrix
   multiply — arrange the frequency axes as the batch dimension so the
   contraction is one `bmm`, not a Python loop over bins.
4. **Precision.** FFT introduces error growing with T and magnitude; the task
   tolerance (here rtol/atol 1e-3 vs the fp32 reference) is met with fp32
   transforms for moderate T, but this is an empirical property — the tests
   must confirm it, and larger transforms or accumulation over many blocks
   can push a marginal implementation over tolerance. If tests fail only on
   tolerance, suspect the transform path, not the indexing.
5. **Layout.** Batched FFT libraries want transform axes contiguous-last.
   Permute/block so the transform is one batched call over natural layout;
   stray `.contiguous()` copies after permutes are a major avoidable cost —
   and the fix (reordering the unfold/permute chain) can matter as much as
   the algorithm choice itself.

## What to tune by measurement

- Transform size T (next power of two ≥ K vs larger: fewer, bigger blocks vs
  more, smaller ones).
- Whether to loop over batch or fold batch into the block batch dimension.
- Where padding/block-unfold happens (one padded copy per call is unavoidable
  in principle; extra intermediate copies are not).

Each of these is a small, measurable change — sweep a couple of values with
the official scorer rather than reasoning to a single "best" value.

## Generalization boundary

This worked example justifies: "for large-K Conv2D, an FFT route is a leading
hypothesis worth prototyping early, behind a guard that falls back to
`F.conv2d`". It does **not** justify "always use FFT", nor any specific
constant (T=64, thresholds) as universal — those were instance parameters of
one verified solution on one GPU family and one shape set. On a new task in
this family, redo the cost comparison with the actual ranked spec.
