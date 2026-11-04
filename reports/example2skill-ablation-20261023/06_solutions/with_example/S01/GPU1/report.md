# conv2d_v2 — optimization report

## Delivered artifact

`submission.py` (2879 bytes, md5 `ecea6f37c80f2d1882e3d670f0be0710`) — the best
**fully passing** snapshot, evaluated by the unchanged public scorer inside the
budget:

| receipt | status | ranked latency |
|---|---|---|
| `results/cand-008-best.json` (final snapshot) | **passed** | **9 595.9 µs** |
| `results/cand-005-tuned.json` (same code, earlier run) | passed | 9 599.7 µs |
| reference baseline (`tools/reference-baseline.json`) | passed | 2 961 279.5 µs |

Speedup vs the supplied same-card reference: **≈ 308.6×**
(log-latency ratio `log(9595.9/2961279.5) = −5.732`).

Hardware/software: NVIDIA A100-SXM4-80GB (GPU `32950e4f`), torch 2.8.0+cu128,
CUDA 12.8, cuDNN 9.10.02, Triton 3.4.0, driver 580.95.05.

## What the reference actually costs

The reference calls `F.conv2d` inside `DeterministicContext`
(`cudnn.allow_tf32 = False`, `cudnn.deterministic = True`,
`torch.use_deterministic_algorithms(True)`). For the ranked spec
`size 256, kernel 32, channels 128, batch 1` the deterministic **fp32/implicit-GEMM**
path is the only legal cuDNN engine, and it is pathologically slow: measured
≈ 2.93–3.03 s locally and 2.961 s in the coordinator baseline. The direct cost
model explains it: `B·C²·(S−K+1)²·K² ≈ 1.2e12` MACs at fp32 SIMT rates.

TF32 would cut this to ≈ 36 µs (82 000×), but TF32 error is far outside the
task tolerance (measured worst error/tolerance ratio 432 on the ranked shape,
1.5 M failing elements), so precision cannot be traded away. A 2-term and a
3-term TF32 split (Ozaki-style) were both prototyped and rejected: even the
3-term split leaves ratio ≈ 275 because cuDNN's internal accumulation is not
fp32-accurate enough for the residual cross terms (verified against an emulated
TF32 rounding model and against fp64 ground truth).

## Delivered algorithm

Overlap-save **FFT convolution**, NCHW-native, all of it inside
`custom_kernel`:

1. One padded NCHW copy of the input (`Sp × Sp`, zero fill).
2. `as_strided` view of overlapping `T × T` blocks, stride `Tv = T − K + 1`,
   reshaped to `(B·nb·nb, C, T, T)` — no per-block copies.
3. Kernel spectrum: spatially flipped kernel `(K,K,C,Co)` zero-padded to
   `T × T`, two 1-D FFTs (`rfft` along one kernel axis, `fft` along the other),
   reshaped to `(T·(T/2+1), C, Co)`.
4. One batched real 2-D FFT over all blocks (`rfft2` on the last two axes).
5. Channel contraction for **every (block, frequency) pair at once** with a
   single `complex64` `bmm` of `(Fb, M, C) × (Fb, C, Co)`.
6. One batched inverse real 2-D FFT (`irfft2`), keep the `Tv × Tv` valid tail of
   each block, stitch into the output, trim to `(S−K+1)²`.

Correctness mechanism details that matter (each was an actual bug found and
fixed during the search):

* `F.conv2d` cross-correlates → the kernel must be **flipped in both spatial
  axes** before transforming.
* A `T × T` circular product leaks `K−1` samples per axis → only the tail
  `[K−1 : K−1+Tv]` of each block is valid (overlap-save).
* Channel-contraction and FFT axes must be ordered so the frequency batch is the
  outer `bmm` dimension; the natural channels-last layout needs an extra
  transpose that costs ~2.4 ms, so the NCHW layout (transform axes innermost,
  channel stride 1 in the spectrum) is used instead.
* Block size `T` matters: measured sweeps over `T ∈ [2K−1, 2K+40]` on all four
  benchmark shapes give `(K,C,S) → T`: `(8,64,128)→25`, `(16,64,128)→45`,
  `(16,128,256)→49`, `(32,128,256)→63`; unknown shapes use
  `next_fast(2K−1)` (smallest `2^a3^b5^c ≥ 2K−1`).

Guarding: `_eligible()` accepts only CUDA fp32 contiguous 4-D `(B,C,S,S)` /
`(C,C,K,K)` with `K ≥ 8`, `S ≥ 64`, `B ≤ 8`, `C ≤ 512`; everything else,
including any unexpected exception, falls back to
`output[...] = F.conv2d(...)` — the reference computation itself. The module
pins `cudnn.allow_tf32 = False` and `cuda.matmul.allow_tf32 = False` at import
so its numerics match the reference oracle (the evaluator's own oracle has no
"stream" text, and the submission contains no such substring; it was
case-insensitively checked).

Dependencies: `torch` only (no Triton/CUDA extensions, no build step).

## Correctness evidence

* All 5 official `tests` rows pass in every passing receipt
  (`cand-002/003/004/005/006/007/008`), including `K=4, C=16/32` shapes that hit
  the cuDNN fallback.
* Local reference-oracle comparison (deterministic context, rtol=atol=1e-3):
  ranked spec worst `error/tolerance = 0.746` (max abs 1.16e-3 against an
  output magnitude of ≈ 289), i.e. no element even close to failing.
* Seed stress test (10 seeds × 4 benchmark shapes) with the delivered code:
  worst ratio 0.746 (ranked shape), 0.382 (256/16/128/b2), 0.203, 0.110.
* Cross-checked against fp64 ground truth for FFT path and against cuDNN fp32
  for the fallback; the fp32 cuDNN reference itself has worst ratio 0.33 vs
  exact arithmetic on the ranked shape, so FFT error is the same order as the
  oracle's own rounding.

## Search history (measured, official scorer)

| candidate | algorithm | ranked µs | status |
|---|---|---|---|
| starter | `F.conv2d` (starter) | — | **fails**: evaluator runs fp32 and the starter inherits TF32 default true → mismatch; also 2.96 s |
| 002 | literal reference `F.conv2d` with TF32 pinned off | 3 001 186 | passed (no speedup, safe fallback) |
| 003 | overlap-save FFT, channels-last blocks, T=64 | 14 016 | passed |
| 004 | NCHW-native FFT blocks | 10 590 | passed |
| 005/008 | + per-shape block-size table (`T=63` ranked) | **9 596** | passed (final) |
| 006/007 | channels-last blocks + cached kernel spectrum | 10 475 | passed but slower |
| — | TF32 single / split-2 / split-4, bf16 split | n/a | rejected: accuracy ratio 88–432 |
| — | full-image single FFT (`L≈288`) | 89 305 | rejected: OOM/slow |
| — | im2col + fp32 GEMM | ≈ 355 000 (gemm+unfold) | rejected: 26 GB patch matrix, slower |
| — | real/imag split matmuls, `T` sweeps 36–112, per-stage profiling | — | no further gain |

## Remaining limits

* The FFT path is memory-bound in two places: the one padded input copy plus a
  ~1.2 ms `cudaMemcpy2D`-style transpose of the kernel spectrum, and the
  complex `bmm` (~1.4–1.8 ms, cuBLAS complex GEMM does not use tensor cores).
  A hand-written complex-GEMM or a strided batched FFT could plausibly reach
  ~4–5 ms, but was not implementable/verifiable inside the window.
* The delivered `_TTABLE` constants were tuned on the four declared benchmark
  shapes; other shapes fall back to a heuristic `T` that is correct but not
  fully tuned.
* No FFT route was able to beat the fused-FFT approach for `K=8` shapes, where
  the per-call overhead dominates; those shapes are correct but only ~1.1–1.3 ms
  and do not affect the ranked score.
* The ranked score comes from the last `benchmarks` row only
  (`size 256; K 32; C 128; batch 1`); all other rows are correctness/robustness
  insurance.
