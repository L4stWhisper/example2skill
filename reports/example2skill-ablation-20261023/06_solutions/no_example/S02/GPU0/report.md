# conv2d_v2 — optimization report

## Result

| candidate | file | official median (µs) | vs reference (2,959,755 µs) |
|---|---|---|---|
| c001 | im2col + FP64 GEMM | 254,982 | 11.6x faster |
| c002 | width-axis FFT conv (FP64) | 27,274 | 108x faster |
| **c003 (delivered)** | **strip-wise 2D FFT conv (FP64) + one batched GEMM** | **21,327** | **139x faster** |

`submission.py` is the c003 code (`results/c003.json`, full official pipeline `test -> benchmark -> leaderboard`, `status: passed`).

## Task and cost model

Ranked spec: `size=256, kernelsize=32, channels=128, batch=1`, valid correlation, FP32,
output `(1,128,225,225)`. FLOPs = 2*B*C²*K²*OH*OW ≈ 0.62 TFLOP, i.e. compute bound
(≈ 2 bytes/FLOP marginal traffic), reduction length C*K*K = 131,072.

The reference (`F.conv2d` under `DeterministicContext`, TF32 off) measured
2,959,755 µs by the coordinator — ~0.2 TFLOP/s effective, far below the A100's
fp32/vendor roofline, so the headroom is algorithmic, not tiling.

## Numerics: why FP64 (the binding constraint of this task)

Tolerance is `rtol=atol=1e-3` against the deterministic cuDNN FP32 oracle. On the ranked
shape outputs have std ≈ 362 and |out| mean ≈ 289, so the tolerance is dominated by
`1e-3*|ref|`, i.e. ~0.29 on average but only `1e-3` near zeros, where the oracle's own
FP32 rounding error (≈ 6e-4 absolute measured) already uses a large share of the budget.
Measured error, ranked shape (max |diff| / allowed tolerance ratio, 0 = pass):

| method | max ratio | verdict |
|---|---|---|
| cuDNN FP32 (same path) | 0.00 | pass, but 2.96 s |
| TF32 conv | 400+ | fail |
| FP16 / bf16 inputs | 360 / 2650 | fail |
| FP16 3-term split, FP32 accum | 124 | fail |
| im2col + FP32 GEMM | 1.70 | fail |
| width-FFT FP32 | 1.85 | fail |
| width-FFT FP32 transform + FP64 GEMM | 0.41 | pass |
| **FP64 FFT (delivered)** | **0.33** | pass |
| im2col + FP64 GEMM | 0.33 | pass, 255 ms |

Any reduced-precision family is 2–3 orders of magnitude outside tolerance because the
reduction is 131k terms long; FP64 is the only formulation that passed every test row
with margin. Legitimate and inside the rules: tolerance is a resource, but here only
FP64 (or equivalently exact splitting, which was too slow) fits.

## Delivered algorithm

Strip-wise 2D FFT convolution, one batched GEMM for the whole channel contraction:

1. Kernel spectrum: pad the flipped (for correlation→convolution) kernel to
   `(nfu=64, nv=288)` and `rfft2`.
2. Image: split into 7 horizontal strips of 33 output rows, zero pad each to
   `(64,288)`, `rfft2`. 288/64 are cuFFT-friendly (2^a3^b5^c) sizes.
3. Contract: reorganise to `(nfu*nfv=9280, C, B*strips)` and run one
   `bmm((9280,128,128), (9280,128,7))` — the channel sum for all 9280 frequencies in
   a single cuBLAS call. Per-output work drops from C*K²=131k MACs to C MACs.
4. `irfft2`, crop the valid region `[kh-1:, kw-1:]` per strip and write strips into the
   caller's `output` buffer (starter convention preserved: write into `output`, return it).

Cost breakdown at the ranked shape (5-run profiler average, 21.1 ms/call):
rfft2 6.4 ms, padding/copies ~6.6 ms, height FFT 3.3 ms, batched GEMM 1.9 ms,
irfft2/ifft ~0.7 ms, rest launches.

## Explored and rejected

* cuDNN variants (channels_last, benchmark mode): 2.96–2.98 s, no gain.
* im2col + FP64 GEMM: 255 ms, correct (pass, 11.6x) — first keeper, but GEMM at
  M=50625/K=131072/N=128 is only ~11 TFLOP/s on A100.
* width-only (1D) FFT with an explicit KH shift-add: 21–27 ms, correct; superseded by
  the strip 2D version which removes the KH-fold.
* 2D FFT on the whole 256x256 image (n=288²): 105 ms — a single huge frequency bmm
  (5.2M term) is bandwidth bound; strips keep the bmm compact.
* fp32/bf16/half/tf32 families: all fail tolerance (table above).
* FP64 cuDNN conv2d: 338 ms, correct but slower than the FFT route.

## Dependencies / hardware

Python 3.12, PyTorch 2.8.0+cu128, CUDA 12.8, Triton 3.4 (unused), 1x NVIDIA
A100-SXM4-80GB (108 SMs, 40 MB L2). Only `torch` is required — no custom builds, no
cuda extension, no compile step, no `stream` substring in the submission.

## Post-c003 tuning (measured locally, not officially scored)

After c003 passed, a strip-height sweep of the same FP64 formulation (isolated A/B runs,
L2 cleared, 9 reps, median) gave: strip target 8 -> 26.9 ms, 16 -> **17.8 ms**,
24 -> 20.5 ms, 32 -> 21.3 ms on the ranked shape. A smaller strip shortens the height FFT
and the per-frequency GEMM rows, so `nfu=48` (strip 17) wins; the delivered c003 uses the
32-row strip because that snapshot was the one taken through the official pipeline.
FP32 transforms with an FP64-complex contraction measured 18.7 ms at ratio 0.38 (still
passing but with less margin), and pure complex64 measured 12.7-15.0 ms at ratio
0.51-0.67, i.e. correct on all 9 public shapes across 20 seed/shape combinations but with
only 1.5-2x tolerance margin; it was not shipped because an unvalidated precision change
close to the deadline is a bad trade against a passing 21.3 ms keeper.

## Limits / remaining headroom

* The stripped FP64 variant with a 16-row strip target is ~17.8 ms, i.e. a further ~17 %
  over the delivered 21.3 ms; it is a one-constant change in `_TARGET_STRIP` (16 instead of
  32) and was not pushed through the official scorer before the deadline.
* The FP64 transforms (≈ 8 ms of the 21 ms) are the next target: FP32 transforms with an
  FP64 channel contraction pass at ratio 0.38-0.41 and measured 18.7 ms; complex64
  throughout is correct in every tested case but leaves only ~1.5x margin.
* Further gains would need a custom kernel doing the strip transform + contraction in one
  pass (avoiding the 6 ms of padding/copy traffic) or an Ampere-native FP64 tensor-core
  path; neither was implemented inside the budget.
