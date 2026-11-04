# conv2d_v2 — overlap-save FFT convolution

## Result

| snapshot | algorithm | scored latency (µs) | status | wall checkpoint (s) |
|---|---|---|---|---|
| reference (coordinator) | cuDNN under deterministic/TF32-off | 2 952 606 | baseline | — |
| `results/c001.json` | FFT overlap-save, 4-D permute layout, T from `_pick_t` | 8 685.7 | passed | 773 |
| `results/c002.json` | + 2-D-transpose layout (3× cheaper copies) | 5 263.9 | passed | 1607 |
| `results/c003.json` | + per-shape T tuning (T=80 for K=32) | 5 705.0 | passed (regression) | 3183 |
| `results/c004.json` | T=64 for K=32 again, tuned T elsewhere | **5 254.1** | passed | 3246 |

Final deliverable `submission.py` == the c004 snapshot: **5254 µs vs 2 952 606 µs reference
(≈ 562× faster)**, `status: passed` on the unchanged public scorer.

## Actual algorithm

Frequency-domain (overlap-save) convolution, all in fp32/complex64:

1. **Kernel** — flip spatially (conv2d cross-correlates, the FFT product convolves) and
   transpose to `(C_in, C_out)`, write it into the top-left `K×K` corner of a *persistent*
   zero buffer `(C_in, C_out, T, T)` (padding costs nothing per call), then `rfft2`.
   Layout is transposed to `(F = T·(T/2+1), C_in, C_out)` with a **2-D** `reshape(...,F).t()`
   transpose (measured 3× faster than the equivalent 4-D permute on this card).
2. **Input** — zero-pad to `nb·(T−K+1)+K−1` square, take `as_strided` overlapping `T×T`
   blocks with hop `T−K+1`, fold batch into the block batch `N = B·nb²`, `rfft2`.
3. **Channel contraction** — one batched complex GEMM over the frequency plane:
   `(F, N, C_in) @ (F, C_in, C_out)`.
4. **Inverse + stitch** — `irfft2`, drop the `K−1` wrap-around-contaminated rows/columns of
   each block, stitch the valid `(T−K+1)²` tails into the output.

Guards: CUDA, fp32, 4-D, contiguous, square kernel, `C_out == C_in == input channels`,
`K ≤ S`, block count bounded; anything else (or any exception) falls back to
`F.conv2d` inside `torch.backends.cudnn.flags(allow_tf32=False, deterministic=True)`,
i.e. the reference's numerics context.

## Correctness evidence

* All 5 `tests:` rows pass in every scored run (`test` stage `check: pass`).
* Local oracle comparison (`ref/conv2d_py/reference.py`, rtol=atol=1e-3) on all test rows
  plus the ranked row: worst tolerance-utilisation ratio **0.75** on the ranked shape
  (K=32, C=128, S=256, B=1) and ≤0.39 on every other test row — a comfortable margin,
  error being ordinary fp32 FFT rounding. Ratios are stable across six seeds.
* Error **does not** shrink with larger T on this shape (0.54–0.75 for T = 48…112), so the
  window choice is not trading correctness for speed.

## Measured cost model for the ranked shape (T=64, C=128, N=49, F=2112, µs)

| stage | µs |
|---|---|
| weight spectrum (corner write + rfft2 + transpose) | 2000 |
| input pad + overlapping-block build | 250 |
| `rfft2` of blocks | 350 |
| spectrum 2-D transpose | 310 |
| complex batched GEMM | 1545 |
| result transpose | 324 |
| `irfft2` | 632 |
| trim/stitch | 150 |
| **total** | **≈5250 (matches scored 5254)** |

## Things measured and rejected

* `cudnn.benchmark` / deterministic flags on plain `F.conv2d` — no win (2907/2908 µs vs 2940).
* TF32 for the spectral GEMM: 395 µs vs 1550 µs, but error ratio **190–370× tolerance** (fatal).
  fp16 and 2/3-term fp16 or TF32 splits also fail (ratio 84–300).
* fp64 FFT: correct but 13–19 ms (A100 fp64 is 1:1 with fp32 here, and the transforms double).
* Half-plane (rows 0…T/2) spectrum to halve GEMM+transposes: the upper-half rows cannot be
  reconstructed exactly from the stored quadrant (verified numerically), so it is not usable
  as an `irfft2` input.
* Rectangular blocks (T_h × T_w), larger T (72…160), channels-last block layout, split
  frequency GEMM, real 2×2 block embedding of the complex GEMM, strided-operand GEMM,
  NaN-free low-precision variants — all slower or numerically invalid.

## Dependencies

Python 3.12, PyTorch 2.8.0+cu128 (CUDA 12.8, cuDNN 9.10.2), NumPy only for the harness.
No custom CUDA/Triton compilation, no extra queues, no cached input-dependent state
(only shape-keyed scratch/zero buffers, which are legal and value-independent).

## Remaining limits

* Weight-spectrum build (≈2 ms) is the dominant remaining cost; it is inherent because the
  scorer regenerates weights every iteration, and the `C_in·C_out` batch of transforms is
  already the minimum for a spectral method.
* The spectral GEMM (≈1.5 ms) is bound by complex64 SIMT throughput at 900 MHz SM clock
  (~20 GFLOP/s effective); TF32 would remove it but violates the 1e-3 tolerance.
* Direct cuDNN at this shape is ~3 s; a Winograd/FFT hybrid could in principle go lower but
  was not reachable inside the window.
* Single-run noise on this shared card is ±5–15 %; the c002/c004 difference (5264 vs 5254 µs)
  is inside noise, while c003's T=80 choice was a genuine 8 % regression.

## Sources

* Task contract, schema, reference and scorer shipped in this episode (`ref/`, `scorer/`).
* Method: standard overlap-save FFT convolution and cuFFT/cuBLAS layout behaviour — no
  external answer, exemplar or prior agent code was used; no web research was needed.
