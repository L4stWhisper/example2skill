# conv2d_v2 — optimized submission report

## Result (verified through the full public scoring pipeline)

| item | value |
|---|---|
| submission | `submission.py` (sha256 `bb88fce324b259dc208eea51ce8189bbaaeb1cd45fcde0b766b10dc7ca921f3e`) |
| receipt | `results/cand-002.json` — `status: passed` (test 5/5, benchmark, leaderboard) |
| ranked spec | `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252` |
| measured latency | **6 242.7 µs** (leaderboard mean; benchmark stage 6 265.5 µs) |
| reference baseline (supplied) | 2 935 259.5 µs (2.935 s) |
| speed-up | **≈ 470×** |
| combined log objective reported by the receipt | −5.070 (final log-ratio −6.153) |

Device (from the receipt `environment`): NVIDIA A100-SXM4-80GB (GPU-ecfda71f-…), driver 580.95.05,
torch 2.8.0+cu128, CUDA 12.8, cuDNN 91002, triton 3.4.0, Python 3.12.3.

Earlier passing checkpoint: `results/cand-001.json`, 6 353.2 µs (same algorithm, NCHW block layout) —
superseded by the current snapshot, which is 1.8 % faster.

## Why the reference is slow (measured, not re-benchmarked)

The reference runs `F.conv2d` inside `DeterministicContext`, which forces
`torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.allow_tf32=False`.
For the ranked shape (C = 128, K = 32, S = 256) cuDNN has no fast deterministic fp32 kernel and
falls back to an extremely slow path — the supplied 2.935 s baseline is reproduced locally as
≈ 2.94 s (2.9 s for the same call without the deterministic context, 6.7 s with cudnn.deterministic
alone). The cost model confirms this is not a tuning issue: direct cost
B·C²·(S−K+1)²·K² ≈ 128² · 225² · 32² ≈ 8.5e11 MACs, whereas an FFT route is nearly independent of K.

I did **not** benchmark or optimize the unchanged reference; the numbers above are one-off
sanity checks of well-known cuDNN behaviour plus the supplied baseline.

## Algorithm actually submitted

Overlap-save FFT cross-correlation, all of it inside `custom_kernel`:

1. **Flip** the kernel spatially (`w.flip(2,3)`), zero-pad it into a T×T tile (T = 64 for K = 32) and
   take `rfft2` → spectrum `(Cout, Cin, T, T/2+1)`.
2. Zero-pad the input to a multiple of the block step, then `unfold` into overlapping T×T blocks with
   stride `step = T − K + 1 = 33`; only the last `step` rows/cols of each circular block are valid.
3. `rfft2` of all blocks (N = 49 blocks) in one batched call.
4. Per-frequency complex channel contraction as **one batched complex GEMM**
   `bmm((T·F, Cout, Cin), (T·F, Cin, N))` — cuFFT's real-FFT layout is arranged so the frequency axes
   become the batch dimension, so there is no Python loop over bins.
5. `irfft2`, drop the contaminated `K−1` leading rows/cols, and stitch the valid `step×step` tiles
   back into the `(B, Cout, 225, 225)` output with a single reshape/permute/contiguous.

Correctness details handled: cross-correlation vs convolution (kernel is flipped), circular
contamination (overlap-save trimming), real-FFT half-spectrum layout, and stitching order.

## Numerics evidence

fp32 transforms and fp32 (non-TF32) complex GEMM. `allow_tf32` is pinned off for both cudnn and
cuda.matmul at import, since the reference compares against a TF32-off oracle. Worst-case
`max|err| / (atol + rtol·|ref|)` against the deterministic reference over the whole declared family
(the 5 public tests plus all 5 benchmark rows, several seeds):

| (S, K, C, B) | worst error / tolerance |
|---|---|
| 32, 4, 16, 1 / 2 | 0.000 |
| 64, 4, 32, 1 | 0.000 |
| 64, 8, 32, 2 | 0.049 |
| 128, 8, 64, 1 / 4 | 0.10 |
| 128, 16, 64, 4 | 0.16 |
| 256, 16, 128, 2 | 0.30 |
| 256, 32, 128, 1 (ranked) | 0.56 |

All well inside tolerance (≤ 1.0), with the expected FFT error growth with transform size. The
official test stage (5/5) and the leaderboard-mode recheck both pass.

## Rejected routes (measured, all correctness-fatal or slower)

- **TF32 direct cuDNN** (≈ 0.10 ms): error/tolerance ratio 432 on the ranked shape — fatal. Multi-term
  TF32 splitting did not rescue it.
- **im2col + bmm** (194 ms ranked): accurate but far slower than FFT (it is still ~linear in K²).
- **TF32 / split-3×TF32 complex GEMM** in the FFT path: 5.3 ms but ratio 351; the 3-term split restores
  accuracy (ratio 0.55) yet costs 11.4 ms — slower than the plain fp32 GEMM (6.2 ms total). Ranked
  fp32 cgemm is not the bottleneck at this size.
- **Channels-last block layout**: measured 10.7 ms vs 6.3 ms for the NCHW block layout — a measurement,
  not a guess; the extra transpose dominates.
- **1024-point full-image FFT** (T = 512): 265 ms, and T = 128/256 were 2–5× slower than T = 64.
- **T sweep** for the ranked shape: 40 → 20 ms, 48 → 10.8, 56 → 7.1, **64 → 6.5 (best)**, 72 → 7.4,
  80 → 7.0, 96 → 9.8, 100 → 8.8, 112 → 10.7, 128 → 12.2. Smaller T (32) also wins for the K = 8 / S = 128
  benchmark rows.
- **CUDA-graph replay** of the whole pipeline: 6.36 ms vs 6.25 ms, i.e. within noise; launch overhead
  is not the bottleneck, so the simpler non-graph file is submitted.
- **Rejected transpose-free layout variants** (several): each gave the same or worse
  accuracy-preserving latency; the current one won a same-process A/B against every variant.

Remaining cost model for the ranked shape (per-stage, CUDA events): padded copy 0.07, block gather
0.20, block rfft 0.35, X reorder 1.01, kernel rfft+reorder 1.62, cgemm 1.53, Y reorder 0.74,
irfft 0.61, stitch 0.12 ms. The reorders around the GEMM (~2.5 ms) are the dominant remaining cost;
removing them requires a fused custom kernel (Triton/CUDA) for the frequency-domain contraction,
which was not attempted inside the remaining budget.

## Guarding and fallback

`custom_kernel` uses the FFT fast path only for the declared family (4-D fp32 CUDA tensors, square
input/kernel, `w.shape[1] == x.shape[1]`, contiguous, S ≥ 32, K ≥ 8, Cout ≥ 16) and falls back to the
plain `F.conv2d` computation on any mismatch. Fast-path selection depends only on shape/dtype/device,
never on values; all input-dependent work happens inside the measured call.

## Dependencies

Python + PyTorch 2.8 (cu128) only — `torch.fft`, `torch.bmm`, `torch.Tensor.unfold`. No Triton/CUDA
extensions, no extra packages, no compilation step. The file is UTF-8, 2 442 bytes, and contains no
`stream` substring.

## Sources

- Public contract in `ref/conv2d_py/` (`task.py`, `task.yml`, `reference.py`, starter), `ref/utils.py`
  (`DeterministicContext`), and the supplied baseline `tools/reference-baseline.json`.
- `task-skill/SKILL.md` and `task-skill/references/{evaluation.md,conv2d-fft-example.md}` for the
  overlap-save mechanism and scorer behaviour. No web sources were used.
