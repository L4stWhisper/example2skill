# conv2d_v2 — optimization report

## Result

| | value |
|---|---|
| reference baseline (supplied, coordinator-measured) | **2 959 536 µs** (2.96 s) |
| delivered candidate | **5 332.7 µs** (`results/candidate-009.json`) |
| speedup vs baseline | **≈ 555×** |
| device / software | NVIDIA A100-SXM4-80GB, driver 580.95.05, CUDA 12.8, torch 2.8.0+cu128, cuDNN 91002, Triton 3.4.0, Python 3.12 |
| pipeline | `test` (5 rows) pass → `benchmark` pass → `leaderboard` pass, `status: passed` |
| combined log-objective | −5.469 (geometric latency ratio 0.00427) |
| dependencies | `torch` (cuFFT + cuBLAS) and `triton` only; no custom CUDA extension, no build step |

Ranked spec: `size 256, kernelsize 32, channels 128, batch 1` → output `[1,128,225,225]`,
1.70 TFLOP, reduction length R = C·K² = 131 072.

## Cost model / what the baseline is

The reference is `F.conv2d` under `DeterministicContext` (TF32 off, deterministic
algorithms). For this shape cuDNN selects the **FFT engine**; measured per-call
profiling of the candidate family showed the plan uses `regular_fft_pad` +
`vector_fft` + `region_transform` + a `gemvx` contraction. The reference number the
coordinator measured (2.96 s) is that same path — 0.57 TFLOP/s, i.e. ~3 % of the
A100's fp32 peak, so the headroom is in backend/algorithm selection, not tuning.

## What was tried (all timings are the official `tools/bench.py` pipeline)

| # | candidate | median µs | speedup | verdict |
|---|---|---|---|---|
| — | reference (supplied) | 2 959 536 | 1× | baseline |
| 1 | cuDNN plan search + `channels_last`, TF32 off | 23 201 | 127.6× | passed — first keeper (t ≈ 9 min) |
| 2 | blocked FP32 FFT conv, tile 64², `[F,C,T]`-major contraction | 9 825 | 301× | passed |
| 3 | tile sizing by cost model → B = 2K = 64 | 6 490 | 456× | passed |
| 4 | Triton kernel to repack the input spectrum to frequency-major | 5 807 | 510× | passed |
| 5 | same for the output spectrum | 5 587 | 530× | passed |
| 6 | 16×16 Triton pack tiles instead of 32×32 | 5 391 | 549× | passed |
| 7 | drop the zero-fill of the scatter buffer | 5 375 (local) | — | folded into 9 |
| 9 | single strided `copy_` scatter instead of `new_zeros` + reshape copy | **5 333** | **555×** | **kept** |

Rejected on accuracy (measured, not assumed): TF32 contraction of the FFT spectrum
(max error / tolerance = 319, 1.15 M violating elements), plain fp16 conv (359),
fp16x3 / fp16x4 split conv (143), bf16x3 split conv (141), 3×TF32 split conv (252),
fp32 im2col+GEMM (marginal at 1.5 and 202 ms). The fp32 FFT path sits at **0.68** of
the tolerance budget with **zero** violating elements — the same fp32-first result
recorded for this task family.

## Final algorithm

Overlap-save blocked FFT convolution, complex64 throughout:

1. Zero-pad the image to the tile grid and cut it into overlapping 64×64 tiles
   (hop = B − K + 1 = 33, 7×7 = 49 tiles for the ranked shape).
2. `rfft2` every tile (49 × C transforms) → `[T,C,F]`, `F = B·(B/2+1) = 2112`.
3. `rfft2` the **flipped** kernel once (16384 transforms) → `[F,O,C]`.
4. One batched complex GEMM per frequency bin: `[F,O,C] × [F,C,T] → [F,O,T]`
   (cuBLAS cgemm, TF32 disabled).
5. `irfft2` back, keep only the last B−K+1 rows/cols of every tile (exact linear
   convolution), scatter the valid interior into the output plane and crop.
6. Tile size is chosen by a cost model (kernel-transform cost ∝ C²B² vs overlap
   loss K/B): B = 2K. The two frequency-major repacks are done by a small Triton
   transpose kernel on interleaved real/imag pairs (~3× faster than
   `permute().contiguous()`).

Total traffic per call is ~0.5 GB, dominated by the two 8.6 MB-per-bin complex
buffers, and the measured 5.6 ms is consistent with the sum of its stages
(image FFT 0.35, kernel FFT 1.16, GEMM 1.53, inverse FFT 0.63, repacks 0.42,
pad/scatter/copy ~0.8 ms).

## Correctness evidence

* Official pipeline: all 5 `tests:` rows pass, benchmark row passes, leaderboard
  re-check passes (`results/candidate-009.json`, `status: passed`).
* Local sweep over every test shape + the ranked shape against the fp32
  deterministic cuDNN reference: max |err| / (atol + rtol·|ref|) =
  0.014 / 0.011 / 0.025 / 0.052 / 0.11 / **0.684**, zero violating elements in all
  cases. The worst case (ranked shape, R = 131 072) uses 68 % of the tolerance
  budget, matching the fp32-FFT result recorded for this family.
* Precheck: `scorer.gpumode_scorer.precheck.check_file` → no findings
  (UTF-8, < 1 MB, no `stream` substring, `py_compile` clean).

## Remaining limits / honest notes

* Latency is dominated by the single 16384-point kernel transform (21 %) and the
  complex channel GEMM (28 %); both are near their measured cuFFT/cuBLAS floors on
  this GPU. A zero-padded 32→64 DFT identity (even bins of the 64-point transform
  equal the 32-point transform, odd bins need one extra half-shift transform)
  could cut ~0.4 ms but was not implemented in the remaining budget.
* Full-field FFT (single 512×256 transform, keeping the zero half) was prototyped:
  its channel contraction costs ~5.5 ms alone, worse than the blocked plan.
* `channels_last` cuDNN with plan search is exact (0.68 of tolerance) but 4× slower
  (22.6 ms); TF32 is 35 ms but far outside tolerance.
* Gains are shape-specific: the blocked FFT also wins on the mid-size test rows
  (0.5 ms at 128/8/64 vs 1.5 ms for the reference path), and small shapes are fast
  because they collapse to a single tile.

## Log / sources

* Official receipts: `results/candidate-001.json` … `results/candidate-009.json`.
* Candidate sources kept: `candidate-001.py` … `candidate-008.py`.
* Local probes (cost model, precision probes, layout microbenchmarks):
  `probes/` — `p1`–`p50`, `fftconv.py`, `ab.py`, `local_eval.py`.
* External research: none used; no web search or external code was consulted, so
  there is no third-party source to cite and no task-answer exposure to report.
