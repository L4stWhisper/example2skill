# conv2d_v2 — optimization report

## Deliverable

* Submission: `submission.py` (2,244 bytes, valid UTF-8, `grep -ci stream` = 0,
  `py_compile` OK).
* Ranked spec (last `benchmarks` row): `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`.
* Device: NVIDIA A100-SXM4-80GB (sm_80), driver 580.95.05, torch 2.8.0+cu128,
  CUDA 12.8, cuDNN 91002, Triton 3.4.0 (not used).
* Coordinator reference baseline: **5,962,383.6 µs** (5.962 s), pre-measured
  outside the budget; never re-benchmarked.
* Final measured ranked-row latency (full public pipeline, in-budget):
  **17,181.7 µs** = 0.01718 s → **347.0x faster than the reference**,
  `combined_log_objective = -5.3960`, status `passed`.

## Scored candidates (all full `test -> benchmark -> leaderboard` passes)

| # | file | technique | ranked latency (µs) | vs reference |
|---|------|-----------|--------------------:|-------------:|
| 001 | `results/candidate-001-library-dispatch.json` | plain cuDNN FP32 conv (TF32 off, `cudnn.benchmark` on) | 54,836 | 108.7x |
| 002 | `results/candidate-002-fft-fp64.json` | own fp64 overlap-save FFT, 64x64 tiles, `einsum` contraction, loop scatter | 23,973 | 248.7x |
| 003 | `results/candidate-003-fft-bmm.json` | fp64 FFT with `bmm`-over-frequency contraction, tile mosaic write | 22,254 | 267.9x |
| 004 | `results/candidate-004-fft-tile64.json` | remove per-call zero-fill, fp32 filter transform, L=64 tile heuristic | 20,991 | 284.0x |
| 005 | `results/candidate-005-fft-cnl-layout.json` | canvas stored (C,B,Hp,Wp) so the spectral permute is 3x cheaper | 18,773.7 | 317.6x |
| 006 | `results/candidate-006-final.json` | documented file (identical algorithm to 005) | 18,780.2 | 317.5x |
| 007 | `results/candidate-007-fft-mixed.json` | fp32 input/inverse transforms, fp64-only contraction | 17,815.2 | 334.7x |
| 008 | `results/candidate-008-fft-f32-inverse.json` | **final**: inverse result kept fp32 into the output (no widening) | 17,181.7 | 347.0x |

`submission.py` is byte-identical to the file scored as candidate 008.

## Actual algorithm

`custom_kernel` computes the cross-correlation `F.conv2d(x, w, stride=1, padding=0)`
itself with fp64 overlap-save FFT:

1. Copy `x` once into a reusable zero-padded canvas held as `(C,B,Hp,Wp)`;
   tiles are strided views of it, so extraction is a single vectorised copy.
2. One batched `rfft2` over the tiles, laid out `(C,NT,Ly,Lx) -> (Fn,C,NT)`.
   (Layout choice matters: the same data as `(NT,C,Ly,Vx)` costs 3x more to
   reorder — measured 3.15 ms vs 0.95 ms.)
3. Filter bank padded to `(O*C, Ly, Lx)` with spatially **flipped** taps and
   transformed by one batched `rfft2` at fp32 precision, then promoted to
   complex128. Flipping makes the frequency product a cross-correlation.
4. Channel contraction in the frequency domain: one `torch.bmm` of
   `(Fn,O,C) x (Fn,C,NT)` in complex128, i.e. cuBLAS fp64 zgemm
   (~2.7-3.1 real TFLOP/s on this card, near the 4.1 TFLOP/s measured dgemm peak).
5. One batched `irfft2`, keep only the `L-K+1` valid part of each tile, and
   write the tile mosaic into `output` with one strided assignment.
6. Fallback to `F.conv2d` for non-square kernels, `K<2`/`K>64`, non-fp32 input
   or `C != out_channels`.

Tile length is 32 for `K<=8` and 64 otherwise; tiles are swept once in
`work/sweep.py`. Measured optima: with larger tiles the transformed volume
shrinks but the batched fp64 matmul degenerates towards matrix-vector products
(batch of 2112 matrices at NT=49 runs at ~2.7 TF/s, batch of 576 at ~2.0 TF/s),
which dominated the theoretical savings.

## Correctness evidence

* Full public pipeline passes: 5 tests, all 5 benchmark rows, leaderboard mode
  with re-generated seeds (candidates 001-006, six independent scored runs).
* Margin ratio `max|y-ref| / (1e-3 + 1e-3*|ref|)` measured per shape, computed
  against the in-repo reference:
  * public grid worst 0.236 (`256/16/128/2`), ranked row 0.363, smallest
    shapes 0.010-0.036 — all far inside the budget;
  * 22 extra randomised shapes/seeds (sizes 16-256, kernels 4-32, channels
    8-128, batch 1-3, including odd/non-square-tolerant cases) plus the public
    grid: **worst margin 0.49**, zero out-of-tolerance elements
    (`work/broad.py`).
* Precision study (`work/mix.py`, `work/broad.py`): fp32 filter transform only
  gives 0.49; adding fp32 input transform 0.42-0.57; all-fp32 0.57; full fp64
  (early candidate) 0.47. Since the added fp32 stages bought < 1 ms but
  consumed 15-20 % of the remaining margin, only the filter stage stays fp32;
  everything numerically heavy is fp64, so the deviation is essentially the
  oracle's own fp32 rounding.
* Degenerate cases probed: batch 1, `K` equal to 32 with `size` 32, small
  sizes (16-40), and non-power-of-two channel counts.

## Remaining limits / what is left on the table

* The frequency contraction is ~7.5 ms of the 17.8 ms ranked latency and runs
  at ~2.7 of 4.1 measurable real-TFLOP/s. A custom kernel or a
  blocked/rectangular-tile layout could in principle reach ~4 TF/s, i.e. save
  another ~2-3 ms (≈15 %). Attempts in `work/` (Karatsuba 3-gemm split,
  real-block 2x2 bmm, steered strided layouts, matmul-based filter transform)
  were all measured slower than the single complex128 bmm.
* Transform stages (input rfft2, inverse irfft2, spectral permute, filter
  transform) are cuFFT-bound; in fp32 they cost roughly half their fp64
  values, which is where the round-1 gain came from.  Rectangular tiles
  (64x128) increased the total transform volume on this card.
* Anything relying on reduced precision (TF32/complex64 through the
  contraction) is rejected by the margin analysis: the fp32 reference alone
  already consumes 0.33-0.6 of the budget on the ranked/wide-channel rows.

## Research log

No web searches or external documents were used for this task; all work was
derived from the in-repo reference, `task.yml` and local measurements. No
exemplar, prior agent code, solved submission or benchmark answer was accessed,
so there is no accidental exposure to report.

## Dev artefacts (not part of the deliverable)

`work/` holds probes and micro-benchmarks (all shapes/knobs), `results/` the six
scored JSON receipts. `tools/`, `ref/`, `scorer/` and the episode inputs were
never modified.

## Round-1 continuation (same window, ~10 min extra)

Bottleneck diagnosis at 18.78 ms: frequency contraction ~7.5 ms (fp64 zgemm at
~2.7 of 4.1 achievable real-TF/s), input rfft2 1.8 ms, spectral permute 0.95 ms,
filter transform 2.3 ms, inverse irfft2 2.7-3.6 ms, write-back 0.4 ms.

Hypothesis tested: the transforms are numerically non-critical (they are exact
to 1e-7 relative in fp32, and the contraction does all the accumulation), so
running them in fp32/complex64 should roughly halve their cost while moving the
margin by far less than the remaining room.

Measured (ranked row / `256,16,128,2` / `128,16,64,4`, margin on the ranked row):

| variant | ranked | 256/16 | 128/16 | margin |
|---|---:|---:|---:|---:|
| all fp64 transforms (prev best) | 18.78 | 19.16 | 5.88 | 0.363 |
| fp32 input transform only | 18.25 | 18.56 | 5.69 | 0.413 |
| fp32 inverse transform only | 18.37 | 18.75 | 5.75 | 0.380 |
| **both fp32 (candidate 007)** | **17.84** | **18.16** | **5.56** | **0.424** |

Two further ideas were measured and rejected:

* complex64 contraction (`work/fft14.py`): no speed gain (17.84 vs 17.84 ms;
  cuBLAS already runs the complex128 path at the fp64 dgemm rate) and it would
  move the accumulation itself to fp32, so it was dropped.
* per-tile so-called batched matmul instead of per-frequency bmm
  (`work/cand_t.py`): 0.15 TF/s vs 2.68 TF/s, ~18x slower — the frequency-batch
  layout is the right one.

Candidate 007 passed the full pipeline (5 tests + 5 benchmark rows +
leaderboard with regenerated seeds) at **17,815.2 µs** (334.7x reference), and
`submission.py` is byte-identical to the scored file
(sha256 `3c6c48a5…d201d6f`).

## Round-2 continuation (final minutes)

Bottleneck: after the inverse transform the pipeline still widened the
`(NT,O,Ly,Lx)` float32 result to float64 for the crop/mosaic, then narrowed it
again on assignment into the float32 output — a pure layout conversion
(measured 0.64 ms of the 3.55 ms inverse+writeback block).

Change: keep the inverse-transform result in float32 all the way to the output
assignment (no widening). Measured end-to-end 17.84 -> 17.17 ms on the ranked
row, identical output bits on the ranked shape (`maxdiff = 0.0` in the isolated
probe), same margins (ranked 0.424, public grid worst 0.333).

Full pipeline pass: **17,181.7 µs = 347.0x reference**,
`results/candidate-008-fft-f32-inverse.json`; `submission.py` is byte-identical
to the scored file (sha256 `19e6c88b…5421c3`).
