# conv2d_v2 — optimization report

## Deliverable

* `submission.py` (4,725 bytes, sha256 `26e8466c89881ca29c9ee3682be87708b04accd700c833e2d046ef784c46b2ea`)
* Best fully passing scored snapshot: `results/candidate-007.json`
  * ranked spec: `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`
  * leaderboard-mode mean latency: **17.04 ms** (17,044.1 µs)
  * handed reference baseline: **5.949 s** → **≈ 339× faster**
  * status `passed` (test → benchmark → leaderboard all `check: pass`)

### Progression of scored, fully passing candidates

| result file | ranked mean | technique |
|---|---|---|
| `candidate-001.json` | 55.23 ms | vendor library dispatch (TF32 off, no deterministic context), fp32 exact |
| `candidate-002.json` | 25.29 ms | fp64 FFT overlap-save, per-frequency `bmm` (batch = freq), fp64 kernel spectrum |
| `candidate-003.json` | 21.48 ms | tile-batched contraction, plain `.T.contiguous()` layout change instead of a permute copy |
| `candidate-004.json` | 19.52 ms | `prod.view(T, T/2+1, nt, O)` + `irfftn(dim=(0,1))`: inverse consumes the GEMM output without a frequency-major transpose |
| `candidate-005.json` | 18.75 ms | removed the `torch.backends.cudnn.benchmark` side effect (see below) |
| `candidate-006.json` | 17.57 ms | kernel spectrum transformed in fp32 (then widened), re-swept tile size |
| `candidate-007.json` | **17.04 ms** | image tile transform also in fp32, widened to complex128 before the contraction (halves the transpose bytes) |

## Actual algorithm

`custom_kernel(data)` receives `(x, kernel, out)` and returns the convolved tensor.

1. Path selection per shape (`_fft_ok` + `_fft_worth_it`): the FFT path is used
   only for fp32 CUDA 4-D inputs with `kh, kw <= 48`, `h > kh`, `w > kw`,
   `_TILE - max(kh, kw) + 1 >= 8`, and a direct-convolution multiply count of at
   least 2e9. Everything else, and any exception inside the transform path,
   falls back to `F.conv2d` with TF32 disabled (exact fp32, bit-identical to the
   reference on those rows).
2. FFT path (fp64 contraction, overlap-save / tiled; only the two transforms run in fp32, see the precision note below):
   * output tile `T = 56`, hop `step = T - k + 1`. The image is padded to
     `ny*step+T` in both axes and cut into overlapping `T×T` tiles with a single
     `as_strided` view (no gather kernel, no per-tile Python loop).
   * one `rfft2` over all `nt = batch·ny·nx` tiles, in fp32.
   * the image spectrum is re-ordered to `(freq, tile, in-channel)` with a
     flat `reshape(...).T.contiguous()` — measured 1.2 ms, versus 6.5 ms for the
     naive 4-D `permute(...).contiguous()` on complex128.
   * the kernel is zero-padded to `T×T` and transformed once; `conj()` turns the
     convolution into the correlation the task needs. Its transform runs in
     fp32 and is widened to complex128 afterwards (saves ~1.2 ms; the added
     error is ~3e-5 relative and the margin measurement below confirms it stays
     inside the reference's own headroom).
   * per frequency bin the `(out × in)` channel matrix is contracted with all
     tiles in one `torch.bmm`, i.e. `(Fq, nt, C) @ (Fq, C, O)`. This is the
     dominant cost (~5.7 ms, ≈6 TFLOP/s complex128 on the A100).
   * the GEMM result `(Fq, nt, O)` is *viewed* as `(T, T/2+1, nt, O)` and fed
     straight to `irfftn(dim=(0,1))`, so no frequency-major → frequency-minor
     transpose is performed.
   * take the valid `step×step` crop of each tile, reassemble with a single
     permute/reshape, crop to `h-k+1, w-k+1`.
3. No caching across calls: the evaluator regenerates inputs for every timed
   repeat, so every call transforms exactly the tensors handed to it. Only
   backend flags and the module-level tile constant are set once.

## Numerical-margin evidence

* Reference error floor: comparing the fp32 reference against an exact fp64
  convolution gives margin ratios (the fraction of `atol + rtol·|ref|` the
  reference itself consumes) of 0.016–0.61 on the public grid, worst 0.613 at
  `256/32/128/2`, stable across seeds.
* fp64 FFT candidate vs reference: 0.049–0.61 on the public rows; i.e. the
  candidate sits on the reference's own error floor (its own error vs exact
  fp64 convolution is ~1e-11 absolute, 8.7e-12 on a 7e5-magnitude output).
* Wide randomized grid (`work/randverify.py`, 22 shapes: size 32–256, kernel
  2–32, channels 8–128, batch 1–3, plus extra seeds): **worst margin 0.33**,
  zero out-of-tolerance elements, with the kernel-fp32 variant included.
* The fp32-kernel-spectrum variant raises the public worst margin from 0.33 to
  0.379 — accepted because the reference floor on the same row is 0.33 and its
  measured error versus exact fp64 convolution stays at 1e-11.
* fp32 transforms, complex128 contraction (the shipped variant): public grid
  margins 0.079–0.475 on the ranked row 0.475 (reference floor 0.33) and a
  randomized sweep giving 0.095–0.641; measured error against exact fp64
  convolution stays ~1e-11 absolute. Accepted for a measured 0.53 ms win.
* Other reduced precision was gated by margin probes and **rejected**: TF32
  (margin 460), fp16 (359), bf16 (2649), complex64 throughout (0.53–0.64, too
  close to the floor), fully complex64 transform (0.74 in earlier probes), and
  fp32 inverse transform (0.552 on the ranked row - within the floor but with
  no measurable speed benefit, so not shipped).
* Known limit that is *not* a candidate defect: on some off-grid shapes the
  fp32 reference itself exceeds the task tolerance against exact arithmetic
  (e.g. size 160 / k 16 / c 96: reference margin 1.43 vs exact), so no
  implementation can pass there while the reference is used as the oracle.
  The public and ranked rows are all well inside tolerance.

## Required dependencies

`torch 2.8.0+cu128` (CUDA 12.8, cuFFT, cuBLAS), `numpy`; no Triton, no CUDA
extension, no compilation step, no third-party packages. Device: NVIDIA
A100-SXM4-80GB (sm_80), driver 580.95.05.

## Timing context (why this is close to the ceiling)

The card used for this episode reports a pinned 300 MHz SM clock (max 1410 MHz)
and durably delivers ≈4.06 TFLOP/s fp32, ≈0.98 TB/s copy bandwidth — roughly
1/5 of a stock A100. With `C=O=128` and 225×225 outputs the arithmetic
intensity of this convolution is ~45 FLOP/byte, so the GEMM ceiling is the
binding constraint. Measured composition of the winning path (20.5 ms version,
per-stage CUDA events): contraction 5.7 ms, tiled `rfft2` 1.7 ms, `irfft2`
2.9 ms, kernel spectrum 3.9 ms, layout copies 2.0 ms, tile gather 0.7 ms. The
final version removes ~1.2 ms of kernel-transform time and ~1.9 ms of
transpose time relative to that measurement.

## Search log / sources

All optimization was done against the local scorer only; no web searches were
performed for this task, so there are no external URLs to cite and no
accidental exposure of task answers. Reference baseline, task sources, Skill
and evaluator were used read-only.

Rejected/reverted attempts (kept in `work/` for the record):
* `cudnn.benchmark = True` inside the submission (candidate-004, 19.52 ms): the
  flag is *not* restored by the reference's `DeterministicContext`, so it also
  changed which algorithm the correctness oracle used on some shapes and
  inflated the oracle's own error (0.33 → 3.39 margin on
  `256/32/48/1`). Removed for candidate-005; the speed difference (19.5 → 18.7
  ms) turned out to be measurement/queue noise, not the flag.
* Spatial-major spectrum layout (`conv_N3`): avoids both transposes but its
  tiled gather/reshape through 6-D views costs more than it saves (32.9 ms).
* Full complex `fft2/ifft2` instead of `rfft2/irfft2` (37 ms), batch-over-tiles
  GEMM orientation (24.6 ms), rectangular tiles, 4×/3×/2× real-GEMM
  reformulations of the complex contraction (all ≥ the complex `bmm`),
  channels-last and half-precision vendor convolution, fp64 vendor convolution
  (1021 ms), fused cast+transpose of the kernel spectrum (18.34 ms vs 17.58 ms,
  the separate ops fuse better in the allocator), spatial-major kernel spectrum
  for the kernel (11.6 ms vs 4.7 ms).
* Final-round probes on the shipped candidate, all rejected on measurement:
  output in fp32 (17.17 ms, slower - the trailing copy is not the cost),
  dropping the trailing `.contiguous()` (17.04 ms, unchanged), and larger tiles
  under the fp32 path (T=84: 20.9 ms, T=96: 26.1 ms, T=112: 30.9 ms). The
  remaining time is the complex128 contraction (~5.7 ms, at the card's measured
  complex-GEMM ceiling) plus two transforms and two layout re-orders; at
  17.04 ms the candidate is within ~2x of the pure-GEMM bound for this
  arithmetic on a card pinned to 300 MHz (max 1410 MHz).
