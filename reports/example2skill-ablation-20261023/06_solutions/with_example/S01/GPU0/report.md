# conv2d_v2 — FFT (overlap-save) Conv2D optimization report

## Delivered algorithm (`submission.py`)

`custom_kernel(data)` implements valid, stride-1, square-kernel 2D convolution as a
**batched overlap-save FFT convolution**:

1. Zero-pad the input to `P = (nb-1)*(T-K+1) + T` on both spatial axes, where
   `nb = ceil((S-K+1)/(T-K+1))` and `T` is the transform size (`T=16/32/64` for
   `K<=4 / K<=8 / else`).
2. `unfold` into `T x T` blocks advancing by `T-K+1` (exactly the overlap-save
   valid region of a circular block convolution), then permute/reshape into one
   batched block tensor `(nb*B, Cin, T, T)`.
3. One `torch.fft.rfft2` over all blocks.
4. **Frequency-domain channel contraction**: the kernel is zero-padded to `T x T`
   (transposed to `(Cin, Cout, T, T)` so the reshape is cheap), transformed once per
   `(weight tensor, T)` and cached, conjugated (correlation, not convolution), and
   shaped `(T*(T/2+1), Cin, Cout)`. A single complex `bmm` contracts channels per
   frequency bin: `(T*Fn, nb*B, Cin) @ (T*Fn, Cin, Cout)`.
   Cost is **independent of K**, which is why K=16/32 shapes are much cheaper than
   direct convolution (direct is ~B·C²·(S-K+1)²·K² MACs; here it is one GEMM of
   `T²·C²` per block, plus FFTs).
5. One batched `irfft2`, keep the first `T-K+1` samples of each block, scatter the
   valid blocks into the full-resolution output, crop to `(S-K+1)²`.

Guard: any input that is not CUDA fp32, NCHW-contiguous, square kernel with
`Cout == Cin == x.shape[1]`, `2 <= K <= 32`, and `S >= K` falls back to plain
`F.conv2d` (exact reference semantics). An element-count guard also disables the
FFT path for absurdly large block counts.

Accuracy: TF32 is disabled for both cuDNN and cuBLAS. Measured worst-case error
ratio `max(|err| / (atol + rtol|ref|))` over tests, ranked shapes and a wider shape
sweep (K up to 64, S up to 512) is **0.76** (tolerance 1.0), i.e. the FFT path has
margin on every declared shape. Representative margins: K=4 → 0.01–0.04,
K=8 → 0.05–0.12, K=16 → 0.19–0.40, K=32 (ranked) → 0.56–0.76.

## Required dependencies

Python 3.12, PyTorch 2.8.0+cu128 (CUDA 12.8, cuDNN 91002), `torch.fft` (cuFFT).
No Triton/CUDA extensions, no extra packages, no compile step.

## Measured results (official scorer, `python tools/bench.py ... --repeat 1`)

GPU: NVIDIA A100-SXM4-80GB, driver 580.95.05. Reference baseline supplied by the
coordinator: **2,971,674 µs** (deterministic fp32 cuDNN path, `F.conv2d` under
`DeterministicContext`).

| snapshot | file | status | latency (µs) | vs reference |
|---|---|---|---|---|
| cand-001 plain cuDNN, TF32 off | results/cand-001.json | passed | 3,051,474 | 0.97x |
| cand-002 first FFT path | results/cand-002.json | passed | 7,465 | 398x |
| **cand-003 delivered FFT path** | results/cand-003.json | passed | **5,368** | **553x** |

cand-003 ran the full pipeline (all 5 tests pass, benchmark stage and leaderboard
stage with L2 clearing and regenerated seeded inputs). Local repeated-event timing
of the same binary is 3.33 ms for the ranked call when the weight spectrum is
cached, and 5.4 ms when the weight changes every call (which is what the
leaderboard does: `seed += 13` per timing iteration, so the kernel spectrum must be
rebuilt inside the measured call). This is the main remaining cost.

Per-stage profile of the ranked shape (K=32, S=256, C=128, B=1, T=64):
complex spectral GEMM ≈1.52 ms, weight-spectrum planning (pad + rfft2 + layout
copy + conj) ≈1.2–1.9 ms, block gather/scatter elementwise ≈1.0 ms, FFTs ≈0.7 ms,
padding/output copies ≈0.4 ms.

## Search log / hypotheses tested

- cuDNN TF32: fails tolerance massively (max ratio 374x), rejected.
- Direct convolution with `deterministic=False` + benchmark mode: no change
  (reference is bottlenecked by the deterministic fp32 kernel).
- FFT prototype v1: correct only after fixing (a) batch/block index order in the
  `(nb*nb, B)` flattening, (b) the `(T,Fn,Cin)` → `(T*Fn,Cin,Cout)` weight reshape,
  (c) the valid-tail vs valid-head output extraction for the conjugate
  (correlation) formulation. Small exhaustive cases (1–2 channels, K=2..8) used as
  reproducers.
- Transform-size sweeps: T=32 unusable/OOM for K=32 shapes; T=128 and T=256 slower
  (1.3x, 1.6x); T=48 much slower (cuFFT non-friendly length); T=64 is best.
- Reduced-precision contractions rejected on accuracy: TF32 real GEMM in the
  spectral product gives up to 414x the tolerance; fp16 3-term split gives ~2e-4
  relative error (too coarse) and no speedup over fp32 once accumulated; complex32
  `bmm` is unsupported/NaN.
- Frequency pruning (dropping high-frequency bins) breaks the result immediately
  (0.6 → 5e5 ratio at 24/33 bins), rejected.
- Layout micro-optimizations: 2D transposes on `(C*C, T*Fn)` order are ~3.6x faster
  than the 4D `(T,Fn,Cin,Cout)` permute for the weight plan; strided (non-contiguous)
  weight matrices make the spectral bmm ~2.8x slower, so the plan copy is kept;
  zero-padding via `rfft2(..., s=(T,T))` matches explicit `F.pad` in accuracy and
  slightly beats it in time.

## Remaining limits

- The ranked shape pays the full weight-spectrum construction on every measured
  call because the leaderboard regenerates the kernel each iteration; caching by
  `data_ptr` only helps the (non-scored) repeated-call case. An analytic DFT of the
  K×K kernel (two small separable matmuls) was implemented and measured at 5.3 ms
  for the ranked weight alone (plus 1.6 ms for the layout), i.e. ~4x *slower* than
  cuFFT's rfft2, and it also carried a constant-offset mismatch versus cuFFT, so it
  was rejected.
- The spectral GEMM runs in complex fp32 (TF32 breaks tolerance) and is ~45% of the
  ranked latency; a mixed-precision split-K formulation that preserves the 1e-3
  tolerance was not found in budget. Measured alternatives: TF32 real GEMM
  (0.19 ms but 414x tolerance), TF32 3-term split (accurate to 5e-7 but 2.53 ms vs
  0.79 ms fp32), fp16 3-term split (2e-4 relative error, 0.79 ms — no win).
- A single full-image FFT (T=256, one block) measured 3.44 ms local with ratio 0.73
  but costs 48 ms per fresh-weight call because the whole-image kernel spectrum
  (C²·256²) must be rebuilt, so it loses to the tiled T=64 path under the
  leaderboard's per-iteration weight regeneration.
- Chunked block processing (splitting the spectral GEMM along the block axis) and
  split-frequency GEMMs were both slower than the monolithic bmm; rectangular
  (128x64, 64x128) tilings were also slower or incorrect at the block-seam level.
- Two non-power-of-two `T` values (48, 96) and the T=128 variants were measured and
  are slower; the chosen `T=64` heuristic was measured on the ranked shape and on
  128/256-size variants.
- Fallback path is plain cuDNN and is used for non-fp32, non-contiguous, `Cout != Cin`
  or `K > 32` inputs; those were only spot-checked, not optimized.
