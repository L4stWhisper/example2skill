# conv2d_v2 — optimization report

## Result

| metric | value |
|---|---|
| reference (coordinator-measured, `tools/reference-baseline.json`) | **2 949 352.8 us** (2.949 s) |
| best passing candidate (`submission.py`, sha256 `554b8389…`) | **5 145.6 us** |
| speedup | **≈573×** |
| official receipt | `results/c002_fft.json` (`status: passed`) |

Earlier scored checkpoint: `results/c001_fp32.json` — plain cuDNN fp32 with TF32
disabled, **2 954 552.6 us** (1.00× vs reference). That was the "keeper first"
candidate (candidate #1, scored at ~22 min), which established a passing
baseline before the algorithmic work.

## Why the reference is slow, and what the cost model said

Ranked row: `size=256, kernelsize=32, channels=128, batch=1`
(input 1×128×256×256, kernel 128×128×32×32, output 1×128×225×225).

* MACs per output element = C·K² = 128·1024 = **131 072** (R ≈ 1.3·10⁵).
* Total = 2·C²·K²·S²·B ≈ **1.7 TFLOP** (fp32).
* Bytes read+written ≈ 33.5 MB + 8 MB → arithmetic intensity ≈ 43 FLOP/byte,
  firmly compute bound.

The reference runs under `DeterministicContext` (TF32 off, deterministic
algorithms). Measured on this A100-SXM4-80GB: plain fp32 cuDNN *without*
deterministic mode is 22–70 ms, but with `torch.use_deterministic_algorithms(True)`
+ TF32 off the same call takes **~2.9 s** (cuDNN falls back to a deterministic
non-TF32 engine). An fp32 tensor-core GEMM is only ~12 TFLOPS here, so 1.7 TFLOP
alone is ≥150 ms — direct O(C·K²) convolution cannot get near the roofline.
That motivated an **algorithmic complexity break**, not tuning.

## Algorithm delivered: overlap-save FFT convolution (fp32, single file)

Per call, entirely inside `custom_kernel`:

1. Zero-pad the input to `P = 262` (7×7 blocks of `M = 64`, step `V = M−K+1 = 33`).
2. `unfold` the padded image into one 5-D view of `nb² = 49` blocks of 64×64
   (a pure strided view, no data copy), then `rfft2` all blocks in one batched
   cuFFT call — `[1,128,49,64,64] → [1,128,49,64,33]`.
3. Flip the kernel (convolution vs correlation), pad it into a cached 64×64
   buffer, one `rfft2` → `[128,128,64,33]`.
4. Channel contraction in the frequency domain: one batched **complex64 GEMM**
   `[2112,128,128] @ [2112,128,49]`. Cost drops from `O(C·K²)` per output to
   `O(C·C)` per frequency bin — ~1000× fewer multiply-adds than direct conv.
5. Batched `irfft2`, discard the circular-corruption margins
   (`K−1 = 31` samples per block edge), tile the valid interiors back and crop
   to 225×225. Result is written into the caller's `output` buffer and returned,
   matching the starter convention exactly.

Reusable zero-filled scratch buffers (`_BUF`) are keyed by shape; nothing
input-specific is cached — every transform, GEMM and copy happens inside the
measured call. Block size `M` is chosen from a 2/3/5-smooth table; a measured
sweep over `M ∈ {48,56,60,64,68,72,75,80,96,128,160,192,256}` picked
**M = 64** (5.1 ms; the neighbours 60/80 were 5.5 ms, larger sizes 8–45 ms).

## Precision evidence (tolerance is the binding constraint)

The reduction per output is 131 072 terms, so this was decided by measurement,
not by rule. Error/tolerance ratio (0 violations = pass):

| path | worst err/tol | violations |
|---|---|---|
| fp32 direct cuDNN (reference path) | — (oracle) | — |
| TF32 cuDNN conv | 432 | 1 555 078 |
| fp16 conv | 358 | 1 318 222 |
| bf16 conv | 2 649 | 5 211 566 |
| fp16 "3-term split" conv | 124 | 433 223 |
| TF32 in the FFT channel GEMM | 319–487 | >1.1 M |
| **fp32 FFT (delivered)** | **0.68** | **0** |

fp32 FFT lands at 0.68 of the budget (absolute max error ≈ 1.0e-3 on outputs up
to |y|≈2·10³), consistent with the reference's own measured error vs an exact
fp64 computation (worst ratio 0.097 on 4000 sampled outputs). Verified across
5 seeds at the ranked shape (0.576–0.684, all 0 violations) and at every other
test/benchmark row (0.010–0.35, 0 violations). **TF32 in the contraction is not
admissible**; fp32 was.

## What was tried and rejected

* cuDNN TF32 / channels-last / `cudnn.benchmark` variants: 22–87 ms and they
  fail tolerance outright (worst ratio 432).
* im2col + GEMM (fp32 or TF32): mathematically right but the patch matrix is
  26 GB at this shape (`6480000×1024`), and the shift-sum GEMM formulation
  (1024 rank-128 `addmm` calls into 4 accumulators) measured 230 ms fp32 /
  153 ms TF32 — 45× worse than FFT.
* Full-image FFT (N=288/320/384): 5–45 ms of cuFFT traffic plus a 33 MB
  intermediate per transform; blocked overlap-save is strictly better here.
* Native fp64 convolution: OOM at this shape (49 GiB request).
* Real 2×2 block GEMM and Karatsuba 3-GEMM reformulations of the complex
  contraction: 3.0–3.4 ms fp32 vs 2.27 ms for the complex64 batched GEMM.
* fp16/TF32 contraction (would have been 1.1–1.9 ms): rejected on accuracy.

## Remaining limits

* Endpoint 5.15 ms is dominated by the two cuFFT stages (`rfft2` 0.34 ms,
  `irfft2` 0.78 ms batched, kernel `rfft2` 0.86 ms) and the 2.27 ms complex
  GEMM; a custom Triton/FFT-free kernel with fp32-accurate tensor-core math
  (e.g. 3×TF32 split-K with error compensation) is the main unexplored family.
* Accuracy margin is 0.68 of tolerance — enough headroom for margin changes but
  not for any TF32/fp16 contraction without a compensated scheme.
* Buffers cost ~500 MB of VRAM at the ranked shape (fine on 80 GB).
* Everything above was measured on this A100-SXM4-80GB, torch 2.8.0+cu128,
  CUDA 12.8, cuDNN 9.10.02, Python 3.12; no other dependencies beyond PyTorch.

## Reproduction

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```
`submission.py` is UTF-8, <1 MB, contains no "stream" substring, and is
byte-identical to the passing snapshot in `results/c002_fft.json`.

## Second-round search (continuation, same window)

"003" was not built; instead the remaining dominant cost was attacked from four
angles, each measured against the still-passing `best.py` (5.10–5.14 ms local):

| hypothesis | experiment | result |
|---|---|---|
| The batched complex GEMM wastes lanes because N=nb²=49 is not a multiple of 8 | pad the GEMM N dimension to 56/64/80 | flat: 1531/1531/2998 µs vs 1530 µs — GEMM cost does not scale with N here, so padding buys nothing |
| Block-batching the GEMM (batch = 49 blocks, N = 2112 spectra) is better than freq-batching | restructure to `[49][128×128]@[128×2112]` with broadcast weights | not constructible without materialising a 49×128×128×2112 weight copy (OOM); freq-batched orientation is already the better shape |
| The intermediate `Y` permute+copy before `irfft2` is significant | `irfftn` with axes (1,2) to avoid the copy (varC), and a transposed-weight GEMM that emits the irfft layout directly (varD) | varC 7687 µs (worse), varD 7173 µs and numerically wrong → both rejected; the copy is cheap relative to cuFFT |
| M=64 might be beaten after warm-up effects (earlier sweep had one 10.6 ms outlier) | re-sweep M ∈ {56, 64, 80} on the shipped code | 5957 / **5097** / 5550 µs — M=64 confirmed, matching the official 5145.6 µs |

Profiler breakdown of the shipped kernel (5 iterations, self CUDA): complex GEMM
`ampere_cgemm_64x64_nn` 29.7 %, elementwise/staging kernels 25.7 %,
forward `regular_fft`+`vector_fft_r2c` 25.9 %, `vector_fft_c2r` 3.9 %. So the
endpoint is split almost evenly between cuFFT and the complex GEMM; the only
path to a large further gain would be eliminating one of them (e.g. a fused
Triton FFT-conv or an fp32-accurate compensated tensor-core direct kernel),
which does not fit the remaining window. `submission.py` (sha256 `554b8389…`)
remains byte-identical to the officially passing snapshot `results/c002_fft.json`.
