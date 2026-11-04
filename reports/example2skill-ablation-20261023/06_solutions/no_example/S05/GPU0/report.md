# conv2d_v2 — optimization report

## Result

| item | value |
|---|---|
| reference baseline (coordinator, A100-SXM4-80GB) | 2 938 209.4 µs |
| **delivered candidate (officially passed)** | **5 378.7 µs** |
| speedup vs reference | **≈ 546×** |
| official receipt | `results/candidate-003-fft-blocked.json` (status `passed`) |
| earlier keeper | `results/candidate-002-fft.json` — 8 505.0 µs (≈ 345×) |
| previous family | `results/candidate-001.json` — 224 424 µs (≈ 13×) |

Device/driver: NVIDIA A100-SXM4-80GB, driver 580.95.05, CUDA 12.8, PyTorch 2.8.0+cu128.

## Final algorithm (`submission.py`)

Exact linear convolution computed by an **overlap-save tiled FFT convolution**, not by a
direct/im2col GEMM:

1. Zero-pad the input to a grid of tiles; tile size `S = 64` (smallest 2/3/5-smooth size
   `≥ 2·k−1` for `k = 32`), valid-tile size `to = S − k + 1 = 33`.
2. Place the flipped kernel at **modularly negative offsets** (`ii = (−arange(kh)) % S`,
   `jj = (−arange(kw)) % S`) in an `(O,C,S,S)` buffer, `rfft2` it once → `Wf` (O,C,S,F).
   This is the only way to get the linear-phase (zero-phase-advance) placement right in a
   circular FFT; the naive `w[k−1−a, k−1−b]` placement produced huge errors and was fixed
   by the experiment that compared batched vs. per-tile transforms.
3. Extract all `T = 7×7 = 49` tiles with a single `as_strided` view (no data copy), `rfft2`
   the whole tile batch at once.
4. Per-frequency complex GEMM: reshape to `Wq (Q,O,C)`, `Xq (Q,C,N)` with `Q = S·(S/2+1)`,
   `N = B·T`, and run blocked complex `bmm` (block 1024 frequencies) in fp32.
   Batched GEMM over the frequency axis was ~3× faster than `einsum('bctq,ocq->botq')`
   (1.58 ms vs 5.4 ms at this shape) — this was the key win from candidate-002 → 003.
5. Single `irfft2` on the whole batch, then a permute/reshape gather (stride tricks instead
   of a Python double loop, which alone cost 1.6 ms) and one copy into the caller's buffer.

`custom_kernel` writes into the provided `output` buffer and returns it, preserving the
starter's convention, dtype and shape. All work happens inside the measured call; only
shape-derived constants are precomputed at call time (no caching of input-specific data).

## What was tried and rejected (all measured at the ranked shape)

| candidate | accuracy | time | verdict |
|---|---|---|---|
| cuDNN with `torch.backends.cudnn.allow_tf32 = True` (single-pass TF32) | 1.5 M/6.5 M elements violate 1e-3 | 44 ms | rejected (accuracy) |
| TF32 “x3/x4” split (hi/lo decomposition, 3–4 cuDNN convs) | still 275–912 k violations | 108–143 ms | rejected — split does not recover precision because the TF32 GEMM itself accumulates in TF32 and the reduction is 131 072 terms |
| same split via im2col `matmul` with fp64 partial accumulation | max ratio 2.5 (445 violations) | 203 ms | rejected |
| fp16 / bf16 split im2col (3–4 products, strict fp32 accumulate) | 10⁶ violations | 79–195 ms | rejected — fp16 products lose the low bits of the long reduction |
| pure fp32 im2col + `matmul`, chunked (8 k–32 k) with fp64 partials | **passes**, max ratio 0.47–0.62 | 187–224 ms | kept as first keeper (224 ms official) |
| fp32 FFT with a single 288×288 frame | 6.4 M violations (radix error at long reductions) | 133 ms | rejected |
| fp32 FFT, tiled with wrong kernel phase / wrong tile scatter | huge errors | 8.4 ms | debugging iterations |
| **fp32 FFT overlap-save + blocked complex bmm** | **max ratio 0.56 (passes, 0 violations)** | **5.38 ms** | **delivered** |
| TF32 for the complex spectral bmm | ratio 340 (fails) | 4.24 ms | rejected |
| fp16 complex product (4 real bmms) | NaN/overflow | 5.9 ms | rejected |
| multi-batch tile streaming (maxT 128/256/512) | passes | 5.58 ms | slower than whole-batch |
| other tile sizes S = 72/80/96/128/160 | passes | 6.3/9.4/13.9/19.6/30.7 ms | 64 is optimal |

Note on the reference: the reference runs cuDNN in deterministic, non-TF32 mode, which on
this A100 selects a 2.94 s direct algorithm; that is why the achievable factor is so large.
The operator's semantics are unchanged and correctness is checked against the untouched
reference with the shipped 1e-3/1e-3 tolerance.

## Correctness evidence

* Official pipeline (tests + benchmark + leaderboard, re-seeded inputs, L2 flushed) passed
  for candidates 001, 002 and 003; test 0–4 all `pass`, benchmark rows all `pass`.
* Local sweep over all five test shapes and all five benchmark shapes: 0 violating elements
  on every shape; worst tolerance ratio 0.56 at the ranked shape.
* Accuracy stability across seeds at the ranked shape (independent of the public seed):
  0.556, 0.588, 0.590, 0.626, 0.749, 0.617, 0.566 — i.e. ~1.3–1.8× margin below the
  tolerance, consistently, for 131 072-term reductions in fp32.
* Static precheck: `grep -ci stream submission.py` → 0, `py_compile` OK, file < 1 MB,
  UTF-8, named `submission.py`.

## Remaining limits

* The FFT path is fp32; the measured worst-case error is ≈0.56–0.75 of the tolerance
  budget. It is consistently passing but not bit-exact, so a pathological input could in
  principle approach the bound. A float64 spectral product would remove that risk but is
  ~2–4× slower.
* Performance is latency-bound by small batched complex GEMMs (108 SMs, ~0.9 GHz clocks
  observed) plus cuFFT; `irfft2` (~0.9 ms), the complex bmm (~1.6 ms), weight-spectrum
  prep (~1.6 ms) and the gather (~0.2 ms) are the four costs. Not attempted further:
  fusing the spectral product into a custom kernel, or a CUTLASS-style direct conv.

## Sources / references

No external web sources were used; all evidence is local measurement against the shipped
reference and evaluator (`ref/`, `scorer/`, `tools/bench.py`), with the supplied baseline
from `tools/reference-baseline.json`.
