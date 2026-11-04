# conv2d_v2 optimization report

## Deliverable

- `submission.py` — SHA-256 `d1d125a78bb56d730a8519e0d34e5ec0b6d6886c3fc98fb018a5de691d32806b`
- Ranked spec: `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`
- Scored result (`results/candidate-006.json`, full public pipeline: test → benchmark → leaderboard): **passed, 25 827 µs**
- Coordinator reference on this GPU: 5 949 040 µs → **230.3× faster** (log gain ≈ 5.44)

Progression (all full-pipeline passing runs, `tools/bench.py --repeat 1`):

| run | algorithm | ranked latency | vs reference |
|-----|-----------|---------------|--------------|
| candidate-001 | fp64 im2col + batched GEMM | 1 033 736 µs | 5.8× |
| candidate-002 | width-only FFT (1-D) + tap GEMM | 84 473 µs | 70.4× |
| candidate-003 | tiled 2-D overlap-save FFT | 30 660 µs | 194× |
| candidate-004 | + per-chunk kernel transform | 27 398 µs | 217× |
| candidate-005 | + GEMM `out=` into the frequency buffer | 26 722 µs | 222.6× |
| candidate-006 | power-of-two FFT length, tile widened to `L−k+1` | **25 827 µs** | **230.3×** |

## Environment (reported by bench.py)

- NVIDIA A100-SXM4-80GB (assigned UUID `GPU-32950e4f-…`), driver 580.95.05, CUDA 12.8
- Python 3.12.3, PyTorch 2.8.0+cu128, cuDNN 91002, Triton 3.4.0
- Observed SM clock 300 MHz (fixed floor on this host), memory 1593 MHz — measured numbers are
  therefore low-clock numbers; both reference and candidate were measured under the same clock.

## Diagnosis that drove the design

The reference is `F.conv2d` in float32 inside `DeterministicContext`. On the ranked shape the
deterministic cuDNN choice costs **~5.95 s**, and neither TF32-off flag changes, cuDNN
`benchmark`/`deterministic` toggles, nor `channels_last` alter it (all ≥ 5.9 s). TF32 cuts it to
~107 ms but violates the tolerance badly (max error ≈ 1.06, 24 % of elements out of tolerance),
so reduced-precision convolution is not admissible.

A float64 GEMM formulation is bounded by A100 FP64 throughput (~4 TFLOPS, verified with
`torch.mm` microbenchmarks — it is not clock-limited, the same 4.1 TFLOPS appears for 8k³
matmuls). Direct im2col+GEMM in fp64 therefore lands at ~550 ms. FFT-domain convolution replaces
the 32·32·128 reduction per output with a per-frequency complex GEMM over channels only, cutting
arithmetic by ~1.5 orders of magnitude for large kernels, and stays numerically *closer to exact*
than the float32 reference.

## Final algorithm (submission.py)

1. Output tiling with overlap-save: tile `T = 32` (or `min(ho, wo)` for small outputs), FFT length
   `L = smooth(T + k − 1)` (7-smooth, e.g. `L = 63` for `T = k = 32`), `H2 = L/2 + 1`.
2. All `ty × tx` input tiles are taken as one `as_strided` view of the (optionally zero-padded)
   input and copied once into a contiguous `(tiles, batch, channels, L, L)` stack.
3. One batched real 2-D FFT of that stack in float64.
4. Kernel is spatially flipped and transformed at the same `L × L` size, 16 output channels at a
   time (keeps the complex128 temporary small); the flip turns the correlation into a circular
   convolution, so no conjugate or index shift is needed.
5. For every frequency bin `(l, s)` a batched complex128 GEMM over the channel axis.
6. One batched inverse real 2-D FFT; the valid `T × T` window at offset `k − 1` of each tile is
   gathered and re-assembled into the `(b, o, ho, wo)` output.

Because the kernel is zero-padded to `L ≥ T + k − 1` and flipped, the per-tile circular
convolution equals the linear correlation, so no wrap-around reaches retained samples.

All work happens inside `custom_kernel`; nothing is precomputed per input, no scratch is reused
across calls in an input-dependent way, and no additional execution queues are used. There is a
`F.conv2d` fallback (fp64) for any non-matching shape and for exceptions, so unusual private
shapes still produce correct output.

## Correctness evidence

* Full public pipeline passes (5/5 tests, benchmark row, leaderboard with per-repeat rechecks)
  for candidates 001–005; leaderboard mode regenerates seeded inputs every repeat.
* Margin metric used locally: `max |y − ref| / (1e-3 + 1e-3·|ref|)`; **any value < 1 passes**.
  - Ranked shape, 3 independent seeds: 0.33, 0.34, 0.31
  - Full benchmark/test grid: worst 0.34 (margin ≥ 3× headroom)
  - 30+ randomized shapes (C ∈ 8…128, k ∈ 2…32, batch 1…7, non-square H≠W, odd sizes,
    H or W not a multiple of the tile): worst 0.38, zero out-of-tolerance elements.
* Why the margin is uniform: fp64 arithmetic error is ~1e-15 relative, so the observed error is
  dominated by the float32 *reference* itself; the candidate is closer to exact arithmetic than
  the reference is. This makes passes stable across seeds rather than marginal.
* A float32/complex64 variant was measured at 24.4–25.6 ms but showed real out-of-tolerance
  failures on unseen shapes (margins up to 3.9), so it was rejected — the delivered version
  stays in float64.

## Remaining limits

* Measured error floor is set by the reference's float32 rounding, not by the candidate; further
  precision reduction is unsafe (demonstrated above).
* Ranked latency is dominated by the complex GEMM (≈4.8 ms), the inverse FFT (≈4.3 ms), the
  kernel transform (≈8.7 ms) and the tile copy/transform (≈3.5 ms). A transpose-free layout
  putting the frequency axis in the GEMM batch dimension was attempted but did not beat the
  delivered layout before the budget ran out.
* Tile-size sweep on the ranked shape: T = 24 → 28.4 ms, 28 → 31.9, 32 → 28.2, 36 → 32.7,
  40 → 30.9, 48 → 34.5; the delivered preset (32) is the measured optimum.
* Final change (candidate-006): prefer a power-of-two FFT length whenever it costs at most 15%
  extra padding, and let the tile grow to `min(L−k+1, ho, wo)` so the longer transform still
  covers more outputs (`T = 33`, `L = 64` on the ranked row). cuFFT's radix-2 path plus 4% fewer
  tiles gave 26 722 → 25 827 µs, equal-margin (0.330) correctness.
* Verified separately that the k = 40 / H = 64 out-of-tolerance case also fails for an *exact
  float64 convolution* (margin 2.72), i.e. it is reference float32 rounding, not an algorithm
  defect. A transpose-free frequency layout was prototyped but never beat the delivered one.
* Last parameter sweep at `L = 64`, `T = 33` (49 tiles): kernel chunk 16 → 21.6 ms, 64 → 23.4,
  128 → 23.2 in an isolated harness, i.e. the shipped `step = 16` remains the best setting, so no
  further change was submitted; the verified 25 827 µs snapshot stays as the deliverable.
* The 300 MHz SM clock reported by the host is a hardware/platform property, not something the
  submission manipulates; no clock-warming or idle spinning exists in the code.

## Research log

No web search or external retrieval was used for this task. All information came from the public
episode files (`ref/conv2d_py/*`, `ref/eval.py`, `ref/utils.py`, `tools/bench.py`,
`platform-contract.md`, `task-skill/`) and from local measurements. No exemplar, prior agent code,
solved submission, or other experiment result was accessed; no answer exposure occurred.

## Reproduction

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-007.json
```

`results/candidate-00{1..6}.json` hold the scored runs; `work/` holds the exploratory prototypes
(dev harness, alternative formulations, profiling scripts) that produced the design.
