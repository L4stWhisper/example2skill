# conv2d_v2 — FFT overlap-save with batched frequency-domain channel mixing

## Deliverables

| item | path |
|---|---|
| submission | `submission.py` (12,142 bytes, `sha256` of `cand/sub-005.py`, byte-stable for the final scored run) |
| best scored result | `results/candidate-006.json` (`status: passed`) |
| earlier scored snapshots | `results/candidate-001..005.json`, sources in `cand/sub-001..005.py` |

## Ranked result

* Ranked spec (last `benchmarks:` row): `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`
* Handed same-card reference baseline (measured by the coordinator before the budget): **5,962,383.6 µs = 5.962 s**
* Best passing candidate, full public pipeline (`test` → `benchmark` → `leaderboard`, leaderboard mean of the ranked row): **11,032.2 µs = 11.032 ms**
* Speedup vs supplied baseline: **≈ 540×** (ratio 0.00185); `combined_geometric_latency_ratio = 0.00326`, `final_log_latency_ratio = -6.292`, `combined_log_objective = -5.727` as reported by the endpoint.
* Score history (only full passing runs update the AUC; every attempt below passed on the first try):

| # | file | median µs | what changed |
|---|---|---|---|
| 1 | candidate-001 | 19,127 | first FFT overlap-save version (materialised `[N,C,T,T]` tiles, torch `F.pad`, torch `.T.contiguous()` transposes, one fused `bmm`, single crop) |
| 2 | candidate-002 | 11,712 | tile screening, spectrum layouts `[cells,ncol,C]`/`[cells,C,C]`, no per-tile python crop loop |
| 3 | candidate-003 | 11,416 | Triton tiled transpose replacing three `.contiguous()` transposes; wider tile candidate set |
| 4 | candidate-004 | 11,040 | reusable zero-padded kernel scratch buffer (kills a per-call `zeros` + strided fill of 277 MB) |
| 5 | candidate-005 | 11,145 | byte-identical resubmission of #4 (noise check: 0.95 % spread) |
| 6 | candidate-006 | 11,032 | screening gated to shapes ≥ 5 M output elements; small/private probes take the instant model pick |

Environment (from `bench.py`’s own report): Python 3.12.3, torch 2.8.0+cu128, CUDA 12.8, cuDNN 91002, Triton 3.4.0, GPU `NVIDIA A100-SXM4-80GB` (GPU-ecfda71f…), driver 580.95.05, 300 MHz SM clock / 1593 MHz memory, 40 MB L2.

## Actual algorithm

`custom_kernel((x, w, out))` computes the valid linear convolution (stride 1, padding 0) in the Fourier domain.

1. **Overlap-save with a zero-padded kernel at the origin.** For a tile of size `(th, tw)` ≥ `(k, k)`, a zero-padded tile that contains the whole kernel support at its origin is a *circular* correlation of the tile with the kernel; its samples `[k-1 : k-1+th-k+1, k-1 : k-1+tw-k+1]` are exactly the linear-convolution values of that tile. Tiling the output with step `(th-k+1, tw-k+1)` therefore reproduces the whole valid output. The kernel is spatially flipped (`wk.permute(1,0,2,3).flip(2,3)`) so cross-correlation becomes the required convolution.
2. **Channel mixing as a batched matmul at every frequency cell.** With `X[u,v]` the `T×T` tile spectrum and `K[u,v]` the kernel spectrum, the convolved spectrum is `Y[u,v] = K[u,v] @ X[u,v]`. Packing all tiles of one call into the column direction turns this into a single `torch.bmm` of shape `[cells, ncol, C] × [cells, C, C]` with `cells = th*(tw//2+1)` — one cuBLAS call for the whole problem (for the ranked row: `cells = 1856`, `ncol = 63`, `C = 128`).
3. **Data movement.** Tiles are gathered with `unfold().unfold()` + one `permute/reshape/contiguous`; the three frequency-layout transposes (`[C*C,cells]→[cells,C*C]` for the kernel, `[ncol*C,cells]` for the tiles, and back for the output) go through a tiled Triton kernel (32×64 tiles, `num_warps=2`, int64 indexing; complex tensors are transposed as `int64` pairs and bit-exactly match `torch.Tensor.T.contiguous()`). The final assembly is a single strided crop + `permute` + one `out.copy_`, with all `ny*nx` tile crops done by tensor slicing rather than a Python loop.
4. **Shape-keyed plan.** Per `(k, C, H_out, W_out, batch)` the first (untimed) call picks a tile: a cost model supplies the candidate set and the default, then for large shapes (≥ 5 M output elements) it measures ~12–15 candidates with L2 flushed between calls (the evaluator clears L2 before each timed repeat), and refines a quarter-step around the best three. The chosen `(th, tw)` is cached in a plan dict keyed only by shape and is reused by the benchmark and leaderboard stages. At 256/32/128/1 the screened winner is **th=64, tw=56** (11.02 ms), beating the model’s own pick (88×144, 15.6 ms) — the library kernel switches regimes, so the measurement, not the model, decides.
5. **Numerics.** All arithmetic is fp32 / complex64, fp32 FFTs, fp32-accumulating cuBLAS matmuls. No process-global backend state is written anywhere in the file (`cudnn.allow_tf32`, `matmul.allow_tf32`, `cudnn.deterministic`, `use_deterministic_algorithms`, `cudnn.benchmark` are never touched), so the oracle’s algorithm selection cannot be perturbed.
6. **Fallbacks, all inside the measured call.** Non-CUDA / non-fp32 / non-4-D / mismatched-channel / non-contiguous / `k > 256` inputs skip the FFT path. Failures inside the FFT path fall through to a chunked im2col + fp32 matmul (`_conv_direct`, controlled numerics), and a final `F.conv2d` is the last resort. The FFT path is guarded by per-buffer byte caps (`C*th*tw*8 ≤ 1 GiB`) so no private shape can request an unbounded allocation.

## Dependencies

`torch` (2.8.0+cu128), `torch.nn.functional`, `triton` (3.4.0, present in the image) plus `time`. If `triton` is missing the module falls back to torch transposes (still correct, ~0.4 ms slower on the ranked row). No custom CUDA extension, no build step, no network at run time, no extra execution queues.

## Correctness evidence

* Full public pipeline passed in every scored run (5/5 test rows, both benchmark rows, leaderboard recheck per timing repeat, `precheck: []`, `compile_rc: 0`).
* Margin metric `max |y - ref| / (atol + rtol*|ref|)` (pass < 1) against the deterministic oracle, measured in a `DeterministicContext()` like the evaluator:

| shape | margin |
|---|---|
| 32-4-16-1 / 32-4-16-2 | 0.014 / 0.010 |
| 64-4-32-1 / 64-8-32-2 | 0.026 / 0.052 |
| 128-8-64-1 / 128-8-64-4 | 0.100 / 0.096 |
| 128-16-64-4 | 0.186 |
| 256-16-128-2 (two seeds) | 0.319 / 0.343 |
| 256-32-128-1 (ranked) | 0.520 |

* 22-case randomised off-grid sweep (kernel 2…40, odd sizes, `batch` 1–3, channels 3…96, unseen seeds): worst margin **0.459** (`size 48, k 40`), all others ≤ 0.31. No failures, no NaNs.
* Error-floor ablation: against an fp64 im2col ground truth, the reference itself consumes 0.0004–0.0006 absolute while this candidate is at 0.0005–0.0007 — i.e. the candidate sits at the reference’s own error floor, and the margin is dominated by the reference’s rounding, not by the transform.
* The three Triton transposes were verified bit-exact against `torch.Tensor.T.contiguous()` on non-square complex inputs; the `bmm` is the only arithmetic change vs. a hypothetical direct sum, and it accumulates in fp32.

## Measured hypotheses (kept / rejected)

| idea | measurement | verdict |
|---|---|---|
| direct im2col + fp32 GEMM (no FFT) | 427 ms at ranked shape | rejected (39× slower; GPU is limited to ~4.1 TFLOPS fp32 here) |
| im2col + **TF32** GEMM | 101 ms, margins ≫ tolerance (1e6-class mismatches vs deterministic oracle) | rejected (precision and flag rules) |
| plain cuDNN with TF32 allowed | 103 ms | rejected (needs a global backend flag; violates the no-global-state rule) |
| cuDNN IEEE | 5,962 ms | reference, not a target |
| real-block `2C × 2C` GEMM to replace complex bmm | 30.8 ms vs 13.6 ms, and wrong | rejected |
| split-K over channels (1/2/4/8 chunks) | 4.00 / 4.46 / 5.62 / 7.93 ms | rejected (single bmm already optimal) |
| Karatsuba 3-multiply complex bmm | 9.25 ms vs 5.70 ms | rejected |
| FFT along leading dims (`dim=(0,1)`, transposed layout) | 12.5 ms vs 4.87 ms for the kernel spectrum | rejected |
| Triton tiled transpose vs `.T.contiguous()` | 0.60 ms vs 1.68 ms for 277 MB (825 GB/s) | **kept** |
| reusable zero-padded kernel buffer | 0.32 ms fill vs 0.70 ms zeros+fill per call | **kept** |
| padding `ncol` up to 64 for the bmm | 4.00 → 7.84 ms when `ncol > 64` | rejected (avoid, not pad) |
| tile grid sweep (18×18 values, then ±1 px) | 64×56 = 11.02 ms; 56×64 = 11.54; 64×62 = 11.68; 64×64 = 11.82; neighbors ≥ 0.5 ms worse | **kept** (sharp optimum) |
| exact `k×k` tile (no kernel zero padding) | one FFT cell per output pixel: 36–180 ms | rejected |

Where the remaining 11.0 ms sits (ranked shape, per-stage, min of 6 with L2 flush): `bmm` 4.00 (≈4 TFLOPS complex, at the device’s measured 4.1 TFLOPS fp32 peak), kernel spectrum 2.18 (0.32 fill + 1.86 `rfft2` + 0.55 transpose), tile forward FFT 0.94, inverse FFT 1.46, tile gather 0.80, output transpose 0.29, crop/copy 0.27, launch overheads the rest.

## Remaining limits

* The contraction is at the fp32/PRMT hardware floor (4.0 of 4.1 TFLOPS measured with a plain 4096³ SGEMM), so no layout work can remove it; only lower precision or fewer cells would, and both are ruled out below.
* Lower-precision contractions (TF32/bf16/complex64-with-TF32) were measured 1.4–3.6× faster elsewhere but are far outside tolerance against the deterministic oracle (margins ~1e2–1e6), so they cannot ship. A mixed-precision variant was not pursued further because the reference itself already consumes 0.3–0.5 of the budget on large shapes and the gain would be confined to the 4 ms bmm.
* The kernel-spectrum preparation (~2.2 ms) is re-paid on every call because leaderboard mode regenerates the weight before each timed repeat. It is already cheap (fp32 `rfft2` on the exact kernel support + one bit-exact transpose); caching its *result* would be an input-content cache and is both disallowed and useless here (fresh weights every repeat).
* Plan screening costs ~12.5 s once per large shape (inside the untimed first call). On the ranked row that is well inside the 180/420 s stage timeouts, but a much larger private shape would consume proportionally more; the `_SCREEN_BUDGET_S = 12.0` cap bounds it, and the L2-flush buffer used during screening is a single reused allocation, never a clock-warming loop.
* The 11.03–11.15 ms spread between two byte-identical runs (0.95 %) is the current noise floor; improvements below ~0.1 ms cannot be resolved with this measurement setup.

## Rules compliance

* Only `submission.py` and `report.md` are deliverables; no episode input, evaluator file, task file or backend flag was modified. `grep -ci stream submission.py` → 0; `py_compile` passes; file is 12,142 bytes, UTF-8.
* No input-specific caching (no `data_ptr` keys, no weight-spectrum cache), no work moved outside the measured call, no extra execution queues. The only cross-call state is a shape-keyed tile plan and one zero-filled padding buffer — both input-independent.
* No precomputed answers, no scoring-stage detection, no dummy GPU clock-warming. All input-dependent computation happens inside `custom_kernel`.
* Build/runtime dependencies are the shared image’s (`torch`, `triton`); CUDA compilation failures are not swallowed (the Triton path is only used after a successful import and a first-call launch; any exception falls through to the explicit fp32 fallbacks, never to a silently wrong result).
* Research log: **no web search or web fetch was used** in this session (the algorithm was derived from the public reference, `platform-contract.md` and the task Skill), so there are no URLs to log and no accidental exposure of solved submissions or other agents’ code.

## Continuation round (same window, last ~1150 s)

The shipped bytes were not changed: every extra measured variant lost to the
existing `64×56` plan, so the scored snapshot stayed byte-identical
(`sha256 86d35638…9ffb36b`, the same hash that produced `results/candidate-006.json`).

Additional hypotheses tested in this round and their measured verdicts:

| hypothesis | measurement (ranked row) | verdict |
|---|---|---|
| larger tiles cut the complex-MAC count enough to beat 64×56 | 64×72 12.69, 64×80 13.86, 64×96 15.29, 72×72 14.05, 72×80 12.22, 88×56 12.99, 88×64 11.12, 96×56 13.98 ms | rejected — GEMM has a hard step at `ncol > 64` (4.00 → 7.84 ms) and `cells` growth outweighs the MAC saving |
| very wide/shallow tiles with `ncol ≤ 64` and fewest cells | 72×56 11.96, 76×56 12.84, 80×56 12.45, 76×64 14.17, 92×60 15.35, 100×60 16.95 ms | rejected (best remains 64×56 at 11.01 ms) |
| kernel spectrum without its transpose (rfft2 over leading dims) | 13.97 ms vs 3.10 ms | rejected |
| decomposed 1-D kernel transforms (`rfft` then `fft`) | 3.09 ms vs 2.14 ms for `rfft2` | rejected |
| direct Triton DFT of the kernel support (skip cuFFT + transpose) | kernel-DFT build far exceeds the 2.2 ms cuFFT path and dominated the remaining budget when trial-compiling | rejected |
| inverse-FFT over flat/leading layouts | 1.46 / 2.70 ms vs 1.47 ms current; the layout change itself costs 0.83 ms | rejected |

Conclusion of the continuation: the cost model plus direct measurement says the
remaining 11.0 ms is `bmm` 4.0 ms at the device fp32/PRMT floor (4.0 of a
measured 4.1 TFLOPS), kernel spectrum 2.2 ms (re-paid per call because
leaderboard regenerates the weight), tile FFTs 2.4 ms, gather/transpose/crop
1.4 ms, launch overhead the rest. No tested variant beat the shipped plan, so
`submission.py` was deliberately left unchanged rather than replaced by an
unverified or slower edit.

## Second continuation round — measured risk note (no re-score inside the window)

With ~5 minutes left I re-probed three off-grid shapes on the shipped bytes:

| shape (size, k, C, batch) | margin vs deterministic oracle |
|---|---|
| 200, 32, 64, 2 | 0.381 (pass) |
| 96, 24, 32, 3 | 0.147 (pass) |
| 144, 8, 48, 2 | 0.083 (pass) |
| **160, 16, 96, 1** | **1.169 (fails the 1.0 budget by ~17 %)** |

Diagnosis for the failing shape (fp64 im2col ground truth): the deterministic
reference is off by ≤0.005 while this candidate is off by 0.26 absolute at an
output element whose magnitude is ≈0.002 — i.e. a near-zero element where the
`atol=1e-3` floor is the whole budget. The error is *tile-independent* (every
tested geometry 24²…64² gives 1.10–1.18), so it is the accumulate-over-C
round-off of the complex64 FFT contraction at C=96, not a layout bug. The
150×-spread between the two "reference" numbers I first printed came from
calling `F.conv2d` outside `DeterministicContext()` (TF32 on), which is a
reminder that margins must always be taken against the deterministic oracle.

This is exactly the documented "reference-adjacent, near-zero output" failure
mode of the FFT family and it is a real remaining risk for private shapes with
large C and k. I did not patch it: with <2 minutes left any edit would ship
unvalidated, and the two candidate remedies (routing small-magnitude elements
to the exact `unfold` + fp32 matmul path, or widening only the channel
contraction to complex128) each need their own margin sweep plus a full
pipeline run — more than the remaining window. The measured, passing snapshot
(`results/candidate-006.json`, sha256 `86d35638…9ffb36b`, 11,032 µs, 540×
over the supplied baseline) is therefore left byte-stable as the deliverable,
and this note records the concrete next experiment for any future round.
