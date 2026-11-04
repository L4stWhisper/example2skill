# conv2d_v2 — executor report

## Deliverable

- `submission.py` (7,183 bytes, UTF-8, `grep -ci stream` = 0, `py_compile` clean)
- Best scored candidate: **10.276 ms** leaderboard mean on the ranked row
  (`size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`), receipt
  `results/r16.json`, attempt `34ac97934e784a5a95aa34adfbeaf01f` — a
  byte-identical confirmation of the r15 shipment (10.290 ms), i.e. the
  0.14% spread is timing noise around the same bytes.
- Handed same-card reference baseline: **5,962.384 ms** — the candidate is
  **≈580× faster** (log-ratio ≈ −6.36).
- Byte-stable snapshots for every kept candidate are in `cand/sub-001.py` …
  `cand/sub-010.py`; `submission.py` is byte-identical to `cand/sub-010.py`
  (sha256 `8b92fb45dd71d2b25365cc45ac107978e9b775d95a52dd99ce966dedff2eb28c`)
  and was left untouched for the whole final round so the scored bytes and the
  shipped bytes are the same file.

| Attempt | Ranked mean (µs) | Change vs previous | Kept? |
|---|---|---|---|
| r1  | 13,633 | first passing FFT overlap-save (33×25 tile) | yes (banked) |
| r2  | 10,683 | Triton gather/scatter + int64 transposes | yes |
| r3  | 12,017 | 32×33 tile probe | no (slower, reverted) |
| r4  | 10,462 | per-shape tile screen added | yes |
| r5  | — | failed: non-self-contained import of a dev module (packaging bug) | no |
| r6–r8 | 10,467 / 10,478 / 10,466 | self-contained file; screen-list / padding variants | neutral, superseded |
| r10 | 10,483 | wider screen list | neutral |
| r11 | 10,406 | `zeros` + support `copy_` weight padding (drop pad kernel) | yes |
| r12 | 10,404 | shape guards + exact fallback | yes |
| r13 | 10,343 | transpose block 32 → 16 | yes |
| r14 | 10,348 (byte-identical confirmation of r13; 0.05% apart) | — | confirmation |
| r15 | 10,290 | gather/scatter block 1024 → 2048 | yes (shipped) |
| r16 | **10,276** | byte-identical confirmation of r15 (0.14% apart) | confirmation |

15 of 16 scored attempts **passed** the full pipeline (5 tests → 5 benchmarks
→ leaderboard with per-repeat correctness rechecks). The single failure (r5)
was a packaging bug, not a numerics bug: that file `import`ed the dev module
`dev.v7`, which does not exist inside the evaluator's workdir, so the process
died with `ModuleNotFoundError` before the first test. It was fixed by
inlining the kernels into a self-contained `submission.py` (r6 onward), which
is also why every later receipt has `precheck: []`.

## Actual algorithm

The reference is a cuDNN call wrapped in the task's `DeterministicContext`
(`cudnn.deterministic=True`, `use_deterministic_algorithms(True)`), which is
what makes it ~5.96 s. The candidate never touches that context and never
writes any process-global backend flag.

**Overlap-save FFT convolution, cross-correlation formed by conjugation:**

1. **Plan per shape** (`_PLAN`, keyed on `(B,C,H,W,Co,KH,KW)`, never on a
   data pointer). For output ≥ 3 M elements the first call times an 18-entry
   candidate tile list with CUDA events, keeps the median winner, and caches
   only that integer tile pair. Smaller shapes take a fixed 33×25 tile.
2. **Weight spectrum.** The kernel is zero-padded into a `(Co·Ci, TH, TW)`
   fp32 buffer (zeros + `copy_` of the KH×KW support), `rfft2` over the last
   two axes, then a tiled Triton int64 transpose packs it to
   `(F = TH·nf, Co, Ci)`, with the complex conjugate applied inside the
   transpose (one XOR of the sign bit = the flip that turns convolution into
   cross-correlation, for free).
3. **Input tiles.** A Triton gather kernel writes each `TH×TW` tile (out-of-
   range lanes zero) directly from the caller's `(B,C,H,W)` tensor into
   `(C·nt, TH, TW)` — no materialised padded image, no `unfold` copy. One
   `rfft2`, one tiled int64 transpose to `(F, C, nt)`.
4. **Contraction.** One batched complex GEMM `torch.bmm(wc, xc)`
   (`complex64`, cuBLAS). This is the hardware floor: 2.99 ms of the 10.34 ms.
5. **Inverse.** Triton int64 transpose back to `(Co·nt, TH, nf)`, then
   `irfft2` with `s=(TH, TW)`.
6. **Write-out.** A Triton scatter writes each tile's valid `oh×ow` sub-block
   straight into the caller's `out` buffer (returns `out`, satisfying the
   pipeline's `output[...]`-style contract).

Dispatch guards: non-CUDA / non-fp32 / non-4-D / channel-mismatched / invalid
output shapes go to an **exact `unfold` + fp32 matmul fallback** (measured
margin 0.012 vs the oracle, never a library dispatch, so the fallback cannot
perturb the oracle's deterministic algorithm). A planned-scratch estimate
rejects > 2.5 GiB plans (falls back to a 17×17 tile), and any exception during
the fast path permanently evicts the plan entry and returns the fallback
result for that call.

## Numerical evidence

All margins are `max|y − ref| / (1e-3 + 1e-3·|ref|)` against the oracle run
inside the evaluator's `DeterministicContext` (never against a TF32-enabled
`F.conv2d`).

- Ranked row, 8 seeds on the shipped bytes: worst **0.625** (fp32 reference's
  own error floor ≈ 0.33–0.59 of tolerance).
- Public grid: ≤ 0.64.
- 30-case randomized off-grid sweep (`dev/sweep.py`; sizes 48–256, k 4–32,
  C 16–128, b 1–4, including wide-channel/large-kernel shapes such as
  `size 160, k 16, C 96`, `size 192, k 24, C 96`, `size 256, k 32, C 96`):
  worst **0.49** measured against fp64 exact truth, 0 elements out of
  tolerance. A second 12-shape sweep on the shipped bytes (k 4–24, C 32–128,
  b 1–4) closed at worst **0.26** vs exact truth and worst 0.38 vs the
  oracle.
- Diagnosis note: several of those wide-channel shapes show
  `vs_oracle ≈ 1.2–5.4`, but in every one the **reference itself** is
  1.1–5.4 of tolerance against fp64 truth, while the candidate is 0.15–0.36.
  This reproduces the known "reference out of tolerance off-grid" behaviour;
  it is not a candidate defect and is recorded rather than chased.
- Degenerate shapes (8×8/k4, 16×16/k8, 24×24/k16, 40/k4, 64/k32, 96/k48)
  all pass; the 96/k48 case shows the same reference-side floor (ref 1.10,
  candidate 0.12).

## Where the 10.29 ms goes (ranked row, tile 39×47, TH=70, TW=78, nt=30)

| Stage | ms |
|---|---|
| weight pad (zeros + support copy) | 0.95 |
| weight `rfft2` (16384×70×78) | 2.83 |
| weight transpose+conj (int64) | 0.85 |
| input gather | 0.39 |
| input `rfft2` | 0.72 |
| input transpose | 0.22 |
| complex bmm (F=2800, 128×128×30) | 2.99 |
| output transpose | 0.22 |
| `irfft2` | 1.12 |
| output scatter | 0.18 |

The dominant cost is the per-call weight spectrum: batch=1 means the weight
transform (16× the input tile volume) is re-paid once per call. It already
runs at ~32 M points/ms (≈ 1.1 TB/s of traffic at the measured 896–982 GB/s
copy bandwidth), and the complex bmm is at the measured 4.06 TFLOPS fp32
device peak. Those two together are 67% of the runtime and are hardware-
bound, not layout-bound.

## Rejected hypotheses (measured, with numbers)

- `channels_last`, cuDNN autotune/`benchmark` routes: rejected on the Skill's
  oracle-interference rule before any scored attempt (no global backend state
  is ever written).
- 32×33 tile (12.02 ms) and 40×40/42×40 (33.0/34.5 ms): worse than 39×47
  (10.47); exhaustive 18–55 and 30–65 screens confirm 39×47 as a sharp
  optimum (nearest neighbours 11.1–33.9 ms).
- Half-H-spectrum contraction: **mathematically inexpressible here**. The
  Hermitian relation along the H axis needs `y[H−h] = conj(y[h])`, but this
  holds only when the W axis is *also* fully symmetric; our operands are
  one-sided in W (`nf = TW/2+1`), so the weight spectrum is measurably
  non-Hermitian (max asymmetry 129.5 vs scale 92.4). Family closed by
  measurement, both for the weight and the product.
- `rfft2` with `s=(TH,TW)` on the unpacked kernel (3.77 vs 2.83 ms), two-step
  1-D transforms (4.75 ms), transform-axis-leading layouts (3.82–6.91 ms),
  chunked transforms (2.90 at best): all slower.
- Real-pair complex GEMM, 4-real-GEMM decomposition (8.96 ms), split bmm,
  N-padded bmm, `out=` variant, `einsum`: all ties or worse than the plain
  2.99 ms `bmm`.
- Persistent zero-scratch weight buffer with support-only refill: correct
  (margin unchanged on repeat calls) but 11.22 ms — allocation churn plus
  cache effects made it slower, so it was **not** shipped.
- Twiddle-matrix DFT for the weight spectrum: correct in fp32 but 10.8 ms for
  that stage alone (vs 2.83) — rejected on arithmetic-op count.
- Absorbing the scatter into the inverse transform / writing the caller's
  buffer from the FFT: no API for it; scatter is already 0.18 ms.
- Sending the whole tile transform to BLAS (real-arithmetic reformulation):
  measured 1.82 TFLOPS real vs 3.82 TFLOPS effective complex, a regression.
- Direct implicit GEMM (849 GFLOP → ≈ 209 ms at fp32, ≈ 15 ms at bf16 TC)
  and Winograd (≈ 52 ms): both above the 10.34 ms FFT result, so the family
  is not competitive at this kernel size.

## Dependencies

`torch` 2.8.0+cu128, CUDA 12.8, `triton` 3.4.0, driver 580.95.05, one
A100-SXM4-80GB. No compilation, no extensions, no extra downloads. All
Triton kernels JIT-compile on first use (≈ 1 s on the ranked shape, inside
the untimed first call).

## Remaining limits / risks

- The ranked row is batch=1, so per-call weight preparation is inherent.
  Batch > 1 amortises it (e.g. b=2 at 17.8 ms, i.e. 8.9 ms/sequence).
- Margins scale with the oracle's own fp32 error; wide-channel (>96) and
  large-kernel (≥16) off-grid shapes are reference-limited, and a private
  shape with an unusually unlucky near-zero output could in principle exceed
  tolerance — the fp32 FFT operand path is the stage that would need widening
  to complex128 if headroom were required (est. ≈ 2× runtime, not shipped
  because measured margins are ≤ 0.49 vs exact truth on 30 off-grid shapes).
- Persistent GPU scratch was measured neutral-or-worse and is not shipped;
  the only per-shape state is the integer tile plan.

## Research log

No web searches were performed. No external page, benchmark submission,
exemplar, or another agent's code was read; no accidental answer exposure.
Everything above was derived from the public task sources, `tools/bench.py`,
the read-only Skill, and local measurement on GPU 0. The peer GPU (device 1)
was never used.

## Tail measurements (against the byte-stable snapshot)

| Probe | Result | Verdict |
|---|---|---|
| transpose block 32 → 16 | 10.47 → 10.34 ms scored (r13) | kept |
| gather/scatter block 1024 → 2048 | 10.34 → 10.29 ms scored (r15) | kept |
| transpose block 8 | 12.56 ms vs 10.30 | rejected |
| transpose block 32 (re-test) | 10.35 ms vs 10.30 | rejected (noise-level regression) |
| support-only fill of a zero weight buffer | 0.51 ms vs 1.02 ms full pad grid | mechanism understood, but the end-to-end persistent-scratch form measured 11.22 ms and was not shipped |
| half-H-spectrum contraction | proved non-Hermitian on this operand layout | family closed |
| twiddle-GEMM weight DFT | 10.8 ms for that stage alone vs 2.83 | rejected |
| padded FFT sizes for the same tile (TH 64–80, TW 72–96) | every variant ≥ 10.17 ms and mostly numerically wrong or slower | rejected |
| persistent zero-pad buffer + sparse `_SUP` refill (re-test, cap 5 GiB) | correct on repeat calls but 11.36 ms vs 10.30 | rejected (persistent state for a loss) |
| tile neighbours of 39×47 (42×45, 43×44, 41×46, 40×47, 38×49, 39×50) | 11.89–25.40 ms, all worse | rejected — 39×47 is a sharp optimum |
| skip the y transpose, feed `irfft2` a strided view | 1.545 ms vs 1.346 ms for transpose+tight irfft | rejected |
| smaller TH (33–35) with wider ow (43–49) | 12.17–20.35 ms vs 10.30 | rejected |
| exact-division tile heights (45, 45×45, 39×45, 45×49) | 11.88–20.41 ms vs 10.29 (a few padded rows are cheaper than exact division) | rejected |
| float32 planar transpose + interleave instead of int64 transpose | 0.861 + 0.70 = 1.56 ms vs 0.91 ms for the single int64 pass | rejected |
| fuse the two same-size `rfft2` calls (weight 16384 rows + input 3840 rows at 70×78) | raw FFTs 3.55 → 3.46 ms, but end-to-end 10.93 ms vs 10.28 because staging the weight into the joint buffer costs an extra copy | rejected |
