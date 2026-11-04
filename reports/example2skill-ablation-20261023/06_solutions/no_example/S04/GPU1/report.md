# conv2d_v2 — executor report

## Delivered candidate

`submission.py` = best fully-passing official snapshot (`results/candidate-003.json`):

| quantity | value |
|---|---|
| official status | `passed` (test → benchmark → leaderboard) |
| official median latency (ranked row `size=256, kernelsize=32, channels=128, batch=1`) | **5 624.49 µs** |
| coordinator reference baseline (same GPU, same pipeline) | 2 952 412.04 µs = 2.9524 s |
| speedup vs reference | **≈ 525×** |
| device / software | NVIDIA A100-SXM4-80GB (sm_80, 80 GB), torch 2.8.0+cu128, CUDA 12.8 runtime / 12.9 nvcc, Triton 3.4.0 (unused), Python 3.12 |
| timestamp of the passing receipt | 2026-10-21T11:36:48Z |

All numbers below are official-scorer `median_us` values (µs, lower better):

| candidate | file | median_us | note |
|---|---|---|---|
| 1 | `submission_v1_fft68ms.py` | 68 452.01 | one-shot 288-point FFT, no blocking |
| 2 | `best_002.py` (v2) | 6 469.97 | overlap-save blocks N=64, packed per-bin bmm |
| 3 | `best_003.py` (= delivered) | **5 624.49** | N=64 blocks, no-layout-change batched contraction, 6-D block-axis formulation |
| 4 | `sub_rect.py` | 6 730.14 | rectangular 64×64 blocks + flip/crop variant (regressed officially; kept only as evidence) |

## Actual algorithm

Valid (no padding, stride 1) 2-D convolution in the Fourier domain with
overlap-save blocking.

* Ranked shape is compute-bound for the direct algorithm: reduction length
  `R = C·K² = 131 072`, `2·B·C²·K²·S'² ≈ 3.4 TFLOP`; the deterministic-fp32
  cuDNN reference spends 2.95 s on it (~1.2 TFLOP/s effective).
* In the frequency domain the K×K tap loop collapses to one complex multiply
  per bin, so the per-block work is a 2-D FFT plus a batched complex GEMM over
  `(bin, C_out, C_in) × (bin, C_in, block)`.
* Blocks: `N=64` transform (7-smooth, cuFFT fast path), hop `N-K+1=33`, giving a
  7×7 grid of blocks with a 6-pixel overlap; the exactly-valid interior of each
  inverse transform is kept.
* Convolution rather than correlation is obtained by conjugating the
  zero-padded kernel spectrum. The image gather uses `unfold` views; the
  contraction is a single `torch.einsum("ocpq,ncpq->nopq", …)` over the 6-D
  block layout, so there is no Python loop over channels or blocks.
* Transform length is chosen per shape by a per-shape bandwidth/blocking cost
  model (`plan()`), so the small public test shapes (32/64/128) also run the FFT
  path rather than the fallback; all five public tests pass.

Why blocking is mandatory: the dense kernel spectrum costs `16·C²·N²/2` bytes.
A one-shot transform long enough for exact full convolution (N=288) needs a
~5 GB kernel spectrum and measured 68 ms end-to-end; N=64 with 7×7 blocks needs
277 MB and runs 5.6 ms.

## Dependencies

`torch` (CUDA build with cuFFT + cuBLAS), `torch.nn.functional`, `torch.fft`.
No Triton, no custom CUDA extension, no build step, no extra packages. The
static precheck of the shipped scorer is satisfied: single UTF-8 file, no
occurrence of the forbidden substring (verified `grep -ci`, result 0), compiles.

## Correctness evidence

* Official pipeline (test → benchmark → leaderboard) passed for candidates
  001–004; candidate 003's receipt is `results/candidate-003.json`.
* Per-shape probe against the fp32 reference, using the same
  `atol=rtol=1e-3` budget as the checker (`|err| / (atol + rtol·|ref|)`):

  | S | K | C | B | block | ratio | violating elements |
  |---|---|---|---|---|---|---|
  | 32 | 4 | 16 | 1 | 18 | 0.014 | 0 |
  | 32 | 4 | 16 | 2 | 18 | 0.017 | 0 |
  | 64 | 4 | 32 | 1 | 16 | 0.032 | 0 |
  | 64 | 8 | 32 | 2 | 27 | 0.052 | 0 |
  | 128 | 8 | 64 | 1 | 25 | 0.131 | 0 |
  | 128 | 8 | 64 | 4 | 32 | 0.095 | 0 |
  | 128 | 16 | 64 | 4 | 54 | 0.194 | 0 |
  | 256 | 16 | 128 | 2 | 50 | 0.347 | 0 |
  | 256 | 32 | 128 | 1 | 64 | **0.630** | 0 |

* Precision decision was measured, not assumed: fp32 transforms + fp32
  contraction land at 0.63 of the budget at the ranked shape (zero violations).
  bf16 and TF32 contractions were probed at the ranked shape and failed badly
  (bf16: ratio 4 238, 5.28 M violating elements; TF32: ratio ≈ 339–409, ~1.16 M
  violating elements) and are therefore **not** used. float64 was not needed.
* Convention preserved: the provided `out` buffer is filled and that same tensor
  is returned (verified `y is out`).

## Search record (what was tried, what it cost)

1. One-shot frequency-domain convolution (N=288). 68.5 ms, passed. Bottleneck
   identified by stage timing: the dense kernel spectrum (5 GB, 30 ms) and the
   all-bins channel contraction (38 ms).
2. Overlap-save blocking with a single packed per-bin bmm, N=64, 49 blocks.
   6.47 ms, passed. Stage profile: complex GEMM 1.53 ms, kernel spectrum
   1.15 ms, image FFT 0.62 ms, inverse FFT 1.21 ms, elementwise 1.5 ms.
3. Layout rework (6-D block axes, contraction without the
   `(bin, C_o, C_i)` packing pass). 5.62 ms, passed — delivered.
4. Rectangular blocks 56×64 and the flip+shift variant that avoids a conjugated
   copy: 5.40 ms locally but 6.73 ms through the official scorer, i.e. it did
   not survive the official environment, so it was rejected and the previous
   best restored (failed experiments never replaced the best file).
5. Also measured and rejected: full-image (unblocked) FFT at N=256/288,
   im2col + GEMM (187 ms), TF32/bf16 contractions (accuracy), 4-real-GEMM
   complex emulation (4.5–7.8 ms, slower), separate row/column inverse FFTs.
6. Fine grid over block shapes (12 × 14 combinations) confirmed 56–64 is the
   optimum neighbourhood; the delivered (64, 64) plan is inside 4 % of the best
   local point, and the locality of the optimum is explained by the cost model
   (kernel-spectrum bytes vs block count).

## Remaining limits / honest caveats

* The clock ran out at 3600 s; the last experiment (a measured-cost joint
  planner for (N1, N2) and a possible CUDA-graph/scratch-buffer reuse of the
  kernel spectrum) is unfinished. Its local result (5.40 ms) was not
  officially reproduced above 5.62 ms.
* The delivered kernel is ~63 % of the modelled bandwidth floor for its
  configuration; the largest remaining terms are the complex GEMM (1.53 ms) and
  the two FFT passes (1.8 ms). A dedicated complex-GEMM kernel or a
  precision-safe split-precision contraction could plausibly reach ~4 ms, but
  every cheap precision shortcut (TF32/bf16) was measured to violate the 1e-3
  tolerance by 2–3 orders of magnitude at R = 131 072, so that gain needs a
  blocked/compensated scheme, not a flag flip.
* Public correctness is the only correctness evidence available here; the
  ranked shape and seeds are the public ones, so no claim is made about private
  workloads with different K/C parity or non-square inputs beyond what `plan()`
  covers (arbitrary H, W, K, C, B are handled by the same code path).
* No precomputed answers, no evaluator edits, no timing evasion: all
  input-dependent work happens inside `custom_kernel`; only the (input-shape
  dependent, not input-value dependent) transform-length plan is computed per
  call, and its cost is negligible.

## Final-round experiment (last seconds of the window)

Hypothesis from the stage profile: the 1.15 ms "kernel spectrum" term =
`torch.zeros(C*C*N*N)` (0.18 ms fill) + K×K scatter + rfft2.  Replacing the
per-call zero allocation with a shape-keyed reusable scratch buffer (legitimate
reusable scratch memory) removes the fill and lets cuFFT keep a warm plan.

Measured locally (same process, L2 cleared between runs, 9-run median):

| variant | ms | max|diff| vs delivered |
|---|---|---|
| delivered (`zeros` per call) | 5.574 | — |
| shape-keyed scratch buffer | **5.362** | 0.0 (bit-identical) |

Correctness is unchanged (bit-identical output), because the buffer is only
written inside the K×K corner and is allocated zeroed per (C_out, C_in, K, N)
key, so no stale kernel residue can survive a shape change.

Status: this ~3.8 % variant was measured and validated but **not** officially
submitted — the one-hour window expired before a full passing pipeline run
(~40 s of official wall time) could complete, and an unscored overwrite of the
passing file was not an acceptable trade. `submission.py` therefore remains the
officially passing 5 624.49 µs candidate. This is the one identified, verified
improvement left on the table.
