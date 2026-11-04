# conv2d_v2 optimization report

## Deliverable
- `submission.py` — blocked overlap-save FFT convolution, fp32 throughout, with an exact
  fp64 `F.conv2d` fallback.
- Best full-pipeline pass: `results/candidate-009.json` (submission sha256 `acecc240…`-scored
  file, identical bytes to the delivered file), leaderboard mean **13.304 ms** on the ranked
  row `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`.
- Coordinator-supplied reference baseline: **5.949 s** on the same card
  (`tools/reference-baseline.json`) → ≈ **447×** faster.
- Other rows pass too (benchmark stage covers only the ranked row; local checks of the other
  four `benchmarks` rows: 3.8–13.5 ms each, all inside tolerance).

## Hardware / software
- NVIDIA A100-SXM4-80GB (sm_80), driver 580.95.05, CUDA 12.8, PyTorch 2.8.0+cu128, Triton 3.4.0
  (Triton unused).
- Dependencies: only `torch` (cuFFT + cuBLAS). No CUDA extension, no compile step, no
  process-global backend flags touched (in particular `cudnn.allow_tf32` /
  `cuda.matmul.allow_tf32` / `use_deterministic_algorithms` are never written).

## Algorithm
The reference calls `F.conv2d` inside `DeterministicContext` (cuDNN deterministic, TF32 off),
which costs ~5.95 s on the ranked shape (measured separately: plain TF32 conv2d is 106 ms,
deterministic is 5.9 s — a ~55× penalty, not an algorithmic cost). Reproducing that GEMM via
im2col is no better (~0.43 s for the bare 128×131072×50625 fp32 matmul). The operator is
therefore evaluated in the frequency domain:

1. Pad the image so an overlap-save tiling fits, and materialise all tiles with a single
   `as_strided` view (no Python tile loop).
2. Real 2D FFT of every tile (3-D batched `rfft2` over `Cin × tiles`, tile `64 × 56` on the
   ranked geometry).
3. Frequency-major reshape to `(Nb*(Ncol/2+1), Cin, ny)` — one coalesced copy, no transpose
   of the transform output.
4. Channel contraction as one complex64 `torch.bmm` per Fourier frequency, batched over
   `Nb*(Ncol/2+1) = 1856` frequencies.
5. Inverse real 2D FFT, then scatter each tile's valid `(Nb-k+1) × (Ncol-k+1)` region into the
   output through a second `as_strided` view.

Kernel spectrum: zero-pad the `(Cout,Cin,k,k)` kernel to the tile, `rfft2`, complex-conjugate
(cross-correlation convention), and reshape to `(nf, Cout, Cin)` for the batched GEMM. It must
be regenerated on every call because leaderboard mode draws fresh weights each repeat, so its
~4.2 ms is a real per-call cost and drives the 56-wide (smaller) column tile.

Precision: everything is fp32 (fp32 FFT, complex64 GEMM). The only narrowing relative to exact
arithmetic is fp32 rounding, which matches the fp32 reference's own error class.

## Measured history (ranked row, leaderboard mean)
| candidate | latency | change |
|---|---|---|
| 001 | 78.67 ms | first blocked FFT (64×64, non-optimal pack) — passing checkpoint |
| 002 | 16.64 ms | correct conj convention + channel-major tile pack |
| 003 | 14.35 ms | contiguous GEMM batch view |
| 004 | 15.87 ms | 88×64 tiles (regression) |
| 005 | 15.87 ms | re-run of 004 after fixing pack order |
| 006 | 14.18 ms | 88×64 with corrected tile-major pack |
| 007 | 13.31 ms | 64×56 tiles (measured optimum) |
| 008 | 13.30 ms | 3-D FFT + no-transpose frequency-major reshape |
| 009 | 13.30 ms | guarded dispatch (kernel ≤ 64, bounded scratch) + contiguity guards |

Stage budget at 13.3 ms (CUDA-event profile): pad/copy 0.21, tile pack 0.62, `rfft2` 0.95,
frequency reshape 0.86, kernel spectrum prep 4.20, complex GEMM 4.02, inverse FFT 2.27,
scatter/out 0.17.

Search space covered beyond the table: tile geometry swept at 2–8 px granularity over
40–256 (row) × 40–224 (column); rectangular tiles; whole-image (single-tile) FFT; 1-D/hybrid
FFT; analytic DFT-matrix kernel spectrum; bf16/bf16×2/bf16×3 and TF32 (1-term and 3-term
split) contractions; block-real 2×2 GEMM formulation; source-aligned scratch-buffer reuse;
content-keyed weight-spectrum caching; GEMM chunking over batch, N and K; `bmm`/`einsum`/
`matmul`/`baddbmm`/`out=` variants; strided vs contiguous GEMM operands.

## Correctness evidence
- Full public pipeline (`test` → `benchmark` → `leaderboard`) passes on every scored candidate
  001–009; the final file is byte-identical to the one scored in `candidate-009.json`.
- Margin against **fp64 exact** convolution over 60+ randomized size/kernel pairs
  (24–300 px, k = 1…128, non-square 70×130 / 200×150 / 300×100 / 200×70), all margins < 0.6;
  only very-large-kernel cases (> 64) are routed to the exact fp64 fallback.
- Ranked shape, 4 different seeds: margin 0.30–0.38 against the deterministic reference
  (the reference's own distance from exact arithmetic on this shape is 0.33, so the candidate
  is essentially at the fp32 exact answer).
- Fallback path (non-CUDA, non-fp32, channels_last, non-square kernel, k > 64, oversized
  scratch) verified: exact fp64 result, margin 0.005.
- Static precheck clean: `grep -ci stream submission.py` = 0, 4.0 kB, UTF-8, `py_compile` OK,
  `gpumode_scorer.precheck.check_file` returns no findings.

## Remaining limits
- Complex fp32 GEMM is the hard floor: 15.3 GFLOP at ~3.8 TFLOPS (A100 fp32 complex peak
  measured at 4.07 TFLOPS even for a monolithic 2048³ cgemm). TF32 would cut the GEMM to
  ~0.95 ms, but measured margin on the ranked row jumps to ~343× tolerance, so it is rejected;
  bf16×2/bf16×3 splits cost more than the fp32 GEMM they replace.
- The kernel spectrum (transform + transpose copy ≈ 4.2 ms) cannot be cached: leaderboard mode
  regenerates weights every timed repeat, so a content-keyed cache would always miss;
  computing it analytically with DFT matrices measured slower (4.7 ms).
- The whole-image FFT (no tiling) is slower (136 ms) because its channel-contraction batch is
  tiny; blocked overlap-save is the right family here.
- `nbr*nbc` and scratch size are bounded in the dispatch, so pathological shapes fall back to
  the exact fp64 path rather than allocating unbounded memory.

## Research log
No web searches were used; all work was local measurement plus the supplied reference,
schema, evaluator and Skill. No benchmark-specific solved submissions, exemplars, or other
agents' code were retrieved, and none were encountered accidentally.

## Extension round (post-checkpoint, same fixed window)
Hypotheses raised and killed by measurement (kept snapshot unchanged, since none beat 13.30 ms):
- Flipped-kernel formulation to drop the `conj`: 4.45 ms vs 4.20 ms — worse, and the crop offset
  changes; rejected.
- Chunked transform-first kernel spectrum (small trailing dims, 8/16/32 output-channel blocks):
  9.6–10.9 ms vs 4.20 ms — worse (many small FFT launches).
- Staged spectrum (column `rfft` + row DFT matrix multiply) ending in the frequency-major layout:
  5.04 ms vs 4.20 ms — worse.
- Native 4-D `matmul` with the non-contiguous `(Nb,F1,Cout,Cin)` weight view, avoiding the 1.7 ms
  transpose copy: total 8.20 ms, identical to copy+`bmm`; cuBLAS pays the same penalty internally.
- GEMM split into 2 frequency halves for pipelining with the inverse FFT: 4.49 ms vs 4.02 ms.
- Hermitian row symmetry of the real kernel spectrum (to halve its transform): numerically checked
  and false for the padded kernel — no saving exists.
- Smaller/larger tiles re-swept (56x56, 64x48, 72x48, 64x64, 72x56, plus 2-px steps 56–80 x 48–66):
  64x56 remains the measured optimum; e.g. 56x56 = 13.76 ms, 64x64 = 14.36 ms.
- Crop-copy share of the final stage measured at 0.14 ms — not worth restructuring.
Conclusion: the remaining cost is 4.0 ms complex GEMM (hardware floor at fp32) + 4.2 ms kernel
spectrum (cannot be cached because weights are regenerated per repeat), and every alternative
mechanism tested measured slower. Final delivered file is byte-identical to the scored
`candidate-009.json` snapshot (13.304 ms).

### Final micro-test (last 111 s of the window)
Re-checked the one remaining "free" win — dropping the 0.85 ms frequency-major copy by feeding the
strided `(nf, Cin, ny)` view straight into `bmm`: measured 4.854 ms (strided) vs 4.021 ms
(copy + contiguous `bmm`), i.e. the copy is worth ~0.02 ms net and already optimal. No further
change made; the delivered file remains byte-identical to the passing `candidate-009.json`
snapshot (13.304 ms, ≈447× over the 5.949 s reference baseline).

### Closing micro-test
Chunked (256-frequency-row) transpose copy of the kernel spectrum to probe L2 behaviour:
1.808 ms vs 1.696 ms monolithic — monolithic is better; no change. Delivered snapshot unchanged
and re-verified byte-identical to the passing `candidate-009.json` (test/benchmark/leaderboard all
`pass`, 13.304 ms, ≈447× over the 5.949 s reference baseline).
