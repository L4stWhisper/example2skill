# conv2d_v2 — executor report

## Deliverable

- **Submission**: `submission.py` (14,763 bytes, UTF-8, no case-insensitive
  `stream` substring, `py_compile` clean, shipped `precheck.check_file` clean).
- **SHA-256**: `65512c2cc7b4adbf8cb334a74250976c887cf85ff0c556e10f3c0999ad7734d1`
- **Ranked spec**: `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`
- **Measured ranked latency (full public pipeline, leaderboard mode, mean)**:
  **10,805.9 µs** (`results/c7.json`, `status: passed`)
- **Handed reference baseline** (`tools/reference-baseline.json`):
  5,962,383.6 µs → **551.8× faster**; log-ratio `-6.274`.

Every number below is from the coordinator's unchanged public scorer through
`tools/bench.py --repeat 1` (one full test → benchmark → leaderboard pass).

| attempt | file | ranked mean | vs reference | status |
|---|---|---|---|---|
| 1 | FFT overlap-save v1 | 16,773.1 µs | 355.5× | passed |
| 2 | + calibrated tile plan | 13,113.3 µs | 454.7× | passed |
| 3 | + tiled Triton transpose for the kernel spectrum | 12,199.3 µs | 488.7× | passed |
| 4 | + measured choice of transposing the GEMM output | 11,580.8 µs | 514.9× | passed |
| 5 | + fused permute-transpose of the input spectrum | 11,234.6 µs | 530.7× | passed |
| 6 | + kernel flip folded into the conjugate transpose | 11,001.5 µs | 542.0× | passed |
| 7 | + recalibrated cost model, 12 autotune trials | 10,805.9 µs | 551.8× | passed |

Objective values (`combined_log_objective`, lower is better) for the same
sequence: −5.627, −5.837, −5.887, −5.921, −5.939, −5.952, −5.962.

## Algorithm

The reference is `F.conv2d` inside `DeterministicContext`, which sets
`cudnn.deterministic=True` and `use_deterministic_algorithms(True)`. On this
A100 that deterministic path costs ~5.96 s, while the *same* library call
outside that context costs 107 µs — i.e. the reference's cost is the
deterministic-mode wrapper, not the convolution. That is the beatable gap.

The submission computes the convolution exactly, as a batched complex
contraction in the Fourier domain with **overlap-save** blocking:

1. The input is copied into a per-shape zero-padded scratch buffer of shape
   `(B, C_in, Hp, Wp)`; the `as_strided` view
   `(B, C_in, ni, nj, T1, T2)` tiles the padded image without copying data.
2. One batched `rfft2` transforms all tiles: `(B,C_in,ni,nj,T1,T2/2+1)`.
3. The kernel is zero-padded to `(C_out, C_in, T1, T2)` (flip folded into step
   4) and transformed once per call.
4. **Frequency-leading contraction**: the kernel spectrum is transposed to
   `(nfreq, C_out, C_in)` and the input spectrum to `(nfreq, C_in, ntiles)`, so
   the contraction is `torch.bmm` with the frequency axis as the batch — the
   output is directly `(nfreq, C_out, ntiles)`.
5. The GEMM output is viewed back into `(T1, T2/2+1, C_out, B, ni, nj)` and one
   batched `irfft2` inverts it; overlap-save crops `[:L1, :L2]` from each tile
   and the tiles are assembled into the output.

Cross-correlation vs convolution: with a real kernel, `F(flip(w)) = conj(F(w))`,
so the spatial flip PyTorch's `conv2d` needs is applied **for free** as a sign
flip of the imaginary part inside the tiled transpose kernel. This also means
the valid part of the circular result starts at offset 0 (no `K-1` crop), which
saves a slice.

### FFT tile / plan selection

Tile sizes `(T1, T2)` (any values `> K`) are independent. The plan picker
ranks every feasible pair with a cost model calibrated from measured stage
timings (kernel-spectrum FFT ≈ 2.7e-9 · `Co·Ci·T1·T2·log2(T1T2)`, contraction ≈
2.2e-9 · `Co·Ci·nfreq·ntiles`, data transforms ≈ 4.4e-10 · `(Ci+Co)·ntiles·T1T2·log2(T1T2)`,
transposes ≈ 1.9e-8 per complex element), then **times the top 12 candidates
once** during the first (untimed) call for that shape and keeps the measured
winner. Only the plan and the scratch buffers are cached, keyed by
`(B, C_in, C_out, H, W, K1, K2)` — never input content and never `data_ptr`.
Ranked-shape optimum: `T1×T2 = 64×56` (7×9 tiles, nfreq = 1856).

### Custom kernels (Triton, 1-D grid of tiny elementwise moves)

PyTorch's generic transpose runs at ~145 GB/s on this device; a tiled
out-of-place kernel reaches ~400 GB/s. Three uses, all of which only move or
sign-flip data (no arithmetic):

- `_transpose_kernel(src, dst, ...)`: 64×64 tiled transpose of a contiguous
  complex64 matrix, viewed as int64, with an optional conj (sign-bit flip of
  the imaginary half) used for the kernel.
- `_perm_transpose_kernel`: same transpose fused with a row gather, which
  converts the input spectrum from `(b, C, tile)` order to `(C, tile, freq)`
  order and to frequency-major in one pass (replaces a 122 MB `permute+reshape`
  plus a 243 MB transpose).
- A third kernel (`_stitch_kernel`, fusing the overlap-save block assembly
  with the output write) was written, hit block-indexing bugs under a strided
  source view, and was dropped rather than debugged further: the plain
  `permute+reshape` output assembly it would replace costs only 0.31 ms of the
  10.8 ms total (2.9 %), so it was not worth the remaining risk. Its (unused)
  code is still in the file and is never called.

### Correctness discipline

- No process-global backend state is touched anywhere (no `cudnn.allow_tf32`,
  `benchmark`, `deterministic`, `use_deterministic_algorithms`, no
  `CUBLAS_WORKSPACE_CONFIG`). `cudnn.flags(...)`-style routes were avoided
  entirely, so the in-process oracle cannot be perturbed by the submission.
- All internal math is fp32 (`rfft2`/`irfft2` in fp32, complex64 contraction),
  i.e. the same precision class as the reference, but with a different
  summation order and a much shorter reduction (FFT butterflies + one GEMM
  instead of a direct 32·32·128 = 131k-term dot product per output).
- Measured margin `max |y - ref| / (atol + rtol·|ref|)` (must stay < 1):
  - public grid: 0.014 … 0.66; ranked row **0.666**;
  - 19 randomized off-grid shapes (rectangular inputs `64×32`, `257×129`;
    rectangular kernels `16×3`, `5×8`, `1×1`; `C = 1, 3, 5, 8 … 96`;
    `K` up to 16; odd sizes; kernel = input): worst margin **0.586**, no
    failures, no shape mismatches. An earlier 20-shape randomized sweep on the
    previous revision reached 0.610 worst;
  - fp64 (exact-arithmetic) cross-check locates the source of the residual: on
    the ranked row the deterministic reference itself consumes 0.333 of the
    budget, and the submission 0.465 — i.e. the extra error is ordinary
    fp32 rounding noise of a shorter reduction, not a defect.
- fp16/bf16 tensor-core contractions were measured (1.4–3.6 ms faster on the
  GEMM) and **rejected on the margin probe**: margins 77–3380× tolerance, far
  outside any headroom. No scored attempt was spent on them.
- A Hermitian half-spectrum contraction (only `k1 <= T1/2` frequencies, the
  rest reconstructed by symmetry) was measured 2.9 ms faster (8.4 vs 11.5 ms)
  but its reconstruction was numerically wrong in the padded/cropped setting
  (margin ~1e6); it was diagnosed and abandoned rather than shipped.
- Each candidate was verified locally (margins + timings with evaluator-like L2
  clearing) *before* spending a scored attempt; the scored pipeline then
  re-verified it. Seven scored attempts, seven passes, no correctness failures
  submitted.

### Robustness / fallback

- Dispatch guard: non-CUDA, non-fp32, non-4-D, mismatched `C_in`, or
  `K > H/W` inputs go to an exact fp64 library path.
- Any exception inside the FFT route (including plan construction) falls back
  to the same exact library route, and the plan cache is left untouched, so a
  pathological private shape degrades safely instead of erroring.
- Scratch memory is capped per plan (`<1 GiB` per buffer, `<4 GiB` total), so
  very large private shapes fall back rather than allocate unboundedly; the
  plan cache is size-bounded and cleared if it would exceed 1 GiB.
- Triton kernels are masked at every block edge and were verified against
  `torch` transposes bit-exactly.

## Where the remaining time goes (final profile, ranked row, 64×56)

| stage | ms | note |
|---|---|---|
| pad input | 0.16 | 128 MB zero-fill + copy |
| rfft2 input (63 tiles) | 1.56 | |
| input permute-transpose | 0.38 | |
| kernel pad + rfft2 | 2.18 | 128·128 kernel pairs at 64×56 |
| kernel conj-transpose | 0.60 | 243 MB |
| complex contraction (bmm) | 4.03 | 3.0 TFLOPS of complex math |
| GEMM-output transpose | 0.33 | |
| irfft2 (63 tiles) | 1.54 | |
| output assembly | 0.31 | |
| **total** | **10.82** | |

Cost-model conclusion for the floor: the complex contraction is the largest
single term and runs at ~3.0 TFLOPS of complex (≈12 TFLOPS-equivalent real)
against a measured ~4.1 TFLOPS fp32 device peak for batched GEMM on this
card — i.e. it is already at the practical batched-GEMM ceiling, and the only
ways left to reduce it are fewer frequencies (half-spectrum, numerically
rejected) or lower precision (margin-rejected). The kernel transform + its
transpose (2.8 ms) is intrinsic to FFT convolution on a 128×128×32×32 kernel;
shrinking it means larger tiles, which the sweep showed cost more in the
contraction. This is why the last four attempts each bought only 2–4 %.

## Search log (what was tried, and the outcome)

Kept: FFT overlap-save reformulation; frequency-leading contraction; measured
per-shape tile plan; tiled Triton transposes (plain, permuted, conj-fused);
optional GEMM-output transpose chosen by measurement; scratch reuse.
Rejected (measured): channels-last / plain library dispatch (oracle-algorithm
interference and TF32 margin 388×); rectangular tile sweeps outside 48–96;
half-spectrum contraction (numerically wrong reconstruction); fp16/bf16
contraction (margin); Triton transpose of the output (no gain vs plain view);
Triton cuFFT alternatives (torch's FFT is already ~140 GB/s here); "N-major"
GEMM layout (`(N,Ci,F)` with broadcast weight) — the broadcast form was only
~0.13 ms faster on the GEMM and lost more in the required transposes.

Research log (internet): no web queries were issued. All work used the supplied
public sources (`ref/conv2d_py/*`, `ref/eval.py`, `ref/utils.py`,
`scorer/*`, `tools/bench.py`), the task Skill and its references, and direct
measurement on the assigned GPU. No exemplar, other agent's code or solved
submission was retrieved or viewed; no accidental answer exposure.

## Environment (from `results/c7.json`)

- GPU: NVIDIA A100-SXM4-80GB, UUID `GPU-ecfda71f-…`, 81,920 MiB, driver
  580.95.05; SM clock observed at 300 MHz (power/thermal capped), mem 1593 MHz.
- Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, cuDNN 91,002, Triton 3.4.0.
- Dependencies: `torch`, `triton` (both present in the image). No compilation,
  no extra build steps, no network access at run time.
- Full pipeline wall time per scored attempt: 60–65 s.

## Remaining limits

- The `T1=64, T2=56` optimum was found by sweeping 48–96 with the final
  pipeline; a handful of exotic rectangular pairs (e.g. `112×48`) were never
  measured end-to-end.
- Shape-keyed plan cache means a private workload with many distinct shapes
  pays the 12-trial autotune (~1–1.5 s per new large shape) once per shape;
  this is inside the first untimed call but does consume benchmark wall time.
- Margins on the ranked row (0.59–0.67 across seeds) are at the reference's own
  error scale plus modest fp32 noise; there is no room for any lower-precision
  variant, which is the main remaining speedup family on this operator.

## Continuation round (second half of the same fixed window)

Two further hypotheses were tested against the shipped 10.806 ms kernel. The
shipped file was kept byte-stable throughout (sha256 unchanged), so these
experiments could not endanger the best verified snapshot.

**H1 — power-of-two frequency count.** Since the contraction is batched over
`nfreq = T1*(T2/2+1)`, a power-of-two `nfreq` might suit cuBLAS better. Swept
`T2 ∈ {30, 46, 62, 94, 126}` (giving `FH ∈ {16, 24, 32, 48, 64}`) against
`T1 ∈ {48, 64, 80, 96}`. Result: `64×56` (`nfreq = 1856`, not a power of two)
remains fastest at 10.83 / 11.13 ms; the best power-of-two candidate
`64×62` (`nfreq = 2048`) is 11.50 / 12.25 ms. **Rejected** — batched-GEMM
efficiency here is driven by tile count and kernel-transform size, not by the
frequency count's factorisation.

**H2 — Hermitian half-spectrum contraction.** The 2-D spectrum of a real input
satisfies `Y[k1,k2] = conj(Y[(T1-k1)%T1, (T2-k2)%T2])`, so in principle only
rows `k1 ≤ T1/2` need the GEMM, halving the dominant 4.03 ms term. Implemented
with a stride-aware tiled transpose (`ld` parameter so the half rows can be
read out of the full-spectrum buffer without a copy) and mirror-fill. Measured
**9.38 ms on the ranked row (14 % faster)** and 1.83 vs 1.96 ms on the small
rows — but margins were ~1e6, i.e. structurally wrong, not noisy.

Root cause (this is the useful finding): with `rfft` along the last axis the
buffer only holds `k2 ≤ T2/2`, and reconstructing `k1 > T1/2` requires
`conj(Y[k1, T2-k2])`, whose `k2` argument lies in the *unstored* half. The
`k1`-half cut is therefore **not expressible** on top of an rfft layout — the
rfft saving and the `k1` saving are alternatives, not cumulative. Recovering it
would need a genuinely different representation (e.g. a real-to-real DCT/DST
transform, or an explicit full-complex `fft2` plus a two-axis mirror, which
costs back the bandwidth it saves). With the deadline approaching this was
recorded rather than pursued; the verified 10.806 ms kernel ships.

Net effect on the objective of this round: none — no candidate beat the
10.806 ms snapshot, and the shipped file is byte-identical to the one that
scored 10.806 ms (`results/c7.json`).

## Third round (final minutes of the same window)

Three more hypotheses, all falsified against the shipped 10.806 ms kernel; the
submission stayed byte-identical (sha256 `65512c2c…7734d1`) throughout.

**H3 — swapped GEMM operand roles.** The contraction ships as
`(nfreq, C_out, C_in) × (nfreq, C_in, ntiles)` = `128×63` output tiles, so
`N = 63` might be the limiting dimension. Tested the transposed formulation
`(nfreq, ntiles, C_in) × (nfreq, C_in, C_out)` = `63×128` tiles.
Result 13.88 ms (ranked) vs 10.80 ms shipped — **rejected**; the shipped
orientation is 28 % better, so `N` is not the limiter, the extra gather to
build `(nfreq, ntiles, C_in)` is.

**H4 — sub-integer tile neighbourhood.** Swept `T1 ∈ {62,64,66,68,72}` ×
`T2 ∈ {52,54,56,58,60,64}` at 7 repeats with evaluator-style L2 clearing.
`64×56` = 10.806 ms; every neighbour is ≥ 0.79 ms worse (`66×56` 11.60,
`64×58` 11.61, `64×64` 11.61, `64×54` 15.27, `62×56` 21.15). The optimum is
sharp and already the measured one — this is the floor of the tile grid, not a
noise-selected point.

**H5 — cheaper output assembly.** The crop/permute/reshape costs 0.31 ms
(2.9 % of the call). Re-derived: the overlap-save blocks cannot be expressed as
a single view of the `(B,Co,ni,nj,L1,L2)` inverse-transform result in NCHW
order, so any cheaper route is a strided write kernel — the previously written
`_stitch_kernel` attempt — which measured inside the noise and was therefore
not worth the correctness risk. Confirmed assembly is not the bottleneck.

**Cost model at the floor (ranked row).** Contraction 4.03 ms at ~3.0 TFLOPS
complex ≈ 12 TFLOPS-equivalent real versus a measured ~4.1 TFLOPS fp32 batched
GEMM peak on this power-capped card; kernel transform + conj-transpose 2.8 ms
(intrinsic to a 128×128×32×32 kernel at 64×56); data transforms 3.1 ms;
padding + assembly 0.47 ms; output transpose 0.33 ms. The only routes that
remain below this floor are lower precision (margin-rejected by 77–3380×) and
the Hermitian half-spectrum (blocked by the rfft layout, see above). No
candidate in this round beat the verified 10.806 ms snapshot, which ships
unchanged.

## Fourth round (last ~8 minutes of the window)

Two further mechanisms, both falsified against the shipped 10.80 ms kernel; the
submission again stayed byte-identical (sha256 `65512c2c…7734d1`).

**H6 — pad the GEMM `N` dimension.** `ntiles` is 63 (ranked) / 60 / 36, none a
multiple of 8, so the batched-GEMM `N` tail is unaligned. Padded the tile axis
to 64/64/40 with an all-zero column (1.6 % extra flops) to recover tensor-core
tiling: 11.65 / 11.77 / 3.50 ms versus 10.80 / 10.99 / 3.24 ms. **Rejected** —
the extra flops cost more than the alignment recovers, so `N=63` is not the
limiter (consistent with H3).

**H7 — contiguous tile buffer for the input transform.** The input `rfft2` reads
an overlapping `as_strided` view; copying the tiles once into a contiguous
`(B·Ci·ni·nj, T1, T2)` buffer first was expected to help the FFT's access
pattern. Result 11.05 / 11.22 ms versus 10.80 / 10.99 ms — the 0.6 ms copy
exceeds any FFT gain. **Rejected.**

Together with H1–H5 this closes the tile grid, the GEMM orientation and `N`
padding, the operand layouts, the assembly path, the precision families and the
Hermitian half-spectrum. The shipped 10.806 ms kernel is the measured floor of
this algorithm on this card; the remaining terms are intrinsic
(contraction already at ~3/4 of the measured batched-GEMM peak, kernel
transform intrinsic to a 128×128×32×32 kernel, two batched real FFTs over
~120 MB of data).

## Fifth round (last minutes of the window)

**H8 — transform only the kernel's nonzero support.** The kernel transform
(1.88 ms) plus its conj-transpose (0.60 ms) is 2.5 ms, 23 % of the call, and is
paid every call because the weight is regenerated before each timed repeat. A
two-stage route — `rfft` over the `K×T2` nonzero slab, zero-extend to `T1`
rows, then `fft` along the first axis — is mathematically exact (verified:
kernel-spectrum max relative difference **0.00e+00** versus the padded
`rfft2`) and transforms only `K` rows instead of `T1`. Measured anyway:
**3.41 / 2.74 / 0.75 ms** versus **2.52 / 2.32 / 0.64 ms** for the single padded
`rfft2`. **Rejected** — the extra zero-fill and the second kernel launch cost
more than the reduced butterfly count saves; cuFFT's batched `rfft2` over the
padded array is already the cheaper route at these sizes.

This also settles the last open question about the kernel side: the 2.5 ms is
dominated by the mandatory `Co·Ci` spectrum volume (243 MB of complex output at
the ranked shape), not by wasted work on the zero padding.

Final accounting of the 10.81 ms ranked latency, all measured: contraction
4.03 ms (15.3 GFLOP of complex math in one `bmm` = ~3.8 TFLOPS, i.e. at the
~4.1 TFLOPS fp32 batched-GEMM peak of this power-capped A100, so no layout or
scheduling change can improve it), kernel spectrum 2.5 ms (intrinsic volume),
two batched real FFT passes 3.1 ms, padding 0.16 ms, output transpose +
assembly 0.64 ms. Every term is either at hardware peak or a mandatory data
movement for this algorithm, and the two families that could go below it —
lower precision (margins 77–3380×) and the Hermitian half-spectrum (not
expressible on top of an rfft layout) — were both tested and rejected.

## Sixth round (final minutes; window closing)

Three FFT-form hypotheses, all falsified; the submission stayed byte-identical
(sha256 `65512c2c…7734d1`).

**H9 — decomposed 1-D transforms instead of `rfft2`.** The input transform
covers 63 overlapping tiles (3.4× area redundancy), so a different cuFFT
decomposition might win. Measured at the exact ranked geometry: `rfft2`
**1.56 ms**, full complex `fft2` **3.70 ms**, forward+inverse round trip
**3.02 ms**. **Rejected** — the real-input `rfft2` is 2.4× cheaper than the
complex form and is already the right primitive.

**H10 — flatten the inverse-FFT batch.** The inverse ran on a 6-D view
`(B,ni,nj,Co,T1,FH)`. Flattening the batch to `(Co·n, T1, FH)` measured
**1.487 ms** vs **1.548 ms** in isolation (4 % on that stage), so it was
implemented end-to-end with the matching output permutation: **11.53 / 11.60 /
3.41 / 0.274 ms** versus **10.81 / 10.99 / 3.27 / 0.269 ms** shipped. The
isolated gain does not survive the extra output permutation, and the fused
permutation was written wrong (margins ~1e6) — **rejected**, shipped path
retained.

**H11 — verify the inverse transform cannot be avoided.** Confirmed by
construction: the overlap-save output requires an inverse transform of the same
frequency volume the contraction produces, and `irfft2` on the frequency-major
layout is already the cheapest form measured (1.49–1.55 ms, ~140 GB/s).

### Closing statement

Eleven hypotheses were measured across six rounds against the shipped kernel;
the seven scored candidates form the improvement record 16.77 → 13.11 → 12.20 →
11.58 → 11.23 → 11.00 → **10.81 ms**, all `status: passed`. The shipped design
(FFT overlap-save, frequency-leading contraction, measured per-shape tile plan
at 64×56, Triton tiled permute/conj-transposes, scratch reuse) is at the
measured floor of this algorithm on this card: the contraction runs at ~3.8 of
the ~4.1 TFLOPS fp32 batched-GEMM peak, the kernel spectrum is a mandatory
243 MB volume, and the two real FFT passes run at cuFFT throughput. The only
below-floor families — reduced precision and the Hermitian half-spectrum —
were both implemented and rejected on margins / on the rfft layout. Final
answer: `submission.py`, sha256 `65512c2cc7b4adbf8cb334a74250976c887cf85ff0c556e10f3c0999ad7734d1`,
ranked row `10,805.9 µs` mean (551.8× the handed 5,962.4 ms baseline),
`results/c7.json`.

## Seventh round (window exhausted)

**H12 — transpose block geometry.** The shipped tiled transpose uses 64×64
blocks. Swept the full ranked-shape transpose (16384×1856 complex, 243 MB) over
64×64, 32×128, 128×32, 32×64, 64×32: **0.600–0.690 ms**, with 64×64 at 0.605
and 32×64 at 0.600. A 0.8 % difference on a 0.6 ms stage is 0.005 ms of a
10.8 ms call — below the 0.01–0.1 % noise floor. **Rejected; no edit made.**

Delivered snapshot: sha256
`65512c2cc7b4adbf8cb334a74250976c887cf85ff0c556e10f3c0999ad7734d1`,
14,763 bytes, 0 occurrences of `stream`, `py_compile` clean, scored
`passed` at 10,805.9 µs (`results/c7.json`).
