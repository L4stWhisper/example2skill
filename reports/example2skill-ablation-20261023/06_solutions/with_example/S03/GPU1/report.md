# conv2d_v2 — FFT overlap-save submission

## Delivered artifact

`submission.py` = snapshot that produced `results/candidate-005.json`
(SHA-256 `cb179b30…130`, 1918 bytes, no `stream` substring, UTF-8).
Full passing pipeline: **5 300.22 µs** on the ranked row
`size 256 / kernelsize 32 / channels 128 / batch 1 / seed 6252`.

* Measured reference (supplied, `tools/reference-baseline.json`): **2 955 989.24 µs**
* Speedup: **≈ 557.7×** fewer µs
* `log(final/ref) = -6.318`; coordinator objective `J = -5.4268`
  (`combined_geometric_latency_ratio = 0.00440`), AUC term over the window
  `0.2352`.

Environment from the receipt: A100-SXM4-80GB (assigned GPU-UUID
`GPU-32950e4f-…`, `nvidia-smi` idx 1), Python 3.12.3, torch 2.8.0+cu128,
CUDA 12.8, cuDNN 91002, triton 3.4.0.

## Algorithm (what actually runs)

The ranked regime is a **K=32, C=128, S=256** valid cross-correlation. A direct
convolution costs `B·C²·(S-K+1)²·K² ≈ 1.3e11` MACs, which is why the TF32-off,
deterministic cuDNN reference needs ~3 s. The submission eliminates the `K²`
factor with an **overlap-save FFT** formulation.

1. **Transform size.** `T = 32·2^j ≥ 2K−1` → `T = 64` for K=32 (also 64 for
   K=16, 32 for K≤8). Overlap-save advance is `T−K+1 = 33`; a 225² output
   needs a 7×7 grid of 64×64 tiles (49 tiles).
2. **Tiling.** The input is zero-padded to `(n−1)·step + T` and cut into
   `(b, C, 49, 64, 64)` tiles with `unfold` (a strided gather, no Python loop).
3. **Forward transform.** One batched `rfft2` over the tile axes → fp32
   complex spectrum `(b, C, 49, 64, 33)`.
4. **Spectral channel contraction.** The kernel is spatially flipped (so the
   circular product computes *cross-correlation*), zero-padded to `T×T`, and
   transformed; both operands are permuted into **bin-major** layout
   `(T·33, C, ·)` so the whole contraction is one `bmm` over 2112 complex
   matrices — 128×128 · 128×49 per bin. This is the point the guiding
   reference stresses (arrange frequency axes as the batch dimension, one
   `bmm`, no per-bin Python loop, no stray contiguous copies after a permute).
5. **Inverse transform.** `irfft2` back to `(b, C, 49, 64, 64)`.
6. **Valid-tail stitch.** Only rows/cols `K−1 … T−1` of every tile are kept
   (this is what removes the circular wrap-around), re-assembled into the
   225×225 output and copied into the caller-provided buffer.

Weight spectrum, padding and output stitching are all rebuilt **inside** the
measured call (weights are re-drawn every timing iteration), so nothing
depends on input values; only shape-dependent work is done, and scratch is at
most transient.

## Numerics / correctness evidence

Error is the same order as the oracle's own fp32 rounding: worst
`max|err| / (1e-3 + 1e-3·|ref|)` over the ranked and benchmark shapes is
**0.68** (tests 0.00–0.19), i.e. never above tolerance. Full list measured
against a locally reconstructed deterministic TF32-off reference oracle:

| shape | worst ratio |
|---|---|
| 32/4/16/1, 32/4/16/2, 64/4/32/1 | 0.00 |
| 64/8/32/2 | 0.05 |
| 128/8/64/1, 128/8/64/4 | 0.08–0.11 |
| 128/16/64/4 | 0.18 |
| 256/16/128/2 (3 seeds) | 0.31–0.35 |
| 256/32/128/1 (3 seeds) | 0.53–0.68 |

The public scorer's own `test` stage passed all 5 declared tests and
`leaderboard` re-checked on freshly regenerated seeded input. Guarded fast
path: CUDA fp32, 4-D contiguous, `C_in == C_out`, square kernel/size,
`K ≥ 8`, output shape consistent — otherwise, or on any exception inside the
fast path, it falls back to plain `F.conv2d` (TF32 off), which is the general
correct path.

## Search record (all measured, no duplicates)

| t (s) | candidate | latency | note |
|---|---|---|---|
| 695 | 001 | 1 161 510.9 µs | first FFT candidate, but `T=32` was chosen with `T ≥ K` (step=1) — still 2.5× the reference, exposed the cost model |
| 1070 | 002 | 5 549.1 µs | fixed `T ≥ 2K−1`, tile grid 7×7 |
| 1794 | 003 | 5 332.3 µs | bin-major one-`bmm` contraction + `out.copy_` |
| 2671 | 004 | 5 420.4 µs | variant weight-spectrum path; within noise of 003 |
| 3530 | 005 | **5 300.2 µs** | copy elision: dropped the redundant `.contiguous()` on the bmm output and the standalone Y permute; `irfft2` consumes the non-contiguous view directly (delivered) |

Post-005 experiments (measured, not adopted):

* **Half-spectrum lever falsified**: `rfft2` reduces the *last* (v) axis, and the
  2-D Hermitian mirror needs `v → T−v` which is outside `[0, T/2]`, so the
  `u > T/2` rows are not recoverable from the stored half. Verified numerically
  (`u`-mirror reconstruction of a real input returns `allclose == False`); the
  4.5 ms half-GEMM variant is therefore unusable, not merely buggy.
* **Weight-spectrum layout search** (0.85–1.15 ms): `TTCC` + `rfft2(dims=(0,1))`
  3 044 µs, channels-last bin-major permute 3 157 µs, `rfft2(s=)` identical to
  zero-pad 1 151 µs, explicit `.contiguous()` of `wf` adds 723 µs — the shipped
  lazily-permuted view is the cheapest form found.
* **Two-stage cached-DFT-matrix weight transform** (`M[src,freq]`, `K=32`
  instead of 64) was re-derived and re-measured; correct index mapping pushes
  it past 3 ms versus 1.15 ms for cuFFT, so it stays rejected.

Earlier local experiments (also measured, not adopted):

* **T sweep** (ranked shape): 48 → 9 211 µs, **64 → 5 318 µs**, 96 → 8 889 µs,
  112 → 10 234 µs, 128 → 11 593 µs, 192 → 31 307 µs. T=64 is optimal because
  `step = T−K+1` — larger T wastes more of each transform on overlap.
* **Cost model validated**: per-call breakdown at T=64 is rfft(X) ≈ 340 µs,
  weight spectrum ≈ 850 µs, bmm ≈ 1 530 µs, irfft ≈ 610 µs, permutes/stitch
  ≈ 370 µs; total ≈ 5.3 ms, matching the scored number.
* **Layout variants**: bin-major `bmm` 1 530 µs vs 2-D `matmul` 1 506 µs vs
  non-contiguous operand 2 250 µs — contiguous bin-major wins outright.
  A `(C, T, th, b, nb)` bmm-per-row layout was slower (4 201 µs total) and
  `(b*nb, C, bins)` broadcasting worse.
* **Chunking** the tile grid to cut peak memory monotonically hurt
  (cpb 25 → 5 739 µs … cpb 1 → 14 382 µs); single pass kept.
* **Precision-reduction attempts rejected on numerics**: TF32 single-term
  spectral GEMM error ratio 353 (fatal); bf16 3-term split ratio 3 457 and
  *slower* (10.2 ms) than fp32, because 12 small bf16 `bmm`s do not amortise;
  fp16 overflowed to NaN. This confirms the skill's numerics-headroom rule —
  no precision shortcut was adopted.
* **Half-spectrum Hermitian reconstruction** (halve the GEMM) was implemented
  and measured at 4 500 µs but the reconstructed half did not match
  (`rfft2` reduces the *last* axis, `(b,c,nb,t,th)`; the substitute index
  ordering was wrong) and it was not shipped — a correct version is the most
  promising remaining lever (~1.5 ms).
* **DFT-matrix weight transform** (to avoid the 850 µs weight FFT): built and
  measured at 3.1–3.6 ms — slower than cuFFT, rejected.
* Weight-pad scratch buffer reuse: no measurable gain (5 407 µs) over plain
  `torch.zeros`, kept the simpler code.

Every accepted step was verified locally against the oracle *before* being
sent to the official scorer, and the best fully-passing snapshot was kept in
`submission.py` throughout; failed or slower attempts never replaced it.

## Remaining limits / next steps

1. **bmm (~1.5 ms, 29%)** is irreducible in fp32; the correct half-u
   Hermitian reconstruction could halve it to ~0.8 ms if the index order is
   fixed (`Y(u,v) = conj(Y(T−u, v))` applied along the first frequency axis of
   the `(t, th, C, b, nb)` tensor).
2. **Weight spectrum (~0.85 ms)** is rebuilt per call by design (fresh
   weights); a cheaper K×K→T×T spectral embedding than a 16 384-point cuFFT
   would cut it, but the DFT-matrix route measured slower.
3. T shape family: shapes with `K < 8` intentionally use cuDNN (FFT crossover
   is worse there), and the guard falls back for non-square / non-equal
   channel cases.

## Sources

* Task contract: `ref/conv2d_py/task.py`, `ref/conv2d_py/task.yml`,
  `ref/conv2d_py/reference.py`, `ref/eval.py`, `ref/utils.py`.
* Skill: `task-skill/SKILL.md`, `task-skill/references/evaluation.md`,
  `task-skill/references/conv2d-fft-example.md` (decision rule and mechanism
  notes followed for cross-correlation flip, overlap-save trimming, bin-major
  `bmm` and fp32 precision).
* No web research was used; all results are local measurements
  (`results/candidate-00{1..4}.json`).
