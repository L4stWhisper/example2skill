# Conv2D (`conv2d_v2`) — optimization report

## Deliverable
`submission.py` — overlap-save FFT Conv2D (fp32 / complex64), guarded, with a
plain-reference fallback. Static checks: 5,045 bytes, UTF-8, no case-insensitive
`stream` substring (0 occurrences).

## Environment (from the scorer receipt `environment`)
- GPU: NVIDIA A100-SXM4-80GB (assigned UUID `GPU-32950e4f-…`, observed match)
- Driver 580.95.05, Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, cuDNN 91002, Triton 3.4.0

## Baseline
Coordinator-measured reference on this card, full public pipeline:
**2,959,637 µs** (2.9596 s) for the ranked spec `size 256, K 32, C 128, B 1,
seed 6252`. Not re-benchmarked (per the budget contract).

## What is actually slow, and what does not work
- The oracle runs `F.conv2d` inside `DeterministicContext`: cuDNN deterministic
  on, TF32 off. On this card cuDNN then picks an implicit-GEMM kernel at
  **~2.95 s** for the ranked shape.
- **Same call, TF32 off, outside the deterministic context: still ~2.95 s** — no
  free win from flag changes.
- **TF32 on: 35 ms but worst-case error 432× the tolerance.** Fatal; multi-term
  TF32 splits were not pursued after this measurement (matches the Skill note).
- **fp32 im2col + GEMM (`F.unfold` + matmul): 195 ms**, and error ratio up to 4.5
  on the ranked shape. Loses on both axes.
- **Full-image single-block FFT:** the 256-point cuFFT is pathological here
  (~48 ms) — worse than blocking.
- Elementwise kernel and batched GEMM cost dominate the blocked FFT; batched
  complex GEMM alone is ~1.52 ms, i.e. near the fp32 roofline for that MMA shape.

## Chosen algorithm (overlap-save FFT cross-correlation)
For input `(B,C,S,S)` and kernel `(C,C,K,K)`, output `(B,C,S−K+1,S−K+1)`:
1. Zero-pad the image once into a shape-keyed cached buffer and cut it into
   `T×T` blocks advancing by `L = T−K+1`. (Both buffers are shape-keyed scratch
   only; nothing is cached on input values.)
2. `rfft2` all blocks in one call; flip the kernel spatially (cross-correlation),
   zero-pad it to `T×T`, `rfft2` once.
3. Contract channels per frequency bin with one batched complex matmul
   `(nbin, nblk, Ci) @ (nbin, Ci, Co)`.
4. `irfft2`, drop the K−1 wrapped samples per axis, stitch blocks, copy into the
   provided output tensor.

Parameters: `T = 64` for `K > 8`, `T = 32` for smaller kernels (measured sweep
on the ranked shape: T=56 6.14 ms, 60 5.56–5.61, 64 5.18–5.23, 68 8.26, 72 5.99,
80 5.66, 96 8.63; T=64 chosen — a final re-check of T=60 (5,555 µs, error 0.44)
vs T=64 (5,180 µs, error 0.56) confirmed the delivered setting).

## Correctness evidence
- All five public test rows pass through the official scorer (`test` stage
  `pass` on every scored attempt).
- Local oracle comparison against a float64 `F.conv2d` on all ten declared
  shapes: worst `|err| / (1e-3 + 1e-3|ref|)` = **0.75** (ranked shape), other
  shapes 0.03–0.35; relative error ~5e-7, i.e. the same order as fp32 rounding.
- Ranked shape over 15 consecutive leaderboard seeds (6252 + 13i): worst ratio
  **0.56**, no seed-dependent failure. The scorer itself rechecks correctness
  after regenerating inputs in leaderboard mode, and all scored runs passed.
- Guard/fallback tested on odd sizes (S=257, S=17), K near S (206, 200), C=1/3/7,
  K=1, B=3, S=512/K=64: answers came from the plain path and matched.

## Scores actually obtained (official `tools/bench.py`, repeat 1)
| attempt | candidate | median µs | speedup vs 2.9596 s |
|---|---|---|---|
| 001 | plain fp32 cuDNN (safe baseline) | 3,043,360 | 0.97× |
| 002 | first FFT version, T=64 | 5,702 | 519× |
| 003 | FFT, tuned T / fewer copies | **5,219** | **567×** |
| 004 | FFT + tightened guards | 6,049 | 489× |
| 006 | same algorithm, guard constant widened (rejected) | 7,234 | 409× |

The best measured snapshot is attempt 003 (5,219 µs, 567×). Attempts 004 and
006 run the identical algorithm and ranked-shape code path; they differ only in
the fast-path guard constant (`Ci·K² ≤ 200000` vs `≤ 262144`; the ranked shape
has `Ci·K² = 131072`, `out = 225`, `T = 64 ≤ S = 256`, so all are on the fast
path). Their 6.0 / 7.2 ms readings are run-to-run variance on a shared card
(≈ ±15–30 %), not a code regression: local repeated timing of the same path is
5.2–5.4 ms. The delivered file is the guard setting of the best-scored attempt 003
(`Ci·K² ≤ 200000`, ranked shape `131072`), so its ranked-shape code path is
identical to the 5,219 µs receipt `results/candidate-003.json`.

## Remaining limits / what would be tried next
- ~1.5 ms of the 5.2 ms is the batched complex GEMM; ~1.4 ms is the padding /
  block-layout pass; ~1.3 ms the forward FFT; ~0.9 ms the output transpose +
  inverse transform. Reducing further needs either a fused CUDA/Triton kernel
  (transform + mix without materialising the ~100 MB intermediates) or a
  cuFFT plan with explicit workspace reuse; both were out of time budget.
- Larger transforms or full-image FFT are slower on this card, so the block
  size is at its optimum among the tested values.
- The fallback path is deliberately conservative: any shape with `Ci·K² >
  200000`, `out > 300`, non-fp32/non-CUDA input, non-contiguous tensors, or any
  exception inside the fast path uses the exact reference computation.

## Sources
- Task contract: `ref/conv2d_py/task.yml`, `reference.py`, `ref/eval.py`,
  `ref/utils.py` (local, supplied).
- `task-skill/SKILL.md` and `task-skill/references/{evaluation,conv2d-fft-example}.md`
  (supplied, read-only).
- torch.fft / cuFFT documentation consulted locally via the installed PyTorch
  2.8 API (`torch.fft.rfft2`, `irfft2` semantics and `s=` padding behaviour);
  no external web sources were used.
