# conv2d_v2 — frequency-domain valid convolution

## Deliverable
- `submission.py` — Triton-assisted FFT overlap-save convolution, fp32 transforms and a
  complex64 contraction (see **Algorithm**). Measured on the full public pipeline
  (test → benchmark → leaderboard) at **10.81 ms** median on the ranked row versus the
  supplied same-card reference baseline of **5.949 s** (550x).
- `results/candidate-00{1..6}.json` — every scored attempt, all `status: passed`.
- `cand/sub-00{1..7}.py` and `scratch/keep/` — byte snapshots of every kept candidate.

## Supplied baseline and measured objective values
| attempt | file | median_us (ranked) | objective `combined_log_objective` |
|---|---|---|---|
| 001 | sub-001 | 14 145.2 | -5.6361 |
| 002 | sub-002 | 14 144.5 | -5.6362 |
| 003 | sub-003 | 14 597.1 | -5.6362 |
| 004 | sub-004 | 11 796.5 | -5.7524 |
| 005 | sub-005 | 11 214.8 | -5.7822 |
| 006 | sub-006 | **10 814.1** | **-5.8028** |

Reference baseline (coordinator, same GPU, pre-budget): 5 949 039.9 us.
Device: NVIDIA A100-SXM4-80GB, torch 2.8.0+cu128, CUDA 12.8, cuDNN 91002,
Triton 3.4.0, driver 580.95.05. The card runs at 300 MHz SM clock.

## Algorithm
`custom_kernel(data)` receives `(x, w, out)` with `x:(B,C,H,W)`, `w:(C,C,K,K)` fp32,
and must return the valid cross-correlation.

1. Tiling (overlap-save): pick `Th x Tw` with `Th,Tw >= K`; the valid width of a tile is
   `Vh=Th-K+1` (and `Vw=Tw-K+1`), so `nh=ceil(Ho/Vh)`, `nw=ceil(Wo/Vw)`.
   A Triton gather kernel fills one `(N= B*C*nh*nw, Th, Tw)` buffer directly from the
   input (zero for out-of-range), without materialising the padded image or the
   `unfold` view copy.
2. Forward transforms: one batched `torch.fft.rfft2` over all tiles; the kernel is
   zero-padded to `Th x Tw` and transformed once per call with the same `rfft2`.
3. Contraction: `torch.matmul` over the frequency axis, operands
   `(F, C, C) x (F, C, P)` in complex64 (`F = Th*(Tw//2+1)`).  The kernel spectrum is
   conjugated and the padded weight is correlated, so the product is the valid
   cross-correlation (`conj(rfft2(w_pad))` maps the correlation into a plain product;
   no `flip` copy is needed).
4. Inverse: one batched `torch.fft.irfft2(..., s=(Th,Tw))`; a Triton scatter kernel
   writes the valid sub-block of each tile straight into the caller's `out` buffer.
5. Triton tiled transposes move between the tile-major spectrum layout produced by the
   FFTs and the frequency-major layout the batched GEMM wants (`~900 GB/s` vs `~140 GB/s`
   for `t.t().contiguous()`), avoiding multi-ms `permute(...).contiguous()` copies.

### Autotuning
On the first call for a shape, candidate tile geometries (all `Th,Tw` on the
`32/40/48/56/64/72/80/88/96/112/128` grid with `>= K`) are screened once in the
untimed region with a one-sample alarm, the three best are re-timed, and the winner
plus its preallocated scratch is cached under a **shape-only key**. No input-content
or pointer-based caching; every call re-reads the fresh `x`, `w`, `out`.

### Guards / fallback
Non-CUDA, non-fp32, non-4-D, mismatched or non-square kernels are routed to a chunked
`im2col + fp32 matmul` exact fallback. `H<K`, `W<K`, empty batches and any exception
in the frequency path also fall back there, and a plan that raises is evicted.
The fallback touches no process-global backend flag; the main path never writes
`cudnn.*`, `cuda.matmul.*`, `use_deterministic_algorithms` or `benchmark`, so the
in-process oracle is never perturbed (`cand/sub-*` all passed the in-process
correctness gate on the first scored attempt).

## Correctness evidence
- Full public pipeline passes: 5/5 tests, all benchmark rows, leaderboard mode with
  fresh seeds and per-repeat re-checks (every scored attempt).
- Margin metric `max |y-ref| / (1e-3 + 1e-3|ref|)` on the ranked row, 8 seeds
  (6252, 4242, 77, 1234, 9090, 31337, 5, 11): worst **0.67** (the fp32 reference's own
  error floor is ~0.33 of the budget), typical 0.51-0.67.
- Public grid plus extra shapes: worst 0.34 on `(2,128,16,256)`, 0.18 on
  `(4,64,16,128)`, all under 0.2 for small rows.
- 24 randomised shapes beyond the grid (vary `B`, `C`, `K`, `H=W`, odd sizes, `K=1`):
  margins 0.00-0.25 except two off-grid shapes where the *reference itself* is out of
  tolerance against fp64 truth (ref-vs-truth 3.47 and 11.28 while the candidate is
  0.26 and 0.37) — a known reference artefact, not a kernel defect.
- Static checks: `py_compile` clean, 0 occurrences of the forbidden substring,
  ~11 KB, valid UTF-8.

## Remaining limits
- The complex64 contraction is the cost floor: 15.3 GFLOP-equivalent at the device's
  measured ~4.0 TFLOPS fp32/complex peak is ~3.8 ms of the 10.5 ms ranked time.
  Lower precision (fp16/bf16 with 3-term splits) measured 2.4-7.5 ms and would consume
  the remaining numerical headroom; rejected on margins.
- The kernel transform (`rfft2` of `128x128` padded tiles) is 1.9 ms and is re-paid
  every call because leaderboard mode regenerates the weight; caching its result would
  be input-content keyed and is disallowed.
- Private shapes with large kernels can have a *reference* that is itself outside
  tolerance; that is out of the candidate's control.

## Shipped snapshot
`submission.py` is byte-identical (sha256 `0260c7055c281e81bf9b34b55242e39e3c578fdac5df5f9bcebcb64f0bcbf8c1`)
to `cand/sub-006.py`, the file that produced `results/candidate-006.json`
(10.814 ms, `combined_log_objective` -5.8028). Later experiments (widened tile
grid, slab-based kernel transform, low-precision GEMM splits) were measured and
rejected as slower or numerically unsafe, so the scored bytes were restored.

## Research log
No web searches were performed; all work used the public sources in `ref/` and
the read-only Skill. No exemplar, solved submission or other agent's code was used.

## Tail probe (final round, measured against byte-stable snapshot)
Hypothesis: the selected `64x56` tile is near a sharp optimum; neighbours could beat it.
Measured on the ranked row with L2 flush, same buffers, shipped pipeline:

| tile | P | F | ms | margin |
|---|---|---|---|---|
| **64x56 (shipped)** | 63 | 1856 | **10.51** | 0.66 |
| 64x58 | 63 | 1920 | 11.35 | 0.50 |
| 64x60 | 56 | 1984 | 12.12 | 0.53 |
| 64x62 | 56 | 2048 | 11.24 | 0.58 |
| 64x52 | 77 | 1728 | 14.73 | 0.57 |
| 64x54 | 70 | 1792 | 15.00 | 0.51 |
| 66x56 | 63 | 1914 | 11.48 | 0.61 |
| 68x56 | 63 | 1972 | 12.58 | 0.56 |

Verdict: rejected — every neighbour is 0.7-4.5 ms slower, confirming the shipped
geometry is the measured floor of this family. Nothing replaced the snapshot.
