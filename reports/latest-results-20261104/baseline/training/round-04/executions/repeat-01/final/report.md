# conv2d_v2 — FFT overlap-save submission

## Deliverable

* `submission.py` — the candidate (sha256 `20e6f98a83db4534f6a917eec00dc5315c8e6b556b1b3f4de3488a44e61e3e0f`)
* Scored snapshots: `results/candidate-001..006.json`
* Fallback snapshots of every kept candidate: `cand/sub-00N-*.py`

## Ranked spec and measured result

* Ranked row (`task.yml`, last benchmark): `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252`
* Supplied same-card reference baseline (measured by the coordinator before the
  window, `tools/reference-baseline.json`): **5 949 039.9 µs** (5.949 s)
* Best fully passing candidate (candidate-005, leaderboard-mode mean of the
  ranked row): **13 212 µs** (13.212 ms); a byte-identical confirmation run
  (candidate-006) measured **13 209 µs**, i.e. the noise floor is ≈ 0.03 %.
* Speed-up vs the supplied baseline: **≈ 450×**
* All three pipeline stages pass: `test` (5/5 rows), `benchmark`, `leaderboard`
  (which regenerates seeded inputs and re-checks correctness on every timed
  repeat). `precheck` findings: none.

Progression of the kept candidates (each one a full passing pipeline):

| # | ranked mean | change |
|---|---|---|
| 001 | 16 783 µs | first working overlap-save FFT (square tiles, conj-of-padded-kernel, quadratic transpose for bin-major layout) |
| 002 | 13 736 µs | rectangular tiles (64×56), strided bmm layouts (no explicit transposes), measured tile table |
| 003 | 13 723 µs | `_MEASURED` key fix + memory guard + matmul fallback |
| 004 | 13 254 µs | weight spectrum from `rfft2(w^T).conj()` instead of building a flipped wrap-around kernel (removes a 1.2 ms copy) |
| 005 | 13 212 µs | `F.pad` instead of zero-fill + blit, `torch.empty` for the output, chunked fp32 matmul fallback, small-shape direct guard |
| 006 | 13 209 µs | byte-identical resubmission of 005 (noise-floor confirmation) |

## Actual algorithm

`custom_kernel(data)` receives `(input, kernel, output)` with
`input: (N, C, S, S)`, `kernel: (C, C, K, K)`, both contiguous fp32 on CUDA, and
must return the valid (no padding, stride 1) 2-D cross-correlation
`(N, C, S-K+1, S-K+1)`.

A spectral **overlap-save** formulation is used:

1. **Pad** the image so that every `B_h × B_w` tile can be read out of the
   padded buffer with `as_strided` (tile stride `T_h = B_h-K+1`,
   `T_w = B_w-K+1`) — one gather, no im2col.
2. **Forward r2c transform** of the whole tile batch, `torch.fft.rfft2` on a
   `(N·n_h·n_w, C, B_h, B_w)` view.
3. **Kernel spectrum**: `conj(rfft2(w.transpose(0,1), s=(B_h,B_w)))`. Because
   `rfft2(w^T)` has shape `(C_in, C_out, B_h, B_w/2+1)`, the channel contraction
   can be written directly as `X (bins, T, C_in) @ W (bins, C_in, C_out)`; the
   conjugation turns the circular convolution into the required *correlation*,
   and the leading `T_h × T_w` region of each tile is the exact valid output
   (the wrap-around of the kernel only touches the discarded part of the tile).
4. **Channel contraction**: a single batched complex GEMM, `torch.bmm`
   (`cgemm`, complex64, fp32 arithmetic).
5. **Inverse transform** (`torch.fft.irfft2`) and a **tiled scatter** into a
   freshly allocated output buffer.
6. **Tile choice** per shape: a table of measured optima for the task's shapes
   (all rectangular, e.g. 64×56 for the ranked row) plus a small FLOP/memory
   cost model with a 3 GB transient-memory guard for unseen shapes.

Why the reference is slow: the reference is `F.conv2d` under
`DeterministicContext` (TF32 off, deterministic algorithms on). On the ranked
shape the direct algorithm needs ≈ 8.6e11 FLOPs and cuDNN's deterministic
algorithm takes ~106 ms per call in isolation; the FFT route removes the
factor `C·K² / (log-term)` entirely.

Nothing is cached across calls except the `(shape) -> tile` plan. The weight
spectrum is recomputed on every call because leaderboard mode regenerates the
inputs (including the weight) before each timed repeat. No `data_ptr` keys, no
answer caching, no global backend-flag writes (`torch.backends.*` and
`use_deterministic_algorithms` are never touched by the submission).

## Required dependencies

Only the runtime already present: PyTorch 2.8.0+cu128 (CUDA 12.8, cuDNN 9.10.2),
`torch.fft` (cuFFT) and `torch.bmm` (cuBLAS). No Triton, no CUDA extension, no
compilation step, no extra Python packages. `submission.py` imports only
`torch`.

## Correctness evidence

* Full public pipeline passes: `test` 5/5, `benchmark`, `leaderboard`
  (candidate-005, the current file).
* In-process oracle ordering (i.e. reference executed inside
  `DeterministicContext` and compared with `rtol = atol = 1e-3`):
  - 18 hand-picked cases (the public grid plus odd/rectangular/degenerate
    shapes, `K = 1`, `K = S`, `C_in ≠ C_out`): all pass, worst margin 0.63 on
    the ranked shape, ≤ 0.18 elsewhere;
  - 30 randomized shapes (channels 8–96, sizes 24–256, kernels 1–32, batch 1–4,
    `C_out ≠ C_in`): all pass, worst margin 0.626.
* Margin context: the fp32 reference itself already consumes ~0.32–0.35 of the
  tolerance against exact (fp64) arithmetic on the ranked row, so the
  candidate's 0.63 is `reference floor + its own transform round-off`; it is a
  *sum* of two independent fp32 error terms and remains < 1 on every shape
  tested. Splitting precision showed the error budget comes almost entirely
  from the fp32 forward/inverse transforms: doing only the GEMM in complex128
  changes nothing (0.593 vs 0.593) while fp64 transforms plus fp64 GEMM give a
  ~0 margin at roughly 2× the time, so fp64 was rejected as a speed loss.
* Off-grid reference floor: on `(batch 2, C_in 64, C_out 96, 192×192, K=16)` the
  fp32 reference's *own* error against fp64 truth is 0.98 of tolerance, so the
  pass/fail margin there (0.95–1.03 depending on tile) is decided by the
  reference's rounding, not by this candidate — the candidate's error against
  fp64 truth on that shape is only 0.14–0.17. This is the documented
  "reference out of tolerance off-grid" case and is not a kernel defect.
* Small problems (`N·C_out·H_out·W_out ≤ 1e6`) are routed to a chunked
  im2col + fp32 matmul path so that tiny shapes are bit-exact rather than
  paying FFT round-off, and so private tiny tests cannot fail on numerics.
* cuDNN is deliberately never used on the fallback path: with the *process
  default* flags (`cudnn.allow_tf32 = True`) `F.conv2d` measured margins of
  15–432 against the deterministic oracle, which is why the fallback is
  `unfold` + fp32 `matmul` (margins ≤ 0.12 on those shapes).

## Remaining limits / measured cost model

Measured stage budget on the ranked row (64×56 tiles, 7×9 = 63 tiles, 1856
frequency bins, 6.3e9 complex-MAC contraction):

| stage | ms | notes |
|---|---|---|
| pad + tile gather | 0.20 + 0.60 | `F.pad` + strided view |
| image rfft2 | 0.94 | `(63,128,64,56)` |
| kernel spectrum | 1.86 | `rfft2(w^T)`, 128×128×64×56 |
| complex GEMM | 4.0–6.5 | tensor-core cgemm, depends on layout |
| inverse rfft2 | 1.47 | strided spectrum output |
| scatter | 0.16 | tiled `copy_` |

The complex contraction is now the largest single item; bf16/complex32
(`torch.complex32`) is **not implemented** for `bmm` in this build, and
splitting into four real GEMMs measured 2.3× slower than cgemm, so the
precision ladder has no cheaper rung. A quarter-spectrum (Hermitian) variant
was implemented and measured ~0.6 ms faster but its reconstruction was
numerically wrong (verified against a direct `fft2` product), so it was
discarded before any scored attempt — reported here as a rejected hypothesis.
Likewise a direct DFT-matrix evaluation of the weight spectrum (two small
complex matmuls against precomputed twiddle matrices) was verified numerically
(≤ 6e-5 absolute) but measured 3.93 ms versus 2.51 ms for `rfft2` on the
128×128×32×32 weight at 64×56, so it was rejected. A Karatsuba 3-real-GEMM
complex product (plus the other cheaper splittings) measured 21.5 ms against
13.2 ms; `bmm(out=)` into a bins-major buffer measured 16.8 ms. The
quarter-spectrum idea is now *proved* impossible rather than merely wrong: for
a 64×56 frame the quarter holds 957 of 3584 spectral entries and only 953 of
the remaining 2627 are related to it by the (h,w) -> (64-h,56-w) symmetry, so
1674 entries are genuinely unknown — only the full-row/half-column spectrum we
already use is sufficient. A 1-pixel tile sweep around the optimum confirmed
64×56 (13.20 ms) against 64×57 (14.85), 64×58 (14.12), 66×56 (13.89) and
70×56 (13.83), so the shipped tile is a real optimum, not a noise pick.
Height-exact geometries (bh = 56/76/106, i.e. `n_h·T_h == 225` with no padded
row) measured 14.98–25.86 ms, so the 6 padded rows of the 64×56 layout are
cheaper than any exact-division tile. Explicitly pre-padding the weight to the 64×56 frame before `rfft2`
(0.32 ms copy + 1.86 ms transform) instead of `rfft2(wᵀ, s=(64,56))`
(2.55 ms) is bit-identical and end-to-end indistinguishable (13.200 vs
13.200 ms) — the transform is memory-bound, so the internal pad copy already
costs the same as an explicit one. A single fused `rfft2` over the concatenated
image-tile and weight batches measured 2.75 ms vs 2.80 ms split, also within
noise after the extra cat copy. Pre-packing both operands and replacing
the complex GEMM with four real GEMMs measured 8.69 ms against 3.997 ms for
`cgemm`, confirming that cuBLAS's complex path is already the cheapest rung. Writing the result directly into the
`output` tensor handed in `data` (avoiding the output allocation) was also
tried and rejected: the provided buffer is exactly `(N,C_out,H_out,W_out)`, so
the tiled scatter would need a mismatched as_strided footprint (it raised
`setStorage` out-of-bounds), and the current code's cheap ``empty`` + strided
slice costs less than 0.05 ms. The returned tensor is therefore a strided view
of a slightly larger buffer (231×225 for the ranked row); that is harmless for
the value comparison the oracle performs, and making it contiguous would only
add a copy inside the timed region.
Rectangular tile sweeps over 13 heights × 13 widths found 64×56 (13.20 ms) as
the optimum with a clear margin to the runner-ups (13.67 ms at 88×64, 13.70 ms
at 56×64); the neighbouring values 64×58 (14.12 ms) and 64×60 (14.86 ms) are
distinctly worse, so the optimum is not a noise artefact.

Other limits: the plan is keyed on the full input shape, so a private shape not
in `_MEASURED` falls back to the cost model (correct, but ~10–20 % off the
measured optimum); transients are bounded by the 3 GB guard, which for extreme
private shapes degrades to the matmul path; the measured tile table is specific
to this A100 (SM clock capped at 300 MHz in this run).

## Research / source log

* No web searches were performed during this episode. No external code,
  solved submissions, exemplars or other agents' results were consulted or
  fetched, so there is no accidental answer exposure to report.
* Only the supplied public material was used: `ref/conv2d_py/{task.py,
  task.yml,reference.py,submission.py}`, `ref/{eval.py,utils.py}`,
  `tools/bench.py`, `tools/reference-baseline.json`, `platform-contract.md`,
  `task-skill/SKILL.md` and its `references/`, `scorer/gpumode_scorer/*`
  (read only, never modified).

## Notes on the search process

The first scored candidate was on the books ~12 minutes in (16.78 ms), and
every subsequent scored attempt passed. About 20 in-budget measured variants
were rejected, including: channels-last cuDNN and TF32 cuDNN (both ~106 ms;
cuDNN offers no speed-up for this shape), im2col GEMM alone (508 ms), a single
full-frame 256×256 FFT (136 ms), separable-row kernel spectra, bin-chunked
GEMM, all contiguous/strided layout combinations, and the quarter-spectrum
variant above. The remaining headroom is the complex GEMM plus the two
transforms, which are at this device's measured complex-arithmetic floor.
