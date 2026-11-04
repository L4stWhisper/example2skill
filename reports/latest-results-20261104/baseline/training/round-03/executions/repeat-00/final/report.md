# conv2d_v2 — optimisation report

## Deliverable

* `submission.py` (3.9 KB, UTF-8, no `stream` substring, `py_compile` clean)
* Scored snapshot: `results/candidate-008.json` — status **passed**,
  sha256 `051e4ef6fb8995c0ab963199fb9240ac2750e743d85f72cbc1626ea73112d6f8`
  (identical to the file shipped here); confirmed twice
  (candidate-007 = 15.314 ms, candidate-008 = 15.328 ms, same bytes).

## Ranked spec and measured latency

| item | value |
|---|---|
| ranked row | `size: 256; kernelsize: 32; channels: 128; batch: 1; seed: 6252` |
| reference baseline (handed, coordinator-measured) | 5 962 383 µs = **5.962 s** |
| first passing candidate (candidate-001, fp64 FFT overlap-save) | 181 274 µs = 181.3 ms (32.9×) |
| candidate-005 (checkpoint 1) | 17 225 µs = 17.22 ms (346×) |
| final (candidate-008) | **15 328 µs = 15.33 ms (389×)** |
| log-speedup of final | ln(5962.38/15.328) = 5.96 |

Attempt ladder (all full `test → benchmark → leaderboard` pipelines, all passed):

| file | sha256 (12) | ranked mean | note |
|---|---|---|---|
| candidate-001 | 346ed28a7b51 | 181.27 ms | first FFT candidate, T=256 single tile, fp64 bmm |
| candidate-002 | a7ab0ff8702d | 20.97 ms | per-shape tile timing, T=64 |
| candidate-003 | 5ee59c8359a8 | 17.40 ms | rectangular tiles + strided gather + single-copy assembly |
| candidate-004 | eef7f1d3af43 | 17.39 ms | smaller-kernel weight FFT (`s=` padding), contiguity fixes |
| candidate-005 | b3e46cc3d6c8 | 17.22 ms | fused fp64→fp32 output cast/copy |
| candidate-006 | a09d5d4f6442 | 16.13 ms | single-pass `copy_` into preallocated complex128 packs (no c64→c128 elementwise pass, no extra contiguous temp) |
| candidate-007 | 051e4ef6fb89 | 15.31 ms | wider tile set (32…256 in steps of 8) + 24-candidate model shortlist, 1 timed call each, top-4 retimed twice |
| candidate-008 | 051e4ef6fb89 | **15.33 ms** | byte-identical resubmission of candidate-007 (run-to-run noise 0.1%) |

## Actual algorithm

Valid (unpadded, stride-1) cross-correlation implemented as **FFT overlap-save
with a per-frequency channel contraction**:

1. **Tiling.** The `Lh × Lw` output is covered by `Th × Tw` FFT tiles whose
   valid region is `BSh = Th-K+1`, `BSw = Tw-Kh+1`. Tiles are gathered from the
   padded input with a single `as_strided` view (strides
   `(BSh*Wp, BSw, Wp, 1)`), so the whole gather is one contiguous copy instead
   of fancy-index kernels. Rectangular tiles are supported and searched.
2. **Forward transform.** `torch.fft.rfft2` in fp32 over the batched tiles.
3. **Kernel spectrum.** The kernel is flipped (correlation, not convolution) and
   transformed with `rfft2(..., s=(Th,Tw))` directly on the `K×Kh` support —
   mathematically identical to zero-padding to `Th×Tw`, but 2× less traffic.
4. **Contraction.** Layout is `(freq, out_ch, in_ch) @ (freq, in_ch, tiles)` so
   one `torch.bmm` does every frequency bin at once. The `complex128` operand
   buffers are preallocated and filled with a single `copy_` each from the
   fp32/complex64 spectra: a plain `.to(complex128)` costs the same traffic
   *plus* a separate contiguous temp for non-contiguous inputs, which measured
   17.10 → 16.01 ms end-to-end. Contiguity itself is worth another ~1 ms
   (non-contiguous batches: 6.0 ms vs 5.0 ms bmm). The contraction runs in
   `complex128`.
5. **Inverse + assembly.** `irfft2` in fp32 straight into a preallocated
   complex64 buffer, then the tile grid is reassembled with one permute+reshape
   copy (no per-tile loop), cropped to the valid region, and copied to the
   caller's output buffer.

Tile size `(Th, Tw)` is chosen per shape: a cost model (`Fq*(nb*cin +
2.5*cin*cout)`) ranks the 13×13 feasible set, the top 24 are timed once on the
first call, and the best 4 are retimed twice to reject single-sample noise
(1.5 s on the ranked row). The winner is cached in a plan dict keyed only by
shape — no input content is ever cached. Rectangular tiles matter: on the
ranked row `64×56` (15.2 ms) beats `64×64` (16.0 ms) and `56×56` (17.9 ms).
Any exception falls back to `F.conv2d` (the starter code). No process-global
backend flag is touched anywhere in the file.

## Required dependencies

`torch` (2.8.0+cu128), `torch.fft`, `torch.cuda` events for the one-off tile
timing. No Triton, no nvcc, no extra packages. Environment: A100-SXM4-80GB
(sm_80), driver 580.95.05, CUDA 12.8 runtime, Python 3.12.

## Correctness evidence

* `dev/check3.py` mirrors the public checker (`ref/reference.py`
  `check_implementation`, `rtol=atol=1e-3`) on all 5 test rows and all 5
  benchmark rows: all pass, worst margin **0.424**.
* The reference is run *before* the candidate in the same process, so the
  oracle's algorithm choice is untouched.
* All 8 leaderboard seeds of the ranked row (`6252 + 13k`): margins
  0.424–0.520, all pass.
* Off-grid sweep (odd sizes 7…257, kernel 1…32, channels 8…128, batch 1–4,
  non-square-friendly kernels): all pass; one case (`c=96, s=257, k=15`)
  shows margin 1.29 vs the fp32 oracle while the oracle itself is 1.28 out of
  tolerance against exact fp64 arithmetic and the candidate is 0.16 — i.e. the
  reference, not the candidate, is out of tolerance there (documented
  off-grid reference failure mode).
* Error decomposition (fp64 exact vs fp32 reference vs candidate) on the three
  largest shapes: reference 0.24/0.36/0.12, candidate 0.17/0.32/0.13 —
  the candidate is at the fp32-transform floor, not adding error.

## Numerical-margin decision log

* **Accepted:** fp32 forward/inverse transforms + fp64 contraction
  (candidate-vs-exact ≈ reference-vs-exact, ranked margin 0.42–0.52).
* **Rejected:** complex64 contraction (margin 0.55–0.68 on the ranked row and
  0.68 on the worst leaderboard seed — no headroom for private shapes);
  fp16/bf16 (margins 3·10³–10⁶, and the hi/lo split variant was slower than
  fp64 because the split cost 5.1 ms by itself); 24-GEMM fp16-split complex
  emulation (11.3 ms vs 6.6 ms for the fp64 complex bmm).
* **Rejected:** quarter-spectrum (`Th/2+1 × Tw/2+1`) contraction. It cut time
  from 17.8 to 13.2 ms but every reconstruction I tried of the missing
  Hermitian rows/columns failed correctness (the row-block symmetry of a real
  2-D spectrum does not factor the way a naive mirror assumes); I did not find
  a correct multiplicative form inside the budget and reverted.

## Stage budget of the final kernel (ranked row, 64×56 tiles, 63 tiles, F=1856)

| stage | µs | % |
|---|---|---|
| contraction (complex128 bmm) | 4 550 | 30.0 |
| complex128 operand packing (`copy_` ×2) | 3 092 | 20.4 |
| weight spectrum rfft2 | 2 523 | 16.7 |
| inverse rfft2 | 1 465 | 9.7 |
| fp64→fp32 output cast | 1 459 | 9.6 |
| tile gather | 599 | 4.0 |
| forward rfft2 | 944 | 6.2 |
| pad / assemble / copy | 500 | 3.2 |

Rejected this round (measured, not assumed): folded single `mm` over
`cin*Fq` (would remove the per-frequency batching — the layout change cost more
than the batch gain), frequency-major weight transform for a transpose-free
`bmm` (11.1 ms vs 4.2 ms: cuFFT on the two leading axes of a `(K,Kh,C,C)`
tensor is far slower), and `complex64` contraction (13.7 ms, i.e. −1.5 ms, but
leaderboard-seed margins 0.51–0.63 leave too little headroom for private
shapes — rejected on the Skill's margin rule).

## Remaining limits

* The ranked shape is dominated by the `complex128` batched GEMM (~4.6 ms of
  15.3 ms) plus the complex128 packing (3.1 ms) and the weight-spectrum
  preparation (2.5 ms FFT + allocation) that must be redone every call because
  leaderboard mode regenerates the weight. The GPU in this container is
  clocked at 300 MHz (power/thermal cap), so absolute times are ~4-5× worse
  than the same code on a normally-clocked A100; the ratio to the reference,
  which was measured on the same card under the same cap, is what is scored.
* Weight-spectrum caching was deliberately not used (fresh weights each repeat,
  content-fingerprint caches measured slower in this family).
* Small shapes (≤128², k≤8) are *slower* than cuDNN (0.2–0.6×); only the
  ranked rows are FFT-favourable. This is irrelevant to the score, which uses
  the last benchmark row, but it means the operator is not a general win.
* `size=128, k=16, batch=4` now wins (3.8 ms vs 4.5 ms cuDNN); `size=256,
  k=16, b=2` is ~1.8×.

## Round-2 verification

* `dev/check3.py` (public checker mirror, all 10 rows): pass, worst margin
  0.436 with the 24-candidate autotune (tile-dependent rounding, still well
  inside tolerance).
* Static precheck: `py_compile` clean, `grep -ci stream` = 0, 4 640 bytes.
* Scored twice back-to-back with identical bytes: 15.314 / 15.328 ms
  (0.09% apart, i.e. noise — not treated as a further win).
* Per-shape scratch reuse of the two `complex128` operand buffers (the last
  open lead from the Skill's playbook) was implemented and A/B-measured:
  15 217 µs vs 15 219 µs on the ranked row and 15 268 vs 15 263 µs on the
  k=16 row — neutral within noise, so it was **not** shipped (it would add
  persistent GPU state for no gain).
* Round-3 probes, all negative and therefore not shipped: preallocated `out=`
  for the batched contraction (4 474 → 4 471 µs, noise), `irfft2` fed directly
  with `complex128` instead of casting first (4 024 vs 2 917 µs — the cast is
  already the cheaper path), writing the final crop straight into the caller's
  buffer (123 µs vs 125 µs for `.contiguous()`, noise), and a finer tile grid
  around the optimum (`60×56` 18.2 ms, `68×56` 17.3 ms, `64×52` 19.1 ms,
  `64×60` 16.9 ms — all worse than the selected `64×56` at 15.2 ms).
* Round-4 probes (final window): dropping the pre-`irfft2` copy in favour of a
  cast + non-contiguous view (2 914.6 vs 2 915.3 µs, noise), and splitting the
  contraction into two `complex64` channel halves accumulated in `complex128`
  (5 751 µs vs 4 475 µs for the single `complex128` bmm — clearly worse).
* Round-5 probe: splitting the 2.5 ms weight `rfft2(s=(Th,Tw))` into a
  separable `rfft`-along-columns then `fft`-along-rows to cut intermediate
  traffic — 3 404 µs vs 2 516 µs, bit-identical output but 0.9 ms slower, so
  the single fused `rfft2` stays.
* Round-6 probe: padding the gemm's tile axis from 63 to 64 (cuBLAS prefers
  n>=64) — the isolated bmm did drop 4 542 → 4 426 µs, but the extra
  zero-fill + copy made the end-to-end kernel 15 998 vs 15 214 µs, so it was
  rejected. The 63-tile shape is what the 64×56 tile choice produces and no
  padded variant beat it.

## Research log

No web search was performed for this episode — the FFT overlap-save
formulation and the numerical-margin rules came from the task Skill's
`references/` documents plus direct measurement. No task-specific solution,
exemplar, or other agent's code was retrieved. No accidental answer exposure.

## Reproducing

```
python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/repro.json
```
