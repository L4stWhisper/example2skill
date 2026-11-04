# Candidate playbook: bottleneck analysis and candidate selection

This is decision guidance for choosing the next candidate. It encodes general,
domain-public GPU optimization knowledge (labeled as external priors, not
measurements from this task), plus the task-specific constraints read from the
public contract.

## 1. Build the cost model before writing code

For each benchmark spec (from `task.yml`), compute:

- **FLOPs**: e.g. for Conv2D with batch B, channels C, input H×W, kernel K×K:
  `2 * B * C_out * C_in * K^2 * (H-K+1) * (W-K+1)`. With C_out = C_in = C this
  grows as O(B·C²·K²·S²) — note the ranked specs push K up to 32 and C to 128,
  which is compute-heavy, not memory-bound.
- **Bytes**: read input + kernel, write output. Arithmetic intensity =
  FLOPs/bytes; compare against the GPU's nominal FLOP/byte ratio to classify
  compute-bound vs memory-bound.
- **Compare with L_ref**: implied utilization. If the reference achieves a small
  fraction of peak, the headroom is in algorithm/backend selection, not tuning
  tile sizes.

Rank the benchmark rows by where the reference is furthest from the roofline;
the ranked row (last `benchmarks` entry) is the one scored, so weight your
effort toward it, but correctness tests cover other shapes (all must still pass).

The cost model decides the candidate family; the clock decides how many
candidates you can afford from each family (see the time-budgeted session plan
in SKILL.md).

## 2. Candidate ladder (ordered by expected value per minute)

1. **Library/backend route**: the starter's call is rarely the only correct one.
   Try the equivalent mature implementations (different call forms, folded GEMM
   / unfold+mm formulations, `channels_last` memory format when it helps conv).
   Cost: minutes. Correctness: usually safe. Good candidate #1.
2. **Algorithmic reformulation with a complexity break** — for large-K conv the
   standard one is **FFT / frequency-domain convolution**: transform input and
   (flipped) kernel with rfft2 at a fast size ≥ H+K-1, multiply per-frequency
   (the channel contraction is a batched GEMM/einsum over frequency bins),
   irfft2, and slice the valid region. Complexity drops from O(K²) multiply-adds
   per output to O(log S) — on K=32-class specs this is a large factor. Watch
   out for: use `torch.flip` on the kernel (convolution vs correlation), pick
   cuFFT-friendly transform sizes (products of small primes), keep fp32
   (error ~1e-4 typical, inside rtol/atol 1e-3), and the per-frequency channel
   contraction dominates runtime — batch it as one big GEMM, not a Python loop
   over channels. Other reformulations: im2col+GEMM, Winograd for small odd K
   (speculative here — the specs use even K).
3. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs an fp32 reference.
   TF32 or bf16-accumulate approaches can be legitimate IF the pipeline passes
   on all public tests — but error is shape-dependent, so re-verify each shape.
   Do not claim a speedup from a path that silently falls back to fp32.
4. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
5. **Micro-optimization of the current best**: tile sizes, vectorized loads,
   shared-memory staging, occupancy (blocks per SM), avoiding bank conflicts,
   batching Python-level loops into tensor ops (a Python loop over tiles or
   channels inside the measured call is a red flag — vectorize it).

Within one family, order by size of expected gain from the cost model, not by
ease of incremental tweaking.

## 3. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes); the first scored keeper before ~20 min is worth more than
  a perfect one at 40 min. Later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.
- **Idle time scores zero.** Every minute with no candidate being coded,
  compiled or officially scored is objective loss. If you are between ideas,
  submit the current best again? No — instead micro-optimize it or pick a
  playbook entry at random and falsify it. Never re-submit identical code to
  fish for timing noise.

## 4. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on some shapes | indexing/layout bug, precision (flip missing in FFT conv, wrong valid-region offset) | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region, Python loop in measured region | assert fast path executed; pre-warm compile; vectorize loops |
| Leaderboard slower than quick A/B | L2-cold timing, seeded fresh inputs (scorer clears L2 and regenerates inputs) | trust the official scorer only |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

A failed official attempt costs only ~20–60 s. Budget for several failures;
do not let fear of a failed attempt stretch the time between submissions.

## 5. Known evaluator facts (from the public snapshot; do not re-derive)

- Pipeline: test (all `tests` rows) → benchmark (`benchmarks` rows) →
  leaderboard (ranked = last `benchmarks` row); first failure stops.
- Timing uses CUDA events, clears L2 before each measurement, regenerates
  seeded inputs, and rechecks correctness in leaderboard mode.
- `tools/bench.py` is the strict wrapper: refuses partial pipelines, NaN
  scores, changed submissions mid-run, and existing output paths.
- Ranked spec for the training operator (conv2d_v2):
  `size=256, kernelsize=32, channels=128, batch=1` — but read the shipped
  `task.yml` yourself; specs are public and may differ per episode.
- Output convention: starter writes into the provided `output` tensor and
  returns it; the checker compares the returned tensor to the reference.
  Safest is to match the starter's convention exactly.
- The reference runs under a deterministic context (TF32 off, deterministic
  algorithms) — the checker's expected values come from that path.
