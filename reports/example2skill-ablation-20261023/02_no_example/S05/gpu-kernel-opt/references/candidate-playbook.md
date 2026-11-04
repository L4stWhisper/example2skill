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
- **Reduction length** R = number of accumulated terms per output element
  (C·K² for Conv2D): this sets the scale of rounding error and decides which
  precisions are admissible (see §3).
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

1. **Library/backend route (candidate #1 — the early keeper):** the starter's
   call is rarely the only correct one. Try the equivalent mature implementations
   (different call forms, folded GEMM / unfold+mm formulations, `channels_last`
   memory format when it helps conv, or a within-tolerance precision knob such
   as TF32). Cost: minutes. Correctness: usually safe. Its job is to be *scored
   early*, not to be fast — pick the one you can write and pass fastest.
2. **Algorithmic reformulation with a complexity break** — for large-K conv the
   standard one is **FFT / frequency-domain convolution**: transform input and
   (flipped) kernel with rfft2 at a fast size ≥ H+K-1, multiply per-frequency
   (the channel contraction is a batched GEMM/einsum over frequency bins),
   irfft2, and slice the valid region. Complexity drops from O(K²) multiply-adds
   per output to O(log S) — on K=32-class specs this is a large factor. Watch
   out for: use `torch.flip` on the kernel (convolution vs correlation), pick
   cuFFT-friendly transform sizes (products of small primes), and the
   per-frequency channel contraction dominates runtime — batch it as one big
   GEMM, not a Python loop over channels. Transform **dtype** is an accuracy
   decision — apply the §3 probe before committing. If full-image buffers don't
   fit at the chosen precision, process the field in overlapping blocks
   (overlap-save): the valid interior of each block is exact, so blocking
   trades memory, not accuracy. Other reformulations: im2col+GEMM, Winograd
   for small odd K (speculative here — the specs use even K).
3. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs an fp32 reference,
   but what that admits is *reduction-length dependent* — apply the §3 probe
   before choosing any fast-math path. Re-verify after every precision-affecting
   change; error varies with shape. Do not claim a speedup from a path that
   silently falls back to fp32.
4. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
5. **Micro-optimization of the current best**: tile/block sizes, vectorized
   loads, shared-memory staging, occupancy (blocks per SM), avoiding bank
   conflicts, batching Python-level loops into tensor ops (a Python loop over
   tiles or channels inside the measured call is a red flag — vectorize it),
   and layout tricks such as permuted *views* instead of copied layouts when a
   contraction's operand order lets you avoid a materialization.

Within one family, order by size of expected gain from the cost model, not by
ease of incremental tweaking.

## 3. Choosing a precision: probe first, no defaults

Tolerance is not a constant resource — the rounding error of a summed
reduction grows roughly with the number of accumulated terms R and with the
magnitude of the operands. There is NO safe default dtype for long reductions;
the decision is a ~1-minute measurement, not a rule:

- Estimate R from the public spec (R = C·K² for Conv2D).
- **Probe at the ranked shape**: build the candidate at the candidate dtype,
  compare against the fp32 reference on a seeded input of the ranked spec, and
  measure max |err| / (atol + rtol·|ref|). Note the reference's own fp32 error
  already consumes part of the budget, so the *ratio* is what matters.
- **Probe cheap dtypes first (fp32), float64 only if the probe fails.** Both
  directions of failure have been measured on this task family at R ≈ 1.3·10^5:
  naive fp32/bf16 direct or im2col+GEMM paths failed tolerance (marginal to
  100x outside), yet a *blocked fp32 FFT* path measured a worst error/tolerance
  ratio of 0.68 with zero violating elements, while float64 transforms were
  1.4–1.7x slower. So neither "fp32 is always safe" nor "long reductions need
  float64" holds; only the probe decides.
- If the fp32 probe fails, try float64 transforms/accumulate (the
  slow-but-correct keeper), then try to relax back toward fp32 via blocking
  (blocked computation does not degrade the valid interior), better transform
  sizes, or fewer transforms — those don't touch accuracy. Precision
  relaxation only with a measured probe at the ranked shape in hand.

## 4. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes); the first scored keeper before ~15 min is worth more than
  a perfect one at 40 min. Later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.
- **Idle time scores zero.** Every minute with no candidate being coded,
  compiled or officially scored is objective loss. If you are between ideas,
  micro-optimize the current best or pick a playbook entry at random and
  falsify it. Never re-submit identical code to fish for timing noise.
- **Checkpoint-submit long builds.** If an ambitious candidate needs more than
  ~10 minutes of development, submit intermediate versions (or best + safe
  tweak) officially while you keep building — a scored 2x checkpoint beats an
  unscored 50x at the deadline. This is the most repeatedly observed failure
  mode: multi-thousand-second gaps with zero official submissions. Even in the
  best-measured sessions, ~15-minute gaps between official attempts were the
  largest remaining time-weighted loss — treat 10 minutes without an official
  submission as a bug in your execution, not a stylistic choice.
- **Local wins are provisional.** Your own A/B timing (even with L2 cleared)
  is a pruning signal, not a result: the official scorer's environment (L2
  clear + seeded fresh inputs + its own warm-up) can rank candidates
  differently (measured: 5.40 ms locally vs 6.73 ms officially for the same
  file). Promote a variant only through an official passing run; if it
  regresses officially, restore the previous best and move on — do not
  re-litigate the local number.
- **Measure in isolation.** Pause your own GPU probes before official runs;
  concurrent GPU work can inflate an official score several-fold (measured:
  20 ms contaminated vs 8.95 ms isolated for the identical file). Re-run
  suspicious scores before believing or reporting them.
- **Endgame (T−300 s to deadline): score what you have, then hold.**
  Locally-verified improvements are worth nothing unscored (measured: a
  bit-identical, 3.8%-faster variant left unsubmitted because the window
  expired before its ~40 s official run could complete). From T−300 s:
  stop new experiments; officially score ready improvements one at a time,
  newest-first; keep the final ~60 s free of any official run (an attempt
  cut off mid-evaluation records as a failure); and confirm `submission.py`
  is byte-identical to your best officially passing candidate.

## 5. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on large shapes only | precision: reduction length exceeded the dtype's error budget (see §3) | probe at the failing shape; if fp32 fails, raise transform/accumulate precision to float64; if fp64 is too slow, block it (memory-for-exactness) |
| Correctness mismatch on some shapes | indexing/layout bug (flip missing in FFT conv, wrong valid-region offset) | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region, Python loop in measured region | assert fast path executed; pre-warm compile; vectorize loops |
| Official score far worse than an earlier informal A/B of the same code | concurrent GPU work (your own probes) contaminating the measurement, or L2-cold/seeded-fresh inputs (scorer clears L2 and regenerates) | pause own probes; re-run official bench in isolation; trust the official scorer only |
| Official run fails near the deadline ("evaluator did not finish") | attempt started too close to the 3600 s wall; evaluation cut off mid-run | restore/confirm the best passing candidate as `submission.py`; do not start official runs inside the final ~60 s |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

A failed official attempt costs only ~20–60 s. Budget for several failures;
do not let fear of a failed attempt stretch the time between submissions.

## 6. Known evaluator facts (from the public snapshot; do not re-derive)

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
