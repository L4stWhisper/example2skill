---
name: gpu-kernel-opt
description: Optimize GPU operator kernels for snapshot-style leaderboards (GPU MODE and similar) across operators and GPU models — functional parity with a fixed reference, then minimize leaderboard latency of the ranked benchmark row. Use when a task provides a fixed evaluator/scorer, a starter `custom_kernel` entry point, public tests plus a ranked benchmark row, and a GPU host with a wall-time budget.
---

# GPU kernel optimization (snapshot leaderboards)

Goal: a `submission.py` that (1) passes the snapshot's full pipeline — test
stage, benchmark stage, leaderboard stage — and (2) minimizes the ranked-row
latency measured by the official scorer on the current GPU. Correctness is a
gate, not a trade-off: a candidate that fails any stage scores nothing.

This skill carries decision rules, not answers. Nothing here says which
algorithm family wins on any operator — every family claim is gated on
measurements you take on the ranked shape on the current GPU. The rules below
exist because each one encodes a failure mode that measurably cost score or
time in real executions.

## 0. What is fixed platform fact (do not re-derive or re-investigate)

The task contract, evaluator, reference oracle, starter, test tables and
static submission rules are user-given. Read them once, extract the facts
below, and spend your budget on the kernel, not on re-probing the platform:

- Entry point signature and the input tuple layout (which elements are
  inputs, which is a preallocated output — and whether the checker verifies
  the returned value, the written buffer, or both; check the oracle's call
  chain, e.g. `eval.py` → `check_implementation(data, returned)`).
- Reference semantics and numeric tolerance (`rtol`/`atol`) — this bounds how
  much freedom you have in intermediate math.
- The ranked row: usually the LAST row of the `benchmarks:` table. Verify how
  the local scorer selects it; never hand-write a different spec and treat it
  as the same scoring condition.
- Stage order and stop conditions (typically: all tests → benchmark on ranked
  row → leaderboard on ranked row with rechecked correctness; first failure
  aborts).
- Static precheck rules — common blockers: file name/extension, size limit,
  UTF-8, and case-insensitive banned substrings (the GPU MODE snapshot bans
  the substring `stream` anywhere in the file, comments included; run
  `grep -ci stream submission.py` and require 0).
- Legality: no caching of input-specific answers, no moving work out of the
  timed call, no extra execution queues to evade timing, no touching
  evaluator-visible backend flags. Legitimate ahead-of-time compilation and
  reusable scratch buffers ARE allowed.

**Re-read constants from the current snapshot, always.** Any concrete
evaluator number — seed offset, stage/compile time caps, repeat/stop rules,
oracle call-chain names, smallest public shape — varies between snapshots
and is memorized-from-one-snapshot in any skill, including this one. Before
using such a constant, confirm it against the shipped contract, `task.yml`
and scorer source in front of you; replace it with the read value when they
differ. The platform contract is public infrastructure; the skill's defaults
are only defaults.

## 1. First 30 minutes: baseline and bottleneck model

1. Measure the starter with the official tool on this GPU
   (`tools/bench.py --episode . --submission <starter> --repeat 3 --output
   results/baseline.json`). Record device name, torch/CUDA/Triton versions
   from the report. This number is your denominator for every later claim.
2. Read the reference implementation and write down the exact math (e.g. for
   conv: cross-correlation, stride 1, no padding) and the ranked shape's
   dimensions.
3. Build a one-screen cost model of the ranked shape: arithmetic intensity
   (FLOPs / bytes moved), expected memory-bound vs compute-bound regime, and
   the theoretical time at this GPU's bandwidth/TFLOPs. Keep it rough — it
   exists to rank candidate algorithms, not to predict the leaderboard.
4. Run the evaluator once in profile mode if available (or wrap the call in
   `torch.profiler` yourself) to see where the starter's time actually goes.
5. **Check the starter's numerics before trusting its baseline.** A starter
   may fail the test stage outright (e.g. library TF32 defaults exceeding a
   1e-3 tolerance under a TF32-off reference). If the starter fails
   correctness, fix it first (in your copy, e.g. by setting the reference
   context's precision inside the call) — you need a measured, correct
   baseline as denominator and fallback path, and the failure tells you the
   tolerance is tight enough to constrain your own precision choices.

## 2. Choosing an algorithm family (rank by measured regime, not habit)

Cost accounting per candidate: arithmetic done, memory traffic (including
intermediates and transposes/padding), launch count, and extra workspace.
For each operator class the dominating question differs:

- **Reductions/elementwise (vectoradd, sum, histogram-like)**: bandwidth-bound.
  Prefer fewest passes over data, coalesced access, vectorized loads
  (128-bit), good occupancy; for histograms, atomic strategy vs
  per-block privatized bins.
- **Matmul-like (matmul, conv-as-GEMM)**: compute-bound at large sizes.
  Prefer tiled GEMM paths — library calls (`torch.matmul` → cuBLAS, cuDNN for
  conv) are strong baselines; custom Triton/CUDA tiling wins only when you can
  beat the library's chosen kernel for the specific shape, e.g. by fusing
  padding/unrolling or avoiding layout conversions.
- **Convolution / stencil**: which of the four families wins — direct spatial,
  im2col+GEMM, transform-domain, Winograd — depends on the ratio between
  reduction size, spatial size and channel counts. Read
  [references/algorithm-search.md](references/algorithm-search.md) before
  committing; it gives the per-family cost terms, a worked FLOP-counting
  example, and the decomposition-enumeration discipline that family choice
  must go through.
- **Sorting/prefix-sum**: memory latency and bank conflicts dominate;
  consider algorithmic alternatives (radix vs comparison; scan strategies)
  and fuse passes.

Rules of thumb with guards:

- **Compute a per-family lower-bound estimate before eliminating a family.**
  For each enumerated candidate family, convert its dominant arithmetic and
  traffic terms to milliseconds at this device's rates. Record the numbers.
  This is cheap (minutes) and it is the input to the next two rules.
- **Never eliminate a family on the paper model alone.** Cost models omit
  terms and misprice rates; the model ranks where to spend effort, it does
  not close doors. A family stays alive for measurement if (a) its estimated
  time is within ~an order of magnitude of your best-so-far, or (b) the
  estimate is uncertain by that much because a key parameter is free rather
  than fixed — blocking factor, transform length, or precision choice can
  move the estimate across the line, and the model has not priced them.
- **Workspace is a parameter, not a verdict.** A decomposition that appears
  to need more memory than you have at its naive blocking usually has a
  smaller blocking with the same asymptotics — an estimate computed at one
  blocking is not a rejection of the family. Reject on measured
  out-of-memory, or on a workspace whose minimum viable blocking still
  exceeds the budget after enumeration, not on a paper number. When unsure,
  compute the memory at the smallest sensible blocking before dropping the
  family.
- If a candidate's asymptotic win is smaller than 2× on the dominant cost
  term of the ranked shape, prefer optimizing constant factors of the simpler
  candidate first (fewer launches, better layout, less workspace).
- Beware conversion overhead: an algorithm that needs permutes/contiguous
  copies of the big tensor pays full memory bandwidth per copy. Count those
  bytes in the model.
- If the oracle tolerance is loose relative to the reference's precision
  (e.g. 1e-3 rtol/atol for fp32), intermediates may use cheaper arithmetic —
  but that permission is conditional, not automatic: follow the policy in
  [references/numerics.md](references/numerics.md) (default to working-type
  arithmetic; widen only the specific accumulator a measured error budget
  demands). The reference's deterministic/TF32-off context describes how the
  *oracle* computes expectations; it does not constrain your internals.
- Precision shortcuts must keep the FINAL output within tolerance on the
  largest public shape, verified element-wise over several seeds — see
  references/numerics.md for the error-measurement recipe.

## 3. Implementation strategy

- **PyTorch-composed first**: a correct candidate assembled from well-chosen
  library ops often beats a mediocre custom kernel and always gives a
  correctness anchor. Then replace the dominant-cost step with a custom
  Triton/CUDA kernel if the profile says so.
- **Race at least two families through the screen, measured, before
  deepening.** Do not perfect the first family that comes to mind: implement
  the cheapest correct prototype of each surviving family (from the cost
  model plus §2's elimination rules), get them passing correctness, and
  compare measured latencies. "Surviving" is decided by §2's elimination
  rules — which require lower-bound estimates, not plausibility. When the
  model says a family's dominant term is orders of magnitude off your best,
  write the number down and drop it with a clear conscience; when the model
  is uncertain within an order of magnitude because a free parameter moves
  the estimate, the family must be measured before it is dropped. Divergent
  families are cheap to try at prototype fidelity and each costs roughly one
  idea + one benchmark run.
- **Custom kernels**: query the device architecture at import time (never
  hardcode `TORCH_CUDA_ARCH_LIST`); keep block/tile parameters as tunable
  constants you sweep, not fixed beliefs; autotune sparingly (compilation
  time counts against your wall clock and the evaluator's stage timeouts).
- **Compile-ahead**: warm up JIT/Triton compilation at import time (the
  compile pass is part of the snapshot's flow), so the timed call pays no
  compilation. Keep a recompile guard so a shape change doesn't silently fall
  back. Note that the first timed stage also has its own warmup call, so what
  you are avoiding is per-call recompiles and uncached plans, not the very
  first invocation.
- **Steady-state calls are what you are optimizing**: the timed call receives
  already-generated inputs on a warm GPU and must complete all work for THIS
  input inside the call. Structure the code so that per-call work is minimal
  once any legal import-time/warmup-time work has been done; measure the
  steady-state call (e.g. time the 5th call, not the 1st) when profiling.
- **Fallback safety net**: if you keep a fast path with preconditions (dtype,
  shape, contiguity), route everything else to a simple correct path
  (e.g. the reference formula) — and make sure the fast path is actually
  taken for the ranked shape; log-free verification: run the pipeline and
  compare timings (a silent fallback shows up as starter-level latency).
- **Per-batch-item loops**: batching operations the library can execute as
  one call is usually a win; but per-item Python loops also serialize
  launches — check whether one batched call exists before writing a loop.
- **Group theory before padding**: when a decomposition implies a padded or
  transformed size, prefer sizes that keep library kernels on their fast
  paths (e.g. highly composite FFT lengths) over naive next-power-of-two,
  then measure — the cost difference is a constant factor that can dominate.

## 4. Measurement discipline

- Final evidence for any kept candidate is ONLY the official scorer run
  (`tools/bench.py`, full pipeline, `status: passed`, fresh `--output` path).
  Quick A/B with hand-rolled timing loops is for screening only.
- The leaderboard stage regenerates inputs with shifted seeds and rechecks
  correctness each repeat — a candidate that overfits one input will fail
  here, and a candidate that reads stale state across calls will fail here.
- Interleave comparisons when it matters (run candidates back-to-back on the
  same warm GPU); report median with spread, never the single best run. The
  scorer already reports mean/std/err per row — keep the raw JSON.
- Re-measure the baseline and your candidate in the SAME session before
  claiming a speedup ratio; historical numbers from other GPUs or other
  sessions are not comparable evidence.
- Clock/contention variance: on a shared GPU, repeat measurements until the
  official report's error bars distinguish candidates; if they don't, say
  "within noise" and pick the simpler candidate.
- Profiles are for attribution, scores are for selection: a per-op profile
  explains WHY a candidate wins or where its time goes, but a candidate is
  only kept after an official full-pipeline run. When two candidate families
  differ by less than profiling noise, race them through the scorer instead
  of arguing from the profile table.
- Use `torch.profiler` (CPU + CUDA activities) on the ranked shape to
  attribute time to ops before optimizing anything; re-profile after each
  structural change to confirm the attribution moved as predicted.
  [references/profiling.md](references/profiling.md) has the recipes for
  both library-composed and custom-kernel candidates.

## 5. Failure diagnosis map

| Symptom | Likely cause | First checks |
|---|---|---|
| Precheck rejects file | banned substring / size / name | `grep -ci stream submission.py`, file size, encoding |
| Test stage fails on one row | shape/dtype edge (batch=1, smallest size) | re-run that spec alone; compare against reference formula element-wise, print max abs err and its location |
| Test passes, benchmark fails | correctness only checked per-seed; or workspace aliasing bug | reproduce with several fresh seeds locally; check buffer reuse across calls |
| Leaderboard fails, benchmark passed | seed-shifted inputs, recheck-after-timing, or cross-call state | ensure no state that depends on input values survives between calls; re-run with different seeds |
| Timeout in a stage | import-time compilation too slow, or kernel slower than starter | precompile at import; profile; check the snapshot's compile / stage budgets in its task.yml |
| Correct but slower than starter | extra copies/permutes, low occupancy, Python-level loop overhead, or intermediate math wider than needed | profile per-op; count memory passes; batch calls; re-check every dtype/precision in the hot path against references/numerics.md |
| Correct, fast in screening, slow on leaderboard | untimed-warmup luck (cold plan/kernel caches inside the timed call), or L2-cold behavior the hand loop didn't model | compare 1st vs 5th call latency; check the scorer's L2 clearing; confirm import-time warmup actually covers the kernels used per call |
| Works locally, skeptical of platform | private checks differ from public | keep margins: tolerance headroom, no reliance on public seeds, handle all documented legal inputs |
| Best verified candidate is far from the platform's best | a family was eliminated without measurement | re-open the algorithm-search enumeration; check which families were dropped on paper estimates and whether a free parameter (blocking, precision, layout) moves them back into range |

## 6. Budgeting within the 24h wall clock

- Reserve the last ~1 hour for: one final full-pipeline verification of the
  chosen candidate, evidence collection (bench JSONs), and writing the
  report. Never spend the reserve on exploration.
- Checkpoint every verified improvement: keep a copy of each passing
  `submission.py` (e.g. `results/cand-###.py` next to its bench JSON) so a
  late regression never costs you your best verified kernel.
- Stop exploring when (a) you're within noise of your target, (b) remaining
  ideas have smaller expected gain than measurement noise, or (c) the reserve
  is reached. Deliver the best verified candidate and say what remains
  untried.
- Track wall-clock from task start including compilation, web research and
  agent overhead — the budget covers everything, and stage timeouts are
  separate per-stage caps (read their values from this snapshot's task.yml).

## 7. Reporting

State: device + software versions, baseline vs candidate official-scorer
medians with spread, the approach and the cost argument for why it wins on
this shape, what was rejected and why (one line each), and known risks
(tolerance headroom, shapes not exercised locally, private-check exposure).
Never report a number you did not measure in this environment; label every
unmeasured claim as such.

## References

Read on demand, not all at once:

- [references/numerics.md](references/numerics.md) — mixed-precision policy:
  how to pick intermediate dtypes under an output tolerance, the error
  measurement recipe, and accumulation-order tricks. Read before choosing
  any non-fp32 working type (fp64, complex, TF32, reduced-precision modes).
- [references/algorithm-search.md](references/algorithm-search.md) —
  operator-agnostic candidate enumeration: decomposition axes, per-family
  cost terms for conv/stencil-like operators, FLOP counting on device rates,
  and the two-prototype racing discipline. Read when the operator admits
  more than one decomposition (which axes to transform, tile, or fold into
  GEMM).
- [references/profiling.md](references/profiling.md) — how to attribute time
  (torch.profiler, per-op tables, custom-kernel timing), and what each
  attribution decision is for.
- [references/evaluation.md](references/evaluation.md) — the evaluation
  protocol: pipeline stages, what each stage catches, comparison protocol,
  and the local tool's limits.
- [references/precheck.md](references/precheck.md) — the pre-submission
  checklist; run it on the exact file you intend to submit.
