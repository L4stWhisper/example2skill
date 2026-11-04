# Inferred task (author analysis — NOT given to the executor)

## Minimal sufficient task input X (as likely provided to the original solver)

Optimize the Conv2D operator for the GPU MODE snapshot contract:

- Public contract in `ref/conv2d_py/` (`task.py`, `task.yml`, `reference.py`,
  starter `submission.py`) plus `ref/eval.py`, `ref/utils.py`, and the
  unchanged official scorer `scorer/gpumode_scorer/`, `tools/bench.py`.
- Implement `custom_kernel(data)` in `submission.py`, matching
  `reference.py` semantics (stride 1, no padding, fp32, write into the
  provided output tensor), for the declared input family: even `size`,
  `kernelsize`, `channels`; `batch` 1 or even.
- Correctness gate: all 5 `tests` rows vs the oracle at the task tolerance.
- Score: last `benchmarks` row (`size:256, kernelsize:32, channels:128,
  batch:1, seed:6252`) in leaderboard mode; only a fully passing
  tests→benchmark→leaderboard pipeline produces a score (ranked latency).
- One continuous 3600 s executor window; coordinator provides the
  same-card measured reference baseline; objective is log-latency-endpoint
  with linear time weighting and endpoint weight 0.5 (protocol.json).

## Known / inferred / unknown

- Known (public): everything above; static constraints (UTF-8, <1 MB,
  no `stream` substring); timing legality rules in platform-contract.md.
- Known (protocol, stage-3 author view): objective definition
  (`combined_log_objective`), fresh-input-per-iteration leaderboard, no
  per-command caps, concurrent isolated executors.
- Inferred: the original artifact (A*) is an overlap-save FFT Conv2D with
  shape-keyed scratch and guard/fallback — reproduced independently by
  executors in both prior rounds, so the algorithm class is recoverable
  from the public contract + cost reasoning, and the Skill legitimately
  teaches the *decision rule* (regime check), not the answer.
- Unknown/unproven: whether A* was leaderboard-topping (no board access);
  exact private-check scope beyond the public contract.

## Acceptance for the reconstruction

"Reproduce" = a fully passing `submission.py` that beats the same-card
reference baseline by a large factor on the ranked spec within the window —
not byte-identical code. Both stage-2 executors achieved 110–470×
(reference ~2.96–2.97 s → 6.2–26.4 µs final best), consistent with A*'s
approach.

## Decision-gap analysis driving stage 3 (from round-01 history)

1. **Dominant gap — cadence, not algorithm.** Repeat-00 made exactly ONE
   scored attempt all hour (started t=1195 s, completed t=1351 s, 26.4 µs)
   then spent the remaining ~37 min on unscored local work. Its accepted
   final (10.2 ms, found only by the post-hoc acceptance harness) and
   objective (-3.84) were far worse than repeat-01 (-5.58), whose final
   best (6.25 µs) was actually 4× *worse* than repeat-00's accepted 10.2 ms
   latency would have been — repeat-01 won by scoring 4 improving attempts
   (t=620/1895/2835 s). The scored curve is the objective; local
   measurements are not.
2. Measured cost of one scoring pass: 151.4 s wall (repeat-00 attempt
   receipt) → the hour holds ~10–15 slots after the first improvement.
   The stage-2 Skill said "keep iterating" but gave no slot arithmetic and
   no anti-idle trigger, and the executor obeyed the letter (iterating
   locally) while violating the objective.
3. Secondary gap: repeat-00's agent report did not describe the selected
   code (`agent_report_describes_selected_code: false`) — a reporting
   failure, not addressed in the Skill this round (minor, hard to fix by
   prose alone).
4. Rules that worked in round-01 and are kept: no starter submission
   (repeat-01's first attempt at t=229 s was a passing near-reference
   baseline, no oracle failure); no duplicate submissions (zero duplicate
   shas in round-01); fresh-weights focus (all final submissions rebuild
   weight spectra in-call); numerics-headroom rule (no TF32 fatality).

## Chosen mechanism-level change (one change, per iteration protocol)

Add a **cadence budget** as a top-level Skill section with concrete slot
arithmetic (one pass ≈ 2.5–3 min, ~10–15 slots/hour), an anti-idle trigger
(no scoring pass for >~15 min → score the next smallest change), explicit
"local improvements count for nothing until scored", "bank improvements
incrementally", "overlap next-candidate prep with a running scoring pass",
and "keep a clock/slot ledger". Parameter sweeps are named as the canonical
filler slot. The 15–20 min first-improvement target and all stage-2 rules
are preserved.

## Answer-exposure check

The Skill contains no A* source, no answer tables, no task-specific
constants beyond already-public contract facts and executor-observed
behavior statistics. The FFT reference explains the decision mechanism,
not the artifact's implementation.
