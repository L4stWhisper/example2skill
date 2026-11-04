# 十个 Skill 的作者修改记录

作者解释是待验证假设，不自动视为因果证据。

## with_example / S01

[Skill](../01_with_example/S01/gpu-kernel-opt/SKILL.md) · [完整修改记录](../01_with_example/S01/changes.json)

```json
{
  "schema_version": 1,
  "task_id": "conv2d_v2",
  "stage": 1,
  "mode": "task-skill",
  "skill_generated": {
    "path": "generated/gpu-kernel-opt",
    "files": [
      "generated/gpu-kernel-opt/SKILL.md",
      "generated/gpu-kernel-opt/references/evaluation.md",
      "generated/gpu-kernel-opt/references/conv2d-fft-example.md"
    ]
  },
  "changes": [
    {
      "change": "Initial task Skill created (stage 1 of 5; no prior S in this chain).",
      "evidence": "Exemplar artifact/submission.py (overlap-save FFT Conv2D with guarded fallback) + public contract (platform-contract.md, task.yml, tools/bench.py) + protocol.json (3600s continuous window, log-latency-endpoint objective, budget_only command policy, parallel isolated executors).",
      "expected_behavior": "Executor orients on the contract, lands a correct guarded candidate early (backend flag or algorithm-regime choice per cost model), then iterates measured hypotheses for the full 3600s window instead of stopping early; avoids the 'stream' substring and non-official timing."
    },
    {
      "change": "Encoded protocol corrections explicitly: coordinator-provided same-card reference baseline (do not re-profile reference), no per-command/profiler caps (removed legacy 120s/300s/30s framing), repeat=1 fixed, early handoff continues the same session, concurrent executors isolated.",
      "evidence": "TASK.md lines 15-26; protocol.json fields executor_seconds/require_full_window/executor_command_policy/parallel_repeats; meta-skill/references/anytime.md guidance that old AUC-objective experience must not carry over.",
      "expected_behavior": "No executor time spent re-measuring reference; no self-imposed command timeouts; no early termination."
    },
    {
      "change": "Put algorithm guidance in conditional, evidence-typed form: FFT-vs-direct cost model as a falsifiable hypothesis with fallback guards, instance parameters (transform size) as sweep targets rather than constants; example constants (_BLOCK=64) deliberately not canonized.",
      "evidence": "Evidence cards E1, E3, E6; meta-skill/references/gpu-instantiation.md rule against deriving 'always use algorithm X' from one example.",
      "expected_behavior": "Executor prototypes and measures rather than copying a fixed algorithm/constants; guards keep correctness on non-ranked shapes."
    },
    {
      "change": "Kept the full example answer out of the Skill: no source listing of artifact/submission.py, no answer tables, no task-specific seed/solution data; only the shared mechanism (cross-correlation flip, overlap-save valid tail, rfft layout, precision caveats) is described as domain knowledge.",
      "evidence": "TASK.md constraint 'Do not include the full example answer'; meta-skill SKILL.md sections on minimal rule sets and no answer smuggling.",
      "expected_behavior": "Skill is usable for the operator family without leaking the exemplar solution verbatim."
    },
    {
      "change": "executor-task.md contains only public task requirements (contract, constraints, scoring command, window policy); no algorithm hints, no exemplar references, no author context.",
      "evidence": "episode.json task_input_kind=public_contract_default; meta-skill iteration protocol requirement for a clean X.",
      "expected_behavior": "Future executors receive X + S only, satisfying isolation."
    }
  ],
  "not_changed": [
    "Public evaluator, oracle, task files, bench.py — untouched per contract.",
    "Meta-skill M — this experiment iterates S only (task-skill mode)."
  ],
  "unverified": [
    "No GPU execution performed in the author role (per TASK.md); all performance claims in the Skill are hypotheses conditioned on measurement, not measured results.",
    "No history/ directory was available in this v6 round-00 package; stage-1 Skill is derived from the single exemplar plus contract.",
    "Executor behavioral predictions (full-window search, no early stop) await stage-1 executor runs."
  ]
}
```

## with_example / S02

[Skill](../01_with_example/S02/gpu-kernel-opt/SKILL.md) · [完整修改记录](../01_with_example/S02/changes.json)

```json
{
  "schema_version": 1,
  "task_id": "conv2d_v2",
  "stage": 2,
  "mode": "task-skill",
  "skill_generated": {
    "path": "generated/gpu-kernel-opt",
    "files": [
      "generated/gpu-kernel-opt/SKILL.md",
      "generated/gpu-kernel-opt/references/evaluation.md",
      "generated/gpu-kernel-opt/references/conv2d-fft-example.md"
    ]
  },
  "changes": [
    {
      "change": "Added explicit timeline targets tied to the log-latency-endpoint objective (infra validated ~10 min, first correct improvement by ~15-25% of window), stated up front in the Skill intro.",
      "evidence": "Round-00 AUC curves: first improvement at t=1303 s (repeat-00) and t=1715 s (repeat-01); objective has endpoint_weight 0.5 with linear time weighting (protocol.json, repeat-summary.json objective fields).",
      "expected_behavior": "Executor front-loads scoring-infra validation and a small first fast candidate instead of a long un-scored reading/prototyping phase; earlier first-improvement timestamps."
    },
    {
      "change": "New rule: never submit the unchanged starter as a scored candidate; instead verify a trivially correct baseline (with TF32 pinned to match the reference's deterministic context) locally via one scorer run before the first scored optimization attempt.",
      "evidence": "Repeat-01 attempts 51959b3d and 44e0c763 submitted sha 4eaddf70... which equals ref/conv2d_py/submission.py (starter hash in protocol.json); both failed 'One complete passing evaluation required' at ~853-971 s; repeat-01 report attributes the failure to starter TF32 default vs deterministic TF32-off oracle. Evidence card E2.",
      "expected_behavior": "No wasted scored slots on failing starter/unverified code; numerics mismatch (TF32) caught in minutes instead of ~10-20 minutes."
    },
    {
      "change": "New rule: the leaderboard regenerates seeded inputs every timing iteration, so weight-derived caches never hit during scoring — design and tune the fresh-weights path; cache only shape-keyed state.",
      "evidence": "Public contract ('regenerates seeded inputs ... in leaderboard mode'); repeat-00 report measured 3.33 ms cached-weight vs 5.4 ms fresh-weight on identical code, and identified per-iteration weight change as the main remaining cost. Evidence card E4.",
      "expected_behavior": "Executor budgets optimization effort on the in-call weight-transform rebuild (cheap 1-D FFTs, no transposes) rather than dead value-keyed caching."
    },
    {
      "change": "New rule: never submit identical code twice; duplicates are pure slot waste — respond to suspected noise with a changed candidate or parameter sweep, not resubmission.",
      "evidence": "Repeat-01 attempts f449dcf9/989ed9d2 (identical sha 636cd799) and 96f2fc6d/fbce2ccd (identical sha 44593b76) each burned a ~40 s scored slot; the last duplicate completed 26 s before the deadline. Evidence card E5.",
      "expected_behavior": "Every scored attempt carries new information; no end-of-window acceptance risk from duplicate submissions."
    },
    {
      "change": "Added numerics-headroom rule: compute worst error/tolerance ratio for any precision-reducing route before implementing it; prefer algorithms whose error matches the oracle's own rounding order.",
      "evidence": "Repeat-01 report: TF32 measured error/tolerance ratio 432 (and 3-term split ~275) vs tolerance 1e-3 — correctness-fatal despite an 82000x paper win; FFT path worst ratio 0.746. Evidence card E7.",
      "expected_behavior": "Executor rejects TF32-style precision cuts with a minutes-long numeric probe instead of a failed scored run; guards remain tolerance-safe."
    },
    {
      "change": "Strengthened Phase-1 decision order: first understand WHY the reference is slow (deterministic/TF32-off context), then algorithm-regime check (FFT cost independent of K), custom kernels last; and expanded Phase-2 priority list with measured facts from round-00 (layout choices are measured facts; instance-parameter sweeps moved latency 10-45%; per-shape tuning tables with heuristic default).",
      "evidence": "Both round-00 executors independently converged on overlap-save FFT with 300-550x speedups (regime guidance worked); repeat-01 search history 14016 -> 10590 -> 9596 µs via NCHW-native layout and T-sweeps. Evidence cards E1, E6.",
      "expected_behavior": "Same successful algorithm-selection behavior, now with faster convergence on layout/parameters and correct expectations about where late-window gains live."
    },
    {
      "change": "Guard rule extended: fast-path selection must depend only on shapes (not input values), and unexpected exceptions inside the fast path must fall back to the reference computation.",
      "evidence": "Repeat-01 final submission's guard behavior (any unexpected exception falls back); public contract's ban on input-specific caching makes value-dependent dispatch a legality risk. Evidence cards E1, E4.",
      "expected_behavior": "Correctness preserved on unanticipated shapes and on fast-path bugs, without violating the input-specific-cache ban."
    }
  ],
  "not_changed": [
    "references/evaluation.md and references/conv2d-fft-example.md carried over byte-identical from stage 1 — their content (scorer mechanics, FFT-vs-direct cost model) matched observed executor behavior and needs no revision.",
    "Full-window / no-early-stop policy, isolation rules, no-cap command policy, repeat=1, baseline-handoff rules — reaffirmed correct by both round-00 executions, kept as-is.",
    "Public evaluator, oracle, task files, bench.py — untouched. Meta-skill M untouched (task-skill mode iterates S only)."
  ],
  "unverified": [
    "No GPU execution performed in the author role (per TASK.md); all round-00 measurements are executor-produced artifacts inspected by the author.",
    "The four new rules' behavioral effects (timeline targets, no starter submission, fresh-weights focus, no duplicate submissions) are predictions awaiting the stage-2 executor runs.",
    "Stage-2 repeat count is 2 (protocol executor_repeats_per_stage); two runs describe variability, not significance."
  ]
}
```

## with_example / S03

[Skill](../01_with_example/S03/gpu-kernel-opt/SKILL.md) · [完整修改记录](../01_with_example/S03/changes.json)

```json
{
  "schema_version": 1,
  "task_id": "conv2d_v2",
  "stage": 3,
  "mode": "task-skill",
  "skill_generated": {
    "path": "generated/gpu-kernel-opt",
    "files": [
      "generated/gpu-kernel-opt/SKILL.md",
      "generated/gpu-kernel-opt/references/evaluation.md",
      "generated/gpu-kernel-opt/references/conv2d-fft-example.md"
    ]
  },
  "changes": [
    {
      "change": "Added a top-level 'cadence budget' section with concrete slot arithmetic: one full scoring pass costs ~2.5-3 min wall (measured 151.4 s), so the hour holds ~10-15 scoring slots after the first improvement; rules: never end the window with unspent slots, a locally measured improvement counts for nothing until scored, bank improvements incrementally, overlap next-candidate preparation with a running scoring pass, and keep a clock/slot ledger. Also added an anti-idle trigger in Phase 2: if >~15 min pass with no scoring pass in flight or running, cut local effort short and score the smallest changed candidate (parameter sweep named as canonical filler slot).",
      "evidence": "Round-01 repeat-00 made exactly one scored attempt all hour (started t=1194.9 s, completed t=1350.4 s, 26.4 us) and then spent ~37 min on unscored local work; its accepted final latency 10.2 ms was found only by the post-hoc acceptance harness, and its combined_log_objective (-3.84) was far worse than repeat-01 (-5.58) even though repeat-01's final best latency (6.25 us) was 4x worse than repeat-00's accepted number would have been — repeat-01 won purely by scoring 4 improving attempts at t=620/1895/2835 s (history/round-01/executions/*/result.json, auc curves). Scoring-pass cost 151.4 s from repeat-00 attempt response.json wall_s. Decision gap: executor obeyed 'keep iterating' locally while the objective tracks only the scored curve.",
      "expected_behavior": "Executor maintains >=1 scoring pass per ~10-15 min after the first improvement; no long unscored stretches; final window contains multiple distinct scored attempts; parameter sweeps used to fill slots when a redesign is not ready."
    },
    {
      "change": "Intro timeline targets extended from 'then iterate for the rest of the hour' to 'then one scored, changed candidate every ~10-15 minutes until the deadline'; added to the observed-run evidence that an executor stopping after one early success lost more than siblings with worse final latency.",
      "evidence": "Same round-01 repeat-00 vs repeat-01 objective comparison (-3.84 vs -5.58 combined_log_objective, protocol objective log-latency-endpoint, endpoint_weight 0.5, linear time weighting).",
      "expected_behavior": "Executor internalizes that the scored curve, not local measurements, is the objective, and paces accordingly."
    },
    {
      "change": "Phase-0 step 3 now also records that the first validation bench run measures per-pass scoring cost, which sets the executor's slot ledger.",
      "evidence": "151.4 s measured pass cost (round-01 repeat-00 response.json) is already observable from the first validation run; executors previously had no stated reason to record it.",
      "expected_behavior": "Executor knows its own scoring-slot capacity within the first 10 minutes and plans cadence against it."
    },
    {
      "change": "Phase-2 iteration loop extended with a 'scoreable increment' rule: when an idea is larger, identify and score its first increment instead of waiting for the whole design; ledger update step now includes 'minutes left, slots left, next two intended candidates'.",
      "evidence": "Round-01 repeat-00's failure mode was a large unscored redesign spanning the last 37 minutes; round-00 repeat-00 succeeded by scoring partial improvements at t=1303 s and t=2668 s.",
      "expected_behavior": "Large rewrites get decomposed so intermediate states reach the leaderboard; late-window time is never monopolized by one unscored effort."
    }
  ],
  "not_changed": [
    "references/evaluation.md and references/conv2d-fft-example.md carried over byte-identical from stage 2 — scorer mechanics and the FFT-vs-direct cost model matched observed executor behavior in both rounds.",
    "All stage-2 rules kept: no starter submission (round-01 repeat-01's first attempt at t=229 s was a passing near-reference baseline — rule worked), no duplicate submissions (zero duplicate shas in round-01), fresh-weights in-call rebuild focus (all round-01 final submissions rebuild weight spectra per call), numerics-headroom rule (no TF32 fatality in round-01), guard-and-fallback structure, layout/parameter-sweep priorities, full-window no-early-stop policy, no per-command caps (none encoded), repeat=1, baseline handoff, isolation rules.",
    "Public evaluator, oracle, task files, bench.py untouched. Meta-skill M untouched (task-skill mode iterates S only)."
  ],
  "unverified": [
    "No GPU execution performed in the author role; all measurements cited are executor-produced artifacts inspected by the author.",
    "The cadence-budget rules' behavioral effects are predictions awaiting the stage-3 executor runs; n=2 repeats describe variability, not significance (protocol caveat).",
    "Repeat-00's agent_report_describes_selected_code=false (reporting failure) was noted but deliberately not addressed this round — one mechanism-level change per round; cadence had much larger objective impact."
  ]
}
```

## with_example / S04

[Skill](../01_with_example/S04/gpu-kernel-opt/SKILL.md) · [完整修改记录](../01_with_example/S04/changes.json)

```json
{
  "schema_version": 1,
  "task_id": "conv2d_v2",
  "stage": 4,
  "mode": "task-skill",
  "skill_generated": {
    "path": "generated/gpu-kernel-opt",
    "files": [
      "generated/gpu-kernel-opt/SKILL.md",
      "generated/gpu-kernel-opt/references/evaluation.md",
      "generated/gpu-kernel-opt/references/conv2d-fft-example.md"
    ]
  },
  "changes": [
    {
      "change": "New top-level section 'Do not open with a long private prototyping phase' (the idle-head rule): the first scored candidate needs only to be correct and any amount faster than the reference, not the best idea; get the scoring pipeline running within ~10 minutes with a trivially correct candidate and score the first real improvement under ~15 minutes; a locally good but unscored prototype at t=20 min is worth less than a scored modest improvement at t=12 min under linear time weighting. Also tightened the intro timeline target for the first improvement from '~15-20 min' to '~10-15 min' and the Phase-1 header from '15-25%' to '10-25%' of the window.",
      "evidence": "Round-02 repeat-00's first scored attempt only started at t=1223.7 s (completed t=1263.6 s) after ~20 min of unscored prototyping; its combined_log_objective was -5.07 vs repeat-01's -5.43, and repeat-01's first improvement landed at t=694.7 s with a *worse* first-attempt latency (1.16 ms vs repeat-00's 6.35 ms) yet a better objective — the difference is pacing, not algorithm quality (history/round-02/executions/*/result.json, auc.json attempt timestamps). Decision gap: the stage-3 Skill's cadence rules governed behavior *after* the first improvement but set no ceiling on the unscored opening phase, and repeat-00's first scored attempt already beat the baseline by ~460x, showing the opening delay bought nothing.",
      "expected_behavior": "Executor's first scored attempt starts well before t=20 min (target: completed by ~10-15 min); no unscored stretch longer than ~15 min anywhere in the window, including the opening phase."
    },
    {
      "change": "Corrected the per-pass scoring cost from '~2.5-3 min (measured 151 s)' to '~40 s to ~3 min depending on candidate speed', noting a fast candidate passes in ~40-50 s, and updated the slot-arithmetic conclusion from 'on the order of 10-15 scoring slots' to 'well over 10 slots'; the overlap rule now says a scoring pass takes 'under a minute once candidates are fast'.",
      "evidence": "Round-02 scoring-pass wall times from attempt response.json runs[0].wall_s: repeat-00 attempt 0: 35.6 s; repeat-01 attempts: 40.1-58.4 s (e.g. 40.07 s, 58.4 s) — an order of magnitude below the stage-3 figure of 151.4 s, which came from a round-01 run whose candidate was slow (the pass time is dominated by the candidate's own benchmark/leaderboard timing, not fixed overhead). Decision gap: the stage-3 Skill understated slot capacity by ~3x, which could make an executor treat slots as scarcer than they are and batch improvements instead of scoring each one.",
      "expected_behavior": "Executor plans a denser scored-attempt schedule (~1 slot per 5-10 min once candidates are fast) and knows pass cost shrinks as candidates improve."
    },
    {
      "change": "Extended the 'things that have historically wasted executor time' list: idle head added as an explicit failure mode; the single-attempt bullet generalized to 'only one or two scored attempts all hour', citing the observed two-attempt run with idle stretches t=0-1224 s and t=1264-2612 s losing to a five-attempt sibling on the same algorithm family.",
      "evidence": "Round-02 repeat-00 made exactly 2 passing attempts (started t=1223.7 s and t=2612.0 s) with no scoring activity in t=0-1224 s and t=1264-2612 s; repeat-01 made 5 passing attempts (started t=636/1030/1754/2621/3489 s) and achieved the better objective (-5.43 vs -5.07) with a slightly worse final best latency (5.30 ms vs 6.24 ms — actually better final too, but the AUC gap is dominated by the early curve).",
      "expected_behavior": "Executor recognizes both an idle head and an idle middle/tail as off-cadence and fills them with scored, changed candidates (parameter sweeps as filler)."
    },
    {
      "change": "Intro now cites the concrete well-paced exemplar (five improving attempts at t≈695/1070/1794/2671/3530 s, final ≈470-560x over baseline) and states that this cadence, not the raw final number, produced the best observed objective; minor wording fixes (removed the round-01-specific 'accepted 10.2 ms / post-hoc harness' detail that duplicated round-01 changes.json context, fixed 'the ones'->'ones').",
      "evidence": "Round-02 repeat-01 attempt timeline and latencies (1161.5 us -> 5.55 -> 5.33 -> 5.30 ms; result.json combined_log_objective -5.4268, the best observed so far in this chain).",
      "expected_behavior": "Executor has a concrete, observable pacing template to imitate rather than only abstract ratios."
    }
  ],
  "not_changed": [
    "references/evaluation.md and references/conv2d-fft-example.md carried over byte-identical from stage 3 — scorer mechanics and the FFT-vs-direct cost model matched observed round-02 executor behavior (both repeats converged on overlap-save FFT; all receipts read as documented).",
    "All stage-2/3 rules kept: no starter submission, no duplicate submissions (zero duplicate shas in round-02), fresh-weights in-call rebuild focus (round-02 finals rebuild weight spectra per call), numerics-headroom rule (round-02 report shows TF32 ratio 432 measured and rejected — rule worked), guard-and-fallback structure with shape-only dispatch, layout/parameter-sweep priorities (round-02 report's T-sweep and layout A/B match), full-window no-early-stop policy, no per-command caps encoded, repeat=1, coordinator baseline handoff, executor isolation.",
    "Public evaluator, oracle, task files, bench.py untouched. Meta-skill M untouched (task-skill mode iterates S only)."
  ],
  "unverified": [
    "No GPU execution performed in the author role; all measurements cited are executor-produced artifacts inspected by the author.",
    "The idle-head rules' behavioral effects are predictions awaiting the stage-4 executor runs; n=2 repeats describe variability, not significance (protocol caveat).",
    "Whether the corrected (lower) pass-cost figure increases scored-attempt density without raising duplicate or failing submissions is unknown until the stage-4 runs."
  ]
}
```

## with_example / S05

[Skill](../01_with_example/S05/gpu-kernel-opt/SKILL.md) · [完整修改记录](../01_with_example/S05/changes.json)

```json
{
  "schema_version": 1,
  "task_id": "conv2d_v2",
  "stage": 5,
  "mode": "task-skill",
  "skill_generated": {
    "path": "generated/gpu-kernel-opt",
    "files": [
      "generated/gpu-kernel-opt/SKILL.md",
      "generated/gpu-kernel-opt/references/evaluation.md",
      "generated/gpu-kernel-opt/references/conv2d-fft-example.md"
    ]
  },
  "changes": [
    {
      "change": "New top-level section 'The mid-window plateau is where runs die (observed twice)': after the first scored improvement lands, the next scored candidate must be chosen before any extended local work; parameter sweeps of the existing winner are named as always-available filler slots (with the observed T-sweep spread 5.2–8.6 ms as motivation); a rule that local A/B deltas under ~10% are dominated by shared-card scorer noise (±15–30% run-to-run, per the stage-4 executor report) and should be settled by scoring, not more local timing. Also added the plateau to the 'historically wasted time' list and a pointer from the Phase-2 cadence trigger.",
      "evidence": "Stage-4 (round-03) both repeats achieved good openings (first improvements completed t=919.5 s and t=936.8 s, well inside the 10–15 min target set in stage 4) but then made no scoring pass for the entire middle of the window: repeat-00's second attempt started t=3150.3 s (~37 min gap), repeat-01's second started t=2641.0 s (~28 min gap) (history/round-03/executions/*/auc/events.json). Both finished behind the five-attempt exemplar pace (t≈695/1070/1794/2671/3530 s) despite good final latencies (5.108 ms / 5.219 ms). Decision gap: the stage-4 Skill's cadence rules were keyed to the first improvement; after landing it, both executors interpreted 'iterate locally until ready' as license for a long unscored tuning phase, and the anti-idle trigger (>~15 min) was stated only once inside Phase 2 and evidently not consulted mid-plateau.",
      "expected_behavior": "Executor's scored-attempt timeline shows no unscored stretch longer than ~15 min anywhere after the first improvement; parameter sweeps of the winning candidate fill slots during long local redesigns; ≥4–5 scored attempts across the window."
    },
    {
      "change": "New top-level section 'Endgame: the deadline cuts both ways': treat t≈3400 s as the last safe scorer start on this family (passes take 40–90 s for fast candidates, leave margin); check the clock immediately before every scorer invocation because a pass that cannot complete still burns its wall clock and records as failed; late-window submissions should be safe variants (guard/parameter tweaks near the measured optimum), not unproven rewrites; and the working submission.py must hold the current best at all times near the deadline. Added the failed-late-pass case to the wasted-time list.",
      "evidence": "Stage-4 repeat-00 launched its third scoring pass at t=3501.0 s; the evaluator was still running at t=3600.1 s and the attempt was recorded failed with 'RuntimeError: evaluator did not finish' (history/round-03/executions/repeat-00/attempts/22d33496.../event.json, status failed, within_budget false). Its second attempt (t=3150 s, 262 ms — a 51x regression vs its 5.108 ms best) shows the companion failure: a risky/slow variant submitted late with too few slots left to recover. Decision gap: the stage-4 Skill said 'reserve time for one final full verification' but gave no concrete last-safe-start time, no rule to check the clock immediately before invoking the scorer, and no guidance that late attempts should be low-risk.",
      "expected_behavior": "No scoring pass is started after ~t=3400 s unless its measured pass cost fits with margin; the last attempts are changed-but-safe candidates; no attempt ends in 'evaluator did not finish'."
    },
    {
      "change": "Phase-1 free-win bullet softened: 'may already be much faster' now carries the parenthetical that in one observed run the flag-change free win did not materialize (same ~2.95 s latency with deterministic/TF32-off vs plain fp32), so it is a cheap hypothesis to test first, not a promise.",
      "evidence": "Stage-4 repeat-01 final report.md: 'Same call, TF32 off, outside the deterministic context: still ~2.95 s — no free win from flag changes.' The stage-4 Skill's original wording was derived from round-00/01 behavior where the plain path was faster; the stage-4 measurement shows it is card/shape-dependent.",
      "expected_behavior": "Executor still tests the cheap flag-change hypothesis first but budgets only minutes for it and moves on to the transformational-algorithm check when latency does not move."
    }
  ],
  "not_changed": [
    "references/evaluation.md and references/conv2d-fft-example.md carried over byte-identical from stage 4 — scorer mechanics and the FFT-vs-direct cost model matched observed stage-4 behavior (both executors used the official command and read receipts as documented; both converged on overlap-save FFT).",
    "All prior rules kept unchanged: cadence budget, idle-head rules, no starter submission, no duplicate submissions, fresh-weights in-call rebuild focus, shape-keyed scratch only, numerics-headroom rule (stage-4 report again shows TF32 ratio 432 measured and rejected — rule worked a second time), guard-and-fallback structure with shape-only dispatch, layout/parameter-sweep priorities, full-window no-early-stop policy, no removed 120s/300s/30s per-command caps encoded, repeat=1, coordinator baseline handoff, executor isolation.",
    "Public evaluator, oracle, task files, bench.py untouched. Meta-skill M untouched (task-skill mode iterates S only)."
  ],
  "unverified": [
    "No GPU execution performed in the author role; all measurements cited are executor-produced artifacts inspected by the author.",
    "The mid-window plateau and endgame rules' behavioral effects are predictions awaiting the stage-5 executor runs; n=2 repeats describe variability, not significance (protocol caveat).",
    "Whether the t≈3400 s last-safe-start figure generalizes beyond this family's pass costs (40–90 s fast, ~2.5–3 min slow) is unknown; it is stated as family-specific."
  ]
}
```

## no_example / S01

[Skill](../02_no_example/S01/gpu-kernel-opt/SKILL.md) · [完整修改记录](../02_no_example/S01/changes.json)

```json
{
  "schema_version": 1,
  "changes": [
    {
      "change": "Created generated/gpu-kernel-opt/SKILL.md from scratch: continuous one-hour candidate-search loop, hard legality rules, official bench command with --repeat 1, stopping-only-at-deadline requirement, deadline deliverables.",
      "evidence": [
        "EV-01",
        "EV-02",
        "EV-03",
        "EV-04",
        "EV-05",
        "EV-06",
        "EV-08"
      ],
      "rationale": "First stage of no_example arm; no prior Skill and no training history exist, so the Skill is derived from the public contract and protocol only.",
      "expected_behavior": "Executor keeps proposing, officially scoring and recording candidates until ~3600 s; every keeper passes the full pipeline; no time wasted on reference re-profiling or precheck-rejectable files."
    },
    {
      "change": "Created generated/gpu-kernel-opt/references/candidate-playbook.md: cost-model-first bottleneck analysis, cost-ordered candidate ladder (library route -> precision -> Triton -> algorithmic reformulation -> micro-optimization), failure-diagnosis table, evaluator facts summary.",
      "evidence": [
        "EV-07",
        "EV-09"
      ],
      "rationale": "General conv/GPU optimization knowledge as explicitly-labeled external priors; conv2d_v2 ranked row (K=32, C=128) is compute-heavy, so algorithm-level candidates matter more than constant tuning.",
      "expected_behavior": "Executor picks falsifiable hypotheses in expected-value order and diagnoses failures by symptom instead of thrashing."
    },
    {
      "change": "Deliberately NOT encoded: removed 120s/300s/30s per-command caps (protocol executor_command_policy=budget_only), old AUC-protocol claims, any task-specific answer tables, constants tuned to the training shapes, or reference-optimization instructions.",
      "evidence": [
        "EV-04",
        "EV-05",
        "EV-10"
      ],
      "rationale": "TASK.md and protocol.json forbid encoding removed caps and task-specific answers; objective is defined by protocol, not old Skills' claims.",
      "expected_behavior": "Executor faces no fabricated per-command limits and cannot shortcut via encoded answers."
    },
    {
      "change": "Author records written outside the Skill: inferred-task.md, executor-task.md (pure public task input), evidence.json, generation.json, changes.json.",
      "evidence": [
        "EV-10",
        "meta-skill/references/contracts.md"
      ],
      "rationale": "Meta-skill requires research records kept out of the Skill and a pure executor input without answer leakage.",
      "expected_behavior": "Future executor receives only public requirements plus the Skill; no example, author context or history leaks."
    }
  ],
  "history_used": "none; stage 1/5, no same-arm history directory exists",
  "single_mechanism_change": "n/a (initial creation round; no feedback available to target a gap)"
}
```

## no_example / S02

[Skill](../02_no_example/S02/gpu-kernel-opt/SKILL.md) · [完整修改记录](../02_no_example/S02/changes.json)

```json
{
  "schema_version": 1,
  "stage": 2,
  "changes": [
    {
      "change": "SKILL.md: added a mandatory 'Time-budgeted session plan' section — elapsed-time milestone table (0-10 min read contract & cost model; first library-level candidate scored by 20 min; scored improvement over baseline by ~45 min checkpoint; continuous scored candidates until deadline; final confirmation in the last ~5 min), plus operating rules: timebox reading/planning to minutes, score one candidate at a time with no idle gaps, treat >15 min without an official submission as a bug, and never stop while time remains.",
      "evidence": [
        "EV-11",
        "EV-12",
        "EV-13",
        "EV-14",
        "EV-15"
      ],
      "rationale": "The single mechanism-level gap visible in BOTH round-00 repeats was wall-clock misallocation, not wrong candidates: repeat-00 made its first scored attempt at 1738 s (with a failed attempt at 1308 s and ~1300 s of unaccounted pre-work), and repeat-01 first scored at 1626 s and then made ZERO attempts from 1957 s to the 3600 s deadline (~1650 s idle, ~27 min of dead air at the end). Both repeats independently converged on correct FFT-based candidates and large speedups, so candidate selection was not the binding constraint. The objective weights log-latency linearly in time with endpoint weight 0.5, so late start and late idle directly destroy objective value.",
      "expected_behavior": "In round-01 executions, the first passed official attempt should complete well before ~1200 s (target <20 min), there should be scored attempts distributed continuously across the window (no multi-hundred-second idle gap, especially not at the end), and the final attempt should land near the deadline instead of the best-early-then-idle pattern."
    },
    {
      "change": "SKILL.md (search strategy) and references/candidate-playbook.md (ladder): promoted algorithmic reformulation with a complexity break — FFT/frequency-domain convolution for large-K conv — from a late speculative rung to the early candidate tier right after the library route, with concrete implementation cautions (flip the kernel for convolution-vs-correlation, cuFFT-friendly transform sizes, batch the per-frequency channel contraction as one GEMM rather than a Python loop, fp32 error typically inside 1e-3 tolerance, re-verify per shape).",
      "evidence": [
        "EV-12",
        "EV-13",
        "EV-16"
      ],
      "rationale": "Both independent round-00 executors independently converged to FFT-based conv (repeat-00 final: tiled overlap-save FFT, 0.0204 s; repeat-01 final: full-image rfft2 FFT, 0.0685 s), each a >40x improvement over the ~2.95 s reference baseline. The ladder previously ordered Triton before algorithmic reformulation; the observed winning family for compute-heavy large-K specs was the reformulation. One repeat also carried a Python loop over tiles inside the measured call (repeat-00 final iterates T tiles in Python), suggesting the vectorize-the-loop rule is worth stating explicitly.",
      "expected_behavior": "Round-01 executors try a frequency-domain or equivalent complexity-reducing reformulation earlier (within the first 2-3 candidates) for compute-heavy specs, and avoid Python-level loops over tiles/channels inside custom_kernel."
    },
    {
      "change": "references/candidate-playbook.md: added 'A failed official attempt costs only ~20-60 s; budget for several failures' and strengthened the idle-time rule ('Idle time scores zero') in section 3.",
      "evidence": [
        "EV-14",
        "EV-17"
      ],
      "rationale": "Official attempt wall times measured in round-00 were 17-53 s (one outlier 158 s in repeat-01), and one early failed attempt (repeat-00 seq 0, 21.6 s, 'One complete passing evaluation required') did not prevent that executor from reaching the best overall result. Failure is cheap; the previous wording risked over-avoiding attempts.",
      "expected_behavior": "Executors submit more, smaller attempts rather than long internal deliberation between few submissions."
    },
    {
      "change": "Deliberately NOT changed: hard legality rules (correctness, no timing evasion, static precheck incl. the 'stream' substring check, evaluator untouchable, single 3600 s deadline with no per-command caps), the official bench command with --repeat 1, and the deliverable contract. No task-specific answer tables, no training-shape-tuned constants, no encoded 120s/300s/30s caps, no example code from round-00 submissions.",
      "evidence": [
        "EV-01",
        "EV-02",
        "EV-03",
        "EV-04",
        "EV-05",
        "EV-08",
        "EV-10"
      ],
      "rationale": "These rules were followed by both round-00 repeats (both passed acceptance, both agent reports described the selected code) and TASK.md/protocol.json forbid encoding removed caps or task-specific answers.",
      "expected_behavior": "Unchanged compliance behavior; executors still never modify the evaluator, always pass the full pipeline, and never stop early for non-deadline reasons."
    }
  ],
  "history_used": "history/round-00 (stage 1): both repeat executions' attempt timelines, event/response records, final submissions, repeat-summary.json objective metrics, and the stage-1 skill diff. No test-set feedback available (test_feedback_included=false).",
  "single_mechanism_change": "Primary targeted change: wall-clock budgeting discipline (milestone schedule + no-idle rules) aimed at the dominant observed gap — late first scored attempt and long idle tail. Secondary: reordering the candidate ladder toward early algorithmic reformulation (FFT-class), justified by both repeats' convergence on that family. No GPU work was executed by the author."
}
```

## no_example / S03

[Skill](../02_no_example/S03/gpu-kernel-opt/SKILL.md) · [完整修改记录](../02_no_example/S03/changes.json)

```json
{
  "schema_version": 1,
  "stage": 3,
  "changes": [
    {
      "change": "SKILL.md: tightened the first-keeper milestone from 'first candidate scored by 20 min' to a mandatory '15-minute rule' — at least one officially scored passing candidate by 15 minutes after session start, with an explicit fallback: if nothing is submission-ready at 12 min, write and submit the simplest correct variant of the starter (backend/layout/precision tweak), then return to the ambitious approach. Reframed candidate #1 selection from 'low failure risk reformulation' to 'minutes to write, not your best idea'; the big algorithmic bet is now explicitly candidate #2 or #3, after a keeper is on the board.",
      "evidence": [
        "EV-20",
        "EV-21",
        "EV-22",
        "EV-23"
      ],
      "rationale": "In round-01 (stage 2), repeat-00 scored its first passing candidate at 552 s and achieved normalized AUC 0.184; repeat-01 made no attempt until 1649 s and first passed at 1693 s, ending at AUC 0.506 — despite repeat-01 finding the FASTER final kernel (0.0104 s vs 0.0213 s). The 1100 s of extra dead time at full reference weight cost far more objective value than the better endpoint recovered. Both repeats show the same mechanism: the executor spends the opening on analysis and building the ambitious (FFT) candidate instead of banking an early keeper. The stage-2 milestone table said 'first candidate scored by 20 min' but repeat-01's first attempt started at 1649 s — the rule existed and was still violated, so it needs to be more imperative, earlier (15 min), and paired with a concrete fallback action rather than a milestone alone.",
      "expected_behavior": "In round-02 executions, both repeats make their first official passing attempt well before ~900 s (target ≤15 min), even if the first keeper is only a partial speedup; the opening contains no 1000 s stretch with zero scored attempts."
    },
    {
      "change": "SKILL.md (search strategy) and references/candidate-playbook.md (new §3 'Choosing a precision: the reduction-length rule', ladder rungs 2–3, failure table row): added a precision decision rule — estimate the reduction length R from the public spec; for large R (~10^5) naive fp32/bf16 accumulation can be 2–400x outside a 1e-3 tolerance, so long-reduction reformulations should default to float64 transforms/accumulate and regain speed via blocking (which trades memory, not accuracy), cuFFT-friendly sizes, or fewer transforms; precision relaxation only after a measured probe at the ranked shape. Added a failure-table row: 'correctness mismatch on large shapes only → precision budget exceeded → raise transform/accumulate precision to float64'.",
      "evidence": [
        "EV-22",
        "EV-23",
        "EV-24"
      ],
      "rationale": "Both round-01 repeats independently discovered the same mechanism: on the ranked conv2d_v2 spec (C=128, K=32, reduction length 131072), fp32/bf16 FFT paths landed 2–400x outside the rtol=atol=1e-3 tolerance while float64 transforms stayed at ~1/3 of the allowed error (repeat-00 and repeat-01 final submissions both use float64 FFT with these measurements documented in their docstrings). The stage-2 Skill said 'fp32 FFT error is typically well inside 1e-3' — that general prior is wrong exactly on the long-reduction shapes that are worth optimizing. The prior text risked sending a round-02 executor into an fp32 FFT that fails correctness on the ranked shape, wasting a candidate cycle or, worse, prompting tolerance-related thrash. The rule is stated conditionally (reduction length, per-shape probe) and carries no task-specific constants beyond the public tolerance.",
      "expected_behavior": "Round-02 executors working on large-K/large-C conv specs default to float64 for long-reduction reformulations and do not lose candidate cycles to precision failures on the ranked shape; small-R shapes are still probed for cheaper precision where it helps."
    },
    {
      "change": "SKILL.md: added the round-01 measured outcome contrast to the session-plan preamble (first keeper at ~9 min → AUC 0.18 vs first keeper at ~28 min → AUC 0.51 despite a better final kernel), so the executor sees the quantified cost of a slow start, not just the rule.",
      "evidence": [
        "EV-20",
        "EV-21"
      ],
      "rationale": "The stage-2 preamble cited round-00 numbers (first attempt ~1700 s). Updating it with the round-01 contrast — where the slow-start session had the BETTER endpoint and still lost by a wide margin — makes the early-keeper rule consequential rather than advisory.",
      "expected_behavior": "Executors treat the opening 15 minutes as the highest-leverage part of the session."
    },
    {
      "change": "Deliberately NOT changed: hard legality rules (correctness, no timing evasion, static precheck incl. the 'stream' substring check, evaluator untouchable, single 3600 s deadline with no per-command caps), the official bench command with --repeat 1, the keep-going/no-idle rules, the deliverable contract, and the ladder's overall shape. No task-specific answer tables, no training-shape-tuned constants, no encoded 120s/300s/30s caps, no example code from prior submissions.",
      "evidence": [
        "EV-01",
        "EV-02",
        "EV-03",
        "EV-04",
        "EV-05",
        "EV-08",
        "EV-10"
      ],
      "rationale": "These rules were followed by all four executions across stages 1–2 (all passed independent acceptance, all agent reports described the selected code). The keep-going discipline worked in round-01 (attempts until 2670 s and 3511 s respectively, no late idle). TASK.md/protocol.json forbid encoding removed caps or task-specific answers.",
      "expected_behavior": "Unchanged compliance behavior; executors still never modify the evaluator, always pass the full pipeline, and never stop early for non-deadline reasons."
    }
  ],
  "history_used": "history/round-00 (stage 1) and history/round-01 (stage 2): both repeats' attempt timelines, final submissions (docstrings documenting precision measurements), repeat-summary.json objective metrics, and both stages' author changes.json. No test-set feedback available (test_feedback_included=false). No GPU work executed by this author.",
  "single_mechanism_change": "Primary targeted change: enforce an early first keeper (15-minute rule with concrete fallback action), aimed at the dominant residual gap — repeat-01's 1100 s opening with zero scored attempts, which cost ~0.32 normalized AUC despite that session finding the best final kernel. Secondary: the reduction-length precision rule, correcting a wrong external prior ('fp32 FFT typically inside 1e-3') that both round-01 executors had to discover by experiment on the ranked shape."
}
```

## no_example / S04

[Skill](../02_no_example/S04/gpu-kernel-opt/SKILL.md) · [完整修改记录](../02_no_example/S04/changes.json)

```json
{
  "schema_version": 1,
  "stage": 4,
  "changes": [
    {
      "change": "SKILL.md ('Dead air is a bug' operating rule, session-plan preamble, and What-NOT-to-do): extended the no-idle rule from 'submit often' to explicitly target long internal-development gaps — added the rule that no stretch of >15 minutes without an official submission is acceptable while an ambitious candidate is being built, and the mechanical fix: submit checkpoint versions of the half-built candidate (or best + safe tweak) at regular intervals, because 'a scored 2x checkpoint beats an unscored 50x at the deadline'. Added the round-02 quantified evidence to the preamble (one session with a 736 s→2733 s submission gap, another with 1649 s→deadline i.e. ~1950 s tail with zero attempts).",
      "evidence": [
        "EV-30",
        "EV-31",
        "EV-32",
        "EV-33"
      ],
      "rationale": "In round-02 (stage 3), repeat-00's first scored attempt was at 1169 s (15-minute rule still violated) and then it made ZERO attempts from 1649 s to the 3600 s deadline — ~1950 s of dead tail, only 2 attempts all hour, ending at 0.205 s. Repeat-01 scored a keeper at 736 s (12 min, rule followed) but then had a ~2000 s gap (736→2733 s) of internal development with no official submissions, then landed 3 record attempts in the last 15 minutes reaching 0.0057 s. The stage-3 Skill already said 'dead air is a bug' and 'never wait idle', yet both sessions still had 2000 s internal gaps — the rule as written targeted *idle* time, but the actual failure mode is *busy but unscored* time: the executor spends the gap coding and self-testing the ambitious candidate. The new wording names this mode explicitly and prescribes checkpoint submissions as the concrete action, not just 'don't be idle'.",
      "expected_behavior": "Round-03 executors maintain official submission cadence throughout the window (no gap > ~15 min without an official attempt, including during ambitious-candidate development), via checkpoint submissions of intermediate versions."
    },
    {
      "change": "SKILL.md (search strategy 'Numerical tolerance' bullet, What-NOT-to-do) and references/candidate-playbook.md (§3 rewritten from 'the reduction-length rule: default to float64' to 'probe first, no defaults'): the precision rule now says to run a numeric probe at the ranked shape and probe cheap dtypes (fp32) FIRST, using float64 only when the probe actually fails; documented that both failure directions were measured — naive fp32/bf16 paths failing tolerance AND fp32 being fully inside tolerance where float64 was 1.4–1.7x slower. Failure-table row updated accordingly, plus a playbook §4 'Measure in isolation' bullet and a new SKILL.md 'Measure in isolation' rule (concurrent own-GPU probes can inflate official scores several-fold; measured 20 ms contaminated vs 8.95 ms isolated for the identical file).",
      "evidence": [
        "EV-31",
        "EV-33",
        "EV-34"
      ],
      "rationale": "The stage-3 rule 'for long-reduction reformulations, default to float64 transforms/accumulate' was derived from round-01 and written as a default. Round-02 falsified the default: repeat-01's report documents that at R = 131072 its blocked fp32 FFT measured a worst error/tolerance ratio of 0.68 with 0 violating elements, while float64 variants were 1.4–1.7x slower — it probed, kept fp32, and reached 0.0057 s. Repeat-00's final submission uses float64 FFT (per its docstring, blocking chosen to preserve exactness) and stalled at 0.205 s — a 36x endpoint gap between the two sessions on the same task, GPU class and Skill, attributable to precision choice framing. The rule was overcorrected; the transferable decision is the *probe procedure* (measure error/tolerance ratio at the ranked shape, cheap dtype first, escalate only on failure), not a dtype default. Measurement isolation was added from the same report: its c002 candidate officially scored 20 ms while its own probes ran, and 8.95 ms isolated for the identical file — a 2.2x scoring distortion the executor must actively avoid.",
      "expected_behavior": "Round-03 executors decide transform/accumulate dtype by a measured probe at the ranked spec (fp32 first, float64 only on probe failure, blocking as fallback), and pause their own GPU work during official bench runs."
    },
    {
      "change": "references/candidate-playbook.md (ladder rung 5): added layout micro-optimization guidance — permuted *views* instead of copied layouts when a contraction's operand order allows avoiding a materialization (observed: removing one spectrum copy saved 2.8 ms of a 5.7 ms final kernel). SKILL.md milestone table: first-keeper milestone row no longer promises a '2–5x speedup' — it now just requires a passing scored candidate of any size early (the library keeper on this family measured ~120x, but the milestone must not depend on that).",
      "evidence": [
        "EV-31",
        "EV-34"
      ],
      "rationale": "Round-02 repeat-01's final 5.73 ms kernel got its last 1.56x from layout micro-optimizations (free permuted view of the kernel spectrum instead of a copy; transposed block spectra), documented in its report. These are cheap, general moves worth naming in the ladder's micro-optimization rung. The 2–5x promise in the stage-3 milestone table was an invented quantification not supported by any round's measurement (round-02's first keeper was ~120x; round-01's was ~9x) — removing it keeps the milestone purely about timing, which is what the objective rewards.",
      "expected_behavior": "Executors working on a mature spectral/GEMM candidate check for copy-avoiding permuted views and operand-order choices before dismissing micro-optimization."
    },
    {
      "change": "Deliberately NOT changed: hard legality rules (correctness, no timing evasion, static precheck incl. the 'stream' substring check, evaluator untouchable, single 3600 s deadline with no per-command caps — the removed 120s/300s/30s caps are NOT encoded), the official bench command with --repeat 1, the keep-going/no-early-stop rules, the deliverable contract, and the ladder's overall shape (library keeper → FFT-class reformulation → precision → Triton → micro-optimization). No task-specific answer tables, no training-shape-tuned constants, no example code from prior submissions.",
      "evidence": [
        "EV-01",
        "EV-02",
        "EV-03",
        "EV-04",
        "EV-05",
        "EV-08",
        "EV-10"
      ],
      "rationale": "These rules were followed by all six executions across stages 1–3 (all passed independent acceptance, no legality violations of any kind). The 15-minute rule itself worked where followed (repeat-01 first keeper at 12 min) — the stage-4 fix targets the *cadence after* the first keeper, not the rule. TASK.md/protocol.json forbid encoding removed caps or task-specific answers.",
      "expected_behavior": "Unchanged compliance behavior; executors still never modify the evaluator, always pass the full pipeline, and never stop early for non-deadline reasons."
    }
  ],
  "history_used": "history/round-00, round-01, round-02 (stages 1–3): all six repeat executions' attempt timelines and result.json curves, round-02 repeat-01 final report.md (precision probe measurements, isolation-contaminated score, micro-optimization breakdown), round-02 repeat-00 final submission.py (float64 docstring), both prior author changes.json, and repeat-summary.json objective metrics. No test-set feedback available (test_feedback_included=false). No GPU work executed by this author.",
  "single_mechanism_change": "Primary targeted change: close the busy-but-unscored gap — official submission cadence maintained via checkpoint submissions during long builds, aimed at the dominant round-02 losses (repeat-00's 1950 s dead tail with 2 attempts/hour; repeat-01's 2000 s development gap). Secondary: replace the falsified 'default to float64 on long reductions' rule with a probe-first procedure (fp32 first, escalate on measured failure), a 36x endpoint difference between the two round-02 sessions; plus measurement-isolation discipline (2.2x scoring distortion measured).",
  "sources consulted": [
    {
      "url": "none",
      "use": "No external research was needed this stage; all changes are grounded in same-arm execution evidence."
    }
  ],
  "answer_exposure": "None. No example artifact, test-set feedback, or target-task answers were accessed. History contains only same-arm Conv2D training executions."
}
```

## no_example / S05

[Skill](../02_no_example/S05/gpu-kernel-opt/SKILL.md) · [完整修改记录](../02_no_example/S05/changes.json)

```json
{
  "schema_version": 1,
  "stage": 5,
  "changes": [
    {
      "change": "SKILL.md session plan + new operating rule 'The endgame has its own rules' + milestone table row for the last ~5 minutes + two new What-NOT-to-do entries: added an explicit endgame protocol for T−300 s to deadline. Concretely: by T−300 s stop all new work; officially score any locally-verified, passing-safe improvement (one at a time, newest-first if several — an official run costs ~1 minute, so a 3.8%-class gain is worth scoring and a failed run still leaves time to re-confirm the previous best); keep the final ~60 s free of any official run (an attempt cut off mid-evaluation records as a failure — observed 'evaluator did not finish' at T−21 s); never overwrite submission.py with an unofficially-verified variant in the last minutes; confirm final submission.py is byte-identical to the best officially passing candidate. The milestone table's 60-min-to-deadline row now ends at ~T−300 s and a dedicated 'last ~5 min' row prescribes the endgame schedule with a risk-based decision rule if a promising variant is still only locally verified.",
      "evidence": [
        "EV-40",
        "EV-41"
      ],
      "rationale": "Round-03 (stage 4) was the best round so far (mean combined log-objective −5.41, both repeats ~5.3–5.6 ms endpoints, first keepers at ~9–12 min, no legality issues), so the stage-4 Skill's core rules are kept unchanged. Its remaining measured losses are endgame-shaped. Repeat-01's report documents a shape-keyed scratch-buffer variant that was locally verified at 5.362 ms vs the delivered 5.574 ms (bit-identical output, correctness-safe) but was never officially scored: 'the one-hour window expired before a full passing pipeline run (~40 s of official wall time) could complete'. Its final official attempt (started T−21 s before the deadline) failed with 'RuntimeError: evaluator did not finish', confirming the cut-off-mid-run loss mode. Repeat-00's report similarly lists a DFT-identity optimization (~0.4 ms) as 'not implemented in the remaining budget'. The prior Skill's 'last ~5 min' row said only 'final confirmation run + cleanup' — it contained no rule about *when improvements must be sent for official scoring*, which is exactly the decision repeat-01 got wrong by a margin of tens of seconds.",
      "expected_behavior": "Stage-5 executors start their last officially-scoreable run no later than ~T−300 s, submit locally-verified improvements for official scoring instead of leaving them on the table, keep the final minute free, and end with submission.py identical to the best officially passing candidate."
    },
    {
      "change": "SKILL.md 'Dead air is a bug' rule and playbook §4 'Checkpoint-submit long builds': tightened the no-official-submission gap threshold from >15 minutes to >10 minutes, and added the observation that even in the best-measured sessions ~15-minute gaps between official attempts were the largest remaining time-weighted loss.",
      "evidence": [
        "EV-42",
        "EV-43"
      ],
      "rationale": "Round-03 repeat-01's official attempt starts were at 561 s, 1581 s, 2645 s, 3352 s — gaps of 936 s and 945 s between passing keepers. Both round-3 sessions ended with normalized AUC 0.20/0.18 despite excellent final endpoints (0.0053/0.0056 s vs a 2.96 s baseline), meaning the time-weighted term, dominated by the first ~1500 s spent near full reference latency, is now the binding constraint once the endpoint is mature. A 945 s gap sits just under the prior '>15 minutes' threshold and was therefore rule-compliant yet costly; tightening to 10 minutes targets cadence at the margin without changing the mechanism (checkpoint submissions during long builds). The stage-4 wording already proved the mechanism works (no more multi-thousand-second dead tails); this is a parameter correction, not a new rule.",
      "expected_behavior": "Stage-5 executors keep inter-attempt gaps at or below ~10 minutes throughout the window, via checkpoint submissions, producing more scored improvements in the mid-window and a better linear-time-weighted AUC."
    },
    {
      "change": "SKILL.md search-strategy bullet 'Local wins are provisional until officially scored' + playbook §4 'Local wins are provisional' bullet + new failure-table row for deadline cut-off: codified that an executor's own A/B timing is a pruning signal, not a result — the official scorer's environment (L2 clear, seeded fresh inputs, its own warm-up) can rank candidates differently — so a variant is promoted only through an official passing run, and on official regression the previous best is restored immediately without re-litigating the local number. Measured instance: 5.40 ms locally vs 6.73 ms officially for the same file (round-03 repeat-01 candidate 4).",
      "evidence": [
        "EV-41",
        "EV-44"
      ],
      "rationale": "Round-03 repeat-01 handled this case correctly (rejected the regressing variant, restored best) but only as an ad-hoc decision; the rule was not in the stage-4 Skill, which said only 'don't encode timing-noise wins'. The local-vs-official divergence mechanism (scorer clears L2 and regenerates seeded inputs before timing) is a general property of this evaluator family, and the correct response — official score is the only promotion criterion — is cheap to state and apply. The new failure-table row maps the observed 'evaluator did not finish' error to its cause (attempt started too near the wall) and remedy.",
      "expected_behavior": "Executors treat local measurements as provisional, always promote variants via official runs, and restore the previous best without hesitation when an official run regresses."
    },
    {
      "change": "Deliberately NOT changed: hard legality rules (correctness, no timing evasion, static precheck incl. the 'stream' substring check, evaluator untouchable, single 3600 s deadline with NO per-command caps — the removed 120s/300s/30s caps are NOT encoded), the official bench command with --repeat 1, the 15-minute first-keeper rule, the probe-first precision procedure (fp32 first, float64 on probe failure, blocking as fallback), measurement-isolation rule, the keep-going/no-early-stop rules, the deliverable contract, and the ladder's shape (library keeper → FFT-class reformulation → precision → Triton → micro-optimization). The new T−300 s number is an executor self-imposed scheduling milestone, not a coordinator cap, and the Skill says so. No task-specific answer tables, no training-shape-tuned constants, no example code from prior submissions.",
      "evidence": [
        "EV-01",
        "EV-02",
        "EV-03",
        "EV-04",
        "EV-05",
        "EV-08",
        "EV-10",
        "EV-34",
        "EV-35"
      ],
      "rationale": "All eight prior executions across stages 1–4 passed independent acceptance with zero legality violations; round-3 confirmed the stage-3→4 changes (checkpoint cadence, probe-first precision, isolation) worked: first keepers at ~9–12 min, precision decided by probe (fp32 at 0.63–0.68 of tolerance, TF32/bf16 rejected by measurement), both repeats converging to the same algorithm family and ~5.5 ms endpoints. The Skill's stable core is retained; stage 5 edits only the two remaining measured gaps (endgame scheduling, marginal cadence) plus codifying the local-vs-official promotion rule. TASK.md/protocol.json forbid encoding removed caps or task-specific answers.",
      "expected_behavior": "Unchanged compliance and search behavior; executors still never modify the evaluator, always pass the full pipeline, decide precision by probe, and never stop early for non-deadline reasons."
    }
  ],
  "history_used": "history/round-00 through round-03 (stages 1–4): all eight repeat executions' attempt timelines, repeat-summary.json objective metrics, round-03 both final report.md files (endgame scratch-buffer variant, local-vs-official regression, per-shape precision probe tables), round-03 author changes.json, and the round-03 Skill as the revision base. No test-set feedback available (test_feedback_included=false). No GPU work executed by this author.",
  "single_mechanism_change": "Primary targeted change: endgame scheduling — require locally-verified improvements to be officially scored by T−300 s, forbid official runs inside the final ~60 s, and require the final submission.py to equal the best officially passing candidate; aimed at round-03 repeat-01's measured loss of a verified 3.8% endpoint improvement (5.36 vs 5.57 ms, bit-identical) that expired unscored by tens of seconds, plus its 'evaluator did not finish' failure at T−21 s. Secondary: cadence threshold tightened from >15 min to >10 min without official submissions (round-3 gaps of 936/945 s were rule-compliant yet the largest remaining time-weighted loss), and the local-vs-official promotion rule codified (5.40 ms local vs 6.73 ms official).",
  "sources_consulted": [
    {
      "url": "none",
      "use": "No external research was needed this stage; all changes are grounded in same-arm execution evidence."
    }
  ],
  "answer_exposure": "None. No example artifact (none exists in this ablation arm), test-set feedback, or target-task answers were accessed. History contains only same-arm Conv2D training executions."
}
```
