# Inferred task (conv2d_v2, as seen by the author)

## Minimal sufficient task input

The executor is given a public GPU operator-optimization episode containing:

- `ref/conv2d_py/task.py`, `task.yml`, `reference.py`, `submission.py`, plus
  `eval.py`/`utils.py`: public semantics (2D convolution, stride 1, no padding,
  arbitrary even sizes/kernel sizes/channels, batch sometimes 1), the full
  `tests` and `benchmarks` spec tables, the checker tolerance and the starter
  implementation.
- An evaluator/scorer to use unchanged (`tools/bench.py` + `scorer/`).
- A measured same-card reference baseline `L_ref` handed over by the
  coordinator before the search window opens.
- One continuous 3600-second budget; early handoff continues in the same
  session; no per-command caps.
- The platform rule document (`platform-contract.md`): static precheck rules
  (UTF-8 `submission.py`, <1 MB, no case-insensitive substring `stream`),
  anti-timing-evasion rules, and the local-bench command.

## Known / inferred / unknown

- Known (public contract): operator semantics, shapes, tolerances, evaluator
  behavior, legality rules, objective definition (log-latency endpoint +
  linear-time-weighted improvement, endpoint weight 0.5, per protocol.json).
- Inferred (from round-00 execution evidence): executors can read and code
  correctly but tend to misallocate wall clock — late first scored attempt and
  long idle tails are the dominant objective loss on this task family.
- Unknown: the online secret workload seeds; private correctness checks beyond
  the public pipeline; how much of the round-00 idle was model/harness latency
  vs executor choice (we cannot distinguish, so the Skill targets the
  controllable part: submission cadence and explicit milestones).

## Acceptance

A complete passing official pipeline run (tests → benchmarks → leaderboard);
score is the ranked-row latency. Candidate objective per protocol, not legacy
AUC claims. The future executor receives only this public task input plus the
generated Skill — not the example, author context, or history.

## Capability scope

Skill covers any GPU operator task with a reference implementation, public
test/benchmark specs and a latency-based leaderboard scorer; conv2d_v2 is the
training instance. Cross-operator/cross-GPU generalization is unverified.
