# Inferred task (public-contract reconstruction)

This arm provides no solved artifact (`artifact_visible: false`). The task input
is therefore reconstructed purely from the public contract (platform-contract.md,
protocol.json, episode.json, ref/, scorer/). This is round-00 / stage 1 of 5:
no same-arm training history exists yet, so no history-derived revisions were
possible; the Skill is the first version derived from the contract plus general
domain knowledge.

## What the executor is asked to do (minimal sufficient task input)

Optimize a GPU operator implementation so that the ranked-benchmark latency,
as measured by the fixed public evaluator, is as low as possible, while every
correctness stage still passes.

Known/derived facts about the training instance (conv2d_v2):

- Implement `custom_kernel(data)` in `submission.py`; `data` is
  `(input[B,C,H,W] fp32 cuda, kernel[C,C,K,K] fp32 cuda, output[B,C,H-K+1,W-K+1] fp32 cuda)`.
- Semantics: `F.conv2d(input, kernel, stride=1, padding=0)`; starter writes into
  the provided `output` tensor and returns it.
- Tolerance vs reference: rtol=atol=1e-3 (make_match_reference in reference.py).
- Public tests: 5 small specs; benchmarks: 5 specs; ranked row = last
  benchmarks row (size=256, K=32, C=128, B=1 for the shipped task.yml).
- Shapes: all even except batch (can be 1); no padding/stride variation.
- Static constraints: UTF-8, non-empty, <1 MB, no case-insensitive `stream`
  substring anywhere in the file.
- Evaluation: test → benchmark → leaderboard; CUDA events, L2 cleared, seeded
  input regeneration, correctness recheck in leaderboard mode. Score =
  `benchmark.0.mean` (ns → µs) of the ranked row, only for fully passing runs.
- Budget: one continuous 3600 s window per executor (session-resumed on early
  handoff, same deadline). Two executors run concurrently on separate GPUs with
  own measured same-card reference baselines handed to them.

## Unknowns / open questions

- Whether writing into the provided `output` buffer is required (checker only
  compares the returned tensor; starter's write is an implementation choice).
  The Skill recommends matching the starter convention to be safe.
- Hidden/private workload beyond public seeds — public seeds are probes only.
- Exact GPU model per executor (two physical UUIDs; SM clock planned 900 MHz);
  no latency thresholds from other cards transfer.

## Objective (from protocol.json, not from any old Skill)

`log-latency-endpoint` objective: endpoint weight 0.5, linear time weighting,
executor window T=3600 s. The candidate objective is defined by the protocol;
older Skills' claims about reference-dominated AUC do not apply.

## What the Skill must accomplish

Guide the executor to: continuously hypothesize → implement → officially verify
→ record, for the full hour; protect correctness and legality; avoid wasted
budget on reference re-profiling, timing-noise fishing, and precheck failures;
and deliver the best fully-passing candidate at the deadline.
