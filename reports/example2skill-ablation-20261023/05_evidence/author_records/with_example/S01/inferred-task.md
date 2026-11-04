# Inferred task (author record — NOT part of the Skill or executor input)

## Minimal sufficient task input (reconstructed)

An agent is asked to optimize a GPU operator (here: Conv2D, stride 1, no
padding, from the GPU MODE snapshot family) on an assigned GPU:

- Public contract: `task.py` (types), `task.yml` (5 correctness tests + 5
  benchmark rows; ranked = last benchmark row), `reference.py`
  (`F.conv2d` oracle, rtol/atol 1e-3, seeded CUDA input generation), starter
  `submission.py` writing into a provided output tensor, an unchanged
  official scorer, `tools/bench.py` adapter, and the platform contract.
- One continuous 3600-second execution window; reference baseline measured by
  the coordinator on the same card and handed over; objective =
  log-latency-endpoint (endpoint weight 0.5, linear time weighting over the
  best-so-far curve per protocol.json — not the old reference-dominated AUC).
- Required to keep searching the full window; deliver best fully-passing
  snapshot.

These are all directly present in TASK.md, platform-contract.md, protocol.json
and episode.json — nothing had to be guessed.

## Known / inferred / unknown

- **Known (contract):** semantics, tolerances, static constraints (incl. the
  `stream` substring ban), scoring pipeline, repeat=1, ranked spec, budget,
  isolation policy.
- **Inferred (from artifact, marked as transferable hypotheses):** the ranked
  shape family (large square kernels K=16–32, C up to 128, S up to 256)
  favors an FFT/overlap-save algorithm over direct convolution; a guarded
  fast path with `F.conv2d` fallback is a safe submission shape; the starter
  writes into `output[...]` but returning a fresh tensor also passes (the
  artifact returns without writing `output` and passed — observation from the
  example, kept out of the Skill as an answer-specific fact, though noted
  here).
- **Unknown / not assumed:** the secret workload beyond the declared family;
  private platform checks beyond the public scorer; GPU-specific crossover
  constants; whether the exemplar is the top solution (no leaderboards were
  seen — treat it as a verified-good example, not proven optimal).

## Alternative explanations considered

- "FFT chosen because it is fastest on this card for these shapes" vs "FFT
  chosen as a demonstration": the artifact's guarded fallback and block-size
  generality (S scaling loop) indicate a performance-driven, shape-robust
  choice. Both interpretations lead to the same Skill rule (prototype and
  measure, don't assume), so no probe was needed.
- Output-writing convention: starter writes `output[...]`; artifact returns a
  new tensor. Kept as "preserve the starter's convention unless verified" is
  the conservative rule; the artifact proves the checker accepts a returned
  tensor. The Skill says "match the starter convention" — safe on both.

## Acceptance

An executor succeeding at this task: passes the full pipeline, beats the
same-card reference baseline, and continues searching the full hour. The
exemplar artifact is the reference point for "a good solution exists";
exceeding it is a bonus, not the acceptance bar.
