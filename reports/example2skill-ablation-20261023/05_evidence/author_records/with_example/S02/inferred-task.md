# Inferred task (author analysis — not given to executors)

Reconstructed from the exemplar `artifact/submission.py`, the public contract
(`platform-contract.md`), the public task files (`ref/conv2d_py/`), and
`protocol.json`. Stage-2 revision; incorporates round-00 execution history.

## Minimal sufficient task input (X)

"Optimize the operator in `ref/conv2d_py/` (valid, stride-1, square-kernel 2D
convolution, fp32 CUDA, NCHW, C_out = C_in) so that `custom_kernel(data)` in
`submission.py` passes all official tests and minimizes ranked latency
(last `benchmarks` row: size 256, kernel 32, channels 128, batch 1) on the
assigned GPU, within one continuous 3600-second window, beating the
coordinator-provided same-card reference baseline. Only the evaluator shipped
in the snapshot may judge results."

Known / inferred / unknown:

- **Known (public):** semantics (`F.conv2d`, stride 1, no padding, tolerance
  1e-3), input family (even sizes/kernels/channels, batch may be 1), scorer
  pipeline, static constraints (size, UTF-8, `stream` substring ban), timing
  legality rules, 3600s window, precomputed reference baseline handoff,
  isolation from the concurrent executor.
- **Inferred:** the reference runs under `DeterministicContext`
  (`use_deterministic_algorithms(True)`, TF32 off), which makes the ranked
  shape pathologically slow (~3 s) — that is *why* a ~1000× speedup is
  available without precision tricks. TF32 itself is far outside tolerance
  (repeat-01 measured error/tolerance ratio 432 on the ranked shape), so
  precision cannot simply be traded for speed.
- **Unknown:** the online secret workload seeds (local seeds are probes);
  whether the platform's private checks differ from the public evaluator.

## Acceptance

Full official pipeline passes (all 5 tests, benchmark, leaderboard), and the
ranked latency beats the same-card baseline. The protocol objective is
`log-latency-endpoint` (endpoint weight 0.5, linear time weighting): both the
final latency and how early improvements land matter.

## What in the exemplar is decision vs. incident

- Decisions (transferable): overlap-save FFT regime choice for large K; guarded
  fast path + reference fallback; flipping the kernel (cross-correlation);
  NCHW-native spectrum layout; per-shape transform-size tuning by measurement.
- Incidents (do not canonize): `_BLOCK=64`, specific T-table values, exact
  guard thresholds, the bmm frequency-axis ordering.

## Stage-2 delta from execution evidence

Round-00 evidence (see evidence.json) shows the remaining losses are mostly
*time-to-first-passing-candidate* (994–1437 s, after failed starter
submissions), dead weight-spectrum caching (leaderboard regenerates weights
every iteration), and duplicate submissions — not algorithm selection. The
revised Skill targets those decision gaps.
