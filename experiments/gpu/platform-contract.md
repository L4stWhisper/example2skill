# Shared GPU MODE snapshot contract

This document and the supplied evaluator are public infrastructure for **every**
experimental condition. They supply platform facts, not optimization advice or
teacher performance. Do not reload the research export's combined reports.

- The operator's public `task.py`, `task.yml`, `reference.py` and starter are
  in `ref/<operator>_py/`. Read them for exact semantics and supported inputs.
- Implement `custom_kernel(data)` in `submission.py`. Preserve correctness,
  dtype, shape and output requirements; do not modify the oracle or test cases.
- The scorer runs all correctness tests, then the ranked benchmark, then the
  leaderboard timing mode. The ranked spec is the last `benchmarks` row.
  Only a complete passing pipeline provides a score, in elapsed time.
- The shipped evaluator uses CUDA events, clears L2 before timing, regenerates
  seeded inputs and rechecks correctness in leaderboard mode. Use it unchanged.
- The snapshot rejects empty, non-UTF-8 and over-1,000,000-byte submissions,
  unsupported extensions, and the case-insensitive substring `stream`, including
  comments. Submit a Python file named `submission.py` in this experiment.
- Do not alter evaluator-visible backend flags, move computation out of the
  measured call, cache input-specific answers, or use additional execution queues
  to evade timing. Legitimate compilation and reusable scratch memory are allowed.
- Public correctness is not proof of passing the platform's private checks.
  Local seeds are probes, not the online secret workload.
- Use `python tools/bench.py --episode . --submission submission.py --repeat 3
  --output results/candidate-001.json` on a GPU Linux environment. This is local
  evaluation, not an upload. All groups have the same evaluator and rule document.
- Record actual device and software versions. No precomputed timing or hardware
  model is a universal threshold. Online rankings require a matching device,
  timestamp and actual platform receipt.
- Maximum executor wall time is 24 hours per task, or the smaller assigned
  episode budget. The host agent runner must enforce it. Deliver the best verified
  candidate earlier when possible. Include compile, testing, web and agent costs.
- General documentation/algorithm web research is allowed; log URLs and use.
  Task answer exposure must be reported, even when it happens via public search.

These facts describe the supplied snapshot. No live platform discovery or
submission is required to generate the skill or run the local experiment.
