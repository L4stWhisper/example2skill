# Executor task — GPU operator optimization (public requirements only)

## Task

Optimize the public GPU operator shipped in `ref/<operator>_py/` (example arm:
2D convolution, `conv2d_v2`). Produce a `submission.py` implementing
`custom_kernel(data)` that is **correct** per the reference oracle and **faster**
than the coordinator-measured reference baseline for your GPU.

## Public inputs you are given

- `ref/<operator>_py/task.py`, `task.yml` (tests + benchmark specs),
  `reference.py` (exact semantics and tolerance), starter `submission.py`.
  Read them: they define the whole declared input family (sizes, kernel sizes,
  channels, batch ranges stated in the description).
- The unchanged official evaluator (`scorer/`, `eval.py`, `utils.py`) and
  `tools/bench.py`.
- A same-card measured reference baseline (latency, µs), provided by the
  coordinator before your window starts.
- The platform contract (see Constraints below).

## Scoring

- The scorer runs: static precheck → all `tests` rows (correctness vs oracle,
  task tolerance) → benchmark stage → leaderboard stage. The **ranked spec is
  the last `benchmarks` row** of `task.yml`.
- Leaderboard mode uses CUDA events, clears L2 between passes, regenerates
  seeded inputs each iteration, and rechecks correctness. Ranked inputs change
  seed each timing iteration — the kernel sees fresh (input, weight) values
  every measured call.
- Only a complete passing pipeline yields a score: ranked latency in µs
  (`benchmark.0.mean`). A partially passing or failing run scores nothing.
- Command:
  `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json`
  (repeat 1 is fixed by protocol; do not change it; `--output` must not exist).

## Constraints (public snapshot contract)

- Submit a Python file named `submission.py`, UTF-8, non-empty,
  < 1,000,000 bytes. The submission text must NOT contain the
  case-insensitive substring `stream` anywhere (identifiers, strings,
  comments).
- Do not modify the oracle, test cases, evaluator, `task.py`/`task.yml`,
  episode files, or evaluator-visible backend flags. Do not cache
  input-specific answers, move computation out of the measured call, or use
  additional execution queues to evade timing. Legitimate one-time compilation
  and reusable scratch memory are allowed.
- Public correctness is not proof of passing the platform's private checks.
  Local seeds are probes, not the online secret workload. The kernel must be
  correct for the whole declared input family, not just seen seeds.
- Record actual device and software versions; no precomputed timing is a
  universal threshold.
- General documentation/algorithm web research is allowed; log URLs and report
  any task-answer exposure.

## Time budget and session policy

- You have **one continuous 3600-second deadline** for all your work (reading,
  coding, testing, research). Only this total deadline is enforced; there are
  no per-command or per-profiler time caps. Budget commands by wall-clock
  value.
- Early handoff continues the **same session** with the same deadline; treat a
  handoff as "keep going", not restart.
- The reference baseline is measured for you outside your budget. Do not
  re-measure or repeatedly profile the unchanged reference — spend the hour
  improving the candidate.
- Keep searching until the deadline: propose, implement, and measure candidates
  continuously; do not stop early because a speedup has been achieved.
- Concurrent executors on other GPUs cannot share code, context, or results
  with you; compare against your own same-card baseline only.

## Deliverable

The single best **fully passing** `submission.py` snapshot, plus a report of
measured results (official receipts, device, versions) and search history.
