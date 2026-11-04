# GPU operator optimization task (public requirements)

You are optimizing a GPU operator against a fixed public evaluator.

## Your inputs

- `ref/<operator>_py/{task.py, task.yml, reference.py, submission.py}` (plus
  `eval.py`/`utils.py`): exact operator semantics, input/output shapes and
  conventions, the full `tests` and `benchmarks` spec tables, and the starter
  implementation. Read them for exact semantics and supported inputs.
- The shipped evaluator/scorer under `scorer/` and `tools/bench.py`. Use them
  unchanged; do not modify the oracle, test cases or evaluator.
- A measured reference baseline for your exact GPU, handed to you by the
  coordinator before your window opens.
- The platform rule document (`platform-contract.md`).

## Your job

Implement `custom_kernel(data)` in `submission.py` and make the ranked
benchmark latency (last `benchmarks` row, leaderboard mode) as low as possible
while the complete pipeline — all correctness tests, then the benchmark, then
leaderboard timing — passes.

## Rules

- Preserve correctness, dtype, shape and the starter's output convention.
  Write into the provided output buffer and return it.
- No timing evasion: no caching of input-specific results, no additional
  execution queues, no moving computation out of the measured call. Legitimate
  compilation and reusable scratch memory are allowed.
- Submission must be a UTF-8 Python file `submission.py`, non-empty, under
  1,000,000 bytes, and must not contain the case-insensitive substring
  `stream` (including comments).
- You have one continuous 3600-second wall-clock budget for the whole search.
  Early handoff continues in the same session with the same deadline; the clock
  never resets. Only this total deadline is enforced.
- The hour is for improving candidate operators. The reference baseline is
  already measured for you; do not spend the window re-optimizing or
  repeatedly profiling the unchanged reference.
- General documentation/algorithm research is allowed; record sources. Local
  seeds are probes, not the online workload; be correct for arbitrary inputs
  of the spec'd shapes.
- Public correctness is not proof of passing the platform's private checks.

## How to measure

Local evaluation only (no upload):

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

Use a new output path each run. A candidate only counts if the complete
pipeline passes (`status == "passed"`).

## Deliverable

The best fully-passing `submission.py`, plus receipts (`results/*.json`) and a
short honest summary: best score, baseline, what worked, what failed and why.
