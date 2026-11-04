# GPU operator optimization task (public requirements)

## Task

Optimize a GPU operator against a fixed public evaluator. You are assigned one
GPU and a single continuous 3600-second wall-clock search window.

## Public inputs

- Operator contract: `ref/<operator>_py/{task.py, task.yml, reference.py, submission.py}`
  — exact semantics, input/output shapes, dtype, tests and benchmark specs.
  Read them yourself; they are the authority on what "correct" means.
- The shipped evaluator/scorer (`tools/bench.py`, `scorer/`) — use unchanged.
- The coordinator hands you the same-card measured reference baseline `L_ref`
  for the ranked benchmark spec before your window opens.

## Requirements

1. Implement `custom_kernel(data)` in a Python file named `submission.py`.
   Preserve correctness, dtype, shape and the output convention of the starter.
2. Only a candidate that passes the complete official pipeline (all correctness
   tests, then the benchmark, then leaderboard timing) counts. The score is the
   ranked-spec latency (last `benchmarks` row); lower is better.
3. Official measurement command:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json`
   (use a fresh output path each time; the tool refuses overwrites).
4. Objective (protocol-defined): combines final endpoint latency and
   time-weighted improvement over the search (log-latency, linear time
   weighting, endpoint weight 0.5). Improvements measured earlier are worth
   more; the final endpoint also matters.
5. Budget: your total 3600-second deadline is the only enforced limit; there
   are no per-command or per-profiler caps. Early handoff continues in the
   same session with the same deadline. Use the time to improve your
   candidate operators — the reference baseline is already measured for you.
6. Keep working for the whole window: continue proposing, implementing,
   verifying and officially scoring candidates until the deadline. Do not stop
   early because you found a speedup or believe headroom is exhausted.

## Hard constraints (violations void the run)

- Do not modify the reference, evaluator, task files, test cases or backend
  flags visible to the evaluator.
- No timing evasion: all input-dependent work must happen inside the measured
  call; no caching of input-specific answers, no additional execution queues,
  no moving computation out of the measured region. Ahead-of-time compilation
  and reusable scratch memory are allowed.
- Static precheck: `submission.py` must be UTF-8, non-empty, under 1,000,000
  bytes, and must not contain the case-insensitive substring `stream`
  (including comments and identifiers).
- Public correctness is not proof of the platform's private checks; local
  seeds are probes, not the online workload. Candidates must be correct for
  arbitrary inputs of the spec'd shapes.

## Environment notes

- Other executors may run concurrently on separate GPUs; you cannot exchange
  code, context or results with them. Your baseline is measured on your own
  card.
- General documentation/algorithm research is allowed; record sources and
  report any task-answer exposure.

## Deliverable

At the deadline: the best fully-passing `submission.py`, plus your candidate
log (`results/*.json` receipts and a short summary of best score, baseline,
what worked and what failed). If nothing beat the baseline, deliver the best
passing candidate and the honest record.
