# Evaluation and measurement protocol (GPU MODE snapshot)

One page: what the scorer does, what counts as evidence, how to compare
candidates. Platform facts here are snapshot facts, not verified statements
about the live online leaderboard — and every concrete constant named below
is a default YOU re-read from the shipped contract/task.yml/scorer of the
snapshot in front of you before relying on it.

## Pipeline

`tools/bench.py --episode . --submission S --repeat N --output results/T.json`
wraps the official scorer and refuses partial success:

1. **Static precheck** on the submission file (see `references/precheck.md`).
2. **test** stage — every row of the public `tests:` table, each in a fresh
   process, compared against the reference oracle. Any failure aborts.
3. **benchmark** stage — only the ranked row (last `benchmarks:` row); one
   obligatory correctness check, then repeated CUDA-event timing with L2
   cleared before every measurement; stops at a repeat cap (default 100),
   or when the mean's relative error is under a threshold (default 1%), or
   the stage's time cap (default 180 s in this snapshot family — read
   `task.yml`) hits.
4. **leaderboard** stage — ranked row again, but each repeat regenerates the
   input with a shifted seed over the previous iteration and rechecks
   correctness after timing. Stage cap typically larger (default 420 s
   here — again, read it).

Score = leaderboard `benchmark.0.mean` (ns); the local report converts to µs.
A candidate has a score only if ALL stages report `check: pass` — the wrapper
also rejects NaN/empty values and requires exactly one ranked row.

## What each stage catches

- test stage: semantic errors on the public shape grid (including batch=1 and
  the smallest sizes — the usual homes of edge bugs).
- benchmark stage: correctness on the ranked shape at one seed.
- leaderboard stage: correctness under seed drift and cross-call state bugs
  (fresh inputs + recheck after every timed call), plus the timing that
  actually counts.

A candidate that passes test+benchmark but fails leaderboard is almost always
carrying input-value-dependent state across calls or a tolerance cliff — hunt
those two first.

## Comparison protocol

- Same GPU, same session, same scorer invocation for every candidate you
  compare; interleave baseline/candidate runs when the GPU may be contended.
- Report `median_us` with `min_us`/`max_us` from the same JSON; never compare
  your best run to the baseline's median.
- Two candidates within each other's spread are tied: prefer the simpler one
  (fewer moving parts, less compile time, wider fallback coverage).
- Keep every passing candidate's file plus its bench JSON (`results/` naming:
  `cand-001.py` / `cand-001.json`), so regressions never lose a verified best.
- Record device name/UUID, driver, torch/CUDA/Triton versions (the bench
  report captures them) — numbers without this context are not comparable
  evidence, and no historical number from another GPU is a threshold.

## Calibrating your result: how fast is "good" here?

Your own baseline and candidates give you ratios, but not whether the
result is near the achievable frontier for this operator on this GPU. Two
calibration moves that cost little:

- **Cross-check arithmetic against the device ceiling.** Compute the ranked
  shape's minimal FLOPs (the exact math the reference performs, once) and
  divide by the device's realistic sustained rate for the dtype your
  candidate uses (measure a same-shaped library GEMM rather than trusting
  peak specs; utilization on tall-skinny or small-N shapes can be far below
  peak). If your candidate sits at a few percent of that ceiling, the gap
  is an optimization target list, not a verdict; if it sits near the
  ceiling, further tuning of THIS candidate is saturated and only a
  different algorithm family moves the number.
- **Beware the wrong denominator.** The reference oracle path (deterministic
  settings on) can be orders of magnitude slower than the library's default
  path for the same op. A large speedup vs the oracle is expected and says
  little; ratios vs the oracle do not bound what the best legal submission
  achieves. Any externally supplied "control" or baseline timing is only
  meaningful if it was measured with this scorer, this environment, this
  device — check the environment block of its report before treating it as
  a comparable number, and never import numbers from a different GPU or
  session as thresholds (the platform contract states this explicitly).

## Known limits of the local tool

- It does not simulate the platform's private/secret checks; public pass is
  necessary, not sufficient. Keep tolerance margin and handle every input the
  task documents as legal.
- It does not enforce the 24h agent wall budget — you manage that (reserve
  the last hour for final verification + reporting).
- `--repeat` is your chosen number of full-pipeline repetitions (3 is a good
  default; raise it if the spread swamps a candidate difference).
