# Scoring and measurement details

## The scorer pipeline

`tools/bench.py` is a strict wrapper around the official snapshot scorer
(`scorer/gpumode_scorer/`). For one `--repeat` it performs:

1. **Static precheck** of the submission: UTF-8, non-empty, ≤ 1,000,000 bytes,
   allowed extension, no case-insensitive `stream` substring anywhere in the
   file. Any violation aborts before any timing.
2. **Episode input hash verification** — all `episode.json` files must be
   unmodified. Do not touch `ref/`, `scorer/`, `episode.json`, `task.yml`,
   etc.
3. **`test` stage**: all rows of `tests` in `task.yml`, compared to the
   reference oracle with the task's tolerance.
4. **`benchmark` stage**: benchmark rows, timed.
5. **`leaderboard` stage**: the ranked spec (last `benchmarks` row),
   CUDA-event timing with L2 cleared between passes, seeded inputs
   regenerated, correctness rechecked in leaderboard mode.

Only if every stage passes is a score extracted: `benchmark.0.mean` (ns)
converted to µs. The wrapper refuses partial pipelines, NaNs, and `--all`
modes. A failed run writes a JSON receipt with the failure stage — read it;
it is your cheapest diagnostic.

## The command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

- `--output` must not already exist; use a new evidence path per run.
- The current protocol fixes `--repeat 1` (one full scoring pass per
  candidate). Do not change it.
- The scorer driver sets CUDA visibility from `--device`; on the executor host
  the coordinator assigns the GPU, so do not override it.
- `--secret-seed` exists for probe experiments; the real ranked seed is the
  task's own — never assume your probe seed is the scored one.

## Reading the receipt

`status` must be `"passed"`. `median_us` (equal to the single sample under
repeat 1) is the candidate's latency. `runs[i].stages` shows per-stage check
status; a `test` stage failure lists which spec failed — match it against
your guard conditions. `environment` records torch/CUDA/cudnn/triton
versions and `nvidia-smi` output — include these when reporting results, and
use them to sanity-check that you are on the assigned GPU.

## Measurement hygiene

- Single-run latencies are noisy (clocks, thermals, contention). Treat
  differences under ~5% as ties; keep the simpler candidate on ties.
- The L2-clear and input regeneration in leaderboard mode mean cross-candidate
  input caching gains nothing — every call must compute the answer for the
  input it is given.
- For coarse triage between two candidates you may time a few calls yourself
  with `torch.cuda.Event`, but accept/reject decisions come from the official
  command only.
