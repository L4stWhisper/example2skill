# GPU operator optimization task (public requirements only)

## Task

Optimize a GPU operator against a fixed public evaluator. For the assigned
operator you are given, under `ref/<operator>_py/`:

- `task.py` — input/output type definitions and spec format.
- `task.yml` — operator description, file list, public correctness `tests`
  and `benchmarks` rows (each: size, kernelsize, channels, batch, seed),
  and stage timeouts.
- `reference.py` — the reference implementation the checker compares against.
- `submission.py` — starter implementing `custom_kernel(data)`.

Implement `custom_kernel` in `submission.py` so that the ranked benchmark
latency (the last `benchmarks` row) is as low as possible while the full
evaluation pipeline passes.

## Semantics (per the operator's task.yml)

For the Conv2D operator: 2D convolution, no padding, stride 1. Input is a
tuple `(input_tensor, kernel, output)`; `input_tensor` has shape
`(batch, channels, height, width)`, `kernel` has shape
`(channels, channels, kernelsize, kernelsize)`. The output has shape
`(batch, channels, height-kernelsize+1, width-kernelsize+1)`. Sizes, kernel
sizes, channels and batch sizes vary across tests/benchmarks; kernel size and
channels are even numbers, batch may be 1. Correctness tolerance is
rtol=atol=1e-3 against the fp32 reference.

## Rules (from the shared platform snapshot)

- Preserve correctness, dtype, shape and the output convention of the starter:
  write into the provided `output` tensor and return it.
- Do not modify the reference, evaluator, task files or test cases. Use the
  shipped evaluator unchanged.
- The scorer runs all correctness tests, then the ranked benchmark, then
  leaderboard timing (CUDA events, L2 cleared before each measurement, seeded
  inputs regenerated, correctness rechecked). Only a complete passing pipeline
  produces a score.
- Static precheck: `submission.py` must be a non-empty UTF-8 Python file under
  1,000,000 bytes and must not contain the case-insensitive substring
  `stream`, including in comments.
- No timing evasion: all work for each input must happen inside the measured
  call; no caching of input-specific answers, no extra execution queues, no
  moving computation out of the measured region. Legitimate ahead-of-time
  compilation and reusable scratch memory are allowed.
- Public correctness is not proof of passing private checks; local seeds are
  probes, not the online workload. A candidate must be correct for arbitrary
  inputs of the spec'd shapes.
- Local evaluation command (GPU Linux):
  `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json`
  (use a new output path each run; the tool refuses overwrites).
- Record actual device and software versions in your report.

## Budget and objective

You have one continuous 3600-second wall-clock budget for the whole search,
starting when your session opens; if you hand off early, the session resumes
with the same deadline. The coordinator hands you the same-card measured
reference baseline `L_ref` before your window opens. The scored objective
combines the final endpoint latency and time-weighted improvement over the
search window, so a correct speedup measured early is worth more than the same
speedup found late.

Keep proposing, implementing, scoring and recording candidates until the
deadline; do not stop early because a speedup was found or because you believe
no headroom remains. Deliver the best fully-passing `submission.py` plus your
candidate log (results receipts and a short summary of what worked, what
failed, and why).
