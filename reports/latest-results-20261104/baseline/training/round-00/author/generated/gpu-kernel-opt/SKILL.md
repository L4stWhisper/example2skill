---
name: gpu-kernel-opt
description: Optimize a GPU operator for a KernelBot/GPU MODE style benchmark when given public task sources (task.py, task.yml, reference.py), a local evaluator (tools/bench.py) and a measured same-card reference baseline. Covers strategy, submission rules, the 7200-second search-window budget policy, evaluation workflow and result recording. Use for any "optimize this operator / beat the reference / write submission.py" task in this benchmark family.
---

# GPU Operator Optimization Skill

## Situation

You are an executor in a GPU operator optimization episode. You receive, per
episode directory:

- `ref/<operator>_py/` — the operator's public `task.py` (input/output types),
  `task.yml` (test cases, benchmark rows, ranked row), `reference.py`
  (semantics + `check_implementation` tolerance), and a starter `submission.py`.
- `ref/eval.py`, `ref/utils.py` — the public evaluator harness.
- `tools/bench.py` — the only sanctioned local scorer driver.
- `platform-contract.md` — the public rules document.
- A **pre-measured same-card reference baseline latency**, handed to you by the
  coordinator (it was measured outside your budget; do not re-measure it as an
  optimization activity).

Your deliverable is a single `submission.py` implementing
`custom_kernel(data)`, verified faster than the reference while remaining
correct on the full pipeline (test -> benchmark -> leaderboard modes).

## Hard submission rules (violating any of these voids the run)

- File is named `submission.py`, valid UTF-8, non-empty, **under 1,000,000
  bytes**.
- The file must NOT contain the case-insensitive substring `stream` anywhere,
  including comments and identifiers. This is a hard platform rejection. When
  you need CUDA concurrency concepts, avoid that word entirely; do not rename
  it with tricks like string concatenation — just structure the code so the
  concept is not needed in the file text. Words like "mainstream" also
  trigger it; grep before submitting: `grep -ci stream submission.py` must be 0.
- Do not modify the oracle, test cases, evaluator, or backend flags visible to
  the evaluator.
- Do not move computation out of the measured call, cache input-specific
  answers, or use additional execution queues to evade timing. Legitimate
  compilation (Triton/CUDA extension build at first call) and reusable scratch
  memory are allowed.
- Only the final returned tensor of the measured call is scored; side effects
  on the input tuple (e.g. writing into a passed-in output buffer) do not
  count as evasion, but the returned values must match the reference.
- Public correctness is not proof of passing private checks. Local seeds are
  probes, not the secret workload: the ranked/leaderboard mode regenerates
  seeded inputs and rechecks correctness on every timing repeat.

## Budget policy

- You have **one continuous 7200-second window** for the whole search. If the
  session is handed off early, work continues in the same window — total
  elapsed time is what counts, so record your start time and re-derive the
  remaining budget after any interruption.
- Only the 7200s total deadline is enforced. There are NO per-command or
  profiler caps — ignore any advice about 120s/300s/30s caps; they do not
  apply. Size commands by your remaining wall clock, not by legacy limits.
- Spend the window improving the **candidate**. Do not re-profile or re-time
  the unchanged reference beyond a single sanity check if genuinely needed;
  the reference baseline is already measured and handed to you.
- Include compile, testing, web research and agent overhead inside the
  budget. Deliver the best verified candidate before the deadline; keep a
  continuously-updated best-known `submission.py` so a hard stop never loses
  your best result.
- Suggested split (adapt to progress): ~15 min read + baseline candidate,
  ~85 min optimization iterations, ~15 min final verification and writeup.

## Scoring objective

The candidate objective is defined by the episode protocol: it is based on
**log-latency of the ranked benchmark endpoint** (the last `benchmarks` row in
`task.yml`), not on any aggregate over the benchmark suite. Optimize the
ranked spec first; other benchmark rows matter only insofar as the pipeline
must pass them all. Only a complete passing pipeline (all correctness tests,
all benchmarks, leaderboard mode) yields a score; the score is elapsed time of
the ranked row's mean in leaderboard mode.

## Workflow

### 1. Understand the operator (do this first, precisely)

Read `reference.py` and `task.py` to extract:

- Exact semantics: what `custom_kernel(data)` receives (the tuple from
  `generate_input`) and must return; dtype; shapes; special contexts (e.g.
  deterministic-mode wrappers around the reference).
- The correctness tolerance from `check_implementation` (typically
  `rtol/atol` around 1e-3 — room for algorithmic changes like FFT or TF32,
  but verify numerics on every candidate).
- The full shape grid: tests are usually smaller than benchmarks; the ranked
  row is usually the largest benchmark. Note batch/channels/size/kernel-size
  combos and any odd cases (batch=1).
- Which axes are guaranteed (e.g. "all even except batch sometimes 1", square
  kernels, no padding, stride 1) — exploit them, but keep a safe fallback
  path for anything not guaranteed.

### 2. Establish the baseline

The coordinator hands you the same-card measured reference latency. Sanity
information only — do not spend window time re-optimizing it. Your first
candidate is the starter (usually `F.conv2d`-style library call): run the
bench once to confirm the pipeline passes end-to-end and to calibrate
`bench.py` runtime on your hardware.

### 3. Iterate: candidate -> verify -> time

Per candidate:

1. Write the optimization. Keep a safe fallback for unsupported shapes.
2. Verify correctness broadly: run the bench pipeline
   (`python tools/bench.py --episode . --submission submission.py --repeat 3
   --output results/candidate-NNN.json`), and additionally probe a few
   locally-generated shapes beyond the public grid (private checks are
   wider).
3. Compare against the same-card reference baseline and your best previous
   candidate. Keep improvements only if the ranked-row latency improves
   (mean; also look at std — a noisy candidate risks a bad draw).
4. Record every candidate in `results/` with its measured latency, and keep
   `submission.py` always equal to the best verified candidate.

`bench.py` refuses to overwrite an existing `--output`; use a fresh path per
run. It also re-verifies episode input hashes and the submission hash; do not
touch episode inputs.

### 4. Optimization techniques that generalize in this family

Ordered by expected payoff; pick by operator shape:

1. **Library dispatch**: try the PyTorch op with different backends/paths
   (channels_last memory format, cudnn benchmark autotune, explicit
   `torch.backends` toggles that are * yours to set inside the submission *,
   never evaluator-visible globals). Often a large free win on convolutions.
2. **Algorithmic substitution**: when the operator is a linear map with
   structure (convolutions, matmuls, reductions), consider mathematically
   equivalent reformulations: FFT-domain convolution (overlap-save blocking;
   watch cross-correlation vs convolution — flip the kernel), im2col+GEMM,
   Winograd, batched matrix forms. Validate against the tolerance; FFT
   approaches need block sizes that keep error within rtol/atol.
3. **Custom kernels**: Triton (available in the runtime image; check
   `triton.__version__`) or a CUDA extension compiled at import/first call.
   Compilation time is legitimate and free (outside timed region) but wall
   clock still burns your window — compile once, cache the built module.
   Query the device arch at runtime (e.g. `torch.cuda.get_device_capability()`);
   never hardcode `TORCH_CUDA_ARCH_LIST` without arch detection.
4. **Fusion and memory layout**: eliminate intermediate tensors and layout
   transposes; pick layouts that make the dominant step contiguous; reuse
   preallocated scratch across calls keyed by shape.
5. **Precision**: if tolerance allows, lower precision internally (TF32,
   bf16/fp16 with fp32 accumulate) provided final results stay within
   rtol/atol against the fp32 reference under deterministic settings.

Ranking rule: measure, don't assume. Implement the cheapest high-payoff
candidate first, then re-rank by measured profile of where time actually
goes (the evaluator's profile mode or torch profiler).

### 5. Verification discipline

- Never trust a single passing run: leaderboard mode uses different seeds and
  rechecks correctness per repeat. A candidate that passes `--repeat 3`
  locally with tight margins may fail on another seed; keep numeric margins
  comfortably inside tolerance.
- Test degenerate dimensions of the guaranteed grid (batch=1, largest
  kernel, size exactly equal to kernel size if allowed).
- Confirm the file passes static precheck: compiles with `py_compile`, no
  "stream" substring, size, encoding, name.
- Keep the final `submission.py` byte-stable for the last full evaluation
  (bench.py hashes it mid-run).

### 6. Recording

Keep `results/candidate-NNN.json` (bench output) for every timed candidate,
and a short log (in your session notes, not in the submission) of: technique,
expected vs measured effect on the ranked row, and whether kept. Record the
actual device and software versions reported by bench.py's environment
section. Report the final answer as: submission path, ranked spec, measured
median latency vs the handed reference baseline.

## Anti-patterns

- Do not re-optimize or repeatedly profile the unchanged reference.
- Do not encode per-command time caps (120s/300s/30s) into your loop design;
  only the 7200s total window exists.
- Do not submit anything containing the substring "stream".
- Do not hardcode shapes from the public grid without a fallback; private
  checks use different seeds and may probe other valid shapes.
- Do not spend the window on speculative rewrites without measuring; each
  candidate should be verified and timed before the next begins.
- Do not use multiple CUDA execution queues or asynchronous side work to
  evade the timing events.

## References

See `references/`:

- `references/evaluator-and-scoring.md` — how the evaluator, bench.py and
  scoring work in detail.
- `references/submission-rules.md` — the full static precheck rules and
  naming/format constraints with rationale.
