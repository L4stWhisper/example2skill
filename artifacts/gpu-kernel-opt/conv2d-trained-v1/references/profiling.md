# Profiling and measurement recipes

What each kind of measurement is for, and how to take it without fooling
yourself. Companion to [evaluation.md](evaluation.md), which defines what
counts as evidence; this file is about attribution — finding out WHERE time
goes so you change the right thing.

## 1. Steady-state call latency (your optimization target)

The scorer times the steady-state call: inputs already generated, GPU warm,
L2 cleared before each measurement. Reproduce that locally before
attributing anything:

```python
import torch, time
# build data the way the task's generate_input does, then:
for _ in range(3):
    out = custom_kernel(data)          # warmup: plans, kernels, caches
torch.cuda.synchronize()
lat = []
for i in range(20):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = custom_kernel(data)
    torch.cuda.synchronize()
    lat.append((time.perf_counter() - t0) * 1e6)
print("first-5:", lat[:5]); print("min/median us:", min(lat), sorted(lat)[len(lat)//2])
```

- If call 1 is much slower than call 5, something is being planned/compiled
  inside the call (cuFFT plans, cuDNN heuristics, Triton JIT). That work
  must move to import time or an explicit warmup — but never become
  input-VALUE-dependent caching (shape-keyed is fine, value-keyed is not).
- Compare candidates on median, same session, interleaved. This number is
  for screening only; final selection is the official scorer run.
- To mimic the scorer more closely, clear L2 between iterations (write a
  large dummy buffer, as the evaluator does) — cold-L2 numbers are what the
  leaderboard records.

## 2. Per-op attribution with torch.profiler

Run the ranked shape through the profiler and read the self-CUDA-time
table:

```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        out = custom_kernel(data)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
```

What to do with the table:

- The top row is your optimization target. If it is an unexpected op — a
  `.contiguous()` copy, a dtype cast, a permute — the fix is structural
  (change the layout/dtype plan), not tuning.
- A cast (`to`, `copy_` between dtypes) ranking high means a precision plan
  leaked a wide dtype onto a big tensor — go back to
  [numerics.md](numerics.md) and confine the widening.
- Many tiny kernels with `self_cuda_time` each small but total large means
  launch-bound code — batch the calls or fuse into a custom kernel.
- CPU-side rows (aten ops with big self CPU time while GPU sits idle in
  gaps) mean host-bound dispatch — fewer, bigger calls.
- Record the table in your notes BEFORE and AFTER each structural change;
  the change is confirmed only when the attribution moved as predicted.

The evaluator itself has a profile mode if the snapshot ships it
(`--mode profile` style entry points); prefer it when present because it
uses the official input generation.

## 3. Custom-kernel timing

For Triton/CUDA extensions, do hyperlocal A/B with CUDA events and cache
state controlled:

- Warm the kernel (first call compiles), then time with
  `torch.cuda.Event(enable_timing=True)` pairs around ≥100 calls.
- Sweep one parameter at a time on a small grid; keep a table of
  parameter → median latency; the scorer-visible optimum can differ from
  your microbenchmark's, so confirm the chosen point with an official run.
- Remember compilation time counts against stage timeouts: import-time
  warmup must fit inside the compile budget (read the cap from this
  snapshot's task.yml / scorer config), and autotune-with-many-configs can
  blow it.

## 4. Attribution sanity checks

- Sum of attributed time ≈ wall time of the call. If not, you are missing
  gaps (dispatch, sync, allocator) — `prof.key_averages(group_by_input_shape
  =False)` plus the trace view (`prof.export_chrome_trace`) shows the gaps.
- A candidate measuring slower than your cost model predicted is a MODEL
  error until proven otherwise: find the missing term (hidden copy, wrong
  dtype, unbatched loop, non-contiguous access pattern in the dominant
  kernel).
- Never compare a profiled number from one session against a scorer number
  from another; profiles explain, scorers decide (see evaluation.md).

## 5. When hardware profilers are unavailable

Counter-based profilers (`ncu`-style) need elevated permissions
(`ERR_NVGPUCTRPERM` on locked-down hosts) and may be denied — plan for
that: your decision measurements must not depend on them. Substitute:

- **Isolated microbenchmarks**: reproduce just the suspect structure at
  toy size (one GEMM of the same aspect, one split-matmul, one transform
  of the same length) and measure it alone; this is also how you verify
  numerical behavior claims (subnormal flush, exactness) cheaply.
- **Same-shape ceiling probes**: time a library call doing the same
  dominant work on the same shapes (e.g. the GEMM the kernel is shaped
  like) to get a realistic denominator for "how close is my kernel to
  what this device sustains here".
- **Differential timing**: time candidate variants that differ in exactly
  one term (one extra pass, one layout change) — the delta IS that term's
  cost, no counters needed.

Report that attribution came from wall-clock differentials when counters
were unavailable — it changes how confident the numbers are.
