# Submission rules and static precheck

The platform (KernelBot-style, per the local `gpumode_scorer.precheck`)
applies these checks before any evaluation. A "block" finding rejects the
submission outright.

## Blocking rules

| Rule | Check |
|------|-------|
| B1 | File is empty -> reject |
| B2 | File > 1,000,000 bytes -> reject (HTTP 413) |
| B3 | Not valid UTF-8 -> reject |
| B4 | Contains case-insensitive substring `stream` -> reject. This includes comments, docstrings, identifiers, and accidental words like "mainstream" or "upstream". |
| B5 | Extension not in {.py, .cu, .cuh, .cpp} -> reject |
| W1 | `py_compile` failure -> locally fatal (platform compile pass is optional but a non-compiling file can never pass the test stage) |
| W2 | Hardcoded `TORCH_CUDA_ARCH_LIST` without querying the device arch -> fatal on newer GPUs (sm mismatch, rc=209) |
| W3 | File name should be exactly `submission.py` (the board publishes the name) |

## Practical checklist before every submission

```bash
test -s submission.py                          # non-empty
wc -c submission.py                            # < 1000000 bytes
grep -ci stream submission.py                  # must print 0
python -m py_compile submission.py             # must succeed
```

## Rationale and gotchas

- The `stream` filter exists to prevent hiding work on side CUDA queues.
  Since it is a raw substring scan, any occurrence rejects the file — write
  docstrings that never mention it. Do not attempt to evade the filter (e.g.
  building the word at runtime); that is detection evasion and grounds for
  disqualification. The correct approach is to not use side queues at all.
- Architecture portability: query
  `torch.cuda.get_device_capability()` / build arch list from the actual
  device before any extension compile. A cubin built for the wrong arch fails
  to load (`cudaErrorNoKernelImageForDevice`, rc 209).
- Timing evasion (moving work outside the measured call, caching
  input-specific answers, precomputing on the sealed seeds) is prohibited
  and additionally fragile: leaderboard mode regenerates inputs with fresh
  seeds and rechecks correctness on every repeat.
- Legitimate and safe: compiling Triton/CUDA extensions at first call,
  allocating reusable scratch buffers, autotuning at compile time, using
  algorithmically equivalent reformulations within tolerance.
