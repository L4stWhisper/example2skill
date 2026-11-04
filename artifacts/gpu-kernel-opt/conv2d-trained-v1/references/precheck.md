# Pre-submission checklist (GPU MODE snapshot)

Run every check on the exact file you intend to submit. A single `block` means
the snapshot (and the local scorer's precheck) rejects the file outright.

```bash
# 1. banned substring (case-insensitive), must print 0
grep -ci stream submission.py

# 2. size limit: must be > 0 and <= 1000000 bytes
wc -c submission.py

# 3. valid UTF-8 (no output = fine)
python3 -c "open('submission.py', encoding='utf-8').read()"

# 4. compiles
python3 -m py_compile submission.py

# 5. no hardcoded arch list (fatal on GPUs other than the one compiled for)
grep -n TORCH_CUDA_ARCH_LIST submission.py
# if present, ensure the code queries the device arch instead

# 6. entry point imports cleanly and handles the smallest public shape
python3 - <<'EOF'
import torch
from submission import custom_kernel
# B, C, H, K below are this snapshot's smallest public test shape —
# take them from the CURRENT task's tests: table, never from memory or
# from this file; a different snapshot has different shapes.
B, C, H, K = 1, 16, 32, 4
x = torch.randn(B, C, H, H, device="cuda", dtype=torch.float32)
w = torch.randn(C, C, K, K, device="cuda", dtype=torch.float32)
out = torch.empty(B, C, H - K + 1, H - K + 1, device="cuda", dtype=torch.float32)
r = custom_kernel((x, w, out))
ref = torch.nn.functional.conv2d(x, w)
# ^ replace with the task's reference formula when the operator differs
print("shape", tuple(r.shape), "ok", torch.allclose(r, ref, rtol=1e-3, atol=1e-3))
EOF
```

Then the only accepted evidence run:

```bash
python tools/bench.py --episode . --submission submission.py --repeat 3 \
    --output results/<new-tag>.json
# keep this JSON; report median_us/min_us/max_us and the environment block
```

Rules the checklist cannot check mechanically — audit by reading your own file:

- No caching of input-specific answers between calls (the leaderboard stage
  re-generates inputs and rechecks correctness; value-dependent state across
  calls fails there).
- No computation moved out of the timed call: everything needed for THIS
  input's answer happens inside `custom_kernel`.
- No extra execution queues; no changes to evaluator-visible backend flags
  (see numerics.md Rule 4a for the scoped-selection-first policy and the
  gray zone around transient flag flips).
- Ahead-of-time compilation at import time and reusable (input-value-free)
  scratch buffers are fine.
- Fallback paths must be correct for every documented legal input, and you
  should confirm the fast path is actually taken on the ranked shape (a
  silent fallback shows up as starter-level latency).

Re-read rule: every concrete constant in this file — the banned substring,
the byte limit, the smallest shape, the tolerance in step 6 — is a snapshot
default. Confirm each against the shipped `platform-contract.md`, `task.yml`
and scorer precheck source before relying on it; when they differ, the
snapshot wins.
