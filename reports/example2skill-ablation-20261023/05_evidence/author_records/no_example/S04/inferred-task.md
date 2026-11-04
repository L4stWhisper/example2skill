# Inferred task (author's reconstruction analysis)

## Minimal sufficient public task

Given a GPU operator snapshot (currently Conv2D, family: arbitrary GPU operators
across GPU models), the executor must, within one continuous 3600-second
wall-clock window on an assigned GPU:

1. Read the public contract: `ref/<operator>_py/{task.py, task.yml, reference.py,
   submission.py}` and the platform contract.
2. Implement `custom_kernel(data)` in `submission.py`, preserving exact
   semantics, dtype, shape and output convention (write into the provided
   output buffer and return it).
3. Iterate candidates: verify correctness and measure latency with the shipped,
   unmodified scorer (`tools/bench.py --episode . --submission submission.py
   --repeat 1 --output results/candidate-NNN.json`), where only a fully passing
   pipeline (tests → benchmark → leaderboard) yields a score (median µs on the
   ranked spec, lower is better).
4. Continue improving until the 3600 s deadline; never stop early for having
   found a speedup. Early handoff continues in the same session/deadline.

## Known fields (from public contract + protocol.json)

- Objective: log-latency endpoint + linearly time-weighted improvement,
  endpoint weight 0.5. Lower is better.
- Reference baseline L_ref is measured by the coordinator outside the executor
  budget and handed over.
- Static precheck: UTF-8 `submission.py`, non-empty, <1,000,000 bytes, no
  case-insensitive substring `stream`.
- Legality: no timing evasion (no input-specific caching, no extra execution
  queues, no work moved out of the measured call); legitimate AOT compilation
  and reusable scratch memory allowed. Evaluator/reference/tests untouchable.
- Budget: only the executor's total 3600 s deadline is enforced; no per-command
  or per-profiler caps exist.
- Two fresh executors run concurrently on separate GPUs, no cross-communication;
  each has its own same-card measured baseline.
- General technical research allowed; answer exposure must be reported.

## Inferred fields

- The scorer's leaderboard mode (CUDA events, L2 cleared, seeded fresh inputs,
  correctness recheck) means informal local timings can diverge from official
  scores in both directions, and concurrent GPU work by the executor inflates
  official scores.
- Reference implementations in this family run under deterministic settings
  (TF32 off), making them far from the roofline and leaving large headroom for
  algorithm-class changes.

## Unknown / out of scope

- Private/online checks beyond the public pipeline (public correctness is not
  proof of them; local seeds are probes).
- Test-task operators beyond the training Conv2D; the Skill must stay
  operator- and device-generic.

## Acceptance

A submission counts only if the complete official pipeline passes; the
delivered artifact is the best fully-passing `submission.py` plus the receipts
log. The objective (protocol-defined) rewards early improvements and the final
endpoint.

## Anti-contamination check

The reconstructed task contains no algorithm answers, no shape-specific
constants from training solutions, no example code. Executor-task.md below is
the clean public version handed to future executors.
