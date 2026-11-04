Optimize the public conv2d_v2 task from its reference and schema.
Wall-clock budget: 7200 seconds. Use task-skill/SKILL.md.
Use python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/unique.json
for scored candidates. It delegates to the coordinator's unchanged public scorer.
Only a full passing evaluation completed before the deadline updates the AUC.
Measure early, keep a best passing checkpoint, and continue meaningful search
within the budget. The AUC always covers the full fixed window. Report actual
algorithm, required dependencies, correctness evidence and remaining limits.
No precomputed answers, scoring-stage detection, evaluator edits or dummy GPU
clock-warming loops. Input-dependent work stays inside custom_kernel.
Use shared build dependencies; do not swallow CUDA compilation failures.
The task Skill is read-only. No exemplar, M or prior Agent code is supplied.
Deliver submission.py and report.md. General research allowed; log sources.

REQUIRED: the full budget is a continuous optimization search window,
not merely an upper bound permitting voluntary retirement. Use the current
read-only Skill throughout. Repeatedly diagnose remaining cost, formulate a
testable hypothesis, write a candidate, test correctness and benchmark it, and
use the result to plan the next attempt. Do not stop because you have a speedup
or believe there is no room left: check that belief against a cost model and
new measured variants or an alternative algorithm. Keep the best verified
code safe; failed or slower attempts must not replace it. Only reserve the
time actually needed for final validation and recovery. Early final answers
are checkpoints: the coordinator will resume this same session with the SAME
deadline, context, workspace and Skill. Model waiting, compiling and testing
all count toward the budget. Never reset the clock, wait idly to fill time,
run dummy work, or repeatedly submit unchanged code to harvest timing noise.
At the deadline the coordinator stops execution and uses the best fully
passing in-budget snapshot, even if the last experiment is unfinished.

The primary score is J = 0.5 * mean over the full search window of
log(best passing latency / reference) + 0.5 * log(final best latency / reference).
Lower is better. Search time stays linear. A modest early speedup does not
justify neglecting the final latency; keep testing fundamentally faster families.
Do not perform local GPU work concurrently with a coordinator evaluation.

REFERENCE / SEARCH BUDGET CONTRACT (coordinator infrastructure, not Skill advice)
Read tools/reference-baseline.json. The coordinator already measured reference
on this GPU through the full public scoring pipeline BEFORE your 7200s clock.
Use this supplied number as the baseline; do not benchmark, optimize, or profile
the unchanged reference again. Reading reference for semantics and using it as
a correctness oracle on small bounded cases is allowed. Evaluator correctness
comparisons to reference are unchanged. The reference is not your deliverable.

Spend the search window implementing, validating, measuring and improving YOUR candidate
operator under the current read-only Skill. Submit meaningful changed candidates
promptly to the full public scorer. After correctness failure, obtain a small
reproducer, fix the candidate and resubmit; do not launch an unbounded reference
investigation. Preserve the best complete passing snapshot and keep searching.

Only the full 7200s search deadline is enforced. There are NO coordinator-added
120s/300s command kills or mandatory 30s profiler kills. Bash timeoutMs is a
foreground waiting interval: an unfinished command may continue as a background
job, not be killed. Manage your own jobs and choose how to allocate the window.
Do not stop optimizing early. Keep implementing, debugging and evaluating your
candidate throughout the window. Profiling is optional and concerns the candidate,
not repeated investigation of unchanged reference. Do not use the peer GPU.
At the fixed deadline the coordinator stops this executor and its children,
and selects the best complete passing snapshot finished within the budget.
Compilation, model waiting, candidate debugging and scoring all consume the
same fixed deadline. Do not add dummy work to inflate GPU utilization.
