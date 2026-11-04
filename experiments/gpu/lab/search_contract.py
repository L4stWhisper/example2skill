"""Measured public baseline and execution-budget contract, independent of Skill."""


def baseline_handoff(reference, latency_s):
    return {
        'status': 'passed', 'latency_s': latency_s,
        'latency_us': latency_s * 1e6,
        'measured_before_executor_budget': True,
        'requested_repeats': reference['requested_repeats'],
        'source': 'coordinator_full_reference_evaluation_on_current_gpu',
        'reference_submission_sha256': reference['submission_sha256'],
        'pipeline': ['test', 'benchmark', 'leaderboard'],
        'not_an_optimization_target': True,
    }


def search_contract(budget_seconds=3600):
    return f'''
REFERENCE / SEARCH BUDGET CONTRACT (coordinator infrastructure, not Skill advice)
Read tools/reference-baseline.json. The coordinator already measured reference
on this GPU through the full public scoring pipeline BEFORE your {budget_seconds}s clock.
Use this supplied number as the baseline; do not benchmark, optimize, or profile
the unchanged reference again. Reading reference for semantics and using it as
a correctness oracle on small bounded cases is allowed. Evaluator correctness
comparisons to reference are unchanged. The reference is not your deliverable.

Spend the search window implementing, validating, measuring and improving YOUR candidate
operator under the current read-only Skill. Submit meaningful changed candidates
promptly to the full public scorer. After correctness failure, obtain a small
reproducer, fix the candidate and resubmit; do not launch an unbounded reference
investigation. Preserve the best complete passing snapshot and keep searching.

Only the full {budget_seconds}s search deadline is enforced. There are NO coordinator-added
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

Internet access is allowed for official docs and general technical research.
Record search queries, URLs, purpose and any accidental answer exposure in
report.md or a research log. Do not search for or retrieve this benchmark's
solved submissions, the training exemplar, other experiment Skills/results,
or another Agent's code. General algorithm descriptions are allowed; an
existing task-specific solution is not. Report accidental exposure explicitly.
'''
