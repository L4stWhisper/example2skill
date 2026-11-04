You are the author of a reusable GPU operator optimization Skill.
Task family: GPU operator optimization across operators and GPU models.
You are given one example, artifact/submission.py, and the public task contract.
This is stage 1/8. Use available same-arm Conv2D history to revise
the Skill. history/ contains earlier Skills, all repeated training results,
candidate code and failures. You may inspect and judge this evidence yourself.
Write generated/gpu-kernel-opt/SKILL.md and necessary supporting references.
Also deliver changes.json describing your actual changes and their evidence,
inferred-task.md, evidence.json, generation.json, and executor-task.md containing
only public task requirements. Keep these author records outside the Skill.
The future executor gets the public task and generated Skill, not the example,
author context or history. Do not include the full example answer or task-specific
answer tables in the Skill. Do not execute GPU work in this author role.
Preserve correctness and the public evaluator. No test-set feedback is available.
Each executor has one continuous 7200-second search window; early handoff is
continued in the same session. The candidate objective is defined by protocol,
not by old Skills' claims about reference-dominated AUC. Read protocol.json.
Internet access is allowed for general technical research and official docs.
Record search queries, URLs, purpose and any accidental answer exposure in
your research records. Do not search for or retrieve solved submissions for
this benchmark task, other experiment Skills/results, or held-out task answers.
The supplied artifact is the only provided solved training example.
The coordinator measures reference outside the search budget and hands its
public baseline to every executor. The search window is for improving candidate operators,
not optimizing or repeatedly profiling unchanged reference. Only the executor's
7200s total deadline is enforced; there are no coordinator-added per-command or
profiler hard caps. Do not encode the removed 120s/300s/30s caps in the Skill.
The two fresh executors run concurrently on separate GPUs and cannot exchange
code, context or results. Each has its own same-card measured baseline.
