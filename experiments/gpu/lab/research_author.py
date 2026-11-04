"""Fair author input preparation for with/without Example2Skill arms."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'skills/example2skill/scripts'))
from prepare_episode import prepare
from training_history import collect_history


def author_request(arm,stage,stages=5,executor_seconds=3600):
    if arm not in ('example2skill','example_only','no_example'):
        raise ValueError('Unknown author arm')
    instruction=('Use meta-skill/SKILL.md to guide your work.\n' if arm in ('example2skill','no_example') else '')
    inputs=('No solved example or optimized artifact is provided in this ablation. '
            'Use the public task contract, your general knowledge, and this arm\'s own training feedback. '
            'Apply only the applicable parts of the unchanged meta Skill; do not invent artifact evidence, '
            'request a missing example, or retrieve earlier experimental Skills/solutions.\n'
            if arm=='no_example' else 'You are given one example, artifact/submission.py, and the public task contract.\n')
    # The control has the same example and task, but no paraphrase of M's method.
    task=f'''You are the author of a reusable GPU operator optimization Skill.
Task family: GPU operator optimization across operators and GPU models.
{inputs}\
{instruction}This is stage {stage}/{stages}. Use available same-arm Conv2D history to revise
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
Each executor has one continuous {executor_seconds}-second search window; early handoff is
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
{executor_seconds}s total deadline is enforced; there are no coordinator-added per-command or
profiler hard caps. Do not encode the removed 120s/300s/30s caps in the Skill.
The two fresh executors run concurrently on separate GPUs and cannot exchange
code, context or results. Each has its own same-card measured baseline.
'''
    return task


def prepare_author(manifest, output, arm, stage=1, training_root=None, repeats=5):
    if arm not in ('example2skill','example_only') or not 1<=stage<=5:
        raise ValueError('Invalid arm or stage')
    if stage>1 and training_root is None:raise ValueError('Completed same-arm history required')
    output=Path(output)
    prepare(Path(manifest),ROOT,output,'author',
            meta_skill=ROOT/'skills/example2skill' if arm=='example2skill' else None)
    task=author_request(arm,stage)
    if stage>1:
        collect_history(training_root,stage-1,output/'history',arm,'conv2d_v2',repeats)
    (output/'TASK.md').write_text(task,encoding='utf-8')
    protocol={'stage':stage,'stages':5,'arm':arm,'executor_seconds':3600,
              'executor_repeats_per_stage':repeats,'feedback':'all_prior_same_arm_training_only',
              'candidate_objective':'0.5 * mean_over_3600s(log(best_latency/reference)) + 0.5 * log(final_best_latency/reference)',
              'status':'draft_not_registered_or_executed'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    ep=json.loads((output/'episode.json').read_text(encoding='utf-8'))
    for p in output.rglob('*'):
        if p.is_file() and p.name!='episode.json':
            ep['files'][p.relative_to(output).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    (output/'episode.json').write_text(json.dumps(ep,indent=2),encoding='utf-8')
    if arm=='example_only' and (output/'meta-skill').exists():raise RuntimeError('Control contains M')
    return protocol
