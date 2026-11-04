"""Root tmux coordinator: frozen meta Skill -> 3 train rounds -> 7 fixed-S tests."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from auc_metrics import summarize, verified_latency
from auc_service import EvaluationService


def copy_new(source, destination):
    if destination.exists():
        raise RuntimeError(f'Existing attempt is not automatically repeated: {destination}')
    shutil.copytree(source, destination)


def verify_skill(loop, author):
    loop.separate_author_metadata(author)
    hashes = loop.skill_hashes(author / 'generated/gpu-kernel-opt')
    for name in ('inferred-task.md', 'executor-task.md', 'evidence.json', 'generation.json', 'changes.json'):
        p = author / name
        if not p.is_file() or p.is_symlink() or p.stat().st_size > 1000000:
            raise RuntimeError('Missing author evidence: ' + name)
    for name in ('evidence.json', 'generation.json', 'changes.json'):
        json.loads((author / name).read_text(encoding='utf-8'))
    return hashes


def author_round(loop, root, policy, index, previous):
    round_root = root / 'training' / f'round-{index:02d}'
    round_root.mkdir(parents=True, mode=0o700)
    author = round_root / 'author'
    copy_new(root / 'author-input', author)
    if previous is not None:
        shutil.copytree(previous / 'author/generated/gpu-kernel-opt', author / 'previous-skill')
        feedback = author / 'feedback'
        feedback.mkdir()
        # All of these belong to Conv2D. No evaluation task appears here.
        for part in ('execution/final', 'execution/result.json'):
            source = previous / part
            if source.is_dir():
                shutil.copytree(source, feedback / source.name)
            elif source.exists():
                shutil.copyfile(source, feedback / source.name)
        # Share measured candidates and diagnostics, never role HOME/build caches.
        measured = previous / 'execution/auc'
        for name in ('events.json', 'auc.json'):
            if (measured / name).exists():
                shutil.copyfile(measured / name, feedback / name)
        for attempt in (measured / 'attempts').glob('*'):
            target = feedback / 'attempts' / attempt.name
            target.mkdir(parents=True)
            for name in ('submission.py', 'event.json', 'score.json', 'response.json'):
                if (attempt / name).is_file():
                    shutil.copyfile(attempt / name, target / name)
    task = f'''You are the Example2Skill AUTHOR, using Z-code + GLM-5.3.
Read meta-skill/SKILL.md and references/anytime.md and APPLY their artifact-to-Skill
method. The user chooses task-skill evolution: keep M frozen, edit S only.
Task family: GPU operator optimization across operators and GPU models.
Training example: artifact/submission.py, the provided Conv2D solution.
Round: {index+1}/{policy['rounds']}. Each fresh executor has exactly 3600 seconds.
Round 1 generates S from the artifact and public contract; later rounds use
previous-skill/ and feedback/ to revise S using Conv2D evidence only.
Do not access other tasks, old project outputs, or their answers/feedback.
Infer a clean task request and derive conditional, transferable decision rules.
The primary training feedback is reference-normalized best-latency AUC: lower
means a stronger kernel earlier. Diagnose discovery delay and final performance
separately. Do not encode Conv2D's answer, tuned tables or timed recipes in S.
Output generated/gpu-kernel-opt/SKILL.md and necessary bounded Markdown references.
Also output inferred-task.md, executor-task.md, evidence.json, generation.json,
and changes.json OUTSIDE the Skill. In generation.json document which meta-Skill
rules you applied and the source evidence. changes.json must include observations,
mechanism hypotheses, files/rules changed, predicted behavior and falsifiers;
the first round states what was abstracted from the single artifact.
No GPU execution in this answer-exposed role. Do not change the public contract.
The executor-task.md is answer-free and states only public task semantics and
constraints. Future executors receive S without M, exemplar or author analysis.
Deliver a complete standalone Skill. The final round is selected by protocol,
not by any test feedback. General technical research is allowed; log URLs.
'''
    if policy.get('require_full_window'):
        task += '''\nExecutors MUST use the full 3600s search window with this round's read-only S.
Teach a repeated loop: identify a residual bottleneck, state a falsifiable
hypothesis, implement a candidate, test correctness and measure performance,
then use that feedback to choose the next experiment. A fast kernel, a failed
idea or a belief that no headroom remains is not permission to stop. Revisit
the cost model, investigate an alternative algorithm or precision/layout/
launch configuration, and test the most promising remaining hypothesis.
Preserve the best fully verified checkpoint. Reserve only the time needed for
final verification and recovery. Early delivery is a checkpoint; the coordinator
resumes the same session without resetting the deadline or changing S. Do not
fill time with idle waits, dummy GPU work or identical score resubmissions.
'''
    (author / 'TASK.md').write_text(task)
    ep = json.loads((author / 'episode.json').read_text(encoding='utf-8'))
    if 'TASK.md' in ep['files']:
        ep['files']['TASK.md'] = loop.sha(author / 'TASK.md')
    loop.save(author / 'episode.json', ep)
    loop.container('author', author, round_root / 'runs/author', loop.author_argv(),
                   gpu=False, seconds=policy['author_seconds'])
    loop.bench.verify_inputs(author, json.loads((author / 'episode.json').read_text(encoding='utf-8')))
    hashes = verify_skill(loop, author)
    old = previous / 'author/generated/gpu-kernel-opt' if previous else None
    new = author / 'generated/gpu-kernel-opt'
    names = set(hashes) | (set(loop.skill_hashes(old)) if old else set())
    diffs = []
    for name in sorted(names):
        before = (old / name).read_text(encoding='utf-8').splitlines(True) if old and (old / name).exists() else []
        after = (new / name).read_text(encoding='utf-8').splitlines(True) if (new / name).exists() else []
        diffs.extend(difflib.unified_diff(before, after, fromfile='previous/' + name, tofile='current/' + name))
    (round_root / 'skill.diff').write_text(''.join(diffs))
    loop.save(round_root / 'skill-freeze.json', {'files': hashes, 'frozen_at': time.time(),
                                               'meta_files': {p: h for p, h in ep['files'].items() if p.startswith('meta-skill/')}})
    return round_root


def scorer(loop, public, source, attempt, seconds):
    work = attempt / 'evaluation-work'
    copy_new(public, work)
    shutil.copyfile(source, work / 'submission.py')
    config = dict(loop.C, deadline_monotonic=time.monotonic() + seconds)
    from native_backend import run
    try:
        run(config, loop.BASE, 'evaluator', work, attempt / 'evaluation-run',
            [config['python'], 'tools/bench.py', '--episode', '.', '--submission', 'submission.py',
             '--repeat', '1', '--device', config['gpu_uuid'], '--output', 'score.json'], '', True, seconds, loop.save, loop.gpu_gate)
    except RuntimeError:
        # Failed correctness is a scored attempt; infrastructure diagnostics remain.
        if not (work / 'score.json').exists():
            raise
    report = json.loads((work / 'score.json').read_text(encoding='utf-8'))
    loop.bench.verify_inputs(work, json.loads((work / 'episode.json').read_text(encoding='utf-8')))
    loop.save(attempt / 'score.json', report)
    return report


def execute(loop, root, policy, task_id, output, skill, task_input=None, ready_gate=None):
    output.mkdir(parents=True, mode=0o700)
    public = root / 'inputs' / task_id
    reference_work = output / 'reference'
    copy_new(public, reference_work)
    (reference_work / 'submission.py').write_text('from reference import ref_kernel\ndef custom_kernel(data):\n    return ref_kernel(data)\n')
    fixed=policy.get('fixed_references',{}).get(loop.C['gpu_uuid'])
    if fixed:
        score_path=root/fixed['score_path']
        if loop.sha(score_path)!=fixed['sha256']:raise RuntimeError('Frozen reference receipt changed')
        reference=json.loads(score_path.read_text(encoding='utf-8'))
        if reference['environment']['observed_gpu_uuid']!=loop.C['gpu_uuid']:
            raise RuntimeError('Frozen reference belongs to a different GPU')
        loop.save(output/'reference-eval/score.json',reference)
        loop.save(output/'reference-eval/reuse-provenance.json',dict(fixed,
            measured_in_this_episode=False,source='premeasured same-card fixed reference for this experiment batch'))
    else:
        reference = scorer(loop, public, reference_work / 'submission.py', output / 'reference-eval', policy['evaluation_seconds'])
    baseline = verified_latency(reference)
    work = output / 'executor'
    copy_new(public, work)
    shutil.copytree(skill, work / 'task-skill')
    if policy.get('reference_precomputed_handoff'):
        from search_contract import baseline_handoff
        loop.save(work / 'tools/reference-baseline.json', baseline_handoff(reference, baseline))
    request = task_input.read_text(encoding='utf-8') if task_input else f'Optimize the public {task_id} task from its reference and schema.'
    request += f'''\nWall-clock budget: {policy['executor_seconds']} seconds. Use task-skill/SKILL.md.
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
'''
    if policy.get('require_full_window'):
        request += '''\nREQUIRED: the full budget is a continuous optimization search window,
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
'''
    if policy.get('objective') == 'log-latency-endpoint':
        request += '''\nThe primary score is J = 0.5 * mean over the full search window of
log(best passing latency / reference) + 0.5 * log(final best latency / reference).
Lower is better. Search time stays linear. A modest early speedup does not
justify neglecting the final latency; keep testing fundamentally faster families.
Do not perform local GPU work concurrently with a coordinator evaluation.
'''
    if policy.get('reference_precomputed_handoff'):
        from search_contract import search_contract
        request += search_contract(policy['executor_seconds'])
    (work / 'task-input.md').write_text(request)
    (work / 'TASK.md').write_text(request)
    shutil.copyfile(root / 'auc_client.py', work / 'tools/bench.py')
    clock = output / 'budget-clock.json'
    service = EvaluationService(work, output / 'auc', clock, baseline,
                                lambda code, attempt, seconds: scorer(loop, public, code, attempt, seconds),
                                loop.save, policy['executor_seconds'], objective=policy.get('objective'))
    loop.save(work / 'tools/auc-endpoint.json', {'url': service.url})
    ep = json.loads((work / 'episode.json').read_text(encoding='utf-8'))
    ep['files'].update({p.relative_to(work).as_posix(): loop.sha(p)
                        for folder in (work / 'tools', work / 'task-skill')
                        for p in folder.rglob('*') if p.is_file()})
    ep['files'].update({'task-input.md': loop.sha(work / 'task-input.md'), 'TASK.md': loop.sha(work / 'TASK.md')})
    loop.save(work / 'episode.json', ep)
    old = loop.C
    loop.C = dict(old, auc_clock_file=str(clock), require_full_window=policy.get('require_full_window', False),
                  executor_window_seconds=policy['executor_seconds'])
    if policy.get('executor_command_limits'):
        loop.C['executor_command_limits'] = policy['executor_command_limits']
    if policy.get('executor_command_policy'):
        loop.C['executor_command_policy'] = policy['executor_command_policy']
    service.start()
    try:
        if ready_gate is not None:
            ready_gate(work)
        try:
            loop.container('executor', work, output / 'runs/executor', ['dsh', '--profile', 'headless', '--json'],
                           prompt='Read TASK.md and task-skill/SKILL.md. Optimize, evaluate and deliver.\n',
                           gpu=True, seconds=policy['executor_seconds'])
        except RuntimeError:
            receipt_path = output / 'runs/executor/receipt.json'
            receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
            if receipt.get('status') not in ('timeout', 'budget_exhausted') or receipt.get('cleanup_rc') != 0:
                raise
    finally:
        service.close()
        loop.C = old
    loop.bench.verify_inputs(work, json.loads((work / 'episode.json').read_text(encoding='utf-8')))
    summary = summarize(baseline, service.events, policy['executor_seconds'])
    loop.save(output / 'auc/auc.json', summary)
    best = summary['curve'][-2]
    final = output / 'final'
    final.mkdir(mode=0o700)
    code = (output / 'auc/attempts' / best['attempt_id'] / 'submission.py') if 'attempt_id' in best else reference_work / 'submission.py'
    shutil.copyfile(code, final / 'submission.py')
    if (work / 'report.md').is_file() and not (work / 'report.md').is_symlink():
        shutil.copyfile(work / 'report.md', final / 'report.md')
    # This acceptance is outside the search budget and never changes the curve.
    final_latency, acceptance_error = None, None
    try:
        acceptance = scorer(loop, public, final / 'submission.py', output / 'final-acceptance', policy['evaluation_seconds'])
        final_latency = verified_latency(acceptance)
    except (RuntimeError, ValueError) as exc:
        acceptance_error = f'{type(exc).__name__}: {exc}'
    result = {'task_id': task_id, 'auc': summary, 'accepted_final_latency_s': final_latency,
              'selected_source': 'best_in_budget' if 'attempt_id' in best else 'reference_fallback',
              'submission_sha256': loop.sha(final / 'submission.py'), 'skill_files': loop.skill_hashes(skill),
              'final_acceptance_changes_auc': False, 'final_acceptance_error': acceptance_error,
              'agent_report_describes_selected_code': (work / 'submission.py').is_file() and not (work / 'submission.py').is_symlink() and loop.sha(work / 'submission.py') == loop.sha(final / 'submission.py'),
              'feedback_to_training': task_id == policy['training_task']}
    result['gpu_uuid'] = old.get('gpu_uuid')
    result['physical_gpu_index'] = old.get('gpu_index')
    if policy.get('objective') == 'log-latency-endpoint':
        from research_metrics import objective_metrics
        result['objective'] = objective_metrics(summary)
        loop.save(output / 'auc/objective.json',result['objective'])
    loop.save(output / 'result.json', result)
    return result


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run as coordinator root inside tmux; model processes drop privileges')
    os.umask(0o077)
    policy = json.loads((root / 'protocol-freeze.json').read_text(encoding='utf-8'))
    if str(root) != policy['server_output']:
        raise RuntimeError('Unexpected data-disk destination')
    for name, digest in {**policy['input_files'], **policy['runner_files']}.items():
        p = root / name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Frozen bundle changed: ' + name)
    sys.path.insert(0, str(root))
    import loop
    runtime = json.loads((root / 'runtime-config.json').read_text(encoding='utf-8'))
    loop.BASE = Path(policy['training_base'])
    lock = (loop.BASE / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    loop.C = dict(loop.C, **runtime, repeats=1, evaluation_seconds=policy['evaluation_seconds'],
                  executor_forbidden_files=['private/models.env',
                    str((root / 'author-input/artifact/submission.py').relative_to(loop.BASE))])
    values = loop.read_env(loop.BASE / 'private/models.env')
    if not all(values.get(k) for k in ('E2S_AUTHOR_API_KEY', 'E2S_AUTHOR_MODEL', 'DEEPSEEK_API_KEY', 'E2S_EXECUTOR_MODEL')):
        raise RuntimeError('Both author and executor configurations required; no model credentials printed')
    zcode = Path(loop.C['runtime']) / 'zcode-3.14.4/squashfs-root/resources/glm/zcode.cjs'
    if not zcode.is_file():
        raise RuntimeError('Shared Z-code runtime missing; restore before starting experiment')
    if (root / 'started.json').exists():
        raise RuntimeError('This run has already been claimed; do not silently restart Agent episodes')
    loop.save(root / 'started.json', {'started_at': time.time(), 'protocol': policy['experiment_id']})
    results = {'training': [], 'tests': []}
    def state(phase, **kw):
        loop.save(root / 'status.json', dict(phase=phase, updated_at=time.time(), **kw))
    try:
        previous = None
        for index in range(policy['rounds']):
            state('training_author', round=index + 1)
            current = author_round(loop, root, policy, index, previous)
            state('training_executor', round=index + 1)
            # Clean recovered task input is fixed after generation round one.
            task_input = root / 'training/round-00/author/executor-task.md'
            result = execute(loop, root, policy, policy['training_task'], current / 'execution',
                             current / 'author/generated/gpu-kernel-opt', task_input)
            results['training'].append(result)
            loop.save(root / 'results.json', results)
            from export_auc_results import export
            export(root)
            previous = current
        skill = root / 'frozen-skill/gpu-kernel-opt'
        copy_new(previous / 'author/generated/gpu-kernel-opt', skill)
        freeze = loop.skill_hashes(skill)
        loop.save(root / 'frozen-skill/freeze.json', {'files': freeze, 'selected_round': policy['rounds'],
                                                    'frozen_before_test': time.time()})
        for task_id in policy['test_tasks']:
            state('test_executor', task=task_id)
            result = execute(loop, root, policy, task_id, root / 'tests' / task_id, skill)
            if loop.skill_hashes(skill) != freeze:
                raise RuntimeError('Frozen task Skill changed during tests')
            results['tests'].append(result)
            loop.save(root / 'results.json', results)
            export(root)
        from export_auc_results import export
        export(root)
        state('completed')
    except Exception as exc:
        state('blocked_or_failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
