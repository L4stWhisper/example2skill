#!/usr/bin/env python3
"""First Conv2D round: prepare, independent handoff, training feedback. No test path."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'skills/example2skill/scripts'


def module(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


pack = module('prepare_episode')
bench = module('bench')


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def prepare_author(output):
    meta = pack.prepare(ROOT / 'experiments/gpu/manifests/train-conv2d.json', ROOT,
                        output, 'author', meta_skill=ROOT / 'skills/example2skill')
    write(output / 'round.json', {
        'round': 0, 'condition': 'unoptimized_meta_skill_baseline',
        'training_task': 'conv2d_v2', 'heldout_policy': 'sealed_one_shot_no_feedback',
        'author': {'harness': 'Z-code', 'requested_model': 'GLM-5.3'},
        'executor': {'harness': 'DeepSeek Harness', 'requested_model': 'DeepSeek-V4.1-Flash'},
        'status': 'prepared_not_generated', 'episode_sha256': pack.digest(output / 'episode.json'),
        'meta_files': {k: v for k, v in meta['files'].items() if k.startswith('meta-skill/')},
    })


def prepare_executor(author, output):
    episode = json.loads((author / 'episode.json').read_text(encoding='utf-8'))
    if episode['task_id'] != 'conv2d_v2' or episode['role'] != 'author':
        raise ValueError('Baseline accepts only a Conv2D author package')
    bench.verify_inputs(author, episode)
    # Review is bound to the exact X/S bytes, not to a mutable directory name.
    review = json.loads((author / 'handoff-review.json').read_text(encoding='utf-8'))
    files = {dest: pack.digest(src) for src, dest in
             pack.skill_files(author / 'generated/gpu-kernel-opt', 'task-skill')}
    request = pack.confined_file(author, 'executor-task.md')
    files['task-input.md'] = pack.digest(request)
    if (review.get('files') != files or review.get('approved') is not True
            or not review.get('reviewer') or not review.get('reason')):
        raise ValueError('Missing/stale X/S semantic review; review exact files before handoff')
    pack.prepare(ROOT / 'experiments/gpu/manifests/train-conv2d.json', ROOT, output, 'executor',
                 skill=author / 'generated/gpu-kernel-opt', task_input=request)
    write(output / 'handoff.json', {'author_episode_sha256': pack.digest(author / 'episode.json'),
                                   'review_sha256': pack.digest(author / 'handoff-review.json'),
                                   'files': files, 'status': 'prepared_not_executed'})


def review_template(author, output):
    files = {dest: pack.digest(src) for src, dest in
             pack.skill_files(author / 'generated/gpu-kernel-opt', 'task-skill')}
    files['task-input.md'] = pack.digest(pack.confined_file(author, 'executor-task.md'))
    write(output, {'approved': False, 'reviewer': '', 'reason': '', 'files': files,
                   'check': 'X contains only task requirements; S has transferable rules, no copied answer.'})


def feedback(author, executor, evaluation, output):
    ep = json.loads((executor / 'episode.json').read_text(encoding='utf-8'))
    if ep['task_id'] != 'conv2d_v2' or ep['role'] != 'executor':
        raise ValueError('Held-out feedback is forbidden')
    bench.verify_inputs(executor, ep)
    report = json.loads(evaluation.read_text(encoding='utf-8'))
    if (report.get('task_id') != 'conv2d_v2'
            or report.get('episode_sha256') != pack.digest(executor / 'episode.json')
            or report.get('submission_sha256') != pack.digest(executor / 'submission.py')):
        raise ValueError('Evaluation does not match this training execution')
    if report.get('status') == 'passed':
        samples = [bench.accepted_score(r) for r in report['runs']]
        if not samples or samples != report['samples_us']:
            raise ValueError('Invalid evaluation samples')
    elif report.get('status') != 'failed':
        raise ValueError('Unknown evaluation status')
    handoff = json.loads((executor / 'handoff.json').read_text(encoding='utf-8'))
    if handoff['author_episode_sha256'] != pack.digest(author / 'episode.json'):
        raise ValueError('Wrong author lineage')
    bench.verify_inputs(author, json.loads((author / 'episode.json').read_text(encoding='utf-8')))
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    # Feedback is an author-only archive. Never mount it for an executor.
    shutil.copytree(author / 'meta-skill', output / 'meta-skill')
    shutil.copytree(executor / 'task-skill', output / 'generated-skill')
    for src, dest in [(evaluation, 'evaluation.json'),
                      (executor / 'submission.py', 'candidate.py'),
                      (executor / 'task-input.md', 'task-input.md')]:
        shutil.copyfile(src, output / dest)
    (output / 'TASK.md').write_text(
        'Conv2D training feedback only. Inspect generated-skill and evaluation.json.\n'
        'Propose an evidence-based change to Example2Skill M, not a direct patch to S.\n'
        'Write the next meta-skill separately with change rationale and predicted behavior.\n'
        'Then regenerate X/S from the same Conv2D artifact and run a fresh executor.\n'
        'Do not use held-out results. Round 0 stops at this archive; do not auto-optimize.\n',
        encoding='utf-8')
    write(output / 'feedback.json', {
        'training_task': 'conv2d_v2', 'evaluation_status': report['status'],
        'status': 'feedback_ready_not_applied', 'heldout_feedback': False,
        'files': {p.relative_to(output).as_posix(): pack.digest(p)
                  for p in sorted(output.rglob('*')) if p.is_file()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('author')
    p.add_argument('--output', type=Path, required=True)
    for name in ('review-template', 'executor', 'feedback'):
        p = commands.add_parser(name)
        p.add_argument('--author', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        if name == 'feedback':
            p.add_argument('--executor', type=Path, required=True)
            p.add_argument('--evaluation', type=Path, required=True)
    a = parser.parse_args()
    if a.command == 'author':
        prepare_author(a.output)
    elif a.command == 'review-template':
        review_template(a.author, a.output)
    elif a.command == 'executor':
        prepare_executor(a.author, a.output)
    else:
        feedback(a.author, a.executor, a.evaluation, a.output)
    print(json.dumps({'stage': a.command, 'output': str(a.output)}))


if __name__ == '__main__':
    main()
