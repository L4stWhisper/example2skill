"""Prepare one frozen Histogram episode, never copying hidden solutions."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'skills/example2skill/scripts'))
import prepare_episode as pack


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(output):
    skill = ROOT / 'artifacts/gpu-kernel-opt/conv2d-trained-v1'
    freeze = json.loads(skill.with_suffix('.freeze.json').read_text(encoding='utf-8'))
    actual = {p.relative_to(skill).as_posix(): digest(p) for p in skill.rglob('*') if p.is_file()}
    if any(p.is_symlink() for p in skill.rglob('*')) or actual != freeze['files']:
        raise ValueError('Skill differs from training freeze')
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    request = output / 'public-task-request.md'
    request.write_text('Optimize the public histogram_v2 task on the assigned GPU. '
                       'Preserve its input/output semantics and correctness rules. '
                       'Use the supplied frozen GPU optimization Skill and public scorer. '
                       'Deliver submission.py and report.md within 86400 seconds.\n', encoding='utf-8')
    manifest = ROOT / 'experiments/gpu/manifests/test-histogram.json'
    pack.prepare(manifest, ROOT, output / 'executor', 'executor', skill=skill, task_input=request)
    ep_path = output / 'executor/episode.json'
    ep = json.loads(ep_path.read_text(encoding='utf-8'))
    ep['task_input_kind'] = 'public_task_request'
    ep_path.write_text(json.dumps(ep, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(output / 'executor/ref/histogram_py/submission.py', output / 'executor/submission.py')
    pack.prepare(manifest, ROOT, output / 'reference', 'executor')
    (output / 'reference/submission.py').write_text(
        'from reference import ref_kernel\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n', encoding='utf-8')
    shutil.copyfile(Path(__file__).with_name('heldout.py'), output / 'heldout.py')
    policy = {
        'task': 'histogram_v2', 'skill_files': actual,
        'skill_source': 'Conv2D direct-S round-01', 'executor_sessions': 1,
        'executor_seconds': 86400, 'reference_repeats': 3, 'final_repeats': 3,
        'author_enabled': False, 'feedback_to_training': False,
        'executor_model_alias': 'deepseek-flash', 'harness': 'DeepSeek Harness',
        'training_base': '/root/autodl-tmp/example2skill/direct-v1',
        'server_output': '/root/autodl-tmp/example2skill/direct-v1/heldout/histogram-v1',
        'known_limitation': 'Historical coordinator exposure disclosed in docs/gpu/PROTOCOL.md',
        'bundle_files': {p.relative_to(output).as_posix(): digest(p)
                         for p in output.rglob('*') if p.is_file()},
    }
    (output / 'protocol-freeze.json').write_text(json.dumps(policy, indent=2) + '\n', encoding='utf-8')
    with tarfile.open(output.with_suffix('.tar.gz'), 'w:gz') as archive:
        archive.add(output, arcname='histogram-v1')
    return policy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    policy = prepare(args.output.resolve())
    print(json.dumps({'prepared': str(args.output), 'files': len(policy['bundle_files']),
                      'gpu_executed': False}))
