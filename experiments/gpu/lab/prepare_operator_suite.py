"""Package the six remaining public tasks with the unchanged trained Skill."""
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

TASKS = ('grayscale', 'matmul', 'prefixsum', 'sort', 'vectoradd', 'vectorsum')
SERVER_BASE = '/root/autodl-tmp/example2skill/direct-v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(output, executor_seconds=86400):
    if type(executor_seconds) is not int or not 0 < executor_seconds <= 86400:
        raise ValueError('Executor budget must be in 1..86400 seconds')
    skill = ROOT / 'artifacts/gpu-kernel-opt/conv2d-trained-v1'
    freeze = json.loads(skill.with_suffix('.freeze.json').read_text(encoding='utf-8'))
    actual = {p.relative_to(skill).as_posix(): digest(p) for p in skill.rglob('*') if p.is_file()}
    if any(p.is_symlink() for p in skill.rglob('*')) or actual != freeze['files']:
        raise ValueError('Skill differs from training freeze')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    template = json.loads((ROOT / 'experiments/gpu/manifests/test-histogram.json').read_text(encoding='utf-8'))
    manifests = output / 'manifests'
    manifests.mkdir()
    for name in TASKS:
        task_id = name + '_v2'
        manifest = json.loads(json.dumps(template))
        manifest['task_id'] = task_id
        manifest['executor_budget_seconds'] = executor_seconds
        manifest['evaluator']['problem'] = task_id
        for entry in manifest['files']:
            entry['source'] = entry['source'].replace('ref/histogram_py/', f'ref/{name}_py/')
            entry['dest'] = entry['dest'].replace('ref/histogram_py/', f'ref/{name}_py/')
        manifest_path = manifests / (task_id + '.json')
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        task_root = output / 'inputs' / task_id
        task_root.mkdir(parents=True)
        request = task_root / 'public-task-request.md'
        request.write_text(f'''Optimize the public {task_id} operator on the assigned GPU using the
unchanged supplied GPU optimization Skill. There is no optimized exemplar for
this task. Read TASK.md, platform-contract.md, and public task/reference files.

Deliver a high-performance, correct submission.py and report.md. Iteratively
profile, implement, compare, and measure your own candidates in this session.
The wall-clock cap is {executor_seconds} seconds including compilation and
evaluation. Finish earlier if measurements show diminishing returns, but do not
stop merely after the first passing implementation. Keep the best verified
candidate and evidence of meaningful alternatives, bottlenecks and hardware
limits. Do not claim optimality without evidence.

All input-dependent work must happen inside custom_kernel. Public metadata
specialization is allowed; precomputed answers, detecting evaluation stages,
monkey-patching timing/checks, and dummy GPU loops to influence clocks are not.
Normal JIT compilation and evaluator-provided warmup are allowed. Do not
silently swallow compilation failures and report a fallback as an optimized
CUDA implementation. Report which implementation is actually active.

Use the shared Torch/Triton/CUDA/C++/Ninja environment. Do not rely on packages
installed solely in your private HOME: final acceptance uses a fresh identity.
Record required dependencies and compilation settings in report.md. No task
answers, previous executions, or other tasks' generated kernels are available.
General technical web research is allowed; record URLs and accidental answer
exposure. Do not edit the Skill or public evaluation files.

Use the unchanged tools/bench.py for full-pipeline candidate validation and
retain raw JSON with code hashes. Report median and spread, not the best noisy
sample. A separate final acceptance run will evaluate the frozen submission
with the same public rules and shared software, without further optimization.
''', encoding='utf-8')
        for role_dir in ('executor', 'reference'):
            work = task_root / role_dir
            pack.prepare(manifest_path, ROOT, work, 'executor',
                         skill=skill if role_dir == 'executor' else None,
                         task_input=request if role_dir == 'executor' else None)
            ep_path = work / 'episode.json'
            ep = json.loads(ep_path.read_text(encoding='utf-8'))
            ep['task_input_kind'] = 'public_task_request' if role_dir == 'executor' else 'public_reference_control'
            ep_path.write_text(json.dumps(ep, indent=2) + '\n', encoding='utf-8')
            if role_dir == 'executor':
                shutil.copyfile(work / f'ref/{name}_py/submission.py', work / 'submission.py')
            else:
                (work / 'submission.py').write_text(
                    'from reference import ref_kernel\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n', encoding='utf-8')
    shutil.copyfile(Path(__file__).with_name('operator_suite.py'), output / 'operator_suite.py')
    shutil.copyfile(Path(__file__).with_name('start-operator-suite.sh'), output / 'start-operator-suite.sh')
    policy = {
        'schema_version': 1,
        'suite_id': 'additional-six-v1',
        'tasks': [name + '_v2' for name in TASKS],
        'training_base': SERVER_BASE,
        'server_output': SERVER_BASE + '/suites/additional-six-v1',
        'skill_files': actual,
        'executor_seconds': executor_seconds,
        'executor_sessions_per_task': 1,
        'evaluation_seconds': 3600,
        'final_repeats': 1,
        'reference_repeats': 1,
        'author_enabled': False,
        'feedback_to_training': False,
        'execution_order': 'sequential_on_gpu_0',
        'evaluation_visibility': 'public_same_rules_no_hidden_seed',
        'executor_harness': 'DeepSeek Harness',
        'executor_model_alias_from_existing_private_config': True,
        'input_files': {p.relative_to(output).as_posix(): digest(p)
                        for part in ('inputs', 'manifests')
                        for p in (output / part).rglob('*') if p.is_file()},
        'runner_files': {name: digest(output / name)
                         for name in ('operator_suite.py', 'start-operator-suite.sh')},
    }
    (output / 'protocol-freeze.json').write_text(json.dumps(policy, indent=2) + '\n', encoding='utf-8')
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--executor-seconds', type=int, default=86400)
    args = parser.parse_args()
    policy = prepare(args.output, args.executor_seconds)
    archive = args.output.with_suffix('.tar.gz')
    with tarfile.open(archive, 'x:gz') as tar:
        for path in sorted(args.output.rglob('*')):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(args.output).as_posix())
    print(json.dumps({'bundle': str(args.output), 'archive': str(archive),
                      'tasks': policy['tasks'], 'author_enabled': False}))


if __name__ == '__main__':
    main()
