"""Create fresh single-example, three-round Skill evolution inputs; no old answers."""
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

TASKS = ('conv2d', 'histogram', 'grayscale', 'matmul', 'prefixsum', 'sort', 'vectoradd', 'vectorsum')
BASE = '/root/autodl-tmp/example2skill/direct-v1'
RUNNERS = ('auc_runner.py', 'auc_metrics.py', 'auc_client.py', 'auc_service.py', 'export_auc_results.py', 'full_window.py')


def prepare(output, rounds=3, experiment_id='auc-evolution-v1', require_full_window=None):
    import re
    if not re.fullmatch(r'auc-evolution-v[1-9][0-9]*', experiment_id):
        raise ValueError('Invalid experiment ID')
    if require_full_window is None:
        require_full_window = experiment_id != 'auc-evolution-v1'
    if experiment_id != 'auc-evolution-v1' and require_full_window is not True:
        raise ValueError('New experiment versions require the full continuous search window')
    if type(rounds) is not int or not 3 <= rounds <= 5:
        raise ValueError('Pre-register 3 to 5 rounds; default is 3')
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    for name in RUNNERS:
        shutil.copyfile(Path(__file__).parent / name, output / name)
    for name in ('loop.py', 'native_backend.py'):
        shutil.copyfile(Path(__file__).parent / name, output / name)
    for name in ('native_config.py', 'model_config.py'):
        shutil.copyfile(ROOT / 'experiments/gpu' / name, output / name)
    shutil.copyfile(ROOT / 'skills/example2skill/scripts/bench.py', output / 'bench.py')
    manifests = output / 'manifests'
    manifests.mkdir()
    template = json.loads((ROOT / 'experiments/gpu/manifests/test-histogram.json').read_text(encoding='utf-8'))
    for name in TASKS:
        manifest = json.loads(json.dumps(template))
        task_id = name + '_v2'
        manifest.update(task_id=task_id, executor_budget_seconds=3600)
        manifest['evaluator']['problem'] = task_id
        for entry in manifest['files']:
            entry['source'] = entry['source'].replace('ref/histogram_py/', f'ref/{name}_py/')
            entry['dest'] = entry['dest'].replace('ref/histogram_py/', f'ref/{name}_py/')
        manifest_path = manifests / (task_id + '.json')
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        pack.prepare(manifest_path, ROOT, output / 'inputs' / task_id, 'executor')
    train = json.loads((ROOT / 'experiments/gpu/manifests/train-conv2d.json').read_text(encoding='utf-8'))
    train['executor_budget_seconds'] = 3600
    train_manifest = manifests / 'author-conv2d.json'
    train_manifest.write_text(json.dumps(train, indent=2), encoding='utf-8')
    pack.prepare(train_manifest, ROOT, output / 'author-input', 'author', meta_skill=ROOT / 'skills/example2skill')
    policy = {'experiment_id': experiment_id, 'outer_mode': 'task-skill',
              'require_full_window': require_full_window,
              'training_task': 'conv2d_v2', 'test_tasks': [n + '_v2' for n in TASKS[1:]],
              'rounds': rounds, 'executor_seconds': 3600, 'author_seconds': 3600,
              'evaluation_seconds': 3600, 'repeats': 1,
              'selection': 'last_round_not_best_test_score', 'baseline': 'same_gpu_reference',
              'auc': 'integral of best fully passing latency over fixed 3600s; lower is better',
              'normalized_auc': 'auc / (3600 * reference_latency)',
              'training_base': BASE, 'server_output': BASE + '/suites/' + experiment_id,
              'historical_test_exposure': True, 'model_api_keys_in_bundle': False}
    policy['input_files'] = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for folder in ('inputs', 'author-input', 'manifests')
                             for p in (output / folder).rglob('*') if p.is_file()}
    policy['runner_files'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in output.iterdir() if p.is_file()}
    (output / 'protocol-freeze.json').write_text(json.dumps(policy, indent=2), encoding='utf-8')
    with tarfile.open(output.with_suffix('.tar.gz'), 'w:gz') as tar:
        for p in sorted(output.rglob('*')):
            if p.is_file():
                tar.add(p, arcname=p.relative_to(output).as_posix())
    return policy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--experiment-id', default='auc-evolution-v1')
    parser.add_argument('--require-full-window', action='store_true', default=None)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output.resolve(), args.rounds, args.experiment_id, args.require_full_window), indent=2))
