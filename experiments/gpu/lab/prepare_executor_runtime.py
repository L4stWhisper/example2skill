"""Build an answer-free runtime bundle for an executor-only AutoDL server."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    for name in ('loop.py', 'native_backend.py'):
        shutil.copyfile(ROOT / 'experiments/gpu/lab' / name, output / name)
    for name in ('model_config.py', 'native_config.py'):
        shutil.copyfile(ROOT / 'experiments/gpu' / name, output / name)
    shutil.copyfile(ROOT / 'skills/example2skill/scripts/bench.py', output / 'bench.py')
    config = json.loads((ROOT / 'experiments/gpu/lab/config-autodl.json').read_text(encoding='utf-8'))
    config['executor_forbidden_files'] = ['private/models.env']
    config['policy'] = 'Executor-only public six-task suite; no author, exemplars, prior answers, or training feedback.'
    config['repeats'] = 1
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    with tarfile.open(output.with_suffix('.tar.gz'), 'x:gz') as archive:
        for path in sorted(output.iterdir()):
            archive.add(path, arcname=path.name)
    print(json.dumps({'output': str(output), 'files': [p.name for p in output.iterdir()],
                      'contains_answers': False, 'contains_credentials': False}))


if __name__ == '__main__':
    main()
