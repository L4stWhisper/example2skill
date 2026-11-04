"""Build a Conv2D-only lab bundle. Never include held-out files or credentials."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
import argparse

GPU = Path(__file__).resolve().parents[1]
ROOT = GPU.parents[1]
sys.path.insert(0, str(GPU))
from baseline import pack

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gpu/bundles/lab-direct-bundle')
parser.add_argument('--config', type=Path, default=GPU / 'lab/config.json')
args = parser.parse_args()
out = args.output.resolve()
out.mkdir()
manifest = ROOT / 'experiments/gpu/manifests/train-conv2d.json'
seed = ROOT / 'outputs/gpu/archive/round0-author'
pack.prepare(manifest, ROOT, out / 'public', 'executor')
pack.prepare(manifest, ROOT, out / 'author-input', 'author', meta_skill=ROOT / 'skills/example2skill')
shutil.copytree(seed / 'generated/gpu-kernel-opt', out / 'initial-skill')
(out / 'case-analysis').mkdir()
for name in ('evidence.json', 'inferred-task.md', 'generation.json', 'handoff-review.json'):
    shutil.copy2(seed / name, out / 'case-analysis' / name)
shutil.copy2(seed / 'executor-task.md', out / 'task-input.md')
shutil.copytree(ROOT / 'outputs/gpu/archive/round0-first-pass-feedback', out / 'initial-feedback')
(out / 'initial-feedback/ORIGIN.txt').write_text('AutoDL A100 PCIe 40 GB first passing checkpoint; not the final execution result or a lab A100 measurement. Historical only.\n')
for name in ('model_config.py', 'native_config.py'):
    shutil.copy2(GPU / name, out / name)
for name in ('bench.py', 'prepare_episode.py'):
    shutil.copy2(ROOT / 'skills/example2skill/scripts' / name, out / name)
for name in ('loop.py', 'native_backend.py'):
    shutil.copy2(GPU / 'lab' / name, out / name)
shutil.copy2(args.config, out / 'config.json')
with tarfile.open(out.with_name(out.name + '.tar.gz'), 'w:gz') as archive:
    archive.add(out, arcname='bundle')
print('Prepared Conv2D-only bundle')
