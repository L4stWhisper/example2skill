"""Infrastructure-only evaluation of the byte-identical final Histogram code."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

BASE = Path('/root/autodl-tmp/example2skill/direct-v1')
WORK = BASE / 'controls/histogram-frozen-reevaluation-v1'
EXPECTED = '409c5901fc0e6ec58bd9a0731efc9740ea0b1830f35f795ad598112c6ec6743c'

PROOF = '''import sys,json,importlib.util,subprocess,shutil
from pathlib import Path
import torch
from torch.utils.cpp_extension import verify_ninja_availability
verify_ninja_availability()
runtime={'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
         'ninja':shutil.which('ninja'),'nvcc':shutil.which('nvcc'),'cxx':shutil.which('c++')}
runtime['ninja_version']=subprocess.check_output(['ninja','--version'],text=True).strip()
Path('toolchain.json').write_text(json.dumps(runtime,indent=2))
sys.path.insert(0,str(Path('ref').resolve()))
sys.path.insert(0,str(Path('ref/histogram_py').resolve()))
from reference import generate_input,check_implementation
spec=importlib.util.spec_from_file_location('frozen_submission',Path('submission.py').resolve())
submission=importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)
assert submission._EXT is not None, 'CUDA extension did not load; refusing fallback score'
data=generate_input(size=5120,seed=9991,contention=10)
out=submission.custom_kernel(data)
good,message=check_implementation(data,out)
assert good,message
Path('fast-path-proof.json').write_text(json.dumps({'cuda_extension_active':True,'correctness':True,
    'extension_path':submission._EXT.__file__,'import_warmup_preserved':True},indent=2))
'''


def main():
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run coordinator as root under tmux; evaluator drops privileges')
    os.umask(0o077)
    sys.path.insert(0, str(BASE / 'bundle'))
    import loop
    lock = (BASE / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ninja_bin = Path(loop.C['runtime']) / 'ninja-1.13.2/bin'
    if not os.access(ninja_bin / 'ninja', os.X_OK):
        raise RuntimeError('Shared Ninja binary is unavailable')
    loop.C = dict(loop.C, gpu_index=0, gpu_uuid='GPU-392dea02-a139-6972-e419-b1a80f5e8180',
                  runtime_path=str(ninja_bin) + ':' + loop.C['runtime_path'])
    if loop.sha(WORK / 'submission.py') != EXPECTED:
        raise RuntimeError('Frozen submission changed')
    loop.save(WORK / 'environment-overrides.json', {
        'gpu_index': 0, 'gpu_uuid': loop.C['gpu_uuid'], 'ninja_bin': str(ninja_bin),
        'runtime_path': loop.C['runtime_path'], 'original_training_config_modified': False})
    (WORK / 'verify-fast-path.py').write_text(PROOF)
    (WORK / 'verify-and-score.py').write_text('''import subprocess,sys
subprocess.run([sys.executable,'verify-fast-path.py'],check=True)
subprocess.run([sys.executable,'tools/bench.py','--episode','.','--submission','submission.py',
                '--repeat','3','--output','coordinator-evaluation.json'],check=True)
''')
    def status(phase, **values):
        loop.save(WORK / 'reevaluation-status.json', {'phase': phase, 'updated_at': time.time(),
                  'additional_agent_sessions': 0, 'feedback_to_training': False, **values})
    try:
        status('evaluation')
        loop.container('evaluator', WORK, BASE / 'runs/histogram-frozen-reevaluation-v1',
                       ['python', 'verify-and-score.py'], gpu=True, seconds=3600)
        value = json.loads((WORK / 'coordinator-evaluation.json').read_text())
        loop.bench.verify_inputs(WORK, json.loads((WORK / 'episode.json').read_text()))
        if value['submission_sha256'] != EXPECTED or loop.sha(WORK / 'submission.py') != EXPECTED:
            raise RuntimeError('Submission hash mismatch')
        if value['status'] != 'passed' or [loop.bench.accepted_score(r) for r in value['runs']] != value['samples_us']:
            raise RuntimeError('Full-pipeline score verification failed')
        status('completed', median_us=value['median_us'])
    except Exception as exc:
        status('blocked', error=f'{type(exc).__name__}: {exc}', automatic_retry=False)
        raise


if __name__ == '__main__':
    main()
