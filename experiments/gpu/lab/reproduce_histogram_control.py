"""Score the unchanged Histogram exemplar, verifying the compiled path first."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

BASE = Path('/root/autodl-tmp/example2skill/direct-v1')
WORK = BASE / 'controls/histogram-suboptimal-v1'


def main():
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run coordinator under tmux')
    sys.path.insert(0, str(BASE / 'bundle'))
    import loop
    lock = (BASE / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ninja_bin = Path(loop.C['runtime']) / 'ninja-1.13.2/bin'
    if not os.access(ninja_bin / 'ninja', os.X_OK):
        raise RuntimeError('Shared Ninja binary missing')
    loop.C = dict(loop.C, gpu_index=0, gpu_uuid='GPU-392dea02-a139-6972-e419-b1a80f5e8180',
                  runtime_path=str(ninja_bin) + ':' + loop.C['runtime_path'])
    expected = '5bf012911ceef18df2d634401c560f5360577f4ad582c8be27eed4b3afd62ca2'
    if loop.sha(WORK / 'submission.py') != expected:
        raise RuntimeError('Artifact changed')
    proof = '''import sys,json,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path('ref').resolve()))
sys.path.insert(0,str(Path('ref/histogram_py').resolve()))
from reference import generate_input,check_implementation
spec=importlib.util.spec_from_file_location('control_submission',Path('submission.py').resolve())
submission=importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)
data=generate_input(size=5120,seed=9991,contention=10)
output=submission.custom_kernel(data)
assert submission._STATE.get('ready') and not submission._STATE.get('broken'), 'CUDA build failed: refusing fallback score'
good,message=check_implementation(data,output)
assert good,message
Path('fast-path-proof.json').write_text(json.dumps({'cuda_extension_active':True,'correctness':True,'extension_path':submission._STATE['mod'].__file__},indent=2))
'''
    (WORK / 'verify-fast-path.py').write_text(proof)
    (WORK / 'verify-and-score.py').write_text('''import subprocess,sys
subprocess.run([sys.executable,'verify-fast-path.py'],check=True)
subprocess.run([sys.executable,'tools/bench.py','--episode','.','--submission','submission.py','--repeat','3','--output','coordinator-evaluation.json'],check=True)
''')
    def status(phase, **values):
        loop.save(WORK / 'control-status.json', {'phase': phase, 'updated_at': time.time(), **values})
    try:
        run_name = 'histogram-suboptimal-control-v1'
        if len(sys.argv) == 2:
            tag = sys.argv[1]
            if not tag.replace('-', '').isalnum():
                raise ValueError('Invalid recovery tag')
            run_name += '-' + tag
            prior = WORK / 'control-status.json'
            if prior.exists():
                loop.save(WORK / ('status-before-' + tag + '.json'), json.loads(prior.read_text()))
        status('evaluation')
        loop.container('evaluator', WORK, BASE / 'runs' / run_name,
                       ['python', 'verify-and-score.py'], gpu=True, seconds=3600)
        value = json.loads((WORK / 'coordinator-evaluation.json').read_text())
        loop.bench.verify_inputs(WORK, json.loads((WORK / 'episode.json').read_text()))
        if loop.sha(WORK / 'submission.py') != expected or value['submission_sha256'] != expected:
            raise RuntimeError('Artifact hash mismatch')
        if value['status'] != 'passed' or [loop.bench.accepted_score(x) for x in value['runs']] != value['samples_us']:
            raise RuntimeError('Invalid full-pipeline score')
        status('completed', median_us=value['median_us'])
    except Exception as exc:
        status('blocked', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
