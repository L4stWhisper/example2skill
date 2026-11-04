"""Deploy a small real runtime test, before freezing the corrected baseline."""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).parent
sys.path.insert(0,str(LAB))
sys.path.insert(0,str(ROOT/'skills/example2skill/scripts'))
from prepare_episode import prepare
from deploy_cumulative_experiment import remote,COMMON

SERVER='/data/sunjh/example2skill/baseline-runtime-20261023'
OUT=ROOT/'outputs/gpu/baseline-runtime-20261023'

DRIVER=r'''
import hashlib,json,sys
from pathlib import Path
root=Path(ROOT);sys.path.insert(0,str(root))
from validate_gpu_runtime import main
main(root)
from validate_model_runtime import main as model_main
model_main(root,'model-smoke-baseline')
import loop
loop.BASE=root
from parallel_repeats import verify_parallel_runtime
policy=json.loads((root/'protocol-freeze.json').read_text())
verify_parallel_runtime(loop,root,policy)
data={name:json.loads((root/name).read_text()) for name in ['validation-result.json','model-validation.json','image.json']}
data['startup_preflight']=json.loads((root/'preflight/dual-gpu/result.json').read_text())
data['tested_source_sha256']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['bench.py','auc_runner.py','native_backend.py','loop.py','model_config.py','native_config.py','parallel_repeats.py','validate_gpu_runtime.py']}
(root/'acceptance.json').write_text(json.dumps(data,indent=2))
'''


def main(revision=None):
    global SERVER,OUT
    if revision:
        if revision!='r2':raise ValueError('Unexpected validation revision')
        SERVER+='-'+revision;OUT=OUT.with_name(OUT.name+'-'+revision)
    if OUT.exists():raise FileExistsError(OUT)
    bundle=OUT/'bundle';bundle.mkdir(parents=True)
    modules=['cumulative_runner.py','loop.py','native_backend.py','model_relay.py','research_metrics.py',
        'training_history.py','research_author.py','auc_runner.py','auc_metrics.py','auc_service.py','auc_client.py',
        'full_window.py','search_contract.py','parallel_repeats.py','validate_gpu_runtime.py','validate_model_runtime.py']
    for name in modules:shutil.copyfile(LAB/name,bundle/name)
    for name in ['model_config.py','native_config.py']:shutil.copyfile(ROOT/'experiments/gpu'/name,bundle/name)
    shutil.copyfile(ROOT/'skills/example2skill/scripts/bench.py',bundle/'bench.py')
    prepare(ROOT/'experiments/gpu/manifests/train-conv2d.json',ROOT,bundle/'public','executor')
    old=ROOT/'outputs/gpu/cumulative-v6-20261020/frozen-1017/bundle'
    config=json.loads((old/'config.json').read_text());config.update(base=SERVER,executor_forbidden_files=['private/models.env'],executor_window_seconds=7200)
    (bundle/'config.json').write_text(json.dumps(config,indent=2))
    from prepare_cumulative_experiment import GPU_DEVICES
    (bundle/'devices.json').write_text(json.dumps(GPU_DEVICES))
    (bundle/'protocol-freeze.json').write_text(json.dumps({'gpu_devices':GPU_DEVICES}))
    (bundle/'run_validation.py').write_text('ROOT='+repr(SERVER)+'\n'+DRIVER)
    archive=OUT/'runtime.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path in sorted(bundle.rglob('*')):
            if path.is_file():tar.add(path,arcname=path.relative_to(bundle).as_posix())
    remote('from pathlib import Path\nassert not Path('+repr(SERVER)+').exists()\n')
    subprocess.run(['C:/Windows/System32/OpenSSH/scp.exe',*COMMON,str(archive),'laba100:'+SERVER+'.tar.gz'],check=True,timeout=120)
    secret=(ROOT/'experiments/gpu/.env').read_bytes()
    code='ROOT='+repr(SERVER)+'\nENV_B64='+repr(base64.b64encode(secret).decode())+'\nARCHIVE_SHA='+repr(hashlib.sha256(archive.read_bytes()).hexdigest())+'\n'+r"""
import base64,hashlib,json,os,shlex,subprocess,tarfile
from pathlib import Path,PurePosixPath
os.umask(0o077);root=Path(ROOT);assert not root.exists()
archive=Path(ROOT+'.tar.gz');assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
root.mkdir(mode=0o700)
with tarfile.open(archive) as tar:
 for member in tar.getmembers():assert member.isfile() and not PurePosixPath(member.name).is_absolute() and '..' not in PurePosixPath(member.name).parts
 tar.extractall(root,filter='data')
private=root/'private';private.mkdir(mode=0o700)
(private/'models.env').write_bytes(base64.b64decode(ENV_B64));(private/'models.env').chmod(0o600)
(private/'answer-sentinel.txt').write_text('private isolation sentinel')
image='e2s-cumulative:20261020-dev1'
image_id=subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()
(root/'image.json').write_text(json.dumps({'id':image_id,'name':image}))
for path in ['cache/tmp','coordinator-home','preflight']:(root/path).mkdir(parents=True,exist_ok=True)
launch=root/'launch.sh'
launch.write_text('''#!/bin/bash
set -euo pipefail
python3 - <<'PY'
import json,time,subprocess
from pathlib import Path
q=Path('/data/sunjh/example2skill/hardware-control-20261023/qualification-300mhz/qualification.json')
while not q.exists():time.sleep(5)
assert json.loads(q.read_text())['passed'],'Hardware qualification failed; do not run validation'
g=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
assert all(not x.get('processes') and x['memory.used']==0 for x in g['gpus'])
PY
exec docker run --name e2s-baseline-runtime-20261023 --init --network host --gpus all --shm-size=8g --env TMUX=host-validation --env HOME='''+ROOT+'''/coordinator-home --env TMPDIR='''+ROOT+'''/cache/tmp \\
 --mount type=bind,source='''+ROOT+''',target='''+ROOT+''' \\
 --mount type=bind,source=/data/sunjh/example2skill/runtime/zcode-3.14.4,target=/opt/e2s-runtime/zcode-3.14.4,readonly \\
 '''+image+''' /opt/venv/bin/python '''+ROOT+'''/run_validation.py
''')
subprocess.run(['tmux','new-session','-d','-s','e2s-baseline-runtime-20261023','bash','-c','bash '+shlex.quote(str(launch))+' > '+shlex.quote(str(root/'validation.log'))+' 2>&1'],check=True)
print(json.dumps({'validation_prepared':True,'root':ROOT,'formal_experiment_started':False}))
"""
    if revision:code=code.replace('e2s-baseline-runtime-20261023','e2s-baseline-runtime-20261023-'+revision)
    remote(code)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--revision',choices=['r2'])
    main(parser.parse_args().revision)
