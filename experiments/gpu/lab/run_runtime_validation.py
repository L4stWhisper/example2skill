"""Upload only diagnostic code and launch it under tmux; no formal experiment."""
import base64
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
SSH='C:/Windows/System32/OpenSSH/ssh.exe'
PROXY=SSH+' -o BatchMode=yes -o ConnectTimeout=10 -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
SERVER='/data/sunjh/example2skill/runtime-validation-20261020-r2'


def main():
    lab=Path(__file__).parent
    files={p.name:p.read_text(encoding='utf-8') for p in lab.glob('*.py')}
    for name in ('model_config.py','native_config.py'):
        files[name]=(ROOT/'experiments/gpu'/name).read_text(encoding='utf-8')
    files['bench.py']=(ROOT/'skills/example2skill/scripts/bench.py').read_text(encoding='utf-8')
    files['config.json']=(ROOT/'outputs/gpu/cumulative-v5-20261020/frozen/bundle/config.json').read_text()
    encoded=base64.b64encode(json.dumps(files).encode()).decode()
    code='ENCODED='+repr(encoded)+'\nSERVER='+repr(SERVER)+'\n'+r'''
import base64,json,subprocess,shlex
from pathlib import Path
root=Path(SERVER);assert not root.exists(),'Never overwrite diagnostic receipts'
data=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
assert len(data['gpus'])==2
assert all(not g.get('processes') for g in data['gpus']),'GPU occupied'
image='e2s-cumulative:20261020-dev1'
image_id=subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()
root.mkdir(mode=0o700)
for name,text in json.loads(base64.b64decode(ENCODED)).items():(root/name).write_text(text)
config=json.loads((root/'config.json').read_text());config['base']=str(root)
(root/'config.json').write_text(json.dumps(config))
(root/'private').mkdir(mode=0o700)
(root/'devices.json').write_text(json.dumps([{'index':g['index'],'uuid':g['uuid']} for g in data['gpus']]))
(root/'gpu-before.json').write_text(json.dumps(data,indent=2))
(root/'image.json').write_text(json.dumps({'image':image,'id':image_id}))
old='/data/sunjh/example2skill/cumulative-v5-20261020'
# Public episode only; no artifact, model key, Skill, history, or test task.
subprocess.run(['docker','run','--rm','--mount','type=bind,source='+old+',target=/old,readonly',
 '--mount','type=bind,source='+str(root)+',target=/out',image,'/opt/venv/bin/python','-c',
 "import shutil;shutil.copytree('/old/inputs/conv2d_v2','/out/public');shutil.copyfile('/out/bench.py','/out/public/tools/bench.py');import json,hashlib;from pathlib import Path;p=Path('/out/public/episode.json');e=json.loads(p.read_text());e['files']['tools/bench.py']=hashlib.sha256(Path('/out/public/tools/bench.py').read_bytes()).hexdigest();p.write_text(json.dumps(e))"],check=True)
command=['docker','run','--name','e2s-runtime-validation-r2','--init','--network','none','--gpus','all','--shm-size=8g',
 '--env','TMUX=host-e2s-runtime-validation-r2','--mount','type=bind,source='+str(root)+',target='+str(root),image,
 '/opt/venv/bin/python',str(root/'validate_gpu_runtime.py'),'--root',str(root)]
(root/'launch.sh').write_text('#!/bin/bash\nset -euo pipefail\nexec '+shlex.join(command)+'\n')
subprocess.run(['tmux','new-session','-d','-s','e2s-runtime-validation-r2','bash','-c',
 'bash '+shlex.quote(str(root/'launch.sh'))+' > '+shlex.quote(str(root/'coordinator.log'))+' 2>&1'],check=True)
print(json.dumps({'diagnostic_started':True,'root':str(root),'image_id':image_id,'formal_experiment_started':False}))
'''
    p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes','-o','ProxyCommand='+PROXY,'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=90)
    print(p.stdout);print(p.stderr);p.check_returncode()


if __name__=='__main__':main()
