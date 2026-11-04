"""Install one temporary, fixed-command package transfer endpoint on A100."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
FOLDER=ROOT/'outputs/gpu/runtime-transfer'


if __name__=='__main__':
    source=json.loads((FOLDER/'wheel-manifest.json').read_text())
    files={'wheels/'+name:info for name,info in source.items()}
    for p in (FOLDER/'assets').iterdir():
        with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        files['assets/'+p.name]={'sha256':digest,'bytes':p.stat().st_size}
    public=json.loads((FOLDER/'campus-transfer-public-key.json').read_text())['public_key']
    config={'files':files,'restricted_public_key':public}
    dockerfile=(Path(__file__).parent/'Dockerfile.cumulative').read_text()
    dockerfile=dockerfile.replace('RUN pip install --timeout 120 --retries 5 --upgrade pip==25.3',
        'RUN --mount=type=bind,source=wheels,target=/opt/wheels pip install --no-index --find-links=/opt/wheels pip==25.3 setuptools wheel')
    dockerfile=dockerfile.replace('RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 180 --retries 5 --resume-retries 10',
        'RUN --mount=type=bind,source=wheels,target=/opt/wheels pip install --no-index --find-links=/opt/wheels --no-build-isolation')
    dockerfile='\n'.join('RUN --mount=type=bind,source=assets,target=/opt/assets tar -xJf /opt/assets/node-v24.21.0-linux-x64.tar.xz -C /opt/e2s-runtime'
                        if line.startswith('RUN curl ') else line for line in dockerfile.splitlines())+'\n'
    sources={'runtime_transfer_server.py':(Path(__file__).parent/'runtime_transfer_server.py').read_text(),
             'runtime-transfer-manifest.json':json.dumps(config,indent=2),
             'network_gate.py':(Path(__file__).parent/'network_gate.py').read_text(),
             'Dockerfile.runtime-offline':dockerfile}
    code='SOURCES='+repr(sources)+'\nPUBLIC='+repr(public)+'\n'+r'''
from pathlib import Path
import os,json,hashlib
os.umask(0o077)
root=Path('/data/sunjh/example2skill/cumulative-v3-20261019')
assert not (root/'started.json').exists()
assert not Path('/data/sunjh/example2skill/setup-cumulative/ready').exists()
folder=root.parent/'network';folder.mkdir(exist_ok=True,mode=0o700)
for name,text in SOURCES.items():
 p=folder/name;p.write_text(text);p.chmod(0o700 if name.endswith('.py') else 0o600)
sshdir=Path('/home/sunjh/.ssh');sshdir.mkdir(exist_ok=True,mode=0o700)
auth=sshdir/'authorized_keys'
existing=auth.read_text() if auth.exists() else ''
line='restrict,command="/usr/bin/python3 /data/sunjh/example2skill/network/runtime_transfer_server.py" '+PUBLIC
if not any(item.endswith(PUBLIC) for item in existing.splitlines()):
 with auth.open('a') as stream:
  if existing and not existing.endswith('\n'):stream.write('\n')
  stream.write(line+'\n')
auth.chmod(0o600)
print(json.dumps({'restricted_transfer_endpoint_installed':True,'fixed_public_files':48,
                 'model_configuration_changed':False,
                 'server_source_sha256':hashlib.sha256(SOURCES['runtime_transfer_server.py'].encode()).hexdigest()}))
'''
    proxy='C:/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ConnectTimeout=10 -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
    p=subprocess.run(['C:/Windows/System32/OpenSSH/ssh.exe','-o','BatchMode=yes','-o','ConnectTimeout=60',
                      '-o','ClearAllForwardings=yes','-o','ProxyCommand='+proxy,'laba100','python3 -'],
                     input=code,encoding='utf-8',capture_output=True,timeout=180)
    if p.returncode:raise RuntimeError('Endpoint bootstrap SSH failed: '+p.stderr[-500:])
    result=json.loads(p.stdout)
    (FOLDER/'restricted-endpoint-installed.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
