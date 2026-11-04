"""Deploy exact latest .env privately and start the authorized 5x2 lab run."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
SSH='C:/Windows/System32/OpenSSH/ssh.exe'
PROXY=SSH+' -o BatchMode=yes -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
COMMON=['-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes','-o','ProxyCommand='+PROXY]


def remote(code):
    p=subprocess.run([SSH,*COMMON,'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError('Deployment error: '+p.stderr[-1200:])
    print(p.stdout.strip())


def main(bundle):
    bundle=bundle.resolve();policy=json.loads((bundle/'protocol-freeze.json').read_text())
    env=(ROOT/'experiments/gpu/.env').read_bytes()
    if hashlib.sha256(env).hexdigest()!=policy['source_env_sha256']:
        raise RuntimeError('Local .env changed after freeze; rebuild inputs before deployment')
    archive=bundle.with_suffix('.tar.gz');server=policy['server_output']
    if server not in ('/data/sunjh/example2skill/cumulative-v6-20261020',
                       '/data/sunjh/example2skill/cumulative-no-example-v1-20261021',
                       '/data/sunjh/example2skill/cumulative-example-only-v1-20261023',
                       '/data/sunjh/example2skill/cumulative-general-meta-v1-20261025'):
        raise ValueError('Unexpected deployment target')
    remote('from pathlib import Path\np=Path('+repr(server)+')\nassert not p.exists(), "Refusing overwrite of existing experiment"\n')
    subprocess.run(['C:/Windows/System32/OpenSSH/scp.exe',*COMMON,str(archive),'laba100:'+server+'.tar.gz'],check=True,timeout=120)
    # Secrets go only over encrypted SSH stdin, never through argv or bundle.
    code='SERVER='+repr(server)+'\nARCHIVE_SHA='+repr(hashlib.sha256(archive.read_bytes()).hexdigest())+'\nENV_B64='+repr(base64.b64encode(env).decode())+'\n'+r"""
import base64,hashlib,json,os,shlex,subprocess,tarfile
from pathlib import Path,PurePosixPath
os.umask(0o077)
root=Path(SERVER);archive=root.with_suffix('.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
with tarfile.open(archive,'r:gz') as tar:
 for item in tar.getmembers():
  p=PurePosixPath(item.name);assert item.isfile() and not p.is_absolute() and '..' not in p.parts
 root.mkdir(mode=0o700);tar.extractall(root,filter='data')
private=root/'private';private.mkdir(mode=0o700)
source=private/'models.env';source.write_bytes(base64.b64decode(ENV_B64));source.chmod(0o600)
policy=json.loads((root/'protocol-freeze.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest()==policy['source_env_sha256']
for name,digest in policy['files'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
image=policy['runtime_image']
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==policy['runtime_image_id']
zcode=Path('/data/sunjh/example2skill/runtime/zcode-3.14.4')
assert (zcode/'squashfs-root/resources/glm/zcode.cjs').is_file()
for p in [zcode,*list((zcode/'squashfs-root').rglob('*'))]:
 if not p.is_symlink():p.chmod(p.stat().st_mode|0o444|(0o111 if p.is_dir() else 0))
(zcode/'squashfs-root').chmod(0o755)
for name in ('cache/tmp','coordinator-home','monitor'):(root/name).mkdir(parents=True,exist_ok=True,mode=0o700)
gate=root.parent/'network/network_gate.py';gate.parent.mkdir(exist_ok=True,mode=0o700)
gate.write_text(GATE_SOURCE);gate.chmod(0o700)
(root/'status.json').write_text(json.dumps({'phase':'waiting_runtime_build','updated_at':__import__('time').time()}))
launch=root/'launch.sh'
launch.write_text('''#!/bin/bash
set -euo pipefail
umask 077
while ! test -f /data/sunjh/example2skill/setup-cumulative/ready; do sleep 15; done
python3 /data/sunjh/example2skill/network/network_gate.py --root '''+shlex.quote(str(root))+'''
python3 - <<'PY'
import json,subprocess,time
from pathlib import Path
root=Path("'''+str(root)+'''")
while True:
 data=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
 expected=['GPU-ecfda71f-1263-b776-bdb8-058a83610ad2','GPU-32950e4f-bc45-c4d0-45ba-043b63ee1c7a']
 gpus=[next(g for g in data['gpus'] if g['uuid']==uuid) for uuid in expected]
 if all(not gpu.get('processes') and gpu['memory.used']<gpu['memory.total'] for gpu in gpus):
  (root/'gpu-before-start.json').write_text(json.dumps(data,indent=2));break
 (root/'status.json').write_text(json.dumps({'phase':'waiting_both_gpus','updated_at':time.time()}))
 time.sleep(30)
PY
exec docker run --name e2s-cumulative-v6-20261020 --init --network host --gpus all --shm-size=8g \
 --env TMUX=host-e2s-cumulative-v6 --env HOME='''+shlex.quote(str(root/'coordinator-home'))+''' --env TMPDIR='''+shlex.quote(str(root/'cache/tmp'))+''' \
 --mount type=bind,source='''+str(root)+''',target='''+str(root)+''' \
 --mount type=bind,source='''+str(zcode)+''',target=/opt/e2s-runtime/zcode-3.14.4,readonly \
 '''+shlex.quote(image)+''' /opt/venv/bin/python '''+str(root/'cumulative_runner.py')+''' --root '''+str(root)+'''
''')
launch.chmod(0o700)
if policy.get('hardware_guard_required'):
 qualification=policy['hardware_qualification']
 assert qualification['passed'] and __import__('time').time()-qualification['qualified_at']<86400
 guard_command='python3 '+shlex.quote(str(root/'hardware_control.py'))+' guard --root '+shlex.quote(str(root))+' --container e2s-cumulative-v6-20261020 >> '+shlex.quote(str(root/'hardware-guard.log'))+' 2>&1'
 subprocess.run(['tmux','new-session','-d','-s','e2s-cumulative-v6-hardware-guard','bash','-c',guard_command],check=True)
 for _ in range(10):
  if (root/'hardware-health.json').exists():break
  __import__('time').sleep(1)
 health=json.loads((root/'hardware-health.json').read_text());assert health['healthy']
session='e2s-cumulative-v6'
assert subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode!=0
cmd='exec bash '+shlex.quote(str(launch))+' >> '+shlex.quote(str(root/'coordinator.log'))+' 2>&1'
subprocess.run(['tmux','new-session','-d','-s',session,'bash','-c',cmd],check=True)
watch=root.parent/'network/watch_active_experiment_v6.py';watch.write_text(WATCH_SOURCE);watch.chmod(0o700)
subprocess.run(['tmux','new-session','-d','-s','e2s-active-monitor-v6','python3',str(watch)],check=True)
subprocess.run(['tmux','new-session','-d','-s','e2s-cumulative-monitor-v6','python3',str(root/'monitor_operator.py'),'--root',str(root),'--interval','900'],check=True)
print(json.dumps({'deployed':True,'session':session,'root':str(root),'env_matches_latest_local_file':True,
 'stages':policy['stages'],'executor_seconds':policy['executor_seconds'],'isolated_executions_per_stage':2,'test_tasks':[],'comparison_arms':[]}))
"""
    # Keep the validated deployment path, but give every batch its own container,
    # sessions and watcher; never resume or overwrite the completed with-example run.
    code=code.replace('e2s-cumulative-v6-20261020','__E2S_CONTAINER__')
    code=code.replace('e2s-cumulative-v6','__E2S_SESSION__')
    code=code.replace('__E2S_CONTAINER__','e2s-'+Path(server).name)
    code=code.replace('__E2S_SESSION__','e2s-'+Path(server).name)
    code=code.replace('e2s-active-monitor-v6','e2s-'+Path(server).name+'-active-monitor')
    code=code.replace('e2s-cumulative-monitor-v6','e2s-'+Path(server).name+'-monitor')
    watch=(Path(__file__).parent/'watch_active_experiment.py').read_text()
    watch=watch.replace('/data/sunjh/example2skill/cumulative-v6-20261020',server)
    watch=watch.replace('e2s-cumulative-v6-20261020','e2s-'+Path(server).name)
    remote('GATE_SOURCE='+repr((Path(__file__).parent/'network_gate.py').read_text())+'\nWATCH_SOURCE='+repr(watch)+'\n'+code)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True)
    main(p.parse_args().bundle)
