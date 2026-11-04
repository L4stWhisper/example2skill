"""Forced SSH command: fixed public packages and fixed runtime build only."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time

BASE=Path('/data/sunjh/example2skill')
SETUP=BASE/'setup-cumulative'
PROJECT=BASE/'cumulative-v3-20261019'
CONFIG=BASE/'network/runtime-transfer-manifest.json'


def reply(value):
    print(json.dumps(value),flush=True)


def target(name,files):
    if name not in files:raise ValueError('File not in public package allowlist')
    relative=PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid path')
    p=SETUP/name
    if not p.resolve().is_relative_to(SETUP.resolve()):raise ValueError('Path escapes setup')
    for item in [p,*list(p.parents)[:len(relative.parts)]]:
        if item.is_symlink():raise ValueError('Symlink package path')
    return p


def states(files,verify=False):
    result={}
    for name,info in files.items():
        p=target(name,files);size=p.stat().st_size if p.exists() else 0
        ok=False
        if verify and p.exists() and size==info['bytes']:
            with p.open('rb') as stream:ok=hashlib.file_digest(stream,'sha256').hexdigest()==info['sha256']
        result[name]={'bytes':size,'verified':ok}
    return result


def revoke(config):
    path=Path('/home/sunjh/.ssh/authorized_keys')
    expected=config['restricted_public_key']
    text=path.read_text()
    lines=[line for line in text.splitlines() if not line.endswith(expected)]
    if len(lines)==len(text.splitlines()):return False
    if path.read_text()!=text:raise RuntimeError('Authorized keys changed concurrently')
    temporary=path.with_name('authorized_keys.e2s-runtime.tmp')
    temporary.write_text('\n'.join(lines)+'\n');temporary.chmod(0o600);temporary.replace(path)
    return True


def activate(config):
    if (SETUP/'ready').exists() or (PROJECT/'started.json').exists():
        return {'ok':True,'already_initialized':True,'temporary_key_revoked':revoke(config)}
    active=subprocess.run(['tmux','has-session','-t','e2s-cumulative-build'],capture_output=True).returncode==0
    if active:return {'ok':True,'build_already_running':True,'temporary_key_revoked':revoke(config)}
    status=states(config['files'],verify=True)
    if not all(item['verified'] for item in status.values()):raise RuntimeError('Package hash verification failed')
    for folder in ('wheels','assets'):
        actual={folder+'/'+p.name for p in (SETUP/folder).iterdir()}
        expected={name for name in config['files'] if name.startswith(folder+'/')}
        if actual!=expected:raise RuntimeError('Unexpected package directory entry')
    dsh=SETUP/'runtime-dsh/node_modules/@deepseek-ai/dsh/package.json'
    if json.loads(dsh.read_text())['version']!='0.2.0-rc.2':raise RuntimeError('DSh version mismatch')
    launch=PROJECT/'launch.sh';text=launch.read_text()
    marker="python3 - <<'PY'"
    if 'network_gate.py' not in text:
        if text.count(marker)!=1:raise RuntimeError('Unexpected queue script')
        (PROJECT/'launch-before-network-gate.sh').write_text(text)
        subprocess.run(['tmux','kill-session','-t','e2s-cumulative-v3'],check=False,capture_output=True)
        launch.write_text(text.replace(marker,'python3 '+str(BASE/'network/network_gate.py')+' --root '+str(PROJECT)+'\n'+marker,1));launch.chmod(0o700)
    if subprocess.run(['tmux','has-session','-t','e2s-cumulative-v3'],capture_output=True).returncode!=0:
        cmd='exec bash '+shlex.quote(str(launch))+' >> '+shlex.quote(str(PROJECT/'coordinator.log'))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s','e2s-cumulative-v3','bash','-c',cmd],check=True)
    original=SETUP/'Dockerfile.online-original'
    if not original.exists():original.write_bytes((SETUP/'Dockerfile').read_bytes())
    dockerfile=(BASE/'network/Dockerfile.runtime-offline').read_text()
    (SETUP/'Dockerfile').write_text(dockerfile)
    receipt={'files':config['files'],'verified_bytes':sum(v['bytes'] for v in config['files'].values()),
             'dockerfile_sha256':hashlib.sha256(dockerfile.encode()).hexdigest(),'time':time.time()}
    (SETUP/'offline-transfer.json').write_text(json.dumps(receipt,indent=2))
    log=SETUP/'build.log'
    if log.exists():log.rename(SETUP/('build-online-'+str(int(time.time()))+'.log'))
    subprocess.run(['tmux','new-session','-d','-s','e2s-cumulative-build','bash',str(SETUP/'build.sh')],check=True)
    return {'ok':True,'offline_build_started':True,'temporary_key_revoked':revoke(config)}


def main():
    if os.getuid()!=1045:raise RuntimeError('Must run as sunjh')
    os.umask(0o077)
    config=json.loads(CONFIG.read_text())
    header=sys.stdin.buffer.readline(8193)
    if len(header)>8192:raise ValueError('Header too long')
    request=json.loads(header)
    action=request.get('action')
    if action=='stat':reply({'ok':True,'files':states(config['files'],request.get('verify') is True)});return
    if action=='activate':reply(activate(config));return
    if action!='upload':raise ValueError('Unsupported action')
    if (PROJECT/'started.json').exists() or (SETUP/'ready').exists():raise RuntimeError('Runtime already initialized')
    name=request['name'];p=target(name,config['files']);info=config['files'][name]
    offset=request['offset']
    if type(offset) is not int or not 0<=offset<=info['bytes']:raise ValueError('Invalid upload offset')
    actual=p.stat().st_size if p.exists() else 0
    if offset and actual!=offset:raise ValueError('Offset no longer matches destination')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('r+b' if offset else 'wb') as stream:
        stream.seek(offset);remaining=info['bytes']-offset
        while remaining:
            chunk=sys.stdin.buffer.read(min(1024*1024,remaining))
            if not chunk:raise RuntimeError('Incomplete upload; prefix retained')
            stream.write(chunk);remaining-=len(chunk)
        stream.flush();os.fsync(stream.fileno())
    with p.open('rb') as stream:ok=hashlib.file_digest(stream,'sha256').hexdigest()==info['sha256']
    reply({'ok':ok,'name':name,'bytes':p.stat().st_size,'sha256_verified':ok})


if __name__=='__main__':
    try:main()
    except Exception as error:
        reply({'ok':False,'error_type':type(error).__name__})
        raise SystemExit(1)
