"""Deploy frozen AUC inputs; reuse private model config without transferring keys."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='region-9.autodl.pro')
    p.add_argument('--port', type=int, default=20094)
    p.add_argument('--identity', type=Path, required=True)
    p.add_argument('--known-hosts', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--author-base-url', help='Optional non-secret API URL override')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9.-]+', args.host) or not 1 <= args.port <= 65535:
        raise ValueError('Invalid SSH endpoint')
    bundle = args.bundle.resolve(strict=True)
    archive = bundle.with_suffix('.tar.gz')
    policy = json.loads((bundle/'protocol-freeze.json').read_text(encoding='utf-8'))
    destination = policy['server_output']
    if not re.fullmatch(r'/root/autodl-tmp/example2skill/direct-v1/suites/auc-evolution-v[1-9][0-9]*', destination):
        raise ValueError('Unexpected destination')
    common = ['-F', 'none', '-i', str(args.identity.resolve(strict=True)), '-o', 'IdentitiesOnly=yes',
              '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
              '-o', 'UserKnownHostsFile='+str(args.known_hosts.resolve(strict=True))]
    ssh = ['ssh', *common, '-p', str(args.port), 'root@'+args.host]
    def remote(source):
        r = subprocess.run([*ssh, '/root/miniconda3/bin/python -'], input=source,
                           text=True, encoding='utf-8', capture_output=True, timeout=120)
        if r.returncode:
            raise RuntimeError((r.stderr or r.stdout)[-3000:])
        return r.stdout
    remote('import os\nfrom pathlib import Path\nos.umask(0o077)\n'
           'p=Path('+repr(destination)+')\n'
           'assert not p.exists(), "Existing experiment: refusing overwrite/restart"\n'
           'p.parent.mkdir(parents=True,exist_ok=True)\n'
           'a=p.with_suffix(".tar.gz")\n'
           'assert not a.exists(), "Existing upload: inspect before reuse"\n'
           'a.touch(mode=0o600)\n')
    remote_archive = destination+'.tar.gz'
    subprocess.run(['scp', *common, '-P', str(args.port), str(archive),
                    'root@'+args.host+':'+remote_archive], check=True, timeout=120)
    assignments = '\n'.join(k+'='+repr(v) for k,v in {
        'DEST': destination, 'ARCHIVE_SHA': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'AUTHOR_URL': args.author_base_url}.items())
    source = r'''
import hashlib,json,os,shlex,subprocess,tarfile
from pathlib import Path,PurePosixPath
os.umask(0o077)
root=Path(DEST);archive=root.with_suffix('.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
archive.chmod(0o600)
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers()
    for m in members:
        n=PurePosixPath(m.name)
        assert m.isfile() and not n.is_absolute() and '..' not in n.parts
    root.mkdir(mode=0o700)
    tar.extractall(root,members=members,filter='data')
policy=json.loads((root/'protocol-freeze.json').read_text())
for name,digest in {**policy['input_files'],**policy['runner_files']}.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
base=Path(policy['training_base'])
config=json.loads((base/'bundle/config.json').read_text())
assert config.get('engine')=='unix', 'This runner requires the native Unix backend'
if AUTHOR_URL:config['author_base_url']=AUTHOR_URL
(root/'config.json').write_text(json.dumps(config,indent=2))
runtime=Path(config['runtime'])
python=config['python']
env=dict(os.environ,PYTHONPATH=str(runtime/'python'))
# Check only credential names; never print or copy credential contents.
import sys
sys.path.insert(0,str(root))
from model_config import read_env
values=read_env(base/'private/models.env')
required=('E2S_AUTHOR_API_KEY','E2S_AUTHOR_MODEL','DEEPSEEK_API_KEY','E2S_EXECUTOR_MODEL')
missing=[k for k in required if not values.get(k)]
assert not missing, 'Missing model settings: '+','.join(missing)
assert (runtime/'zcode-3.14.4/squashfs-root/resources/glm/zcode.cjs').is_file(), 'Restore shared Z-code first'
assert (runtime/'ninja-1.13.2/bin/ninja').is_file(), 'Shared Ninja missing'
subprocess.run([python,'-c','import matplotlib'],env=env,check=True)
gpu_state=json.loads(subprocess.check_output([python,'-m','gpustat','--json'],env=env,text=True))
(root/'deployment-gpu.json').write_text(json.dumps(gpu_state,indent=2))
g=next(g for g in gpu_state['gpus'] if g['index']==0)
assert not g.get('processes') and g['memory.used']<g['memory.total'], 'GPU 0 occupied'
(root/'runtime-config.json').write_text(json.dumps({'gpu_index':0,'gpu_uuid':g['uuid'],'name':g['name']}))
(root/'runtime-snapshot.json').write_text(json.dumps({'config_sha256':hashlib.sha256((root/'config.json').read_bytes()).hexdigest(),'gpu':g['uuid']}))
session='e2s-'+root.name
assert subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode!=0
command='umask 077; export PYTHONPATH='+shlex.quote(str(runtime/'python'))+'; exec '+shlex.quote(python)+' '+shlex.quote(str(root/'auc_runner.py'))+' --root '+shlex.quote(str(root))+' >> '+shlex.quote(str(root/'coordinator.log'))+' 2>&1'
subprocess.run(['tmux','new-session','-d','-s',session,'/bin/bash','-c',command],check=True)
print(json.dumps({'started':True,'session':session,'root':str(root),'gpu_uuid':g['uuid']}))
'''
    result = remote(assignments+'\n'+source)
    (bundle.parent/'deployment.json').write_text(result, encoding='utf-8')
    print(result.strip())


if __name__ == '__main__':
    main()
