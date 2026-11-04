"""Deploy the public six-task package to AutoDL and start its tmux coordinator."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

SERVER_BASE = '/root/autodl-tmp/example2skill/direct-v1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='region-9.autodl.pro')
    parser.add_argument('--port', type=int, default=35546)
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--known-hosts', type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9.-]+', args.host) or not 1 <= args.port <= 65535:
        raise ValueError('Invalid SSH endpoint')
    bundle = args.bundle.resolve(strict=True)
    archive = bundle.with_suffix('.tar.gz')
    policy = json.loads((bundle / 'protocol-freeze.json').read_text(encoding='utf-8'))
    if policy['server_output'] != SERVER_BASE + '/suites/additional-six-v1':
        raise ValueError('Unexpected suite destination')
    ssh_common = ['-F', 'none', '-i', str(args.identity.resolve(strict=True)),
                  '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
    if args.known_hosts:
        ssh_common += ['-o', 'UserKnownHostsFile=' + str(args.known_hosts.resolve(strict=True))]
    ssh = ['ssh', *ssh_common, '-p', str(args.port), 'root@' + args.host]

    def remote(source, timeout=120):
        result = subprocess.run([*ssh, '/root/miniconda3/bin/python -'], input=source,
                                text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            # Remote bootstrap scripts do not read or print credential contents.
            raise RuntimeError((result.stderr or result.stdout)[-3000:])
        return result.stdout

    remote('from pathlib import Path\nPath(' + repr(SERVER_BASE + '/suites') + ').mkdir(parents=True, exist_ok=True)\n')
    remote_archive = SERVER_BASE + '/suites/additional-six-v1.tar.gz'
    subprocess.run(['scp', *ssh_common, '-P', str(args.port), str(archive),
                    'root@' + args.host + ':' + remote_archive], check=True, timeout=120)
    expected_archive = hashlib.sha256(archive.read_bytes()).hexdigest()
    expected_policy = hashlib.sha256((bundle / 'protocol-freeze.json').read_bytes()).hexdigest()
    source = '''import hashlib,json,os,subprocess,tarfile,time
from pathlib import Path, PurePosixPath
os.umask(0o077)
base=Path(BASE)
archive=Path(ARCHIVE)
root=Path(DESTINATION)
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA, 'Archive changed in transit'
for name in ('loop.py','native_backend.py','native_config.py','bench.py','config.json'):
    assert (base/'bundle'/name).is_file(), 'Existing native runtime missing: '+name
assert (base/'private/models.env').is_file(), 'Existing private model configuration missing'
if root.exists():
    assert (root/'protocol-freeze.json').is_file(), 'Non-suite directory exists; refusing overwrite'
    assert hashlib.sha256((root/'protocol-freeze.json').read_bytes()).hexdigest()==POLICY_SHA, 'Existing suite differs'
else:
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        for member in members:
            name=PurePosixPath(member.name)
            assert not name.is_absolute() and '..' not in name.parts and member.isfile(), 'Unsafe archive entry'
        root.mkdir(mode=0o700)
        tar.extractall(root, members=members, filter='data')
policy=json.loads((root/'protocol-freeze.json').read_text())
for name,digest in {**policy['input_files'],**policy['runner_files']}.items():
    path=root/name
    assert not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==digest, 'Input mismatch: '+name
session='e2s-additional-six-v1'
running=subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode==0
status=json.loads((root/'status.json').read_text()) if (root/'status.json').is_file() else {}
if running or status.get('phase') in ('completed','completed_with_failures'):
    print(json.dumps({'remote_root':str(root),'already_running':running,'status':status}))
else:
    python='/root/miniconda3/bin/python'
    probe_env=dict(os.environ,PYTHONPATH=str(base.parent/'runtime/python'))
    value=json.loads(subprocess.check_output([python,'-m','gpustat','--json'],env=probe_env,text=True))
    (root/'deployment-gpu.json').write_text(json.dumps(value,indent=2))
    gpu=next(g for g in value['gpus'] if g['index']==0)
    assert not gpu.get('processes') and gpu['memory.used']<gpu['memory.total'], 'GPU 0 occupied; not starting'
    runtime={'gpu_index':0,'gpu_uuid':gpu['uuid'],'name':gpu['name']}
    runtime_path=root/'runtime-config.json'
    if runtime_path.exists():
        assert json.loads(runtime_path.read_text())==runtime, 'Pinned physical GPU changed'
    else:
        runtime_path.write_text(json.dumps(runtime,indent=2))
    ninja=base.parent/'runtime/ninja-1.13.2/bin/ninja'
    assert ninja.is_file(), 'Shared Ninja missing'
    subprocess.run([str(ninja),'--version'],check=True)
    (root/'runtime-snapshot.json').write_text(json.dumps({
        'created_at':time.time(),'files':{name:hashlib.sha256((base/'bundle'/name).read_bytes()).hexdigest()
            for name in ('loop.py','native_backend.py','native_config.py','bench.py','config.json')},
        'gpu':runtime},indent=2))
    subprocess.run(['tmux','new-session','-d','-s',session,'/bin/bash',str(root/'start-operator-suite.sh')],check=True)
    print(json.dumps({'remote_root':str(root),'session':session,'gpu':runtime,'started':True}))
'''
    assignments = '\n'.join(name + '=' + repr(value) for name, value in {
        'BASE': SERVER_BASE, 'ARCHIVE': remote_archive,
        'DESTINATION': policy['server_output'], 'ARCHIVE_SHA': expected_archive,
        'POLICY_SHA': expected_policy}.items())
    output = remote(assignments + '\n' + source)
    deployment = {'observed_at': time.time(), 'ssh_host': args.host, 'ssh_port': args.port,
                  'remote_root': policy['server_output'], 'protocol_sha256': expected_policy,
                  'archive_sha256': expected_archive, 'bootstrap_stdout': output}
    (bundle.parent / 'deployment.json').write_text(json.dumps(deployment, indent=2) + '\n', encoding='utf-8')
    print(output.strip())


if __name__ == '__main__':
    main()
