"""Install the answer-free runtime; send executor credentials over SSH stdin."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/gpu'))
from model_config import read_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='region-9.autodl.pro')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--known-hosts', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--env', type=Path, default=ROOT / 'experiments/gpu/.env')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--runtime-only', action='store_true', help='Do not read or transmit any credentials')
    mode.add_argument('--configure-only', action='store_true', help='Only configure credentials on an installed node')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9.-]+', args.host) or not 1 <= args.port <= 65535:
        raise ValueError('Invalid SSH endpoint')
    names = ('DEEPSEEK_API_KEY', 'DEEPSEEK_BASE_URL', 'E2S_EXECUTOR_MODEL',
             'E2S_EXECUTOR_MESSAGES_BASE_URL')
    selected = {}
    if not args.runtime_only:
        values = read_env(args.env)
        selected = {name: values[name] for name in names if values.get(name)}
        if not all(selected.get(name) for name in names[:3]):
            raise ValueError('Missing configured executor credentials or model')
        if any('\n' in value or '\r' in value or '"' in value for value in selected.values()):
            raise ValueError('Unsupported environment value encoding')
    common = ['-F', 'none', '-i', str(args.identity.resolve(strict=True)),
              '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
              '-o', 'UserKnownHostsFile=' + str(args.known_hosts.resolve(strict=True))]
    ssh = ['ssh', *common, '-p', str(args.port), 'root@' + args.host]
    base = '/root/autodl-tmp/example2skill/direct-v1'
    setup = ROOT / 'experiments/gpu/lab/setup-executor-autodl.sh'
    archive = args.runtime.resolve(strict=True).with_suffix('.tar.gz')
    if not args.configure_only:
        prepare = "from pathlib import Path\np=Path(" + repr(base) + ")\n(p/'setup').mkdir(parents=True,exist_ok=True)\n(p/'private').mkdir(mode=0o700,exist_ok=True)\n"
        subprocess.run([*ssh, '/root/miniconda3/bin/python -'], input=prepare, text=True, check=True)
        for local, remote in ((archive, base + '/setup/executor-runtime.tar.gz'),
                              (setup, base + '/setup/setup-executor-autodl.sh')):
            subprocess.run(['scp', *common, '-P', str(args.port), str(local),
                            'root@' + args.host + ':' + remote], check=True)
    bootstrap = '''import hashlib,json,os,tarfile
from pathlib import Path
os.umask(0o077)
base=Path(BASE)
archive=base/'setup/executor-runtime.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
destination=base/'bundle'
if destination.exists():
    raise RuntimeError('Runtime already exists; refusing to overwrite')
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers()
    assert {m.name for m in members}=={'loop.py','native_backend.py','native_config.py','model_config.py','bench.py','config.json'}
    assert all(m.isfile() for m in members)
    destination.mkdir(mode=0o755)
    tar.extractall(destination,members=members,filter='data')
for p in destination.iterdir():
    p.chmod(0o644)
(base/'private').chmod(0o700)
print('Answer-free runtime deployed')
'''
    if not args.configure_only:
        source = 'BASE=' + repr(base) + '\nARCHIVE_SHA=' + repr(hashlib.sha256(archive.read_bytes()).hexdigest()) + '\n' + bootstrap
        subprocess.run([*ssh, '/root/miniconda3/bin/python -'], input=source, text=True, check=True)
    # No credential values in command arguments, archives, temporary files or logs.
    credential_writer = '''import json,os,sys
from pathlib import Path
os.umask(0o077)
values=json.load(sys.stdin)
path=Path('/root/autodl-tmp/example2skill/direct-v1/private/models.env')
fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,'w') as f:
    for key,value in values.items():
        f.write(key+'='+json.dumps(value)+'\\n')
print('Executor configuration stored privately')
'''
    if not args.runtime_only:
        subprocess.run([*ssh, '/root/miniconda3/bin/python -c ' + shlex.quote(credential_writer)],
                       input=json.dumps(selected), text=True, check=True)
    if not args.configure_only:
        subprocess.run([*ssh, '/bin/bash ' + base + '/setup/setup-executor-autodl.sh'], check=True)
    print('Requested setup completed; no author or exemplar uploaded')


if __name__ == '__main__':
    main()
