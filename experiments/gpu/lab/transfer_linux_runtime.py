"""Transfer verified local Linux packages, then resume only the runtime build."""
import hashlib
import concurrent.futures
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
LOCAL = ROOT / 'outputs/gpu/runtime-transfer'
REMOTE = '/data/sunjh/example2skill/setup-cumulative'
SSH = 'C:/Windows/System32/OpenSSH/ssh.exe'
PROXY = SSH + ' -o BatchMode=yes -o ConnectTimeout=10 -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
DIRECT_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
           '-o', 'ServerAliveCountMax=3', '-o', 'ClearAllForwardings=yes']
JUMP_OPTIONS = DIRECT_OPTIONS + ['-o','ProxyCommand='+PROXY]
ROUTE_FILE=LOCAL/'transport-route.json'
try:
    OPTIONS=JUMP_OPTIONS if json.loads(ROUTE_FILE.read_text())['route']=='school_vpn_jump' else DIRECT_OPTIONS
except (OSError,ValueError,KeyError):OPTIONS=DIRECT_OPTIONS


def remote(code, timeout=180):
    global OPTIONS
    preferred=OPTIONS
    other=DIRECT_OPTIONS if preferred==JUMP_OPTIONS else JUMP_OPTIONS
    p=None
    for attempt in range(6):
        candidate=preferred if attempt%2==0 else other
        try:
            p = subprocess.run([SSH, *candidate, 'laba100', 'python3 -'], input=code,
                               encoding='utf-8', capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            if attempt==5:raise RuntimeError('Both authorized SSH paths timed out')
            continue
        if p.returncode == 0:
            OPTIONS=candidate
            route='school_vpn_jump' if candidate==JUMP_OPTIONS else 'local_vpn_direct'
            ROUTE_FILE.write_text(json.dumps({'route':route,'observed_at':time.time()}))
            return p.stdout
        if attempt == 5:
            raise RuntimeError('SSH operation failed: ' + p.stderr[-500:])
        time.sleep(10)


def main():
    manifest_path = LOCAL / 'wheel-manifest.json'
    # This operator may start while the separately logged download is running.
    deadline = time.monotonic() + 4 * 3600
    while not manifest_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Local wheel download did not finish within four hours')
        time.sleep(15)
    manifest = json.loads(manifest_path.read_text())
    assets = LOCAL / 'assets'; assets.mkdir(exist_ok=True)
    node = assets / 'node-v24.21.0-linux-x64.tar.xz'
    base = 'https://nodejs.org/dist/v24.21.0/'
    if not node.exists():
        urllib.request.urlretrieve(base + node.name, node)
    with urllib.request.urlopen(base + 'SHASUMS256.txt', timeout=60) as response:
        sums = response.read().decode()
    expected = next(line.split()[0] for line in sums.splitlines() if line.split()[-1] == node.name)
    with node.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected
    files = [(LOCAL / 'wheels' / name, 'wheels/' + name, info['sha256'])
             for name, info in manifest.items()]
    files.append((node, 'assets/' + node.name, expected))
    print(remote("from pathlib import Path\np=Path(" + repr(REMOTE) + ")\n"
                 "assert not (p/'ready').exists()\n"
                 "assert not Path('/data/sunjh/example2skill/cumulative-v3-20261019/started.json').exists()\n"
                 "(p/'wheels').mkdir(exist_ok=True)\n(p/'assets').mkdir(exist_ok=True)\nprint('TRANSFER_READY')"), flush=True)
    for local, relative, expected in files:
        with local.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, local.name
    expected_files = {relative: digest for _, relative, digest in files}
    check_code = 'EXPECTED=' + repr(expected_files) + '\n' + r'''
from pathlib import Path
import hashlib,json
root=Path('/data/sunjh/example2skill/setup-cumulative')
result={}
for name,expected in EXPECTED.items():
 p=root/name
 if not p.exists():result[name]={'bytes':0,'ok':False};continue
 with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
 result[name]={'bytes':p.stat().st_size,'ok':digest==expected}
print(json.dumps(result))
'''
    for attempt in range(5):
        state = json.loads(remote(check_code))
        pending = [(p, rel, sha) for p, rel, sha in files if not state[rel]['ok']]
        print('VERIFIED_REMOTE_FILES', len(files)-len(pending), '/', len(files), flush=True)
        if not pending:
            break
        lanes = [[] for _ in range(4)]
        lane_bytes = [0]*4
        for local, relative, _ in sorted(pending,key=lambda item:item[0].stat().st_size,reverse=True):
            size = state[relative]['bytes']
            # Resume only a partial prefix. A complete incorrect file is replaced.
            resume = 0 < size < local.stat().st_size
            lane=min(range(4),key=lambda i:lane_bytes[i])
            lanes[lane].append(('-put -a "' if resume else '-put "') + str(local).replace('\\', '/')
                               + '" "' + REMOTE + '/' + relative + '"')
            lane_bytes[lane]+=local.stat().st_size-size if resume else local.stat().st_size
        print('PARALLEL_TRANSFER_FILES', len(pending), 'LANE_BYTES', lane_bytes, flush=True)
        def send(commands):
            if commands:
                try:
                    # Bound in-flight data on this slow VPN so control SSH and
                    # API traffic are not buried behind a large upload queue.
                    return subprocess.run(['C:/Windows/System32/OpenSSH/sftp.exe', *OPTIONS,
                                           '-R', '8', '-B', '32768', '-b', '-', 'laba100'],
                                          input='\n'.join(commands)+'\n', encoding='utf-8', timeout=14400).returncode
                except subprocess.TimeoutExpired:
                    return 124
            return 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            print('SFTP_LANE_EXIT_CODES',list(pool.map(send,lanes)),flush=True)
    final = json.loads(remote(check_code))
    assert all(item['ok'] for item in final.values()), 'Remote file hash mismatch'
    original = (ROOT / 'experiments/gpu/lab/Dockerfile.cumulative').read_text()
    lines = original.splitlines()
    replacement = []
    for line in lines:
        if line.startswith('RUN pip install --timeout 120'):
            replacement.append('RUN --mount=type=bind,source=wheels,target=/opt/wheels pip install --no-index --find-links=/opt/wheels pip==25.3 setuptools wheel')
        elif line.startswith('RUN --mount=type=cache'):
            replacement.append('RUN --mount=type=bind,source=wheels,target=/opt/wheels pip install --no-index --find-links=/opt/wheels --no-build-isolation torch==2.8.0 triton==3.4.0 PyYAML gpustat numpy matplotlib==3.10.3 ninja==1.13.2')
        elif line.startswith('RUN curl '):
            replacement.append('RUN --mount=type=bind,source=assets,target=/opt/assets tar -xJf /opt/assets/node-v24.21.0-linux-x64.tar.xz -C /opt/e2s-runtime')
        else:
            replacement.append(line)
    dockerfile = '\n'.join(replacement) + '\n'
    (LOCAL / 'Dockerfile.offline').write_text(dockerfile)
    receipt = {'wheel_count': len(manifest), 'transferred_bytes': sum(p.stat().st_size for p, _, _ in files),
               'dockerfile_sha256': hashlib.sha256(dockerfile.encode()).hexdigest(), 'files': manifest}
    print(remote('DOCKERFILE=' + repr(dockerfile) + '\nRECEIPT=' + repr(receipt) + '\n' + r'''
from pathlib import Path
import json,subprocess,time
p=Path('/data/sunjh/example2skill/setup-cumulative')
assert not (p/'ready').exists()
assert not Path('/data/sunjh/example2skill/cumulative-v3-20261019/started.json').exists()
old=p/'Dockerfile.online-original'
if not old.exists():old.write_bytes((p/'Dockerfile').read_bytes())
(p/'Dockerfile').write_text(DOCKERFILE)
(p/'offline-transfer.json').write_text(json.dumps(RECEIPT,indent=2))
log=p/'build.log'
if log.exists():log.rename(p/('build-online-'+str(int(time.time()))+'.log'))
check=subprocess.run(['tmux','has-session','-t','e2s-cumulative-build'],capture_output=True)
assert check.returncode!=0,'Previous runtime build still running'
subprocess.run(['tmux','new-session','-d','-s','e2s-cumulative-build','bash',str(p/'build.sh')],check=True)
print('OFFLINE_RUNTIME_BUILD_STARTED')
'''), flush=True)
    (LOCAL / 'transfer-complete.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
