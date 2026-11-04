"""Add verified public build prerequisites and resume this project's image build."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile


def main():
    folder = Path('outputs/gpu/runtime-transfer/build-fix')
    files = {}
    for path in folder.glob('*.whl'):
        with zipfile.ZipFile(path) as archive:
            metadata = archive.read(next(n for n in archive.namelist() if n.endswith('/METADATA'))).decode()
        fields = dict(line.split(': ', 1) for line in metadata.splitlines() if line.startswith(('Name: ', 'Version: ')))
        with urllib.request.urlopen('https://pypi.org/pypi/' + fields['Name'] + '/' + fields['Version'] + '/json', timeout=30) as response:
            official = json.load(response)
        expected = next(item['digests']['sha256'] for item in official['urls'] if item['filename'] == path.name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        if fields['Name'].lower().replace('-', '_') in ('setuptools_scm', 'vcs_versioning'):
            files[path.name] = {'sha256': expected, 'data': base64.b64encode(path.read_bytes()).decode()}
    assert len(files) == 2
    code = 'FILES=' + repr(files) + '\n' + r'''
from pathlib import Path
import base64,hashlib,json,subprocess,time
p=Path('/data/sunjh/example2skill/setup-cumulative')
assert not (p/'ready').exists()
assert not Path('/data/sunjh/example2skill/cumulative-v3-20261019/started.json').exists()
assert subprocess.run(['tmux','has-session','-t','e2s-cumulative-build'],capture_output=True).returncode != 0
for name,info in FILES.items():
 data=base64.b64decode(info['data']);assert hashlib.sha256(data).hexdigest()==info['sha256']
 (p/'wheels'/name).write_bytes(data)
f=p/'Dockerfile';old=f.read_text()
needle='pip==25.3 setuptools wheel'
assert needle in old
f.with_name('Dockerfile.before-gpustat-fix').write_text(old)
f.write_text(old.replace(needle,needle+' setuptools_scm'))
log=p/'build.log'
if log.exists():log.rename(p/('build.gpustat-failed-'+str(int(time.time()))+'.log'))
receipt={'build_fix':'setuptools_scm and vcs_versioning','verified_files':{n:v['sha256'] for n,v in FILES.items()},'time':time.time()}
(p/'gpustat-build-fix.json').write_text(json.dumps(receipt,indent=2))
subprocess.run(['tmux','new-session','-d','-s','e2s-cumulative-build','bash '+str(p/'build.sh')],check=True)
print(json.dumps({'public_build_dependencies_verified':True,'offline_build_restarted':True}))
'''
    ssh = 'C:/Windows/System32/OpenSSH/ssh.exe'
    proxy = ssh + ' -o BatchMode=yes -o ConnectTimeout=10 -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
    result = subprocess.run([ssh, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ClearAllForwardings=yes', '-o', 'ProxyCommand='+proxy, 'laba100', 'python3 -'], input=code, encoding='utf-8', capture_output=True, timeout=100)
    print(result.stdout)
    if result.returncode:
        print(result.stderr[-1500:])
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
