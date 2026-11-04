"""Download the A100 Linux/Python 3.12 wheelhouse on the local workstation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / 'outputs/gpu/runtime-transfer/wheels'


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    scratch = DEST.parent / 'tmp'; scratch.mkdir(exist_ok=True)
    child_env = dict(os.environ, TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch),
                     PIP_CACHE_DIR=str(DEST.parent / 'pip-cache'))
    # pip evaluates some dependency markers on the downloading host. Include
    # Torch's Linux-only NVIDIA requirements explicitly when running on Windows.
    from packaging.requirements import Requirement
    from packaging.markers import default_environment
    env = default_environment()
    env.update(sys_platform='linux', platform_system='Linux', platform_machine='x86_64',
               python_version='3.12', python_full_version='3.12.0')
    with urllib.request.urlopen('https://pypi.org/pypi/torch/2.8.0/json', timeout=45) as response:
        metadata = json.load(response)
    requirements = ['pip==25.3', 'setuptools', 'wheel', 'torch==2.8.0', 'triton==3.4.0', 'PyYAML',
                    'blessed', 'psutil', 'nvidia-ml-py',
                    'numpy', 'matplotlib==3.10.3', 'ninja==1.13.2']
    for raw in metadata['info']['requires_dist']:
        req = Requirement(raw)
        if req.name.startswith('nvidia-') and (not req.marker or req.marker.evaluate(env)):
            requirements.append(req.name + str(req.specifier))
    cmd = [sys.executable, '-m', 'pip', 'download', '--dest', str(DEST), '--only-binary=:all:',
           '--python-version', '312', '--implementation', 'cp', '--abi', 'cp312',
           '--index-url', 'https://pypi.org/simple', '--timeout', '90', '--retries', '5']
    for platform in ('manylinux_2_28_x86_64', 'manylinux_2_27_x86_64', 'manylinux2014_x86_64',
                     'manylinux_2_17_x86_64', 'manylinux2010_x86_64', 'linux_x86_64'):
        cmd.extend(['--platform', platform])
    subprocess.run(cmd + requirements, check=True, env=child_env)
    # gpustat publishes a small pure-Python sdist rather than a wheel.
    with urllib.request.urlopen('https://pypi.org/pypi/gpustat/1.1.1/json', timeout=45) as response:
        gpustat = json.load(response)
    source = next(item for item in gpustat['urls'] if item['packagetype'] == 'sdist')
    urllib.request.urlretrieve(source['url'], DEST / source['filename'])
    manifest = {}
    for wheel in DEST.iterdir():
        name = 'gpustat' if wheel.name.startswith('gpustat-') else wheel.name.split('-')[0]
        with urllib.request.urlopen('https://pypi.org/pypi/' + name + '/json', timeout=45) as response:
            data = json.load(response)
        expected = next(item['digests']['sha256'] for files in data['releases'].values()
                        for item in files if item['filename'] == wheel.name)
        digest = hashlib.file_digest(wheel.open('rb'), 'sha256').hexdigest()
        if digest != expected:
            raise RuntimeError('PyPI SHA256 mismatch: ' + wheel.name)
        manifest[wheel.name] = {'sha256': digest, 'bytes': wheel.stat().st_size}
    (DEST.parent / 'wheel-manifest.json').write_text(json.dumps(manifest, indent=2))
    print('VERIFIED_WHEELHOUSE', len(manifest), flush=True)


if __name__ == '__main__':
    main()
