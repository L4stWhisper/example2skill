"""Download only verified public deliveries; optionally follow the queue."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'skills/example2skill/scripts'))
import bench

REMOTE = r'''
import hashlib,json,os,tarfile
from pathlib import Path
os.umask(0o077)
base=Path('/root/autodl-tmp/example2skill/direct-v1')
root=base/'suites/additional-six-v1'
status=json.loads((root/'status.json').read_text())
sys_paths=['status.json','protocol-freeze.json','runtime-config.json','runtime-snapshot.json','results.json']
paths=[root/name for name in sys_paths if (root/name).is_file()]
allowed={'submission.py','report.md','evaluation.json','reference.json','delivery.json'}
tasks=set(json.loads((root/'protocol-freeze.json').read_text())['tasks'])
if (root/'solutions').is_dir():
    for task in (root/'solutions').iterdir():
        assert task.is_dir() and not task.is_symlink() and task.name in tasks
        if not (task/'delivery.json').is_file():continue
        for p in task.iterdir():
            assert p.is_file() and not p.is_symlink() and p.name in allowed
            paths.append(p)
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('private_config_reader',base/'bundle/model_config.py')
module=module_from_spec(spec);spec.loader.exec_module(module)
secret=module.read_env(base/'private/models.env')['DEEPSEEK_API_KEY'].encode()
for p in paths:
    assert p.is_file() and not p.is_symlink()
    assert secret not in p.read_bytes(), 'Credential found in export; refusing to publish'
export=root/'public-deliveries.tar.gz'
if export.exists():
    assert export.is_file() and not export.is_symlink()
    export.chmod(0o600)
with tarfile.open(export,'w:gz') as tar:
    for p in paths:tar.add(p,arcname=p.relative_to(root).as_posix())
print(json.dumps({'archive':str(export),'sha256':hashlib.sha256(export.read_bytes()).hexdigest(),
    'phase':status['phase'],'active_task':status.get('active_task'),'files':len(paths)}))
'''


def verify_deliveries(staging):
    for task in (staging / 'solutions').glob('*'):
        delivery = json.loads((task / 'delivery.json').read_text())
        score = json.loads((task / 'evaluation.json').read_text())
        digest = hashlib.sha256((task / 'submission.py').read_bytes()).hexdigest()
        if delivery['status'] != 'passed' or score['status'] != 'passed':
            raise ValueError('Refusing unaccepted solution')
        if digest != delivery['submission_sha256'] or digest != score['submission_sha256']:
            raise ValueError('Delivery code hash mismatch')
        if [bench.accepted_score(run) for run in score['runs']] != score['samples_us']:
            raise ValueError('Delivery is not a complete passing pipeline')


def render_results(output, policy, phase):
    rows = []
    for task_id in policy['tasks']:
        path = output / 'solutions' / task_id / 'delivery.json'
        if path.is_file():
            rec = json.loads(path.read_text())
            ref = json.loads((path.parent / 'reference.json').read_text())
            speedup = f"{rec['speedup_vs_reference']:.3f}×" if rec['speedup_vs_reference'] else '—'
            ref_us = ref.get('median_us')
            ref_text = f'{ref_us:.3f}' if isinstance(ref_us, (int, float)) else '—'
            rows.append(f"| {task_id} | {ref_text} | {rec['median_us']:.3f} | {speedup} | [submission.py](solutions/{task_id}/submission.py) |")
        else:
            rows.append(f'| {task_id} | — | — | — | 尚未验收 |')
    state_text = '六题均已通过独立完整验收，代码与评分回执已同步。' if phase == 'completed' else '仅展示已通过独立完整验收的代码；其他题目尚无可交付结果。'
    text = '# 六题 GPU 优化结果\n\n' + f'当前队列状态：`{phase}`。{state_text}\n\n'
    text += '| 任务 | Reference（μs） | 优化解（μs） | 加速比 | 代码 |\n|---|---:|---:|---:|---|\n'
    text += '\n'.join(rows) + '\n\n'
    text += '设备与环境见 runtime-config.json、runtime-snapshot.json。开发允许公开评测反馈；最终验收为一次完整流水线，内部多次 CUDA 计时。未进行线上打榜或隐藏用例评测，不据此声明全局最优。Skill 固定，不回传作者训练。\n'
    if (output / 'isolation-audit.json').is_file():
        text += '\n隔离说明：运行中发现结果同步归档曾为 0644，执行 UID 能读取归档；已修复为 0600 并复查不可读。工具日志未发现显式归档/交付目录路径提及，但未进行完整系统调用审计，不能据此严格证明此前不存在读取。见 [isolation-audit.json](isolation-audit.json)。\n'
    (output / 'RESULTS.md').write_text(text, encoding='utf-8')


def sync_once(args):
    common = ['-F', 'none', '-i', str(args.identity.resolve(strict=True)),
              '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
              '-o', 'UserKnownHostsFile=' + str(args.known_hosts.resolve(strict=True))]
    remote = subprocess.run(['ssh', *common, '-p', str(args.port), 'root@' + args.host,
                             '/root/miniconda3/bin/python -'], input=REMOTE,
                            text=True, capture_output=True, timeout=90)
    if remote.returncode:
        raise RuntimeError(remote.stderr[-1500:])
    metadata = json.loads(remote.stdout)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'public-deliveries.tar.gz'
    subprocess.run(['scp', *common, '-P', str(args.port),
                    'root@' + args.host + ':' + metadata['archive'], str(archive)],
                   check=True, capture_output=True, timeout=90)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != metadata['sha256']:
        raise ValueError('Export changed in transit')
    staging = output / '.sync-staging' / uuid.uuid4().hex
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar.getmembers():
                path = PurePosixPath(member.name)
                if path.is_absolute() or PureWindowsPath(member.name).drive or '\\' in member.name or '..' in path.parts or not member.isfile():
                    raise ValueError('Unsafe export archive')
            tar.extractall(staging, filter='data')
        verify_deliveries(staging)
        for source in staging.rglob('*'):
            if source.is_file():
                destination = output / source.relative_to(staging)
                if not destination.resolve().is_relative_to(output):
                    raise ValueError('Export destination escaped output folder')
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        policy = json.loads((output / 'protocol-freeze.json').read_text())
        render_results(output, policy, metadata['phase'])
    finally:
        if staging.resolve().is_relative_to(output / '.sync-staging'):
            shutil.rmtree(staging)
    print(json.dumps(metadata), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='region-9.autodl.pro')
    parser.add_argument('--port', type=int, default=20094)
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--known-hosts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=int, default=60)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9.-]+', args.host) or not 1 <= args.port <= 65535 or args.interval < 15:
        raise ValueError('Invalid monitor configuration')
    while True:
        try:
            result = sync_once(args)
            if not args.watch or result['phase'] in ('completed', 'completed_with_failures'):
                return
        except (RuntimeError, subprocess.SubprocessError, ValueError, OSError) as exc:
            if not args.watch:
                raise
            print(json.dumps({'error':str(exc),'observed_at':time.time()}), flush=True)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
