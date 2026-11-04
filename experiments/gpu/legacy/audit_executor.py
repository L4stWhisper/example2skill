"""Record isolation and explicit Skill reads without exporting private runtime files."""
import json
import pwd
import subprocess
from native_config import BASE
from baseline import bench

episode = BASE / 'episodes/round0-executor'
home = BASE / 'agent-runs/round0-executor/state'
uid = home.stat().st_uid
ident = pwd.getpwuid(uid)
ep = json.loads((episode / 'episode.json').read_text())
bench.verify_inputs(episode, ep)
report = {'uid': uid, 'user': ident.pw_name, 'frozen_inputs_verified': True,
          'session_metadata': [], 'skill_reads': [], 'unreadable_paths': {}}
for line in (home.parent / 'stdout.jsonl').read_text().splitlines():
    try:
        event = json.loads(line)
    except ValueError:
        continue
    if event.get('type') in ('init', 'session', 'session_start'):
        report['session_metadata'].append({k: v for k, v in event.items()
                                           if k in ('type', 'sessionId', 'model', 'provider', 'modelId')})
    if event.get('type') == 'tool_call' and event.get('tool') == 'read':
        args = event.get('input', {})
        for k in ('filePath', 'file_path', 'path'):
            value = args.get(k, '')
            if 'task-skill/' in value:
                report['skill_reads'].append(value)
for path in (BASE / 'episodes/round0-author/artifact/submission.py',
             BASE / 'coordinator/experiments/gpu/.env',
             BASE / 'coordinator/round0-exemplar-evaluation/exemplar.py'):
    r = subprocess.run(['setpriv', f'--reuid={uid}', f'--regid={ident.pw_gid}',
                        '--clear-groups', '--no-new-privs', '--bounding-set=-all',
                        'test', '-r', str(path)], check=False)
    report['unreadable_paths'][str(path)] = r.returncode == 1
print(json.dumps(report, indent=2))
