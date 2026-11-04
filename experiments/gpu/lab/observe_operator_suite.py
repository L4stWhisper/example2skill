"""Read public progress/score summaries without printing model or secret files."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

PROBE = r'''
import hashlib,importlib.util,json,time
from pathlib import Path
base=Path('/root/autodl-tmp/example2skill/direct-v1')
root=base/'suites/additional-six-v1'
status=json.loads((root/'status.json').read_text()) if (root/'status.json').is_file() else {}
details={}
for task in sorted((root/'tasks').glob('*')):
    item={}
    for role in ('reference','executor','evaluation'):
        p=task/'runs'/role/'receipt.json'
        if p.is_file():
            rec=json.loads(p.read_text())
            item[role]={k:rec.get(k) for k in ('status','exit_code','wall_seconds','cleanup_rc')}
        p=task/'runs'/role/'runtime-preflight.json'
        if p.is_file():item[role+'_preflight_rc']=json.loads(p.read_text()).get('rc')
    for role in ('reference','executor'):
        p=task/role/'coordinator-evaluation.json'
        if p.is_file():
            rec=json.loads(p.read_text())
            item[role+'_score']={k:rec.get(k) for k in ('status','median_us','samples_us','submission_sha256')}
    p=task/'runs/executor/stdout.jsonl'
    if p.is_file():
        item['executor_log_bytes']=p.stat().st_size
        tools={};skill_reads=0;events={};messages=[]
        for line in p.read_text().splitlines():
            try:rec=json.loads(line)
            except ValueError:continue
            event=rec.get('type','unknown');events[event]=events.get(event,0)+1
            if event=='text' and isinstance(rec.get('text'),str):messages.append(rec['text'])
            if event=='tool_call':
                name=rec.get('tool','unknown');tools[name]=tools.get(name,0)+1
                payload=rec.get('input',{})
                if 'task-skill/SKILL.md' in json.dumps(payload):skill_reads+=1
        item['event_counts']=events
        item['tool_counts']=tools
        item['skill_read_tool_calls']=skill_reads
        item['public_progress_messages']=[message[:1600] for message in messages[-2:]]
    p=task/'executor/submission.py'
    if p.is_file() and not p.is_symlink():
        item['source_bytes']=p.stat().st_size
        item['source_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    p=task/'executor/report.md'
    if p.is_file() and not p.is_symlink():item['report_bytes']=p.stat().st_size
    candidates=[]
    work=task/'executor'
    paths=list(work.glob('*.json'))+list((work/'results').glob('*.json'))+list((work/'reports').glob('*.json'))
    for p in paths:
        if p.is_symlink() or p.stat().st_size>5000000:continue
        try:rec=json.loads(p.read_text())
        except (ValueError,UnicodeError):continue
        if isinstance(rec,dict) and 'median_us' in rec and 'submission_sha256' in rec:
            candidates.append({'path':str(p.relative_to(work)),'status':rec.get('status'),
                'median_us':rec.get('median_us'),'sha256':rec.get('submission_sha256'),'mtime':p.stat().st_mtime})
    item['development_reports']=len(candidates)
    item['latest_reports']=sorted(candidates,key=lambda r:r['mtime'])[-3:]
    details[task.name]=item
result={'observed_at':time.time(),'status':status,'details':details}
p=root/'results.json'
if p.is_file():
    rec=json.loads(p.read_text())
    result['final']={'passed':rec['passed'],'total':rec['total'],
        'tasks':{k:{field:v.get(field) for field in ('status','submission_sha256','speedup_vs_reference','executor_wall_seconds','error')}
                 for k,v in rec['tasks'].items()}}
payload=json.dumps(result)
spec=importlib.util.spec_from_file_location('progress_config_reader',base/'bundle/model_config.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
secret=module.read_env(base/'private/models.env')['DEEPSEEK_API_KEY']
assert secret not in payload, 'Credential in public progress; refusing output'
print(payload)
'''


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
        raise ValueError('Invalid SSH endpoint')
    command = ['ssh', '-F', 'none', '-i', str(args.identity.resolve(strict=True)),
               '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               '-o', 'UserKnownHostsFile=' + str(args.known_hosts.resolve(strict=True)),
               '-p', str(args.port), 'root@' + args.host, '/root/miniconda3/bin/python -']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            result = subprocess.run(command, input=PROBE, text=True, capture_output=True, timeout=60)
            if result.returncode:
                raise RuntimeError(result.stderr[-2000:])
            snapshot = json.loads(result.stdout)
            temporary = args.output.with_suffix(args.output.suffix + '.tmp')
            temporary.write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
            temporary.replace(args.output)
            status = snapshot['status']
            active = status.get('active_task')
            print(json.dumps({'phase':status.get('phase'),'active_task':active,
                  'tasks':status.get('tasks'), 'active_details':snapshot['details'].get(active),
                  'final':snapshot.get('final')}), flush=True)
            if not args.watch or status.get('phase') in ('completed', 'completed_with_failures'):
                return
        except (RuntimeError, subprocess.SubprocessError, ValueError, OSError) as exc:
            if not args.watch:
                raise
            print(json.dumps({'error':str(exc),'observed_at':time.time()}), flush=True)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
