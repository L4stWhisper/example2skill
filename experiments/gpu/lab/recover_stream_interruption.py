"""Archive transport-invalid episodes and retry the same frozen stage Skill."""
import subprocess
from pathlib import Path
from run_runtime_validation import SSH,PROXY

ROOT='/data/sunjh/example2skill/cumulative-no-example-v1-20261021'
here=Path(__file__).parent
files={name:(here/name).read_text(encoding='utf-8') for name in ['full_window.py','training_history.py']}
files['cumulative_recovery_retry02.py']=(here/'cumulative_runner.py').read_text(encoding='utf-8')
setup='ROOT='+repr(ROOT)+'\nFILES='+repr(files)+'\n'+r'''
import hashlib,json,time,shutil
from pathlib import Path
r=Path(ROOT);stage=r/'training/round-01'
status=json.loads((r/'status.json').read_text());assert status['phase']=='blocked_or_failed' and 'Parallel executor' in status['error']
policy_path=r/'protocol-freeze.json';policy=json.loads(policy_path.read_text())
assert policy['arm']=='no_example' and len(json.loads((r/'results.json').read_text())['stages'])==1
records=[]
for repeat in range(2):
 d=stage/f'executions/repeat-{repeat:02d}'
 receipt=json.loads((d/'runs/executor/receipt.json').read_text())
 assert receipt['status']=='failed' and 'dsh: STREAM_CLOSED:' in (d/'runs/executor/stderr.log').read_text()
 events=json.loads((d/'auc/events.json').read_text()) if (d/'auc/events.json').exists() else []
 assert not any(e.get('status')=='passed' for e in events)
 records.append({'repeat':repeat,'active_wall_seconds':receipt['active_wall_seconds'],'error':'STREAM_CLOSED',
                 'completed_scoring_attempts':len(events),'passing_attempts':0})
skill=stage/'author/generated/gpu-kernel-opt'
skill_hashes={p.relative_to(skill).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in skill.rglob('*') if p.is_file()}
assert skill_hashes==json.loads((stage/'skill-freeze.json').read_text())['files']
for name in ('executions','parallel'):
 source=stage/name;target=stage/(name+'-interrupted-stream02')
 assert source.resolve().is_relative_to(r.resolve()) and target.resolve().is_relative_to(r.resolve())
 assert source.exists() and not target.exists();source.rename(target)
marker={'failure_kind':'STREAM_CLOSED','recorded_at':time.time(),'interrupted_episodes':records,
        'original_episodes_preserved':True,'excluded_from_primary_auc':True,
        'new_independent_retry_episodes':2,'retry_budget_seconds_each':3600,'same_frozen_skill_hashes':skill_hashes,
        'no_author_regeneration':True,'not_a_continuation_of_old_budget':True}
(stage/'infrastructure-retry.json').write_text(json.dumps(marker,indent=2))
for name in ('author-record-recovery.json','protocol-freeze.json'):
 p=r/name;target=r/(name+'.before-stream-retry02');assert not target.exists();shutil.copyfile(p,target)
patch={}
for name,text in FILES.items():
 p=r/name
 if p.exists():
  old=hashlib.sha256(p.read_bytes()).hexdigest();backup=r/(name+'.before-stream-retry02');assert not backup.exists();shutil.copyfile(p,backup)
 else:old=None
 p.write_text(text);digest=hashlib.sha256(p.read_bytes()).hexdigest();patch[name]={'old_sha256':old,'new_sha256':digest}
 if name in policy['files']:policy['files'][name]=digest
policy['infrastructure_retry_record']='training/round-01/infrastructure-retry.json'
policy_path.write_text(json.dumps(policy,indent=2))
(r/'stream-retry02-patch.json').write_text(json.dumps({'time':time.time(),'scope':'same-session retry on STREAM_CLOSED; same deadline within each new episode; retain interruption evidence in future author history','files':patch},indent=2))
'''
code='ROOT='+repr(ROOT)+'\nSETUP='+repr(setup)+'\n'+r'''
import subprocess,json,shlex
root=ROOT;container='e2s-cumulative-no-example-v1-20261021'
assert subprocess.check_output(['docker','inspect',container,'--format','{{.State.Running}}'],text=True).strip()=='false'
gpus=json.loads(subprocess.check_output(['gpustat','--json'],text=True));assert all(not g.get('processes') for g in gpus['gpus'])
subprocess.run(['docker','run','--rm','--entrypoint','/opt/venv/bin/python','--network','none','--mount','type=bind,source='+root+',target='+root,'e2s-cumulative:20261020-dev1','-c',SETUP],capture_output=True,text=True,check=True)
subprocess.run(['docker','rename',container,container+'-stopped-before-stream02'],check=True)
command=['docker','run','--name',container,'--init','--network','host','--gpus','all','--shm-size=8g',
 '--env','TMUX=host-e2s-stream-retry02','--env','HOME='+root+'/coordinator-home','--env','TMPDIR='+root+'/cache/tmp',
 '--mount','type=bind,source='+root+',target='+root,
 '--mount','type=bind,source=/data/sunjh/example2skill/runtime/zcode-3.14.4,target=/opt/e2s-runtime/zcode-3.14.4,readonly',
 'e2s-cumulative:20261020-dev1','/opt/venv/bin/python',root+'/cumulative_recovery_retry02.py','--root',root,'--resume-stage','2']
subprocess.run(['tmux','new-session','-d','-s','e2s-no-example-stream02','bash','-c',shlex.join(command)+' > '+shlex.quote(root+'/stream-retry02-coordinator.log')+' 2>&1'],check=True)
subprocess.run(['tmux','new-session','-d','-s','e2s-no-example-active-stream02','python3','/data/sunjh/example2skill/network/watch_active_experiment_v6.py'],check=True)
subprocess.run(['tmux','new-session','-d','-s','e2s-no-example-monitor-stream02','python3',root+'/monitor_operator.py','--root',root,'--interval','900'],check=True)
print(json.dumps({'retry_started':True,'stage':2,'original_failed_episodes_archived':2,'new_independent_episodes':2,'same_frozen_skill':True,'stage1_unchanged':True}))
'''
p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes','-o','ProxyCommand='+PROXY,'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=90)
print(p.stdout);print(p.stderr);p.check_returncode()
