"""Preserve S1/S2 and interrupted S3, then retry the unchanged frozen S3."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent))
from deploy_cumulative_experiment import remote

PROJECT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).parent
SERVER='/data/sunjh/example2skill/cumulative-example-only-v1-20261023'

SETUP=r'''
import hashlib,json,os,shutil,subprocess,time
from pathlib import Path
os.umask(0o077);r=Path(ROOT);stage=r/'training/round-02'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
status=json.loads((r/'status.json').read_text());assert status['phase']=='blocked_or_failed' and 'Parallel executor' in status['error']
results=json.loads((r/'results.json').read_text());assert len(results['stages'])==2
policy_path=r/'protocol-freeze.json';policy=json.loads(policy_path.read_text())
assert policy['arm']=='example_only' and policy['stages']==8 and policy['executor_seconds']==7200
assert policy['source_env_sha256']==ENV_SHA==sha(r/'private/models.env')
assert not (r/'author-template/meta-skill').exists()
assert not (r/'hardware-violation.json').exists()
for name,digest in policy['files'].items():assert sha(r/name)==digest,name
assert json.loads((stage/'runs/author/receipt.json').read_text())['status']=='completed'
skill=stage/'author/generated/gpu-kernel-opt'
skill_hashes={p.relative_to(skill).as_posix():sha(p) for p in skill.rglob('*') if p.is_file()}
assert skill_hashes==json.loads((stage/'skill-freeze.json').read_text())['files']
records=[]
for repeat in range(2):
 execution=stage/f'executions/repeat-{repeat:02d}'
 receipt=json.loads((execution/'runs/executor/receipt.json').read_text());assert receipt['status']=='failed'
 stderr=(execution/'runs/executor/stderr.log').read_text()
 if repeat==0:assert 'dsh: TRANSPORT: DeepSeek Messages transport failed' in stderr
 worker=json.loads((stage/f'parallel/repeat-{repeat:02d}.worker-status.json').read_text())
 if repeat==1:assert worker['error']=='RuntimeError: Parallel worker cancelled'
 events=json.loads((execution/'auc/events.json').read_text())
 clock=json.loads((execution/'budget-clock.json').read_text())
 passed=[e for e in events if e['status']=='passed' and e.get('within_budget')]
 records.append({'repeat':repeat,'active_wall_seconds':receipt.get('active_wall_seconds'),
  'last_recorded_elapsed_s':receipt.get('wall_seconds'),'original_clock':clock,'completed_attempts':len(events),
  'passing_attempts':len(passed),'best_partial_latency_s':min((e['latency_s'] for e in passed),default=None),
  'failure_kind':'TRANSPORT' if repeat==0 else 'coordinator_peer_cancelled'})
audit=r/'recoveries/transport01';assert not audit.exists();audit.mkdir(parents=True)
preserved={}
for index in range(2):
 s=r/f'training/round-{index:02d}'
 for rel in ['repeat-summary.json','skill-freeze.json','executions/repeat-00/result.json','executions/repeat-01/result.json',
             'executions/repeat-00/final/submission.py','executions/repeat-01/final/submission.py']:
  p=s/rel;preserved[p.relative_to(r).as_posix()]=sha(p)
preserved['results.json']=sha(r/'results.json')
for name in ['protocol-freeze.json','status.json','results.json','training/round-02/skill-freeze.json']:
 target=audit/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(r/name,target)
for name in ['executions','parallel']:
 source=stage/name;target=stage/(name+'-interrupted-transport01')
 assert source.resolve().is_relative_to(r.resolve()) and target.resolve().is_relative_to(r.resolve())
 assert source.exists() and not target.exists();source.rename(target)
# A fresh container can reuse numeric Unix UIDs. Seal old role roots so new
# agents cannot traverse prior contexts, even when numeric identities match.
sealed=[]
for index in range(3):
 prior_stage=r/f'training/round-{index:02d}'
 names=['author','runs']+(['executions','parallel'] if index<2 else ['executions-interrupted-transport01','parallel-interrupted-transport01'])
 for name in names:
  p=prior_stage/name
  if p.exists():
   assert p.resolve().is_relative_to(r.resolve())
   sealed.append({'path':p.relative_to(r).as_posix(),'previous_uid':p.stat().st_uid,'previous_gid':p.stat().st_gid,'previous_mode':oct(p.stat().st_mode & 0o7777)})
   subprocess.run(['setfacl','-b',str(p)],check=True);os.chown(p,0,0);p.chmod(0o700)
(audit/'sealed-prior-role-directories.json').write_text(json.dumps({'time':time.time(),'paths':sealed,'file_bytes_unchanged':True},indent=2))
marker={'failure_kind':'TRANSPORT','recorded_at':time.time(),'interrupted_episodes':records,
 'original_episodes_preserved':True,'excluded_from_primary_auc':True,'new_independent_retry_episodes':2,
 'retry_budget_seconds_each':7200,'same_frozen_skill_hashes':skill_hashes,'no_author_regeneration':True,
 'not_a_continuation_of_old_budget':True,'partial_run_costs_retained':True}
(stage/'infrastructure-retry.json').write_text(json.dumps(marker,indent=2))
patch={}
for name,text in FILES.items():
 p=r/name;old=sha(p) if p.exists() else None
 if p.exists():shutil.copyfile(p,audit/name)
 p.write_text(text,encoding='utf-8');digest=sha(p)
 patch[name]={'old_sha256':old,'new_sha256':digest};policy['files'][name]=digest
policy['infrastructure_retry_record']='training/round-02/infrastructure-retry.json'
policy_path.write_text(json.dumps(policy,indent=2))
for name,digest in preserved.items():assert sha(r/name)==digest,name
record={'time':time.time(),'stage':3,'scope':'same-session bounded retries for named transport errors within the original deadline',
 'files':patch,'completed_result_hashes':preserved,'skill_unchanged':True,'author_not_rerun':True,
 'note':'Interrupted S3 pair archived; two new independent 7200s searches, not spliced trajectories'}
(audit/'patch.json').write_text(json.dumps(record,indent=2));(r/'transport01-patch.json').write_text(json.dumps(record,indent=2))
print(json.dumps({'stage':3,'preserved_completed_stages':2,'archived_interrupted_episodes':2,
 'new_episode_budget_s':7200,'same_frozen_skill':True,'patch':patch}))
'''


def main():
    files={'full_window.py':(LAB/'full_window.py').read_text(encoding='utf-8'),
           'cumulative_transport_recovery01.py':(LAB/'cumulative_runner.py').read_text(encoding='utf-8')}
    setup='ROOT='+repr(SERVER)+'\nENV_SHA='+repr(hashlib.sha256((PROJECT/'experiments/gpu/.env').read_bytes()).hexdigest())+'\nFILES='+repr(files)+'\n'+SETUP
    code='ROOT='+repr(SERVER)+'\nSETUP='+repr(setup)+'\n'+r'''
import json,subprocess,time,shlex
from pathlib import Path
root=Path(ROOT);container='e2s-'+root.name;session=container+'-transport01'
assert subprocess.check_output(['docker','inspect',container,'--format','{{.State.Running}}'],text=True).strip()=='false'
assert subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode!=0
gpus=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
assert all(not g.get('processes') and g['memory.used']==0 for g in gpus['gpus'])
actual=subprocess.check_output(['nvidia-smi','--query-gpu=index,clocks.sm,clocks.mem','--format=csv,noheader,nounits'],text=True)
assert all([x.strip() for x in line.split(',')][1:]==['300','1593'] for line in actual.splitlines())
assert not (root/'recoveries/transport01').exists()
p=subprocess.run(['docker','run','--rm','--network','none','--mount','type=bind,source='+str(root)+',target='+str(root),
 '--entrypoint','/opt/venv/bin/python','e2s-cumulative:20261020-dev1','-c',SETUP],capture_output=True,text=True,timeout=45)
assert p.returncode==0,p.stderr[-1200:]
print(p.stdout.strip())
subprocess.run(['docker','rename',container,container+'-stopped-before-transport01'],check=True)
guard_session=session+'-hardware-guard'
guard='python3 '+shlex.quote(str(root/'hardware_control.py'))+' guard --root '+shlex.quote(str(root))+' --container '+container
subprocess.run(['tmux','new-session','-d','-s',guard_session,'bash','-c',guard+' >> '+shlex.quote(str(root/'transport01-hardware.log'))+' 2>&1'],check=True)
for _ in range(15):
 health=json.loads((root/'hardware-health.json').read_text())
 if health['healthy'] and time.time()-health['observed_at']<5:break
 time.sleep(1)
assert health['healthy'] and time.time()-health['observed_at']<5
command=['docker','run','--name',container,'--init','--network','host','--gpus','all','--shm-size=8g',
 '--env','TMUX=host-e2s-transport01','--env','HOME='+str(root/'coordinator-home'),'--env','TMPDIR='+str(root/'cache/tmp'),
 '--mount','type=bind,source='+str(root)+',target='+str(root),
 '--mount','type=bind,source=/data/sunjh/example2skill/runtime/zcode-3.14.4,target=/opt/e2s-runtime/zcode-3.14.4,readonly',
 'e2s-cumulative:20261020-dev1','/opt/venv/bin/python',str(root/'cumulative_transport_recovery01.py'),'--root',str(root),'--resume-stage','3']
launch=root/'launch-transport01.sh'
launch.write_text('#!/bin/bash\nset -euo pipefail\npython3 '+shlex.quote(str(root.parent/'network/network_gate.py'))+' --root '+shlex.quote(str(root))+'\nexec '+shlex.join(command)+'\n')
# Network gate updates status while checking connectivity. Restore the original
# failure receipt before the guarded coordinator validates its resume point.
text=launch.read_text();needle='\nexec '+shlex.join(command)
restore_code='import shutil; shutil.copyfile('+repr(str(root/'recoveries/transport01/status.json'))+','+repr(str(root/'status.json'))+')'
restore_command=['docker','run','--rm','--network','none','--mount','type=bind,source='+str(root)+',target='+str(root),
 '--entrypoint','/opt/venv/bin/python','e2s-cumulative:20261020-dev1','-c',restore_code]
restore='\n'+shlex.join(restore_command)
launch.write_text(text.replace(needle,restore+needle));launch.chmod(0o700)
subprocess.run(['tmux','new-session','-d','-s',session,'bash','-c','exec bash '+shlex.quote(str(launch))+' >> '+shlex.quote(str(root/'transport01-coordinator.log'))+' 2>&1'],check=True)
watch=root.parent/'network'/('watch_'+root.name+'.py')
subprocess.run(['tmux','new-session','-d','-s',session+'-active-monitor','python3',str(watch)],check=True)
subprocess.run(['tmux','new-session','-d','-s',session+'-monitor','python3',str(root/'monitor_operator.py'),'--root',str(root),'--interval','900'],check=True)
print(json.dumps({'recovery_launched':True,'root':str(root),'session':session,'stage':3,
 'waiting_network_gate':True,'stages_1_2_preserved':True,'same_stage3_skill':True}))
'''
    remote(code)


if __name__=='__main__':main()
