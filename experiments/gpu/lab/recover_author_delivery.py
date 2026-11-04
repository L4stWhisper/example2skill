"""Preserve failed batch and resume only its pre-search author path error."""
import subprocess
from pathlib import Path
from run_runtime_validation import SSH,PROXY,ROOT

SERVER='/data/sunjh/example2skill/cumulative-no-example-v1-20261021'
files={'cumulative_recovery_runner.py':(Path(__file__).parent/'cumulative_runner.py').read_text(encoding='utf-8'),
       'author_delivery.py':(Path(__file__).parent/'author_delivery.py').read_text(encoding='utf-8')}
setup='ROOT='+repr(SERVER)+'\nFILES='+repr(files)+'\n'+r'''
from pathlib import Path
import json,hashlib,time
root=Path(ROOT);policy=json.loads((root/'protocol-freeze.json').read_text())
assert policy['arm']=='no_example'
state=json.loads((root/'status.json').read_text())
assert state['phase']=='blocked_or_failed' and 'Missing author evidence:' in state['error']
stage=root/'training/round-01';author=stage/'author'
assert not (stage/'executions').exists() and not (stage/'parallel').exists()
for name in ['inferred-task.md','executor-task.md','evidence.json','generation.json','changes.json']:
 p=author/'generated'/name;assert p.is_file() and not p.is_symlink()
 if name.endswith('.json'):json.loads(p.read_text())
assert (author/'generated/gpu-kernel-opt/SKILL.md').is_file()
hashes={}
for name,text in FILES.items():
 p=root/name;assert not p.exists();p.write_text(text);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
(root/'author-delivery-recovery-patch.json').write_text(json.dumps({
 'time':time.time(),'reason':'author records in generated/ instead of author root',
 'previous_status':state,'patch_files':hashes,
 'original_runner_unchanged':hashlib.sha256((root/'cumulative_runner.py').read_bytes()).hexdigest()==policy['files']['cumulative_runner.py'],
 'pre_recovery_stage2_skill_hashes':{p.relative_to(author/'generated/gpu-kernel-opt').as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (author/'generated/gpu-kernel-opt').rglob('*') if p.is_file()},
 'completed_executor_episodes_repeated':False,'author_model_called_again':False},indent=2))
'''
code='ROOT='+repr(SERVER)+'\nSETUP='+repr(setup)+'\n'+r'''
import json,subprocess,shlex
root=ROOT;container='e2s-cumulative-no-example-v1-20261021'
assert subprocess.check_output(['docker','inspect',container,'--format','{{.State.Running}}'],text=True).strip()=='false'
gpus=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
assert all(not g.get('processes') and g['memory.used']<g['memory.total'] for g in gpus['gpus'])
subprocess.run(['docker','run','--rm','--entrypoint','/opt/venv/bin/python','--network','none',
 '--mount','type=bind,source='+root+',target='+root,'e2s-cumulative:20261020-dev1','-c',SETUP],capture_output=True,text=True,check=True)
subprocess.run(['docker','rename',container,container+'-stopped-before-recovery01'],check=True)
command=['docker','run','--name',container,'--init','--network','host','--gpus','all','--shm-size=8g',
 '--env','TMUX=host-author-delivery-recovery01','--env','HOME='+root+'/coordinator-home','--env','TMPDIR='+root+'/cache/tmp',
 '--mount','type=bind,source='+root+',target='+root,
 '--mount','type=bind,source=/data/sunjh/example2skill/runtime/zcode-3.14.4,target=/opt/e2s-runtime/zcode-3.14.4,readonly',
 'e2s-cumulative:20261020-dev1','/opt/venv/bin/python',root+'/cumulative_recovery_runner.py','--root',root,'--resume-stage','2']
subprocess.run(['tmux','new-session','-d','-s','e2s-no-example-recovery01','bash','-c',
 shlex.join(command)+' > '+shlex.quote(root+'/recovery01-coordinator.log')+' 2>&1'],check=True)
subprocess.run(['tmux','new-session','-d','-s','e2s-no-example-active-recovery01','python3',
 '/data/sunjh/example2skill/network/watch_active_experiment_v6.py'],check=True)
subprocess.run(['tmux','new-session','-d','-s','e2s-no-example-monitor-recovery01','python3',
 root+'/monitor_operator.py','--root',root,'--interval','900'],check=True)
print(json.dumps({'recovery_started':True,'resume_stage':2,'completed_stage_1_preserved':True,
 'original_container_preserved':True,'old_executor_budgets_reset':False}))
'''
p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes',
 '-o','ProxyCommand='+PROXY,'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=90)
print(p.stdout);print(p.stderr);p.check_returncode()
