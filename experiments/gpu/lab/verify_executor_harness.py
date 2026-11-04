"""Tiny latest-config DSh tool test on A100 while GPU dependencies install."""
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
WORKER=r'''
from pathlib import Path
import json,os,secrets,subprocess,time
os.umask(0o077)
run=Path(__file__).resolve().parent
namespace={}
exec((run/'model_config.py').read_text(),namespace)
values=namespace['read_env']('/data/sunjh/example2skill/cumulative-v3-20261019/private/models.env')
namespace={};exec((run/'model_relay.py').read_text(),namespace)
values=namespace['effective_values'](values)
namespace={};exec((run/'native_config.py').read_text(),namespace)
state=run/'state';state.mkdir(mode=0o700)
work=run/'work';work.mkdir(mode=0o700)
native=namespace['configure']('executor',values,state)
nonce='E2S_EXECUTOR_'+secrets.token_hex(12)
prompt=('Tiny connectivity/tool test only. Use a tool to write proof.txt in the current '
        'working directory containing exactly '+nonce+'. Do not inspect any other files, '
        'install anything, use a GPU, or make network requests from tools. Then reply DONE.')
result={'status':'running','configured_model':values['E2S_EXECUTOR_MODEL'],
        'formal_experiment_started':False,'gpu_used':False,'started_at':time.time()}
def save():
 tmp=run/'result.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(run/'result.json')
save()
env={'PATH':'/usr/bin:/bin','HOME':str(state),'LANG':'C.UTF-8','CUDA_VISIBLE_DEVICES':'',
     'DSH_HOME':str(state/'dsh'),'DSH_AGENTS_HOME':str(state/'agents'),
     'DSH_TELEMETRY_DISABLED':'1','DSH_PERMISSION_MODE':'danger-full-access',
     'XDG_CACHE_HOME':str(state/'cache'),**native}
start=time.monotonic()
with (run/'stdout.jsonl').open('wb') as out,(run/'stderr.log').open('wb') as err:
 try:
  p=subprocess.run(['/data/sunjh/example2skill/runtime/dsh-smoke/node_modules/.bin/dsh',
                    '--profile','headless','--json'],cwd=work,env=env,input=prompt.encode(),
                   stdout=out,stderr=err,timeout=240)
  result['exit_code']=p.returncode
 except subprocess.TimeoutExpired:result['status']='timeout'
proof=work/'proof.txt'
result.update(wall_seconds=time.monotonic()-start,tool_artifact_verified=proof.is_file() and proof.read_text().strip()==nonce)
if result['status']!='timeout':result['status']='passed' if result.get('exit_code')==0 and result['tool_artifact_verified'] else 'failed'
diagnostic=((run/'stdout.jsonl').read_text(errors='replace')+(run/'stderr.log').read_text(errors='replace')).lower()
categories={'authentication':['unauthorized','invalid api key','authentication failed'],
 'connection':['econnrefused','etimedout','connection reset','fetch failed'],
 'model':['unknown model','model not found','unsupported model'],
 'runtime':['cannot find module','syntaxerror','command not found']}
result['error_categories']=[name for name,markers in categories.items() if any(marker in diagnostic for marker in markers)]
save()
'''


if __name__=='__main__':
    sources={name:(ROOT/'experiments/gpu'/name).read_text() for name in ('model_config.py','native_config.py')}
    sources['model_relay.py']=(ROOT/'experiments/gpu/lab/model_relay.py').read_text()
    code='SOURCES='+repr(sources)+'\nWORKER='+repr(WORKER)+'\n'+r'''
from pathlib import Path
import subprocess,time,json,os
os.umask(0o077)
run=Path('/data/sunjh/example2skill/network-check')/('executor-smoke-'+time.strftime('%Y%m%d-%H%M%S'))
run.mkdir(mode=0o700)
for name,source in SOURCES.items():(run/name).write_text(source)
(run/'worker.py').write_text(WORKER)
session='e2s-executor-api-smoke'
assert subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode!=0
subprocess.run(['tmux','new-session','-d','-s',session,'python3',str(run/'worker.py')],check=True)
print(json.dumps({'test_run':str(run),'session':session,'gpu_used':False}))
'''
    p=subprocess.run(['C:/Windows/System32/OpenSSH/ssh.exe','-o','BatchMode=yes','-o','ConnectTimeout=12',
                      '-o','ClearAllForwardings=yes','laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=60)
    if p.returncode:raise RuntimeError('Smoke setup failed: '+p.stderr[-500:])
    print(p.stdout)
