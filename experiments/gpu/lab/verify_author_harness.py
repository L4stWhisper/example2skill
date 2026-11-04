"""Deploy a tiny real API + Z-code author test on laba100, with no GPU work."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/gpu'))
from model_config import read_env
from model_relay import effective_values

WORKER=r'''
import json,os,subprocess,time,urllib.request,urllib.error
from pathlib import Path
run=Path(__file__).resolve().parent
settings=json.loads((run/'settings.json').read_text())
state=run/'state';work=run/'work'
def save(value):
 p=run/'result.json';tmp=run/'result.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.chmod(0o600);tmp.replace(p)
result={'status':'checking_runtime','model':settings['model'],'base_url':settings['base_url'],
        'formal_experiment_started':False,'gpu_used':False,'started_at':time.time()}
save(result)
entry=Path(settings['entrypoint'])
until=time.monotonic()+540
while not entry.is_file():
 if time.monotonic()>until:
  result.update(status='runtime_unavailable');save(result);raise SystemExit(1)
 time.sleep(5)
provider=json.loads((state/'.zcode/v2/provider_config.json').read_text())['config']['providerConfigRules']['providerRules'][0]['config']
headers={'Authorization':'Bearer '+provider['access']['apiKey'],'Content-Type':'application/json'}
result['status']='testing_real_completion';save(result)
try:
 body={'model':settings['model'],'messages':[{'role':'user','content':'Reply with exactly OK.'}],'max_tokens':256,'temperature':0}
 request=urllib.request.Request(settings['base_url']+'/chat/completions',data=json.dumps(body).encode(),headers=headers)
 start=time.monotonic()
 with urllib.request.urlopen(request,timeout=90) as response:
  data=json.loads(response.read());text=data.get('choices',[{}])[0].get('message',{}).get('content') or ''
  result['real_completion']={'http_status':response.status,'returned_model':data.get('model'),
    'nonempty_content':bool(text.strip()),'expected_ok':text.strip()=='OK',
    'usage':data.get('usage'),'elapsed_s':time.monotonic()-start}
except urllib.error.HTTPError as error:
 result.update(status='completion_failed',http_status=error.code);save(result);raise SystemExit(1)
except Exception as error:
 result.update(status='completion_failed',error_type=type(error).__name__);save(result);raise SystemExit(1)
result['status']='running_author_harness';save(result)
env=dict(os.environ,HOME=str(state),XDG_CACHE_HOME=str(state/'cache'),CUDA_VISIBLE_DEVICES='',
 ZCODE_DATA_BASE_DIR=str(state),ZCODE_PERSONAL_PROVIDER_CONFIG_FILE=str(state/'.zcode/v2/provider_config.json'),
 ZCODE_BUILTIN_PROVIDER_CONFIG_FILE=settings['builtin'])
prompt=('This is a tiny connectivity and tool-use test, not a research task. '
 'In the current working directory, use a file-writing or shell tool to create author-api-ok.txt '
 'containing exactly '+settings['nonce']+'. Do not just describe the action. '
 'Do not read other files, inspect the machine, install anything, use a GPU, '
 'or make network requests from tools. After writing the file, reply DONE.')
start=time.monotonic()
with (run/'author-stdout.jsonl').open('wb') as out,(run/'author-stderr.log').open('wb') as err:
 try:
  process=subprocess.run(['node',str(entry),'--json','--prompt',prompt],cwd=work,env=env,
                          stdout=out,stderr=err,timeout=240)
  result['author_exit_code']=process.returncode
 except subprocess.TimeoutExpired:
  result.update(status='author_timeout',author_elapsed_s=time.monotonic()-start);save(result);raise SystemExit(1)
artifact=work/'author-api-ok.txt'
result.update(author_elapsed_s=time.monotonic()-start,artifact_exists=artifact.is_file(),
 artifact_matches=artifact.is_file() and artifact.read_text().strip()==settings['nonce'])
result['status']='passed' if result.get('author_exit_code')==0 and result['artifact_matches'] and result['real_completion']['nonempty_content'] else 'failed'
save(result)
'''


def main():
    values=effective_values(read_env(ROOT/'experiments/gpu/.env'))
    selected={k:v for k,v in values.items() if k.startswith('E2S_AUTHOR_')}
    selected.setdefault('E2S_AUTHOR_MAX_OUTPUT_TOKENS','2048')
    selected.setdefault('E2S_AUTHOR_REASONING_LEVEL','low')
    native=(ROOT/'experiments/gpu/native_config.py').read_text(encoding='utf-8')
    code=r'''
import json,os,secrets,shlex,subprocess,time
from pathlib import Path
os.umask(0o077)
base=Path('/data/sunjh/example2skill');run=base/'network-check'/('author-smoke-'+time.strftime('%Y%m%d-%H%M%S'))
run.mkdir(parents=True,mode=0o700)
state=run/'state';state.mkdir(mode=0o700);(run/'work').mkdir(mode=0o700)
runtime=base/'runtime/zcode-3.14.4/squashfs-root/resources'
namespace={};exec(compile(NATIVE,'native_config.py','exec'),namespace)
namespace['configure']('author',VALUES,state,author_base_url=VALUES['E2S_AUTHOR_BASE_URL'])
settings={'model':VALUES['E2S_AUTHOR_MODEL'],'base_url':VALUES['E2S_AUTHOR_BASE_URL'],
 'entrypoint':str(runtime/'glm/zcode.cjs'),'builtin':str(runtime/'config/provider/zcode-builtin.json'),
 'nonce':'E2S_AUTHOR_API_OK_'+secrets.token_hex(12)}
(run/'settings.json').write_text(json.dumps(settings,indent=2));(run/'settings.json').chmod(0o600)
script=run/'worker.py';script.write_text(WORKER);script.chmod(0o700)
session='e2s-author-api-smoke'
if subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode==0:
 raise RuntimeError('Existing smoke test; inspect it rather than issuing duplicate calls')
cmd='umask 077; exec python3 '+shlex.quote(str(script))+' >> '+shlex.quote(str(run/'worker.log'))+' 2>&1'
subprocess.run(['tmux','new-session','-d','-s',session,'bash','-c',cmd],check=True)
print(json.dumps({'run':str(run),'session':session,'model':settings['model'],'test_scope':'one tiny completion plus one author tool task; no GPU or formal experiment'}))
'''
    payload='VALUES='+repr(selected)+'\nNATIVE='+repr(native)+'\nWORKER='+repr(WORKER)+'\n'+code
    proxy='C:/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
    p=subprocess.run(['C:/Windows/System32/OpenSSH/ssh.exe','-o','BatchMode=yes','-o','ConnectTimeout=12',
        '-o','ClearAllForwardings=yes','laba100','python3 -'],
        input=payload,encoding='utf-8',capture_output=True,timeout=50)
    if p.returncode:raise RuntimeError('Smoke setup failed: '+p.stderr[-1000:])
    print(p.stdout.strip())


if __name__=='__main__':
    main()
