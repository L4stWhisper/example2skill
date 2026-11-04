"""Tiny real requests using the exact current local model choices and tokens."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/gpu'))
from model_config import read_env
from model_relay import effective_values


def main():
    source=ROOT/'experiments/gpu/.env';values=effective_values(read_env(source))
    code='VALUES='+repr(values)+'\n'+r'''
import json,urllib.request,urllib.error,time
v=VALUES
for role in ('author','executor'):
 model=v['E2S_AUTHOR_MODEL'] if role=='author' else v['E2S_EXECUTOR_MODEL']
 key=v['E2S_AUTHOR_API_KEY'] if role=='author' else v['DEEPSEEK_API_KEY']
 base=v['E2S_AUTHOR_BASE_URL'] if role=='author' else v['E2S_EXECUTOR_MESSAGES_BASE_URL']
 url=base.rstrip('/')+('/chat/completions' if role=='author' else '/v1/messages')
 body={'model':model,'messages':[{'role':'user','content':'Reply with exactly OK.'}],'max_tokens':512}
 headers={'Content-Type':'application/json'}
 if role=='author':headers['Authorization']='Bearer '+key
 else:headers.update({'x-api-key':key,'anthropic-version':'2023-06-01'})
 start=time.monotonic()
 try:
  with urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers),timeout=90) as response:
   data=json.loads(response.read())
   text=data.get('choices',[{}])[0].get('message',{}).get('content','') if role=='author' else ''.join(b.get('text','') for b in data.get('content',[]) if b.get('type')=='text')
   print(json.dumps({'role':role,'configured_model':model,'returned_model':data.get('model'),'http_status':response.status,'nonempty_response':bool(text),'expected_ok':text.strip()=='OK','elapsed_s':time.monotonic()-start,'usage':data.get('usage')}),flush=True)
 except urllib.error.HTTPError as e:print(json.dumps({'role':role,'http_status':e.code}),flush=True)
 except Exception as e:print(json.dumps({'role':role,'error_type':type(e).__name__}),flush=True)
'''
    proxy='C:/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
    p=subprocess.run(['C:/Windows/System32/OpenSSH/ssh.exe','-o','BatchMode=yes','-o','ConnectTimeout=12',
        '-o','ClearAllForwardings=yes','-o','ProxyCommand='+proxy,'laba100','python3 -'],
        input=code,encoding='utf-8',capture_output=True,timeout=200)
    if p.returncode:raise RuntimeError('Probe SSH failed: '+p.stderr[-800:])
    rows=[json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    result={'source_env_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'relay_port':18183,'probes':rows}
    folder=ROOT/'outputs/gpu/cumulative-v3-20261019';folder.mkdir(parents=True,exist_ok=True)
    (folder/'api-probes.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if len(rows)!=2 or not all(r.get('http_status')==200 and r.get('nonempty_response') for r in rows):raise SystemExit(1)


if __name__=='__main__':main()
