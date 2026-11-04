"""Authenticated, zero-generation API probe via school VPN and SSH relay."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_config import read_env


def main():
    root=Path(__file__).resolve().parents[3]
    env=read_env(root/'experiments/gpu/.env')
    key=env.get('E2S_AUTHOR_API_KEY') or env.get('NEW_API_KEY')
    if not key:
        raise RuntimeError('Configured school API token missing')
    code = '''
import json,urllib.request,urllib.error,subprocess,time
url='http://127.0.0.1:18083/v1/models'
request=urllib.request.Request(url,headers={'Authorization':'Bearer '+API_KEY})
start=time.monotonic()
try:
 with urllib.request.urlopen(request,timeout=20) as response:
  data=json.loads(response.read())
  names=[item.get('id','') for item in data.get('data',[])]
  print(json.dumps({'http_status':response.status,'model_count':len(names),
   'selected_model_ids':[name for name in names if any(part in name.lower() for part in ('gpt-5.6','glm-5.3','deepseek'))][:20],
   'elapsed_s':time.monotonic()-start,'generation_requests':0}))
except urllib.error.HTTPError as e:
 print(json.dumps({'http_status':e.code,'generation_requests':0}))
except Exception as e:
 print(json.dumps({'error_type':type(e).__name__,'generation_requests':0}))
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,clocks.sm,persistence_mode,temperature.gpu,memory.used','--format=csv,noheader'],text=True))
'''
    proxy='C:/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
    process=subprocess.run(['C:/Windows/System32/OpenSSH/ssh.exe','-o','BatchMode=yes',
        '-o','ConnectTimeout=12','-o','ClearAllForwardings=yes','-o','ProxyCommand='+proxy,
        'laba100','python3 -'],input='API_KEY='+repr(key)+'\n'+code,
        encoding='utf-8',capture_output=True,timeout=60)
    # Never forward request content or credentials into diagnostics.
    if process.returncode:
        raise RuntimeError('SSH verification failed: '+process.stderr[-1000:])
    print(process.stdout.strip())


if __name__=='__main__':
    main()
