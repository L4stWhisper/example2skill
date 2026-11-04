"""Stage only public verified runtime packages on lab157's data disk."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]
LOCAL=ROOT/'outputs/gpu/runtime-transfer'
REMOTE='/data/sunjh/example2skill/runtime-staging'
OPTIONS=['-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes']


def remote(code):
    result=subprocess.run(['C:/Windows/System32/OpenSSH/ssh.exe',*OPTIONS,'lab157','python3 -'],
                          input=code,encoding='utf-8',capture_output=True,timeout=60)
    if result.returncode:raise RuntimeError('Campus staging SSH failed')
    return result.stdout


if __name__=='__main__':
    source=json.loads((LOCAL/'wheel-manifest.json').read_text())
    files={'wheels/'+name:info for name,info in source.items()}
    for p in (LOCAL/'assets').iterdir():
        with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        files['assets/'+p.name]={'sha256':digest,'bytes':p.stat().st_size}
    manifest={'files':files,'scope':'public runtime packages only; no models.env or task artifacts'}
    remote('MANIFEST='+repr(manifest)+'\n'+r'''
from pathlib import Path
import json
p=Path('/data/sunjh/example2skill/runtime-staging')
for name in ('wheels','assets'):(p/name).mkdir(parents=True,exist_ok=True)
(p/'manifest.json').write_text(json.dumps(MANIFEST,indent=2))
''')
    check='FILES='+repr(files)+'\n'+r'''
from pathlib import Path
import json,hashlib
root=Path('/data/sunjh/example2skill/runtime-staging')
result={}
for name,info in FILES.items():
 p=root/name
 if not p.exists():result[name]={'bytes':0,'ok':False};continue
 with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
 result[name]={'bytes':p.stat().st_size,'ok':digest==info['sha256']}
print(json.dumps(result))
'''
    for attempt in range(6):
        state=json.loads(remote(check));pending=[name for name in files if not state[name]['ok']]
        print('CAMPUS_VERIFIED_FILES',len(files)-len(pending),'/',len(files),flush=True)
        if not pending:break
        commands=[]
        for name in sorted(pending,key=lambda n:files[n]['bytes'],reverse=True):
            partial=0<state[name]['bytes']<files[name]['bytes']
            commands.append(('-put -a "' if partial else '-put "')+str(LOCAL/name).replace('\\','/')+'" "'+REMOTE+'/'+name+'"')
        subprocess.run(['C:/Windows/System32/OpenSSH/sftp.exe',*OPTIONS,'-R','16','-B','65536','-b','-','lab157'],
                       input='\n'.join(commands)+'\n',encoding='utf-8',timeout=7200)
    else:raise RuntimeError('Campus stage retry limit')
    receipt={'verified':True,'files':len(files),'bytes':sum(f['bytes'] for f in files.values()),'time':time.time()}
    remote('RECEIPT='+repr(receipt)+'\nfrom pathlib import Path\nimport json\nPath('+repr(REMOTE+'/verified.json')+').write_text(json.dumps(RECEIPT,indent=2))\n')
    (LOCAL/'campus-staging-complete.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
