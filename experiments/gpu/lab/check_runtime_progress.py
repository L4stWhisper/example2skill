"""Read public dependency transfer, build and experiment status from A100."""
import json
from pathlib import Path
import subprocess
import sys

SSH = 'C:/Windows/System32/OpenSSH/ssh.exe'
PROXY = SSH+' -o BatchMode=yes -o ConnectTimeout=10 -o ClearAllForwardings=yes lab157 -W 127.0.0.1:22241'
CODE = r'''
from pathlib import Path
import json,time,importlib.util,urllib.request,urllib.error
b=Path('/data/sunjh/example2skill/setup-cumulative')
files=list((b/'wheels').glob('*'))+list((b/'assets').glob('*'))
result={'time':time.time(),'uploaded_bytes':sum(p.stat().st_size for p in files),
 'uploaded_files':len(files),'build_ready':(b/'ready').exists(),
 'largest_uploaded_files':sorted([{'name':p.name,'bytes':p.stat().st_size} for p in files],key=lambda x:x['bytes'],reverse=True)[:5]}
result['offline_build_started']=(b/'offline-transfer.json').exists()
if not result['build_ready'] and result['offline_build_started'] and (b/'build.log').exists():result['build_tail']=(b/'build.log').read_text(errors='replace')[-1800:]
r=Path('/data/sunjh/example2skill/cumulative-v6-20261020')
result['experiment_root']=str(r)
spec=importlib.util.spec_from_file_location('monitor',r/'monitor_operator.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result['experiment']=m.snapshot(r)
try:
 with urllib.request.urlopen('http://127.0.0.1:18183/v1/models',timeout=10) as response:result['api_relay_http_status']=response.status
except urllib.error.HTTPError as error:result['api_relay_http_status']=error.code
except Exception as error:result['api_relay_error']=type(error).__name__
print(json.dumps(result,indent=2))
'''

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--run-id',choices=['cumulative-v6-20261020','cumulative-no-example-v1-20261021','cumulative-example-only-v1-20261023','cumulative-general-meta-v1-20261025'],default='cumulative-general-meta-v1-20261025')
    args=parser.parse_args()
    CODE=CODE.replace('cumulative-v6-20261020',args.run_id)
    root=Path(__file__).resolve().parents[3]/'outputs/gpu/runtime-transfer'
    try:preferred=json.loads((root/'transport-route.json').read_text())['route']
    except (OSError,ValueError,KeyError):preferred='local_vpn_direct'
    routes=[preferred,'local_vpn_direct' if preferred=='school_vpn_jump' else 'school_vpn_jump']
    p=None;selected=None
    for route in routes:
        extra=['-o','ProxyCommand='+PROXY] if route=='school_vpn_jump' else []
        try:
            p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes',
                              *extra,'laba100','python3 -'],input=CODE,
                             encoding='utf-8',capture_output=True,timeout=45)
        except subprocess.TimeoutExpired:continue
        if p.returncode==0:selected=route;break
    if not selected:raise RuntimeError('Both authorized SSH status routes failed')
    result=json.loads(p.stdout)
    result['ssh_path']=selected
    previous=root/'latest-progress.json'
    prior=json.loads(previous.read_text(encoding='utf-8')) if previous.exists() else None
    if '--compact' in sys.argv:
        manifest=json.loads((root/'wheel-manifest.json').read_text())
        total=sum(item['bytes'] for item in manifest.values())+sum(f.stat().st_size for f in (root/'assets').glob('*'))
        brief={'uploaded_MB':round(result['uploaded_bytes']/1e6,1),'total_MB':round(total/1e6,1),
               'percent':round(100*result['uploaded_bytes']/total,2),
               'build_ready':result['build_ready'],'offline_build_started':result['offline_build_started'],
               'experiment':result['experiment'],'ssh_path':selected}
        for key in ('api_relay_http_status','api_relay_error'):
            if key in result:brief[key]=result[key]
        if prior and result['time']>prior['time']:
            brief['recent_MB_s']=round((result['uploaded_bytes']-prior['uploaded_bytes'])/1e6/(result['time']-prior['time']),3)
        if result.get('build_tail'):brief['build_tail']=result['build_tail']
        print(json.dumps(brief,indent=2))
    else:print(p.stdout)
    (root/'latest-progress.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (root/'progress-history.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(result)+'\n')
