"""Operator-side public status snapshots, no raw role logs or credentials."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time

CONTAINER='e2s-cumulative-v3-20261019'


def snapshot(root):
    container='e2s-'+root.name
    probe=subprocess.run(['docker','inspect',container,'--format','{{.State.Running}}'],capture_output=True,text=True)
    running=probe.returncode==0 and probe.stdout.strip()=='true'
    result={'observed_at':time.time(),'container_running':running}
    code=r'''
import json
from pathlib import Path
root=Path(ROOT)
result={'state':json.loads((root/'status.json').read_text())}
p=root/'preflight/result.json'
if p.exists():result['harness_preflight']=json.loads(p.read_text())
episodes=[]
for stage in sorted((root/'training').glob('round-*')):
 item={'stage':stage.name}
 p=stage/'repeat-summary.json'
 if p.exists():
  s=json.loads(p.read_text());item['summary']={k:s.get(k) for k in ('n','objective','final_best_latency_s','independent_acceptance_passes')}
 runs=[]
 for folder in sorted((stage/'executions').glob('repeat-*')):
  entry={'repeat':folder.name}
  p=folder/'runs/executor/receipt.json'
  if p.exists():
   receipt=json.loads(p.read_text());entry['executor']={k:receipt.get(k) for k in ('status','active_wall_seconds','continuation_count','cleanup_rc')}
  p=folder/'auc/auc.json'
  if p.exists():
   auc=json.loads(p.read_text());entry['scores']={k:auc.get(k) for k in ('baseline_s','final_best_latency_s','first_improvement_s','normalized_auc')};entry['scored_attempt_count']=len(auc.get('attempts',[]))
  runs.append(entry)
 item['executions']=runs;episodes.append(item)
result['training']=episodes
print(json.dumps(result))
'''
    if running:
        p=subprocess.run(['docker','exec',container,'/opt/venv/bin/python','-c','ROOT='+repr(str(root))+'\n'+code],capture_output=True,text=True,timeout=25)
        if p.returncode==0:result.update(json.loads(p.stdout))
        else:result['snapshot_error']='container_status_read_failed'
    else:
        p=subprocess.run(['docker','cp',container+':'+str(root/'status.json'),'-'],capture_output=True,timeout=15)
        if p.returncode==0:
            with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tar:
                result['state']=json.load(tar.extractfile(tar.getmembers()[0]))
        else:
            try:result['state']=json.loads((root/'status.json').read_text())
            except (OSError,ValueError):result['state']={'phase':'unknown'}
    p=subprocess.run(['nvidia-smi','--query-gpu=index,temperature.gpu,clocks.sm,power.draw,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
    result['gpu_status_csv']=p.stdout.strip()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--interval',type=int,default=900)
    args=p.parse_args();folder=args.root/'monitor';folder.mkdir(exist_ok=True)
    while True:
        value=snapshot(args.root);tmp=folder/'latest.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(folder/'latest.json')
        with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
        if value.get('state',{}).get('phase') in ('completed','blocked_or_failed'):break
        time.sleep(args.interval)
