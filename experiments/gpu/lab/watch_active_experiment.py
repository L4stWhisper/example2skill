"""Read-only 30-second operator monitoring; no prompts, keys, or raw logs exported."""
import json
from pathlib import Path
import subprocess
import time

ROOT = '/data/sunjh/example2skill/cumulative-v6-20261020'
CONTAINER = 'e2s-cumulative-v6-20261020'
PROBE = r'''
from pathlib import Path
import json,time,subprocess
r=Path(ROOT)
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return None
out={'observed_at':time.time(),'experiment_root':ROOT,'state':read(r/'status.json'),'executions':[]}
for stage in sorted((r/'training').glob('round-*')):
 author=stage/'runs/author'
 if author.exists():
  out.setdefault('authors',[]).append({'stage':stage.name,'receipt':read(author/'receipt.json'),'log_sizes':{n:(author/n).stat().st_size for n in ['stdout.jsonl','stderr.log'] if (author/n).exists()}})
 for p in sorted((stage/'executions').glob('repeat-*')):
  entry={'stage':stage.name,'repeat':p.name,'clock':read(p/'budget-clock.json')}
  if entry['clock']:entry['elapsed_s']=time.time()-entry['clock']['wall_start']
  active=read(p/'runs/executor/launch.json')
  if active and not (p/'runs/executor/receipt.json').exists():
   uid=active['uid']
   processes=subprocess.run(['ps','-u',str(uid),'-o','pid,ppid,etimes,pcpu,pmem,comm','--no-headers'],capture_output=True,text=True,timeout=5)
   entry['executor_processes']=[]
   for line in processes.stdout.splitlines():
    parts=line.split(None,5)
    if len(parts)!=6:continue
    process={'pid':int(parts[0]),'ppid':int(parts[1]),'elapsed_s':int(parts[2]),'cpu_percent':float(parts[3]),'memory_percent':float(parts[4]),'command':parts[5]}
    entry['executor_processes'].append(process)
   entry['long_cpu_job_warning']=any(x['elapsed_s']>120 and x['cpu_percent']>85 and x['command'] not in ['node','MainThread'] for x in entry['executor_processes'])
  for name in ['reference-eval','runs/executor','final-acceptance/evaluation-run']:
   folder=p/name
   receipt=read(folder/'receipt.json') or read(folder/'evaluation-run/receipt.json')
   launch=read(folder/'launch.json') or read(folder/'evaluation-run/launch.json')
   if receipt or launch:entry[name]={'receipt':receipt,'launch':launch}
  score=read(p/'reference-eval/score.json')
  if score:entry['reference']={k:score.get(k) for k in ['status','median_us']}
  events=read(p/'auc/events.json') or []
  entry['attempts_completed']=len(events)
  entry['attempts_passed']=sum(e.get('status')=='passed' and e.get('within_budget') for e in events)
  entry['recent_events']=[{k:e.get(k) for k in ['status','started_s','completed_s','latency_s','within_budget']} for e in events[-3:]]
  pending=[]
  for attempt in (p/'auc/attempts').glob('*'):
   if not (attempt/'event.json').exists():
    pending.append({'id':attempt.name,'age_s':time.time()-attempt.stat().st_mtime,'evaluator_receipt':read(attempt/'evaluation-run/receipt.json')})
  entry['pending_evaluations']=pending
  auc=read(p/'auc/auc.json')
  if auc:entry['best']={k:auc.get(k) for k in ['baseline_s','final_best_latency_s','first_improvement_s','normalized_auc']}
  log=p/'runs/executor/stdout.jsonl';err=p/'runs/executor/stderr.log'
  entry['executor_log_sizes']={x.name:x.stat().st_size for x in [log,err] if x.exists()}
  if err.exists():
   with err.open('rb') as stream:
    stream.seek(max(0,err.stat().st_size-65536));tail=stream.read().decode(errors='replace').lower()
   entry['executor_error_markers']=[x for x in ['duplicate message_start','malformed_response','unauthorized','econnrefused','etimedout','permission denied','cannot find module'] if x in tail]
  out['executions'].append(entry)
print(json.dumps(out))
'''


def main():
    folder = Path('/data/sunjh/example2skill/network/active-monitor') / Path(ROOT).name
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    seen_running = False
    while True:
        result = subprocess.run(['docker','exec',CONTAINER,'/opt/venv/bin/python','-c','ROOT='+repr(ROOT)+'\n'+PROBE],capture_output=True,text=True,timeout=25)
        if result.returncode:
            value = {'observed_at':time.time(),'monitor_error':'container_probe_failed'}
            state = subprocess.run(['docker','inspect',CONTAINER,'--format','{{.State.Running}}'],capture_output=True,text=True)
            value['container_running'] = state.returncode == 0 and state.stdout.strip() == 'true'
        else:
            value = json.loads(result.stdout)
            seen_running = True
        gpu = subprocess.run(['nvidia-smi','--query-gpu=index,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        value['gpu_status_csv'] = gpu.stdout.strip()
        apps = subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        value['gpu_processes_csv'] = apps.stdout.strip()
        thermal = subprocess.run(['nvidia-smi','--query-gpu=index,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        value['thermal_status_csv'] = thermal.stdout.strip()
        temp = folder/'latest.tmp'
        temp.write_text(json.dumps(value,indent=2));temp.replace(folder/'latest.json')
        with (folder/'history.jsonl').open('a') as stream:stream.write(json.dumps(value)+'\n')
        if (value.get('state') or {}).get('phase') in ('completed','blocked_or_failed') or (seen_running and value.get('container_running') is False):
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
