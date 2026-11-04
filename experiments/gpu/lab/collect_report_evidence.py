"""Read-only, allowlisted report evidence; never export raw model IO/headers."""
import base64
import json
from pathlib import Path
import subprocess
from run_runtime_validation import SSH,PROXY,ROOT

OUT=ROOT/'reports/example2skill-ablation-20261023'
PROBE=r'''
from pathlib import Path
import base64,collections,json,re
base=Path('/data/sunjh/example2skill')
arms={'with_example':'cumulative-v6-20261020','no_example':'cumulative-no-example-v1-20261021'}
out={'context':[],'files':{},'runtime_files':{},'thermal':{}}
def read_events(path):
 if not path.exists():return []
 raw=path.read_text(errors='replace')
 try:return [json.loads(raw)]
 except ValueError:
  rows=[]
  for line in raw.splitlines():
   try:rows.append(json.loads(line))
   except ValueError:pass
  return rows
def numeric(d):
 return {k:v for k,v in d.items() if isinstance(v,(int,float,bool))} if isinstance(d,dict) else {}
error_patterns=['context_length_exceeded','maximum context length','context window exceeded','prompt is too long','prompt too long','token limit exceeded']
for arm,folder in arms.items():
 root=base/folder
 for name in ['protocol-freeze.json','stream-retry02-patch.json','author-delivery-recovery-patch.json','author-record-recovery.json']:
  p=root/name
  if p.is_file():out['runtime_files'][arm+'/'+name]=base64.b64encode(p.read_bytes()).decode()
 for stage in range(5):
  s=root/f'training/round-{stage:02d}';author=s/'author'
  for name in ['TASK.md','inferred-task.md','executor-task.md','evidence.json','generation.json','protocol.json','history/history-manifest.json']:
   p=author/name
   if p.is_file():
    data=p.read_bytes()
    if re.search(rb'sk-[A-Za-z0-9_-]{20,}',data):raise RuntimeError('Credential-like content in allowed record')
    out['files'][arm+f'/S{stage+1:02d}/'+name]=base64.b64encode(data).decode()
  for role,run in [('author',s/'runs/author'),('executor0',s/'executions/repeat-00/runs/executor'),('executor1',s/'executions/repeat-01/runs/executor')]:
   events=read_events(run/'stdout.jsonl');err=(run/'stderr.log').read_text(errors='replace') if (run/'stderr.log').exists() else ''
   row={'arm':arm,'stage':stage+1,'role':role,'stdout_bytes':(run/'stdout.jsonl').stat().st_size if (run/'stdout.jsonl').exists() else 0,
        'explicit_context_error_matches':{key:err.lower().count(key) for key in error_patterns},
        'stream_closed_errors':err.count('dsh: STREAM_CLOSED:'),
        'event_types':dict(collections.Counter(e.get('type','root') for e in events if isinstance(e,dict))),
        'compaction_event_tags':[]}
   p=run/'receipt.json'
   if p.exists():
    receipt=json.loads(p.read_text());row['receipt']={k:receipt.get(k) for k in ['status','wall_seconds','active_wall_seconds','continuation_count','cleanup_rc']}
   if role=='author':
    e=events[0] if events else {};row['aggregate_usage']=numeric(e.get('usage',{}));row['final_projection']=numeric(e.get('projection',{}))
    calls=[];tool_names=collections.Counter();history_mentions=set();trace_paths=list((run/'state/.zcode/cli/rollout').glob('model-io-*.jsonl'))
    for path in trace_paths:
     for call in read_events(path):
      request=call.get('request',{});response=call.get('response',{});usage=numeric(response.get('usage',{}))
      calls.append({'duration_ms':call.get('durationMs'),'usage':usage,'finish_reason':response.get('finishReason'),'message_count':request.get('messageCount')})
      for t in response.get('toolCalls') or []:
       tool_names[t.get('name','unknown')]+=1
       text=json.dumps(t.get('input',{}))
       history_mentions.update(re.findall(r'history/round-\d{2}',text))
    row.update(requests=calls,tool_names=dict(tool_names),tool_arguments_mention_history=sorted(history_mentions),
       peak_request_input_tokens=max([x['usage'].get('inputTokens',0) for x in calls] or [0]),
       length_finish_count=sum(x['finish_reason'] in ['length','max-tokens'] for x in calls))
    if (author/'history/history-manifest.json').exists():
     h=json.loads((author/'history/history-manifest.json').read_text());row['history_available']={'stages':h['completed_stages'],'files':len(h['files']),'bytes':sum((author/'history'/n).stat().st_size for n in h['files'])}
   else:
    steps=[];phases=collections.Counter()
    for e in events:
     if not isinstance(e,dict):continue
     phases[e.get('phase','none')]+=1
     tag=str(e.get('type',''))+' '+str(e.get('phase',''))
     if any(word in tag.lower() for word in ['compact','truncate','context']):row['compaction_event_tags'].append(tag)
     if e.get('type')=='status' and e.get('phase')=='step_end' and isinstance(e.get('usage'),dict):
      u=numeric(e['usage']);steps.append({'turn':e.get('turn'),'step':e.get('step'),'usage':u,
       'effective_input_tokens':u.get('inputTokens',0)+u.get('cacheReadTokens',0)+u.get('cacheWriteTokens',0)})
    row.update(step_usage=steps,status_phases=dict(phases),peak_reported_effective_input_tokens=max([x['effective_input_tokens'] for x in steps] or [0]),
      effective_input_accounting='DSh inputTokens excludes cache: inputTokens + cacheReadTokens + cacheWriteTokens')
   out['context'].append(row)
  for repeat in range(2):
   execution=s/f'executions/repeat-{repeat:02d}'
   selected=[]
   for rel in ['budget-clock.json','runs/executor/receipt.json','runs/executor/continuations.json','reference-eval/score.json','final-acceptance/score.json']:
    if (execution/rel).is_file():selected.append(execution/rel)
   for attempt in (execution/'auc/attempts').glob('*'):
    for name in ['submission.py','event.json','score.json','response.json']:
     p=attempt/name
     if p.is_file():selected.append(p)
   for p in selected:
    data=p.read_bytes()
    if re.search(rb'sk-[A-Za-z0-9_-]{20,}',data):raise RuntimeError('Credential-like content in allowed runtime record')
    out['runtime_files'][arm+f'/S{stage+1:02d}/repeat-{repeat:02d}/'+p.relative_to(execution).as_posix()]=base64.b64encode(data).decode()
 # Monitor records contain no prompts/keys. Match thermal samples to search or acceptance.
 history=base/'network/active-monitor'/folder/'history.jsonl';summary={}
 if history.exists():
  for e in read_events(history):
   wall=e.get('observed_at',0)
   for run in e.get('executions',[]):
    stage=run.get('stage');repeat=run.get('repeat');clock=run.get('clock') or {};origin=clock.get('wall_start')
    if origin is None:continue
    live_clock=root/'training'/str(stage)/'executions'/str(repeat)/'budget-clock.json'
    if not live_clock.is_file() or json.loads(live_clock.read_text()).get('wall_start')!=origin:continue
    receipt=(run.get('runs/executor') or {}).get('receipt') or {}
    end=origin+receipt.get('active_wall_seconds',3600)
    acceptance=run.get('final-acceptance/evaluation-run') or {};launch=acceptance.get('launch') or acceptance.get('receipt') or {};accepted=acceptance.get('receipt') or {}
    astart=launch.get('started_at');aend=astart+accepted.get('wall_seconds',3600) if astart else None
    period='search' if origin<=wall<=end else 'acceptance' if astart and astart<=wall<=aend else None
    if not period:continue
    key=stage+'/'+repeat+'/'+period;item=summary.setdefault(key,{'samples':0,'thermal_active_samples':0,'max_temperature_c':0,'min_sm_clock_mhz':100000})
    index=int(repeat.split('-')[-1]);lines=e.get('gpu_status_csv','').splitlines()
    if index>=len(lines):continue
    fields=[x.strip() for x in lines[index].split(',')]
    try:item['max_temperature_c']=max(item['max_temperature_c'],int(fields[1]));item['min_sm_clock_mhz']=min(item['min_sm_clock_mhz'],int(fields[2].split()[0]));item['samples']+=1
    except (ValueError,IndexError):continue
    thermal=e.get('thermal_status_csv','').splitlines()
    if index<len(thermal) and ', Active' in thermal[index]:item['thermal_active_samples']+=1
 out['thermal'][arm]=summary
print(json.dumps(out))
'''


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    command=['docker','run','--rm','--entrypoint','/opt/venv/bin/python','--network','none']
    for name in ['cumulative-v6-20261020','cumulative-no-example-v1-20261021','network/active-monitor']:
        path='/data/sunjh/example2skill/'+name
        command+=['--mount','type=bind,source='+path+',target='+path+',readonly']
    command+=['e2s-cumulative:20261020-dev1','-c',PROBE]
    code='import subprocess\np=subprocess.run('+repr(command)+',capture_output=True,text=True,check=True)\nprint(p.stdout)'
    p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ClearAllForwardings=yes','-o','ProxyCommand='+PROXY,
                      'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=180)
    if p.returncode:raise RuntimeError(p.stderr[-1200:])
    data=json.loads(p.stdout)
    for name,encoded in data.pop('files').items():
        target=OUT/'05_evidence/author_records'/name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(base64.b64decode(encoded))
    for name,encoded in data.pop('runtime_files').items():
        target=OUT/'05_evidence/runtime_records'/name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(base64.b64decode(encoded))
    target=OUT/'05_evidence/agent_context_and_thermal.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps({'contexts_collected':len(data['context']),'evidence_file':str(target),
                     'raw_model_io_and_headers_exported':False,'model_api_calls':0}))


if __name__=='__main__':main()
