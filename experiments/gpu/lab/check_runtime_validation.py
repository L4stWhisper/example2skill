"""Retrieve diagnostic evidence without reading credentials or Agent logs."""
import json
from pathlib import Path
import subprocess
from run_runtime_validation import SSH,PROXY,SERVER,ROOT

probe=r'''
from pathlib import Path
import json,hashlib
root=Path(ROOT)
result={}
result['tested_source_sha256']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ('bench.py','auc_runner.py','native_backend.py','loop.py','model_config.py','native_config.py','parallel_repeats.py','validate_gpu_runtime.py')}
for name in ('validation-result.json','image.json','model-validation.json'):
 p=root/name
 if p.exists():result[name]=json.loads(p.read_text())
p=root/'preflight/dual-gpu/result.json'
if p.exists():result['startup_preflight']=json.loads(p.read_text())
control=root/'autodl-code-control'
if control.exists():
 result['autodl_code_control']={}
 for p in control.glob('result-*.json'):result['autodl_code_control'][p.stem]=json.loads(p.read_text())
 p=control/'completed.json'
 if p.exists():result['autodl_code_control']['completed']=json.loads(p.read_text())
 for p in control.glob('worker-*.log'):result['autodl_code_control'][p.name]=p.read_text(errors='replace')[-1800:]
for p in root.glob('repeat-*/**/*.json'):
 if p.name in ('build-result.json','runtime-preflight.json','receipt.json','result.json'):
  result[str(p.relative_to(root))]=json.loads(p.read_text())
for pattern in ('worker-*.log','startup-validation*.log','preflight/dual-gpu/repeat-*/run/stderr.log','repeat-*/build-run/stderr.log','repeat-*/evaluation/evaluation-run/stderr.log'):
 for p in root.glob(pattern):result[str(p.relative_to(root))]=p.read_text(errors='replace')[-2500:]
trace=root/'gpu-trace.json'
if trace.exists():
 samples=json.loads(trace.read_text());result['gpu_trace_samples']=len(samples)
 result['latest_gpu_trace']=samples[-1] if samples else None
 result['active_gpu_uuids']=sorted(set(line.split(',')[1].strip() for s in samples for line in s['processes'].splitlines() if ',' in line))
 summary={}
 for sample in samples:
  for line in sample['gpus'].splitlines():
   fields=[x.strip() for x in line.split(',')]
   if len(fields)<6:continue
   item=summary.setdefault(fields[0],{'max_temperature_c':0,'min_sm_clock_mhz':100000,'max_sm_clock_mhz':0})
   item['max_temperature_c']=max(item['max_temperature_c'],int(fields[2]))
   mhz=int(fields[3].split()[0]);item['min_sm_clock_mhz']=min(item['min_sm_clock_mhz'],mhz);item['max_sm_clock_mhz']=max(item['max_sm_clock_mhz'],mhz)
 result['gpu_load_summary']=summary
print(json.dumps(result))
'''
code='import subprocess\np=subprocess.run('+repr(['docker','run','--rm','--entrypoint','/opt/venv/bin/python','--network','none',
 '--mount','type=bind,source='+SERVER+',target='+SERVER+',readonly','e2s-cumulative:20261020-dev1','-c','ROOT='+repr(SERVER)+'\n'+probe])+',capture_output=True,text=True)\nprint(p.stdout)\nprint(p.stderr)'
p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ConnectTimeout=12','-o','ProxyCommand='+PROXY,
 'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=45)
print(p.stdout);print(p.stderr);p.check_returncode()
result=json.loads(p.stdout)
output=ROOT/'outputs/gpu'/Path(SERVER).name
output.mkdir(parents=True,exist_ok=True)
(output/'latest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
