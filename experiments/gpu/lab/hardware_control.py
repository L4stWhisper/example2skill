"""Symmetric GPU settings, real concurrent load qualification, and fail-closed monitoring."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

IMAGE = 'e2s-cumulative:20261020-dev1'
UUIDS = ['GPU-ecfda71f-1263-b776-bdb8-058a83610ad2', 'GPU-32950e4f-bc45-c4d0-45ba-043b63ee1c7a']
FIELDS = 'index,uuid,temperature.gpu,temperature.memory,clocks.sm,clocks.mem,power.limit,utilization.gpu,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown'
WORKER = r'''
import json,time,torch
from pathlib import Path
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=True
a=torch.randn(4096,4096,device='cuda'); b=torch.randn_like(a)
x=torch.randn(128,256,256,device='cuda')
torch.cuda.synchronize(); start=time.monotonic(); n=0
while time.monotonic()-start < SECONDS:
 y=a@b
 z=torch.fft.rfft2(x)
 w=torch.fft.irfft2(z,s=(256,256))
 torch.cuda.synchronize(); n+=1
assert torch.isfinite(y).all() and torch.isfinite(w).all()
Path('/evidence/worker-REPEAT.json').write_text(json.dumps({'passed':True,'iterations':n,'wall_s':time.monotonic()-start,'gpu_uuid':'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')}))
'''


def save(path, value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def sample():
    result=subprocess.run(['nvidia-smi','--query-gpu='+FIELDS,'--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
    rows=[]
    for line in result.stdout.splitlines():
        v=[x.strip() for x in line.split(',')]
        if v[1] not in UUIDS:continue
        rows.append(dict(index=int(v[0]),uuid=v[1],temperature_gpu=float(v[2]),temperature_memory=float(v[3]),
                         sm_mhz=float(v[4]),memory_mhz=float(v[5]),power_limit_w=float(v[6]),utilization=float(v[7]),
                         sw_thermal=v[8].lower()=='active',hw_thermal=v[9].lower()=='active'))
    if len(rows)!=2:raise RuntimeError('Both expected physical GPUs must be visible')
    return rows


def violations(rows, sm, memory):
    errors=[]
    for row in rows:
        tag='GPU'+str(row['index'])
        if row['sw_thermal'] or row['hw_thermal']:errors.append(tag+': thermal throttling')
        if row['temperature_gpu']>=83 or row['temperature_memory']>=92:errors.append(tag+': thermal safety margin exhausted')
        if row['utilization']>=10 and abs(row['sm_mhz']-sm)>15:errors.append(tag+': loaded SM frequency deviated')
        if row['utilization']>=10 and abs(row['memory_mhz']-memory)>2:errors.append(tag+': loaded memory frequency deviated')
    if len({row['power_limit_w'] for row in rows})!=1:errors.append('GPU power caps differ')
    return errors


def qualify(root,sm,seconds):
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True,mode=0o700)
    occupancy=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
    save(root/'gpustat-before.json',occupancy)
    if any(g.get('processes') or g['memory.used']>0 for g in occupancy['gpus'] if g['uuid'] in UUIDS):
        raise RuntimeError('Both GPUs must be completely free before clock changes/load')
    save(root/'settings-before.json',{'gpus':sample()})
    settings=[]
    for uuid in UUIDS:
        for args in (['-lgc',f'{sm},{sm}'],['-lmc','1593,1593'],['-ac',f'1593,{sm}']):
            result=subprocess.run(['docker','run','--rm','--gpus','all','--cap-add','SYS_ADMIN',IMAGE,
                                   'nvidia-smi','-i',uuid,*args],capture_output=True,text=True,timeout=30)
            settings.append({'uuid':uuid,'arguments':args,'rc':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
            save(root/'clock-commands.json',settings)
            if result.returncode:raise RuntimeError('Symmetric clock setting failed; inspect clock-commands.json')
    # Start each qualification from a comparable cool state, not the residual
    # heat of the previous failed load. This is outside every Agent budget.
    cooling_started=time.monotonic()
    while True:
        rows=sample()
        if all(r['temperature_gpu']<=55 and r['temperature_memory']<=70 for r in rows):break
        save(root/'cooldown.json',{'observed_at':time.time(),'gpus':rows})
        if time.monotonic()-cooling_started>300:raise RuntimeError('GPUs did not cool sufficiently for comparable load qualification')
        time.sleep(2)
    workers=[]; streams=[]; names=[]; samples=[]; errors=[]
    try:
        for repeat,uuid in enumerate(UUIDS):
            name=root.name+'-gpu'+str(repeat);names.append(name)
            code=WORKER.replace('SECONDS',str(seconds)).replace('REPEAT',str(repeat))
            stream=(root/f'worker-{repeat}.log').open('w');streams.append(stream)
            workers.append(subprocess.Popen(['docker','run','--rm','--name',name,'--gpus','device='+uuid,
                '--env','HOME=/evidence','--env','TMPDIR=/evidence','--mount',f'type=bind,source={root},target=/evidence',
                IMAGE,'/opt/venv/bin/python','-c',code],stdout=stream,stderr=subprocess.STDOUT))
        start=time.monotonic()
        while any(p.poll() is None for p in workers):
            rows=sample();bad=violations(rows,sm,1593)
            # Startup can transiently change clocks; never ignore thermal warnings.
            if time.monotonic()-start<15:bad=[e for e in bad if 'frequency deviated' not in e]
            value={'observed_at':time.time(),'elapsed_s':time.monotonic()-start,'gpus':rows,'violations':bad}
            samples.append(value);save(root/'status.json',value)
            with (root/'samples.jsonl').open('a') as file:file.write(json.dumps(value)+'\n')
            if bad:errors.extend(bad);break
            time.sleep(2)
        if errors:
            for name in names:subprocess.run(['docker','stop','-t','3',name],capture_output=True,timeout=15)
        codes=[p.wait(timeout=30) for p in workers]
        proofs=[json.loads((root/f'worker-{r}.json').read_text()) if (root/f'worker-{r}.json').exists() else {} for r in range(2)]
        passed=(not errors and codes==[0,0] and len(samples)>seconds/3 and all(p.get('passed') and p.get('gpu_uuid')==UUIDS[i] for i,p in enumerate(proofs)))
        result={'passed':passed,'sm_clock_mhz':sm,'memory_clock_mhz':1593,'memory_clock_control':'applications clocks; independent memory lock unsupported on this device',
                'power_limit_w':[r['power_limit_w'] for r in sample()],
                'sample_seconds':2,'load_seconds':seconds,'sample_count':len(samples),'errors':errors,'gpu_devices':UUIDS,
                'qualified_at':time.time(),'workers':proofs,'exit_codes':codes,
                'max_gpu_temperatures':[max(s['gpus'][i]['temperature_gpu'] for s in samples) for i in range(2)],
                'max_memory_temperatures':[max(s['gpus'][i]['temperature_memory'] for s in samples) for i in range(2)]}
        save(root/'qualification.json',result)
    finally:
        for name in names:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)
        for stream in streams:stream.close()


def _guard(root,container):
    policy=json.loads((root/'protocol-freeze.json').read_text());sm=policy['planned_sm_clock_mhz'];memory=policy['planned_memory_clock_mhz']
    seen=False
    while True:
        state=subprocess.run(['docker','inspect',container,'--format','{{.State.Running}}'],capture_output=True,text=True,timeout=10)
        running=state.returncode==0 and state.stdout.strip()=='true'
        if running:seen=True
        rows=sample();bad=violations(rows,sm,memory)
        event={'observed_at':time.time(),'healthy':not bad,'gpus':rows,'violations':bad,'container_running':running}
        save(root/'hardware-health.json',event)
        with (root/'hardware-history.jsonl').open('a') as file:file.write(json.dumps(event)+'\n')
        if bad:
            save(root/'hardware-violation.json',event)
            if running:subprocess.run(['docker','stop','-t','10',container],capture_output=True,timeout=30)
            save(root/'status.json',{'phase':'blocked_hardware','updated_at':time.time(),'details':event,'affected_stage_not_valid_for_primary_analysis':True})
            return
        if seen and not running:return
        time.sleep(2)


def guard(root,container):
    try:
        _guard(root,container)
    except Exception as exc:
        event={'observed_at':time.time(),'healthy':False,'violations':['hardware monitor failed: '+type(exc).__name__]}
        save(root/'hardware-health.json',event)
        save(root/'hardware-violation.json',event)
        subprocess.run(['docker','stop','-t','10',container],capture_output=True,timeout=30)
        save(root/'status.json',{'phase':'blocked_hardware','updated_at':time.time(),'details':event,
                                'affected_stage_not_valid_for_primary_analysis':True})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['qualify','guard']);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--sm-clock',type=int,default=900);parser.add_argument('--seconds',type=int,default=300);parser.add_argument('--container')
    args=parser.parse_args()
    os.umask(0o077)
    if args.mode=='qualify':qualify(args.root,args.sm_clock,args.seconds)
    else:guard(args.root,args.container)
