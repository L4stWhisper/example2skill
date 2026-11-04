"""Refuse a new formal freeze unless real runtime evidence matches its code."""
import hashlib
import json
from pathlib import Path

IMAGE='e2s-cumulative:20261020-dev1'
IMAGE_ID='sha256:a074164258b2f57b5941786fd48c4767dab170c80956ca1e0f47105f8bcafb09'


def require_runtime_acceptance(receipt, project, env_file):
    data=json.loads(Path(receipt).read_text(encoding='utf-8'))
    def require(ok,message):
        if not ok:raise RuntimeError('Runtime not accepted: '+message)
    measured=data.get('validation-result.json',{})
    require(measured.get('passed') and not measured.get('thermal_throttling_observed'), 'real dual GPU pipeline/thermal validation')
    require(data.get('image.json',{}).get('id')==IMAGE_ID,'repaired image ID')
    uuids=[]
    for repeat in range(2):
        r=measured.get(f'repeat_{repeat}',{});build=r.get('build',{})
        uuid=r.get('observed_gpu_uuid')
        require(uuid and uuid==r.get('score_device')==build.get('observed_gpu_uuid')==build.get('assigned_gpu_uuid'), 'physical GPU identity')
        require(build.get('triton_compilation') and build.get('cuda_python_extension_compilation'), 'real compiler execution')
        require(r.get('pipeline')==[['test','benchmark','leaderboard']] and r.get('score_status')=='passed','complete scorer pipeline')
        uuids.append(uuid)
    require(len(set(uuids))==2,'different physical GPUs')
    require(data.get('startup_preflight',{}).get('passed'),'actual formal startup preflight')
    model=data.get('model-validation.json',{})
    require(model.get('passed') and set(model.get('results',{}))=={'author','executor'},'real model tool calls')
    require(model['results']['executor'].get('foreground_wait_did_not_kill_command'),'non-killing command wait')
    require(model.get('source_env_sha256')==hashlib.sha256(Path(env_file).read_bytes()).hexdigest(),'latest .env')
    hashes=data.get('tested_source_sha256',{})
    for name in ('bench.py','auc_runner.py','native_backend.py','loop.py','model_config.py','native_config.py','parallel_repeats.py','validate_gpu_runtime.py'):
        if name=='bench.py':source=Path(project)/'skills/example2skill/scripts'/name
        elif name in ('model_config.py','native_config.py'):source=Path(project)/'experiments/gpu'/name
        else:source=Path(project)/'experiments/gpu/lab'/name
        require(hashes.get(name)==hashlib.sha256(source.read_bytes()).hexdigest(),'tested code differs: '+name)
    return {'image':IMAGE,'image_id':IMAGE_ID,'physical_gpu_uuids':uuids,'tested_source_sha256':hashes,
            'source_env_sha256':model['source_env_sha256'],'formal_experiment_started':False}
