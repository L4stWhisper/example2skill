"""Freeze single-arm 5x2 cumulative-feedback inputs, with no test-set tasks."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/gpu'))
sys.path.insert(0,str(ROOT/'skills/example2skill/scripts'))
from model_config import read_env
from prepare_episode import prepare
from model_relay import effective_values
from runtime_acceptance import require_runtime_acceptance

SERVER='/data/sunjh/example2skill/cumulative-v6-20261020'
GPU_DEVICES=[{'index':0,'uuid':'GPU-ecfda71f-1263-b776-bdb8-058a83610ad2'},
             {'index':1,'uuid':'GPU-32950e4f-bc45-c4d0-45ba-043b63ee1c7a'}]


def build(output,env_file=None,no_example=False,example_only=False,hardware_receipt=None,
          acceptance_receipt=None,fixed_reference_dir=None,method_skill=None):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    env_file=Path(env_file) if env_file is not None else ROOT/'experiments/gpu/.env'
    acceptance=require_runtime_acceptance(acceptance_receipt or ROOT/'outputs/gpu/runtime-validation-20261020-r2/latest.json',ROOT,env_file)
    if sum([bool(no_example),bool(example_only),method_skill is not None])>1:raise ValueError('Choose one arm')
    matched=example_only or method_skill is not None
    if matched and hardware_receipt is None:raise ValueError('Matched experiment requires real dual GPU qualification')
    if matched and fixed_reference_dir is None:raise ValueError('Matched experiment requires fixed premeasured reference receipts')
    hardware=json.loads(Path(hardware_receipt).read_text(encoding='utf-8')) if hardware_receipt else None
    if hardware and not hardware.get('passed'):raise ValueError('Hardware qualification failed')
    server=('/data/sunjh/example2skill/cumulative-general-meta-v1-20261025' if method_skill is not None else
            '/data/sunjh/example2skill/cumulative-example-only-v1-20261023' if example_only else
            '/data/sunjh/example2skill/cumulative-no-example-v1-20261021' if no_example else SERVER)
    arm='example_only' if example_only else 'no_example' if no_example else 'example2skill'
    stages=8 if matched else 5
    executor_seconds=7200 if matched else 3600
    output.mkdir(parents=True)
    lab=Path(__file__).parent
    for name in ('cumulative_runner.py','loop.py','native_backend.py','model_relay.py','research_metrics.py',
                 'training_history.py','research_author.py','auc_runner.py','auc_metrics.py','auc_service.py','auc_client.py','full_window.py','search_contract.py','parallel_repeats.py','validate_gpu_runtime.py','author_delivery.py','hardware_control.py'):
        shutil.copyfile(lab/name,output/name)
    for name in ('model_config.py','native_config.py'):shutil.copyfile(ROOT/'experiments/gpu'/name,output/name)
    shutil.copyfile(lab/'monitor_cumulative.py',output/'monitor_operator.py')
    for name in ('bench.py','prepare_episode.py'):shutil.copyfile(ROOT/'skills/example2skill/scripts'/name,output/name)
    manifest_data=json.loads((ROOT/'experiments/gpu/manifests/train-conv2d.json').read_text(encoding='utf-8'))
    manifest_data['executor_budget_seconds']=executor_seconds
    if no_example:
        manifest_data['files']=[entry for entry in manifest_data['files'] if not entry['dest'].startswith('artifact/')]
    manifest=output/'train-manifest.json';manifest.write_text(json.dumps(manifest_data,indent=2),encoding='utf-8')
    selected_meta=Path(method_skill) if method_skill is not None else ROOT/'skills/example2skill'
    prepare(manifest,ROOT,output/'author-template','author',meta_skill=None if example_only else selected_meta)
    if no_example or example_only or method_skill is not None:
        from research_author import author_request
        template=output/'author-template'
        (template/'TASK.md').write_text(author_request(arm,1,stages,executor_seconds),encoding='utf-8')
        ep=json.loads((template/'episode.json').read_text());ep['files']['TASK.md']=hashlib.sha256((template/'TASK.md').read_bytes()).hexdigest()
        ep['artifact_present']=not no_example
        (template/'episode.json').write_text(json.dumps(ep,indent=2),encoding='utf-8')
        if no_example and (template/'artifact').exists():raise RuntimeError('Artifact leaked into no-example package')
        if example_only:
            if (template/'meta-skill').exists() or any(n.startswith('meta-skill/') for n in ep['files']):
                raise RuntimeError('Meta Skill leaked into baseline')
            if not (template/'artifact/submission.py').is_file():raise RuntimeError('Baseline exemplar missing')
    # Only Conv2D is shipped. No Histogram or additional benchmark is present.
    prepare(manifest,ROOT,output/'inputs/conv2d_v2','executor')
    env_file=Path(env_file) if env_file is not None else ROOT/'experiments/gpu/.env'
    values=read_env(env_file);effective=effective_values(values)
    config={'base':server,'engine':'unix','python':'/opt/venv/bin/python','runtime':'/opt/e2s-runtime',
        'runtime_path':'/opt/venv/bin:/opt/e2s-runtime/node-v24.21.0-linux-x64/bin:/opt/e2s-runtime/dsh/node_modules/.bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin',
        'gpu_index':0,'gpu_uuid':'GPU-ecfda71f-1263-b776-bdb8-058a83610ad2','school_relay':True,
        'executor_command_policy':'budget_only',
        'author_base_url':effective['E2S_AUTHOR_BASE_URL'],'repeats':1,'evaluation_seconds':3600,
        'executor_forbidden_files':['private/models.env']+([] if no_example else ['author-template/artifact/submission.py'])}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    policy={'id':Path(server).name,'arm':arm,
        'artifact_visible':not no_example,'meta_skill_visible':not example_only,
        'comparison_to':'cumulative-v6-20261020' if no_example else None,
        'stages':stages,'executor_repeats_per_stage':2,
        'training_task':'conv2d_v2','test_tasks':[],'comparison_arms':[],
        'executor_seconds':executor_seconds,'author_seconds':3600,'evaluation_seconds':3600,'require_full_window':True,
        'objective':'log-latency-endpoint','endpoint_weight':0.5,'time_weighting':'linear',
        'training_base':server,'server_output':server,'selection':f'final_stage_{stages}',
        'history':'all_previous_same_chain_training_stages_and_both_executions',
        'reference_precomputed_handoff':True,
        'executor_command_policy':'budget_only','parallel_repeats':True,'gpu_devices':GPU_DEVICES,
        'runtime_image':acceptance['image'],
        'runtime_image_id':acceptance['image_id'],
        'runtime_acceptance':acceptance,
        'supersedes':'cumulative-v5-20261020; GPU affinity defect, old evidence excluded from new author history',
        'models':{'author':values['E2S_AUTHOR_MODEL'],'executor':values['E2S_EXECUTOR_MODEL']},
        'source_env_file':'experiments/gpu/.env','source_env_sha256':hashlib.sha256(env_file.read_bytes()).hexdigest(),
        'secrets_in_bundle':False,'gpu_index':0,'planned_sm_clock_mhz':hardware['sm_clock_mhz'] if hardware else 900,
        'registered':True,'monthly_budget_usd':1000,'planned_stop_new_calls_at_usd':900,
        'caveat':'two repeats describe variability; no method baseline or significance claim'}
    if hardware:
        policy['hardware_qualification']=hardware
        policy['hardware_guard_required']=True
        policy['planned_memory_clock_mhz']=hardware['memory_clock_mhz']
    if fixed_reference_dir:
        policy['fixed_references']={}
        from auc_metrics import verified_latency
        for device in GPU_DEVICES:
            score=Path(fixed_reference_dir)/f"repeat-{device['index']:02d}/evaluation/score.json"
            receipt=json.loads(score.read_text(encoding='utf-8'))
            latency=verified_latency(receipt)
            if receipt['environment']['observed_gpu_uuid']!=device['uuid']:raise ValueError('Wrong reference GPU')
            relative=f"fixed-reference/GPU{device['index']}/score.json"
            target=output/relative;target.parent.mkdir(parents=True);shutil.copyfile(score,target)
            policy['fixed_references'][device['uuid']]={'score_path':relative,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'latency_s':latency}
        policy['reference_scope']='one same-card premeasurement per GPU, shared by all stages; future paired arm must reuse receipts'
    if example_only:
        policy['comparison_to']=None
        policy['supersedes']=None
        policy['caveat']='Same exemplar, no meta Skill; 8 stages x 2 isolated 7200s searches, cumulative feedback baseline. Future method arm must use matched protocol.'
    if method_skill is not None:
        policy.update(comparison_to='cumulative-example-only-v1-20261023',matched_protocol='8x2x7200',
                      evolution_target='task-skill',meta_skill_frozen=True,supersedes=None,
                      meta_skill_source=str(selected_meta.relative_to(ROOT)),
                      caveat='Single matched method chain; baseline S3 had an explicitly archived infrastructure replacement. No significance claim.')
    policy['files']={p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'protocol-freeze.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
    with tarfile.open(output.with_suffix('.tar.gz'),'w:gz') as archive:
        for p in sorted(output.rglob('*')):
            if p.is_file():archive.add(p,arcname=p.relative_to(output).as_posix())
    return policy


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--no-example',action='store_true')
    parser.add_argument('--example-only',action='store_true')
    parser.add_argument('--hardware-receipt',type=Path)
    parser.add_argument('--acceptance-receipt',type=Path)
    parser.add_argument('--fixed-reference-dir',type=Path)
    parser.add_argument('--method-skill',type=Path)
    args=parser.parse_args()
    policy=build(args.output,no_example=args.no_example,example_only=args.example_only,hardware_receipt=args.hardware_receipt,
                 acceptance_receipt=args.acceptance_receipt,fixed_reference_dir=args.fixed_reference_dir,method_skill=args.method_skill.resolve() if args.method_skill else None)
    print(json.dumps({k:policy[k] for k in ('id','stages','executor_repeats_per_stage','test_tasks','models','secrets_in_bundle')}))
