"""Write a non-executing five-stage controlled experiment plan."""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[3]


def build_plan(stages=5,repeats=5,diagnostic_repeats=5,chains=1):
    if stages!=5 or min(repeats,diagnostic_repeats,chains)<1:
        raise ValueError('Five stages and positive independent repetition counts required')
    rng=random.Random(20261019);jobs=[]
    for block in range(diagnostic_repeats):
        order=['S2','S3'];rng.shuffle(order)
        for skill in order:
            stage='round-02' if skill=='S2' else 'round-03'
            folder=ROOT/'outputs/gpu/auc-evolution-v2/skill-review'/stage/'gpu-kernel-opt'
            jobs.append({'id':f'diagnose-block-{block:02d}-{skill}','phase':'diagnose',
                'task_id':'conv2d_v2','skill':skill,'matched_block_id':block,
                'skill_files':{p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(folder.rglob('*')) if p.is_file()},
                'executor_seconds':3600,'fresh_context':True,'initial_code':'public_starter'})
    dependencies={}
    for chain in range(chains):
        for stage in range(stages):
            for arm in ('example2skill','example_only'):
                prefix=f'chain-{chain:02d}-{arm}-stage-{stage+1:02d}'
                author_id=prefix+'-author'
                jobs.append({'id':author_id,'phase':'author','arm':arm,'chain':chain,
                    'stage':stage+1,'meta_skill_visible':arm=='example2skill',
                    'artifact_visible':True,'depends_on':list(dependencies.get((chain,arm),[])),
                    'feedback':'all_completed_previous_stages_same_arm_and_chain_only'})
                next_deps=[]
                for rep in range(repeats):
                    job_id=prefix+f'-execute-{rep:02d}';next_deps.append(job_id)
                    jobs.append({'id':job_id,'phase':'train','arm':arm,'chain':chain,'stage':stage+1,
                        'repeat':rep,'task_id':'conv2d_v2','depends_on':[author_id],
                        'executor_seconds':3600,'fresh_context':True,'artifact_visible':False,
                        'meta_skill_visible':False,'previous_kernel_visible':False})
                dependencies[(chain,arm)]=next_deps
    return {'id':'research-v3-draft','status':'prepared_not_running','execution_enabled':False,
        'stages':stages,'executor_repeats_per_stage':repeats,'author_chains_per_arm':chains,
        'diagnostic_repeats_per_frozen_skill':diagnostic_repeats,
        'primary_metric_candidate':{'name':'combined_log_objective','endpoint_weight':0.5,
                                    'time_weighting':'linear','registered':False},
        'baseline':'same example, models, budget, infrastructure and cumulative own-arm feedback; no M',
        'holdout':{'preferred':'KernelBench-Verified','manifest_frozen':False,
                   'proposed_stratified_task_count':30,'training_feedback_allowed':False,
                   'sol_execbench_official_b200_score_valid_on_a100':False},
        'hardware':{'ssh':'laba100','gpu_index':0,'planned_sm_clock_mhz':900,
                    'outputs_root':'/data/sunjh/example2skill/research-v3',
                    'require_gpustat_before_gpu_work':True,'long_jobs':'tmux'},
        'monthly_budget_usd':1000,'stop_new_calls_at_usd':900,
        'preconditions':['API billing and model prices verified','author and executor runtimes validated',
                        'stable VPN and relay','original S2/S3 code/report evidence archived if available',
                        'objective and task split registered before running'],
        'estimated_executor_gpu_hours_before_holdout':2*diagnostic_repeats+2*chains*stages*repeats,
        'author_chain_inference':'one chain is a pilot, not a replicated method-effect estimate',
        'jobs':jobs}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--chains',type=int,default=1)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    plan=build_plan(chains=args.chains)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({'status':plan['status'],'jobs':len(plan['jobs']),
                      'executor_gpu_hours_before_holdout':plan['estimated_executor_gpu_hours_before_holdout']}))
