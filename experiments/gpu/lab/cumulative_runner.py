"""Five stages, two isolated searches each, full same-chain training history."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time


def main(root,resume_stage=None):
    import fcntl
    os.umask(0o077)
    root=root.resolve();sys.path.insert(0,str(root))
    import loop
    from auc_runner import copy_new,execute,verify_skill
    from research_author import author_request
    from research_metrics import repeat_statistics
    from training_history import collect_history
    from author_delivery import normalize_records
    policy=json.loads((root/'protocol-freeze.json').read_text())
    arm=policy.get('arm','example2skill')
    if arm not in ('example2skill','no_example','example_only'):raise RuntimeError('Unexpected experiment arm')
    if arm=='no_example' and ((root/'author-template/artifact').exists() or any('artifact/' in name for name in policy['files'])):
        raise RuntimeError('No-example arm contains an artifact')
    if arm=='example_only':
        if (root/'author-template/meta-skill').exists() or any('meta-skill/' in name for name in policy['files']):
            raise RuntimeError('Meta Skill present in baseline')
        if not (root/'author-template/artifact/submission.py').is_file():raise RuntimeError('Baseline requires same exemplar')
        if policy.get('meta_skill_visible') or not policy.get('artifact_visible'):raise RuntimeError('Wrong baseline visibility')
    if not os.environ.get('TMUX') or os.geteuid()!=0:raise RuntimeError('Coordinator must be root inside tmux-managed container; all agents drop privileges')
    stages=policy['stages'];budget=policy['executor_seconds']
    matched_method=(arm=='example2skill' and policy.get('matched_protocol')=='8x2x7200'
                    and policy.get('comparison_to')=='cumulative-example-only-v1-20261023')
    expected=(8,7200) if arm=='example_only' or matched_method else (5,3600)
    if matched_method and (not policy.get('meta_skill_visible') or not (root/'author-template/meta-skill/SKILL.md').is_file()):
        raise RuntimeError('Method arm requires frozen meta Skill')
    if (stages,budget)!=expected or policy['executor_repeats_per_stage']!=2 or policy['test_tasks'] or policy['comparison_arms']:
        raise RuntimeError('Unexpected authorized experiment scope')
    for name,digest in policy['files'].items():
        p=root/name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen input changed: '+name)
    if hashlib.sha256((root/'private/models.env').read_bytes()).hexdigest()!=policy['source_env_sha256']:
        raise RuntimeError('Model source configuration changed')
    lock=(root/'loop.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    loop.BASE=root
    def state(phase,**kw):loop.save(root/'status.json',dict(phase=phase,updated_at=time.time(),**kw))
    start_index=0
    if resume_stage is None:
        if (root/'started.json').exists():raise RuntimeError('Existing experiment cannot silently restart')
        loop.save(root/'started.json',{'started_at':time.time(),'protocol':policy['id']})
        results={'protocol':policy['id'],'stages':[],'tests':[],'comparison_arms':[]}
    else:
        prior=json.loads((root/'status.json').read_text())
        results=json.loads((root/'results.json').read_text())
        start_index=resume_stage-1
        stage=root/'training'/f'round-{start_index:02d}'
        retry=stage/'infrastructure-retry.json'
        infrastructure_retry=(retry.is_file() and json.loads(retry.read_text()).get('failure_kind') in ('STREAM_CLOSED','TRANSPORT')
                              and 'Parallel executor' in prior.get('error',''))
        if (not 1<resume_stage<=stages or prior.get('phase')!='blocked_or_failed'
            or not ('Missing author evidence:' in prior.get('error','') or infrastructure_retry)
            or len(results['stages'])!=start_index or (stage/'executions').exists()
            or (stage/'parallel').exists()):
            raise RuntimeError('Recovery is restricted to missing author records before executor launch')
        receipt=json.loads((stage/'runs/author/receipt.json').read_text())
        if receipt['status']!='completed':raise RuntimeError('Author did not finish')
        loop.save(root/'author-record-recovery.json',{'time':time.time(),'resume_stage':resume_stage,
            'prior_state':prior,'completed_stages_preserved':start_index,'executor_budgets_restarted':False,
            'new_executor_episodes_created':infrastructure_retry})
    try:
        if resume_stage is None:state('model_harness_preflight')
        smoke={}
        for role in (() if resume_stage is not None else ('author','executor')):
            work=root/'preflight'/role/'work';work.mkdir(parents=True)
            nonce='E2S_'+secrets.token_hex(12)
            prompt=f'Connectivity/tool test only. Use a tool to write proof.txt containing exactly {nonce}. Do not inspect any other files or use a GPU. Then reply DONE.'
            if role=='executor' and policy.get('executor_command_policy')=='budget_only':
                prompt=('Runtime tool test only. First call bash with command "sleep 2; printf E2S_WAIT_COMPLETED" and timeoutMs=1000. '
                    'This timeout is only foreground waiting, not a process kill. Wait for that background job to finish and read its output. '
                    f'Then use a tool to write proof.txt containing exactly {nonce}. Do not read other files or use a GPU. Reply DONE.')
            argv=['node',str(Path(loop.C['runtime'])/'zcode-3.14.4/squashfs-root/resources/glm/zcode.cjs'),'--json','--prompt',prompt] if role=='author' else ['dsh','--profile','headless','--json']
            receipt=loop.container(role,work,root/'preflight'/role/'run',argv,prompt=prompt,gpu=False,seconds=240)
            success=(work/'proof.txt').is_file() and (work/'proof.txt').read_text().strip()==nonce
            smoke[role]={'status':receipt['status'],'tool_artifact_verified':success,'wall_seconds':receipt['wall_seconds']}
            if role=='executor' and policy.get('executor_command_policy')=='budget_only':
                events=[json.loads(line) for line in (root/'preflight'/role/'run/stdout.jsonl').read_text().splitlines() if line.strip()]
                outputs=[str(e.get('result','')) for e in events if e.get('type')=='tool_result']
                budget_only=any('E2S_WAIT_COMPLETED' in value for value in outputs) and not any('timed out after' in value for value in outputs)
                smoke[role]['wait_expiry_did_not_kill_command']=budget_only
                if not budget_only:raise RuntimeError('Budget-only tool preflight failed')
            loop.save(root/'preflight/result.json',smoke)
            if not success:raise RuntimeError(role+' real tool test did not produce expected artifact')
        if resume_stage is None and policy.get('parallel_repeats'):
            state('dual_gpu_isolation_preflight')
            from parallel_repeats import verify_parallel_runtime
            verify_parallel_runtime(loop,root,policy)
        for index in range(start_index,stages):
            if policy.get('hardware_guard_required'):
                guard=json.loads((root/'hardware-health.json').read_text())
                if not guard.get('healthy') or time.time()-guard['observed_at']>20:
                    raise RuntimeError('Hardware monitor unhealthy or stale; no new stage started')
            stage=root/'training'/f'round-{index:02d}'
            author=stage/'author'
            recovering=resume_stage is not None and index==start_index
            if not recovering:
                stage.mkdir(parents=True)
                loop.save(stage/'stage.json',{'stage':index+1,'arm':arm,'task_id':'conv2d_v2'})
                copy_new(root/'author-template',author)
                if index:collect_history(root/'training',index,author/'history',arm,'conv2d_v2',2)
                (author/'TASK.md').write_text(author_request(arm,index+1,stages,budget),encoding='utf-8')
                loop.save(author/'protocol.json',dict(policy,stage=index+1,status='registered'))
                ep=json.loads((author/'episode.json').read_text())
                for p in author.rglob('*'):
                    if p.is_file() and p.name!='episode.json':ep['files'][p.relative_to(author).as_posix()]=loop.sha(p)
                loop.save(author/'episode.json',ep)
                state('training_author',stage=index+1,total_stages=stages)
                loop.container('author',author,stage/'runs/author',loop.author_argv(),gpu=False,seconds=policy['author_seconds'])
            else:
                ep=json.loads((author/'episode.json').read_text())
            loop.bench.verify_inputs(author,ep)
            normalize_records(author)
            hashes=verify_skill(loop,author)
            meta={k:v for k,v in ep['files'].items() if k.startswith('meta-skill/')}
            loop.save(stage/'skill-freeze.json',{'files':hashes,'meta_files':meta,'frozen_at':time.time()})
            previous=root/'training'/f'round-{index-1:02d}'/'author/generated/gpu-kernel-opt' if index else None
            skill=author/'generated/gpu-kernel-opt';diff=[]
            for name in sorted(set(hashes)|(set(loop.skill_hashes(previous)) if previous else set())):
                before=(previous/name).read_text().splitlines(True) if previous and (previous/name).exists() else []
                after=(skill/name).read_text().splitlines(True) if (skill/name).exists() else []
                diff.extend(difflib.unified_diff(before,after,fromfile='previous/'+name,tofile='current/'+name))
            (stage/'skill.diff').write_text(''.join(diff))
            repeated=[]
            if policy.get('parallel_repeats'):
                from parallel_repeats import execute_parallel
                repeated=execute_parallel(loop,root,policy,stage,skill,hashes,state)
            else:
                for repeat in range(2):
                    state('training_executor',stage=index+1,repeat=repeat+1,total_stages=stages,repeats_per_stage=2)
                    result=execute(loop,root,policy,'conv2d_v2',stage/'executions'/f'repeat-{repeat:02d}',skill)
                    if loop.skill_hashes(skill)!=hashes:raise RuntimeError('Skill changed between isolated repeats')
                    repeated.append(result)
                    loop.save(stage/'partial-results.json',repeated)
            summary={'stage':index+1,'n':2,'objective':repeat_statistics([r['objective']['combined_log_objective'] for r in repeated]),
                'final_best_latency_s':repeat_statistics([r['auc']['final_best_latency_s'] for r in repeated]),
                'independent_acceptance_passes':sum(r['accepted_final_latency_s'] is not None for r in repeated),
                'author_history_stages_available':index,'skill_files':hashes,'results':repeated}
            loop.save(stage/'repeat-summary.json',summary)
            results['stages'].append(summary);loop.save(root/'results.json',results)
            export_curves(root,results)
        copy_new(root/f'training/round-{stages-1:02d}/author/generated/gpu-kernel-opt',root/'final-skill/gpu-kernel-opt')
        state('completed',stages_completed=stages,isolated_executions_completed=stages*2,tests_started=False)
    except Exception as exc:
        state('blocked_or_failed',error=f'{type(exc).__name__}: {exc}')
        raise


def export_curves(root,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
    colors=plt.get_cmap('tab10')
    for index,stage in enumerate(results['stages']):
        for repeat,result in enumerate(stage['results']):
            points=result['auc']['curve']
            ax.step([p['t_s']/60 for p in points],[p['latency_s']*1000 for p in points],where='post',
                    color=colors(index),linestyle='-' if repeat==0 else '--',
                    label=f'S{index+1} run {repeat+1}')
    horizon=max(r['auc']['budget_s'] for s in results['stages'] for r in s['results'])/60
    ax.set(xlim=(0,horizon),xlabel='Agent search time (minutes)',ylabel='Best verified kernel latency (ms)',
           title='Cumulative training feedback: two isolated runs per Skill stage')
    ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=8)
    folder=root/'figures';folder.mkdir(exist_ok=True)
    for suffix in ('png','svg'):fig.savefig(folder/f'training.{suffix}',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--resume-stage',type=int)
    args=parser.parse_args();main(args.root,args.resume_stage)
