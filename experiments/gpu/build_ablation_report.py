"""Assemble the audited 10-Skill comparison and reproducible scientific plots."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/example2skill-ablation-20261023'
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from research_metrics import objective_metrics

ARMS={'with_example':'cumulative-v6-20261020','no_example':'cumulative-no-example-v1-20261021'}
LABELS={'with_example':'With initial example','no_example':'Without initial example'}
COLORS={'with_example':'#2166ac','no_example':'#d6604d'}


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=ROOT/'outputs/gpu/cumulative-v6-20261020/frozen-1017/bundle/author-template/meta-skill'
    no_frozen=ROOT/'outputs/gpu/cumulative-no-example-v1-20261021/frozen/bundle/author-template/meta-skill'
    def hashes(folder):return {p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    assert hashes(frozen)==hashes(no_frozen)
    shutil.copytree(frozen,OUT/'00_meta_skill',dirs_exist_ok=True)
    data={};rows=[];stage_rows=[];attempts=[];skills=[];change_sections=[]
    for arm,run in ARMS.items():
        source=ROOT/'outputs/gpu'/run/'downloaded'
        data[arm]=json.loads((source/'results.json').read_text())
        dest_arm='01_with_example' if arm=='with_example' else '02_no_example'
        raw=OUT/'03_metrics/raw';raw.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/'results.json',raw/(arm+'_results.json'))
        for stage in data[arm]['stages']:
            index=stage['stage'];s=source/f'training/round-{index-1:02d}'
            dest=OUT/dest_arm/f'S{index:02d}'
            shutil.copytree(s/'author/generated/gpu-kernel-opt',dest/'gpu-kernel-opt',dirs_exist_ok=True)
            freeze=json.loads((s/'skill-freeze.json').read_text())
            assert hashes(dest/'gpu-kernel-opt')==freeze['files']
            for name in ['skill.diff','skill-freeze.json','repeat-summary.json']:
                shutil.copyfile(s/name,dest/name)
            shutil.copyfile(s/'author/changes.json',dest/'changes.json')
            changes=json.loads((dest/'changes.json').read_text(encoding='utf-8'))
            change_sections.append(f'## {arm} / S{index:02d}\n\n[Skill](../{dest_arm}/S{index:02d}/gpu-kernel-opt/SKILL.md) · [完整修改记录](../{dest_arm}/S{index:02d}/changes.json)\n\n```json\n'+json.dumps(changes,ensure_ascii=False,indent=2)+'\n```\n')
            files=list((dest/'gpu-kernel-opt').rglob('*.md'))
            skills.append({'arm':arm,'stage':index,'markdown_files':len(files),'characters':sum(len(p.read_text(encoding='utf-8')) for p in files),'bytes':sum(p.stat().st_size for p in files),'skill_path':str((dest/'gpu-kernel-opt/SKILL.md').relative_to(OUT)).replace('\\','/')})
            for repeat,result in enumerate(stage['results']):
                auc=result['auc'];m=objective_metrics(auc)
                assert abs(m['combined_log_objective']-result['objective']['combined_log_objective'])<1e-9
                valid=[e for e in auc['attempts'] if e.get('status')=='passed' and e.get('within_budget')]
                row={'arm':arm,'stage':index,'gpu':repeat,'reference_ms':auc['baseline_s']*1000,
                    'budget_best_ms':auc['final_best_latency_s']*1000,'acceptance_ms':result['accepted_final_latency_s']*1000,
                    'acceptance_ratio':result['accepted_final_latency_s']/auc['final_best_latency_s'],
                    'first_improvement_min':auc['first_improvement_s']/60 if auc['first_improvement_s'] is not None else '',
                    'attempts':len(auc['attempts']),'passing_in_budget':len(valid),'linear_auc_s2':auc['auc_s2'],
                    'normalized_linear_auc':auc['normalized_auc'],'mean_log_latency_ratio':m['mean_log_latency_ratio'],
                    'final_log_latency_ratio':m['final_log_latency_ratio'],'primary_J':m['combined_log_objective'],
                    'agent_report_matches_selected_code':result.get('agent_report_describes_selected_code'),
                    'submission_sha256':result['submission_sha256']}
                rows.append(row)
                sol=OUT/'06_solutions'/arm/f'S{index:02d}'/f'GPU{repeat}'
                shutil.copytree(s/f'executions/repeat-{repeat:02d}/final',sol,dirs_exist_ok=True)
                assert hashlib.sha256((sol/'submission.py').read_bytes()).hexdigest()==row['submission_sha256']
                shutil.copyfile(s/f'executions/repeat-{repeat:02d}/result.json',sol/'result.json')
                for e in auc['attempts']:
                    attempts.append({'arm':arm,'stage':index,'gpu':repeat,'sequence':e.get('sequence'),
                        'started_min':e.get('started_s',0)/60,'completed_min':e['completed_s']/60,
                        'status':e['status'],'within_budget':e.get('within_budget'),
                        'latency_ms':e.get('latency_s',0)*1000 if e.get('latency_s') else '',
                        'submission_sha256':e.get('submission_sha256'),'error':e.get('error','')})
            selected=rows[-2:]
            stage_rows.append({'arm':arm,'stage':index,'endpoint_geomean_ms':math.exp(statistics.mean(math.log(r['budget_best_ms']) for r in selected)),
                'endpoint_mean_ms':statistics.mean(r['budget_best_ms'] for r in selected),
                'first_improvement_mean_min':statistics.mean(r['first_improvement_min'] for r in selected),
                'primary_J_mean':statistics.mean(r['primary_J'] for r in selected),
                'primary_J_min':min(r['primary_J'] for r in selected),'primary_J_max':max(r['primary_J'] for r in selected),
                'passing_attempts':sum(r['passing_in_budget'] for r in selected),'attempts':sum(r['attempts'] for r in selected)})
        shutil.copytree(source/'figures',OUT/'04_figures/original'/arm,dirs_exist_ok=True)
    write_csv(OUT/'03_metrics/episodes.csv',rows);write_csv(OUT/'03_metrics/stages.csv',stage_rows)
    write_csv(OUT/'03_metrics/attempts.csv',attempts);write_csv(OUT/'03_metrics/skill_sizes.csv',skills)
    (OUT/'05_evidence/ALL_SKILL_CHANGES.md').write_text('# 十个 Skill 的作者修改记录\n\n作者解释是待验证假设，不自动视为因果证据。\n\n'+'\n'.join(change_sections),encoding='utf-8')
    evidence=json.loads((OUT/'05_evidence/agent_context_and_thermal.json').read_text())
    contexts=[]
    for r in evidence['context']:
        projection=r.get('final_projection',{})
        contexts.append({'arm':r['arm'],'stage':r['stage'],'role':r['role'],
          'author_final_context_used':projection.get('contextUsed',''),'author_reported_context_window':projection.get('contextWindow',''),
          'author_peak_request_input_tokens':r.get('peak_request_input_tokens',''),
          'executor_peak_effective_input_tokens':r.get('peak_reported_effective_input_tokens',''),
          'explicit_context_error_matches':sum(r['explicit_context_error_matches'].values()),
          'explicit_compaction_event_tags':len(r['compaction_event_tags']),'author_length_finish_count':r.get('length_finish_count',''),
          'author_history_files':r.get('history_available',{}).get('files',''),
          'author_history_bytes':r.get('history_available',{}).get('bytes','')})
    write_csv(OUT/'03_metrics/context.csv',contexts)
    def savefig(fig,name):
        folder=OUT/'04_figures';folder.mkdir(exist_ok=True)
        for suffix in ['png','svg']:fig.savefig(folder/(name+'.'+suffix),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,4.7),layout='constrained')
    specs=[('endpoint_geomean_ms','budget_best_ms','Best latency (ms, log scale)'),('primary_J_mean','primary_J','Primary objective J (lower is better)'),('first_improvement_mean_min','first_improvement_min','First improvement (minutes)')]
    for ax,(aggregate,single,label) in zip(axes,specs):
        for arm in ARMS:
            ss=[s for s in stage_rows if s['arm']==arm]
            ax.plot([s['stage'] for s in ss],[s[aggregate] for s in ss],color=COLORS[arm],marker='o',label=LABELS[arm])
            for row in rows:
                if row['arm']==arm:ax.scatter(row['stage']+(-.055 if row['gpu']==0 else .055),row[single],color=COLORS[arm],marker='x' if row['gpu']==0 else '+',s=40,alpha=.7)
        ax.set(xticks=range(1,6),xlabel='Skill stage',ylabel=label);ax.grid(alpha=.2)
    axes[0].set_yscale('log');axes[1].legend(fontsize=8);fig.suptitle('Single-chain pilot: lines summarize two runs; crosses show individual runs (no confidence intervals)')
    savefig(fig,'stage_comparison')
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for arm in ARMS:
        for gpu,r in enumerate(data[arm]['stages'][-1]['results']):
            p=r['auc']['curve'];ax.step([x['t_s']/60 for x in p],[x['latency_s']*1000 for x in p],where='post',color=COLORS[arm],linestyle='-' if gpu==0 else '--',label=LABELS[arm]+f' / GPU{gpu}')
    ax.set(yscale='log',xlim=(0,60),xlabel='Search wall time (minutes)',ylabel='Best complete passing latency (ms)',title='S5: causal best-so-far curves; measured reference initializes the score')
    ax.grid(alpha=.2);ax.legend(fontsize=8);savefig(fig,'final_stage_causal')
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for arm in ARMS:
        for gpu,r in enumerate(data[arm]['stages'][-1]['results']):
            p=r['auc']['curve'][1:-1];xs=[0]+[x['t_s']/60 for x in p]+[60];ys=[x['latency_s']*1000 for x in p]+[p[-1]['latency_s']*1000]*2
            ax.step(xs,ys,where='post',color=COLORS[arm],linestyle='-' if gpu==0 else '--',label=LABELS[arm]+f' / GPU{gpu}')
    ax.set(yscale='log',xlim=(0,60),xlabel='Search wall time (minutes)',ylabel='Latency (ms)',title='S5 display-only backward fill: next completed best fills the preceding interval')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.text(.5,-.015,'Reference is omitted from the steps (about 2.95-3.02 s). Look-ahead display, NOT the registered AUC.',ha='center',fontsize=9)
    savefig(fig,'final_stage_display_backfilled')
    fig,axes=plt.subplots(5,2,figsize=(14,17),sharex=True,sharey=True,layout='constrained')
    for column,arm in enumerate(ARMS):
        for index,stage in enumerate(data[arm]['stages']):
            ax=axes[index,column]
            for gpu,r in enumerate(stage['results']):
                p=r['auc']['curve'];color=['#2878b5','#a85ca4'][gpu]
                ax.step([x['t_s']/60 for x in p],[x['latency_s']*1000 for x in p],where='post',color=color,label=f'GPU{gpu}')
                valid=[x for x in r['auc']['attempts'] if x.get('status')=='passed' and x.get('within_budget')]
                ax.scatter([x['completed_s']/60 for x in valid],[x['latency_s']*1000 for x in valid],color=color,s=18)
            ax.set(yscale='log',xlim=(0,60),title=LABELS[arm]+f' / S{index+1}',ylabel='Latency (ms)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Search wall time (minutes)')
    savefig(fig,'all_ten_skill_trajectories')
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for arm in ARMS:
        author=[r for r in contexts if r['arm']==arm and r['role']=='author']
        axes[0].plot([r['stage'] for r in author],[r['author_final_context_used']/1000 for r in author],marker='o',color=COLORS[arm],label=LABELS[arm])
        for gpu in range(2):
            ex=[r for r in contexts if r['arm']==arm and r['role']==f'executor{gpu}']
            axes[1].plot([r['stage'] for r in ex],[r['executor_peak_effective_input_tokens']/1000 for r in ex],marker='o',color=COLORS[arm],linestyle='-' if gpu==0 else '--',label=LABELS[arm]+f' / GPU{gpu}')
    axes[0].axhline(200,color='gray',linestyle=':',label='Author-reported 200k window')
    axes[0].set(ylabel='Author final context (k tokens)',title='Author context: no observed hard overflow')
    axes[1].set(ylabel='Peak reported input incl. cache (k tokens)',title='Executor context load; actual backend limit unverified')
    for ax in axes:ax.set(xticks=range(1,6),xlabel='Skill stage');ax.grid(alpha=.2);ax.legend(fontsize=7)
    savefig(fig,'context_usage')
    fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained')
    for arm in ARMS:
        for gpu in range(2):
            rr=[r for r in rows if r['arm']==arm and r['gpu']==gpu]
            ax.plot([r['stage'] for r in rr],[r['acceptance_ratio'] for r in rr],color=COLORS[arm],linestyle='-' if gpu==0 else '--',marker='o',label=LABELS[arm]+f' / GPU{gpu}')
    ax.axhline(1,color='gray',linestyle=':');ax.set(xticks=range(1,6),xlabel='Skill stage',ylabel='Independent acceptance / in-budget best latency',title='Performance reproducibility differs from correctness acceptance')
    ax.grid(alpha=.2);ax.legend(fontsize=8);savefig(fig,'acceptance_ratios')
    (OUT/'03_metrics/summary.json').write_text(json.dumps({'stages':stage_rows,'meta_skill_identical_across_arms':True,
       'ten_skill_freezes_verified':True,'twenty_selected_code_hashes_verified':True,
       'primary_J_recomputed_and_matches':True,'valid_search_episodes':20,
       'additional_transport_interrupted_episodes':2,'holdout_executed':False},indent=2),encoding='utf-8')
    print('Assembled 10 Skills, one identical meta Skill, 20 final solutions, metrics and 6 comparison figures.')


if __name__=='__main__':main()
