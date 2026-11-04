"""Sensitivity analysis on actual v2 causal trajectories, no new experiment."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from research_metrics import objective_metrics


def main():
    source=ROOT/'outputs/gpu/auc-evolution-v2/training-measured-snapshot.json'
    data=json.loads(source.read_text(encoding='utf-8'))
    output=ROOT/'outputs/gpu/research-v3';output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,r in enumerate(data['training']):
        curve=[{'t_s':0,'latency_s':r['baseline_s']},*r['improvement_curve'],
               {'t_s':r['budget_s'],'latency_s':r['improvement_curve'][-1]['latency_s']}]
        summary={'budget_s':r['budget_s'],'baseline_s':r['baseline_s'],'curve':curve}
        rows.append({'stage':i+1,'legacy_nauc':r['original_normalized_auc'],
                     **objective_metrics(summary),
                     'log_search_time_linear_nauc':objective_metrics(summary,clock='log-time')['weighted_normalized_linear_auc'],
                     'late_quadratic_mean_log_ratio':objective_metrics(summary,clock='late-quadratic')['mean_log_latency_ratio']})
    (output/'objective-sensitivity.json').write_text(json.dumps({'provenance':data['provenance'],
        'status':'post_hoc_diagnostic_not_new_results','rows':rows},indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
    labels=['S1','S2','S3'];colors=['#2563eb','#059669','#dc2626']
    for ax,key,title in zip(axes,['legacy_nauc','geometric_mean_latency_ratio','combined_geometric_latency_ratio'],
                           ['Original linear nAUC','Geometric mean latency / reference','Equal-weight log AUC + endpoint']):
        values=[r[key] for r in rows]
        ax.bar(labels,values,color=colors,width=.6)
        for j,value in enumerate(values):ax.text(j,value,f'{value:.5f}',ha='center',va='bottom',fontsize=9)
        ax.set(title=title,ylabel='Lower is better',ylim=(0,max(values)*1.2))
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Metric sensitivity on v2 measured trajectories (post-hoc analysis only)')
    for ext in ('png','svg'):fig.savefig(output/f'objective-sensitivity.{ext}',dpi=170)
    plt.close(fig)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
