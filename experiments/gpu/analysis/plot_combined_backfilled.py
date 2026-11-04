"""Retrospective completion-interval display; does not change online AUC."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path(__file__).resolve().parents[3]/'outputs/gpu/auc-evolution-v2'
    data=json.loads((root/'training-measured-snapshot.json').read_text(encoding='utf-8'))
    fig,ax=plt.subplots(figsize=(11.5,6.2))
    fig.subplots_adjust(bottom=.25,top=.88,right=.97,left=.10)
    colors=['#2563eb','#059669','#dc2626']
    metrics=[]
    inset=ax.inset_axes([.43,.14,.54,.25])
    for index,result in enumerate(data['training']):
        curve=result['improvement_curve']
        # Interval preceding each record is filled with that record's latency.
        x=[0,*[p['t_s']/60 for p in curve],result['budget_s']/60]
        values=[curve[0]['latency_s'],*[p['latency_s'] for p in curve[1:]],
                curve[-1]['latency_s'],curve[-1]['latency_s']]
        assert len(x)==len(values)
        area=sum(values[k]*(x[k+1]-x[k])*60 for k in range(len(x)-1))
        metrics.append({'round':index+1,'retrospective_area_s2':area,
                        'original_online_auc_s2':result['original_auc_s2'],
                        'definition':'Interval [previous record completion, next record completion) uses next record latency; final record continues to deadline.'})
        y=[v*1000 for v in values]
        label=f"Stage {index+1} (displayed area: {area:.3f} s²)"
        ax.step(x,y,where='post',color=colors[index],linewidth=2.2,label=label)
        ax.fill_between(x,y,step='post',color=colors[index],alpha=.06)
        # Circles mark actual record completions, not the backfilled left edges.
        ax.scatter([p['t_s']/60 for p in curve],[p['latency_s']*1000 for p in curve],
                   s=22,color=colors[index],zorder=4)
        inset.step(x,y,where='post',color=colors[index],linewidth=1.8)
    ax.set(xlim=(0,60),ylim=(0,265),xlabel='Agent optimization time (minutes)',
           ylabel='Best kernel latency (ms)',
           title='Conv2D: three Skill stages in one chart\nCompletion-result backfill; reference shown only in notes')
    ax.grid(alpha=.2)
    ax.legend(loc='upper right',fontsize=9,framealpha=.95)
    inset.set(xlim=(0,60),ylim=(0,20),title='Detail: 0–20 ms (same curves)',
              xlabel='Minutes',ylabel='Latency (ms)')
    inset.grid(alpha=.2)
    inset.tick_params(labelsize=8)
    inset.title.set_fontsize(9)
    inset.xaxis.label.set_fontsize(8)
    inset.yaxis.label.set_fontsize(8)
    reference='; '.join(f"Stage {i+1}: {r['baseline_s']*1000:.3f} ms" for i,r in enumerate(data['training']))
    fig.text(.10,.13,'Reference measurements (excluded from plotted intervals): '+reference,fontsize=9)
    fig.text(.10,.087,'Each interval uses the best result completed at its RIGHT boundary; the final result extends to 60 min.',fontsize=9)
    fig.text(.10,.047,'Dots = actual record completion. Areas are retrospective display metrics, not the original online AUC.',fontsize=9)
    output=root/'figures'
    for suffix in ('png','svg','pdf'):
        fig.savefig(output/f'training-combined-backfilled.{suffix}',dpi=180)
    plt.close(fig)
    (output/'training-combined-backfilled-metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    main()
