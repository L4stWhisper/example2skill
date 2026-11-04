"""Display first-result backfill without changing measured online objectives."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(source, output):
    data = json.loads(source.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    colors = plt.get_cmap('tab10').colors
    records = []
    for repeat, ax in enumerate(axes):
        for stage in data['stages']:
            result = stage['results'][repeat]
            auc = result['auc']
            points = [p for p in auc['curve'] if p.get('attempt_id')
                      and 0 <= p['t_s'] <= auc['budget_s']]
            row = {'stage': stage['stage'], 'repeat': repeat + 1,
                   'reference_s': auc['baseline_s'],
                   'original_objective': result['objective']['combined_log_objective'],
                   'has_search_result': bool(points)}
            if not points:
                ax.plot([], [], color=colors[stage['stage'] - 1],
                        label=f"S{stage['stage']}: no validated search result")
                records.append(row)
                continue
            # Only the initial interval is retrospective. Later changes retain
            # their actual completion timestamps and best-so-far semantics.
            xs = [0] + [p['t_s'] / 60 for p in points] + [auc['budget_s'] / 60]
            ys = [points[0]['latency_s']] + [p['latency_s'] for p in points] + [points[-1]['latency_s']]
            color = colors[stage['stage'] - 1]
            ax.step(xs, [v * 1000 for v in ys], where='post', color=color,
                    linewidth=1.8, label=f"S{stage['stage']}: {ys[-1]*1000:.2f} ms")
            ax.scatter([p['t_s']/60 for p in points],
                       [p['latency_s']*1000 for p in points], color=color, s=17, zorder=4)
            row.update(first_result_at_s=points[0]['t_s'],
                       first_result_latency_s=points[0]['latency_s'],
                       final_latency_s=ys[-1],
                       display_area_s2=sum(ys[i]*(xs[i+1]-xs[i])*60 for i in range(len(xs)-1)))
            records.append(row)
        ax.set(title=f'Independent repeat {repeat+1}', ylabel='Kernel latency (ms)',
               yscale='log', xlim=(0, 120))
        ax.grid(alpha=.2, which='both')
        ax.legend(ncol=2, fontsize=8, loc='upper right')
    axes[-1].set_xlabel('Agent search time (minutes; actual elapsed time)')
    fig.suptitle('Conv2D baseline: eight Skill stages\nFirst validated result fills the initial interval', fontsize=14)
    fig.tight_layout(rect=(0, .115, 1, .95))
    refs = [r['reference_s'] for r in records[:2]]
    # Reference is constant per physical GPU across stages.
    refs = [data['stages'][0]['results'][i]['auc']['baseline_s'] for i in range(2)]
    fig.text(.08, .075, f'Reference (notes only): GPU 0 = {refs[0]*1000:.3f} ms; GPU 1 = {refs[1]*1000:.3f} ms.', fontsize=9)
    fig.text(.08, .052, 'Dots mark actual completed records. Only [0, first result) is backfilled; later records use actual times.', fontsize=9)
    fig.text(.08, .029, 'Log y-axis. Display area is retrospective, not protocol J/AUC. S3 is the disclosed replacement run.', fontsize=9)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'eight-stage-first-search.{ext}', dpi=180)
    plt.close(fig)
    (output / 'display-metrics.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps({'stages': len(data['stages']), 'runs': len(records),
                      'runs_without_search_result': sum(not r['has_search_result'] for r in records)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
