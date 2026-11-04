"""Plot measured best-so-far trajectories after the first improvement."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(source, output):
    data = json.loads(source.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout='constrained')
    areas = []
    for index, (ax, result) in enumerate(zip(axes, data['training'])):
        curve = result['improvement_curve']
        horizon = result['budget_s']
        # The unobserved pre-improvement interval is omitted, never set to zero.
        points = [*curve, {'t_s': horizon, 'latency_s': curve[-1]['latency_s']}]
        x = [p['t_s']/60 for p in points]
        y = [p['latency_s']*1000 for p in points]
        area = sum(a['latency_s']*(b['t_s']-a['t_s']) for a,b in zip(points,points[1:]))
        areas.append({'round':index+1,'first_improvement_s':curve[0]['t_s'],
                      'observed_duration_s':horizon-curve[0]['t_s'],
                      'post_improvement_area_s2':area,
                      'conditional_mean_latency_ms':1000*area/(horizon-curve[0]['t_s'])})
        color = ['#2563eb','#059669','#dc2626'][index]
        ax.axvspan(0,x[0],color='#eeeeee',zorder=0)
        ax.text(x[0]/2, .55, 'Reference interval omitted',transform=ax.get_xaxis_transform(),
                ha='center',va='center',fontsize=8,rotation=90,color='#666666')
        ax.step(x,y,where='post',color=color,linewidth=2)
        ax.fill_between(x,y,step='post',alpha=.12,color=color)
        ax.scatter(x[:-1],y[:-1],s=20,color=color,zorder=3)
        ax.set(xlim=(0,60),ylim=(0,max(y)*1.15),xlabel='Agent optimization time (minutes)',
               ylabel='Best passing kernel latency (ms)',
               title=f"Round {index+1}\nPost-improvement area = {area:.3f} s²")
        ax.grid(alpha=.2)
    fig.suptitle('Conv2D: reference interval removed; best-so-far step curves\n'
                 'Separate linear y-scales; shaded area excludes the initial reference interval',fontsize=12)
    for ext in ('png','svg','pdf'):
        fig.savefig(output/f'training-without-reference.{ext}',dpi=180)
    plt.close(fig)
    (output/'training-without-reference-metrics.json').write_text(json.dumps(areas,indent=2),encoding='utf-8')
    lines=['# 去除 reference 初始区段的训练曲线','',
           '数据来自关机前成功读取的实时评分记录快照；服务器关机后未重新读取完整结果文件。',
           '横轴仍为原始 0–60 分钟；首次有效优化之前留白，不记为零，不平移时间。',
           '每轮使用独立的线性纵轴，单位 ms。阴影仅覆盖首次改进到 60 分钟。',
           '该面积是去除 reference 区段后的面积，不替代原协议的整小时 AUC；各轮积分时长不同。','',
           '| 轮次 | 首次改进（分钟） | 去除初始区段后面积（秒²） | 预算内最佳（ms） | 原整小时 nAUC |',
           '|---|---:|---:|---:|---:|']
    for i,(row,result) in enumerate(zip(areas,data['training'])):
        lines.append(f"| {i+1} | {row['first_improvement_s']/60:.2f} | {row['post_improvement_area_s2']:.3f} | {result['improvement_curve'][-1]['latency_s']*1000:.3f} | {result['original_normalized_auc']:.5f} |")
    lines += ['','![去除 reference 初始区段的阶梯图](training-without-reference.png)','']
    (output/'training-without-reference.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(areas,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    plot(args.source,args.output)
