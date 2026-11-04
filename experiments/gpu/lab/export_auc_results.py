"""Render real completed trajectories, frozen Skills, and changes; never synthesize scores."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def export(root):
    root = Path(root)
    results = json.loads((root / 'results.json').read_text(encoding='utf-8'))
    policy = json.loads((root / 'protocol-freeze.json').read_text(encoding='utf-8'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    training, tests = results['training'], results['tests']
    rows = []
    def plot(items, names, normalized, title, filename, logarithmic=False):
        if not items:
            return
        fig, ax = plt.subplots(figsize=(10, 5.2), layout='constrained')
        for result, label in zip(items, names):
            auc = result['auc']
            denominator = auc['baseline_s'] if normalized else 1
            curve = auc['curve']
            line, = ax.step([p['t_s']/60 for p in curve], [p['latency_s']/denominator for p in curve],
                           where='post', label=f"{label} (nAUC={auc['normalized_auc']:.4f})")
            if not logarithmic:
                ax.fill_between([p['t_s']/60 for p in curve], [p['latency_s']/denominator for p in curve],
                                step='post', alpha=.05, color=line.get_color())
            valid = [p for p in auc['attempts'] if p.get('counted')]
            ax.scatter([p['completed_s']/60 for p in valid], [p['latency_s']/denominator for p in valid],
                       marker='x', s=18, alpha=.5, color=line.get_color())
            records = [p for p in valid if p.get('new_record')]
            ax.scatter([p['completed_s']/60 for p in records], [p['latency_s']/denominator for p in records],
                       s=20, color=line.get_color())
        ax.set(xlim=(0, 60), xlabel='Executor wall time (minutes)',
               ylabel='Best latency / reference' if normalized else 'Best kernel latency (seconds)', title=title)
        if logarithmic:
            ax.set_yscale('log')
        else:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.2, which='both')
        ax.legend(fontsize=8)
        for suffix in ('png', 'svg'):
            fig.savefig(figures / (filename + '.' + suffix), dpi=160)
        plt.close(fig)
    plot(training, [f'Skill round {i+1}' for i in range(len(training))], False,
         'Conv2D Skill evolution: one-hour best-so-far trajectories', 'training')
    plot(training, [f'Skill round {i+1}' for i in range(len(training))], False,
         'Conv2D detail (log scale; displayed area is not raw AUC)', 'training-log', logarithmic=True)
    plot(tests, [r['task_id'] for r in tests], True,
         'Frozen final Skill: seven task trajectories (lower area is better)', 'tests-normalized')
    for group, items in [('training', training), ('test', tests)]:
        for i, result in enumerate(items):
            a = result['auc']
            rows.append({'group': group, 'round': i+1 if group == 'training' else '',
                         'task': result['task_id'], 'baseline_s': a['baseline_s'], 'auc_s2': a['auc_s2'],
                         'normalized_auc': a['normalized_auc'], 'final_best_latency_s': a['final_best_latency_s'],
                         'independent_acceptance_latency_s': result['accepted_final_latency_s'],
                         'first_improvement_s': a['first_improvement_s']})
    with (root / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])) if rows else None
        if writer:
            writer.writeheader(); writer.writerows(rows)
    lines = ['# Example2Skill 一小时 AUC 实验', '',
             f"协议：固定 M、作者使用 M 迭代 S；预注册 {policy['rounds']} 轮 Conv2D，选择最后一轮。", '',
             '纵轴为 kernel 执行秒数，横轴为 Agent 搜索墙钟时间。右连续 best-so-far 曲线的面积越小越好。',
             'AUC 单位秒²；nAUC = AUC/(3600×reference延迟)。提前结束仍积分到 3600 秒。', '',
             '图中圆点为新纪录，叉号为完整通过的尝试；失败和截止后反馈保存在各轮 events.json，不更新曲线。', '',
             '此为本地公开快照评测，非平台在线成绩；这些测试任务曾被历史流程使用，不能称首次盲测。', '',
             '## 各轮与各题结果', '', '| 阶段 | 轮次/任务 | 原始 AUC（秒²） | nAUC | 预算内最佳延迟（秒） |',
             '|---|---|---:|---:|---:|']
    for row in rows:
        label = str(row['round']) if row['group']=='training' else row['task']
        lines.append(f"| {row['group']} | {label} | {row['auc_s2']:.6g} | {row['normalized_auc']:.6f} | {row['final_best_latency_s']:.9g} |")
    if training:
        lines += ['', '![训练轮次的阶梯曲线](figures/training.png)']
    if tests:
        lines += ['', '![最终 Skill 的七题曲线](figures/tests-normalized.png)', '',
                  f"七题 nAUC 算术平均：{statistics.mean(r['auc']['normalized_auc'] for r in tests):.6f}（描述性汇总，不是因果效应）。"]
    lines += ['', '## Example2Skill 元 Skill 全文', '', '快照及 references 位于 author-input/meta-skill/。', '', '```markdown',
              (root / 'author-input/meta-skill/SKILL.md').read_text(encoding='utf-8'), '```', '', '## 每轮具体变化']
    for i in range(len(training)):
        folder = root / 'training' / f'round-{i:02d}'
        lines += ['', f'### 第 {i+1} 轮', '',
                  f'[完整 Skill](training/round-{i:02d}/author/generated/gpu-kernel-opt/SKILL.md) · '
                  f'[逐文件 diff](training/round-{i:02d}/skill.diff) · '
                  f'[证据卡](training/round-{i:02d}/author/evidence.json)', '',
                  '```json', (folder / 'author/changes.json').read_text(encoding='utf-8'), '```']
    final = root / 'frozen-skill/gpu-kernel-opt/SKILL.md'
    if final.exists():
        lines += ['', '## 最终 GPU 优化 Skill 主文件', '',
                  '完整目录：frozen-skill/gpu-kernel-opt/；冻结哈希：frozen-skill/freeze.json。', '',
                  '```markdown', final.read_text(encoding='utf-8'), '```']
    (root / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    export(parser.parse_args().root)
