"""Read-only timing audit of the locally archived completed ablation runs."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'reports/example2skill-ablation-20261023'
OUT = ROOT / 'reports/evaluation-time-audit-20261023'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    OUT.mkdir(exist_ok=True)
    rows, attempts = [], []
    context = load(SOURCE / '05_evidence/agent_context_and_thermal.json')['context']
    for arm in ('with_example', 'no_example'):
        for stage in range(1, 6):
            author = next(x for x in context if x['arm'] == arm and x['stage'] == stage and x['role'] == 'author')
            for gpu in range(2):
                root = SOURCE / f'05_evidence/runtime_records/{arm}/S{stage:02d}/repeat-{gpu:02d}'
                row = dict(arm=arm, stage=stage, gpu=gpu,
                           author_s=author['receipt']['wall_seconds'], search_s=3600,
                           official_occupied_s=0, official_count=0,
                           test_s=0, benchmark_s=0, leaderboard_s=0,
                           reference_s=load(root / 'reference-eval/score.json').get('wall_seconds', 0),
                           acceptance_s=load(root / 'final-acceptance/score.json').get('wall_seconds', 0))
                for event_path in sorted(root.glob('auc/attempts/*/event.json')):
                    event = load(event_path)
                    start, end = event['started_s'], event['completed_s']
                    occupied = max(0, min(3600, end) - max(0, start))
                    row['official_occupied_s'] += occupied
                    row['official_count'] += 1
                    score_path = event_path.with_name('score.json')
                    score = load(score_path) if score_path.exists() else {}
                    item = dict(arm=arm, stage=stage, gpu=gpu, sequence=event['sequence'],
                                status=event['status'], start_s=start, end_s=end,
                                occupied_in_budget_s=occupied, elapsed_s=end-start,
                                score_wall_s=score.get('wall_seconds'),
                                test_s=0, benchmark_s=0, leaderboard_s=0,
                                leaderboard_samples=None)
                    for run in score.get('runs', []):
                        for part in run.get('stages', []):
                            key = part['mode'] + '_s'
                            if key in row:
                                row[key] += part.get('wall_s', 0)
                                item[key] += part.get('wall_s', 0)
                            if part['mode'] == 'leaderboard':
                                item['leaderboard_samples'] = part.get('kv', {}).get('benchmark.0.runs')
                    attempts.append(item)
                row['official_fraction'] = row['official_occupied_s'] / 3600
                rows.append(row)
    for name, records in [('episodes', rows), ('attempts', attempts)]:
        with (OUT / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summaries = []
    for arm in ('with_example', 'no_example'):
        for stage in range(1, 6):
            group = [r for r in rows if r['arm'] == arm and r['stage'] == stage]
            summary = dict(arm=arm, stage=stage)
            for key in rows[0]:
                if key not in ('arm', 'stage', 'gpu'):
                    summary[key] = mean(r[key] for r in group)
            summaries.append(summary)
    data = dict(stages=summaries,
                total_episodes=len(rows), total_official_attempts=len(attempts),
                official_search_fraction=sum(r['official_occupied_s'] for r in rows)/(3600*len(rows)),
                attempt_elapsed_median_s=median(a['elapsed_s'] for a in attempts),
                attempt_elapsed_mean_s=mean(a['elapsed_s'] for a in attempts),
                successful_attempt_elapsed_median_s=median(a['elapsed_s'] for a in attempts if a['status']=='passed'),
                stage_wall_s={key:sum(a[key] for a in attempts) for key in ('test_s','benchmark_s','leaderboard_s')},
                reference_total_s=sum(r['reference_s'] for r in rows),
                acceptance_total_s=sum(r['acceptance_s'] for r in rows),
                notes=['Official occupancy is the scorer request start-to-finish interval clipped to the 3600s search window.',
                       'Stage wall sums may extend past the deadline and exclude wrapper/compile overhead.',
                       'Non-official time includes model requests, coding, private tests, profiling and waiting; it is not idle time.',
                       'Two replicas run in parallel; sums across GPUs are worker-time, not experiment wall-clock.'])
    (OUT / 'timing-summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
