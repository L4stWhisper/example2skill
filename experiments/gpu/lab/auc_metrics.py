"""Exact best-so-far step integral; all durations and latencies are seconds."""
import math


def finite_positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('Expected a finite positive number')
    return float(value)


def verified_latency(report):
    if report.get('status') != 'passed' or report.get('requested_repeats') != 1:
        raise ValueError('One complete passing evaluation required')
    runs = report.get('runs', [])
    if len(runs) != 1 or runs[0].get('mode') != 'leaderboard':
        raise ValueError('Missing leaderboard result')
    stages = runs[0].get('stages', [])
    if [s.get('mode') for s in stages] != ['test', 'benchmark', 'leaderboard']:
        raise ValueError('Partial evaluation')
    if any(s.get('rc') != 0 or s.get('check') != 'pass' or s.get('timed_out') for s in stages):
        raise ValueError('Correctness or stage failure')
    kv = stages[-1].get('kv', {})
    if str(kv.get('benchmark-count')) != '1':
        raise ValueError('Expected one ranked row')
    latency = finite_positive(float(kv['benchmark.0.mean'])) / 1e9
    if not math.isclose(latency * 1e6, finite_positive(report.get('median_us')), rel_tol=1e-9):
        raise ValueError('Summary differs from raw score')
    return latency


def summarize(baseline_s, events, budget_s=3600):
    baseline = finite_positive(baseline_s)
    budget = finite_positive(budget_s)
    points = [{'t_s': 0.0, 'latency_s': baseline, 'source': 'reference_baseline'}]
    best, previous, area = baseline, 0.0, 0.0
    attempts = []
    for event in sorted(events, key=lambda e: (e['completed_s'], e.get('sequence', 0))):
        t = event['completed_s']
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError('Invalid completion time')
        item = dict(event, counted=False, new_record=False)
        if t <= budget and event.get('status') == 'passed':
            latency = finite_positive(event['latency_s'])
            item['counted'] = True
            if latency < best:
                area += best * (t - previous)
                best, previous = latency, float(t)
                item['new_record'] = True
                points.append({'t_s': float(t), 'latency_s': best,
                               'submission_sha256': event.get('submission_sha256'),
                               'attempt_id': event.get('attempt_id')})
        attempts.append(item)
    area += best * (budget - previous)
    points.append({'t_s': budget, 'latency_s': best, 'source': 'end_of_fixed_horizon'})
    return {'budget_s': budget, 'baseline_s': baseline, 'auc_s2': area,
            'mean_best_latency_s': area / budget, 'normalized_auc': area / (budget * baseline),
            'final_best_latency_s': best, 'first_improvement_s': points[1]['t_s'] if len(points) > 2 else None,
            'curve': points, 'attempts': attempts}
