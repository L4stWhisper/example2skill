"""Prospective objective candidates, separate from frozen v1/v2 scores."""
import math
import statistics

from auc_metrics import finite_positive


def objective_metrics(summary, endpoint_weight=0.5, clock='linear', tau_s=60):
    if isinstance(endpoint_weight, bool) or not 0 <= endpoint_weight <= 1:
        raise ValueError('endpoint_weight must be in [0,1]')
    horizon=finite_positive(summary['budget_s'])
    baseline=finite_positive(summary['baseline_s'])
    tau=finite_positive(tau_s)
    def weight(t):
        if clock == 'linear': return t/horizon
        if clock == 'log-time': return math.log1p(t/tau)/math.log1p(horizon/tau)
        if clock == 'late-quadratic': return (t/horizon)**2
        raise ValueError('Unknown time weighting')
    points=summary['curve']
    if len(points)<2 or points[0]['t_s']!=0 or points[-1]['t_s']!=horizon:
        raise ValueError('Full fixed-horizon causal curve required')
    if points[0]['latency_s']!=baseline:
        raise ValueError('Initial value must be the measured reference, not a backfilled result')
    linear_area,log_area=0.0,0.0
    previous_t,previous_l=0.0,baseline
    for left,right in zip(points,points[1:]):
        t=left['t_s'];end=right['t_s'];latency=finite_positive(left['latency_s'])
        if (isinstance(t,bool) or isinstance(end,bool) or not math.isfinite(t)
            or not math.isfinite(end) or not previous_t<=t<=end<=horizon
            or latency>previous_l):
            raise ValueError('Invalid best-so-far trajectory')
        w=weight(end)-weight(t)
        linear_area+=w*latency/baseline
        log_area+=w*math.log(latency/baseline)
        previous_t,previous_l=t,latency
    final=finite_positive(points[-1]['latency_s'])
    if final>previous_l:
        raise ValueError('Final point is not best-so-far')
    final_log=math.log(final/baseline)
    combined=(1-endpoint_weight)*log_area+endpoint_weight*final_log
    return {'time_weighting':clock,'endpoint_weight':endpoint_weight,
            'weighted_normalized_linear_auc':linear_area,
            'mean_log_latency_ratio':log_area,
            'geometric_mean_latency_ratio':math.exp(log_area),
            'final_log_latency_ratio':final_log,
            'combined_log_objective':combined,
            'combined_geometric_latency_ratio':math.exp(combined),
            'direction':'lower is better','status':'candidate_metric_not_legacy_score'}


def repeat_statistics(values):
    """Descriptive repetition statistics; never substitute best-of-N for mean."""
    samples=list(values)
    if not samples or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in samples):
        raise ValueError('Finite nonempty measurements required')
    quartiles=statistics.quantiles(samples,n=4,method='inclusive') if len(samples)>1 else [samples[0]]*3
    return {'n':len(samples),'mean':statistics.mean(samples),'median':statistics.median(samples),
            'sample_stdev':statistics.stdev(samples) if len(samples)>1 else None,
            'iqr':quartiles[2]-quartiles[0],'min':min(samples),'max':max(samples),
            'inferential_claim':'none; independent replication and design are required'}
