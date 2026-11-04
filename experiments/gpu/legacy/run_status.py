"""Read progress metadata without printing prompts, source code, or credentials."""
import json
from pathlib import Path
from native_config import BASE


def model_ids(value, result):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('model', 'modelId', 'providerId') and isinstance(item, str) and len(item) < 100:
                result.add((key, item))
            elif isinstance(item, (dict, list)):
                model_ids(item, result)
    elif isinstance(value, list):
        for item in value:
            model_ids(item, result)


for role in ('author', 'executor'):
    run = BASE / 'agent-runs' / ('round0-' + role)
    if not run.exists():
        continue
    report = {'role': role, 'status': 'running_or_unfinished'}
    receipt = run / 'receipt.json'
    if receipt.exists():
        report.update(json.loads(receipt.read_text()))
    if role == 'author':
        report['recoveries'] = []
        for recovery in sorted((BASE / 'agent-runs').glob('round0-author-resume-*')):
            recovery_receipt = recovery / 'receipt.json'
            report['recoveries'].append(json.loads(recovery_receipt.read_text()) if recovery_receipt.exists()
                                        else {'run': recovery.name, 'status': 'running_or_unfinished'})
    ids = set()
    for path in (run / 'state/.zcode/cli/rollout').glob('model-io-*.jsonl'):
        lines = path.read_text().splitlines()
        report['model_io_records'] = len(lines)
        report['last_model_io_mtime'] = path.stat().st_mtime
        records = []
        for line in lines:
            try:
                row = json.loads(line)
                model_ids(row, ids)
                records.append({k: row[k] for k in ('type', 'event', 'phase', 'timestamp', 'kind', 'status')
                                if k in row and isinstance(row[k], (str, int, float, bool))})
                report['last_record_keys'] = list(row)
            except json.JSONDecodeError:
                pass
        report['recent_events'] = records[-6:]
    report['observed_model_ids'] = sorted(ids)
    print(json.dumps(report))
evaluation = BASE / 'coordinator/round0-exemplar-evaluation/results/exemplar.json'
if evaluation.exists():
    result = json.loads(evaluation.read_text())
    print(json.dumps({'exemplar': {key: result.get(key) for key in
                                  ('status', 'median_us', 'samples_us', 'error', 'wall_seconds')}}))
