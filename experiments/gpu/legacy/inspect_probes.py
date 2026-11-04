"""Summarize probe state and redact configured credentials from short diagnostics."""
from pathlib import Path
from model_config import read_env
from native_config import BASE

values = read_env(Path(__file__).with_name('.env'))
secrets = [v for k, v in values.items() if 'KEY' in k and v]
for role in ('author', 'executor'):
    roots = sorted((BASE / 'harness-probes').glob(role + '-*'), key=lambda p: p.stat().st_mtime)
    if not roots:
        continue
    root = roots[-1]
    print(role, root.name)
    for name in ('receipt.json', 'stderr.log', 'stdout.jsonl'):
        p = root / name
        if p.is_file():
            text = p.read_text(encoding='utf-8', errors='replace')
            for secret in secrets:
                text = text.replace(secret, '<redacted>')
            print(name, text[-3500:])
