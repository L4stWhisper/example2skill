"""Recover this round's stalled author, retaining its session and total time cap."""
import json
import math
import os
from pathlib import Path
import pwd
import subprocess
import time

from baseline import bench, pack, write
from native_config import BASE, ZCODE_BUILTIN

original = BASE / 'agent-runs/round0-author'
previous = json.loads((original / 'receipt.json').read_text())
recoveries = sorted((BASE / 'agent-runs').glob('round0-author-resume-*'))
elapsed = previous['wall_seconds']
for recovery in recoveries:
    elapsed += json.loads((recovery / 'receipt.json').read_text())['wall_seconds']
budget = max(0, previous['budget_seconds'] - math.ceil(elapsed))
if budget <= 0:
    raise RuntimeError('Original author budget exhausted')
output = BASE / f'agent-runs/round0-author-resume-{len(recoveries) + 1}'
output.mkdir(mode=0o700)
home = original / 'state'
uid = home.stat().st_uid
identity = pwd.getpwuid(uid)
personal = home / '.zcode/v2/provider_config.json'
settings = json.loads(personal.read_text())
settings['config']['providerConfigRules']['providerRules'][0]['config']['api']['type'] = 'openai-chat-completions'
settings['config']['modelConfigRules']['providerModelRules'][0]['config']['optionSpecs'] = {'maxOutputTokens': {'max': 32768}}
settings['config']['defaultModelSelection']['options'] = {'reasoningLevel': 'low'}
personal.write_text(json.dumps(settings, indent=2))
episode = BASE / 'episodes/round0-author'
ep = json.loads((episode / 'episode.json').read_text())
bench.verify_inputs(episode, ep)
logs = list((home / '.zcode/cli/rollout').glob('model-io-*.jsonl'))
if len(logs) != 1:
    raise RuntimeError('Ambiguous author session; refuse automatic recovery')
session = logs[0].stem.removeprefix('model-io-')
config = json.loads((BASE / 'coordinator/experiments/gpu/runtime.json').read_text())
argv = list(config['author']['unix_argv'])
argv[argv.index('--prompt') + 1] = (
    'Continue the original TASK.md and finish its requested deliverables. The previous process '
    'was interrupted after a stalled model request. Keep all frozen inputs unchanged; '
    'do not perform GPU replay or edit the meta skill.')
argv += ['--resume', session]
env = {'HOME': str(home), 'USER': identity.pw_name, 'LOGNAME': identity.pw_name,
       'PATH': config['runtime_path'], 'LANG': 'C.UTF-8', 'CUDA_VISIBLE_DEVICES': '',
       'PYTHONPATH': str(BASE / 'runtime/python'), 'XDG_CACHE_HOME': str(home / 'cache'),
       'ZCODE_DATA_BASE_DIR': str(home),
       'ZCODE_BUILTIN_PROVIDER_CONFIG_FILE': str(ZCODE_BUILTIN),
       'ZCODE_PERSONAL_PROVIDER_CONFIG_FILE': str(home / '.zcode/v2/provider_config.json')}
argv = ['setpriv', f'--reuid={uid}', f'--regid={identity.pw_gid}', '--clear-groups',
        '--no-new-privs', '--bounding-set=-all', '--inh-caps=-all', '--ambient-caps=-all', *argv]
receipt = {'role': 'author', 'status': 'failed', 'session_id': session,
           'recovery_reason': '8192 cap exhausted entirely by reasoning twice; use native low reasoning and 32768 cap',
           'api_protocol': 'openai-chat', 'max_output_tokens': 32768, 'reasoning_level': 'low',
           'parent_receipt': str(original / 'receipt.json'), 'remaining_budget_seconds': budget,
           'episode_sha256': pack.digest(episode / 'episode.json')}
start = time.monotonic()
try:
    with (output / 'stdout.jsonl').open('wb') as out, (output / 'stderr.log').open('wb') as err:
        run = subprocess.run(argv, cwd=episode, env=env, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=err, timeout=budget)
    receipt['rc'] = run.returncode
    bench.verify_inputs(episode, ep)
    required = ['generated/gpu-kernel-opt/SKILL.md', 'executor-task.md',
                'inferred-task.md', 'evidence.json', 'generation.json']
    receipt['outputs'] = {p: pack.digest(pack.confined_file(episode, p)) for p in required}
    if run.returncode == 0:
        receipt['status'] = 'harness_completed_pending_review'
except subprocess.TimeoutExpired:
    receipt['status'] = 'timeout'
except Exception as exc:
    receipt['error'] = f'{type(exc).__name__}: {exc}'
finally:
    subprocess.run(['pkill', '-KILL', '-u', str(uid)], check=False)
    receipt['wall_seconds'] = time.monotonic() - start
    receipt['total_author_wall_seconds'] = elapsed + receipt['wall_seconds']
    write(output / 'receipt.json', receipt)
