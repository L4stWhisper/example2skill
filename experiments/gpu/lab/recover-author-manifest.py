"""One-time repair of coordinator-authored TASK hash; rejects agent changes."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import time

base = Path('/root/autodl-tmp/example2skill/direct-v1')
bundle = base / 'bundle'
author = base / 'rounds/round-00/author'
tree = ast.parse((bundle / 'loop.py').read_text())
tasks = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
         and isinstance(n.value, str) and n.value.startswith('You are the GPU task-Skill AUTHOR')]
assert len(tasks) == 1
assert (author / 'TASK.md').read_bytes() == tasks[0].encode(), 'Author TASK differs from coordinator literal'
episode = json.loads((author / 'episode.json').read_text())
original = json.loads((bundle / 'author-input/episode.json').read_text())
assert episode['files'] == original['files'], 'Manifest was changed unexpectedly'
for name, digest in episode['files'].items():
    if name != 'TASK.md':
        p = author / name
        assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest() == digest, name
receipt = json.loads((base / 'runs/round-00-author/receipt.json').read_text())
assert receipt['status'] == 'completed'
backup = base / 'recovery-author-manifest'
backup.mkdir(mode=0o700)
shutil.copy2(author / 'episode.json', backup / 'episode.before.json')
shutil.copy2(base / 'status.json', backup / 'status.before.json')
episode['files']['TASK.md'] = hashlib.sha256((author / 'TASK.md').read_bytes()).hexdigest()
(author / 'episode.json').write_text(json.dumps(episode, indent=2) + '\n')
(backup / 'repair.json').write_text(json.dumps({'time': time.time(), 'reason': 'Coordinator replaced TASK without refreshing its manifest hash', 'task_matches_coordinator_literal': True, 'other_inputs_verified': True, 'author_receipt': receipt, 'skill_modified': False}, indent=2) + '\n')
print('Verified coordinator TASK and all other inputs; repaired only manifest TASK hash.')
