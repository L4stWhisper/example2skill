"""Normalize author record paths without editing the generated task Skill."""
import hashlib
import json
from pathlib import Path


def normalize_records(author):
    author=Path(author);moves=[]
    for name in ('inferred-task.md','executor-task.md','evidence.json','generation.json','changes.json'):
        source=author/'generated'/name;target=author/name
        if not source.exists():continue
        if source.is_symlink() or not source.is_file() or source.stat().st_size>1_000_000:
            raise ValueError('Unsafe author record: '+name)
        data=source.read_bytes()
        if name.endswith('.json'):json.loads(data)
        if target.exists() and (target.is_symlink() or target.read_bytes()!=data):
            raise ValueError('Conflicting author record: '+name)
        digest=hashlib.sha256(data).hexdigest()
        if not target.exists():source.replace(target)
        else:source.unlink()
        moves.append({'source':'generated/'+name,'destination':name,'sha256':digest})
    if moves:
        (author.parent/'author-record-relocation.json').write_text(json.dumps({
            'moves':moves,'task_skill_text_modified':False},indent=2))
    return moves
