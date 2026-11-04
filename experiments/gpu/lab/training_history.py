"""Copy only same-arm training evidence; never copy HOME, tests or other arms."""
import hashlib
import json
from pathlib import Path
import shutil


def collect_history(training_root, completed_stages, destination, arm, task_id, repeats):
    source=Path(training_root);destination=Path(destination)
    if arm not in ('example2skill','example_only','no_example') or type(completed_stages) is not int or completed_stages<0:
        raise ValueError('Invalid history request')
    if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
    pending=[]
    for index in range(completed_stages):
        stage=source/f'round-{index:02d}'
        meta_path=stage/'stage.json'
        if meta_path.is_symlink():raise ValueError('Symlink metadata')
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('arm')!=arm or meta.get('task_id')!=task_id:
            raise ValueError('Cross-arm or test evidence forbidden')
        skill=stage/'author/generated/gpu-kernel-opt'
        if not (skill/'SKILL.md').is_file():raise ValueError('Missing complete prior Skill')
        for path in sorted(skill.rglob('*')):
            if path.is_file():pending.append((path,f'round-{index:02d}/skill/'+path.relative_to(skill).as_posix()))
        for name in ('author/changes.json','skill.diff','skill-freeze.json','stage.json','repeat-summary.json','infrastructure-retry.json'):
            path=stage/name
            if path.is_file():pending.append((path,f'round-{index:02d}/'+name))
        for rep in range(repeats):
            execution=stage/'executions'/f'repeat-{rep:02d}'
            result_path=execution/'result.json'
            result=json.loads(result_path.read_text(encoding='utf-8'))
            if result.get('task_id')!=task_id:raise ValueError('Test feedback forbidden')
            for rel in ('result.json','final/submission.py','final/report.md','auc/auc.json','auc/events.json'):
                p=execution/rel
                if p.is_file():pending.append((p,f'round-{index:02d}/executions/repeat-{rep:02d}/'+rel))
            for attempt in sorted((execution/'auc/attempts').glob('*')):
                for name in ('submission.py','event.json','score.json','response.json'):
                    p=attempt/name
                    if p.is_file():pending.append((p,f'round-{index:02d}/executions/repeat-{rep:02d}/attempts/'+attempt.name+'/'+name))
    # Validate every ancestor before writing anything, including directory symlinks.
    for path,_ in pending:
        if any(p.is_symlink() for p in [path,*path.parents]) or path.stat().st_size>5_000_000:
            raise ValueError('Unsafe evidence file')
    if any(p.is_symlink() for p in destination.parents):raise ValueError('Unsafe destination')
    destination.mkdir(parents=True,mode=0o700)
    hashes={}
    for path,name in pending:
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest={'arm':arm,'task_id':task_id,'completed_stages':completed_stages,
              'executor_repeats_per_stage':repeats,'files':hashes,'test_feedback_included':False}
    (destination/'history-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
