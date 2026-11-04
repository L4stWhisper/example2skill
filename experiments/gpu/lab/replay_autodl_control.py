"""Replay the unchanged historical AutoDL solution, without any Agent search."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def worker(root,repeat):
    sys.path.insert(0,str(root))
    import loop
    from auc_runner import scorer
    device=json.loads((root/'devices.json').read_text())[repeat]
    loop.BASE=root
    loop.C=dict(loop.C,base=str(root),gpu_index=device['index'],gpu_uuid=device['uuid'],uid_base=52000+repeat*1000)
    control=root/'autodl-code-control'
    source=control/'submission.py'
    expected='85077eb1afc33982894bdda24f3269d182eea6fcdf2505bfab26ca2b856d26c4'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
    score=scorer(loop,root/'public',source,control/f'repeat-{repeat:02d}',3600)
    loop.save(control/f'result-{repeat:02d}.json',{
        'status':score['status'],'latency_ms':score.get('median_us',0)/1000,
        'submission_sha256':score['submission_sha256'],'ranked_spec':score.get('ranked_spec'),
        'environment':score['environment'],'formal_experiment':False})
    assert score['status']=='passed',score.get('error')


if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)>2:worker(root,int(sys.argv[2]))
    else:
        folder=root/'autodl-code-control';streams=[];processes=[]
        for repeat in range(2):
            stream=(folder/f'worker-{repeat:02d}.log').open('wb');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,__file__,str(root),str(repeat)],stdout=stream,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in processes]
        for stream in streams:stream.close()
        (folder/'completed.json').write_text(json.dumps({'exit_codes':codes,'formal_experiment':False}))
