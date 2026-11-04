"""Standard-library-only integrity and primary metric verification."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for arm,folder in [('with_example','01_with_example'),('no_example','02_no_example')]:
        data=json.loads((ROOT/'03_metrics/raw'/f'{arm}_results.json').read_text())
        for stage in data['stages']:
            index=stage['stage'];skill=ROOT/folder/f'S{index:02d}/gpu-kernel-opt'
            expected=json.loads((skill.parent/'skill-freeze.json').read_text())['files']
            actual={p.relative_to(skill).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in skill.rglob('*') if p.is_file()}
            assert actual==expected,(arm,index,'skill hash')
            values=[]
            for gpu,result in enumerate(stage['results']):
                a=result['auc'];points=a['curve'];t=a['budget_s'];ref=a['baseline_s']
                assert points[0]['t_s']==0 and points[-1]['t_s']==t and points[0]['latency_s']==ref
                area=sum((right['t_s']-left['t_s'])/t*math.log(left['latency_s']/ref) for left,right in zip(points,points[1:]))
                j=.5*area+.5*math.log(points[-1]['latency_s']/ref)
                assert abs(j-result['objective']['combined_log_objective'])<1e-9
                code=ROOT/'06_solutions'/arm/f'S{index:02d}'/f'GPU{gpu}/submission.py'
                assert hashlib.sha256(code.read_bytes()).hexdigest()==result['submission_sha256']
                values.append(j)
            print(arm,'S'+str(index),'J_mean =',round(sum(values)/len(values),9))
    print('PASS:',len(manifest['files']),'file hashes; 10 frozen Skills; 20 solution hashes and primary objectives.')


if __name__=='__main__':main()
