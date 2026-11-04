"""Download only allowlisted public receipts; never export model logs or settings."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).parent))
from deploy_cumulative_experiment import COMMON,SSH

ROOT=Path(__file__).resolve().parents[3]
SERVER='/data/sunjh/example2skill/baseline-runtime-20261023'


def main(revision=None):
    server=SERVER+('-'+revision if revision else '')
    names=['acceptance.json','validation-result.json','model-validation.json','image.json','gpu-trace.json',
           'preflight/dual-gpu/result.json','repeat-00/evaluation/score.json','repeat-01/evaluation/score.json']
    code='ROOT='+repr(server)+'\nNAMES='+repr(names)+'\n'+'''
from pathlib import Path
import json,subprocess
r=Path(ROOT);out={'runtime':{},'hardware':{}}
reader='from pathlib import Path; import json; r=Path('+repr(ROOT)+'); names='+repr(NAMES)+'; print(json.dumps({n:json.loads((r/n).read_text()) for n in names if (r/n).exists()}))'
result=subprocess.run(['docker','run','--rm','--network','none','--mount','type=bind,source='+ROOT+',target='+ROOT+',readonly','--entrypoint','/opt/venv/bin/python','e2s-cumulative:20261020-dev1','-c',reader],capture_output=True,text=True,check=True)
out['runtime']=json.loads(result.stdout)
h=Path('/data/sunjh/example2skill/hardware-control-20261023')
for clock in [900,600,450,300]:
 q=h/f'qualification-{clock}mhz'
 for name in ['qualification.json','clock-commands.json','settings-before.json']:
  p=q/name
  if p.exists():out['hardware'][f'{clock}mhz/'+name]=json.loads(p.read_text())
print(json.dumps(out))
'''
    result=subprocess.run([SSH,*COMMON,'laba100','python3 -'],input=code,capture_output=True,encoding='utf-8',timeout=60,check=True)
    data=json.loads(result.stdout)
    output=ROOT/('outputs/gpu/baseline-runtime-20261023'+('-'+revision if revision else ''))
    for group in ['runtime','hardware']:
        for name,value in data[group].items():
            target=output/('downloaded' if group=='runtime' else 'hardware')/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps({'downloaded_public_receipts':len(data['runtime']),
                      'hardware_qualifications':{k:v.get('passed') for k,v in data['hardware'].items() if k.endswith('qualification.json')},
                      'runtime_acceptance_present':'acceptance.json' in data['runtime']}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--revision',choices=['r2'])
    main(parser.parse_args().revision)
