import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from parallel_repeats import execute_parallel


class ParallelRepeatsTests(unittest.TestCase):
    def test_two_processes_wait_for_both_ready_before_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);stage=root/'round-00';stage.mkdir()
            (root/'parallel_repeats.py').write_text('''
import argparse,json,time,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--stage');p.add_argument('--repeat',type=int);a=p.parse_args()
s=Path(a.stage);f=s/'parallel';r=a.repeat
(f/f'repeat-{r:02d}.ready.json').write_text('{}')
while not (f/'start.json').exists():time.sleep(.01)
assert all((f/f'repeat-{i:02d}.ready.json').exists() for i in range(2))
out=s/'executions'/f'repeat-{r:02d}';out.mkdir(parents=True)
(out/'result.json').write_text(json.dumps({'repeat':r,'pid':os.getpid(),'start':time.time()}))
''')
            def save(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
            states=[];loop=SimpleNamespace(save=save,skill_hashes=lambda p:{'fixed':'hash'})
            results=execute_parallel(loop,root,{'stages':8,'executor_seconds':7200,'gpu_devices':[{'index':0},{'index':1}]},stage,root/'skill',{'fixed':'hash'},lambda phase,**kw:states.append(phase))
            self.assertEqual([r['repeat'] for r in results],[0,1])
            self.assertNotEqual(results[0]['pid'],results[1]['pid'])
            self.assertLess(abs(results[0]['start']-results[1]['start']),1)
            self.assertEqual(states,['preparing_parallel_executors','training_executors'])
            self.assertEqual(json.loads((stage/'parallel/start.json').read_text())['executor_budget_s'],7200)


if __name__=='__main__':unittest.main()
