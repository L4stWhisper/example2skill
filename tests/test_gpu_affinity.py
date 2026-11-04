"""Guard the scorer boundary where a physical UUID used to become device 0."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from auc_runner import scorer


class GpuAffinityTests(unittest.TestCase):
    def test_scoring_passes_assigned_uuid_to_nested_driver(self):
        assigned='GPU-32950e4f-bc45-c4d0-45ba-043b63ee1c7a'
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);public=root/'public';public.mkdir()
            (public/'episode.json').write_text('{}')
            source=root/'submission.py';source.write_text('pass')
            seen=[]
            def run(config,base,role,work,run_dir,argv,*args):
                seen.extend(argv)
                (work/'score.json').write_text(json.dumps({'status':'passed'}))
            def save(path,value):path.write_text(json.dumps(value))
            loop=SimpleNamespace(C={'python':sys.executable,'gpu_uuid':assigned},BASE=root,save=save,
                                 gpu_gate=lambda _:None,bench=SimpleNamespace(verify_inputs=lambda *_:None))
            with patch.dict(sys.modules,{'native_backend':SimpleNamespace(run=run)}):
                scorer(loop,public,source,root/'attempt',60)
            self.assertEqual(seen[seen.index('--device')+1],assigned)

    def test_bench_rejects_explicit_device_override(self):
        import os
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-test-assignment')
        result=subprocess.run([sys.executable,str(ROOT/'skills/example2skill/scripts/bench.py'),
            '--episode','.','--submission','submission.py','--output','unused.json','--device','0'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('coordinator-assigned GPU UUID',result.stderr)


if __name__=='__main__':unittest.main()
