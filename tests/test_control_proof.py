"""Ensure a same-name public starter cannot shadow the artifact proof target."""
import ast
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]


class ControlProofTests(unittest.TestCase):
    def test_explicit_artifact_import(self):
        tree = ast.parse((ROOT / 'experiments/gpu/lab/reproduce_histogram_control.py').read_text())
        proof = next(n.value.value for n in ast.walk(tree)
                     if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                     and isinstance(n.value.value, str)
                     and n.value.value.startswith('import sys,json,importlib.util'))
        root = ROOT / '.test-work' / uuid.uuid4().hex
        try:
            public = root / 'ref/histogram_py'
            public.mkdir(parents=True)
            (root / 'ref/utils.py').write_text('TOKEN = True\n')
            (public / 'reference.py').write_text(
                'from utils import TOKEN\ndef generate_input(**kw): return None\n'
                'def check_implementation(data,out): return out == "artifact", "wrong file"\n')
            (public / 'submission.py').write_text('def custom_kernel(data): return "starter"\n')
            (root / 'submission.py').write_text(
                'from types import SimpleNamespace\n'
                '_STATE={"ready":True,"mod":SimpleNamespace(__file__="fake-extension") }\n'
                'def custom_kernel(data): return "artifact"\n')
            (root / 'proof.py').write_text(proof)
            result = subprocess.run([sys.executable, 'proof.py'], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / 'fast-path-proof.json').is_file())
        finally:
            if root.is_relative_to(ROOT / '.test-work'):
                shutil.rmtree(root)
