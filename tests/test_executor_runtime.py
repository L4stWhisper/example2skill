"""Environment-only installation must never read or send model credentials."""
import importlib.util
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]


class ExecutorRuntimeTests(unittest.TestCase):
    def test_runtime_only_does_not_read_credentials(self):
        spec = importlib.util.spec_from_file_location('install_executor_runtime',
            ROOT / 'experiments/gpu/lab/install_executor_runtime.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        root = ROOT / '.test-work' / uuid.uuid4().hex
        root.mkdir(parents=True)
        try:
            for name in ('identity', 'known_hosts', 'runtime.tar.gz'):
                (root / name).write_text('test fixture', encoding='utf-8')
            (root / 'runtime').mkdir()
            argv = ['install_executor_runtime.py', '--runtime-only', '--port', '20094',
                    '--identity', str(root / 'identity'), '--known-hosts', str(root / 'known_hosts'),
                    '--runtime', str(root / 'runtime')]
            with patch.object(sys, 'argv', argv), \
                 patch.object(module, 'read_env', side_effect=AssertionError('Secret file read')), \
                 patch.object(module.subprocess, 'run') as run:
                module.main()
            self.assertGreater(len(run.call_args_list), 0)
            for call in run.call_args_list:
                self.assertNotIn('DEEPSEEK_API_KEY', str(call))
                self.assertNotIn('credential_writer', str(call))
        finally:
            shutil.rmtree(root)
