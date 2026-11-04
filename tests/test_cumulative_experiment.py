import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from model_relay import effective_values
from prepare_cumulative_experiment import build


class LatestModelConfigTests(unittest.TestCase):
    def test_transport_mapping_preserves_models_keys_and_original(self):
        source={'E2S_AUTHOR_API_KEY':'test-author-key','E2S_AUTHOR_MODEL':'glm-5.3',
          'E2S_AUTHOR_BASE_URL':'http://10.103.10.157:3100/v1',
          'DEEPSEEK_API_KEY':'test-executor-key','E2S_EXECUTOR_MODEL':'deepseek-v4.1-flash',
          'DEEPSEEK_BASE_URL':'http://10.103.10.157:3100/v1'}
        result=effective_values(source)
        for name in ('E2S_AUTHOR_API_KEY','E2S_AUTHOR_MODEL','DEEPSEEK_API_KEY','E2S_EXECUTOR_MODEL'):
            self.assertEqual(result[name],source[name])
        self.assertEqual(result['E2S_AUTHOR_BASE_URL'],'http://127.0.0.1:18183/v1')
        self.assertEqual(result['E2S_EXECUTOR_MESSAGES_BASE_URL'],'http://127.0.0.1:18183')
        self.assertEqual(source['DEEPSEEK_BASE_URL'],'http://10.103.10.157:3100/v1')

    def test_explicit_protocol_and_other_provider_are_not_overridden(self):
        source={'E2S_AUTHOR_API_FORMAT':'anthropic','DEEPSEEK_BASE_URL':'https://api.deepseek.com',
                'E2S_EXECUTOR_MESSAGES_BASE_URL':'https://example.invalid/messages-root'}
        result=effective_values(source)
        self.assertEqual(result,source)

    def test_bundle_is_only_conv2d_and_source_env_is_not_packaged(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);env=base/'source.env'
            env.write_bytes(b'E2S_AUTHOR_API_KEY=test-author-key\r\nE2S_AUTHOR_BASE_URL=http://10.103.10.157:3100/v1\r\nE2S_AUTHOR_MODEL=glm-5.3\r\nDEEPSEEK_API_KEY=test-executor-key\r\nDEEPSEEK_BASE_URL=http://10.103.10.157:3100/v1\r\nE2S_EXECUTOR_MODEL=deepseek-v4.1-flash\r\n')
            out=base/'bundle';policy=build(out,env_file=env)
            self.assertEqual(policy['source_env_sha256'],hashlib.sha256(env.read_bytes()).hexdigest())
            self.assertEqual(policy['executor_repeats_per_stage'],2)
            self.assertTrue(policy['parallel_repeats'])
            self.assertEqual([g['index'] for g in policy['gpu_devices']],[0,1])
            self.assertNotEqual(policy['gpu_devices'][0]['uuid'],policy['gpu_devices'][1]['uuid'])
            self.assertEqual(policy['executor_command_policy'],'budget_only')
            self.assertNotIn('executor_command_limits',policy)
            self.assertEqual(policy['test_tasks'],[]);self.assertEqual(policy['comparison_arms'],[])
            self.assertEqual([p.name for p in (out/'inputs').iterdir()],['conv2d_v2'])
            episode=json.loads((out/'inputs/conv2d_v2/episode.json').read_text())
            self.assertEqual(episode['executor_budget_seconds'],3600)
            for p in out.rglob('*'):
                if p.is_file():
                    self.assertFalse(b'test-author-key' in p.read_bytes() or b'test-executor-key' in p.read_bytes(),'Private token in public bundle')
            self.assertTrue((out/'author-template/artifact/submission.py').is_file())
            self.assertFalse((out/'inputs/conv2d_v2/artifact').exists())


if __name__=='__main__':unittest.main()
