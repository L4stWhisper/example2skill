"""Credential scope and native protocol adaptation; no network/model calls."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/gpu'))
from model_config import read_env
from native_config import configure


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.values = {'E2S_AUTHOR_API_KEY': 'author-test-secret',
                       'E2S_AUTHOR_BASE_URL': 'http://example.invalid/v1',
                       'E2S_AUTHOR_MODEL': 'glm-5.3', 'E2S_AUTHOR_API_FORMAT': '',
                       'DEEPSEEK_API_KEY': 'executor-test-secret',
                       'DEEPSEEK_BASE_URL': 'https://api.deepseek.com',
                       'E2S_EXECUTOR_MODEL': 'deepseek-flash'}

    @patch('native_config.private_json')
    def test_author_only_receives_own_credentials_and_explicit_model(self, write):
        result = configure('author', self.values, Path('/test/home'), 'http://127.0.0.1:18083/v1')
        document = write.call_args.args[1]
        self.assertNotIn('executor-test-secret', repr((result, document)))
        self.assertEqual(document['config']['defaultModelSelection']['modelId'], 'glm-5.3')
        provider = document['config']['providerConfigRules']['providerRules'][0]['config']
        self.assertEqual(provider['api']['type'], 'anthropic-messages')
        self.assertEqual(provider['api']['baseUrl'], 'http://127.0.0.1:18083/v1')
        rule = document['config']['modelConfigRules']['providerModelRules'][0]['config']
        self.assertEqual(rule['optionSpecs']['maxOutputTokens']['max'], 32768)

    @patch('native_config.private_json')
    def test_executor_official_messages_root_and_secret_free_patch(self, write):
        result = configure('executor', self.values, Path('/test/home'))
        self.assertEqual(result['DEEPSEEK_BASE_URL'], 'https://api.deepseek.com/anthropic')
        self.assertNotIn('author-test-secret', repr(result))
        self.assertNotIn('executor-test-secret', repr(write.call_args))
        self.values['DEEPSEEK_BASE_URL'] = 'https://gateway.invalid/custom'
        self.assertEqual(configure('executor', self.values, Path('/test/home'))['DEEPSEEK_BASE_URL'],
                         'https://gateway.invalid/custom')

    def test_dotenv_is_data_not_shell(self):
        with patch.object(Path, 'read_text', return_value='KEY="$(do-not-execute)"\nEMPTY=\n'):
            self.assertEqual(read_env('unused'), {'KEY': '$(do-not-execute)', 'EMPTY': ''})
        with patch.object(Path, 'read_text', return_value='KEY=a\nKEY=b'):
            with self.assertRaises(ValueError):
                read_env('unused')

    @patch('native_config.private_json')
    def test_executor_hard_limits_disable_unbounded_jobs_without_secrets(self, write):
        configure('executor',self.values,Path('/test/home'),executor_limits={
            'default_ms':120000,'max_ms':300000,'grace_ms':2000})
        entries={item['id']:item['config'] for item in write.call_args.args[1]}
        self.assertFalse(entries['tool-bash']['enableRunInBackground'])
        self.assertFalse(entries['tool-bash']['promoteOnTimeout'])
        self.assertEqual(entries['bash-sandbox']['maxTimeoutMs'],300000)
        self.assertNotIn('executor-test-secret',repr(entries))
        with self.assertRaises(ValueError):
            configure('executor',self.values,Path('/test/home'),executor_limits={
                'default_ms':120000,'max_ms':900000})

    @patch('native_config.private_json')
    def test_budget_only_wait_expiry_promotes_instead_of_killing(self, write):
        configure('executor',self.values,Path('/test/home'),executor_budget_only=True)
        entries={item['id']:item['config'] for item in write.call_args.args[1]}
        self.assertTrue(entries['tool-bash']['promoteOnTimeout'])
        self.assertTrue(entries['tool-bash']['enableRunInBackground'])
        self.assertEqual(entries['bash-sandbox']['maxTimeoutMs'],3600000)
        self.assertNotIn('executor-test-secret',repr(entries))
        with self.assertRaises(ValueError):
            configure('executor',self.values,Path('/test/home'),executor_budget_only=True,
                      executor_limits={'default_ms':120000,'max_ms':300000})

    @patch('native_config.private_json')
    def test_two_hour_search_does_not_keep_one_hour_tool_limit(self, write):
        configure('executor',self.values,Path('/test/home'),executor_budget_only=True,executor_budget_seconds=7200)
        entries={item['id']:item['config'] for item in write.call_args.args[1]}
        self.assertEqual(entries['bash-sandbox']['maxTimeoutMs'],7200000)
        self.assertTrue(entries['tool-bash']['promoteOnTimeout'])


if __name__ == '__main__':
    unittest.main()
