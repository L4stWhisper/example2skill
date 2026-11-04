"""Materialize role-specific native settings into a new, private harness HOME."""
import json
import os
from pathlib import Path

BASE = Path('/root/autodl-tmp/example2skill')
ZCODE_BUILTIN = BASE / 'runtime/zcode-3.14.4/squashfs-root/resources/config/provider/zcode-builtin.json'


def shared_runtime_path(runtime, configured):
    """Prefer the versioned public build tool over any private HOME install."""
    ninja_bin = Path(runtime) / 'ninja-1.13.2/bin'
    if (ninja_bin / 'ninja').is_file():
        return str(ninja_bin) + os.pathsep + configured
    return configured


def private_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(content, stream, indent=2, ensure_ascii=False)


def configure(role, values, home, author_base_url=None, executor_limits=None, executor_budget_only=False,
              executor_budget_seconds=3600):
    home = Path(home)
    if role == 'author':
        model = values['E2S_AUTHOR_MODEL']
        protocol = values.get('E2S_AUTHOR_API_FORMAT') or 'anthropic'
        types = {'anthropic': 'anthropic-messages', 'openai-chat': 'openai-chat-completions'}
        if protocol not in types:
            raise ValueError('Unsupported author API protocol')
        provider = 'example2skill-author'
        personal = home / '.zcode/v2/provider_config.json'
        max_output = int(values.get('E2S_AUTHOR_MAX_OUTPUT_TOKENS') or '32768')
        if not 1024 <= max_output <= 32768:
            raise ValueError('Author output cap must be between 1024 and 32768')
        private_json(personal, {'schemaVersion': 1, 'config': {
            'providerOrder': [provider],
            'defaultModelSelection': {'providerId': provider, 'modelId': model,
                                      'options': {'reasoningLevel': values.get('E2S_AUTHOR_REASONING_LEVEL') or 'low'}},
            'providerConfigRules': {'providerRules': [{
                'providerId': provider, 'providerName': 'Example2Skill author',
                'config': {'group': 'standard-personal',
                           'access': {'type': 'api-key', 'apiKey': values['E2S_AUTHOR_API_KEY']},
                           'api': {'type': types[protocol],
                                   'baseUrl': author_base_url or values['E2S_AUTHOR_BASE_URL']},
                           'personalModelIds': [model], 'modelOrder': [model]}}]},
            'modelConfigRules': {'providerModelRules': [
                {'modelId': model, 'providerId': provider, 'config': {
                    'enabled': True, 'optionSpecs': {'maxOutputTokens': {'max': max_output}}}}],
                'manualProviderModelRules': []}}})
        return {'ZCODE_DATA_BASE_DIR': str(home),
                'ZCODE_BUILTIN_PROVIDER_CONFIG_FILE': str(ZCODE_BUILTIN),
                'ZCODE_PERSONAL_PROVIDER_CONFIG_FILE': str(personal)}
    if role != 'executor':
        raise ValueError('Unknown role')
    patch = home / 'dsh/cordis.patch.yml'
    # JSON is valid YAML; no credentials are placed in this patch.
    settings = [{'id': 'agent-default-model', 'config': {
        'provider': 'deepseek-official', 'model': values['E2S_EXECUTOR_MODEL']}}]
    if executor_budget_only:
        if executor_limits is not None:
            raise ValueError('Budget-only commands cannot have per-command hard limits')
        if type(executor_budget_seconds) is not int or not 0<executor_budget_seconds<=86400:
            raise ValueError('Invalid executor search budget')
        wait_ms=executor_budget_seconds*1000
        settings.extend([
            {'id': 'tool-bash', 'config': {'enableRunInBackground': True, 'promoteOnTimeout': True}},
            {'id': 'bash-sandbox', 'config': {'timeoutMs': wait_ms, 'maxTimeoutMs': wait_ms}},
        ])
    if executor_limits is not None:
        default = executor_limits['default_ms']
        maximum = executor_limits['max_ms']
        grace = executor_limits.get('grace_ms', 2000)
        if any(type(v) is not int for v in (default, maximum, grace)) or not 0 < default <= maximum <= 300000 or not 0 < grace <= 5000:
            raise ValueError('Invalid executor command hard limits')
        settings.extend([
            {'id': 'tool-bash', 'config': {'enableRunInBackground': False, 'promoteOnTimeout': False}},
            {'id': 'bash-sandbox', 'config': {'timeoutMs': default, 'maxTimeoutMs': maximum, 'graceMs': grace}},
        ])
    private_json(patch, settings)
    base = values.get('E2S_EXECUTOR_MESSAGES_BASE_URL') or values['DEEPSEEK_BASE_URL']
    if base.rstrip('/') in ('https://api.deepseek.com', 'https://api.deepseek.com/v1'):
        base = 'https://api.deepseek.com/anthropic'
    return {'DEEPSEEK_API_KEY': values['DEEPSEEK_API_KEY'], 'DEEPSEEK_BASE_URL': base}
