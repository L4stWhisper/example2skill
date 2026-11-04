"""Map only the school gateway address; preserve selected models and tokens."""
from urllib.parse import urlsplit,urlunsplit


def effective_values(source):
    values=dict(source)
    def map_url(value):
        url=urlsplit(value)
        if url.hostname=='10.103.10.157' and url.port==3100:
            return urlunsplit(('http','127.0.0.1:18183',url.path.rstrip('/'),'',''))
        return value
    for key in ('E2S_AUTHOR_BASE_URL','DEEPSEEK_BASE_URL','E2S_EXECUTOR_MESSAGES_BASE_URL'):
        if values.get(key):values[key]=map_url(values[key])
    # The shared relay exposes OpenAI chat at /v1 and Anthropic messages at
    # /v1/messages. The DSh Anthropic client appends /v1/messages itself.
    if not values.get('E2S_AUTHOR_API_FORMAT'):
        values['E2S_AUTHOR_API_FORMAT']='openai-chat'
    if not values.get('E2S_EXECUTOR_MESSAGES_BASE_URL'):
        base=values.get('DEEPSEEK_BASE_URL','').rstrip('/')
        if urlsplit(base).hostname=='127.0.0.1' and base.endswith('/v1'):
            values['E2S_EXECUTOR_MESSAGES_BASE_URL']=base[:-3]
    return values
