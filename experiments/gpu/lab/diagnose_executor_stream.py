"""Run isolated tool probes while recording only SSE protocol structure."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request


def main(root, output):
    os.umask(0o077)
    output.mkdir(parents=True, exist_ok=False)
    audit = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != '/v1/messages':
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers['Content-Length']))
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ('host', 'connection', 'content-length', 'accept-encoding')}
            request = urllib.request.Request('http://127.0.0.1:18183/v1/messages', data=body, headers=headers)
            record = {'request': len(audit) + 1, 'starts': [], 'event_counts': {}, 'events': []}
            audit.append(record)
            first = None
            try:
                with urllib.request.urlopen(request, timeout=180) as upstream:
                    self.send_response(upstream.status)
                    self.send_header('Content-Type', upstream.headers.get('Content-Type', 'text/event-stream'))
                    self.end_headers()
                    for line in upstream:
                        if line.startswith(b'data:'):
                            try:
                                event = json.loads(line[5:])
                            except ValueError:
                                event = {}
                            kind = event.get('type', 'unknown')
                            record['event_counts'][kind] = record['event_counts'].get(kind, 0) + 1
                            record['events'].append({'type': kind, 'index': event.get('index')})
                            if kind == 'message_start':
                                message = event.get('message', {})
                                record['starts'].append({
                                    'id_hash': hashlib.sha256(str(message.get('id')).encode()).hexdigest()[:12],
                                    'model': message.get('model'), 'role': message.get('role'),
                                    'content_types': [b.get('type') for b in message.get('content', [])],
                                    'usage': message.get('usage'),
                                    'identical_to_first': first == event if first is not None else None,
                                    'changed_message_fields': sorted(k for k in set(message) | set(first.get('message', {})) if message.get(k) != first['message'].get(k)) if first else [],
                                })
                                if first is None:
                                    first = event
                        self.wfile.write(line)
                        self.wfile.flush()
            except Exception as error:
                record['transport_error_type'] = type(error).__name__
            finally:
                (output / 'protocol-events.json').write_text(json.dumps(audit, indent=2))

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sys.path.insert(0, str(root))
    import native_backend
    import loop
    original = native_backend.configure

    def configured(role, *args, **kwargs):
        env = original(role, *args, **kwargs)
        if role == 'executor':
            env['DEEPSEEK_BASE_URL'] = 'http://127.0.0.1:' + str(server.server_port)
        return env

    native_backend.configure = configured
    loop.BASE = root
    results = []
    try:
        for index in range(2):
            work = output / str(index) / 'work'
            work.mkdir(parents=True)
            nonce = 'E2S_' + secrets.token_hex(12)
            prompt = 'Use a tool to write proof.txt in the current directory containing exactly ' + nonce + '. Do not read other files, access the network from tools, or use a GPU. Then reply DONE.'
            try:
                receipt = loop.container('executor', work, output / str(index) / 'run', ['dsh', '--profile', 'headless', '--json'], prompt=prompt, gpu=False, seconds=180)
                results.append({'index': index, 'status': receipt['status'], 'proof_verified': (work / 'proof.txt').exists() and (work / 'proof.txt').read_text().strip() == nonce})
            except Exception as error:
                results.append({'index': index, 'error_type': type(error).__name__, 'proof_verified': False})
            (output / 'result.json').write_text(json.dumps(results, indent=2))
    finally:
        server.shutdown()


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
