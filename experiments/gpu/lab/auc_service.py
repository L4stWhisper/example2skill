"""Coordinator-owned scorer journal; agent-written timestamps are never trusted."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path, PurePosixPath
import threading
import time
import uuid

from auc_metrics import summarize, verified_latency


class EvaluationService:
    def __init__(self, work, output, clock, baseline_s, evaluate, save, budget_s=3600, objective=None):
        self.work, self.output, self.clock = Path(work), Path(output), Path(clock)
        self.baseline_s, self.evaluate, self.save, self.budget_s = baseline_s, evaluate, save, budget_s
        self.events = []
        self.objective = objective
        self.output.mkdir(parents=True, exist_ok=True, mode=0o700)
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    self.connection.settimeout(5)
                    if self.path != '/evaluate':
                        raise ValueError('Unknown scoring route')
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 4096:
                        raise ValueError('Invalid request size')
                    request = json.loads(self.rfile.read(size))
                    response = service.measure(request['submission'])
                    status = 200
                except Exception as exc:
                    response = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
                    status = 400
                encoded = json.dumps(response).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(encoded)))
                self.end_headers()
                try:
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Actor may reach its deadline during evaluation.

        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}/evaluate'

    def start(self):
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def measure(self, name):
        if not isinstance(name, str) or '\\' in name or '..' in PurePosixPath(name).parts:
            raise ValueError('Unsafe candidate path')
        source = self.work / name
        if source.is_symlink() or any(p.is_symlink() for p in source.parents if p.is_relative_to(self.work)):
            raise ValueError('Candidate symlink forbidden')
        source = source.resolve(strict=True)
        if not source.is_relative_to(self.work.resolve()) or not source.is_file():
            raise ValueError('Candidate outside executor directory')
        origin = json.loads(self.clock.read_text(encoding='utf-8'))['monotonic_start']
        remaining = self.budget_s - (time.monotonic() - origin)
        if remaining <= 0:
            raise ValueError('Execution budget ended; no late candidate evaluation')
        if source.stat().st_size > 1000000:
            raise ValueError('Candidate exceeds size limit')
        content = source.read_bytes()
        content.decode('utf-8')
        attempt_id = uuid.uuid4().hex
        attempt = self.output / 'attempts' / attempt_id
        attempt.mkdir(parents=True, mode=0o700)
        frozen = attempt / 'submission.py'
        frozen.write_bytes(content)
        frozen.chmod(0o600)
        digest = hashlib.sha256(content).hexdigest()
        event = {'attempt_id': attempt_id, 'sequence': len(self.events),
                 'started_s': time.monotonic() - origin, 'submission_sha256': digest}
        report = None
        try:
            report = self.evaluate(frozen, attempt, max(0.01, remaining))
            if report['submission_sha256'] != digest:
                raise ValueError('Scorer evaluated different source bytes')
            latency = verified_latency(report)
            event.update(status='passed', latency_s=latency)
        except Exception as exc:
            diagnostics = report if isinstance(report,dict) and report.get('status')=='failed' and report.get('submission_sha256')==digest else {}
            report = dict(diagnostics,status='failed',submission_sha256=digest,
                          error=f'{type(exc).__name__}: {exc}')
            event.update(status='failed', error=report['error'])
        event['completed_s'] = time.monotonic() - origin
        event['within_budget'] = event['completed_s'] <= self.budget_s
        self.events.append(event)
        self.save(attempt / 'event.json', event)
        self.save(self.output / 'events.json', self.events)
        summary = summarize(self.baseline_s, self.events, self.budget_s)
        if self.objective == 'log-latency-endpoint':
            from research_metrics import objective_metrics
            summary['objective'] = objective_metrics(summary)
            report['objective'] = summary['objective']
        self.save(self.output / 'auc.json', summary)
        self.save(attempt / 'response.json', report)
        return dict(report, attempt_id=attempt_id, completed_s=event['completed_s'])
