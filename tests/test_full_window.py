"""Full-window coordination: no GPU or model calls required."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/gpu/lab'))
from full_window import run_window


class FullWindowTests(unittest.TestCase):
    def run_case(self, actions):
        now = [0.0]
        calls, saved, cleaned = [], [], []
        def invoke(argv, **kwargs):
            calls.append((argv, kwargs['timeout'], kwargs['input'].decode()))
            advance, outcome, sid = actions[len(calls)-1]
            now[0] += advance
            if outcome == 'timeout':
                raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
            if sid:
                kwargs['stdout'].write((json.dumps({'type': 'session', 'sessionId': sid})+'\n').encode())
            if outcome=='stream_closed':
                kwargs['stderr'].write(b'dsh: STREAM_CLOSED: stream ended before message_stop\n')
                outcome=1
            if outcome=='transport':
                kwargs['stderr'].write(b'dsh: TRANSPORT: DeepSeek Messages transport failed\n');outcome=1
            if outcome=='auth_transport':
                kwargs['stderr'].write(b'dsh: TRANSPORT: HTTP 401 Unauthorized\n');outcome=1
            return SimpleNamespace(returncode=outcome)
        with tempfile.TemporaryDirectory() as temp:
            with (Path(temp)/'stdout.jsonl').open('wb') as out:
                result = run_window(['setpriv', 'dsh', '--json'], temp, {}, 'initial',
                                    out, io.BytesIO(), 100,
                                    lambda turns: saved.append([dict(t) for t in turns]),
                                    lambda: cleaned.append(True),
                                    clock=lambda: now[0], invoke=invoke,
                                    sleep=lambda seconds:now.__setitem__(0,now[0]+seconds))
        return result, calls, saved, cleaned

    def test_early_delivery_resumes_same_session_without_reset(self):
        result, calls, saved, cleaned = self.run_case([
            (10, 0, 'same-id'), (20, 0, 'same-id'), (70, 'timeout', None)])
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertEqual([c[1] for c in calls], [100, 90, 70])
        self.assertEqual(calls[0][0], ['setpriv', 'dsh', '--json'])
        for argv, _, prompt in calls[1:]:
            self.assertEqual(argv[-2:], ['--session-id', 'same-id'])
            self.assertIn('read-only Skill', prompt)
            self.assertIn('test its', prompt)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(saved[-1][-1]['ended_monotonic'], 100)

    def test_deadline_on_first_turn(self):
        result, calls, _, cleaned = self.run_case([(100, 'timeout', None)])
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertEqual(len(calls), 1)
        self.assertEqual(cleaned, [])

    def test_stream_closed_retries_same_session_and_original_deadline(self):
        result,calls,saved,_=self.run_case([(20,'stream_closed','kept-id'),(80,'timeout',None)])
        self.assertEqual(result['status'],'budget_exhausted')
        self.assertEqual(calls[1][0][-2:],['--session-id','kept-id'])
        self.assertEqual([call[1] for call in calls],[100,78])
        self.assertEqual(saved[-1][0]['reason'],'stream_closed_retry_same_session')

    def test_transport_retries_same_context_and_backoff_spends_budget(self):
        result,calls,saved,_=self.run_case([(20,'transport','kept-id'),(78,'timeout',None)])
        self.assertEqual(result['status'],'budget_exhausted')
        self.assertEqual(calls[1][0][-2:],['--session-id','kept-id'])
        self.assertEqual(calls[1][1],78)
        self.assertEqual(saved[-1][0]['reason'],'transport_retry_same_session')
        self.assertEqual(saved[-1][0]['retry_delay_s'],2)

    def test_transport_auth_failure_is_not_retried(self):
        result,calls,_,_=self.run_case([(3,'auth_transport','kept-id')])
        self.assertEqual(result['status'],'failed')
        self.assertEqual(len(calls),1)

    def test_transport_does_not_create_context_when_session_missing(self):
        with self.assertRaisesRegex(RuntimeError,'No valid DSh session'):
            self.run_case([(3,'transport',None)])

    def test_persistent_transport_failure_is_bounded(self):
        result,calls,saved,_=self.run_case([(0,'transport','kept-id')]*6)
        self.assertEqual(len(calls),6)
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['error_kind'],'transport_retry_exhausted')
        self.assertEqual([c[1] for c in calls],[100,98,94,86,70,40])

    def test_stream_closed_without_session_cannot_start_new_context(self):
        with self.assertRaisesRegex(RuntimeError,'No valid DSh session'):
            self.run_case([(20,'stream_closed',None)])

    def test_nonzero_exit_is_failure_not_completed_budget(self):
        result, calls, _, _ = self.run_case([(3, 2, None)])
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['exit_code'], 2)
        self.assertEqual(len(calls), 1)

    def test_missing_session_refuses_fresh_context(self):
        with self.assertRaisesRegex(RuntimeError, 'No valid DSh session'):
            self.run_case([(3, 0, None)])

    def test_changed_session_refuses_history_loss(self):
        with self.assertRaisesRegex(RuntimeError, 'changed the DSh session'):
            self.run_case([(3, 0, 'original'), (3, 0, 'different')])

    def test_return_at_deadline_does_not_start_another_turn(self):
        result, calls, _, _ = self.run_case([(100, 0, 'same-id')])
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
