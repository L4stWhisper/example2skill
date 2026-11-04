import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/gpu/lab'))
from resume_auc_after_api_failure import check_failed_execution


class RecoveryGuardTests(unittest.TestCase):
    def setup_episode(self, root, events=None, elapsed=4):
        logs = root / 'runs/executor'
        logs.mkdir(parents=True)
        (logs / 'receipt.json').write_text(json.dumps({'status':'failed','cleanup_rc':0,
                                                     'active_wall_seconds':elapsed}))
        (logs / 'stdout.jsonl').write_text('Insufficient Balance')
        (logs / 'stderr.log').write_text('')
        (root / 'auc').mkdir()
        (root / 'auc/events.json').write_text(json.dumps(events or []))

    def test_immediate_unscored_balance_failure_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); self.setup_episode(root)
            self.assertEqual(check_failed_execution(root)['status'],'failed')

    def test_scored_or_long_running_episodes_cannot_reset_budget(self):
        for events, elapsed in [([{'status':'failed'}],4),([],31)]:
            with self.subTest(events=events,elapsed=elapsed), tempfile.TemporaryDirectory() as temp:
                root=Path(temp); self.setup_episode(root,events,elapsed)
                with self.assertRaises(RuntimeError): check_failed_execution(root)

    def test_unrelated_failure_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); self.setup_episode(root)
            (root/'runs/executor/stdout.jsonl').write_text('some unrelated error')
            with self.assertRaisesRegex(RuntimeError,'expected API'): check_failed_execution(root)
