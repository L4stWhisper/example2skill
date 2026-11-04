"""Safety and feedback behavior of the lab direct-Skill loop; no GPU/API calls."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/gpu'))
sys.path.insert(0, str(ROOT / 'skills/example2skill/scripts'))
spec = importlib.util.spec_from_file_location('lab_loop', ROOT / 'experiments/gpu/lab/loop.py')
loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loop)


class LabLoopTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / '.test-work' / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.work = self.root / 'work'
        self.work.mkdir()
        (self.work / 'submission.py').write_text('candidate')
        (self.work / 'episode.json').write_text('{}')

    def tearDown(self):
        shutil.rmtree(self.root)

    def failure_run(self, cleanup=0):
        def run(role, workspace, folder, *args, **kw):
            folder.mkdir()
            loop.save(folder / 'receipt.json', {'status': 'failed', 'exit_code': 1, 'cleanup_rc': cleanup})
            loop.save(workspace / 'coordinator-evaluation.json', {
                'status': 'failed', 'submission_sha256': loop.sha(workspace / 'submission.py')})
            raise RuntimeError('evaluation failed')
        return run

    @patch.object(loop.bench, 'verify_inputs')
    def test_correctness_failure_is_training_feedback(self, verify):
        with patch.object(loop, 'container', side_effect=self.failure_run()):
            value = loop.evaluate(self.work, self.root / 'run')
        self.assertEqual(value['status'], 'failed')

    def test_cleanup_failure_is_not_accepted_as_feedback(self):
        with patch.object(loop, 'container', side_effect=self.failure_run(cleanup=1)):
            with self.assertRaises(RuntimeError):
                loop.evaluate(self.work, self.root / 'run')

    @patch.object(loop.bench, 'verify_inputs')
    def test_stale_evaluation_cannot_score_changed_candidate(self, verify):
        loop.save(self.work / 'coordinator-evaluation.json', {'status': 'passed', 'submission_sha256': 'wrong'})
        with self.assertRaises(ValueError):
            loop.evaluate(self.work, self.root / 'run')

    def test_author_task_is_registered_before_agent_launch(self):
        bundle = self.root / 'bundle'
        source = bundle / 'author-input'
        source.mkdir(parents=True)
        (source / 'TASK.md').write_text('old task')
        (source / 'fixed.txt').write_text('immutable')
        loop.save(source / 'episode.json', {'files': {
            'TASK.md': loop.sha(source / 'TASK.md'),
            'fixed.txt': loop.sha(source / 'fixed.txt')}})
        (bundle / 'initial-skill').mkdir()
        (bundle / 'initial-feedback').mkdir()
        calls = []
        def inspect(role, workspace, *args, **kwargs):
            loop.bench.verify_inputs(workspace, json.loads((workspace / 'episode.json').read_text()))
            self.assertIn('DIRECT optimization', (workspace / 'TASK.md').read_text())
            calls.append(role)
            raise RuntimeError('inspection done')
        with patch.object(loop, 'BASE', self.root / 'experiment'), \
             patch.object(loop, 'HERE', bundle), \
             patch.object(loop, 'controls', return_value={'suboptimal': {'median_us': 1}}), \
             patch.object(loop, 'container', side_effect=inspect):
            with self.assertRaisesRegex(RuntimeError, 'inspection done'):
                loop.training()
        self.assertEqual(calls, ['author'])

    def test_executable_answer_cannot_be_bundled_in_skill(self):
        skill = self.root / 'skill'
        skill.mkdir()
        (skill / 'SKILL.md').write_text('instructions')
        (skill / 'answer.py').write_text('kernel')
        with self.assertRaises(ValueError):
            loop.skill_hashes(skill)

    def test_only_requested_change_metadata_is_relocated(self):
        author = self.root / 'author'
        skill = author / 'generated/gpu-kernel-opt'
        skill.mkdir(parents=True)
        (skill / 'SKILL.md').write_text('original skill text')
        (skill / 'changes.json').write_text('{"evidence": "training feedback"}')
        before = loop.sha(skill / 'SKILL.md')
        loop.separate_author_metadata(author)
        self.assertEqual(loop.sha(skill / 'SKILL.md'), before)
        self.assertEqual(json.loads((author / 'changes.json').read_text()), {'evidence': 'training feedback'})
        self.assertFalse((skill / 'changes.json').exists())
        (skill / 'answer.py').write_text('kernel')
        with self.assertRaises(ValueError):
            loop.skill_hashes(skill)


if __name__ == '__main__':
    unittest.main()
