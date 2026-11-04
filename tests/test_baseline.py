"""CPU-only synthetic handoff checks. No model or CUDA calls."""
import json
import sys
import shutil
import uuid
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/gpu'))
import baseline
import run_agent


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / '.test-work' / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.author = self.root / 'author'
        baseline.prepare_author(self.author)
        self.skill = self.author / 'generated/gpu-kernel-opt'
        self.skill.mkdir(parents=True)
        (self.skill / 'SKILL.md').write_text('SYNTHETIC TEST ONLY: verify the task.', encoding='utf-8')
        (self.author / 'executor-task.md').write_text('SYNTHETIC TEST ONLY: public Conv2D request.', encoding='utf-8')
        baseline.review_template(self.author, self.author / 'handoff-review.json')

    def tearDown(self):
        if self.root.resolve().parent != (ROOT / '.test-work').resolve():
            raise RuntimeError('Unsafe test cleanup')
        shutil.rmtree(self.root)

    def approve_fixture(self):
        p = self.author / 'handoff-review.json'
        review = json.loads(p.read_text(encoding='utf-8'))
        review.update(approved=True, reviewer='unit-test fixture', reason='synthetic data, no model result')
        p.write_text(json.dumps(review), encoding='utf-8')

    def test_review_required_and_stale_review_rejected(self):
        with self.assertRaises(ValueError):
            baseline.prepare_executor(self.author, self.root / 'executor')
        self.approve_fixture()
        (self.skill / 'SKILL.md').write_text('changed', encoding='utf-8')
        with self.assertRaises(ValueError):
            baseline.prepare_executor(self.author, self.root / 'executor')

    def test_synthetic_handoff_and_failed_training_feedback(self):
        self.approve_fixture()
        executor = self.root / 'executor'
        baseline.prepare_executor(self.author, executor)
        self.assertFalse((executor / 'artifact').exists())
        self.assertFalse((executor / 'meta-skill').exists())
        self.assertFalse((executor / 'inferred-task.md').exists())
        self.assertTrue((executor / 'task-input.md').exists())
        (executor / 'submission.py').write_text('# synthetic candidate', encoding='utf-8')
        report = {'task_id': 'conv2d_v2', 'status': 'failed', 'error': 'synthetic environment failure',
                  'episode_sha256': baseline.pack.digest(executor / 'episode.json'),
                  'submission_sha256': baseline.pack.digest(executor / 'submission.py')}
        evaluation = self.root / 'evaluation.json'
        evaluation.write_text(json.dumps(report), encoding='utf-8')
        output = self.root / 'feedback'
        baseline.feedback(self.author, executor, evaluation, output)
        self.assertTrue((output / 'generated-skill/SKILL.md').exists())
        self.assertTrue((output / 'meta-skill/SKILL.md').exists())
        self.assertEqual(json.loads((output / 'feedback.json').read_text())['status'],
                         'feedback_ready_not_applied')
        report['task_id'] = 'histogram_v2'
        evaluation.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaises(ValueError):
            baseline.feedback(self.author, executor, evaluation, self.root / 'forbidden')
        self.assertFalse((self.root / 'forbidden').exists())

    def test_container_mounts_only_episode_and_fresh_state(self):
        config = json.loads((ROOT / 'experiments/gpu/runtime.example.json').read_text())
        with self.assertRaises(ValueError):
            run_agent.command(config, 'author', self.author, self.root / 'state', 'test')
        config['author'].update(image='synthetic-image', configuration_verified=True)
        command = run_agent.command(config, 'author', self.author, self.root / 'state', 'test')
        mounts = [command[i + 1] for i, x in enumerate(command) if x == '--mount']
        self.assertEqual(len(mounts), 2)
        self.assertIn(f'source={self.author},target=/workspace', mounts[0])
        self.assertFalse(any('docker.sock' in x or '.ssh' in x for x in mounts))
        self.assertNotIn('--gpus', command)
        config['author']['budget_seconds'] = 86401
        with self.assertRaises(ValueError):
            run_agent.command(config, 'author', self.author, self.root / 'state', 'test')


if __name__ == '__main__':
    unittest.main()
