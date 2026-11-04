"""Suite answer isolation, immutable inputs and duplicate-session prevention."""
import importlib.util
import json
from pathlib import Path
import shutil
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'experiments/gpu/lab' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OperatorSuiteTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / '.test-work' / uuid.uuid4().hex
        self.root.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_all_six_receive_only_own_task_and_frozen_skill(self):
        prepare = load('prepare_operator_suite')
        runner = load('operator_suite')
        bundle = self.root / 'bundle'
        policy = prepare.prepare(bundle)
        runner.verify_bundle(bundle, policy)
        self.assertEqual(len(policy['tasks']), 6)
        self.assertFalse(policy['author_enabled'])
        self.assertFalse(policy['feedback_to_training'])
        self.assertEqual(policy['final_repeats'], 1)
        for task_id in policy['tasks']:
            work = bundle / 'inputs' / task_id / 'executor'
            ep = json.loads((work / 'episode.json').read_text())
            self.assertEqual(ep['task_id'], task_id)
            self.assertEqual(ep['evaluator']['problem'], task_id)
            self.assertEqual(ep['executor_budget_seconds'], 86400)
            self.assertTrue(ep['task_skill_present'])
            ref_name = task_id.removesuffix('_v2') + '_py'
            for name in ep['files']:
                self.assertNotIn('artifact/', name)
                self.assertNotIn('suboptimal/', name)
                self.assertNotIn('conv2d_py/', name)
                self.assertNotIn('histogram_py/', name)
                if name.startswith('ref/') and name.count('/') > 1:
                    self.assertEqual(name.split('/')[1], ref_name)
            self.assertEqual(runner.digest(work / 'task-skill/SKILL.md'), policy['skill_files']['SKILL.md'])
        # A changed public scorer or Skill must be rejected before any model call.
        work = bundle / 'inputs/grayscale_v2/executor'
        (work / 'tools/bench.py').write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Frozen suite input changed'):
            runner.verify_bundle(bundle, policy)
        with self.assertRaises(FileExistsError):
            prepare.prepare(bundle)

    def test_executor_attempt_is_exclusively_claimed(self):
        runner = load('operator_suite')
        path = self.root / 'task/attempt.json'
        runner.claim_executor(path)
        with self.assertRaises(FileExistsError):
            runner.claim_executor(path)
        self.assertEqual(json.loads(path.read_text())['executor_sessions_max'], 1)

    def test_code_cannot_change_after_freeze(self):
        runner = load('operator_suite')
        work = self.root / 'executor'
        work.mkdir()
        source = work / 'submission.py'
        source.write_text('original', encoding='utf-8')
        def save(path, value):
            path.write_text(json.dumps(value), encoding='utf-8')
        frozen = self.root / 'freeze.json'
        first = runner.freeze_submission(work, frozen, save)
        self.assertEqual(runner.freeze_submission(work, frozen, save), first)
        source.write_text('different candidate', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed after executor exit'):
            runner.freeze_submission(work, frozen, save)
