"""Held-out packaging and freeze checks, without models or GPU execution."""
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


class HeldoutTests(unittest.TestCase):
    def test_public_only_frozen_single_episode(self):
        prepare = load('prepare_holdout')
        runner = load('heldout')
        root = ROOT / '.test-work' / uuid.uuid4().hex
        try:
            policy = prepare.prepare(root / 'bundle')
            runner.verify_bundle(root / 'bundle', policy)
            with self.assertRaisesRegex(RuntimeError, 'Awaiting explicit user review'):
                runner.verify_human_review(root / 'bundle', policy)
            review = root / 'bundle/human-review.json'
            review.write_text(json.dumps({'approved': True, 'skill_files': {}}), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'exact Skill version'):
                runner.verify_human_review(root / 'bundle', policy)
            review.write_text(json.dumps({'approved': True, 'skill_files': policy['skill_files']}), encoding='utf-8')
            runner.verify_human_review(root / 'bundle', policy)
            ep = json.loads((root / 'bundle/executor/episode.json').read_text(encoding='utf-8'))
            self.assertEqual(ep['task_id'], 'histogram_v2')
            self.assertEqual(ep['task_input_kind'], 'public_task_request')
            self.assertEqual(policy['executor_sessions'], 1)
            self.assertEqual(policy['executor_seconds'], 86400)
            self.assertFalse(policy['author_enabled'])
            self.assertFalse(policy['feedback_to_training'])
            for path in ep['files']:
                self.assertNotIn('artifact/', path)
                self.assertNotIn('conv2d_py/', path)
                self.assertNotIn('suboptimal/', path)
            (root / 'bundle/executor/task-skill/SKILL.md').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Frozen bundle changed'):
                runner.verify_bundle(root / 'bundle', policy)
            with self.assertRaises(FileExistsError):
                prepare.prepare(root / 'bundle')
        finally:
            if root.is_relative_to(ROOT / '.test-work'):
                shutil.rmtree(root)
