import json
import hashlib
import shutil
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from research_author import author_request
from training_history import collect_history
from test_research_protocol import HistoryTests


class NoExampleArmTests(unittest.TestCase):
    def test_prompt_keeps_meta_but_does_not_request_artifact(self):
        request=author_request('no_example',1)
        self.assertIn('Use meta-skill/SKILL.md',request)
        self.assertIn('No solved example',request)
        self.assertNotIn('artifact/submission.py',request)

    def test_only_own_arm_feedback_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            HistoryTests().fixture(root/'training','no_example')
            manifest=collect_history(root/'training',1,root/'history','no_example','conv2d_v2',1)
            self.assertEqual(manifest['arm'],'no_example')
            with self.assertRaises(ValueError):
                collect_history(root/'training',1,root/'wrong','example2skill','conv2d_v2',1)

    def test_next_stage_receives_all_prior_skills_and_both_repeats(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);training=root/'training'
            first=HistoryTests().fixture(training,'no_example')
            shutil.copytree(first,training/'round-01')
            for index in range(2):
                stage=training/f'round-{index:02d}'
                (stage/'author/generated/gpu-kernel-opt/SKILL.md').write_text(f'Skill {index+1}')
                for repeat in range(2):
                    folder=stage/'executions'/f'repeat-{repeat:02d}'
                    (folder/'final').mkdir(parents=True)
                    (folder/'result.json').write_text(json.dumps({'task_id':'conv2d_v2','repeat':repeat}))
                    (folder/'final/submission.py').write_text(f'# stage {index}, repeat {repeat}')
            history=root/'history'
            manifest=collect_history(training,2,history,'no_example','conv2d_v2',2)
            self.assertEqual(manifest['completed_stages'],2)
            for index in range(2):
                self.assertEqual((history/f'round-{index:02d}/skill/SKILL.md').read_text(),f'Skill {index+1}')
                for repeat in range(2):
                    self.assertTrue((history/f'round-{index:02d}/executions/repeat-{repeat:02d}/final/submission.py').exists())
            for name,digest in manifest['files'].items():
                self.assertEqual(hashlib.sha256((history/name).read_bytes()).hexdigest(),digest)


if __name__=='__main__':unittest.main()
