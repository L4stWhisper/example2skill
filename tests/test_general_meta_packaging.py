"""Exercise non-code packaging and answer boundaries without model/GPU calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SKILL=ROOT/'experiments/gpu/method_candidates/algorithm-first-v1/example2skill'
spec=importlib.util.spec_from_file_location('general_meta_prepare',SKILL/'scripts/prepare_episode.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class GeneralMetaPackagingTests(unittest.TestCase):
    def fixture(self,root,budget=600):
        (root/'example.md').write_text('AUTHOR_ONLY_FINAL_REPORT_SENTINEL',encoding='utf-8')
        (root/'brief.md').write_text('Write a report from the supplied facts for a technical audience.',encoding='utf-8')
        data={'schema_version':1,'task_id':'research-report','task_family':'Evidence-grounded report writing',
              'skill_name':'evidence-report-writing','deliverable':'report.md','executor_budget_seconds':budget,
              'quality_contract':{'hard_constraints':['No invented findings'],'dimensions':['evidence','structure'],
                                  'evaluation':'independent rubric; no scalar reference'},
              'files':[{'source':'example.md','dest':'artifact/paper.md','audience':'author'},
                       {'source':'brief.md','dest':'brief.md','audience':'both'}]}
        p=root/'manifest.json';p.write_text(json.dumps(data),encoding='utf-8');return p

    def test_writing_task_uses_actual_artifact_and_output_without_gpu_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=self.fixture(root)
            out=root/'author';ep=module.prepare(manifest,root,out,'author',meta_skill=SKILL)
            task=(out/'TASK.md').read_text(encoding='utf-8')
            self.assertIn('artifact/paper.md',task)
            self.assertIn('generated/evidence-report-writing/SKILL.md',task)
            self.assertNotIn('submission.py',task)
            self.assertNotIn('GPU',task)
            self.assertEqual(ep['quality_contract']['evaluation'],'independent rubric; no scalar reference')
            for name,digest in ep['files'].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),digest)

    def test_executor_does_not_receive_example_meta_or_author_only_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=self.fixture(root);out=root/'executor'
            ep=module.prepare(manifest,root,out,'executor')
            self.assertFalse((out/'artifact').exists())
            self.assertFalse((out/'meta-skill').exists())
            self.assertFalse(ep['meta_skill_present'])
            for p in out.rglob('*'):
                if p.is_file():
                    text=p.read_text(encoding='utf-8')
                    self.assertNotIn('AUTHOR_ONLY_FINAL_REPORT_SENTINEL',text)
                    self.assertNotIn('artifact/paper.md',text)
                    self.assertNotIn('assigned GPU',text)

    def test_baseline_author_has_example_without_meta_instruction(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=self.fixture(root);out=root/'baseline'
            module.prepare(manifest,root,out,'author')
            self.assertTrue((out/'artifact/paper.md').exists())
            self.assertNotIn('meta-skill',(out/'TASK.md').read_text())

    def test_budget_is_host_supplied_not_limited_to_gpu_24h_convention(self):
        for budget in [None,172800]:
            with self.subTest(budget=budget),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);p=self.fixture(root,budget)
                ep=module.prepare(p,root,root/'output','executor')
                self.assertEqual(ep['executor_budget_seconds'],budget)
        for budget in [True,-1,0]:
            with self.subTest(budget=budget),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);p=self.fixture(root,budget)
                with self.assertRaises(ValueError):module.prepare(p,root,root/'output','executor')
                self.assertFalse((root/'output').exists())

    def test_skill_name_cannot_escape_generated_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=self.fixture(root);data=json.loads(p.read_text());data['skill_name']='../escape'
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):module.prepare(p,root,root/'output','author')
            self.assertFalse((root/'output').exists())

    def test_answer_role_boundary_and_existing_directory_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=self.fixture(root)
            with self.assertRaises(ValueError):module.prepare(p,root,root/'wrong','executor',meta_skill=SKILL)
            out=root/'existing';out.mkdir()
            with self.assertRaises(FileExistsError):module.prepare(p,root,out,'executor')


if __name__=='__main__':unittest.main()
