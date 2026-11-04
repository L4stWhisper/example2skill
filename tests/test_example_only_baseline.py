import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from research_author import author_request
from prepare_cumulative_experiment import build
from hardware_control import violations,guard
from search_contract import search_contract


class BaselineInputsTests(unittest.TestCase):
    def test_exemplar_kept_meta_absent_and_feedback_enabled(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            hardware=root/'hardware.json'
            hardware.write_text(json.dumps({'passed':True,'sm_clock_mhz':600,'memory_clock_mhz':1593}))
            fixed=root/'fixed'
            for repeat in range(2):
                source=ROOT/f'reports/example2skill-ablation-20261023/05_evidence/runtime_records/with_example/S01/repeat-{repeat:02d}/reference-eval/score.json'
                target=fixed/f'repeat-{repeat:02d}/evaluation/score.json'
                target.parent.mkdir(parents=True);target.write_bytes(source.read_bytes())
            fake={'image':'image','image_id':'id'}
            with patch('prepare_cumulative_experiment.require_runtime_acceptance',return_value=fake):
                policy=build(root/'bundle',example_only=True,hardware_receipt=hardware,fixed_reference_dir=fixed)
            bundle=root/'bundle';author=bundle/'author-template';executor=bundle/'inputs/conv2d_v2'
            self.assertEqual(policy['arm'],'example_only')
            self.assertFalse(policy['meta_skill_visible'])
            self.assertTrue(policy['artifact_visible'])
            self.assertFalse((author/'meta-skill').exists())
            self.assertFalse((executor/'artifact').exists())
            self.assertTrue((author/'artifact/submission.py').is_file())
            self.assertFalse(any('meta-skill/' in name for name in policy['files']))
            self.assertNotIn('meta-skill',(author/'TASK.md').read_text())
            self.assertEqual(policy['stages'],8)
            self.assertEqual(policy['executor_seconds'],7200)
            self.assertEqual(policy['selection'],'final_stage_8')
            self.assertIn('stage 1/8',(author/'TASK.md').read_text())
            self.assertIn('7200-second',(author/'TASK.md').read_text())
            self.assertNotIn('3600',(author/'TASK.md').read_text())
            self.assertEqual(policy['executor_repeats_per_stage'],2)
            self.assertEqual(policy['planned_sm_clock_mhz'],600)
            self.assertIn('all_previous_same_chain',policy['history'])
            self.assertEqual(len(policy['fixed_references']),2)
            for name,digest in policy['files'].items():
                self.assertEqual(hashlib.sha256((bundle/name).read_bytes()).hexdigest(),digest)

    def test_prompt_uses_same_example_and_own_history_without_meta(self):
        request=author_request('example_only',3)
        self.assertIn('artifact/submission.py',request)
        self.assertIn('earlier Skills, all repeated training results',request)
        self.assertNotIn('meta-skill',request)

    def test_stage_eight_prompt_and_search_contract_use_two_hour_budget(self):
        request=author_request('example_only',8,8,7200)
        self.assertIn('stage 8/8',request)
        self.assertIn('7200-second',request)
        self.assertNotIn('3600',request)
        self.assertIn('7200s',search_contract(7200))
        self.assertNotIn('3600',search_contract(7200))

    def test_thermal_or_loaded_clock_mismatch_rejected(self):
        rows=[dict(index=i,sw_thermal=False,hw_thermal=False,temperature_gpu=65,
                   temperature_memory=75,utilization=90,sm_mhz=600,memory_mhz=1593,power_limit_w=400) for i in range(2)]
        self.assertEqual(violations(rows,600,1593),[])
        rows[1]['sm_mhz']=540
        self.assertTrue(any('frequency deviated' in x for x in violations(rows,600,1593)))
        rows[1]['sm_mhz']=600;rows[0]['sw_thermal']=True
        self.assertTrue(any('thermal throttling' in x for x in violations(rows,600,1593)))

    def test_monitor_failure_stops_only_its_experiment_and_marks_invalid(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch('hardware_control._guard',side_effect=RuntimeError('query failed')),patch('hardware_control.subprocess.run') as stop:
                with self.assertRaises(RuntimeError):guard(root,'e2s-this-baseline')
            self.assertEqual(stop.call_args.args[0],['docker','stop','-t','10','e2s-this-baseline'])
            state=json.loads((root/'status.json').read_text())
            self.assertEqual(state['phase'],'blocked_hardware')
            self.assertTrue(state['affected_stage_not_valid_for_primary_analysis'])

    def test_method_matches_baseline_inputs_and_only_adds_author_meta_skill(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);hardware=root/'hardware.json'
            hardware.write_text(json.dumps({'passed':True,'sm_clock_mhz':300,'memory_clock_mhz':1593}))
            fixed=root/'fixed'
            for repeat in range(2):
                source=ROOT/f'outputs/gpu/baseline-runtime-20261023-r2/downloaded/repeat-{repeat:02d}/evaluation/score.json'
                target=fixed/f'repeat-{repeat:02d}/evaluation/score.json';target.parent.mkdir(parents=True);target.write_bytes(source.read_bytes())
            meta=ROOT/'experiments/gpu/method_candidates/algorithm-first-v1/example2skill'
            with patch('prepare_cumulative_experiment.require_runtime_acceptance',return_value={'image':'image','image_id':'id'}):
                a=build(root/'baseline',example_only=True,hardware_receipt=hardware,fixed_reference_dir=fixed)
                b=build(root/'method',method_skill=meta,hardware_receipt=hardware,fixed_reference_dir=fixed)
            for key in ['stages','executor_seconds','executor_repeats_per_stage','models','fixed_references','planned_sm_clock_mhz']:
                self.assertEqual(a[key],b[key],key)
            self.assertEqual(b['arm'],'example2skill');self.assertTrue(b['meta_skill_visible'])
            self.assertEqual(b['matched_protocol'],'8x2x7200')
            for p in (root/'baseline/inputs').rglob('*'):
                if p.is_file():self.assertEqual(p.read_bytes(),(root/'method/inputs'/p.relative_to(root/'baseline/inputs')).read_bytes())
            self.assertEqual((root/'baseline/author-template/artifact/submission.py').read_bytes(),(root/'method/author-template/artifact/submission.py').read_bytes())
            self.assertFalse((root/'baseline/author-template/meta-skill').exists())
            self.assertEqual((root/'method/author-template/meta-skill/SKILL.md').read_bytes(),(meta/'SKILL.md').read_bytes())
            task_a=(root/'baseline/author-template/TASK.md').read_text()
            task_b=(root/'method/author-template/TASK.md').read_text().replace('Use meta-skill/SKILL.md to guide your work.\n','')
            self.assertEqual(task_a,task_b)


if __name__=='__main__':unittest.main()
