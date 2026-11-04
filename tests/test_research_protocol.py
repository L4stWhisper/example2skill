import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/gpu/lab'))
from auc_metrics import summarize
from research_metrics import objective_metrics,repeat_statistics
from training_history import collect_history
from research_author import prepare_author
from prepare_research_plan import build_plan


class ResearchMetricsTests(unittest.TestCase):
    def summary(self):return summarize(1,[{'completed_s':2,'status':'passed','latency_s':.01}],10)

    def test_exact_log_integral_and_final_weight(self):
        m=objective_metrics(self.summary())
        self.assertAlmostEqual(m['mean_log_latency_ratio'],.8*math.log(.01))
        self.assertAlmostEqual(m['combined_log_objective'],.9*math.log(.01))

    def test_log_search_clock_emphasizes_early_bad_segment(self):
        s=self.summary();a=objective_metrics(s);b=objective_metrics(s,clock='log-time',tau_s=1)
        c=objective_metrics(s,clock='late-quadratic')
        self.assertGreater(b['weighted_normalized_linear_auc'],a['weighted_normalized_linear_auc'])
        self.assertLess(c['weighted_normalized_linear_auc'],a['weighted_normalized_linear_auc'])

    def test_latency_units_do_not_change_scores(self):
        a=objective_metrics(self.summary())
        b=objective_metrics(summarize(.001,[{'completed_s':2,'status':'passed','latency_s':.00001}],10))
        self.assertAlmostEqual(a['combined_log_objective'],b['combined_log_objective'])

    def test_no_record_is_zero_log_score_and_one_ratio(self):
        m=objective_metrics(summarize(1,[],10))
        self.assertEqual(m['combined_log_objective'],0)
        self.assertEqual(m['combined_geometric_latency_ratio'],1)

    def test_backfill_and_late_candidate_cannot_improve_causal_metric(self):
        s=summarize(1,[{'completed_s':11,'status':'passed','latency_s':.0001}],10)
        self.assertEqual(objective_metrics(s)['combined_log_objective'],0)
        s['curve'][0]['latency_s']=.001
        with self.assertRaisesRegex(ValueError,'backfilled'):objective_metrics(s)

    def test_descriptive_statistics_not_best_of_n(self):
        stats=repeat_statistics([1,2,3,4,100])
        self.assertEqual(stats['median'],3);self.assertEqual(stats['mean'],22)
        self.assertEqual(stats['iqr'],2)
        self.assertIsNone(repeat_statistics([1])['sample_stdev'])


class HistoryTests(unittest.TestCase):
    def fixture(self,root,arm='example2skill',task='conv2d_v2'):
        stage=root/'round-00';skill=stage/'author/generated/gpu-kernel-opt';skill.mkdir(parents=True)
        (skill/'SKILL.md').write_text('prior real Skill')
        (stage/'stage.json').write_text(json.dumps({'arm':arm,'task_id':task}))
        exe=stage/'executions/repeat-00';exe.mkdir(parents=True)
        (exe/'result.json').write_text(json.dumps({'task_id':task,'status':'passed'}))
        secret=stage/'runs/state';secret.mkdir(parents=True);(secret/'private.log').write_text('PRIVATE_SENTINEL')
        return stage

    def test_all_previous_training_only_and_hashes(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.fixture(root/'training');dest=root/'history'
            m=collect_history(root/'training',1,dest,'example2skill','conv2d_v2',1)
            self.assertEqual(len(m['files']),3)
            self.assertFalse(any('PRIVATE_SENTINEL' in p.read_text() for p in dest.rglob('*') if p.is_file()))
            self.assertTrue((dest/'round-00/skill/SKILL.md').exists())

    def test_cross_arm_and_holdout_fail_before_copy(self):
        for arm,task in [('example_only','conv2d_v2'),('example2skill','histogram_v2')]:
            with self.subTest(arm=arm,task=task),tempfile.TemporaryDirectory() as t:
                root=Path(t);self.fixture(root/'training',arm,task)
                with self.assertRaises(ValueError):collect_history(root/'training',1,root/'history','example2skill','conv2d_v2',1)
                self.assertFalse((root/'history').exists())

    def test_missing_repeat_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.fixture(root/'training')
            with self.assertRaises(FileNotFoundError):collect_history(root/'training',1,root/'history','example2skill','conv2d_v2',2)


class ControlledInputsTests(unittest.TestCase):
    def test_control_gets_same_example_but_no_meta_skill(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);manifest=ROOT/'experiments/gpu/manifests/train-conv2d.json'
            for arm in ('example2skill','example_only'):
                out=root/arm;prepare_author(manifest,out,arm)
                self.assertEqual((out/'meta-skill').exists(),arm=='example2skill')
                ep=json.loads((out/'episode.json').read_text())
                for name,digest in ep['files'].items():
                    self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),digest)
            self.assertEqual((root/'example2skill/artifact/submission.py').read_bytes(),
                             (root/'example_only/artifact/submission.py').read_bytes())
            self.assertNotIn('meta-skill',(root/'example_only/TASK.md').read_text())

    def test_plan_is_five_stages_repeated_and_not_executable(self):
        plan=build_plan()
        self.assertFalse(plan['execution_enabled']);self.assertEqual(plan['stages'],5)
        self.assertEqual(plan['executor_repeats_per_stage'],5)
        self.assertEqual(plan['estimated_executor_gpu_hours_before_holdout'],60)
        self.assertEqual(len([j for j in plan['jobs'] if j['phase']=='train']),50)
        last=next(j for j in plan['jobs'] if j['id']=='chain-00-example_only-stage-05-author')
        self.assertFalse(last['meta_skill_visible']);self.assertEqual(len(last['depends_on']),5)


if __name__=='__main__':unittest.main()
