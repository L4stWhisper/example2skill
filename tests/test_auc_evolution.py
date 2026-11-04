"""Metric boundaries and coordinator-owned measurements; no GPU required."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/gpu/lab'))
from auc_metrics import summarize, verified_latency
from auc_service import EvaluationService


def report(digest, latency=.01):
    return {'status': 'passed', 'requested_repeats': 1, 'submission_sha256': digest,
            'median_us': latency*1e6, 'runs': [{'mode': 'leaderboard', 'stages': [
                {'mode': mode, 'rc': 0, 'check': 'pass', 'kv': {'benchmark-count': '1', 'benchmark.0.mean': latency*1e9}}
                for mode in ('test','benchmark','leaderboard')]}]}


class Metrics(unittest.TestCase):
    def test_step_area_uses_completion_and_fixed_horizon(self):
        a=summarize(1,[{'completed_s':2,'status':'passed','latency_s':.5},
                       {'completed_s':4,'status':'passed','latency_s':.2}],10)
        self.assertAlmostEqual(a['auc_s2'],4.2)
        self.assertAlmostEqual(a['normalized_auc'],.42)

    def test_failure_slower_candidate_and_late_result_do_not_improve(self):
        a=summarize(1,[{'completed_s':1,'status':'failed'},
                       {'completed_s':2,'status':'passed','latency_s':2},
                       {'completed_s':11,'status':'passed','latency_s':.001}],10)
        self.assertEqual(a['normalized_auc'],1)
        self.assertIsNone(a['first_improvement_s'])

    def test_exact_deadline_includes_zero_area_final_record(self):
        a=summarize(1,[{'completed_s':10,'status':'passed','latency_s':.1}],10)
        self.assertEqual(a['normalized_auc'],1)
        self.assertEqual(a['final_best_latency_s'],.1)

    def test_normalized_auc_independent_of_latency_units(self):
        a=summarize(1,[{'completed_s':2,'status':'passed','latency_s':.5}],10)
        b=summarize(.001,[{'completed_s':2,'status':'passed','latency_s':.0005}],10)
        self.assertAlmostEqual(a['normalized_auc'],b['normalized_auc'])
        self.assertAlmostEqual(a['auc_s2']/b['auc_s2'],1000)

    def test_nonfinite_latency_rejected(self):
        for value in (float('nan'),float('inf'),-1,0,True):
            with self.assertRaises(ValueError): summarize(value,[],10)

    def test_partial_pipeline_or_forged_summary_rejected(self):
        r=report('hash');r['runs'][0]['stages'].pop(0)
        with self.assertRaises(ValueError): verified_latency(r)
        r=report('hash');r['median_us']=1
        with self.assertRaises(ValueError): verified_latency(r)


class Service(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.work=self.root/'executor';self.work.mkdir()
        (self.work/'submission.py').write_text('def custom_kernel(data): return data\n')
        self.clock=self.root/'clock.json'
        self.clock.write_text(json.dumps({'monotonic_start':time.monotonic()}))
        def save(p,v): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
        def evaluate(code,attempt,seconds):
            import hashlib
            return report(hashlib.sha256(code.read_bytes()).hexdigest())
        self.service=EvaluationService(self.work,self.root/'private-ledger',self.clock,1,evaluate,save,10)

    def tearDown(self):
        self.service.server.server_close();self.temp.cleanup()

    def test_measured_event_and_source_snapshot(self):
        r=self.service.measure('submission.py')
        self.assertEqual(r['status'],'passed')
        self.assertGreaterEqual(r['completed_s'],0)
        self.assertEqual(len(self.service.events),1)
        snapshot=self.root/'private-ledger/attempts'/r['attempt_id']/'submission.py'
        self.assertEqual(snapshot.read_bytes(),(self.work/'submission.py').read_bytes())

    def test_outside_path_and_expired_budget_rejected(self):
        with self.assertRaises(ValueError):self.service.measure('../clock.json')
        self.clock.write_text(json.dumps({'monotonic_start':time.monotonic()-11}))
        with self.assertRaises(ValueError):self.service.measure('submission.py')

    def test_fake_source_hash_cannot_update_curve(self):
        self.service.evaluate=lambda *args:report('different-source')
        self.service.measure('submission.py')
        self.assertEqual(self.service.events[0]['status'],'failed')

    def test_evaluation_finishing_after_deadline_does_not_update_auc(self):
        import hashlib
        self.service.budget_s=.05
        self.clock.write_text(json.dumps({'monotonic_start':time.monotonic()}))
        def delayed(code,*args):
            time.sleep(.1)
            return report(hashlib.sha256(code.read_bytes()).hexdigest())
        self.service.evaluate=delayed
        self.service.measure('submission.py')
        a=json.loads((self.service.output/'auc.json').read_text())
        self.assertEqual(a['normalized_auc'],1)
        self.assertFalse(a['attempts'][0]['counted'])

    def test_client_cannot_choose_its_timestamp_or_score(self):
        self.service.start()
        try:
            body=json.dumps({'submission':'submission.py','completed_s':0,'latency_s':1e-12}).encode()
            with urllib.request.urlopen(urllib.request.Request(self.service.url,data=body),timeout=5) as response:
                r=json.load(response)
            self.assertEqual(r['median_us'],10000)
            self.assertGreater(r['completed_s'],0)
        finally:self.service.close()


class Export(unittest.TestCase):
    def test_report_and_figures_from_explicit_synthetic_test_fixture(self):
        from export_auc_results import export
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def write(name,value):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(value) if not isinstance(value,str) else value,encoding='utf-8')
            a=summarize(.01,[{'completed_s':120,'status':'passed','latency_s':.005}],3600)
            r={'task_id':'synthetic_unit_test','auc':a,'accepted_final_latency_s':.005}
            write('results.json',{'training':[r],'tests':[dict(r,task_id=f'synthetic_test_{i}') for i in range(7)]})
            write('protocol-freeze.json',{'rounds':3})
            write('author-input/meta-skill/SKILL.md','# 元 Skill（测试夹具）')
            write('training/round-00/author/changes.json',{'synthetic_fixture':True})
            write('frozen-skill/gpu-kernel-opt/SKILL.md','# 测试夹具，不是实际模型产物')
            export(root)
            text=(root/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('测试夹具',text)
            for name in ('training.png','training.svg','tests-normalized.png','tests-normalized.svg'):
                self.assertGreater((root/'figures'/name).stat().st_size,100)
            self.assertEqual(len((root/'metrics.csv').read_text(encoding='utf-8-sig').splitlines()),9)


class BudgetOrdering(unittest.TestCase):
    def test_reference_is_measured_before_full_executor_budget(self):
        import hashlib
        from types import SimpleNamespace
        from unittest.mock import patch
        import auc_runner
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            public=root/'inputs/conv2d_v2';public.mkdir(parents=True)
            (public/'tools').mkdir()
            (public/'episode.json').write_text(json.dumps({'files':{}}))
            (root/'auc_client.py').write_text('# synthetic test client')
            skill=root/'skill';skill.mkdir();(skill/'SKILL.md').write_text('# synthetic test skill')
            sequence=[]
            def save(p,v):
                p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
            def score(loop,public,source,attempt,seconds):
                sequence.append(('score',attempt.name,seconds))
                return report(hashlib.sha256(source.read_bytes()).hexdigest())
            def container(*args,**kwargs):
                self.assertEqual(sequence,[('score','reference-eval',700)])
                self.assertEqual(kwargs['seconds'],3600)
                self.assertTrue(loop.C['require_full_window'])
                self.assertTrue(loop.C['auc_clock_file'].endswith('budget-clock.json'))
                self.assertIn('continuous optimization search window', (root/'execution/executor/TASK.md').read_text())
                baseline=json.loads((root/'execution/executor/tools/reference-baseline.json').read_text())
                self.assertTrue(baseline['measured_before_executor_budget'])
                self.assertEqual(baseline['latency_s'],.01)
                self.assertIn('not benchmark, optimize, or profile', (root/'execution/executor/TASK.md').read_text())
                self.assertEqual(loop.C['executor_command_limits']['max_ms'],300000)
                episode=json.loads((root/'execution/executor/episode.json').read_text())
                self.assertIn('tools/reference-baseline.json',episode['files'])
                sequence.append(('executor',kwargs['seconds']))
                save(root/'execution/runs/executor/receipt.json',
                     {'status':'budget_exhausted','cleanup_rc':0})
                raise RuntimeError('Normal fixed deadline termination')
            loop=SimpleNamespace(C={},save=save,container=container,
                bench=SimpleNamespace(verify_inputs=lambda *args:None),
                sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(),
                skill_hashes=lambda p:{'SKILL.md':hashlib.sha256((p/'SKILL.md').read_bytes()).hexdigest()})
            policy={'training_task':'conv2d_v2','executor_seconds':3600,'evaluation_seconds':700,
                    'require_full_window':True,'reference_precomputed_handoff':True,
                    'executor_command_limits':{'default_ms':120000,'max_ms':300000}}
            with patch.object(auc_runner,'scorer',side_effect=score):
                result=auc_runner.execute(loop,root,policy,'conv2d_v2',root/'execution',skill)
            self.assertEqual(sequence[-1],('score','final-acceptance',700))
            self.assertEqual(result['auc']['budget_s'],3600)
            self.assertEqual(result['auc']['normalized_auc'],1)
            self.assertEqual(loop.C,{})


if __name__=='__main__':unittest.main()
