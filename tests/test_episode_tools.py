"""CPU checks for experimental separation and score acceptance, not GPU speed."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "example2skill" / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load("prepare_episode")
bench = load("bench")


class EpisodeIsolationTests(unittest.TestCase):
    def setUp(self):
        self.anchor = (ROOT / ".test-work").resolve()
        self.work = self.anchor / uuid.uuid4().hex
        self.work.mkdir(parents=True)
        self.src = self.work / "source"
        self.src.mkdir()
        (self.src / "teacher.py").write_text("SECRET_OPTIMIZED_ANSWER", encoding="utf-8")
        (self.src / "task.py").write_text("PUBLIC_SCHEMA", encoding="utf-8")
        self.manifest = {"schema_version": 1, "task_id": "demo", "task_family": "demo family",
                         "executor_budget_seconds": 86400, "files": [
                             {"source": "teacher.py", "dest": "artifact/answer.py", "audience": "author"},
                             {"source": "task.py", "dest": "task.py", "audience": "both"}]}
        self.path = self.work / "manifest.json"

    def tearDown(self):
        target = self.work.resolve()
        if target.parent != self.anchor or not target.is_relative_to(ROOT):
            raise RuntimeError("Unsafe test cleanup target")
        shutil.rmtree(target)
        if self.anchor.exists() and not any(self.anchor.iterdir()):
            self.anchor.rmdir()

    def run_prepare(self, role="executor", name="output", **kwargs):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        return prepare.prepare(self.path, self.src, self.work / name, role, **kwargs)

    def test_reconstructed_input_is_used_and_hashed_without_author_notes(self):
        request = self.work / "executor-task.md"
        request.write_text("Compute the requested operator with the public schema.", encoding="utf-8")
        (self.work / "inferred-task.md").write_text("PRIVATE_AUTHOR_ANALYSIS", encoding="utf-8")
        metadata = self.run_prepare(task_input=request)
        output = self.work / "output"
        self.assertEqual((output / "task-input.md").read_bytes(), request.read_bytes())
        self.assertEqual(metadata["task_input_kind"], "reconstructed")
        self.assertEqual(metadata["files"]["task-input.md"], prepare.digest(request))
        self.assertIn("Read task-input.md", (output / "TASK.md").read_text(encoding="utf-8"))
        self.assertFalse((output / "inferred-task.md").exists())
        self.assertFalse((output / "artifact").exists())

    def test_author_cannot_receive_executor_input_option(self):
        request = self.work / "executor-task.md"
        request.write_text("Request", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_prepare(role="author", task_input=request)

    def test_empty_reconstructed_input_rejected(self):
        request = self.work / "executor-task.md"
        request.write_text("  \n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_prepare(task_input=request)
        self.assertFalse((self.work / "output").exists())

    def test_executor_has_no_teacher_bytes_or_teacher_inventory(self):
        self.run_prepare()
        for path in (self.work / "output").rglob("*"):
            if path.is_file():
                self.assertNotIn(b"SECRET_OPTIMIZED_ANSWER", path.read_bytes())
        metadata = (self.work / "output" / "episode.json").read_text(encoding="utf-8")
        self.assertNotIn("teacher.py", metadata)
        self.assertFalse((self.work / "output/artifact").exists())

    def test_author_receives_example(self):
        self.run_prepare("author")
        self.assertEqual((self.work / "output/artifact/answer.py").read_text(), "SECRET_OPTIMIZED_ANSWER")

    def test_excluded_answer_need_not_be_readable_or_exist(self):
        (self.src / "teacher.py").unlink()
        self.run_prepare()

    def test_no_overwrite(self):
        self.run_prepare()
        with self.assertRaises(FileExistsError):
            self.run_prepare()

    def test_path_escape_rejected_before_output_creation(self):
        for bad in ("../outside", "/absolute", "C:/absolute", "a/../b", "a\\b"):
            with self.subTest(path=bad):
                self.manifest["files"][1]["dest"] = bad
                with self.assertRaises(ValueError):
                    self.run_prepare()
                self.assertFalse((self.work / "output").exists())

    def test_source_escape_rejected(self):
        self.manifest["files"][1]["source"] = "../manifest.json"
        with self.assertRaises(ValueError):
            self.run_prepare()

    def test_case_insensitive_duplicate_rejected(self):
        self.manifest["files"].append({"source": "task.py", "dest": "TASK.PY", "audience": "both"})
        with self.assertRaises(ValueError):
            self.run_prepare()

    def test_input_tampering_detected(self):
        metadata = self.run_prepare()
        output = (self.work / "output").resolve()
        bench.verify_inputs(output, metadata)
        (output / "task.py").write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            bench.verify_inputs(output, metadata)

    def test_real_bundle_has_transitive_scorer_dependencies(self):
        manifest = ROOT / "experiments/gpu/manifests/train-conv2d.json"
        out = self.work / "integration"
        prepare.prepare(manifest, ROOT, out, "executor")
        # Imports must succeed without torch, before any GPU call. This catches
        # __init__.py's transitive dependency on config.py in a stripped bundle.
        code = (
            "import sys; sys.path.insert(0, 'scorer'); "
            "from gpumode_scorer.eval_runner import run_eval; "
            "from gpumode_scorer.problems import load_problem; "
            "from gpumode_scorer.precheck import check_file; "
            "assert load_problem('conv2d_v2', 'ref').tests"
        )
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code],
                                cwd=out, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


def successful_run():
    return {"mode": "leaderboard", "stages": [
        {"mode": mode, "rc": 0, "check": "pass", "timed_out": False,
         "kv": {"benchmark-count": "1", "benchmark.0.mean": "25000"}}
        for mode in ["test", "benchmark", "leaderboard"]]}


class StrictScoreTests(unittest.TestCase):
    def test_complete_pipeline_converts_ns_to_us(self):
        self.assertEqual(bench.accepted_score(successful_run()), 25.0)

    def test_partial_pipeline_cannot_use_benchmark_score(self):
        run = successful_run()
        run["stages"].pop()
        with self.assertRaises(ValueError):
            bench.accepted_score(run)

    def test_failed_or_timed_out_stage_never_scores(self):
        for update in ({"rc": 112}, {"check": "fail"}, {"timed_out": True}):
            for i in range(3):
                run = successful_run()
                run["stages"][i].update(update)
                with self.subTest(update=update, stage=i), self.assertRaises(ValueError):
                    bench.accepted_score(run)

    def test_bad_latency_rejected(self):
        for value in ("nan", "inf", "0", "-2", "invalid"):
            run = successful_run()
            run["stages"][-1]["kv"]["benchmark.0.mean"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                bench.accepted_score(run)

    def test_all_rows_and_benchmark_only_not_platform_score(self):
        run = successful_run()
        run["stages"][-1]["kv"]["benchmark-count"] = "2"
        with self.assertRaises(ValueError):
            bench.accepted_score(run)
        run = successful_run()
        run["mode"] = "benchmark"
        with self.assertRaises(ValueError):
            bench.accepted_score(run)


if __name__ == "__main__":
    unittest.main()
