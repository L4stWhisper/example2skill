#!/usr/bin/env python3
"""Strict local GPU MODE snapshot adapter. Run on the GPU Linux host."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root) or Path(value).is_absolute():
        raise ValueError(f"Path outside episode: {value}")
    return path


def verify_inputs(root, episode):
    for name, expected in episode["files"].items():
        path = inside(root, name)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Episode input changed or missing: {name}")


def accepted_score(run: dict) -> float:
    """Refuse partial pipelines, stale KV data, failed checks, NaNs and --all."""
    if run.get("mode") != "leaderboard":
        raise ValueError("Not a leaderboard run")
    stages = run.get("stages", [])
    if [s.get("mode") for s in stages] != ["test", "benchmark", "leaderboard"]:
        raise ValueError("Incomplete leaderboard pipeline")
    for stage in stages:
        if stage.get("check") != "pass" or stage.get("rc") != 0 or stage.get("timed_out"):
            raise ValueError(f"Failed stage: {stage.get('mode')}")
    kv = stages[-1].get("kv", {})
    if str(kv.get("benchmark-count")) != "1":
        raise ValueError("Expected exactly one ranked row")
    value = float(kv["benchmark.0.mean"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid ranked latency")
    return value / 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    # The scorer's driver sets CUDA_VISIBLE_DEVICES from this argument. Preserve
    # the coordinator's physical UUID rather than resetting both workers to 0.
    parser.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--secret-seed", default=None, help="Synthetic seed probe, not the platform secret dataset")
    args = parser.parse_args()
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if assigned.startswith("GPU-") and args.device != assigned:
        parser.error("--device must match the coordinator-assigned GPU UUID")
    if not 1 <= args.repeat <= 100:
        parser.error("--repeat must be in 1..100")
    output = args.output.resolve()
    if output.exists():
        parser.error("--output already exists; use a new evidence path")
    root = args.episode.resolve(strict=True)
    submission = args.submission.resolve(strict=True)
    episode = json.loads((root / "episode.json").read_text(encoding="utf-8"))
    verify_inputs(root, episode)
    started = time.monotonic()
    report = {
        "schema_version": 1, "task_id": episode["task_id"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "episode_sha256": sha(root / "episode.json"),
        "submission_sha256": sha(submission), "device": args.device,
        "requested_repeats": args.repeat, "runs": [], "samples_us": [],
        "status": "failed", "platform_submission": False,
        "synthetic_secret_seed": args.secret_seed,
        "environment": {"python": sys.version, "platform": platform.platform()},
    }
    try:
        if episode.get("adapter") != "gpumode":
            raise ValueError("This adapter only supports gpumode")
        if os.name != "posix":
            raise RuntimeError("Official driver requires POSIX pass_fds; run this episode on GPU Linux")
        evaluator = episode["evaluator"]
        scorer_root = inside(root, evaluator["scorer_root"])
        ref_root = inside(root, evaluator["ref_root"])
        sys.path.insert(0, str(scorer_root))
        from gpumode_scorer.precheck import check_file, is_acceptable
        from gpumode_scorer.problems import load_problem
        from gpumode_scorer.eval_runner import run_eval

        findings = check_file(submission)
        report["precheck"] = [f.__dict__ for f in findings]
        if not is_acceptable(findings):
            raise RuntimeError("Static precheck rejected submission")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        observed_uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
        if args.device.startswith("GPU-") and observed_uuid != args.device:
            raise RuntimeError(f"GPU affinity mismatch: requested {args.device}, observed {observed_uuid}")
        report["environment"].update(torch=torch.__version__, cuda=torch.version.cuda,
                                     cudnn=torch.backends.cudnn.version(),
                                     assigned_gpu_uuid=args.device, observed_gpu_uuid=observed_uuid)
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,clocks.sm,clocks.mem,utilization.gpu", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=15)
            report["environment"]["nvidia_smi"] = smi.stdout.strip()
            report["environment"]["nvidia_smi_rc"] = smi.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["environment"]["nvidia_smi_error"] = str(exc)
        try:
            import triton
            report["environment"]["triton"] = triton.__version__
        except ImportError:
            report["environment"]["triton"] = None
        problem = load_problem(evaluator["problem"], ref_root)
        report["ranked_spec"] = problem.ranked_spec
        for i in range(args.repeat):
            verify_inputs(root, episode)
            if sha(submission) != report["submission_sha256"]:
                raise ValueError("Submission changed during evaluation")
            result = run_eval(problem, submission, mode="leaderboard", device=args.device,
                              secret_seed=args.secret_seed, runs_root=root / "runs",
                              python=sys.executable, keep=True, tag=f"{uuid.uuid4().hex}-{i}")
            raw = result.to_dict()
            report["runs"].append(raw)
            report["samples_us"].append(accepted_score(raw))
        verify_inputs(root, episode)
        if sha(submission) != report["submission_sha256"]:
            raise ValueError("Submission changed during evaluation")
        report["status"] = "passed"
        report["median_us"] = statistics.median(report["samples_us"])
        report["min_us"] = min(report["samples_us"])
        report["max_us"] = max(report["samples_us"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["wall_seconds"] = time.monotonic() - started
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(json.dumps({"status": report["status"], "median_us": report.get("median_us"), "output": str(output)}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
