"""Drive the official ``ref/eval.py`` locally or inside a GPU container.

The runner mirrors ``libkernelbot/run_eval.py``:

* ``leaderboard`` mode = ``test`` (all rows) -> ``benchmark`` (last row) ->
  ``leaderboard`` (last row), aborting as soon as one stage does not report
  ``check: pass``;
* only the *last* ``benchmarks:`` row is used for the scoring stages
  (``ranking_by == "last"``);
* the score is ``leaderboard["benchmark.0.mean"] / 1e9`` seconds.

Execution happens either on this host (``--local``, needs a GPU) or through
``ssh <gpuhost> docker exec <container>`` so the host itself can stay GPU-less.
The scratch workdir always lives on the CFS workspace, which is mounted at the
same absolute path on the GPU host.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

from .problems import Problem

DRIVER = Path(__file__).resolve().parent / "_driver.py"
NS = 1e9


@dataclasses.dataclass
class StageResult:
    mode: str
    rc: int
    timed_out: bool
    wall_s: float
    check: str | None
    kv: dict[str, str]
    stdout: str
    stderr: str
    compile_rc: int | None = None

    @property
    def passed(self) -> bool:
        return self.rc in (0, 112) and self.check == "pass"

    def rows(self) -> list[dict[str, Any]]:
        """One entry per ``benchmark.N`` reported by the evaluator (µs)."""
        out: list[dict[str, Any]] = []
        count = int(float(self.kv.get("benchmark-count", 0) or 0))
        for i in range(count):
            spec = self.kv.get(f"benchmark.{i}.spec")
            if spec is None:
                continue
            row: dict[str, Any] = {"index": i, "spec": spec}
            for field in ("mean", "best", "worst", "std", "err"):
                val = self.kv.get(f"benchmark.{i}.{field}")
                if val is not None:
                    try:
                        row[field] = float(val) / 1e3  # ns -> µs
                    except ValueError:
                        row[field] = val
            runs = self.kv.get(f"benchmark.{i}.runs")
            if runs is not None:
                try:
                    row["runs"] = int(float(runs))
                except ValueError:
                    row["runs"] = runs
            if f"benchmark.{i}.status" in self.kv:
                row["status"] = self.kv[f"benchmark.{i}.status"]
                row["error"] = self.kv.get(f"benchmark.{i}.error")
            out.append(row)
        return out

    def score_seconds(self) -> float | None:
        """Platform score for ``ranking_by: last`` (None if unavailable)."""
        val = self.kv.get("benchmark.0.mean")
        if val is None:
            return None
        try:
            return float(val) / NS
        except ValueError:
            return None

    def failed_tests(self) -> list[dict[str, Any]]:
        out = []
        count = int(float(self.kv.get("test-count", 0) or 0))
        for i in range(count):
            status = self.kv.get(f"test.{i}.status")
            if status != "pass":
                out.append(
                    {
                        "index": i,
                        "spec": self.kv.get(f"test.{i}.spec"),
                        "status": status,
                        "error": self.kv.get(f"test.{i}.error"),
                    }
                )
        return out


@dataclasses.dataclass
class EvalRun:
    problem: str
    submission: str
    mode: str
    specs: list[str]
    device: str
    secret_seed: str | None
    workdir: str
    stages: list[StageResult]
    wall_s: float
    command: str

    @property
    def final(self) -> StageResult:
        return self.stages[-1]

    @property
    def check(self) -> str:
        return self.final.check or "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "submission": self.submission,
            "mode": self.mode,
            "specs": self.specs,
            "device": self.device,
            "secret_seed": self.secret_seed,
            "workdir": self.workdir,
            "wall_s": round(self.wall_s, 2),
            "command": self.command,
            "stages": [dataclasses.asdict(s) for s in self.stages],
            "score_s": (
                self.stages[-1].score_seconds()
                if self.mode in ("leaderboard", "benchmark")
                else None
            ),
        }


def _copy_workdir(problem: Problem, submission: Path, workdir: Path) -> None:
    ref_root = problem.directory.parent
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(ref_root / "utils.py", workdir / "utils.py")
    shutil.copy(ref_root / "eval.py", workdir / "eval.py")
    for name in ("task.py", "reference.py"):
        shutil.copy(problem.directory / name, workdir / name)
    shutil.copy(submission, workdir / "submission.py")
    shutil.copy(DRIVER, workdir / "_driver.py")


def _parse_kv(text: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        kv[key.strip()] = value.strip()
    return kv


def _driver_cmd(
    *,
    mode: str,
    timeout: float,
    device: str,
    secret_seed: str | None,
    precompile: bool,
    python: str,
) -> list[str]:
    cmd = [
        python,
        "_driver.py",
        "--mode",
        mode,
        "--spec",
        "spec.txt",
        "--out",
        "out.txt",
        "--device",
        str(device),
        "--timeout",
        str(timeout),
        "--python",
        python,
    ]
    if secret_seed not in (None, "", "-"):
        cmd += ["--secret-seed", str(secret_seed)]
    if precompile:
        cmd.append("--precompile")
    return cmd


def _run_command(
    argv: list[str],
    cwd: Path,
    ssh_script: Path | None,
    outer_timeout: float,
) -> tuple[int, str, str]:
    if ssh_script is not None:
        remote = shlex.join(argv)
        full = [str(ssh_script), remote]
    else:
        full = argv
    try:
        proc = subprocess.run(
            full,
            cwd=str(cwd) if ssh_script is None else None,
            capture_output=True,
            text=True,
            timeout=outer_timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, exc.stdout or "", (exc.stderr or "") + "\nOUTER TIMEOUT"


def _remote_argv(container: str, workdir: Path, driver_cmd: list[str]) -> list[str]:
    inner = f"cd {shlex.quote(str(workdir))} && {shlex.join(driver_cmd)}"
    return ["docker", "exec", container, "bash", "-lc", inner]


def run_eval(
    problem: Problem,
    submission: str | os.PathLike,
    *,
    mode: str = "leaderboard",
    specs: Iterable[str] | None = None,
    device: str = "0",
    secret_seed: str | None = None,
    container: str | None = None,
    ssh_script: str | os.PathLike | None = None,
    runs_root: str | os.PathLike,
    python: str = "python3",
    precompile: bool = True,
    keep: bool = False,
    tag: str = "",
) -> EvalRun:
    """Run the official evaluator for ``problem`` and return the parsed outcome."""
    submission_path = Path(submission).resolve()
    if not submission_path.is_file():
        raise FileNotFoundError(f"submission not found: {submission_path}")

    selected = list(specs) if specs is not None else [problem.ranked_spec]
    test_specs = _test_specs(problem)
    workdir = Path(runs_root) / (
        f"{problem.name}-{mode}-{device}-{int(time.time())}"
        + (f"-{tag}" if tag else "")
    )
    if workdir.exists():
        shutil.rmtree(workdir)
    _copy_workdir(problem, submission_path, workdir)
    (workdir / "spec.txt").write_text("".join(s.rstrip("\n") + "\n" for s in selected))

    ssh_path = Path(ssh_script) if ssh_script else None
    stages: list[StageResult] = []
    stage_plan: list[str]
    if mode == "leaderboard":
        stage_plan = ["test", "benchmark", "leaderboard"]
    elif mode == "private":
        stage_plan = ["test", "leaderboard"]
    else:
        stage_plan = [mode]

    t0 = time.time()
    last_cmd = ""
    for stage_mode in stage_plan:
        # The platform passes the full ``tests:`` table to the test stage and
        # (because ranking_by == "last") only the final ``benchmarks:`` row to
        # the benchmark/leaderboard stages.
        stage_specs = test_specs if stage_mode == "test" else selected
        (workdir / "spec.txt").write_text(
            "".join(s.rstrip("\n") + "\n" for s in stage_specs)
        )
        timeout = float(problem.timeout_for(stage_mode))
        driver_cmd = _driver_cmd(
            mode=stage_mode,
            timeout=timeout,
            device=device,
            secret_seed=secret_seed,
            precompile=precompile and stage_mode == "test",
            python=python,
        )
        if container:
            argv = _remote_argv(container, workdir, driver_cmd)
            last_cmd = shlex.join([str(ssh_path), shlex.join(argv)])
        else:
            argv = driver_cmd
            last_cmd = shlex.join(argv)
        rc, stdout, stderr = _run_command(argv, workdir, ssh_path, timeout + 120)

        payload: dict[str, Any]
        try:
            payload = json.loads(stdout.strip().splitlines()[-1])
            kv = _parse_kv(payload.get("raw_output", ""))
            stage = StageResult(
                mode=stage_mode,
                rc=int(payload.get("rc", rc)),
                timed_out=bool(payload.get("timed_out", False)),
                wall_s=float(payload.get("wall_s", 0.0)),
                check=kv.get("check"),
                kv=kv,
                stdout=payload.get("stdout", ""),
                stderr=payload.get("stderr", ""),
                compile_rc=(payload.get("compile") or {}).get("rc"),
            )
        except Exception:
            stage = StageResult(
                mode=stage_mode,
                rc=rc,
                timed_out=rc == 124,
                wall_s=0.0,
                check=None,
                kv={},
                stdout=stdout[-4000:],
                stderr=stderr[-4000:] + "\n(driver produced no JSON)",
            )
        stages.append(stage)
        if not stage.passed:
            break

    run = EvalRun(
        problem=problem.name,
        submission=str(submission_path),
        mode=mode,
        specs=selected,
        device=str(device),
        secret_seed=secret_seed,
        workdir=str(workdir),
        stages=stages,
        wall_s=time.time() - t0,
        command=last_cmd,
    )
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return run


def _test_specs(problem: Problem) -> list[str]:
    from .problems import spec_line

    return [spec_line(row) for row in problem.tests]
