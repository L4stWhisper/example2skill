"""Problem metadata parsed out of the official ``task.yml`` files.

The 8 ``*_v2`` leaderboards of the pmpp_v2 track map onto the reference-kernel
directories shipped in ``ref/``.  Everything the scorer needs (test rows,
benchmark rows, the ranked row and the three timeouts) is read from
``ref/<problem>/task.yml`` so the package never hard-codes platform metadata.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

# leaderboard name (as used by the platform) -> reference-kernel directory
PROBLEMS: dict[str, str] = {
    "conv2d_v2": "conv2d_py",
    "grayscale_v2": "grayscale_py",
    "histogram_v2": "histogram_py",
    "matmul_v2": "matmul_py",
    "prefixsum_v2": "prefixsum_py",
    "sort_v2": "sort_py",
    "vectoradd_v2": "vectoradd_py",
    "vectorsum_v2": "vectorsum_py",
}

_ALIASES = {
    # accept the reference-kernel directory name as well
    **{v: v for v in PROBLEMS.values()},
}

# Only the official problem names resolve to a ref dir; both spellings work.
_NAME_TO_DIR = {**PROBLEMS, **_ALIASES}


def _load_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except Exception:
        return _minimal_yaml(text)


def _minimal_yaml(text: str) -> dict[str, Any]:
    """Fallback parser good enough for the ``tests:``/``benchmarks:`` blocks."""
    import json

    out: dict[str, Any] = {}
    for key in ("tests", "benchmarks"):
        m = re.search(rf"^{key}:\s*\n((?:\s*- .*\n|\s*\n)+)", text, re.M)
        rows = []
        if m:
            for line in m.group(1).splitlines():
                line = line.strip()
                if line.startswith("- "):
                    rows.append(json.loads(line[2:].strip()))
        out[key] = rows
    for key in ("test_timeout", "benchmark_timeout", "ranked_timeout"):
        m = re.search(rf"^{key}:\s*(\d+)", text, re.M)
        if m:
            out[key] = int(m.group(1))
    return out


def spec_line(row: dict[str, Any]) -> str:
    """Render one ``tests:``/``benchmarks:`` row exactly like the platform does.

    ``libkernelbot/run_eval.py::build_test_string`` joins the dict entries with
    ``"; "`` and renders ``f"{k}: {v}"``; ``ref/eval.py::get_test_cases``
    re-parses that same text.
    """
    return "; ".join(f"{k}: {v}" for k, v in row.items())


@dataclasses.dataclass(frozen=True)
class Problem:
    name: str  # leaderboard name, e.g. conv2d_v2
    ref_name: str  # reference-kernel dir, e.g. conv2d_py
    directory: Path
    tests: list[dict[str, Any]]
    benchmarks: list[dict[str, Any]]
    test_timeout: int
    benchmark_timeout: int
    ranked_timeout: int
    ranking_by: str = "last"

    @property
    def ranked_row(self) -> dict[str, Any]:
        """The scoring row: the *last* entry of ``benchmarks:`` (ranking_by: last)."""
        return self.benchmarks[-1]

    @property
    def ranked_spec(self) -> str:
        return spec_line(self.ranked_row)

    def timeout_for(self, mode: str) -> int:
        if mode == "test":
            return self.test_timeout
        if mode == "benchmark":
            return self.benchmark_timeout
        if mode == "leaderboard":
            return self.ranked_timeout
        return self.benchmark_timeout


def resolve_ref_name(name: str) -> str:
    if name in _NAME_TO_DIR:
        return _NAME_TO_DIR[name]
    raise KeyError(
        f"unknown problem {name!r}; known: {', '.join(sorted(_NAME_TO_DIR))}"
    )


def load_problem(name: str, ref_root: str | Path) -> Problem:
    ref_name = resolve_ref_name(name)
    directory = Path(ref_root) / ref_name
    task_yml = directory / "task.yml"
    if not task_yml.is_file():
        raise FileNotFoundError(f"task.yml not found for {name}: {task_yml}")
    data = _load_yaml(task_yml.read_text())
    return Problem(
        name=name if name in PROBLEMS else next(
            k for k, v in PROBLEMS.items() if v == ref_name
        ),
        ref_name=ref_name,
        directory=directory,
        tests=list(data.get("tests") or []),
        benchmarks=list(data.get("benchmarks") or []),
        test_timeout=int(data.get("test_timeout", 180)),
        benchmark_timeout=int(data.get("benchmark_timeout", 180)),
        ranked_timeout=int(data.get("ranked_timeout", 180)),
        ranking_by=str(data.get("ranking_by", "last")),
    )


def list_problems(ref_root: str | Path) -> list[Problem]:
    return [load_problem(name, ref_root) for name in PROBLEMS]
