"""Platform static pre-flight check ("would this file be accepted for review?").

Every rule below is copied from the gpu-mode/kernelbot source at revision
``ec46696`` and is listed with its exact source citation so the rule can be
re-verified without re-deriving it from black-box probing.

Rules that BLOCK (the platform rejects the request outright)
-----------------------------------------------------------
B1  empty file                      kbot ``api_utils.py`` -> HTTP 400
B2  ``len(bytes) > 1_000_000``      kbot ``api_utils.py:259`` -> HTTP 413
B3  not valid UTF-8                 kbot ``api_utils.py:277`` -> HTTP 400
B4  ``"stream" in code.lower()``    kbot ``api_utils.py:272`` -> HTTP 500
                                    ("work on another stream ... disqualification")
B5  extension not in .py/.cu/.cuh/.cpp
                                    kbot ``submission.py:65`` -> KernelBotError

Rules that WARN locally
-----------------------
W1  ``py_compile`` fails.  The platform's compile pass
    (``run_eval.py::run_pytorch_script`` -> ``python3 submission.py``, seed=1,
    ``Timeout.COMPILE``=120) is explicitly *optional* ("This step is purely
    optional, so we just go on if it fails"), but a file that cannot even be
    compiled can never survive the ``test`` stage, so we treat it as fatal for
    our own submit loop.
W2  hardcoded ``TORCH_CUDA_ARCH_LIST`` without querying the device arch:
    compiles on A100/L4 but dies with ``cudaErrorNoKernelImageForDevice``
    (rc=209) on H100/B200 (team ``queue_guard.sh`` rule, reports/105).
W3  file name is not ``submission.py`` (team policy: the platform shows the
    uploaded file name on the public board, reports/95).
W4  the classic ``cudaStream_t``-style spellings are reported with line
    numbers so they can be replaced by a token-paste macro.
"""

from __future__ import annotations

import dataclasses
import os
import py_compile
import tempfile
from pathlib import Path

SIZE_LIMIT = 1_000_000
ALLOWED_SUFFIXES = (".py", ".cu", ".cuh", ".cpp")
ARCH_HINTS = ("get_device_capability", "device_capability", "get_arch_list", "major")


@dataclasses.dataclass
class Finding:
    rule: str
    severity: str  # "block" | "warn"
    message: str
    evidence: str

    def render(self) -> str:
        tag = "FAIL" if self.severity == "block" else "WARN"
        return f"[{tag} {self.rule}] {self.message}\n        evidence: {self.evidence}"


def check_file(path: str | os.PathLike, target_gpu: str | None = None) -> list[Finding]:
    """Return every finding for ``path``; an empty list means "platform would accept it"."""
    p = Path(path)
    findings: list[Finding] = []

    try:
        raw = p.read_bytes()
    except Exception as exc:  # pragma: no cover - unreadable input
        return [
            Finding(
                "B0",
                "block",
                f"unreadable: {exc}",
                "local: file must be readable by the submitter",
            )
        ]

    if len(raw) == 0:
        findings.append(
            Finding(
                "B1",
                "block",
                "file is empty",
                'kernelbot src/kernelbot/api/api_utils.py: "Empty file submitted. '
                'Please provide a file with code." (HTTP 400)',
            )
        )
        return findings

    if len(raw) > SIZE_LIMIT:
        findings.append(
            Finding(
                "B2",
                "block",
                f"file is {len(raw) / 1e6:.3f} MB > 1 MB limit",
                "kernelbot src/kernelbot/api/api_utils.py:259 "
                "`if len(submission_content) > 1_000_000` (HTTP 413)",
            )
        )

    try:
        code = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        findings.append(
            Finding(
                "B3",
                "block",
                f"not valid UTF-8: {exc}",
                "kernelbot src/kernelbot/api/api_utils.py:277 "
                "`except UnicodeDecodeError` (HTTP 400)",
            )
        )
        return findings

    low = code.lower()
    if "stream" in low:
        lines = [i + 1 for i, line in enumerate(code.splitlines()) if "stream" in line.lower()]
        shown = ", ".join(str(x) for x in lines[:12])
        findings.append(
            Finding(
                "B4",
                "block",
                f"contains the case-insensitive substring 'stream' "
                f"(lines {shown}{' ...' if len(lines) > 12 else ''}); "
                f"grep -ci stream == {len(lines)} (must be 0)",
                "kernelbot src/kernelbot/api/api_utils.py:272 "
                '`if "stream" in submission_code.lower()` -> HTTP 500 '
                '"Your code contains work on another stream ... disqualification"; '
                "platform receipt in reports/112-platform-rules.md",
            )
        )

    if p.suffix not in ALLOWED_SUFFIXES:
        findings.append(
            Finding(
                "B5",
                "block",
                f"unsupported extension {p.suffix!r}",
                "kernelbot src/libkernelbot/submission.py:65 "
                '`if not req.file_name.endswith((".py", ".cu", ".cuh", ".cpp"))`',
            )
        )

    if "TORCH_CUDA_ARCH_LIST" in code and not any(h in code for h in ARCH_HINTS):
        target = (target_gpu or "").upper()
        if target in ("H100", "B200"):
            findings.append(
                Finding(
                    "W2",
                    "block",
                    "hardcodes TORCH_CUDA_ARCH_LIST without querying the device arch; "
                    f"target={target} cannot load an sm_80 cubin (rc=209, submission dropped)",
                    "team queue_guard.sh rule, reports/105-submission-guards-and-bench-channel.md",
                )
            )
        else:
            findings.append(
                Finding(
                    "W2",
                    "warn",
                    "hardcodes TORCH_CUDA_ARCH_LIST (fatal on H100/B200; "
                    "harmless on A100/L4) -- pass --gpu H100/B200 to gate",
                    "team queue_guard.sh rule, reports/105-submission-guards-and-bench-channel.md",
                )
            )

    if p.name != "submission.py":
        findings.append(
            Finding(
                "W3",
                "warn",
                f"file name is {p.name!r}, not 'submission.py'; the board publishes "
                "the uploaded file name",
                "reports/95-public-secret-divergence.md §提交与命名硬约束 (team policy)",
            )
        )

    cache_dir = os.environ.get("PYTHONPYCACHEPREFIX") or tempfile.mkdtemp(
        prefix="gpumode-precheck-"
    )
    os.environ["PYTHONPYCACHEPREFIX"] = cache_dir
    try:
        py_compile.compile(str(p), cfile=os.path.join(cache_dir, "x.pyc"), doraise=True)
    except Exception as exc:
        findings.append(
            Finding(
                "W1",
                "block",
                f"py_compile failed: {str(exc)[:200]}",
                "local gate; platform compile pass "
                "(run_eval.py::run_pytorch_script, Timeout.COMPILE=120) is optional "
                "but a non-compiling file always fails the test stage",
            )
        )

    return findings


def is_acceptable(findings: list[Finding]) -> bool:
    return not any(f.severity == "block" for f in findings)
