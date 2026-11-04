"""Path defaults and shared configuration for the local GPU MODE scorer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
EXPORT_ROOT = PACKAGE_DIR.parent.parent  # <export-root>/scorer/gpumode_scorer -> <export-root>


def _first_dir(candidates):
    """Return the first candidate that already exists as a directory."""
    for cand in candidates:
        try:
            if Path(cand).is_dir():
                return Path(cand)
        except OSError:
            continue
    return Path(candidates[0])


def _find_project_root(start: Path) -> Path:
    """Walk up until we find the FM4S project root (the dir holding ``.tmp``)."""
    for cand in [start, *start.parents]:
        if (cand / ".tmp" / "gpumode-export").is_dir():
            return cand
    # Fall back to four levels up (…/<proj>/.tmp/gpumode-export/scorer/gpumode_scorer).
    return start.parents[4] if len(start.parents) > 4 else start


PROJECT_ROOT = _find_project_root(PACKAGE_DIR)


@dataclass
class Config:
    """Resolved filesystem locations, overridable from the CLI or the env."""

    ref_root: Path
    runs_root: Path
    state_dir: Path
    snapshot: Path
    ssh_script: Path
    project_root: Path = PROJECT_ROOT
    export_root: Path = EXPORT_ROOT

    @property
    def quota_file(self) -> Path:
        return self.state_dir / "quota.json"


def default_config(
    *,
    ref_root: str | os.PathLike | None = None,
    runs_root: str | os.PathLike | None = None,
    state_dir: str | os.PathLike | None = None,
    snapshot: str | os.PathLike | None = None,
    ssh_script: str | os.PathLike | None = None,
) -> Config:
    """Build a :class:`Config`, preferring CLI args, then env vars, then defaults."""
    proj = PROJECT_ROOT
    # The package is shipped with a copy of the official reference tree so it
    # works after the archive is extracted anywhere; a project-root `.tmp`
    # checkout is only the second choice.
    ref = ref_root or os.environ.get("GPUMODE_REF_ROOT") or _first_dir([
        EXPORT_ROOT / "ref",
        EXPORT_ROOT / "scorer" / "ref",
        proj / ".tmp" / "gpumode-export" / "ref",
        proj / ".tmp" / "gpumode-bench" / "ref",
    ])
    runs = runs_root or os.environ.get("GPUMODE_RUNS_ROOT") or (
        Path(state_dir).parent if state_dir else EXPORT_ROOT / "scorer" / ".runs"
    )
    state = state_dir or os.environ.get("GPUMODE_STATE_DIR") or (
        EXPORT_ROOT / "scorer" / ".state"
    )
    snap = snapshot or os.environ.get("GPUMODE_SNAPSHOT") or (
        PACKAGE_DIR / "data" / "leaderboard_snapshot.json"
    )
    ssh = ssh_script or os.environ.get("GPUMODE_SSH_SCRIPT") or "/root/.relay-cli/ssh78.sh"
    return Config(
        ref_root=Path(ref),
        runs_root=Path(runs),
        state_dir=Path(state),
        snapshot=Path(snap),
        ssh_script=Path(ssh),
    )
