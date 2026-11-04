#!/usr/bin/env python3
"""Materialize one role from an explicit allowlist; not an OS isolation boundary."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(value: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Use a nonempty POSIX relative path: {value!r}")
    p = PurePosixPath(value)
    if p.is_absolute() or PureWindowsPath(value).drive or any(x in (".", "..", "") for x in value.split("/")):
        raise ValueError(f"Unsafe relative path: {value!r}")
    return Path(*p.parts)


def confined_file(root: Path, name: str) -> Path:
    rel = relative(name)
    current = root
    for component in rel.parts:
        current /= component
        if current.is_symlink():
            raise ValueError(f"Symlink input is not allowed: {name}")
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError(f"Expected a file inside source root: {name}")
    return resolved


def skill_files(root: Path, prefix: str):
    if root.is_symlink() or not (root / "SKILL.md").is_file():
        raise ValueError(f"Not a skill directory: {root}")
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Symlink in skill: {p}")
        if p.is_file():
            rel = p.relative_to(root)
            if any(x in ("__pycache__", ".git") for x in rel.parts) or p.suffix == ".pyc":
                continue
            source = confined_file(root.resolve(), rel.as_posix())
            yield source, f"{prefix}/{rel.as_posix()}"


def prepare(manifest_path: Path, source_root: Path, output: Path, role: str,
            skill: Path | None = None, meta_skill: Path | None = None,
            task_input: Path | None = None) -> dict:
    if role not in ("author", "executor"):
        raise ValueError("role must be author or executor")
    if meta_skill and role != "author":
        raise ValueError("Only author receives the meta skill")
    if skill and role != "executor":
        raise ValueError("Only executor receives the frozen task skill")
    if task_input and role != "executor":
        raise ValueError("Only executor receives the reconstructed task input")
    source_root = source_root.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest version")
    budget = manifest.get("executor_budget_seconds")
    if type(budget) is not int or not 0 < budget <= 86400:
        raise ValueError("executor_budget_seconds must be in 1..86400")
    if not isinstance(manifest.get("task_family"), str) or not manifest["task_family"].strip():
        raise ValueError("task_family is required")
    if not isinstance(manifest.get("task_id"), str) or not manifest["task_id"].strip():
        raise ValueError("task_id is required")
    evaluator = manifest.get("evaluator", {})
    for key in ("ref_root", "scorer_root"):
        if key in evaluator:
            relative(evaluator[key])
    pending = []
    seen = {"episode.json", "task.md"}
    for entry in manifest["files"]:
        audience = entry.get("audience")
        if audience not in ("author", "executor", "both"):
            raise ValueError(f"Invalid audience: {audience}")
        dest = relative(entry["dest"]).as_posix()
        # Validate all names, but do not read excluded source bytes.
        relative(entry["source"])
        if audience not in (role, "both"):
            continue
        pending.append((confined_file(source_root, entry["source"]), dest))
    if skill:
        pending.extend(skill_files(skill.absolute(), "task-skill"))
    if meta_skill:
        pending.extend(skill_files(meta_skill.absolute(), "meta-skill"))
    if task_input:
        if task_input.is_symlink() or not task_input.is_file():
            raise ValueError("Task input must be a regular file, not a symlink")
        if not task_input.read_text(encoding="utf-8").strip():
            raise ValueError("Task input must be nonempty UTF-8 text")
        pending.append((task_input.resolve(), "task-input.md"))
    for _, dest in pending:
        key = dest.casefold()
        if key in seen:
            raise ValueError(f"Duplicate/reserved destination: {dest}")
        if any(key.startswith(x + "/") or x.startswith(key + "/") for x in seen):
            raise ValueError(f"File/directory destination conflict: {dest}")
        seen.add(key)
    output = output.absolute()
    # Refuse existing destinations, including dangling symlinks. Never remove work.
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    for parent in output.parents:
        if parent.is_symlink():
            raise ValueError(f"Output parent is a symlink: {parent}")
    output.mkdir(parents=True)
    hashes = {}
    for source, dest in pending:
        target = output / relative(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[dest] = digest(target)
    task = f"""# Task: {manifest['task_id']}

Task family: {manifest['task_family']}
Role: {role}
Maximum wall time for each target-task execution: {budget} seconds.

Read platform-contract.md and the provided public task files. Preserve the
official input/output and correctness requirements. General technical web
research is allowed; log sources and any accidental exposure to target answers.
"""
    if role == "author":
        task += """
Use meta-skill/SKILL.md to infer the task input from artifact/submission.py and
the public contract, then author a reusable GPU optimization skill across
operators and devices. Write generated/gpu-kernel-opt/SKILL.md and necessary
resources, with inferred-task.md, executor-task.md, evidence.json and
generation.json outside the generated skill. executor-task.md must contain
only the recovered task request, with no answer, author analysis or algorithm
prescription. Author and executor must be separate agent sessions; do not
perform replay in this answer-exposed context. The exemplar is a provided solution, not a verified
current leaderboard winner. Do not infer a search history from source alone.
Independent GPU replay is required before claiming reconstruction_verified.
"""
    else:
        task += """
Optimize this task on the assigned GPU. Start from its provided starter.
Use task-skill/SKILL.md when present; otherwise use your normal workflow with
the same public infrastructure. Deliver submission.py and an execution report
with immutable candidate hashes, correctness receipts, timing samples, runtime
environment, elapsed time, costs, decisions and failures. The supplied starter
is public task material, not an optimized reference artifact.
Do not edit task definitions, evaluators, the frozen skill, or platform rules.
Start a new executor session with no author chat, summaries, hidden answers or
previous-round implementations. You may iteratively improve your own candidates
within this execution; authoring a new skill version requires a separate session.
"""
        if task_input:
            task += "\nRead task-input.md as the reconstructed task request, alongside the unchanged public contract.\n"
    (output / "TASK.md").write_text(task, encoding="utf-8")
    hashes["TASK.md"] = digest(output / "TASK.md")
    episode = {
        "schema_version": 1, "task_id": manifest["task_id"],
        "task_family": manifest["task_family"], "role": role,
        "executor_budget_seconds": budget, "adapter": manifest.get("adapter"),
        "evaluator": evaluator, "files": hashes,
        "isolation": "allowlist_copy_only_not_os_sandbox",
        "task_skill_present": skill is not None,
        "meta_skill_present": meta_skill is not None,
        "task_input_kind": "reconstructed" if task_input else "public_contract_default",
    }
    (output / "episode.json").write_text(json.dumps(episode, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return episode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--role", choices=["author", "executor"], required=True)
    p.add_argument("--skill", type=Path)
    p.add_argument("--meta-skill", type=Path)
    p.add_argument("--task-input", type=Path, help="Reviewed pure task request, never the author analysis report")
    a = p.parse_args()
    result = prepare(a.manifest, a.source_root, a.output, a.role, a.skill, a.meta_skill, a.task_input)
    print(json.dumps({"output": str(a.output), "role": a.role, "files": len(result["files"])}))


if __name__ == "__main__":
    main()
