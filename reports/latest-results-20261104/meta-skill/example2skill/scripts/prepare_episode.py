#!/usr/bin/env python3
"""Materialize one role from an explicit allowlist; not an OS isolation boundary."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("executor_budget_seconds must be a positive integer or null")
    if not isinstance(manifest.get("task_family"), str) or not manifest["task_family"].strip():
        raise ValueError("task_family is required")
    if not isinstance(manifest.get("task_id"), str) or not manifest["task_id"].strip():
        raise ValueError("task_id is required")
    skill_name=manifest.get('skill_name','task-skill')
    if not isinstance(skill_name,str) or len(skill_name)>64 or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',skill_name):
        raise ValueError('skill_name must be a lowercase hyphenated name, at most 64 characters')
    deliverable=manifest.get('deliverable','the artifacts required by the public task')
    request=manifest.get('task_request','Read the authorized task materials and preserve their requirements.')
    if any(not isinstance(v,str) or not v.strip() for v in (deliverable,request)):
        raise ValueError('deliverable and task_request must be nonempty text')
    quality=manifest.get('quality_contract',{})
    if not isinstance(quality,dict):raise ValueError('quality_contract must be an object')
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
    inventory='\n'.join('- '+name for name in hashes if not name.startswith(('meta-skill/','task-skill/')))
    budget_text=f'{budget} seconds; stopping and recovery rules follow the host protocol.' if budget is not None else 'Not specified; do not invent a fixed search window.'
    task = f"""# Task: {manifest['task_id']}

Task family: {manifest['task_family']}
Role: {role}
Task execution budget: {budget_text}
Task deliverable: {deliverable}

Public task request: {request}

Authorized materials in this package:
{inventory}

Preserve the supplied task and quality requirements. Use the host's tool and
network policy; record external sources and accidental answer exposure.
No particular language, hardware, file format or evaluator is assumed.
"""
    if quality:task+='\nQuality contract:\n'+json.dumps(quality,ensure_ascii=False,indent=2)+'\n'
    if role == "author":
        if meta_skill:task+='\nApply meta-skill/SKILL.md to the supplied artifact and target task family.\n'
        task += f"""
Author a standalone professional Skill for the stated task family.
Write generated/{skill_name}/SKILL.md and only necessary supporting resources.
Use the actual artifact inventory above; do not assume its format or filename.
Use existing public inputs; infer missing requirements with uncertainty recorded.
Keep evidence and research records outside the generated Skill and follow any
host-specified record format. A recovered executor task must contain only the
public request, without the example answer or author analysis.
The later executor must be a separate fresh session without the artifact,
author chat or hidden answers. Do not perform its replay in this answer-exposed
context. Do not invent the artifact's creation process or verified quality.
Independent execution and task-appropriate evaluation are required before
claiming reconstruction_verified.
"""
    else:
        task += """
Complete the public task using only your authorized materials and resources.
Use task-skill/SKILL.md when present; otherwise use your normal workflow with
the same public infrastructure. Deliver the task-specified artifacts and an
evidence-based execution report according to the host protocol. Validation
must follow the actual quality contract; do not invent a numeric baseline.
Do not edit task requirements, evaluators, the frozen Skill or host rules.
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
        "skill_name":skill_name,"deliverable":deliverable,"quality_contract":quality,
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
