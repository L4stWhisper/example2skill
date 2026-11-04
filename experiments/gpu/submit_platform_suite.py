"""Submit the six frozen executor artifacts to the official GPU MODE service.

One explicit --submit invocation creates at most one submission per task.
An existing attempt is never automatically retried after a network error.
Discord authentication is managed by the official CLI, outside this project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/gpu/additional-six-v1"
OUTPUT = ROOT / "outputs/gpu/platform-submissions/additional-six-v1"
CLI = ROOT / ".cache/popcorn-cli/popcorn-cli.exe"
BOARD_IDS = dict(zip(
    ("grayscale_v2", "matmul_v2", "prefixsum_v2", "sort_v2", "vectoradd_v2", "vectorsum_v2"),
    (538, 540, 541, 542, 543, 544),
))


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare():
    verification = json.loads((SOURCE / "verification.json").read_text(encoding="utf-8"))
    assert verification["passed"] == 6 and verification["frozen_skill_unchanged"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for task in verification["tasks"]:
        name = task["task"]
        path = SOURCE / "solutions" / name / "submission.py"
        expected = task["submission_sha256"]
        if digest(path) != expected:
            raise RuntimeError(f"Frozen source changed: {name}")
        destination = OUTPUT / name
        destination.mkdir(exist_ok=True)
        frozen_copy = destination / "submission.py"
        if frozen_copy.exists() and digest(frozen_copy) != expected:
            raise RuntimeError(f"Upload copy changed: {name}")
        if not frozen_copy.exists():
            shutil.copyfile(path, frozen_copy)
        tasks.append({
            "task": name, "gpu": "A100", "mode": "leaderboard",
            "sha256": expected, "source": str(path.relative_to(ROOT)),
            "upload_file": str(frozen_copy.relative_to(ROOT)),
            "leaderboard_url": f"https://www.gpumode.com/leaderboard/{BOARD_IDS[name]}?tab=rankings",
        })
    manifest = {"prepared_at": now(), "cli_version": "1.3.32", "tasks": tasks,
                "protocol": "Exact frozen bytes; official ranked submissions; no agent or Skill updates"}
    save(OUTPUT / "manifest.json", manifest)
    return manifest


def submit(manifest, wait_for_auth=False):
    # An authenticated read checks the account before any code is uploaded.
    deadline = time.monotonic() + (3600 if wait_for_auth else 0)
    while True:
        try:
            auth = subprocess.run([str(CLI), "submissions", "list", "--leaderboard", "grayscale_v2", "--limit", "1"],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
            authenticated = auth.returncode == 0
        except subprocess.TimeoutExpired:
            authenticated = False
        if authenticated:
            break
        save(OUTPUT / "status.json", {"state": "authentication_required", "checked_at": now(),
                                    "waiting_in_background": wait_for_auth and time.monotonic() < deadline})
        if not wait_for_auth or time.monotonic() >= deadline:
            raise SystemExit("Official CLI account check failed; finish Discord authorization before submitting.")
        print("Waiting for official Discord authorization; no kernels uploaded yet", flush=True)
        time.sleep(30)
    lock = OUTPUT / "submission.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(now())
    try:
        for task in manifest["tasks"]:
            name = task["task"]
            directory = OUTPUT / name
            record_path = directory / "attempt.json"
            if record_path.exists():
                print(f"{name}: existing attempt; skipped to prevent duplicate upload", flush=True)
                continue
            source = ROOT / task["upload_file"]
            if digest(source) != task["sha256"]:
                raise RuntimeError(f"Upload bytes changed: {name}")
            record = {**task, "started_at": now(), "state": "starting", "submission_id": None}
            save(record_path, record)
            save(OUTPUT / "status.json", {"state": "submitting", "active_task": name, "updated_at": now()})
            command = [str(CLI), "submit", "--no-tui", "--gpu", "A100", "--leaderboard", name,
                       "--mode", "leaderboard", "--output", str(directory / "result.txt"), str(source)]
            print(f"{name}: submitting frozen SHA256 {task['sha256']}", flush=True)
            with (directory / "cli.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace")
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    match = re.search(r"Submission (\d+) accepted", line)
                    if match:
                        record.update(state="accepted", submission_id=int(match.group(1)))
                        save(record_path, record)
                    print(f"[{name}] {line.rstrip()}", flush=True)
                returncode = process.wait()
            record.update(ended_at=now(), exit_code=returncode,
                          state="completed" if returncode == 0 else "failed_or_requires_inspection")
            result = directory / "result.txt"
            if result.exists():
                content = result.read_text(encoding="utf-8")
                start = content.find("{")
                if start >= 0:
                    try:
                        details = json.loads(content[start:])
                        save(directory / "result.json", details)
                        record["submission_id"] = details.get("submission_id", record["submission_id"])
                    except json.JSONDecodeError:
                        pass
            save(record_path, record)
            # Never silently retry uncertain acceptance or authentication errors.
            if returncode and record["submission_id"] is None:
                save(OUTPUT / "status.json", {"state": "needs_inspection", "active_task": name, "updated_at": now()})
                return
        records = [json.loads((OUTPUT / t["task"] / "attempt.json").read_text(encoding="utf-8"))
                   for t in manifest["tasks"]]
        save(OUTPUT / "status.json", {"state": "finished", "active_task": None, "updated_at": now(),
                                    "succeeded": sum(r["state"] == "completed" for r in records), "total": len(records)})
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="Publish the six kernels to official A100 leaderboards")
    parser.add_argument("--wait-for-auth", action="store_true", help="Wait up to one hour for browser authorization before publishing")
    args = parser.parse_args()
    manifest = prepare()
    print(f"Prepared {len(manifest['tasks'])} verified frozen submissions: {OUTPUT}", flush=True)
    if args.submit:
        submit(manifest, args.wait_for_auth)
