#!/usr/bin/env python3
"""In-workdir driver: run the official ``eval.py`` the way the platform does.

This file is copied next to ``eval.py`` inside a scratch workdir and executed
there (locally, or through ``docker exec`` on the GPU host).  It owns the
process-level details the platform owns inside ``run_program``:

* ``POPCORN_FD`` — the pipe/file descriptor ``eval.py`` writes its verdict to;
* ``POPCORN_SEED`` — the secret seed fed into ``_combine`` (unset when absent);
* ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` — required by the deterministic cuBLAS
  paths the reference implementations switch on;
* ``CUDA_VISIBLE_DEVICES``;
* the stage timeout (test/benchmark 180 s, leaderboard 420 s by ``task.yml``);
* the optional platform "compile" pass: ``python3 submission.py`` with seed 1
  and ``Timeout.COMPILE`` = 120 s (``run_eval.py::run_pytorch_script``).

It prints a single JSON object on stdout so the caller never has to scrape
``eval.py``'s own mixed stdout/stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

TAIL = 4000
COMPILE_TIMEOUT = 120


def _tail(text: str | bytes | None) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return text[-TAIL:]


def _base_env(device: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(device)
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.pop("POPCORN_SEED", None)
    env.pop("POPCORN_FD", None)
    return env


def _run(argv: list[str], env: dict[str, str], fd: int, timeout: float | None):
    try:
        proc = subprocess.run(
            argv,
            env=env,
            pass_fds=(fd,),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or "", False
    except subprocess.TimeoutExpired as exc:
        return 124, _tail(exc.stdout), _tail(exc.stderr) + "\nTIMEOUT", True


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--spec", default="spec.txt")
    ap.add_argument("--out", default="out.txt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--secret-seed", default=None)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--python", default=sys.executable or "python3")
    ap.add_argument("--precompile", action="store_true")
    ap.add_argument("--precompile-timeout", type=float, default=COMPILE_TIMEOUT)
    args = ap.parse_args(argv)

    env = _base_env(args.device)
    payload: dict[str, object] = {
        "mode": args.mode,
        "spec_file": args.spec,
        "device": args.device,
        "secret_seed": args.secret_seed,
        "python": args.python,
    }

    if args.precompile:
        cenv = env.copy()
        cenv["POPCORN_SEED"] = "1"
        cfd = os.open(args.out + ".compile", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        cenv["POPCORN_FD"] = str(cfd)
        try:
            crc, cout, cerr, ctmo = _run(
                [args.python, "submission.py"], cenv, cfd, args.precompile_timeout
            )
        finally:
            os.close(cfd)
        payload["compile"] = {
            "rc": crc,
            "timed_out": ctmo,
            "stdout": _tail(cout),
            "stderr": _tail(cerr),
        }

    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    env["POPCORN_FD"] = str(fd)
    if args.secret_seed not in (None, "", "-"):
        env["POPCORN_SEED"] = str(args.secret_seed)
    start = time.time()
    try:
        rc, out, err, timed_out = _run(
            [args.python, "eval.py", args.mode, args.spec], env, fd, args.timeout
        )
    finally:
        os.close(fd)
    payload.update(
        {
            "rc": rc,
            "timed_out": timed_out,
            "wall_s": round(time.time() - start, 3),
            "stdout": _tail(out),
            "stderr": _tail(err),
        }
    )
    with open(args.out, "r") as fh:
        payload["raw_output"] = fh.read()
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
