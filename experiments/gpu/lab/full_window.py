"""Continue the same DSh session until one fixed monotonic deadline."""
import json
from pathlib import Path
import re
import subprocess
import time


def session_id(path, offset=0):
    with Path(path).open('r', encoding='utf-8') as f:
        f.seek(offset)
        for index, line in enumerate(f):
            if index > 100:
                break
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('type') == 'session':
                value = event.get('sessionId')
                if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,200}', value):
                    return value
    raise RuntimeError('No valid DSh session ID; refusing to start a fresh context')


def transport_error_kind(error_bytes):
    """Only retry named transport failures; configuration failures fail closed."""
    lower=error_bytes.lower()
    permanent=(b'unauthorized',b'forbidden',b'authentication',b'invalid api key',
               b'invalid_api_key',b'context_length_exceeded',b'model_not_found',
               b'insufficient_quota',b'insufficient balance',b'http 401',b'http 403',
               b'status code 401',b'status code 403')
    if any(marker in lower for marker in permanent):return None
    if b'dsh: STREAM_CLOSED:' in error_bytes:return 'stream_closed'
    if b'dsh: TRANSPORT:' in error_bytes:return 'transport'
    return None


def run_window(argv, workspace, env, prompt, out, err, deadline, save_turns,
               cleanup_between, clock=time.monotonic, invoke=subprocess.run,
               sleep=time.sleep, max_transport_failures=6):
    turns, adopted = [], None
    consecutive_transport_failures=0
    current = prompt
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return {'status': 'budget_exhausted', 'turns': turns, 'session_id': adopted}
        command = list(argv) + (['--session-id', adopted] if adopted else [])
        out.flush()
        offset = out.tell()
        err.flush()
        error_offset=err.tell()
        started = clock()
        try:
            process = invoke(command, cwd=workspace, env=env, input=current.encode(),
                             stdout=out, stderr=err, timeout=remaining)
            rc, state = process.returncode, 'returned'
        except subprocess.TimeoutExpired:
            rc, state = None, 'deadline'
        turns.append({'index': len(turns), 'started_monotonic': started,
                      'ended_monotonic': clock(), 'exit_code': rc, 'reason': state,
                      'resumed_session_id': adopted})
        save_turns(turns)
        if state == 'deadline':
            return {'status': 'budget_exhausted', 'turns': turns, 'session_id': adopted}
        if rc != 0:
            err.flush()
            if hasattr(err,'getvalue'):
                error_bytes=err.getvalue()[error_offset:]
            else:
                with Path(err.name).open('rb') as stream:
                    stream.seek(error_offset);error_bytes=stream.read()
            kind=transport_error_kind(error_bytes)
            if kind is None:
                return {'status': 'failed', 'turns': turns, 'session_id': adopted, 'exit_code': rc}
            # Retry only a recognized transport interruption, in the persisted
            # session and under the original monotonic deadline. Never accept a
            # partial stream as a completed answer or grant a new search window.
            out.flush()
            try:found=session_id(out.name,offset)
            except RuntimeError:
                if adopted is None:raise
                found=adopted
            if adopted is not None and found!=adopted:
                raise RuntimeError('Transport retry changed the DSh session')
            adopted=found
            consecutive_transport_failures+=1
            if consecutive_transport_failures>=max_transport_failures:
                turns[-1]['reason']='transport_retry_exhausted'
                save_turns(turns)
                return {'status':'failed','turns':turns,'session_id':adopted,'exit_code':rc,
                        'error_kind':'transport_retry_exhausted'}
            turns[-1]['reason']=kind+'_retry_same_session'
            delay=min(30,2**consecutive_transport_failures,max(0,deadline-clock()))
            turns[-1]['retry_delay_s']=delay
            save_turns(turns)
            cleanup_between()
            sleep(delay)  # Backoff consumes the original search budget.
            current=('The transport stream was interrupted. Continue this SAME persisted session, '
                     'workspace and read-only Skill. The original deadline and search budget remain unchanged. '
                     'Check existing files and tool results before continuing; keep optimizing and scoring candidates.')
            continue
        consecutive_transport_failures=0
        out.flush()
        found = session_id(out.name, offset)
        if adopted is not None and found != adopted:
            raise RuntimeError('Continuation changed the DSh session')
        adopted = found
        cleanup_between()
        remaining = deadline - clock()
        current = f'''Continue optimizing this SAME episode and SAME session.
The coordinator has {remaining:.1f} seconds left in the original fixed search window.
Your previous final answer was a checkpoint; it did not end the experiment.
Keep the best verified kernel safe. Diagnose the remaining dominant cost and
try a new mechanism or justified parameter/precision variant. Run meaningful
experiments: state a bottleneck hypothesis, implement a candidate, test its
correctness, benchmark it, and use the feedback for the next attempt. Use this
round's read-only Skill throughout. Submit passing improvements promptly.
Do not retire because the kernel is faster than reference or because you
believe no headroom remains; test that belief with another cost-model-driven
variant or algorithm. Do not spend the window repeating
unchanged code to harvest noise, sleeping, or clock warming. Reserve only the
last few minutes to validate and deliver. The clock, Skill, evaluator, and
session history have not been reset. You have no prior-round code or answers.
If tools/reference-baseline.json exists, reuse that measured baseline; do not
repeat profiling or benchmarking of unchanged reference. Focus on candidate
implementation, correctness and scoring. Respect the original fixed deadline.
'''
