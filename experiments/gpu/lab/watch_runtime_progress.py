"""Minute-by-minute public progress recording for the active lab experiment."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
SCRIPT=ROOT/'experiments/gpu/lab/check_runtime_progress.py'
FOLDER=ROOT/'outputs/gpu/runtime-transfer'


if __name__=='__main__':
    until=time.monotonic()+24*3600
    while time.monotonic()<until:
        start=time.monotonic()
        try:
            result=subprocess.run([sys.executable,str(SCRIPT),'--compact'],capture_output=True,
                                  text=True,encoding='utf-8',timeout=100)
            if result.returncode==0:
                snapshot=json.loads(result.stdout)
                print(json.dumps(snapshot),flush=True)
                with (FOLDER/'monitor-events.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(snapshot)+'\n')
                if snapshot.get('experiment',{}).get('state',{}).get('phase') in ('completed','blocked_or_failed'):
                    break
            else:
                event={'monitor_error':'ssh_or_public_status_read_failed','time':time.time()}
                print(json.dumps(event),flush=True)
                with (FOLDER/'monitor-events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(event)+'\n')
        except (subprocess.TimeoutExpired,json.JSONDecodeError):
            print(json.dumps({'monitor_error':'timeout_or_invalid_status','time':time.time()}),flush=True)
        time.sleep(max(1,60-(time.monotonic()-start)))
