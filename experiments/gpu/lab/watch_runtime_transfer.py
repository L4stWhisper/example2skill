"""Adopt the active transfer and retry failures without overlapping writers."""
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[3]
FOLDER=ROOT/'outputs/gpu/runtime-transfer'
SCRIPT=ROOT/'experiments/gpu/lab/transfer_linux_runtime.py'


def main():
    active=[]
    for process in psutil.process_iter(['pid','name','cmdline','create_time']):
        try:
            args=process.info['cmdline'] or []
            if (process.info['name'] or '').lower().startswith('python') and any(
                arg.replace('\\','/').endswith('/transfer_linux_runtime.py') for arg in args[1:]):
                active.append(process)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    assert len(active)<=1,'Multiple transfer operators; refusing to add another'
    if active:
        print('ADOPT_TRANSFER',active[0].pid,flush=True)
        while active[0].is_running():time.sleep(15)
    for attempt in range(1,11):
        if (FOLDER/'transfer-complete.json').exists():
            print('VERIFIED_TRANSFER_AND_BUILD_LAUNCH_COMPLETE',flush=True);return
        (FOLDER/'watchdog-status.json').write_text(json.dumps({'retry':attempt,'time':time.time()}))
        with (FOLDER/('retry-'+str(attempt)+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,str(SCRIPT)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        print('TRANSFER_RETRY_EXIT',attempt,result.returncode,flush=True)
        if result.returncode==0:return
        time.sleep(30)
    raise RuntimeError('Transfer retries exhausted; see public retry logs')


if __name__=='__main__':main()
