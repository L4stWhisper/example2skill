"""Real isolated DSh test: timeout, no orphan child, then successful next tool."""
import importlib.util
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time


def main(base, output, native_source):
    os.umask(0o077)
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0,str(base))
    import loop
    import native_backend
    spec=importlib.util.spec_from_file_location('fixed_native',native_source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def configure(role,values,home,**kwargs):
        kwargs['executor_limits']={'default_ms':1500,'max_ms':2000,'grace_ms':1000} if role=='executor' else None
        return module.configure(role,values,home,**kwargs)
    native_backend.configure=configure
    loop.BASE=base
    results=[]
    for index in range(2):
        work=output/str(index)/'work';work.mkdir(parents=True)
        nonce='E2S_TIMEOUT_'+secrets.token_hex(8)
        command="python -c 'import subprocess,time,pathlib; p=subprocess.Popen([\"python\",\"-c\",\"import time; time.sleep(60)\"]); pathlib.Path(\"child.pid\").write_text(str(p.pid)); time.sleep(60)'"
        prompt=('Runtime infrastructure test only. First call bash with timeoutMs=1000 and the exact command: '+command+
            '\nThis is intentionally too slow. After the timeout tool result, use another tool to write proof.txt containing exactly '+nonce+
            '. Do not retry the slow command, inspect other files, use a GPU, or make network requests from tools. Then reply DONE.')
        try:
            receipt=loop.container('executor',work,output/str(index)/'run',['dsh','--profile','headless','--json'],prompt=prompt,gpu=False,seconds=100)
            proof=(work/'proof.txt').is_file() and (work/'proof.txt').read_text().strip()==nonce
            pid=int((work/'child.pid').read_text())
            until=time.monotonic()+2
            while Path('/proc',str(pid)).exists() and time.monotonic()<until:
                time.sleep(.05)
            orphan=Path('/proc',str(pid)).exists()
            events=[]
            for line in (output/str(index)/'run/stdout.jsonl').read_text().splitlines():
                try:events.append(json.loads(line))
                except ValueError:pass
            tool_results=[str(e.get('result','')) for e in events if e.get('type')=='tool_result']
            timed_out=any('timed out after' in s for s in tool_results)
            promoted=any('moved to background job' in s for s in tool_results)
            results.append({'index':index,'status':receipt['status'],'wall_seconds':receipt['wall_seconds'],
                'proof_verified':proof,'hard_timeout_reported':timed_out,'promoted_to_background':promoted,'orphan_child_present':orphan})
        except Exception as error:
            results.append({'index':index,'error_type':type(error).__name__})
        (output/'result.json').write_text(json.dumps(results,indent=2))
    assert all(r.get('status')=='completed' and r.get('proof_verified') and r.get('hard_timeout_reported') and not r.get('promoted_to_background') and not r.get('orphan_child_present') for r in results), 'Real hard-timeout probe failed'
    print(json.dumps(results))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
