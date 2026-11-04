"""Recover only sunjh's stale dedicated API reverse-SSH listener on A100."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error
import urllib.request

PORT=18183
UID=1045
ROOT=Path('/data/sunjh/example2skill/network')
INSPECT=r'''
from pathlib import Path
import os,json
inodes=set()
for name in ('/proc/net/tcp','/proc/net/tcp6'):
 for line in Path(name).read_text().splitlines()[1:]:
  c=line.split()
  if int(c[1].split(':')[-1],16)==18183 and c[3]=='0A':
   assert int(c[7])==1045,'Unexpected listener owner'
   inodes.add(c[9])
found=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  if (p/'comm').read_text().strip()!='sshd':continue
  ids=next(x for x in (p/'status').read_text().splitlines() if x.startswith('Uid:')).split()[1:]
  if not all(int(x)==1045 for x in ids):continue
  matched=False
  for fd in (p/'fd').iterdir():
   try:
    if any(os.readlink(fd)=='socket:['+inode+']' for inode in inodes):matched=True
   except OSError:pass
  if matched:found.append({'pid':int(p.name),'starttime':(p/'stat').read_text().rsplit(')',1)[1].split()[19]})
 except (OSError,StopIteration):pass
print(json.dumps(found))
'''


def probe():
    try:
        with urllib.request.urlopen('http://127.0.0.1:18183/v1/models',timeout=10) as response:
            return True,{'http_status':response.status}
    except urllib.error.HTTPError as error:
        # No key is sent. 401 is an expected, useful proof of a live route.
        return True,{'http_status':error.code}
    except Exception as error:
        return False,{'transport_error_type':type(error).__name__}


def recover():
    # The read-only helper can inspect non-dumpable SSH fd metadata, restricted
    # in code to this UID and this dedicated port. CAP_KILL is not granted and
    # helper code sends no signals. The ordinary sunjh process signals below.
    p=subprocess.run(['docker','run','--rm','--pid=host','--network=host','--read-only',
                      '--cap-drop=ALL','--cap-add=SYS_PTRACE','--security-opt','apparmor=unconfined',
                      'python:3.12','python','-c',INSPECT],capture_output=True,text=True,timeout=45)
    if p.returncode:return {'action':'inspection_failed','exit_code':p.returncode}
    matches=json.loads(p.stdout)
    if len(matches)!=1:return {'action':'no_unique_owned_listener','match_count':len(matches)}
    match=matches[0];pid=match['pid'];proc=Path('/proc')/str(pid)
    try:
        fd=os.pidfd_open(pid)
        try:
            assert (proc/'comm').read_text().strip()=='sshd'
            ids=next(x for x in (proc/'status').read_text().splitlines() if x.startswith('Uid:')).split()[1:]
            assert all(int(x)==os.getuid()==UID for x in ids)
            assert (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==match['starttime']
            signal.pidfd_send_signal(fd,signal.SIGTERM)
        finally:os.close(fd)
        return {'action':'terminated_stale_owned_api_ssh','pid':pid}
    except (OSError,AssertionError,StopIteration) as error:
        return {'action':'identity_changed_or_unavailable','error_type':type(error).__name__}


if __name__=='__main__':
    assert os.getuid()==UID,'Run as sunjh, never as root'
    os.umask(0o077);ROOT.mkdir(parents=True,exist_ok=True)
    failures=0;repairs=[]
    while True:
        healthy,detail=probe()
        failures=0 if healthy else failures+1
        event={'time':time.time(),'port':PORT,'healthy':healthy,'consecutive_failures':failures,**detail}
        repairs=[t for t in repairs if time.time()-t<3600]
        if failures>=2 and len(repairs)<6:
            event['recovery']=recover()
            if event['recovery']['action']=='terminated_stale_owned_api_ssh':repairs.append(time.time())
            failures=0
        temporary=ROOT/'relay-health.tmp'
        temporary.write_text(json.dumps(event,indent=2));temporary.replace(ROOT/'relay-health.json')
        with (ROOT/'relay-health.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
        time.sleep(30)
