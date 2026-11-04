"""School-side tmux worker for the fixed-command A100 package endpoint."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/data/sunjh/example2skill/runtime-staging')
KEY=Path('/home/sunjh/.config/example2skill/a100-vpn/runtime-transfer-ed25519')
SOCKET=Path('/data/sunjh/example2skill/network/runtime-transfer-control.sock')
OPTIONS=['-F','/dev/null','-i',str(KEY),'-o','Port=22241','-o','BatchMode=yes',
         '-o','IdentitiesOnly=yes','-o','IdentityAgent=none','-o','StrictHostKeyChecking=yes',
         '-o','HostKeyAlias=e2s-laba100','-o','UserKnownHostsFile=/home/sunjh/.config/example2skill/a100-vpn/known_hosts',
         '-o','ConnectTimeout=60','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=10',
         '-o','ControlMaster=auto','-o','ControlPersist=600','-o','ControlPath='+str(SOCKET)]
PEER='sunjh@127.0.0.1'


def save(value):
    value['observed_at']=time.time()
    temporary=ROOT/'transfer-status.tmp';temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(ROOT/'transfer-status.json')
    print(json.dumps(value),flush=True)


def rpc(request):
    p=subprocess.run(['ssh',*OPTIONS,PEER,'runtime-transfer'],input=json.dumps(request)+'\n',
                     capture_output=True,text=True,timeout=240)
    if p.returncode:raise RuntimeError('Fixed-command SSH request failed')
    result=json.loads(p.stdout)
    if not result.get('ok'):raise RuntimeError('Fixed-command RPC rejected request')
    return result


def upload(name,offset,info,confirmed):
    p=subprocess.Popen(['ssh',*OPTIONS,PEER,'runtime-transfer'],stdin=subprocess.PIPE,
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        p.stdin.write((json.dumps({'action':'upload','name':name,'offset':offset})+'\n').encode())
        sent=offset;checkpoint=time.monotonic()
        with (ROOT/name).open('rb') as source:
            source.seek(offset)
            while True:
                chunk=source.read(1024*1024)
                if not chunk:break
                p.stdin.write(chunk);sent+=len(chunk)
                if time.monotonic()-checkpoint>=15:
                    save({'phase':'transferring','file':name,'source_bytes_written_to_ssh':sent,
                          'file_bytes':info['bytes'],'confirmed_destination_bytes':confirmed})
                    checkpoint=time.monotonic()
        p.stdin.close();p.stdin=None
        out,err=p.communicate(timeout=240)
        if p.returncode:raise RuntimeError('Package stream SSH failed')
        response=json.loads(out)
        if not response.get('ok') or not response.get('sha256_verified'):raise RuntimeError('Destination package hash mismatch')
    finally:
        if p.poll() is None:p.kill();p.wait()


def main():
    verified=json.loads((ROOT/'verified.json').read_text())
    if not verified.get('verified'):raise RuntimeError('Campus staging not verified')
    files=json.loads((ROOT/'manifest.json').read_text())['files']
    for name,info in files.items():
        with (ROOT/name).open('rb') as source:
            if hashlib.file_digest(source,'sha256').hexdigest()!=info['sha256']:raise RuntimeError('Campus source changed')
    total=sum(info['bytes'] for info in files.values())
    until=time.monotonic()+12*3600
    while time.monotonic()<until:
        try:
            remote=rpc({'action':'stat','verify':True})['files']
            confirmed=sum(item['bytes'] for item in remote.values())
            complete=sum(files[name]['bytes'] for name,item in remote.items() if item['verified'])
            save({'phase':'verified_destination_status','destination_bytes':confirmed,'verified_bytes':complete,'total_bytes':total})
            pending=[name for name in files if not remote[name]['verified']]
            if not pending:
                response=rpc({'action':'activate'})
                receipt={'phase':'offline_build_activated','verified_bytes':total,'activation':response}
                save(receipt);(ROOT/'transfer-complete.json').write_text(json.dumps(receipt,indent=2))
                subprocess.run(['ssh','-F','/dev/null','-S',str(SOCKET),'-O','exit','-p','22241',PEER],capture_output=True)
                if response.get('temporary_key_revoked'):
                    KEY.unlink(missing_ok=True);KEY.with_suffix('.pub').unlink(missing_ok=True)
                return
            for name in sorted(pending,key=lambda n:files[n]['bytes'],reverse=True):
                size=remote[name]['bytes']
                offset=size if size<files[name]['bytes'] else 0
                upload(name,offset,files[name],confirmed)
                confirmed+=files[name]['bytes']-size
                save({'phase':'package_verified','file':name,'sha256_verified':True,'destination_bytes':confirmed,'total_bytes':total})
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
            save({'phase':'retrying','error_type':type(error).__name__})
            time.sleep(15)
    raise TimeoutError('Twelve-hour package preparation deadline exceeded')


if __name__=='__main__':main()
