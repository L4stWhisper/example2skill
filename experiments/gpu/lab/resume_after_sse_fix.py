"""Archive failed preflight evidence and resume the authorized unstarted training."""
import json
from pathlib import Path
import shlex
import subprocess
import time


def main():
    root = Path('/data/sunjh/example2skill/cumulative-v3-20261019')
    setup = root.parent / 'setup-sse-compat'
    tests = json.loads((setup / 'test-result.json').read_text())
    assert tests['exit_code'] == 0
    name = 'e2s-cumulative-v3-20261019'
    running = subprocess.check_output(['docker', 'inspect', name, '--format', '{{.State.Running}}'], text=True).strip()
    assert running == 'false'
    session = 'e2s-cumulative-v3'
    assert subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode != 0
    probe = r'''
import fcntl,hashlib,json,time
from pathlib import Path
r=Path('/audit');lock=(r/'loop.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not list((r/'training').glob('round-*')), 'Never restart a trained run'
assert json.loads((r/'status.json').read_text())['phase']=='blocked_or_failed'
p=sorted(r.glob('stream-fixed-*'))[-1]
results=json.loads((p/'result.json').read_text())
assert len(results)==2 and all(x.get('status')=='completed' and x.get('proof_verified') for x in results)
policy=json.loads((r/'protocol-freeze.json').read_text())
for name,digest in policy['files'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==digest,name
assert hashlib.sha256((r/'private/models.env').read_bytes()).hexdigest()==policy['source_env_sha256']
archive=r/'attempt-archive'/('failed-preflight-'+str(int(time.time())))
archive.mkdir(parents=True,mode=0o700)
for name in ['preflight','started.json','status.json','gpu-before-start.json']:
 p=r/name
 if p.exists():p.rename(archive/name)
receipt={'reason':'identical pre-content duplicate message_start from API relay','training_previously_started':False,'old_evidence':str(archive),'runtime_image':'e2s-cumulative:20261020-sse1','input_hashes_verified':True,'model_config_unchanged':True,'resumed_at':time.time()}
(r/'runtime-recovery.json').write_text(json.dumps(receipt,indent=2))
(r/'status.json').write_text(json.dumps({'phase':'waiting_network_stability','updated_at':time.time()}))
print(json.dumps(receipt))
'''
    result = subprocess.run(['docker','run','--rm','--network','none','--read-only','--entrypoint','/opt/venv/bin/python',
        '--mount','type=bind,source='+str(root)+',target=/audit','e2s-cumulative:20261020-sse1','-c',probe],capture_output=True,text=True,timeout=30)
    if result.returncode:
        raise RuntimeError('Safe recovery verification failed: '+result.stderr[-1500:])
    print(result.stdout)
    launch = root / 'launch.sh'
    before = launch.read_text()
    assert before.count('e2s-cumulative:20261019') == 1
    assert 'network_gate.py' in before
    (root / 'launch.before-sse-fix.sh').write_text(before)
    launch.write_text(before.replace('e2s-cumulative:20261019','e2s-cumulative:20261020-sse1'))
    subprocess.run(['docker','rename',name,name+'-preflight-failed-'+str(int(time.time()))],check=True)
    command = 'exec bash '+shlex.quote(str(launch))+' >> '+shlex.quote(str(root/'coordinator.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,'bash','-c',command],check=True)
    # The earlier monitor stops on a failed preflight, so create a new one.
    monitor = 'e2s-cumulative-monitor'
    if subprocess.run(['tmux','has-session','-t',monitor],capture_output=True).returncode:
        subprocess.run(['tmux','new-session','-d','-s',monitor,'python3 '+str(root/'monitor_operator.py')+' --root '+str(root)+' --interval 900'],check=True)
    print(json.dumps({'queue_resumed':True,'runtime_image':'e2s-cumulative:20261020-sse1'}))


if __name__ == '__main__':
    main()
