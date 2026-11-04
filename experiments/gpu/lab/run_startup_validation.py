"""Exercise the exact formal startup code, without starting formal training."""
import subprocess
from run_runtime_validation import SSH,PROXY,SERVER,ROOT

source=(ROOT/'experiments/gpu/lab/parallel_repeats.py').read_text(encoding='utf-8')
setup='from pathlib import Path\nroot=Path('+repr(SERVER)+')\n(root/"parallel_repeats.py").write_text('+repr(source)+')\n'+'''p=root/'author-template/artifact/submission.py';p.chmod(0o600)
failed=root/'preflight/dual-gpu'
archive=root/'preflight/dual-gpu-failed-r5'
if failed.exists():
 assert not archive.exists();failed.rename(archive)
'''
run='import sys\nsys.path.insert(0,'+repr(SERVER)+')\nfrom pathlib import Path\nimport json,loop\nfrom parallel_repeats import verify_parallel_runtime\nroot=Path('+repr(SERVER)+')\nverify_parallel_runtime(loop,root,json.loads((root/"protocol-freeze.json").read_text()))'
code='SETUP='+repr(setup)+'\nRUN='+repr(run)+'\nroot='+repr(SERVER)+'\n'+r'''
import subprocess,shlex,json
subprocess.run(['docker','run','--rm','--entrypoint','/opt/venv/bin/python','--network','none',
 '--mount','type=bind,source='+root+',target='+root,'e2s-cumulative:20261020-dev1','-c',SETUP],capture_output=True,text=True,check=True)
data=json.loads(subprocess.check_output(['gpustat','--json'],text=True))
assert all(not g.get('processes') for g in data['gpus'])
command=['docker','run','--name','e2s-startup-validation-r6','--init','--network','none','--gpus','all',
 '--env','TMUX=host-e2s-startup-validation-r6','--mount','type=bind,source='+root+',target='+root,
 'e2s-cumulative:20261020-dev1','/opt/venv/bin/python','-c',RUN]
subprocess.run(['tmux','new-session','-d','-s','e2s-startup-validation-r6','bash','-c',
 shlex.join(command)+' > '+shlex.quote(root+'/startup-validation-r6.log')+' 2>&1'],check=True)
print('Startup validation launched, not a formal optimization experiment.')
'''
p=subprocess.run([SSH,'-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ConnectTimeout=12',
 '-o','ProxyCommand='+PROXY,'laba100','python3 -'],input=code,encoding='utf-8',capture_output=True,timeout=45)
print(p.stdout);print(p.stderr);p.check_returncode()
