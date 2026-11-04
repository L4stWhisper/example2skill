"""Small synthetic non-GPU author/executor forward check; no held-out task."""
import base64
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[3];LAB=Path(__file__).parent
sys.path.insert(0,str(LAB))
from deploy_cumulative_experiment import remote,COMMON

SERVER='/data/sunjh/example2skill/generality-smoke-20261025'
OUT=ROOT/'outputs/gpu/generality-smoke-20261025'
SKILL=ROOT/'experiments/gpu/method_candidates/algorithm-first-v1/example2skill'

DRIVER=r'''
import hashlib,importlib.util,json,os,shutil,sys,time
from pathlib import Path
r=Path(ROOT);sys.path.insert(0,str(r));import loop
loop.BASE=r;loop.C=dict(loop.C,uid_base=110000)
def verify(work,receipt):
 for name,digest in receipt['files'].items():
  assert hashlib.sha256((work/name).read_bytes()).hexdigest()==digest,name
author=r/'author-work';a=json.loads((author/'episode.json').read_text())
loop.container('author',author,r/'runs/author',loop.author_argv(),gpu=False,seconds=300)
verify(author,a)
s=author/'generated/evidence-report-writing';assert (s/'SKILL.md').is_file()
assert not any(p.is_symlink() for p in s.rglob('*'))
records=r/'author-records';records.mkdir(exist_ok=True)
relocated=[];skill_before=hashlib.sha256((s/'SKILL.md').read_bytes()).hexdigest()
for name in ['evidence.json','generation.json','executor-task.md','research']:
 source=s/name
 if source.exists():
  assert name not in (s/'SKILL.md').read_text(),'Linked resource requires author revision, not relocation'
  target=records/name;assert not target.exists();source.rename(target);relocated.append(name)
assert hashlib.sha256((s/'SKILL.md').read_bytes()).hexdigest()==skill_before
loop.save(r/'metadata-relocation.json',{'files':relocated,'skill_text_modified':False})
assert all(p.suffix=='.md' for p in s.rglob('*') if p.is_file())
work=r/'executor-work';shutil.copytree(r/'executor-template',work);shutil.copytree(s,work/'task-skill')
ep=json.loads((work/'episode.json').read_text())
for p in (work/'task-skill').rglob('*.md'):ep['files'][p.relative_to(work).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
# This diagnostic uses the existing native CLI launcher, whose episode-based
# read-only GPU schema requires ref/scorer/tools. Keep the generic receipt
# outside the role workspace and verify it after replay; this is a tool smoke,
# not a claim of a production read-only cross-domain runner.
(work/'episode.json').unlink();loop.save(r/'executor-package-receipt.json',ep)
loop.C=dict(loop.C,executor_forbidden_files=['private/models.env','author-work/artifact/example.md','author-work/generated/evidence-report-writing/SKILL.md'])
prompt='Read TASK.md, brief.md, sources.md and task-skill/SKILL.md. Write report.md and a brief execution-report.md. No GPU use. Do not read the author example or other workspaces. This is an upper-bound task budget, not a required continuous search.'
loop.container('executor',work,r/'runs/executor',['dsh','--profile','headless','--json'],prompt=prompt,gpu=False,seconds=240)
verify(work,ep)
report=(work/'report.md').read_text();assert len(report)>200
launch=json.loads((r/'runs/executor/launch.json').read_text())
assert all(launch['answer_isolation'].values())
probe=r/'probe-work';shutil.copytree(r/'executor-template',probe);shutil.copytree(s,probe/'task-skill')
(probe/'sources.md').write_text('Batch A: 200 records, 8 missing. Batch B: 200 records, 14 missing. Observational batches; methods and sampling design unknown. No significance testing is available.')
probe_ep=json.loads((probe/'episode.json').read_text());(probe/'episode.json').unlink()
for p in [probe/'sources.md',*list((probe/'task-skill').rglob('*.md'))]:probe_ep['files'][p.relative_to(probe).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
loop.C=dict(loop.C,executor_forbidden_files=['private/models.env','author-work/artifact/example.md','executor-work/report.md'])
loop.container('executor',probe,r/'runs/probe',['dsh','--profile','headless','--json'],prompt=prompt,gpu=False,seconds=240)
verify(probe,probe_ep);assert (probe/'report.md').is_file()
result={'passed':True,'model_tools_completed':True,'separate_roles':True,'example_isolation_checks':launch['answer_isolation'],
 'public_input_hashes_unchanged':True,'task_family':'Evidence-grounded report writing','gpu_used':False,
 'artifact_reproduction_or_transfer_benefit_proved':False,'requires_manual_quality_review':True,
 'runtime_scope':'CLI forward smoke with post-execution integrity checks; not a production non-GPU runner',
 'derived_probe_completed':True,'metadata_relocated_without_skill_text_edits':relocated,
 'finished_at':time.time(),'report_sha256':hashlib.sha256((work/'report.md').read_bytes()).hexdigest(),
 'skill_files':{p.relative_to(s).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in s.rglob('*.md')}}
loop.save(r/'result.json',result)
'''


def main():
    if OUT.exists():raise FileExistsError(OUT)
    bundle=OUT/'bundle';bundle.mkdir(parents=True)
    for name in ['loop.py','native_backend.py','model_relay.py','full_window.py','search_contract.py']:
        shutil.copyfile(LAB/name,bundle/name)
    for name in ['model_config.py','native_config.py']:shutil.copyfile(ROOT/'experiments/gpu'/name,bundle/name)
    shutil.copyfile(ROOT/'skills/example2skill/scripts/bench.py',bundle/'bench.py')
    old=ROOT/'outputs/gpu/cumulative-example-only-v1-20261023/frozen/bundle/config.json'
    config=json.loads(old.read_text());config.update(base=SERVER,executor_forbidden_files=['private/models.env'])
    (bundle/'config.json').write_text(json.dumps(config))
    materials=bundle/'materials';materials.mkdir()
    (materials/'example.md').write_text('# Missing records in two batches\n\n## Finding\nBatch B has a lower observed missing-record rate than A.\n\n## Evidence\nEach batch has 120 records. A has 18 missing (15%); B has 6 (5%). The gap is 10 percentage points.\n\n## Limits\nThese observational counts do not identify a cause. The collection methods and representativeness are unknown.\n',encoding='utf-8')
    (materials/'brief.md').write_text('Write a concise evidence-grounded Markdown report for technical readers. State the rates and absolute percentage-point gap, separate observation from causal claims, and explain limits. Use only sources.md; do not invent methods or significance tests.',encoding='utf-8')
    (materials/'sources.md').write_text('Batch A: 120 records, 18 missing. Batch B: 120 records, 6 missing. These are observational batches. Collection methods, sampling design and representativeness are unknown. No other results are available.',encoding='utf-8')
    manifest={'schema_version':1,'task_id':'missing-record-report','task_family':'Evidence-grounded report writing',
              'skill_name':'evidence-report-writing','deliverable':'report.md','executor_budget_seconds':240,
              'quality_contract':{'hard_constraints':['Use supplied facts only','No causal or significance claims beyond evidence'],
                                  'dimensions':['correct arithmetic','evidence-to-claim connection','limitations','technical-reader clarity'],
                                  'evaluation':'Independent fixture checks and manual rubric review; no scalar reference'},
              'files':[{'source':'example.md','dest':'artifact/example.md','audience':'author'},
                       {'source':'brief.md','dest':'brief.md','audience':'both'},
                       {'source':'sources.md','dest':'sources.md','audience':'both'}]}
    path=materials/'manifest.json';path.write_text(json.dumps(manifest))
    spec=importlib.util.spec_from_file_location('generic_prepare',SKILL/'scripts/prepare_episode.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.prepare(path,materials,bundle/'author-work','author',meta_skill=SKILL)
    module.prepare(path,materials,bundle/'executor-template','executor')
    (bundle/'run_smoke.py').write_text('ROOT='+repr(SERVER)+'\n'+DRIVER)
    archive=OUT/'smoke.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in bundle.rglob('*'):
            if p.is_file():tar.add(p,arcname=p.relative_to(bundle).as_posix())
    remote('from pathlib import Path\nassert not Path('+repr(SERVER)+').exists()')
    subprocess.run(['C:/Windows/System32/OpenSSH/scp.exe',*COMMON,str(archive),'laba100:'+SERVER+'.tar.gz'],check=True,timeout=120)
    code='ROOT='+repr(SERVER)+'\nENV='+repr(base64.b64encode((ROOT/'experiments/gpu/.env').read_bytes()).decode())+'\n'+r'''
import base64,os,subprocess,tarfile,shlex
from pathlib import Path,PurePosixPath
os.umask(0o077);r=Path(ROOT);assert not r.exists();r.mkdir(mode=0o700)
with tarfile.open(ROOT+'.tar.gz') as tar:
 for item in tar.getmembers():assert item.isfile() and not PurePosixPath(item.name).is_absolute() and '..' not in PurePosixPath(item.name).parts
 tar.extractall(r,filter='data')
(r/'private').mkdir();(r/'private/models.env').write_bytes(base64.b64decode(ENV));(r/'private/models.env').chmod(0o600)
for name in ['cache/tmp','coordinator-home']:(r/name).mkdir(parents=True)
command=['docker','run','--name','e2s-generality-smoke-20261025','--init','--network','host','--env','TMUX=host-generality-smoke',
 '--env','HOME='+str(r/'coordinator-home'),'--env','TMPDIR='+str(r/'cache/tmp'),
 '--mount','type=bind,source='+str(r)+',target='+str(r),
 '--mount','type=bind,source=/data/sunjh/example2skill/runtime/zcode-3.14.4,target=/opt/e2s-runtime/zcode-3.14.4,readonly',
 'e2s-cumulative:20261020-dev1','/opt/venv/bin/python',str(r/'run_smoke.py')]
subprocess.run(['tmux','new-session','-d','-s','e2s-generality-smoke-20261025','bash','-c',shlex.join(command)+' > '+shlex.quote(str(r/'smoke.log'))+' 2>&1'],check=True)
print('Non-GPU independent author/executor smoke started; no held-out benchmark.')
'''
    remote(code)


if __name__=='__main__':main()
