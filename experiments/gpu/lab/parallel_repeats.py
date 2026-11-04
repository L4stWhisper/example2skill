"""Two process-isolated GPU searches with separate globals and a start barrier."""
import json
from pathlib import Path
import subprocess
import sys
import time


def verify_parallel_runtime(loop, root, policy):
    """Real dropped-UID GPU/peer-file probes, before any search budget starts."""
    folder=root/'preflight/dual-gpu';folder.mkdir(parents=True,mode=0o700)
    for repeat in range(2):
        work=folder/f'repeat-{repeat:02d}'/'work';work.mkdir(parents=True,mode=0o700)
        (work/'probe.txt').write_text('private peer isolation sentinel')
    processes=[]
    for repeat in range(2):
        processes.append(subprocess.Popen([sys.executable,str(root/'parallel_repeats.py'),
            '--root',str(root),'--repeat',str(repeat),'--preflight']))
    codes=[process.wait() for process in processes]
    if codes!=[0,0]:raise RuntimeError('Dual GPU isolation preflight failed')
    results=[json.loads((folder/f'repeat-{i:02d}'/'work/hardware.json').read_text()) for i in range(2)]
    receipts=[json.loads((folder/f'repeat-{i:02d}'/'run/receipt.json').read_text()) for i in range(2)]
    assert receipts[0]['uid']!=receipts[1]['uid']
    for repeat,result in enumerate(results):
        assert result['visible_gpu_count']==1 and not result['peer_readable']
        assert result['cuda_visible_devices']==policy['gpu_devices'][repeat]['uuid']
        assert result['observed_gpu_uuid']==policy['gpu_devices'][repeat]['uuid']
        build=json.loads((folder/f'repeat-{repeat:02d}'/'work/build-result.json').read_text())
        assert build['triton_compilation'] and build['cuda_python_extension_compilation']
    loop.save(folder/'result.json',{'passed':True,'results':results,'uids':[r['uid'] for r in receipts],
        'answer_isolation':[r['answer_isolation'] for r in receipts]})


def worker_preflight(root, repeat):
    sys.path.insert(0,str(root))
    import loop
    policy=json.loads((root/'protocol-freeze.json').read_text());device=policy['gpu_devices'][repeat]
    loop.BASE=root
    folder=root/'preflight/dual-gpu';work=folder/f'repeat-{repeat:02d}'/'work'
    peer=folder/f'repeat-{1-repeat:02d}'/'work/probe.txt'
    loop.C=dict(loop.C,gpu_index=device['index'],gpu_uuid=device['uuid'],uid_base=40000+repeat*1000)
    loop.C['executor_forbidden_files']=[*loop.C['executor_forbidden_files'],peer.relative_to(root).as_posix()]
    from validate_gpu_runtime import BUILD_PROBE
    code='PEER='+repr(str(peer))+'\n'+BUILD_PROBE+'\n'+'''import json,os,torch
from pathlib import Path
assert torch.cuda.is_available()
x=torch.ones(8,device='cuda');torch.cuda.synchronize()
data={'visible_gpu_count':torch.cuda.device_count(),'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'observed_gpu_uuid':'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-'),'peer_readable':os.access(PEER,os.R_OK),'sum':x.sum().item()}
Path('hardware.json').write_text(json.dumps(data))
'''
    (work/'probe.py').write_text(code)
    loop.container('executor',work,folder/f'repeat-{repeat:02d}'/'run',
                   [loop.C['python'],'probe.py'],gpu=True,seconds=3600)


def execute_parallel(loop, root, policy, stage, skill, hashes, state):
    folder=stage/'parallel';folder.mkdir(mode=0o700)
    processes=[];streams=[]
    try:
        state('preparing_parallel_executors',stage=int(stage.name.split('-')[-1])+1,total_stages=policy['stages'],
              parallel_executions=2,gpu_devices=policy['gpu_devices'])
        for repeat in range(2):
            stream=(folder/f'repeat-{repeat:02d}.log').open('wb');streams.append(stream)
            command=[sys.executable,str(root/'parallel_repeats.py'),'--root',str(root),
                     '--stage',str(stage), '--repeat',str(repeat)]
            processes.append(subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT))
        released=False
        while True:
            for repeat,process in enumerate(processes):
                if process.poll() not in (None,0):
                    raise RuntimeError(f'Parallel executor {repeat+1} failed; inspect its worker-status.json')
            if not released and all((folder/f'repeat-{i:02d}.ready.json').exists() for i in range(2)):
                if loop.skill_hashes(skill)!=hashes:raise RuntimeError('Skill changed before parallel handoff')
                loop.save(folder/'start.json',{'released_at':time.time(),'executor_budget_s':policy['executor_seconds'],
                    'reference_and_workspace_preparation_outside_budget':True})
                state('training_executors',stage=int(stage.name.split('-')[-1])+1,total_stages=policy['stages'],
                      parallel_executions=2,gpu_devices=policy['gpu_devices'])
                released=True
            if all(process.poll()==0 for process in processes):break
            time.sleep(.2)
        if not released:raise RuntimeError('Workers exited before the search start barrier')
        results=[json.loads((stage/'executions'/f'repeat-{i:02d}'/'result.json').read_text()) for i in range(2)]
        if loop.skill_hashes(skill)!=hashes:raise RuntimeError('Skill changed between parallel repeats')
        loop.save(stage/'partial-results.json',results)
        return results
    except BaseException:
        loop.save(folder/'abort.json',{'time':time.time(),'reason':'parallel worker failure'})
        for process in processes:
            if process.poll() is None:process.terminate()
        for process in processes:process.wait()
        raise
    finally:
        for stream in streams:stream.close()


def worker(root, stage, repeat):
    import os
    import signal
    os.umask(0o077)
    sys.path.insert(0,str(root))
    import loop
    from auc_runner import execute
    loop.BASE=root
    policy=json.loads((root/'protocol-freeze.json').read_text())
    device=policy['gpu_devices'][repeat]
    index=int(stage.name.split('-')[-1])
    loop.C=dict(loop.C,gpu_index=device['index'],gpu_uuid=device['uuid'],
                uid_base=20000+index*2000+repeat*1000)
    loop.C.pop('executor_command_limits',None)
    loop.C['executor_command_policy']='budget_only'
    folder=stage/'parallel';output=stage/'executions'/f'repeat-{repeat:02d}'
    def cancelled(signum, frame):raise RuntimeError('Parallel worker cancelled')
    signal.signal(signal.SIGTERM,cancelled)
    def ready(work):
        peer=stage/'executions'/f'repeat-{1-repeat:02d}'/'executor/TASK.md'
        loop.save(folder/f'repeat-{repeat:02d}.ready.json',{'ready_at':time.time(),
            'gpu_uuid':device['uuid'],'physical_gpu_index':device['index']})
        while not (folder/'start.json').exists():
            if (folder/'abort.json').exists():raise RuntimeError('Parallel barrier aborted')
            time.sleep(.1)
        if not peer.is_file():raise RuntimeError('Missing peer isolation probe')
        loop.C['executor_forbidden_files']=[*loop.C['executor_forbidden_files'],peer.relative_to(root).as_posix()]
    try:
        result=execute(loop,root,policy,'conv2d_v2',output,stage/'author/generated/gpu-kernel-opt',ready_gate=ready)
        loop.save(folder/f'repeat-{repeat:02d}.worker-status.json',{'status':'completed','gpu':device,
                    'result':str(output/'result.json'),'finished_at':time.time()})
    except BaseException as error:
        loop.save(folder/f'repeat-{repeat:02d}.worker-status.json',{'status':'failed','gpu':device,
                    'error':f'{type(error).__name__}: {error}','finished_at':time.time()})
        raise


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',type=Path);parser.add_argument('--repeat',type=int,choices=[0,1],required=True)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if args.preflight:worker_preflight(args.root,args.repeat)
    elif args.stage is None:parser.error('--stage is required for search')
    else:worker(args.root,args.stage,args.repeat)
