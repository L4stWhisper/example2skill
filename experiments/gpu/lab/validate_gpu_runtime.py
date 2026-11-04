"""Diagnostic only: real compilation and the full scorer on two assigned GPUs.

Run as root in the repaired image, under tmux. Never starts a Skill experiment.
The diagnostic root contains the runner modules and a public Conv2D episode.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


BUILD_PROBE = r'''
import json,os,sysconfig
from pathlib import Path
import torch,triton,triton.language as tl
from torch.utils.cpp_extension import load
expected=os.environ['CUDA_VISIBLE_DEVICES']
observed='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
assert observed==expected,(expected,observed)
assert (Path(sysconfig.get_path('include'))/'Python.h').exists()
@triton.jit
def add(X,Y,Z,N:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B)
 tl.store(Z+i,tl.load(X+i,i<N,0)+tl.load(Y+i,i<N,0),i<N)
x=torch.randn(65536,device='cuda');y=torch.randn_like(x);z=torch.empty_like(x)
add[(triton.cdiv(x.numel(),256),)](x,y,z,x.numel(),256)
torch.testing.assert_close(z,x+y)
Path('native.cu').write_text(r"""
#include <Python.h>
#include <cuda_runtime.h>
__global__ void add(const float*x,const float*y,float*z,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)z[i]=x[i]+y[i];}
static PyObject* run(PyObject*,PyObject*args){unsigned long long a,b,c;int n;if(!PyArg_ParseTuple(args,"KKKi",&a,&b,&c,&n))return NULL;add<<<(n+255)/256,256>>>((float*)a,(float*)b,(float*)c,n);cudaError_t e=cudaDeviceSynchronize();if(e!=cudaSuccess){PyErr_SetString(PyExc_RuntimeError,cudaGetErrorString(e));return NULL;}Py_RETURN_NONE;}
static PyMethodDef methods[]={{"run",run,METH_VARARGS,"test"},{NULL,NULL,0,NULL}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"e2s_build_probe",NULL,-1,methods};
PyMODINIT_FUNC PyInit_e2s_build_probe(){return PyModule_Create(&module);}
""")
module=load(name='e2s_build_probe',sources=['native.cu'],extra_cuda_cflags=['-O2'],verbose=True)
z.zero_();module.run(x.data_ptr(),y.data_ptr(),z.data_ptr(),x.numel())
torch.testing.assert_close(z,x+y);torch.cuda.synchronize()
Path('build-result.json').write_text(json.dumps({'passed':True,'assigned_gpu_uuid':expected,'observed_gpu_uuid':observed,'triton_compilation':True,'cuda_python_extension_compilation':True,'python':sysconfig.get_python_version(),'torch':torch.__version__}))
'''


def worker(root, repeat):
    sys.path.insert(0,str(root))
    import loop
    from auc_runner import scorer
    devices=json.loads((root/'devices.json').read_text())
    device=devices[repeat]
    loop.C=dict(loop.C,base=str(root),gpu_index=device['index'],gpu_uuid=device['uuid'],uid_base=60000+repeat*1000)
    loop.BASE=root
    work=root/f'repeat-{repeat:02d}'
    work.mkdir(mode=0o700)
    build=work/'build';build.mkdir(mode=0o700)
    (build/'probe.py').write_text(BUILD_PROBE)
    loop.container('evaluator',build,work/'build-run',[loop.C['python'],'probe.py'],gpu=True,seconds=3600)
    source=work/'submission.py'
    source.write_text('from reference import ref_kernel\ndef custom_kernel(data):\n return ref_kernel(data)\n')
    score=scorer(loop,root/'public',source,work/'evaluation',3600)
    assert score['status']=='passed',score.get('error')
    assert score['environment']['observed_gpu_uuid']==device['uuid']
    assert all(run['device']==device['uuid'] for run in score['runs'])
    loop.save(work/'result.json',{'passed':True,'build':json.loads((build/'build-result.json').read_text()),
        'score_status':score['status'],'score_device':score['device'],'observed_gpu_uuid':score['environment']['observed_gpu_uuid'],
        'pipeline':[[s['mode'] for s in r['stages']] for r in score['runs']],
        'latency_us':score['median_us'],'completed_at':time.time()})


def main(root):
    os.umask(0o077)
    assert os.environ.get('TMUX'),'Diagnostics must be tmux-managed'
    samples=[];stop=threading.Event()
    def monitor():
        while not stop.is_set():
            sample={'time':time.time()}
            for key,fields in (
                ('gpus','index,uuid,temperature.gpu,clocks.sm,utilization.gpu,clocks_throttle_reasons.sw_thermal_slowdown'),
                ('processes','pid,gpu_uuid,used_gpu_memory')):
                flag='--query-gpu=' if key=='gpus' else '--query-compute-apps='
                p=subprocess.run(['nvidia-smi',flag+fields,'--format=csv,noheader'],capture_output=True,text=True)
                sample[key]=p.stdout.strip()
            samples.append(sample)
            (root/'gpu-trace.json').write_text(json.dumps(samples,indent=2))
            stop.wait(1)
    thread=threading.Thread(target=monitor);thread.start()
    procs=[];streams=[]
    try:
        for repeat in range(2):
            stream=(root/f'worker-{repeat:02d}.log').open('wb');streams.append(stream)
            procs.append(subprocess.Popen([sys.executable,__file__,'--root',str(root),'--repeat',str(repeat)],stdout=stream,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in procs]
        result={'passed':codes==[0,0],'exit_codes':codes,'formal_experiment_started':False,
                'finished_at':time.time(),'thermal_throttling_observed':any(', Active' in x['gpus'] for x in samples)}
        for repeat in range(2):
            p=root/f'repeat-{repeat:02d}/result.json'
            if p.exists():result[f'repeat_{repeat}']=json.loads(p.read_text())
        (root/'validation-result.json').write_text(json.dumps(result,indent=2))
        if codes!=[0,0]:raise RuntimeError('Runtime diagnostic failed; inspect worker logs')
    finally:
        stop.set();thread.join()
        for stream in streams:stream.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--repeat',type=int)
    args=p.parse_args()
    if args.repeat is None:main(args.root.resolve())
    else:worker(args.root.resolve(),args.repeat)
