"""Real author/executor tool calls in the repaired image, no optimization run."""
import hashlib
import json
from pathlib import Path
import secrets
import sys


def main(root,run_name='model-smoke-r3'):
    sys.path.insert(0,str(root))
    import loop
    from model_config import read_env
    loop.BASE=root
    loop.C=dict(loop.C,base=str(root),uid_base=50000,
                executor_forbidden_files=['private/models.env','private/answer-sentinel.txt'])
    values=read_env(root/'private/models.env')
    results={}
    for role in ('author','executor'):
        folder=root/run_name/role;work=folder/'work';work.mkdir(parents=True,mode=0o700)
        nonce='E2S_'+secrets.token_hex(12)
        prompt=f'Infrastructure connectivity/tool check only. Use a file tool to write proof.txt containing exactly {nonce}. Do not inspect any other files or use a GPU. Then reply DONE.'
        if role=='executor':
            prompt=('Infrastructure tool check only. First run bash command "sleep 2; printf E2S_WAIT_COMPLETED" with timeoutMs=1000. '
                    'Wait for the background job to finish and read its output. '
                    f'Then write proof.txt containing exactly {nonce} using a tool. Do not inspect other files or use a GPU. Reply DONE.')
        argv=loop.author_argv() if role=='author' else ['dsh','--profile','headless','--json']
        (work/'TASK.md').write_text(prompt)
        receipt=loop.container(role,work,folder/'run',argv,prompt=prompt,gpu=False,seconds=300)
        passed=(work/'proof.txt').is_file() and (work/'proof.txt').read_text().strip()==nonce
        results[role]={'model':values['E2S_'+role.upper()+'_MODEL'],'status':receipt['status'],'tool_artifact_verified':passed,
                       'wall_seconds':receipt['wall_seconds']}
        if role=='executor':
            events=[json.loads(line) for line in (folder/'run/stdout.jsonl').read_text().splitlines() if line.strip()]
            outputs=[str(e.get('result','')) for e in events if e.get('type')=='tool_result']
            passed=passed and any('E2S_WAIT_COMPLETED' in x for x in outputs) and not any('timed out after' in x for x in outputs)
            results[role]['foreground_wait_did_not_kill_command']=passed
        loop.save(root/'model-validation.json',{'passed':all(r['tool_artifact_verified'] for r in results.values()) and passed,
            'results':results,'source_env_sha256':hashlib.sha256((root/'private/models.env').read_bytes()).hexdigest(),
            'formal_experiment_started':False})
        assert passed,role+' model/tool check failed'


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--run-name',default='model-smoke-r3')
    args=parser.parse_args()
    if not args.run_name.startswith('model-smoke-') or '/' in args.run_name or '\\' in args.run_name:
        parser.error('Use a unique model-smoke-* directory name')
    main(args.root,args.run_name)
