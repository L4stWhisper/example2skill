"""Bounded, restartable direct-Skill training, with isolated native AI agents.

Only Conv2D is packaged. Author/reviewer see the artifact; executors never do.
No model API keys enter image layers, command arguments, feedback, or receipts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import bench
from model_config import read_env
from native_config import configure

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / 'config.json').read_text())
BASE = Path(C['base'])
IMAGE = None


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def sha(path):
    if path.is_symlink():
        raise ValueError('Symlink outputs are not accepted')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(phase, **kw):
    save(BASE / 'status.json', {'phase': phase, 'updated_at': time.time(), **kw})


def skill_hashes(root):
    result = {}
    for p in root.rglob('*'):
        if p.is_symlink():
            raise ValueError('Skill symlink forbidden')
        if p.is_file():
            if p.suffix.lower() != '.md' or p.stat().st_size > 100000:
                raise ValueError('This experiment accepts bounded Markdown-only Skills')
            result[p.relative_to(root).as_posix()] = sha(p)
    if 'SKILL.md' not in result or not result or sum(p.stat().st_size for p in root.rglob('*.md')) > 160000:
        raise ValueError('Invalid task Skill')
    return result


def separate_author_metadata(author):
    """Keep requested author change records outside the executor-facing Skill."""
    source = author / 'generated/gpu-kernel-opt/changes.json'
    if not source.exists():
        return
    if source.is_symlink() or source.stat().st_size > 1000000:
        raise ValueError('Invalid author change record')
    json.loads(source.read_text())
    dest = author / 'changes.json'
    if dest.exists() and (dest.is_symlink() or dest.read_bytes() != source.read_bytes()):
        raise ValueError('Conflicting author change records')
    digest = sha(source)
    source.replace(dest)
    save(author.parent / 'metadata-relocation.json', {
        'source': 'author/generated/gpu-kernel-opt/changes.json',
        'destination': 'author/changes.json', 'sha256': digest,
        'reason': 'Separate author metadata from Markdown-only executor Skill',
        'skill_text_modified': False})


def gpu_gate(folder):
    command = [C['python'], '-m', 'gpustat', '--json'] if C.get('engine') == 'unix' else ['gpustat', '--json']
    r = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
    value = json.loads(r.stdout)
    save(folder / 'gpu-before.json', value)
    gpu = next(g for g in value['gpus'] if g['uuid'] == C['gpu_uuid'])
    if gpu.get('uuid') != C['gpu_uuid']:
        raise RuntimeError('Physical GPU identity changed')
    if gpu.get('processes') or gpu['memory.used'] >= gpu['memory.total']:
        raise RuntimeError('Assigned GPU occupied; never switch GPUs or force a launch')


def container(role, workspace, run, argv, prompt='', gpu=False, seconds=3600):
    if C.get('engine') == 'unix':
        from native_backend import run as native_run
        return native_run(C, BASE, role, workspace, run, argv, prompt, gpu, seconds, save, gpu_gate)
    receipt_path = run / 'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['status'] != 'completed':
            raise RuntimeError(f'Prior failed run requires inspection: {run.name}')
        return receipt
    if run.exists():
        raise RuntimeError(f'Unfinished run requires inspection: {run.name}')
    run.mkdir(parents=True, mode=0o700)
    state = run / 'state'
    state.mkdir(mode=0o700)
    (state / 'tmp').mkdir()
    env = os.environ.copy()
    native = {}
    if role in ('author', 'review', 'executor'):
        values = read_env(BASE / 'private/models.env')
        native = configure('author' if role == 'review' else role, values, state,
                           author_base_url=C['author_base_url'])
        if role != 'executor':
            native.update(ZCODE_DATA_BASE_DIR='/state',
                          ZCODE_PERSONAL_PROVIDER_CONFIG_FILE='/state/.zcode/v2/provider_config.json',
                          ZCODE_BUILTIN_PROVIDER_CONFIG_FILE='/opt/zcode/squashfs-root/resources/config/provider/zcode-builtin.json')
    env.update(native)
    name = 'e2s-lab-' + uuid.uuid4().hex[:16]
    cmd = ['docker', 'run', '--name', name, '--init', '-i', '--user', f'{os.getuid()}:{os.getgid()}',
           '--cap-drop=ALL', '--security-opt=no-new-privileges', '--shm-size=4g',
           '--workdir', '/workspace', '--mount', f'type=bind,source={workspace},target=/workspace',
           '--mount', f'type=bind,source={state},target=/state']
    # Public inputs and accepted Skill cannot be changed by the executing agent.
    if role == 'executor':
        for rel in ('ref', 'scorer', 'tools', 'task-skill', 'TASK.md', 'platform-contract.md', 'task-input.md', 'episode.json'):
            cmd += ['--mount', f'type=bind,source={workspace / rel},target=/workspace/{rel},readonly']
    if role in ('author', 'review'):
        cmd += ['--network', 'host']
    if gpu:
        gpu_gate(run)
        cmd += ['--gpus', 'device=' + C['gpu_uuid']]
    common = {'HOME': '/state', 'XDG_CACHE_HOME': '/state/cache', 'TMPDIR': '/state/tmp',
              'TORCH_EXTENSIONS_DIR': '/state/torch', 'TRITON_CACHE_DIR': '/state/triton',
              'DSH_HOME': '/state/dsh', 'DSH_AGENTS_HOME': '/state/agents',
              'DSH_PERMISSION_MODE': 'danger-full-access', 'DSH_TELEMETRY_DISABLED': '1',
              'NVIDIA_VISIBLE_DEVICES': C['gpu_uuid'] if gpu else 'void'}
    for k, v in common.items():
        cmd += ['--env', f'{k}={v}']
    for k in native:
        cmd += ['--env', k]
    cmd += [IMAGE, *argv]
    receipt = {'role': role, 'status': 'failed', 'container': name, 'image_id': IMAGE,
               'seconds_limit': seconds, 'gpu_uuid': C['gpu_uuid'] if gpu else None,
               'started_at': time.time()}
    save(run / 'launch.json', receipt)
    start = time.monotonic()
    try:
        with (run / 'stdout.jsonl').open('wb') as out, (run / 'stderr.log').open('wb') as err:
            r = subprocess.run(cmd, input=prompt.encode(), env=env, stdout=out, stderr=err, timeout=seconds)
        receipt['exit_code'] = r.returncode
        receipt['status'] = 'completed' if r.returncode == 0 else 'failed'
    except subprocess.TimeoutExpired:
        receipt['status'] = 'timeout'
    finally:
        clean = subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=30)
        receipt['cleanup_rc'] = clean.returncode
        if clean.returncode:
            receipt['status'] = 'cleanup_failed'
        receipt['wall_seconds'] = time.monotonic() - start
        save(receipt_path, receipt)
    if receipt['status'] != 'completed':
        raise RuntimeError(f'{role} did not finish: {receipt_path}')
    return receipt


def public_episode(dest, skill=None):
    if dest.exists():
        return
    shutil.copytree(HERE / 'public', dest)
    ep = json.loads((dest / 'episode.json').read_text())
    if skill:
        shutil.copytree(skill, dest / 'task-skill')
        shutil.copy2(HERE / 'task-input.md', dest / 'task-input.md')
        ep['task_skill_present'] = True
        ep['task_input_kind'] = 'reconstructed'
        ep['files']['task-input.md'] = sha(dest / 'task-input.md')
        for p, digest in skill_hashes(dest / 'task-skill').items():
            ep['files']['task-skill/' + p] = digest
        with (dest / 'TASK.md').open('a') as f:
            f.write('\nRead task-input.md. Use task-skill/SKILL.md. Deliver report.md and submission.py.\n')
        if 'TASK.md' in ep['files']:
            ep['files']['TASK.md'] = sha(dest / 'TASK.md')
    save(dest / 'episode.json', ep)


def evaluate(workspace, run, filename='submission.py'):
    report = workspace / 'coordinator-evaluation.json'
    if not report.exists():
        try:
            container('evaluator', workspace, run,
                      ['python', 'tools/bench.py', '--episode', '.', '--submission', filename,
                       '--repeat', str(C['repeats']), '--device', C['gpu_uuid'], '--output', 'coordinator-evaluation.json'],
                      gpu=True, seconds=C['evaluation_seconds'])
        except RuntimeError:
            # A valid correctness failure is training feedback, not infrastructure failure.
            receipt_path = run / 'receipt.json'
            receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
            if (not report.exists() or receipt.get('status') != 'failed'
                    or receipt.get('exit_code') != 1 or receipt.get('cleanup_rc') != 0):
                raise
    value = json.loads(report.read_text())
    bench.verify_inputs(workspace, json.loads((workspace / 'episode.json').read_text()))
    if value['submission_sha256'] != sha(workspace / filename):
        raise ValueError('Evaluation candidate hash mismatch')
    if value['status'] == 'passed':
        if [bench.accepted_score(r) for r in value['runs']] != value['samples_us']:
            raise ValueError('Invalid full-pipeline score')
    return value


def author_argv():
    return ['node', '/opt/zcode/squashfs-root/resources/glm/zcode.cjs', '--json',
            '--prompt', 'Read TASK.md and produce its requested deliverables.']


def controls():
    result = {}
    for label in ('reference', 'suboptimal'):
        status('control_' + label)
        work = BASE / 'controls' / label
        public_episode(work)
        candidate = work / 'submission.py'
        if not candidate.exists():
            if label == 'reference':
                candidate.write_text('from reference import ref_kernel\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n')
            else:
                shutil.copy2(HERE / 'author-input/artifact/submission.py', candidate)
        result[label] = evaluate(work, BASE / 'runs' / ('control-' + label))
        if result[label]['status'] != 'passed':
            raise RuntimeError('Control failed: ' + label)
    save(BASE / 'controls.json', result)
    return result


def training():
    control = controls()
    target = control['suboptimal']['median_us'] * C['target_ratio']
    previous_skill = HERE / 'initial-skill'
    previous_feedback = HERE / 'initial-feedback'
    best = None
    for index in range(C['max_rounds']):
        tag = f'round-{index:02d}'
        root = BASE / 'rounds' / tag
        root.mkdir(parents=True, exist_ok=True)
        author = root / 'author'
        if not author.exists():
            shutil.copytree(HERE / 'author-input', author)
            shutil.copytree(previous_skill, author / 'previous-skill')
            shutil.copytree(previous_feedback, author / 'feedback')
            if (HERE / 'case-analysis').exists():
                shutil.copytree(HERE / 'case-analysis', author / 'case-analysis')
            history = author / 'training-history'
            history.mkdir()
            for earlier in sorted((BASE / 'rounds').glob('round-*')):
                if earlier.name >= tag:
                    continue
                for part in ('feedback', 'review'):
                    source = earlier / part
                    if source.exists():
                        if any(p.is_symlink() for p in source.rglob('*')):
                            raise ValueError('Symlink in training history')
                        shutil.copytree(source, history / earlier.name / part)
            save(author / 'controls.json', control)
            (author / 'TASK.md').write_text('''You are the GPU task-Skill AUTHOR using Z-code + GLM-5.3.
The current user explicitly requests DIRECT optimization of the task Skill S;
this overrides older instructions in the frozen Example2Skill meta-skill that
request editing M. Read meta-skill/SKILL.md for artifact-to-procedure reasoning,
but do NOT edit M. You may autonomously inspect and judge ALL THREE sources:
(1) the complete example case: artifact/submission.py, public task/reference,
platform contract, and case-analysis/ when present;
(2) Conv2D experimental evidence: feedback/, training-history/, controls.json;
(3) the existing GPU optimization Skill: previous-skill/ and prior Skill versions
inside training-history/. Do not restrict yourself to feedback alone. Decide
which sources to inspect and compare; derive changes from the combined evidence.
General technical research is allowed; record sources and accidental answer exposure.
Historical AutoDL feedback is from a different GPU;
only the new lab controls/feedback are directly comparable.
Write generated/gpu-kernel-opt/SKILL.md and necessary Markdown references, plus
changes.json AT THE AUTHOR WORKSPACE ROOT (outside generated/gpu-kernel-opt/), explaining case/feedback/prior-Skill evidence -> transferable mechanism -> changed rule ->
expected behavior and falsification. No GPU execution in this answer-exposed role.
Aim for a GENERAL GPU operator optimization Skill across operators/devices,
whose independent executor approaches/exceeds the suboptimal Conv2D control.
Teach decision rules, numerical diagnostics, algorithm search, profiling and
measurement. Do not copy the answer, tuned shape-specific tables or a complete
kernel, or tell the executor to reconstruct the exemplar line by line. Derived
algorithmic knowledge is allowed when expressed as general guarded procedures.
Keep public task semantics and evaluator unchanged. Do not change task input X.
Only Conv2D supplies experimental selection feedback. This is NOT a ban on
general technical knowledge or analysis of the provided example and existing
Skills. Never seek Histogram or other held-out answers/feedback.
Produce a complete standalone Skill directory (Markdown only), not a diff.
''')
            author_episode = json.loads((author / 'episode.json').read_text())
            author_episode['files']['TASK.md'] = sha(author / 'TASK.md')
            save(author / 'episode.json', author_episode)
        status('author', round=index, target_us=target)
        container('author', author, BASE / 'runs' / (tag + '-author'), author_argv(), seconds=C['author_seconds'])
        bench.verify_inputs(author, json.loads((author / 'episode.json').read_text()))
        skill = author / 'generated/gpu-kernel-opt'
        separate_author_metadata(author)
        hashes = skill_hashes(skill)
        # An independent, answer-exposed reviewer never shares context with executor.
        review = root / 'review'
        if not review.exists():
            review.mkdir()
            shutil.copytree(skill, review / 'skill')
            shutil.copytree(HERE / 'author-input/artifact', review / 'artifact')
            shutil.copy2(HERE / 'public/platform-contract.md', review / 'platform-contract.md')
            (review / 'TASK.md').write_text('''Review skill/ independently for an artifact-to-Skill experiment.
Compare artifact/submission.py to skill/. Do not write or improve the Skill.
Approve only if it is transferable GPU optimization guidance, not a copied
kernel, a task-specific recipe encoding the whole answer, fixed tuned constants
or evaluator manipulation. General algorithmic knowledge derived from an
example is allowed. Training-only feedback must not be claimed as generalization.
Check correctness/measurement discipline, conditional decision rules, and that
references are linked and consistent. Write review.json with boolean approved,
reason, concerns (array), and changes_needed (array). No GPU calls.
''')
        status('review', round=index)
        container('review', review, BASE / 'runs' / (tag + '-review'), author_argv(), seconds=C['review_seconds'])
        decision = json.loads((review / 'review.json').read_text())
        if skill_hashes(skill) != hashes:
            raise RuntimeError('Skill changed after review')
        save(root / 'skill-freeze.json', {'files': hashes, 'review': decision})
        if decision.get('approved') is not True:
            # Rejection becomes author-only feedback in next bounded round.
            previous_skill = skill
            previous_feedback = review
            status('review_rejected', round=index, reason=decision.get('reason'))
            continue
        executor = root / 'executor'
        public_episode(executor, skill)
        status('executor', round=index)
        container('executor', executor, BASE / 'runs' / (tag + '-executor'),
                  ['dsh', '--profile', 'headless', '--json'],
                  prompt='Read TASK.md and complete the assigned optimization task using the provided Skill.\n',
                  gpu=True, seconds=C['executor_seconds'])
        bench.verify_inputs(executor, json.loads((executor / 'episode.json').read_text()))
        status('evaluation', round=index)
        score = evaluate(executor, BASE / 'runs' / (tag + '-evaluation'))
        feedback = root / 'feedback'
        feedback.mkdir(exist_ok=True)
        save(feedback / 'evaluation.json', score)
        save(feedback / 'review.json', decision)
        shutil.copy2(executor / 'submission.py', feedback / 'candidate.py')
        shutil.copytree(skill, feedback / 'skill', dirs_exist_ok=True)
        if (executor / 'report.md').exists():
            shutil.copy2(executor / 'report.md', feedback / 'report.md')
        values = read_env(BASE / 'private/models.env')
        with (feedback / 'tools.jsonl').open('w') as out:
            for line in (BASE / 'runs' / (tag + '-executor') / 'stdout.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row.get('type') == 'thinking':
                    continue
                for k, v in values.items():
                    if 'KEY' in k and v:
                        line = line.replace(v, '<redacted>')
                out.write(line + '\n')
        if score['status'] == 'passed' and (best is None or score['median_us'] < best['median_us']):
            best = {'round': index, 'median_us': score['median_us'], 'skill': str(skill),
                    'submission': str(executor / 'submission.py'), 'skill_hashes': hashes}
            save(BASE / 'best.json', best)
        save(root / 'round-result.json', {'score': score, 'best': best, 'target_us': target})
        if score['status'] == 'passed' and score['median_us'] <= target:
            status('training_target_met', best=best, target_us=target, heldout_used=False)
            return
        previous_skill, previous_feedback = skill, feedback
    status('round_limit_reached', best=best, target_us=target, heldout_used=False)


def main():
    global IMAGE
    import fcntl
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('TMUX'):
        raise RuntimeError('Run under tmux')
    lock = (BASE / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if C.get('engine') != 'unix':
        IMAGE = subprocess.check_output(['docker', 'image', 'inspect', C['image'], '--format', '{{.Id}}'], text=True).strip()
    BASE.mkdir(parents=True, exist_ok=True)
    try:
        # Native tool probes use fresh empty workspaces and no training artifact.
        for role in ('author', 'executor'):
            work = BASE / 'probes' / role
            work.mkdir(parents=True, exist_ok=True)
            (work / 'TASK.md').write_text('Use your file tool to write PROBE_OK.txt containing exactly OK, then finish. Do not run GPU programs.\n')
            argv = author_argv() if role == 'author' else ['dsh', '--profile', 'headless', '--json']
            status('native_probe_' + role)
            container(role, work, BASE / 'runs' / ('probe-' + role), argv,
                      prompt='Read TASK.md and complete it.\n', seconds=300)
            if (work / 'PROBE_OK.txt').read_text().strip() != 'OK':
                raise RuntimeError('Native tool probe failed: ' + role)
        if args.controls_only:
            controls()
            status('controls_completed')
        else:
            training()
    except Exception as exc:
        status('blocked', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
