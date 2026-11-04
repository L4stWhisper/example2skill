"""Build an audited runtime-only compatibility overlay; no task files change."""
import hashlib
import json
from pathlib import Path
import subprocess

BASE = 'e2s-cumulative:20261019'
IMAGE = 'e2s-cumulative:20261020-sse1'
TARGET = '/opt/e2s-runtime/dsh/node_modules/@deepseek-ai/dsh-llm-deepseek/lib/index.js'


def main():
    root = Path('/data/sunjh/example2skill/setup-sse-compat')
    root.mkdir(mode=0o700, exist_ok=False)
    source = subprocess.check_output(['docker', 'run', '--rm', '--network', 'none', '--entrypoint', '/bin/cat', BASE, TARGET], text=True)
    before = '\tlet started = false;\n\tlet reason;\n\tfor await (const event of events) {\n\t\tif (event.type === "message_start") {\n\t\t\tif (started) return malformed("duplicate message_start");'
    after = '\tlet started = false;\n\tlet startEvent;\n\tlet reason;\n\tfor await (const event of events) {\n\t\tif (event.type === "message_start") {\n\t\t\tif (started) {\n\t\t\t\t// E2S relay compatibility: only identical pre-content duplicates.\n\t\t\t\tif (blocks.size === 0 && reason === void 0 && deepEqualJson(event, startEvent)) continue;\n\t\t\t\treturn malformed("duplicate message_start");\n\t\t\t}\n\t\t\tstartEvent = event;'
    assert source.count(before) == 1
    patched = source.replace(before, after)
    (root / 'index.js').write_text(patched)
    (root / 'Dockerfile').write_text('FROM ' + BASE + '\nCOPY --chmod=644 index.js ' + TARGET + '\n')
    receipt = {'base': BASE, 'image': IMAGE, 'target': TARGET,
               'original_sha256': hashlib.sha256(source.encode()).hexdigest(),
               'patched_sha256': hashlib.sha256(patched.encode()).hexdigest(),
               'scope': 'identical message_start before any content; all other validation unchanged'}
    (root / 'patch-receipt.json').write_text(json.dumps(receipt, indent=2))
    # Export the actual installed translator only in a throwaway test module.
    tests = r'''
import assert from 'node:assert/strict';
import { translate } from './sse-test.mjs';
const start={type:'message_start',message:{id:'test',model:'test',role:'assistant',content:[],usage:{input_tokens:7,output_tokens:0}}};
const block=[{type:'content_block_start',index:0,content_block:{type:'text',text:''}},{type:'content_block_delta',index:0,delta:{type:'text_delta',text:'OK'}},{type:'content_block_stop',index:0}];
const end=[{type:'message_delta',delta:{stop_reason:'end_turn'},usage:{output_tokens:1}},{type:'message_stop'}];
async function collect(events){const out=[];for await(const e of translate(events,'test'))out.push(e);return out;}
const ordinary=await collect([start,...block,...end]);
assert.deepEqual(await collect([start,structuredClone(start),...block,...end]),ordinary);
const changed=structuredClone(start);changed.message.id='different';
await assert.rejects(collect([start,changed,...block,...end]),/duplicate message_start/);
const usage=structuredClone(start);usage.message.usage.input_tokens=8;
await assert.rejects(collect([start,usage,...block,...end]),/duplicate message_start/);
await assert.rejects(collect([start,block[0],start,...block.slice(1),...end]),/duplicate message_start/);
await assert.rejects(collect([block[0],...end]),/event precedes message_start/);
await assert.rejects(collect([start,...block,end[0],start,end[1]]),/duplicate message_start/);
console.log(JSON.stringify({translator_tests_passed:7}));
'''
    (root / 'test.mjs').write_text(tests)
    (root / 'sse-test.mjs').write_text(patched + '\nexport { translate };\n')
    package = str(Path(TARGET).parent)
    subprocess.run(['docker', 'build', '--progress=plain', '-t', IMAGE, str(root)], check=True)
    result = subprocess.run(['docker','run','--rm','--network','none','--read-only','--entrypoint','node',
        '--mount','type=bind,source='+str(root/'sse-test.mjs')+',target='+package+'/sse-test.mjs,readonly',
        '--mount','type=bind,source='+str(root/'test.mjs')+',target='+package+'/test.mjs,readonly',
        IMAGE,package+'/test.mjs'], capture_output=True, text=True, timeout=60)
    (root / 'test-result.json').write_text(json.dumps({'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr},indent=2))
    if result.returncode:
        raise RuntimeError('Actual translator regression tests failed')
    print(json.dumps(receipt))
    print(result.stdout)


if __name__ == '__main__':
    main()
