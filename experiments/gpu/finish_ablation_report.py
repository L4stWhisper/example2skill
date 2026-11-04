"""Finish the review folder, render offline HTML, scan and create an archive."""
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/example2skill-ablation-20261023'


def main():
    import markdown
    source=ROOT/'outputs/gpu/cumulative-v6-20261020/frozen-1017/bundle'
    shutil.copytree(source/'inputs/conv2d_v2',OUT/'05_evidence/public_episode',dirs_exist_ok=True)
    example=OUT/'05_evidence/initial_example';example.mkdir(exist_ok=True)
    shutil.copyfile(source/'author-template/artifact/submission.py',example/'submission.py')
    recovery=OUT/'05_evidence/recovery';recovery.mkdir(exist_ok=True)
    for arm in ['cumulative-v6-20261020','cumulative-no-example-v1-20261021']:
        d=ROOT/'outputs/gpu'/arm
        for name in ['RUN.md','input-audit.json','evolution-audit.json','recovery-audit.json','gpu-affinity-incident.txt']:
            p=d/name
            if p.exists():shutil.copyfile(p,recovery/(arm+'-'+name))
    for name in ['RUNTIME-VALIDATION-20261020.md','AUTODL-LAB-COMPARISON-20261020.md']:
        shutil.copyfile(ROOT/'docs/gpu'/name,recovery/name)
    index=['# 元 Skill 与十个阶段 Skill 索引','',
           '原始文件按冻结哈希验证，未为本报告重写。支持文档保留在各自 references/。',
           '','[元 Skill M](00_meta_skill/SKILL.md) · [全部 Markdown 全文](SKILLS_FULL_TEXT.md)','',
           '| 组别 | 阶段 | Skill 主文件 | 修改说明 | 实际 diff | 全部 Markdown 字符数 |',
           '|---|---|---|---|---|---:|']
    full=['# 元 Skill 和十个任务 Skill 的 Markdown 全文','',
          '本文件方便集中审阅；原始文件及其 supporting resources 仍按目录保留。字符数不是 token 数。','']
    folders=[('M',OUT/'00_meta_skill')]
    with (OUT/'03_metrics/skill_sizes.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        folder='01_with_example' if row['arm']=='with_example' else '02_no_example'
        stage=f'S{int(row["stage"]):02d}';prefix=f'{folder}/{stage}'
        label='有初始示例' if row['arm']=='with_example' else '无初始示例'
        index.append(f'| {label} | {stage} | [SKILL.md]({prefix}/gpu-kernel-opt/SKILL.md) | [changes.json]({prefix}/changes.json) | [skill.diff]({prefix}/skill.diff) | {row["characters"]} |')
        folders.append((row['arm']+' / '+stage,OUT/prefix/'gpu-kernel-opt'))
    for label,folder in folders:
        full+=['## '+label,'']
        for p in sorted(folder.rglob('*.md')):
            rel=p.relative_to(OUT).as_posix();full+=['### '+rel,'',f'[原文件]({rel})','',
                '````markdown',p.read_text(encoding='utf-8'),'````','']
    (OUT/'SKILL_INDEX.md').write_text('\n'.join(index)+'\n',encoding='utf-8')
    (OUT/'SKILLS_FULL_TEXT.md').write_text('\n'.join(full)+'\n',encoding='utf-8')
    readme='''# Example2Skill：有/无初始示例的五阶段对照审阅包

整理日期：2026-10-23。解压后请先打开 **REPORT.html**，也可直接阅读 [REPORT.md](REPORT.md)。

本包包含一个元 Skill、两组各五个阶段共十个任务 Skill、二十次有效一小时搜索的结果与最终解、候选评分、上下文/硬件证据及比较图。

主要结果：S5 最终端点基本相当；有示例组在本次观测中的发现时间和预注册复合指标更好。不能据此宣称整体方法无效或证明稳定因果优势。报告详细区分事实、解释与待验证假设。

| 目录/文件 | 内容 |
|---|---|
| REPORT.html / REPORT.md | 完整实验报告与轨迹分析 |
| SKILL_INDEX.md | 十个 Skill 的逐阶段入口 |
| SKILLS_FULL_TEXT.md | 元 Skill 和十个任务 Skill 的全部 Markdown 原文 |
| 00_meta_skill/ | 两组完全相同的冻结元 Skill，含原 supporting resources |
| 01_with_example/S01–S05/ | 有示例五个 Skill、references、修改记录、diff、冻结哈希和阶段汇总 |
| 02_no_example/S01–S05/ | 无示例五个 Skill，同上 |
| 03_metrics/ | 二十次执行、十阶段汇总、候选尝试、上下文和原始结果 JSON |
| 04_figures/ | 对比、原始双组、完整因果曲线与明确标注的回填展示图；PNG 与 SVG |
| 05_evidence/ | 作者证据、实际协议、逐候选代码/评分、硬件/上下文摘要、恢复记录与公共任务 |
| 06_solutions/ | 二十份选定最终代码、原始结果及存在时的执行报告 |
| 07_reproduce/ | 仅需 Python 标准库的完整性与 J 复算脚本 |
| MANIFEST.json | 包内文件 SHA-256，manifest 自身不递归纳入 |

复核命令：`python 07_reproduce/verify_and_recompute.py`。

“有/无示例”指是否提供原始次优解，**两组都有元 Skill，且都有累计反馈和 Skill 进化**。无示例组的两次额外断流中断另行记录，不冒充有效完整一小时。目标锁频相同不代表负载时钟始终相同，热降频和独立复测差异请看报告第7节。

本包为实验完成后的人工审阅材料，包含双方答案与初始示例。后续执行 Agent 只能接收指定冻结 Skill 与公共任务，不能将整个包作为上下文。原始 Agent 报告可能描述最后工作副本，未必对应选定最佳代码；以 result.json 的哈希与正式评分为准。报告材料没有 API key、私钥、.env 或原始模型认证头。
'''
    (OUT/'README.md').write_text(readme,encoding='utf-8')
    style='''body{font-family:"Microsoft YaHei",system-ui,sans-serif;color:#243246;background:#f4f6fa;margin:0;line-height:1.8}main{max-width:1120px;margin:24px auto;padding:40px 48px;background:white;border-radius:12px}h1,h2,h3{line-height:1.4;color:#142b49}h2{margin-top:42px;border-top:1px solid #dce3ed;padding-top:22px}a{color:#145ca4}table{border-collapse:collapse;width:100%;font-size:.92rem;display:block;overflow:auto}td,th{border:1px solid #d9e0e9;padding:9px 12px;vertical-align:top}th{background:#edf3fa}img{max-width:100%;height:auto;border:1px solid #e2e8f0}pre{background:#edf2f7;padding:18px;overflow:auto;line-height:1.5}code{font-family:Consolas,monospace}blockquote{border-left:4px solid #337ca7;background:#f4f8fb;padding:8px 20px;margin-left:0}nav{background:#142b49;padding:14px 24px;color:white;position:sticky;top:0;z-index:2}nav a{color:white;margin-right:24px}li{margin:8px 0}@media(max-width:800px){main{padding:22px;margin:0}table{font-size:.82rem}}'''
    for name in ['REPORT','README','SKILL_INDEX']:
        text=(OUT/(name+'.md')).read_text(encoding='utf-8')
        body=markdown.markdown(text,extensions=['tables','fenced_code','toc','sane_lists'])
        doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Example2Skill 实验审阅包</title><style>'+style+'</style></head><body><nav><a href="REPORT.html">实验报告</a><a href="SKILL_INDEX.html">十个 Skill 索引</a><a href="README.html">目录说明</a></nav><main>'+body+'</main></body></html>'
        (OUT/(name+'.html')).write_text(doc,encoding='utf-8')
    # Check the main entry points' relative links before shipping.
    missing=[]
    for name in ['REPORT.md','README.md','SKILL_INDEX.md']:
        for value in re.findall(r'\]\(([^)]+)\)',(OUT/name).read_text(encoding='utf-8')):
            if '://' in value or value.startswith('#'):continue
            target=value.split('#')[0]
            if not (OUT/target).exists():missing.append((name,target))
    assert not missing,missing
    # Exact configured secrets stay in memory only for this local negative scan.
    env=(ROOT/'experiments/gpu/.env').read_text(encoding='utf-8')
    secrets=[]
    for key,value in re.findall(r'^([A-Z0-9_]*API_KEY)=(.*)$',env,re.M):
        value=value.strip().strip('"\'')
        if len(value)>12:secrets.append(value.encode())
    for p in OUT.rglob('*'):
        if p.is_file():
            assert p.name!='.env' and not p.name.startswith('id_ed25519')
            raw=p.read_bytes();assert not any(secret in raw for secret in secrets),'Credential found: '+str(p.relative_to(OUT))
    files={p.relative_to(OUT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts}
    (OUT/'MANIFEST.json').write_text(json.dumps({'schema_version':1,'date':'2026-10-23','files':files,'configured_credentials_found':False,'model_api_calls_for_report':0},indent=2),encoding='utf-8')
    subprocess.run([sys.executable,str(OUT/'07_reproduce/verify_and_recompute.py')],check=True)
    archive=shutil.make_archive(str(OUT),'zip',root_dir=OUT.parent,base_dir=OUT.name)
    print('REPORT_READY',str(OUT),'FILES',len(files),'ZIP_BYTES',Path(archive).stat().st_size)


if __name__=='__main__':main()
