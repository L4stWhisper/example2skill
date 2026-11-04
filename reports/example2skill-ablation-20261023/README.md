# Example2Skill：有/无初始示例的五阶段对照审阅包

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
