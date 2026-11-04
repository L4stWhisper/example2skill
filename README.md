# Example2Skill

> **Latest results (2026-11-04):** [Eight-stage baseline results and revised curves](reports/latest-results-20261104/README.md). Initial intervals display the first validated search result; reference is in notes only. Original metrics are preserved.
> [Current generalized meta Skill](experiments/gpu/method_candidates/algorithm-first-v1/example2skill/SKILL.md). No completed result for the new method arm is claimed. This publication starts no experiment.
> Earlier experiment links below use different hardware settings, budgets and protocols; their performance figures are not directly comparable.


从一个成果示例提炼可复用任务 Skill，让隔离的新 Agent 使用 Skill 独立完成任务。当前以 Conv2D 单样本训练，Histogram 做一次性泛化测试。

当前分支冻结元 Skill，由 Z-code + GLM-5.3 根据示例、Conv2D 反馈和已有 Skill 直接修改任务 Skill；DeepSeek Harness + deepseek-flash 在新上下文中生成 GPU 实现。

## 入口

- [GPU 实验结果总报告](docs/gpu/EXPERIMENT-REPORT.md)：汇总 Conv2D 训练、冻结后的 Histogram 泛化测试、六道补充题结果、评测流程和结论边界。
- [Conv2D 结果与限制](docs/gpu/CONV2D-RESULTS.md)：最终独立复评 **4.591 ms**，同卡次优解 **5.867 ms**，延迟降低 **21.7%**。
- [最终 GPU Skill](artifacts/gpu-kernel-opt/conv2d-trained-v1/SKILL.md)：人工审核须包含相邻 references 中五份文件；与训练冻结版本哈希一致。
- [人工审核说明](artifacts/gpu-kernel-opt/REVIEW.md)：用户已于 2026-10-06 指示启动当前冻结版测试。
- [当前协议](docs/gpu/PROTOCOL.md)：Histogram 只运行一个独立 episode，不回流训练。
- [Histogram 测试](docs/gpu/HISTOGRAM-TEST.md)：已完成；用户授权补齐依赖后同代码独立复评为 **21.504 μs**，原故障记录保留。[复评证据与比较限制](docs/gpu/HISTOGRAM-REEVALUATION.md)。

## 目录

| 路径 | 内容 |
|---|---|
| skills/example2skill/ | 元 Skill、白名单打包和评分工具 |
| experiments/gpu/ | 实验代码、模型配置读取、Agent 运行器 |
| experiments/gpu/lab/ | 当前自动训练、隔离、部署与监控模块（历史目录名，支持 AutoDL） |
| experiments/gpu/manifests/ | Conv2D / Histogram 文件白名单 |
| experiments/gpu/legacy/ | 旧首轮部署和诊断脚本，仅供历史追溯 |
| experiments/gpu/.env | 本地模型凭证，不提交、不输出密钥 |
| artifacts/gpu-kernel-opt/ | 供人工审核和移交的冻结 Skill |
| outputs/gpu/conv2d-direct-v1/ | 正式 Conv2D 对照、两轮结果和评分证据 |
| outputs/gpu/histogram-holdout-v1/ | 一次性测试准备与结果（准备后创建） |
| outputs/gpu/archive/ | 历史 pilot、旧首轮、未执行的旧测试包 |
| outputs/gpu/bundles/ | 历史部署快照、压缩包，保留原内容 |
| outputs/gpu/operations/ | 旧转发/部署日志和 PID；不代表进程仍存活 |
| data/raw/ | 原始导出、压缩包和 parquet；不整体提供给 Agent |
| docs/gpu/ | 当前结果、协议和历史文档 |
| tests/ | CPU 基础设施验证，不代表 GPU 性能 |

历史产物内部的绝对路径、回执和哈希不改写。[迁移映射](docs/maintenance/path-migration-20261006.json)记录新旧路径。服务器历史实验路径未移动。

## 检查

```powershell
python -m pytest tests -q -p no:cacheprovider
```

新 Agent 使用白名单 episode 和独立权限身份，不挂载整个项目。服务器输出放数据盘，GPU 启动前检查占用，长任务使用 tmux。Histogram 结果不用于改 Skill、选版或追加 Agent 挑分。
