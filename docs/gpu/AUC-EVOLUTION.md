# Example2Skill：单示例、三轮 Skill 进化与一小时 AUC

本协议固定元 Skill M，由作者 Agent 使用 M 从 Conv2D 案例生成通用 GPU 算子优化 Skill S。训练迭代仅使用这一个案例及其运行反馈。作者可读取案例、当前 S、候选代码与完整评分记录，独立执行者只能读取公共题目、当前 S 和自己的评分反馈。

## 角色与运行顺序

- 作者：Z-code + GLM-5.3。每轮接收 Example2Skill、任务类型、Conv2D 示例；后续轮次另接收上一轮 S 与 Conv2D 反馈。作者不运行 GPU。
- 执行者：DeepSeek Harness + DeepSeek-V4.1-Flash。每轮新身份、新上下文，使用 S 优化 Conv2D，预算 3600 秒。可根据完整评测反馈反复修改算子代码。
- 协调器：记录真实候选代码快照、完成时间、正确性和延迟；只将 Conv2D 反馈送给下一轮作者。
- 默认训练 3 轮，固定选择最后一轮 S。训练前可注册 3–5 轮，不根据测试结果更改轮数。
- 冻结 S 后，依次测试 Histogram、Grayscale、Matmul、Prefixsum、Sort、Vectoradd、Vectorsum。各题新执行者、各 3600 秒，不再修改 S。

共有 10 个执行 episode，最多 10 小时执行预算；作者生成、reference 对照、环境准备及最终验收另计。此前 24 小时预算不适用于此轮协议。这些测试题曾在旧实验中使用，本轮应称新协议下的冻结 Skill 评估，不能称首次盲测。

## 指标

### v2 持续一小时机制（已修改，尚未启动实验）

v1 的提前结束原样保留。v2 运行包启用 `require_full_window`：一小时是持续优化的搜索窗口，执行者不能因为已加速或主观判断无优化空间而主动退休。作者 prompt 要求将持续探索写入本轮 S；执行者初始及续接 prompt 要求反复判断瓶颈、提出假设、实现候选、检验正确性和测量性能，再依据反馈选择下一步。

`native_backend.py` 在环境预检后写入一次预算起点，`full_window.py` 使用固定单调时钟截止时间监管所有执行轮次。DSh 提前正常返回时读取本次 JSON 事件中的 session ID，通过 `--session-id` 续接同一会话，保留身份、工作区、只读 Skill 和历史；续接、模型等待、编译及评测都包含在原窗口中。记录每次返回和续接到 `continuations.json`，不重新给一小时。会话缺失、变化或非零退出作为异常，不能假装完成全预算。截止后清理执行进程和子进程，最终取预算内已完整通过评分的最好代码快照，未完成候选不更新 AUC。

持续搜索要求有意义的候选实验，禁止空等、dummy GPU 工作和重复提交未改代码挑选噪声。只预留必要的最终验证和恢复时间。reference 和环境预检仍不占优化预算；评分规则、AUC 定义和训练/测试隔离保持原口径。此机制的本地测试不调用模型、不运行 GPU，不代表已完成真实一小时实验。

同一张卡先运行正确的 reference，得到延迟 L_ref（秒）。执行者启动为 t=0，环境预检不计时；之后模型推理、联网、编码、编译和评测均计时。

令 b(t) 为 reference 与截至 t 已完整评测通过的候选延迟的最小值。使用右连续阶梯曲线：只有正确性、benchmark、leaderboard 三段全部完成且通过的反馈才能更新；失败、部分完成、截止后完成均不更新。三段是一套候选评测，每套只运行一次，不是三次独立重复。

`AUC = ∫[0,3600] b(t) dt`，单位秒²，越小越好。`AUC / 3600` 是搜索期间平均最好延迟。跨题比较用 `nAUC = AUC / (3600 × L_ref)`，并保留各题原始 AUC。提前退出仍积分到 3600 秒；reference 初值不算执行者发现。

选出预算内最好代码后另做一次独立验收，结果单独报告，不改变 AUC。验收失败保留失败证据，不能将预算内曲线冒充已验收结果。Agent 自报时间和分数不能写入协调器评分记录。

## 可审核的产物

源码中的元 Skill：[SKILL.md](../../skills/example2skill/SKILL.md)，时间指标指导：[anytime.md](../../skills/example2skill/references/anytime.md)。运行包会保存 M 快照与哈希。

远端根目录为 `/root/autodl-tmp/example2skill/direct-v1/suites/auc-evolution-v1/`：

| 路径 | 内容 |
|---|---|
| `protocol-freeze.json` | 轮数、预算、输入与运行器哈希 |
| `training/round-00/author/generated/gpu-kernel-opt/` | 第 1 轮完整 S，后续为 round-01、round-02 |
| `training/round-XX/author/changes.json` | 反馈观察、机制假设、改动与可证伪预测 |
| `training/round-XX/skill.diff` | 逐文件真实修改差异 |
| `training/round-XX/author/generation.json` | 作者如何使用 M 的记录 |
| `training/round-XX/execution/auc/` | 原始事件、候选快照与一小时积分 |
| `frozen-skill/gpu-kernel-opt/SKILL.md` | 最后一轮 S，人工审核入口 |
| `tests/<task>/` | 冻结 S 的测试曲线与最终代码 |
| `REPORT.md` | M 全文、每轮变化、最终 S 全文及结果 |
| `figures/training.png`、`.svg` | 训练轮次的真实阶梯曲线 |
| `figures/tests-normalized.png`、`.svg` | 七题的归一化曲线 |
| `metrics.csv` | 原始 AUC、nAUC、最终延迟和验收延迟 |

以上为运行后的预定输出路径；未运行时不存在模型生成的 S 和实验成绩。不能使用旧实验的最终延迟反推一小时曲线。

## 准备与启动

```powershell
python experiments/gpu/lab/prepare_auc_experiment.py --output outputs/gpu/auc-evolution-v1/frozen/bundle --rounds 3
python experiments/gpu/lab/deploy_auc_experiment.py --bundle outputs/gpu/auc-evolution-v1/frozen/bundle --identity C:/Users/86157/.ssh/id_ed25519 --known-hosts outputs/gpu/operations/autodl-known_hosts --port 32909
```

部署复用服务器已有 `direct-v1/private/models.env`，不上传 API key。需要两端模型配置、共享 Z-code、DeepSeek Harness、Ninja、CUDA、Matplotlib。配置不足会停止，不会换模型代跑。作者 API 若经 SSH 转发，可用 `--author-base-url http://127.0.0.1:18083/v1` 指定非秘密地址；需另保持隧道连通。

部署先运行 gpustat，GPU 0 空闲后绑定其 UUID，在 tmux `e2s-auc-evolution-v1` 中启动。角色以不同无特权 Unix 身份运行；数据、缓存、日志均在数据盘。重复部署或重启已开始 episode 会被拒绝，需要人工核查后创建新实验版本，不能悄悄补跑。

运行时检查 `status.json`、各轮 `execution/auc/events.json` 与 `auc.json`。汇总器只绘制实际记录：`python export_auc_results.py --root <远端根目录>`。诊断保留在私有日志中，不能把包含模型配置的运行 HOME 打包给执行者。
