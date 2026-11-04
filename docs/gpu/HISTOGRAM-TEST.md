# Histogram 一次性泛化测试

状态：**已完成，环境修复后同代码独立复评为 21.504 μs**。执行 Agent 用时 53.52 分钟。首次独立复评因 Ninja 缺失静默回退，中位数为 **567.900 μs**（三次 583.240 / 538.911 / 567.900），该故障记录仍保留。Reference 为 **604.058 μs**。详见 [首次审查记录](../../outputs/gpu/histogram-holdout-v1/coordinator-review.md) 和 [首次原始结果](../../outputs/gpu/histogram-holdout-v1/result.json)。未修改 Skill，未启动第二个 Agent。

后续更新：用户明确授权环境修复和同代码复评。新独立身份下 CUDA 扩展成功构建，三次中位数 **21.504 μs**，复现了 Agent 原环境的速度；原 567.900 μs 作为基础设施故障记录保留。[复评详情与证据](HISTOGRAM-REEVALUATION.md)。原有导入预热保留，计时可比性问题仍需注明。

用户随后明确要求复现原 Histogram 次优解作对照。该独立对照位于 `outputs/gpu/histogram-suboptimal-control-v1/`，仅运行原成果代码，不启动 Agent，不产生训练反馈。[评分流程和环境故障解释](EVALUATION.md)。

对照已完成，原代码与 CUDA 扩展启用均已核验，三次中位数 **43.868 μs**。[对照结果及原始证据](HISTOGRAM-CONTROL.md)。

重启后 GPU 0 为另一张 A100 PCIe 40 GB，UUID `GPU-392dea02-a139-6972-e419-b1a80f5e8180`，启动前显存 0 MiB、无进程。独立 `runtime-config.json` 记录测试设备，原 Conv2D 配置未改写。此基础设施适配发生在任何 Histogram 执行之前，Skill、公开任务、预算和评分器均未改变。

冻结产物：[GPU Skill](../../artifacts/gpu-kernel-opt/conv2d-trained-v1/SKILL.md)。准备包位于 `outputs/gpu/histogram-holdout-v1/bundle/`，仅含公开 Histogram 文件、评分工具和完整 Skill。源代码为 `experiments/gpu/lab/prepare_holdout.py` 与 `heldout.py`。

预先固定：一个新 DeepSeek Harness 执行会话，模型别名 deepseek-flash，最长 24 小时，允许在该 episode 内优化自己的候选。公开 reference 对照及最终提交各独立测三次，所有评分阶段须通过。没有作者 Agent，也不把测试结果传回训练。

批准后由协调器记录 `human-review.json`（approved、逐文件 Skill 哈希、用户批准来源），放在部署目录中；运行器检查该审核确实对应当前版本。不得提前伪造此记录。一次性 `attempt.json` 防止再次启动；故障先保留证据并审核，不自动重试选分。

远端预定目录：`/root/autodl-tmp/example2skill/direct-v1/heldout/histogram-v1`。复用已验收的训练运行时和 Unix 身份隔离，GPU 0 启动前检查占用。在 tmux 中以原运行时 PATH / PYTHONPATH 启动 `heldout.py`；查看该目录 `status.json`、`runs/*/receipt.json` 和最终 `result.json`。本地目录整理不会更改远端训练快照。

在用户批准前，仅做本地打包、哈希和 CPU 测试。单个 Histogram 结果只提供一次跨任务证据，不足以证明广泛跨算子/显卡泛化。
