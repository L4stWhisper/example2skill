# Histogram 冻结提交：环境修复后的独立复评

用户于 2026-10-06 授权修复环境并重新评估同一份代码。本次没有新增 Agent、修改 Skill 或调优 kernel；首次独立复评记录保留。

## 结果

| 测量 | 中位数 μs | 样本 μs |
|---|---:|---|
| Agent 原环境，最终代码的 18 个完整成绩 | 21.519 | 20.480–24.545 |
| 首次独立复评，CUDA 构建依赖缺失，实际回退 | 567.900 | 583.240 / 538.911 / 567.900 |
| **修复后的独立复评，同一代码** | **21.504** | **21.504 / 20.480 / 23.767** |
| 原次优解对照，CUDA 路径确认启用 | 43.868 | 43.868 / 41.656 / 46.940 |
| 原 reference 对照 | 604.058 | 554.394 / 604.058 / 605.327 |

修复后的完整三次评分全部通过，计分过程墙钟约 81.46 秒，含首次构建及快速路径验证的整段进程约 177 秒。所有评分仍要求 test、benchmark、leaderboard 三段完整通过。

最终代码 SHA256：`409c5901fc0e6ec58bd9a0731efc9740ea0b1830f35f795ad598112c6ec6743c`。原始提交、复评包以及评分 JSON 中的源码哈希一致，公开任务和评分器文件逐字节一致。新的评估 UID 使用独立空 HOME / 编译缓存，实际加载了 `hist_ext_final.so`；公开用例正确。

## 21.5 μs 从哪里来

Agent 确实多次运行了代码，并调用本地 `tools/bench.py`。六份最终代码同哈希报告均通过完整流水线，每份三次，共 18 个 leaderboard mean，中位数 21.519 μs。它不是文字估算，也不是线上 GPU MODE 回执。

Agent 所用评分器与独立评估器相同；此前差异来自运行环境。Agent 在自己的 HOME 安装 Ninja，原独立评估器没有这个依赖。最终代码吞掉编译异常，转用 torch.bincount，因此正确性通过但计时变慢。环境修复后，新评估身份复现了 Agent 的成绩。

## 修复与验证

1. 共享 Ninja 1.13.2 二进制位于数据盘 `runtime/ninja-1.13.2/bin`，执行者和评估器均可访问，不共享私人 HOME。
2. 通用 native backend 优先添加公共 Ninja 到 PATH，并在实际无特权身份下检查 Ninja、nvcc、C++ 编译器可执行且能返回版本。预检失败会停止运行并保存明确错误。
3. 本次复评在评分前额外检查冻结代码 `_EXT is not None` 并运行公开正确性用例，防止回退成绩冒充 CUDA 快速路径。
4. 修复前的运行器源码在服务器 `infrastructure-fixes/shared-build-v2/before/` 保存；前后哈希及新身份预检结果已归档。31 项 CPU 检查通过，真实新身份工具链预检也通过。

- [修复后完整评分](../../outputs/gpu/histogram-frozen-reevaluation-v1/coordinator-evaluation.json)
- [CUDA 路径证明](../../outputs/gpu/histogram-frozen-reevaluation-v1/fast-path-proof.json)
- [工具链快照](../../outputs/gpu/histogram-frozen-reevaluation-v1/toolchain.json)
- [Agent 原 18 个成绩汇总](../../outputs/gpu/histogram-frozen-reevaluation-v1/executor-score-evidence.json)
- [原始源码不变的复评副本](../../outputs/gpu/histogram-frozen-reevaluation-v1/episode/submission.py)
- [通用运行器修复记录](../../outputs/gpu/histogram-frozen-reevaluation-v1/manifest.json)
- [真实新身份预检记录](../../outputs/gpu/histogram-frozen-reevaluation-v1/probe-result.json)

## 结论边界

同一冻结代码的速度已在依赖修复后的独立身份下复现。21.504 与次优解 43.868 的原始分数比约为 2.04，但候选原有的导入时 GPU 预热也被保留，以满足“同一份代码”的要求。此次修复解决构建依赖和静默回退识别问题，尚未消除额外预热带来的比较条件差异，不能把该比值直接解释为纯算法增益。没有在线打榜回执，也没有重新选版或把 Histogram 反馈送回训练。
