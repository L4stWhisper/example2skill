# Histogram 原次优解对照

用户于 2026-10-06 在单次 Histogram 测试结束后明确要求复现原次优解。此对照只运行确定性评估程序，没有新增执行 Agent，也没有将答案或结果传给 Skill 作者。

原文件：`data/raw/gpumode-export-20261002/gpumode-export-20261002/suboptimal/histogram_v2/submission.py`，SHA256 `5bf012911ceef18df2d634401c560f5360577f4ad582c8be27eed4b3afd62ca2`。上传后的文件与原文件哈希一致，未修改源码。

设备：GPU 0，A100 PCIe 40 GB，UUID `GPU-392dea02-a139-6972-e419-b1a80f5e8180`。启动前检查无其他 GPU 进程。评估使用新无特权 Unix UID / HOME、原公开评分工具；Ninja 1.13.2 二进制通过单独版本目录和显式 PATH 提供。

| 对照 | 完整流水线 leaderboard mean，μs |
|---|---:|
| 第一次 | 43.868 |
| 第二次 | 41.656 |
| 第三次 | 46.940 |
| **中位数** | **43.868** |

三次 test、benchmark、leaderboard 均通过，每次正式 benchmark 和 leaderboard 各计时 100 次。三次完整评分总墙钟约 56.98 秒，不含单独的首次编译/快速路径验证。

评分前的独立验证确认 `_STATE['mod']` 指向实际编译的 `.so`、未设置 broken，公开用例正确。避免扩展构建失败后静默回退的代码也被报告为“优化成功”。

- [完整评分 JSON](../../outputs/gpu/histogram-suboptimal-control-v1/coordinator-evaluation.json)
- [CUDA 扩展启用证明](../../outputs/gpu/histogram-suboptimal-control-v1/fast-path-proof.json)
- [原始源码副本](../../outputs/gpu/histogram-suboptimal-control-v1/episode/submission.py)
- [评分机制与先前依赖问题](EVALUATION.md)

## 与已有测试的关系

原 Histogram reference 中位数为 604.058 μs，AI 最终提交首次独立复评为 567.900 μs，但后者因 Ninja 缺失实际回退。初次审查时，AI 执行阶段约 21.52 μs 尚未独立复现，且包含额外导入预热。比较时必须注明预热条件差异，不能将原始分数比直接解释为纯算法收益。

后续用户授权补齐依赖并复评同一冻结代码，新的独立成绩为 **21.504 μs**，CUDA 路径确认启用。首次未复现的问题已定位并修复，但导入预热的比较条件差异仍保留。[复评详情](HISTOGRAM-REEVALUATION.md)。

## 基础设施恢复记录

对照评分前有三次失败，均未产生完整成绩：公开 utils 导入路径遗漏；验证脚本导入了同名公开 starter；pip --target 遇到已有 bin 目录跳过 Ninja 二进制。已分别修复导入路径、显式加载原成果文件、独立版本目录安装二进制。每次新建独立回执并保留失败记录，没有覆盖已完成成绩或挑分；首次实际 CUDA 评分即使用固定三次完整流水线。

恢复状态快照保存在输出目录的 `status-before-infrastructure-*.json`，所有详细原始回执留在服务器 `direct-v1/runs/histogram-suboptimal-control-v1*`。与这些路径相关的验证脚本回归测试已通过，全项目共 31 项检查通过。
