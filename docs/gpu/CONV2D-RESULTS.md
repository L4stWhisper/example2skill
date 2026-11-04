# Conv2D 单样本训练结果

正式运行：AutoDL `region-9.autodl.pro:35546`，GPU 0，A100 PCIe 40 GB。下列对照来自同一 GPU / 软件环境。所有分数要求快照 test、benchmark、leaderboard 流程全部通过；最终候选由独立评估进程复评三次。

| 项目 | 中位数 ms | 三次样本 ms |
|---|---:|---|
| Reference 原实现 | 3000.596 | 3046.991 / 3000.596 / 3000.167 |
| 用户原次优解 | 5.867 | 5.879 / 5.867 / 5.860 |
| 第一轮 Skill 的独立执行结果 | 40.357 | 39.469 / 40.749 / 40.357 |
| 第二轮 Skill 的独立执行结果 | **4.591** | **4.851 / 4.591 / 4.584** |

最终相对次优解延迟降低 **21.7%**（约 1.278× 加速）。自动流程以 `training_target_met` 结束，未开启第三轮。

## 方法和产物

作者为 Z-code + GLM-5.3，读取 Conv2D 成果、已有 Skill、训练反馈，直接修改通用 GPU Skill，元 Skill 未调优。执行者为 DeepSeek Harness，请求模型别名 `deepseek-flash`（用户指定 DeepSeek-V4.1-Flash），每轮新会话、新 Unix 身份，仅接收公开任务和 Skill。请求模型名称不构成服务端实际后端版本的独立证明。

第二轮 Skill 强化了算法族实测筛选：不能仅凭粗略成本模型排除一个算法族，也不能把单个分块参数的显存估算当成整个算法族不可行。执行者最终采用分块 FFT、频域矩阵乘法和 reshape 输出拼接。协调器没有手工修改 Skill 或 kernel。

- [最终 Skill](../../artifacts/gpu-kernel-opt/conv2d-trained-v1/SKILL.md)
- [最终代码](../../outputs/gpu/conv2d-direct-v1/round-01/submission.py)
- [独立复评 JSON](../../outputs/gpu/conv2d-direct-v1/round-01/coordinator-evaluation.json)
- [同卡对照 JSON](../../outputs/gpu/conv2d-direct-v1/controls.json)
- [AI Skill 审查意见](../../outputs/gpu/conv2d-direct-v1/round-01/review.json)
- [协调器审校记录](../../outputs/gpu/conv2d-direct-v1/round-01/coordinator-review.md)
- [AI 原始执行报告](../../outputs/gpu/conv2d-direct-v1/round-01/report.md)（原样保留，部分推导不可直接引用）

最终代码 SHA256：`85077eb1afc33982894bdda24f3269d182eea6fcdf2505bfab26ca2b856d26c4`。

## 限制与审核重点

这证明单个训练任务达标，不证明 Skill 的因果增益、跨设备泛化或排行榜排名。尚无同预算无 Skill 对照。两轮执行存在随机性，不能仅凭行为变化作严格归因。

AI 报告存在 FLOPs/MACs 混用、FFT 缩减倍数不一致，以及未经充分统计支持的极低失败率估计；只能报告观察到的精度通过率和误差边界。计时尖峰的成因未查实。代码 fallback 会临时修改全局 TF32 标志，公开测试走 FFT 路径不能替代对 fallback 合规性和并发安全的验证。

独立 AI 审查通过不替代人工审核。Skill 的部分阈值来自单个训练案例，审核时应关注过拟合、平台默认常量、精度与后端标志规则是否一致。Histogram 在 Skill 冻结后做一次性测试，反馈不用于修改本版方法。
