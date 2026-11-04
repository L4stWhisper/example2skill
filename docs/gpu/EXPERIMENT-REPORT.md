# Example2Skill GPU 算子优化实验报告

**整理日期：2026-10-09**  
**项目：Example2Skill → GPU Kernel Optimization Skill**  
**硬件：AutoDL A100 PCIe 40 GB；GPU 0**

## 摘要

本实验从一个 Conv2D 优化成果出发，迭代修改 Example2Skill 元 Skill，生成面向 GPU 算子优化的任务 Skill，并由独立执行 Agent 编写和运行 kernel。第二轮 Conv2D 解在本地完整评分流程中达到 4.591 ms，中位延迟比原次优解低 21.7%。冻结 Skill 后，在一个 Histogram 样本上进行一次迁移测试；完成共享构建依赖修复后，同一份代码在独立评估身份下复现 21.504 μs。另用冻结 Skill 对六个公开算子题执行了一次独立优化：四题明显快于 reference，一题约持平，一题有提升。

这些数据证明了已测任务上的可行性和迁移迹象，**不能证明优化由 Skill 单独导致、不能代表广泛任务分布，也不是 GPU MODE 官方排行榜成绩**。补充六题中五题最终单次统计值低于 reference；Matmul 差距极小，按近似持平解释。Histogram 相对次优解约 2.04× 的速度比还受到原代码导入时 GPU 预热的影响，不能直接作为纯 kernel 算法收益。

## 研究问题与实验安排

核心问题是：能否从一份高质量成果归纳任务要求、调试任务 Skill，使 Skill 引导执行 Agent 在训练案例上复现或超过成果，并在一个冻结的 Skill 下检验迁移能力。

实验将两个角色分开：作者 Agent 读取训练样本、当前元 Skill 和训练反馈，修改元 Skill 并产出 GPU 任务 Skill；执行 Agent 只接触公开任务和当轮 GPU Skill，自己编写、运行和优化题解。Histogram 的结果不反馈给作者 Agent，也不用于修改冻结版本。六道额外题用于探索冻结 Skill 在其他公开算子题上的表现，不作为新的 Skill 调参集。

| 阶段 | 输入与角色 | 允许的反馈 | 结果 |
|---|---|---|---|
| Conv2D 训练 | Conv2D 成果；Z-code + GLM-5.3 作者 Agent；DeepSeek Harness 执行 Agent | Conv2D 训练评分和执行轨迹可反馈作者 Agent | 两轮元 Skill 调试，冻结 GPU Skill 和训练题解 |
| Histogram 测试 | 冻结 GPU Skill；独立 DeepSeek Harness 执行 Agent | 只允许执行者在自己的 episode 中优化；最终结果不回流 | 一个测试样本的一次迁移观察；修复评估依赖后复评同一代码 |
| 六道补充题 | 冻结 GPU Skill；六个彼此分开的执行 Agent | 各 Agent 可用对应公开题的 scorer 优化自己的 kernel；不改 Skill | 六份题解，每题独立最终完整验收一次 |

作者 Agent 与执行 Agent 使用不同模型栈。执行侧请求使用 `deepseek-flash` / DeepSeek-V4.1-Flash 配置别名；记录中的请求别名不构成上游服务端实际模型版本的独立证明。每道补充题使用独立会话、Unix 身份、HOME 和编译缓存，GPU 0 上顺序执行。

## Conv2D 训练结果

对照来自同一台 AutoDL A100 PCIe 40 GB 的 GPU 0。完整评分要求 test、benchmark、leaderboard 三段流水线均通过；最终候选由独立评估身份复评三次。

| 方案 | 中位延迟 | 三次样本 | 对照结论 |
|---|---:|---|---|
| Reference | 3000.596 ms | 3046.991 / 3000.596 / 3000.167 ms | 基线 |
| 用户原次优解 | 5.867 ms | 5.879 / 5.867 / 5.860 ms | 训练目标 |
| 第一轮 GPU Skill 执行结果 | 40.357 ms | 39.469 / 40.749 / 40.357 ms | 未达目标 |
| 第二轮 GPU Skill 执行结果 | **4.591 ms** | **4.851 / 4.591 / 4.584 ms** | 比次优解低 21.7% 延迟，约 1.278× 加速 |

第二轮执行者采用分块 FFT、频域矩阵乘法和 reshape 输出拼接。训练反馈帮助作者 Agent 将 GPU Skill 改为更强调算法族的实测筛选：粗略成本模型不能直接排除整个算法族，单个参数点的显存估算也不能替代算法族层面的验证。自动流程在达到预设目标后结束，没有第三轮。

这是一份样本上的训练结果。没有同预算、同模型的无 Skill 执行对照，所以无法单独估计 Skill 的因果贡献；两轮 Agent 输出也存在随机性。AI 执行报告里关于 FLOPs/MACs 的计算口径、FFT 缩减倍数和极低失败率推断有误或证据不足，不能当成可靠分析。计时尖峰原因未查明。最终代码的 fallback 还会短暂改变全局 TF32 标志，需在部署前审查其并发和后端行为。

## Histogram 一次性迁移测试

GPU Skill 冻结后，执行 Agent 在 Histogram 样本上运行一个 episode；上限 24 小时，实际提前结束。Histogram 成绩不用于再次修改作者元 Skill、生成 Skill 或挑选重跑 Agent。下面的“修复后复评”是对**同一哈希代码**修复执行环境后的独立复现，不是新一轮优化，也没有使用结果选代码。

| 测量 | 中位数 | 样本 | 含义 |
|---|---:|---|---|
| 执行 Agent 最终代码的开发记录 | 21.519 μs | 18 次完整评分结果，范围 20.480–24.545 μs | Agent 确实运行代码并调用本地评分器；不是估算，也不是线上回执 |
| 首次独立复评 | 567.900 μs | 583.240 / 538.911 / 567.900 μs | 独立 HOME 缺少 Ninja；编译异常被吞，代码退回 `torch.bincount` |
| 修复依赖后对相同代码独立复评 | **21.504 μs** | **21.504 / 20.480 / 23.767 μs** | 快速 CUDA 扩展路径已实际加载，三次完整流水线均通过 |
| 原次优解 | 43.868 μs | 43.868 / 41.656 / 46.940 μs | 仅作本地实验对照 |
| Reference | 604.058 μs | 554.394 / 604.058 / 605.327 μs | 本地基线 |

首次独立评测失败的原因是 Ninja 装在 Agent 私有 HOME，隔离评估器访问不到。修复方案把 Ninja 放在共享运行时，在评估前检查 Ninja、nvcc 和 C++ 编译器，并确认扩展快速路径确实启用；新身份使用独立空 HOME 和缓存复评。修复后的三次计分流程约 81.46 秒，连同构建和快速路径确认约 177 秒。

**结论边界：**修复后候选与次优解的原始延迟比约为 2.04×。候选原样保留了导入时 GPU 预热，因此这不是无预热差异的算法对比；不能将 2.04× 直接解释为 kernel 的纯算法加速。Histogram 只有一个测试样本，说明这一案例迁移成功，不代表整个任务分布的泛化性能。此次也没有比较无 Skill Agent。

另一个方法学限制是：在执行隔离要求形成之前，早期协调上下文曾看过 Histogram 优化源码和报告。正式 Histogram 执行 Agent 的白名单包和新身份没有包含这些旧答案，但整项方法的开发过程不能称为完全盲测。

## 六道额外公开题

每题先测 reference，允许 Agent 使用对应公开 scorer 优化自身代码；冻结后由独立身份进行一次完整最终验收。所有延迟来自 AutoDL 本地 A100 PCIe 40 GB，**不是 GPU MODE 隐藏测试或官方榜单回执**。

| 任务 | Reference | 最终解 | 加速比 | 最终实现与解释 |
|---|---:|---:|---:|---|
| grayscale_v2 | 11623.260 μs | **3076.096 μs** | 3.779× | Triton 融合 RGB 加权计算 |
| matmul_v2 | 1117.184 μs | **1116.843 μs** | 1.000× | `torch.matmul`，与 reference 基本持平；不能称为显著超过 reference |
| prefixsum_v2 | 8797.867 μs | **1677.015 μs** | 5.246× | `torch.cumsum(..., out=out)`；reference 用 FP64，候选 FP32 且通过任务误差要求，速度比包含精度和流量差异 |
| sort_v2 | 16274.524 μs | **4304.333 μs** | 3.781× | CUDA/CUB keys-only 基数排序，按真实输入范围缩小排序位段 |
| vectoradd_v2 | 1935.360 μs | **1159.851 μs** | 1.669× | `torch.add(A, B, out=output)`，避免中间结果与复制 |
| vectorsum_v2 | 1147.924 μs | **175.749 μs** | 6.532× | 两阶段 Triton 归约，FP64 累加、FP32 输出，减少输入扩展及中间数据流量 |

Matmul 的 reference 本身返回新矩阵，未使用预分配输出；最终结果基本就是 reference 性能。Prefixsum 的高加速比不能脱离 FP64 reference 与 FP32 候选的精度差异解释。Vectorsum 保留 FP64 累加，收益主要来自避免显式创建 FP64 输入副本。六题开发过程中有大量 scorer 调用，但独立最终验收每题仅一轮。未运行隐藏种子，也未做无 Skill 对照。

隔离审计发现，Sort 执行期间一个公开交付归档曾为 0644，按已知路径可被其他执行身份读取；已修复为 0600，并修正同步器权限。运行日志未发现该归档路径的显式引用，但没有完整系统调用审计，因此不能严格证明此前没有读取归档。本问题削弱严格隔离证据，应在论文中披露；它不改变已测分数，但不能把本轮表述成完美隔离实验。

## 评测器与依赖交接

本地完整评分分为三个阶段：

1. **test**：运行公开 correctness 测试，检查实现是否满足输入输出和数值容差。
2. **benchmark**：对公开形状计时，确认候选能进入公开基准评测。
3. **leaderboard**：走公开排行榜评分流程并产出成绩；此处是本地 scorer 的 leaderboard 阶段，并不等同于向 GPU MODE 平台上传或通过隐藏测试。

Agent 的开发周期会反复调用同一公开本地评估器获取反馈；最终独立评测由隔离身份再运行冻结代码，用于检查交付复现性。独立评测不能取代 Agent 开发反馈，也不是“多出三次 Agent”。补充六题每题的一次最终验收不能当作多轮 Agent 结果。

Histogram 事故说明，评测隔离不仅要隔离 HOME 和缓存，也要交接编译依赖并让快速路径失败显式可见。吞掉编译异常并静默 fallback 会造成“正确性通过、性能路径错误”。改进后共享构建依赖、运行前探测工具链、计分前确认目标扩展加载，降低了这类误判。

## GPU MODE 平台状态与上传注意事项

2026-10-07 曾检查六个补充任务的官方排行榜状态，六榜开放且 API 返回 A100 选项。但用户后来改为手动上传，并指出 Google 登录提交的公开姓名；自动提交流程已停止，没有自动上传记录。用户提供的隐私请求目标为 Conv2D `4112.043 μs`、排行榜 ID `537`。截至本报告整理时，尚无证据证明该平台提交已删除，也没有本实验候选的官方 GPU MODE 成绩或排名。

六题候选文件和本地结果见 [additional-six-v1](../../outputs/gpu/additional-six-v1/RESULTS.md)。手动提交 Vectorsum 时需使用头部与排行榜名相同的修复副本：[vectorsum_v2 submission.py](../../outputs/gpu/platform-submissions/additional-six-v1/vectorsum_v2/header-fixed/submission.py)。此副本只把首行 `vectorsum_py` 改为 `vectorsum_v2`，Python AST 与源文件一致；原始训练产物未改动。

平台曾回复可通过 Popcorn-CLI 删除提交。当前核查的官方 CLI 支持 Discord 和 GitHub 登录，尚未找到 Google 登录/账号关联方式；Google 登录的网页提交无法仅凭另一个 CLI 身份安全定位或删除。若 CLI 不能关联同一账号，应让平台按提交记录人工处理。隐私政策提醒，已公开、缓存或转发的数据可能无法完全收回。

## 可复现产物索引

| 内容 | 位置 |
|---|---|
| 冻结 GPU 算子优化 Skill | [SKILL.md](../../artifacts/gpu-kernel-opt/conv2d-trained-v1/SKILL.md) |
| Conv2D 最终题解 | [round-01/submission.py](../../outputs/gpu/conv2d-direct-v1/round-01/submission.py) |
| Conv2D 成绩和三次复评 | [CONV2D-RESULTS.md](CONV2D-RESULTS.md)、[coordinator-evaluation.json](../../outputs/gpu/conv2d-direct-v1/round-01/coordinator-evaluation.json) |
| Histogram 最终题解 | [submission.py](../../outputs/gpu/histogram-holdout-v1/submission.py) |
| Histogram 依赖修复后复评 | [HISTOGRAM-REEVALUATION.md](HISTOGRAM-REEVALUATION.md)、[coordinator-evaluation.json](../../outputs/gpu/histogram-frozen-reevaluation-v1/coordinator-evaluation.json) |
| 六题结果表与代码 | [RESULTS.md](../../outputs/gpu/additional-six-v1/RESULTS.md)、[solutions/](../../outputs/gpu/additional-six-v1/solutions) |
| 六题哈希和最终验收清单 | [verification.json](../../outputs/gpu/additional-six-v1/verification.json) |
| 本地评测协议 | [PROTOCOL.md](PROTOCOL.md)、[EVALUATION.md](EVALUATION.md) |

## 总结

目前证据支持的结论是：经两轮人工监督的元 Skill 调试后，执行 Agent 在 Conv2D 单一训练案例上达到目标；冻结后的 GPU Skill 在一个 Histogram 样本及六道公开补充任务上均能生成可通过公开完整流程的代码，其中多数快于本地 reference。现有实验仍缺少无 Skill 对照、足量且独立的测试集、跨显卡验证和严格完整的执行隔离审计，不能得出 Skill 已普遍达到顶尖性能或造成观测加速的因果结论。平台官方排名与 Histogram 迁移得分也必须分别报告，不能互相替代。
