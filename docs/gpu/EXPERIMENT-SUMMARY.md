# Example2Skill：GPU 算子优化实验结果与分析

整理日期：2026-10-09。范围：Conv2D 单样本训练、Histogram 一次性泛化测试，以及冻结 Skill 在另外六道 GPU 算子任务上的执行结果。

本文以本地原始评分回执、最终代码和协议记录为主要依据。用户提供的平台页面成绩单独列出，未与本地测量合并。本文不包含姓名、账号凭据或服务器登录信息。

## 1. 主要结果

在 Conv2D 训练样本上，作者 Agent 根据示例成果、执行反馈和已有 GPU Skill，直接修改任务 Skill；第二轮全新执行 Agent 产生的解达到 **4.591 ms**，比用户提供的次优解 **5.867 ms** 快约 **1.278 倍**，延迟降低 **21.7%**。

冻结该 Skill 后，Histogram 只启动一个执行 Agent episode。Agent 在该 episode 内调试自己的 kernel，最终代码在共享构建依赖修复后，以独立身份复现 **21.504 μs**，原次优解为 **43.868 μs**。原始分数比为 **2.040 倍**；但候选包含额外 GPU 预热，不能将这一比值完全归因于算法改进。

另外六道任务均完成一个独立执行 episode，并通过最终完整流水线验收。相对 reference 的加速为 **1.000–6.532 倍**：五题有明显延迟下降，Matmul 与 reference 基本持平。六题加速比的几何平均为 **3.058 倍**，只作为这六项不同任务结果的描述性汇总，不是 Skill 的因果效应或平台官方分数。

目前证据支持“从一个训练成果中形成的 GPU 优化 Skill，能够指导新执行 Agent 在多个算子上产出可运行且有性能收益的解”。尚不能据此证明 Example2Skill 优于其他 Skill 生成方法、收益由 Skill 单独导致、跨 GPU 型号泛化成立，或所有题均达到排行榜最优。

## 2. 研究目标与本轮实际实现

目标方法的输入为一个高质量成果 Artifact，以及目标任务类型。Example2Skill 应从成果中恢复任务输入、提炼通用决策规则，并生成可被另一个 Agent 执行的任务 Skill。GPU 实例的训练成果是 Conv2D 优化解，目标任务类型是显卡算子优化；Histogram 是预先指定的泛化测试。

本轮按用户调整后的协议执行：**冻结 Example2Skill 元 Skill M，让作者 Agent 直接迭代 GPU 任务 Skill S**。作者可以自主读取 Conv2D 示例、Conv2D 实验反馈和已有 S。没有进行“优化 M，再由 M 生成 S”的外层优化实验。因此本轮验证的是 Example2Skill 的直接任务 Skill 训练路径与运行可行性，尚未验证元 Skill 自动调优的有效性。

这里的“已有 S”指此前作者已生成的 GPU 优化任务 Skill，不是元 Skill，也不是原始导出目录里的平台 Skill。正式训练的初始版本 S₀ 来自 [round0-author/generated/gpu-kernel-opt](../../outputs/gpu/archive/round0-author/generated/gpu-kernel-opt/SKILL.md)，打包时复制为 `initial-skill/`；其[生成记录](../../outputs/gpu/archive/round0-author/generation.json)注明作者使用 Z-code + GLM-5.3，依据 Example2Skill 元 Skill 与 Conv2D 成果生成。正式训练第一轮读取 S₀，产出 round-00 任务 Skill；第二轮读取 round-00 版本，产出最终 round-01 任务 Skill。`prepare_bundle.py` 和 `loop.py` 分别记录了复制来源及逐轮传递过程。

三类 Skill 分工不同：[Example2Skill 元 Skill](../../skills/example2skill/SKILL.md) 指导如何从成果生成任务 Skill；原始导出中的 [gpu-mode-platform](../../data/raw/gpumode-export-20261002/gpumode-export-20261002/skill/gpu-mode-platform/SKILL.md) 记录平台规则与评测经验；生成的 `gpu-kernel-opt` 指导执行 Agent 做算子优化。本实验把平台规范作为已知公共条件，“已有 GPU Skill”特指上一步生成的 `gpu-kernel-opt`。

```mermaid
flowchart TD
    A[Conv2D 示例成果与公开任务] --> B[作者 Agent：GLM-5.3]
    S[此前生成的 GPU 任务 Skill S] --> B
    B --> C[本轮 GPU Skill]
    C --> D[全新执行 Agent：DeepSeek]
    P[公开 Conv2D 输入与本地评分器] --> D
    D --> E[候选代码与 Conv2D 实验反馈]
    E --> B
    C --> F[训练达标后冻结 Skill]
    F --> G[Histogram：一个全新执行 episode]
    F --> H[其他六题：每题一个全新执行 episode]
    G --> I[冻结代码与独立评估]
    H --> I
```

测试任务的结果不回传作者，不用于修改冻结 Skill。这里的“一次性测试”指只进行一个执行 episode，并且不根据结果重新训练或挑选新的 episode；不意味着执行 Agent 只能运行一次 kernel。

## 3. Agent、隔离与计算环境

| 项目 | 实际配置 |
|---|---|
| 训练作者 | Z-code + GLM-5.3 |
| 执行者 | DeepSeek Harness，请求别名 `deepseek-flash`，用户指定 DeepSeek-V4.1-Flash |
| 作者输入 | Conv2D 示例成果、公开任务、已有 Skill、Conv2D 反馈 |
| 执行者输入 | 当前任务公开 reference、starter、schema、评分工具、平台事实和本轮 Skill |
| 执行者隔离 | 每轮/每题独立会话、Unix UID、HOME 和编译缓存；不提供已有优化答案或作者上下文 |
| GPU | AutoDL A100 PCIe 40 GB，GPU 0；各阶段实际使用不同物理卡 |
| 软件 | Python 3.12.3、PyTorch 2.8.0+cu128、CUDA 12.8、Triton 3.4.0；CUDA 扩展使用公共 Ninja 1.13.2 |
| 预算 | 每个执行 episode 最多 24 小时，可提前完成；六题实际均远低于上限 |
| 运行方式 | 数据盘保存输出和缓存，tmux 持久化，顺序运行，启动 GPU 程序前检查占用 |

模型名称是请求配置，不能单独证明服务商实际后端版本。已保存协议与运行记录，但未统计实际 API 账单；Agent 报告中关于费用的文字不作为“零费用”证据。

同任务 reference、候选和次优解在相应阶段同卡比较。不同任务或阶段之间的绝对延迟不用于判断物理卡差异。当前设备均为 A100 PCIe 40 GB，不能用这些结果证明跨 GPU 型号泛化。

## 4. 评分方法与反馈边界

本地评测复用项目中的 GPU MODE 快照和评分流程。完整流水线包括：

1. **test**：验证公开测试用例正确性。
2. **benchmark**：对所选计分 shape 做正确性检查与计时。
3. **leaderboard**：执行本地计分阶段并产生该行延迟；仍须正确性通过。

本地名为 `leaderboard` 的阶段不是在线官方提交。计分 shape 来自当前快照的计分行；不将其默认解释为线上所有 benchmark 行的几何平均。

本文使用回执中的秒级分数换算成 μs 或 ms。Conv2D、Histogram 报告三个完整评测分数的中位数；其他六题最终验收只执行一轮完整流水线，表中数值来自这一轮的计时结果。评分器内部的多次 CUDA 计时，与完整流水线重复次数是不同层次。

所以“三段流水线 × 三次独立复评”可以看作运行三遍完整流程，共九个阶段，最后汇总三个 leaderboard 分数；它不是九个独立 Agent，也不是九次选择最佳题解。六题最终验收采用一遍完整流程，没有继续使用三次外部重复。

执行 Agent 可以读取公开评分器，并调用它获取开发反馈，反复修改自己的 kernel。独立评估使用相同评分规则，作用是检查冻结文件在独立身份和环境中是否可复现，不提供新的训练反馈。本轮没有引入新的隐藏种子，因此独立评估不能证明排除了对公开 shape、种子或规则的过拟合。

## 5. Conv2D：单样本训练结果

计分 shape：`size=256, kernelsize=32, channels=128, batch=1`；公开计分种子为 `6252`。

| 实现 | 中位数（ms） | 三次完整评测分数（ms） |
|---|---:|---|
| Reference | 3000.596 | 3046.991 / 3000.596 / 3000.167 |
| 用户提供的次优解 | 5.867 | 5.879 / 5.867 / 5.860 |
| 第一轮 Skill 对应执行解 | 40.357 | 39.469 / 40.749 / 40.357 |
| 第二轮 Skill 对应执行解 | **4.591** | **4.851 / 4.591 / 4.584** |

第二轮相比第一轮约快 **8.790 倍**；相比次优解约快 **1.278 倍**。Reference 是正确性锚点，其实现效率与优化解差距很大；论文应把“超过已有次优解”作为更有解释力的训练结果，而非只强调相对 reference 的巨大倍数。自动流程第二轮达标后结束，没有开启第三轮。

### 实现与 Skill 修改的解释

最终执行解采用分块 FFT、频域矩阵乘法和输出拼接。第二轮 Skill 强调：不能仅凭粗略成本模型排除算法族；不能把某个分块配置的显存需求当作整个算法族不可行；应把候选算法族做成正确原型，测量后再深入优化。

这一修改与执行者转向有效的变换域实现相一致，说明该决策规则可能有帮助；但两轮同时包含 Agent 执行随机性和候选搜索差异，缺少同预算重复实验及消融，不能把全部 8.790 倍变化归因于该条规则。

最终代码的 fallback 会临时修改全局 TF32 标志。公开计分路径通过，不等于 fallback 的平台合规性、并发安全和其他输入分支已完整验证。AI 原始报告存在 FLOPs/MACs 混用等问题，本文采用评分回执，不直接采用报告中的所有推导。

证据：[训练结果说明](CONV2D-RESULTS.md)、[控制组](../../outputs/gpu/conv2d-direct-v1/controls.json)、[第一轮复评](../../outputs/gpu/conv2d-direct-v1/round-00/coordinator-evaluation.json)、[最终复评](../../outputs/gpu/conv2d-direct-v1/round-01/coordinator-evaluation.json)。

## 6. Histogram：冻结 Skill 的一次性泛化测试

计分 shape：`size=10485760, contention=10`；公开计分种子为 `8841`。执行者只接收公开任务与冻结 Skill，不接收用户已有 Histogram 次优解；该次优解随后按用户要求作为单独控制组复现。

| 实现或测量条件 | 中位数（μs） | 说明 |
|---|---:|---|
| Reference | 604.058 | 同阶段本地控制组 |
| 用户原次优解 | 43.868 | CUDA 路径确认启用 |
| Agent 原环境，最终同哈希代码的 18 个分数 | 21.519 | 开发期真实评分器测量，非估算 |
| 首次独立评估 | 567.900 | 构建依赖缺失，实际回退到 PyTorch |
| 修复依赖后的同代码独立评估 | **21.504** | 三次：21.504 / 20.480 / 23.767 |

最终 CUDA 实现使用按 block 私有的 256-bin 共享内存直方图、向量化输入读取及全局汇总。此处记录算法用于解释结果；并不意味着把这份答案提供给测试执行者。

### 为什么第一次独立评估失败

执行者与评估器具有不同 HOME。执行者在自己的环境安装了 Ninja，独立评估器无法访问；代码捕获扩展编译异常后自动使用 `torch.bincount`。因此正确性仍通过，但速度退回 reference 附近。

修复包括：将 Ninja 放入共享构建环境；在真实隔离 UID 下检查 Ninja、nvcc 和 C++ 编译器；在评分前确认 `_EXT is not None`，并验证 CUDA 快速路径实际加载。修复后的独立评估从空 HOME/缓存重新编译，通过全部流程。

本次只修复基础设施，没有新开执行 Agent、修改 Skill 或调优候选。原始提交和复评副本 SHA256 一致，初次失败回执保留。该事件说明独立评估确实能发现开发环境没有暴露的交付问题。

### 如何解释 2.040 倍收益

`43.868 / 21.504 ≈ 2.040` 是观察到的原始分数比。候选在导入时有约一秒 dummy GPU 循环预热，环境修复按“同一代码”要求保留了该行为；它可能改变 GPU 时钟和测量条件。因此暂不能把这个比值称作纯算法加速或公平稳态比较的最终结论。

Histogram 不再用于修改本版 Skill 或重新挑选执行 episode。本轮结果是带上述测量限制的单任务迁移证据。历史协调上下文曾在严格隔离要求提出前接触 Histogram 优化源码，虽然本次执行者输入按白名单隔离，仍不能声称整个方法开发过程完全盲测。

证据：[同代码复评](../../outputs/gpu/histogram-frozen-reevaluation-v1/coordinator-evaluation.json)、[CUDA 路径证明](../../outputs/gpu/histogram-frozen-reevaluation-v1/fast-path-proof.json)、[次优解控制](../../outputs/gpu/histogram-suboptimal-control-v1/coordinator-evaluation.json)、[详细分析](HISTOGRAM-REEVALUATION.md)。

## 7. 其他六题：冻结 Skill 的扩展执行结果

六题各运行一个全新执行 episode，依次使用同一冻结 Skill。最终验收每题一轮完整流水线，六题全部通过；没有反馈给作者修改 Skill。

| 任务 | Reference（μs） | 最终解（μs） | 加速比 | 执行者用时（分钟） |
|---|---:|---:|---:|---:|
| Grayscale | 11623.260 | 3076.096 | 3.779× | 14.00 |
| Matmul | 1117.184 | 1116.843 | 1.000× | 22.19 |
| Prefixsum | 8797.867 | 1677.015 | 5.246× | 14.07 |
| Sort | 16274.524 | 4304.333 | 3.781× | 70.10 |
| Vectoradd | 1935.360 | 1159.851 | 1.669× | 18.78 |
| Vectorsum | 1147.924 | 175.749 | 6.532× | 16.74 |

六题执行者墙钟用时合计约 **155.88 分钟（2.60 小时）**；不包含全部部署、reference 控制、最终验收及人工检查时间，也不是 GPU kernel 累计执行时间或 API 费用。

| 任务 | 当前快照的计分参数 |
|---|---|
| Grayscale | size=16384；seed=54352 |
| Matmul | m=4096，n=5120，k=4096；seed=123456 |
| Prefixsum | size=268435456；seed=91357 |
| Sort | size=100000000；seed=6252 |
| Vectoradd | size=16384；seed=54352 |
| Vectorsum | size=52428800；seed=12345 |

`size` 的具体张量解释以对应 `task.py`、`reference.py` 和 `task.yml` 为准，不能把它一律解释为一维元素数量。

### 各题收益来源

**Grayscale：融合计算。** 最终采用 Triton 融合 RGB 加权运算，减少中间张量和多次读写，得到 3.779 倍收益。最终成绩通过完整独立验收。

**Matmul：库实现接近可用最优基线。** 最终保留 `torch.matmul(a, b)`，与 reference 基本持平。初始模板的额外输出复制被移除，但相对模板的收益不能说成超过 reference。严格精度约束使一些自定义方案未能保留；约 0.03% 的差异不能当作实质加速。

**Prefixsum：去除复制，同时使用满足误差要求的精度。** 最终是 `torch.cumsum(x, dim=0, out=out)`。Reference 使用 FP64 扫描，最终方案使用 FP32，公开正确性通过；5.246 倍包含精度与内存流量差异。报告中相对 FP32 starter 约 1.93 倍的收益来自输出复用，是开发测量，未按主表标准单独复评。

**Sort：keys-only CUB 基数排序。** 不生成 reference 所产生但任务不需要的索引，减少流量；采样仅决定是否值得计算全量极值，真正的排序位范围由全量极值确定。Agent 完成 27 次开发流水线；评分流程和其中等待占用较多墙钟时间，不能把 70 分钟理解为一个 kernel 运行了 70 分钟。最终在新身份下重新构建 CUDA 扩展并通过验收。

**Vectoradd：输出复用。** 最终使用 `torch.add(A, B, out=output)`，避免中间结果和复制。比较库、CUDA、Triton 后选择库实现；这表明优化的目标是任务性能，而不必坚持生成自定义底层 kernel。若要把“自动生成底层 CUDA/Triton kernel”作为论文能力，需与本轮较宽的任务定义区分。

**Vectorsum：融合转换与高精度归约。** 两段 Triton kernel 在读取 FP32 输入后，于寄存器内使用 FP64 累加，保留精度并避免完整 FP64 输入副本。6.532 倍不能解释为简单降精度。开发中另做 154 组及近零抵消验证，它们属于开发验证，不能替代未见数据测试。

六题结果呈现了算法选择、算子融合、去除无用输出、工作空间复用和数值策略等多种收益机制。它们与 Skill 的优化流程一致，但缺少不使用 Skill 的同模型、同预算对照，暂不能区分哪些能力来自 Skill、模型已有知识或公开评分反馈。

证据：[六题汇总](../../outputs/gpu/additional-six-v1/RESULTS.md)、[评分与哈希核验](../../outputs/gpu/additional-six-v1/verification.json)、[执行协议和分析](ADDITIONAL-SIX.md)、[Sort 用时审计](../../outputs/gpu/additional-six-v1/sort-timing-audit.json)。

## 8. 冻结 Skill 的内容与人工审核重点

最终任务 Skill 为 [gpu-kernel-opt/SKILL.md](../../artifacts/gpu-kernel-opt/conv2d-trained-v1/SKILL.md)，与五份 references 一起构成完整交付：algorithm-search、evaluation、numerics、precheck、profiling。新执行者应读取整包，而不是只拿主文件。

该 Skill 的核心是决策流程：先确认接口与误差预算，测量基线并建立成本模型；比较候选算法族，枚举分块与工作空间；优先形成正确的库组合原型；在测量支持时替换关键步骤；按误差测试决定精度；使用公开评分器闭环，保留候选和实测证据；最后冻结代码并验收。

人工审核需重点判断：训练案例是否被编码为具体答案；算法族选择是否仍需当前任务实测；来自单个案例的精度阈值是否被误当作普遍规律；平台固定数字是否要求重新读取当前配置；禁止移动输入计算、缓存答案或操纵计时的要求是否充分；以及生成代码对不同输入分支的合规性是否与 Skill 一致。

Skill 通过 AI 静态审查，但这不替代人工审核与经验验证。当前 Skill 写明适用于多个 GPU 型号，描述的是优化流程目标，尚无对应跨型号性能实验支持。

## 9. 运行问题与研究结论限制

| 问题 | 处理及对结论的影响 |
|---|---|
| Histogram 私人 HOME 的 Ninja 无法交付 | 使用共享依赖、真实身份预检及快速路径检查；同代码复评成功，首次结果保留 |
| 六题运行前公共 runtime 的权限不足 | 预检在调用模型和启动 GPU 前拦截；仅开放公共 runtime 的读/遍历权限 |
| 六题同步归档曾为 0644 | 改为 0600，同步器设置 umask 077；修复后实际 UID 不可读其他题答案与私有配置 |
| 归档暴露窗口无法完全排除答案接触 | 已扫描四个执行会话的工具日志，未发现显式归档路径；没有完整 syscall 审计，严格隔离结论有缺口 |
| 原始报告可能高估质量或费用结论 | 主结果以原始回执和源码为准；不使用未经验证的最优性、失败率或零费用声明 |
| Histogram 额外预热 | 保留并披露，不能把与次优解的原始分数比全当作算法效果 |
| 缺少无 Skill / 通用 Skill 对照 | 尚不能证明 Example2Skill 的因果增益或相对其他方法的优势 |
| 公开任务与计分行可见 | 是允许反馈的优化环境；尚未排除公开分布、种子或 shape 的过拟合 |
| 仅一个训练成果、一个指定 holdout | 统计支持有限；其他六题补充行为覆盖，不能替代充分独立的研究评估 |
| 最终重复次数不同 | 两主样本三次，六题一次；六题缺少同标准外部重复与置信区间 |

归档权限事件不否定已记录的正确性和计时结果，但会削弱“执行者绝不可能读取其他题解”的主张。还应披露早期协调上下文接触 Histogram 答案的历史，不能只展示理想隔离架构。

## 10. GPU MODE 平台成绩与提交状态

用户手动上传后提供了 Conv2D 页面成绩 **4112.043 μs（4.112043 ms）**。这是用户提供的在线观测，不是本地独立回执。当前没有取得该提交 ID、源码哈希、完整平台运行结果和平台计分口径，因此本文不确认具体排名，不将其与本地 4.591 ms 合并或解释为同条件下的提升。此处不记录公开姓名。

自动上传在用户改为手动提交时已停止。仓库没有六题完整的官方提交成功回执，不能把“本地六题全部通过”写成“六题均已官方上榜”。

Vectorsum 手动上传曾因头部 `vectorsum_py` 与目标排行榜 `vectorsum_v2` 不一致被拒绝。已生成[仅修复头部的提交副本](../../outputs/gpu/platform-submissions/additional-six-v1/vectorsum_v2/header-fixed/submission.py)，Python AST 与原始实验题解一致，修改记录见 [adaptation.json](../../outputs/gpu/platform-submissions/additional-six-v1/vectorsum_v2/header-fixed/adaptation.json)。这属于平台元数据适配，不是利用测试反馈调优 kernel；尚无该副本的官方通过成绩。

## 11. 可用于论文的表述与后续实验设计

可据当前证据表述：作者从一个 Conv2D 优化成果及训练反馈迭代得到通用 GPU 优化 Skill；与作者上下文隔离的新执行者在训练样本上超过已有次优解；冻结 Skill 后，Histogram 和六个额外任务都产生通过公开验收的实现，多题相对 reference 有显著延迟下降。需要同时披露预热、权限和评测条件限制。

不应据当前结果表述：元 Skill 优化已被验证、Skill 单独导致全部收益、Histogram 是整个方法开发过程的完全盲测、已达到 A100 排行榜第一、已榨干硬件性能、已证明跨显卡泛化，或方法是此前无人研究过的方向。

后续若要增强论文证据，应预注册新的实验：冻结现有方法，安排同模型与同预算的无 Skill、通用 Skill 和示例生成 Skill 对照；使用多个未见输入、多个独立随机执行 episode 和不同 GPU；统一精度、时钟与评分器预热条件；保留模型请求、用时、成本及执行失败；比较直接优化 S 与通过 M 生成 S 的不同路径。统计应报告正确率、任务归一化加速比、波动范围和成本。

这些是后续设计建议，本文整理没有重新运行实验或更新 Skill。**不得根据 Histogram 的反馈修改方法，再把同一个 Histogram 当作未见测试重新报告**；新的方法选择应保留新的、尚未接触反馈的评估任务。

## 12. 最终代码与证据索引

以下均为已完成本地验收的 Agent 题解；题目公开包中的 starter 不是最终解。

| 任务 | 最终代码 | SHA256 前 12 位 |
|---|---|---|
| Conv2D | [submission.py](../../outputs/gpu/conv2d-direct-v1/round-01/submission.py) | 85077eb1afc3 |
| Histogram | [submission.py](../../outputs/gpu/histogram-holdout-v1/submission.py) | 409c5901fc0e |
| Grayscale | [submission.py](../../outputs/gpu/additional-six-v1/solutions/grayscale_v2/submission.py) | be16def90990 |
| Matmul | [submission.py](../../outputs/gpu/additional-six-v1/solutions/matmul_v2/submission.py) | ef3a869bd293 |
| Prefixsum | [submission.py](../../outputs/gpu/additional-six-v1/solutions/prefixsum_v2/submission.py) | 6de574671a8a |
| Sort | [submission.py](../../outputs/gpu/additional-six-v1/solutions/sort_v2/submission.py) | 3b81fa61aeb4 |
| Vectoradd | [submission.py](../../outputs/gpu/additional-six-v1/solutions/vectoradd_v2/submission.py) | 5d2c0a018ed4 |
| Vectorsum | [submission.py](../../outputs/gpu/additional-six-v1/solutions/vectorsum_v2/submission.py) | 90cc5009367e |

完整数值、源码哈希与复核状态另存于[本文的数据核验附件](../../outputs/gpu/experiment-summary-20261009.json)。

其他重要文件：[冻结协议](PROTOCOL.md)、[六题归档隔离审计](../../outputs/gpu/additional-six-v1/isolation-audit.json)、[六题结束检查](../../outputs/gpu/additional-six-v1/completion-audit.json)、[最终 Skill AI 审查](../../outputs/gpu/conv2d-direct-v1/round-01/review.json)。
