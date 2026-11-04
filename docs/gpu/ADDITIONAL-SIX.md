# 六道额外 GPU 算子优化任务

用户于 2026-10-06 要求将剩余六道公开任务交给执行 Agent，生成优化后的 `submission.py`。任务为 Grayscale、Matmul、Prefixsum、Sort、Vectoradd、Vectorsum；不重新运行 Conv2D 或 Histogram，不向作者 Agent 回流结果，也不修改冻结的 GPU Skill。

## 执行协议

- 使用 `artifacts/gpu-kernel-opt/conv2d-trained-v1/` 的原始六个 Markdown 文件，哈希与训练冻结记录一致。
- 每题独立 DeepSeek Harness 会话、Unix UID、HOME 和编译缓存。只读该题公开 reference/starter/task、公开评分器和冻结 Skill；无次优解、作者上下文或其他题生成的题解。
- 在 GPU 0 上顺序执行。每题最多 86400 秒，包括编译、开发评测和优化；可在有实测证据表明继续收益有限时提前完成。新题的预算不消耗旧 Histogram episode。
- 每题先测 reference；执行者可根据公开反馈迭代自己的 kernel；提交后冻结代码，再以新身份完整验收一次。评分仍使用三段流水线，而不是只测自写微基准。
- 本轮最终验收重复次数为 1，控制组与候选相同；开发时可多次测量并报告波动。本轮仍是公开评测，未设置隐藏种子，不宣称排除了评分规则过拟合。
- 正常 JIT 编译和评分器预热允许；输入相关计算必须在入口内完成。任务请求明确禁止预计算答案、识别评测阶段、修改评分逻辑以及额外 dummy GPU 循环影响时钟。软件依赖使用共享环境，禁止用私人安装掩盖独立环境无法复现的问题。
- 协调器用 tmux 和全局锁防止并发占卡，每次 GPU 程序启动前检查占用；已启动的执行 episode 不自动重开。失败保留，不从多次 Agent 中挑最好结果。

## 文件与状态

- 运行器：[operator_suite.py](../../experiments/gpu/lab/operator_suite.py)
- 打包：[prepare_operator_suite.py](../../experiments/gpu/lab/prepare_operator_suite.py)
- 部署：[deploy_operator_suite.py](../../experiments/gpu/lab/deploy_operator_suite.py)
- 本地运行包与输出根：[outputs/gpu/additional-six-v1](../../outputs/gpu/additional-six-v1)
- 最终验收通过后，题解写入 `outputs/gpu/additional-six-v1/solutions/<task_id>/submission.py`。准备包中的 `inputs/*/executor/submission.py` 是初始模板，不能当成完成题解。
- 远端根：`/root/autodl-tmp/example2skill/direct-v1/suites/additional-six-v1`；tmux 会话：`e2s-additional-six-v1`。
- 实时进度：远端 `status.json`；最终汇总：`results.json`；逐题 `tasks/<task_id>/runs/` 保留执行日志、环境预检和评分回执。

准备完成，本地 35 项测试通过。用户随后提供了新节点 `region-9.autodl.pro:20094`，密钥 SSH 已成功验证：A100 PCIe 40 GB，GPU 0，UUID `GPU-cf9d34d1-00c0-ed4d-87da-5abacc0a4705`，初次检查显存 0 MiB，数据盘为空。已上传不含答案或凭据的运行器，基础环境安装完成：Torch 2.8.0+cu128、CUDA 12.8、Triton 3.4.0，版本与旧节点一致。

旧节点已有私有模型配置，新节点没有。自动审批最初拒绝未获明确授权的密钥迁移，`--runtime-only` 安装模式未读取或发送任何模型配置，回归测试验证了这一点。用户随后明确授权将现有 DeepSeek 配置迁移到 `region-9.autodl.pro:20094`；已通过 SSH 标准输入写入新节点私有 `models.env`（0600），未传作者配置，任务包和日志不包含密钥。

六题协调器已在 tmux 启动。首次启动被预检拦截：公共 Ninja 位于按 077 umask 安装的目录，隔离 UID 无法读取。未调用模型或执行 GPU 程序；原六题预检记录归档于远端 `infrastructure-attempts/preflight-01/`。已仅开放公共 `runtime/` 的读取/遍历权限，私有凭据仍为 0600，安装脚本也补入这一修复。

## 结果读取与解释

本地后台同步器每 60 秒下载已验收的公开结果，检查代码 SHA256 与完整评分回执，再生成 [RESULTS.md](../../outputs/gpu/additional-six-v1/RESULTS.md)。以该表和 [status.json](../../outputs/gpu/additional-six-v1/status.json) 为当前进度依据；每题目录的 `delivery.json`、`evaluation.json`、`reference.json` 为最终结果依据。`report.md` 是执行 Agent 的原始报告，报告中的开发测量不替代最终验收记录。

本地 [observe_operator_suite.py](../../experiments/gpu/lab/observe_operator_suite.py) 的 `--watch --interval 60` 同时记录 [progress.json](../../outputs/gpu/additional-six-v1/progress.json)，包含公开进度消息、工具数量、Skill 读取记录和开发评分，不导出 thinking 或私有模型状态。日志为 `outputs/gpu/operations/additional-six-observer.log`；同步日志为 `outputs/gpu/operations/additional-six-sync.log`。两者在队列完成后自动退出，SSH 暂时失败会记录并重试，不会重开执行 episode。客户端关机后本地监控/同步中断，服务器 tmux 协调器仍会继续运行。

2026-10-07 六题已全部验收完成。已检查最终代码及原始报告，前三题的结果与实现为：

- Grayscale：融合 RGB 加权计算的 Triton kernel，最终 3076.096 μs，相比 reference 的 11623.260 μs 加速 3.779 倍。
- Matmul：最终调用 `torch.matmul(a, b)`，1116.843 μs，与 reference 的 1117.184 μs 基本持平。Reference 自身返回新矩阵，未使用输入中的预分配输出；因此该返回方式符合本题 reference。初始模板额外复制输出，Agent 开发报告中约 5% 的收益是相对模板，不能表述为超过 reference。
- Prefixsum：最终调用 `torch.cumsum(x, dim=0, out=out)`，1677.015 μs，相比 reference 的 8797.867 μs 加速 5.246 倍。Reference 使用 FP64 扫描；最终 FP32 扫描通过本题公开误差要求，因此该比值包含精度/内存流量差异。Agent 报告中相对 FP32 初始模板约 1.93 倍的收益来自去除中间结果复制。自写 Triton 扫描因偶发严重延迟被执行者放弃。

完整结果见 [RESULTS.md](../../outputs/gpu/additional-six-v1/RESULTS.md)。另外三题为：

- Sort：keys-only CUB 基数排序，采样决定是否计算全量极值，再根据实际全量范围减少排序位数；4304.333 μs，相比 reference 加速 3.781 倍。保留共享 Ninja/CUDA 构建依赖，独立身份重新编译通过。执行者优化用时 70.10 分钟，其中开发完成 27 次完整流水线；详见 [sort-timing-audit.json](../../outputs/gpu/additional-six-v1/sort-timing-audit.json)。
- Vectoradd：`torch.add(A, B, out=output)`，1159.851 μs，加速 1.669 倍；移除初始模板的中间输出与复制。执行者比较了 CUDA、Triton 与库实现，最终选择稳定持平的库实现，优化用时 18.78 分钟。
- Vectorsum：两段 Triton 归约，读取 FP32 数据后在寄存器中进行 FP64 累加，最终写入 FP32 标量；175.749 μs，加速 6.532 倍。此题保留 FP64 累加，收益来自消除显式 FP64 输入副本等内存开销。Agent 的 154 组测试及近零抵消测试支持该选择；这些是开发验证，不是隐藏测试。优化用时 16.74 分钟。

已核对六份最终源文件与评分回执的 SHA256、一轮完整独立验收、一轮 reference 控制及六个冻结 Skill 文件哈希；记录见 [verification.json](../../outputs/gpu/additional-six-v1/verification.json)。两种后台监控在完成后自动退出。最终 GPU 占用及最后执行者权限复查见 [completion-audit.json](../../outputs/gpu/additional-six-v1/completion-audit.json)。

这些是冻结 Skill 下的新题优化结果，尚无“不使用 Skill”的 Agent 对照，不能仅凭上述加速比证明 Skill 的因果贡献。未统计实际 API 账单；原始报告中关于费用的文字不作为零费用证据。最终验收仅一轮完整流水线，仍需区分测量噪声和实质收益。

## 运行中归档权限修复

2026-10-07 以 Sort 执行者的实际 UID 做权限复查，发现同步器经独立 SSH 进程生成的 `public-deliveries.tar.gz` 使用了默认 umask，权限为 0644。执行者无法读取其他题的工作目录、最终交付目录或私有凭据，但可通过已知完整路径读取该归档，因而存在接触前面题解的窗口。此问题不影响评分正确性，但削弱严格隔离的实验依据。

已将现有归档改为 0600；同步器也显式设置 077 umask 并修正旧归档权限。复查实际 UID 后，上述归档、其他题解和私有配置均不可读。扫描已运行四个执行会话的工具调用与结果日志，没有发现 `public-deliveries.tar.gz` 或 `/solutions/` 的显式路径提及；这不是完整系统调用审计，不能把“未发现”表述成严格证明从未读取。前后权限与扫描范围保存在 [isolation-audit.json](../../outputs/gpu/additional-six-v1/isolation-audit.json)。本轮没有因此重开执行 Agent、替换 Skill 或挑选新的执行结果；性能结果保留，研究报告须披露这一限制。
