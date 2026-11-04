# Baseline TRANSPORT 中断恢复

用户于 2026-10-24 明确要求修复并继续试验。此次仅修改运行基础设施，不修改任务 Skill、作者输入、模型、评分器、硬件频率或7200秒执行预算。

## 已确认的问题

S1、S2 两路均完成7200秒并通过独立验收。S3 搜索约4271秒时，GPU0 执行者退出并报 `dsh: TRANSPORT: DeepSeek Messages transport failed`；协调器随后取消 GPU1。原恢复逻辑只识别 STREAM_CLOSED，未处理 TRANSPORT。没有发现硬件监控异常。

## 修复

- 识别明确的 STREAM_CLOSED 和 TRANSPORT 错误，使用已持久化的同一 DSh 会话恢复；找不到会话或会话改变时拒绝换新上下文。
- 退避等待计入原截止时间，不重新分配预算；连续传输失败最多6次，避免无限请求。成功返回后清零连续失败计数。
- 已能识别的鉴权、权限、配额和上下文/模型配置错误直接失败，不作为临时传输问题重试。错误内容不足以区分根因时，重试上限仍然生效，不宣称所有网络故障均可恢复。
- 31项相关回归检查通过，包括原截止时间、同一会话、退避计费时长、持久故障有界、鉴权不重试与双卡隔离。

## 此次 S3 如何继续

原截止时间已过，不能把新运行接成原来两小时的连续曲线。原两路 executions、parallel 完整归档为带 interrupted-transport01 后缀的目录，原候选分数和额外开销保留，但不纳入完整阶段主统计。

使用同一份冻结 S3，启动两次新的、彼此隔离的7200秒搜索。作者不重新生成 S3，S1/S2 不重跑；完成后继续 S4–S8。新执行者不读取原中断运行的代码或对话。后续作者历史包含明确的基础设施中断标记。

旧 full_window.py、协议、状态与汇总已备份；新的恢复协调器使用单独文件。协议中的基础设施哈希更新有审计记录，不能将此批运行描述成从未发生过环境补丁。

恢复时还处理了两项基础设施问题：由 root 容器恢复 root 所有的状态快照，避免普通宿主用户读取失败；将旧角色目录和中断档案的顶层权限封闭，避免新容器复用 Unix UID 后读到旧代码或上下文。只改目录访问权限，文件内容保留。已使用两位新执行者的真实 UID 实测：当前 TASK 可读，旧中断代码、旧运行状态和对方 TASK 不可读。

目前已通过网络门禁，S3 的两路新执行者均已启动7200秒计时并真实调用工具，未观察到新的传输错误。后台硬件与进度监控已核对运行，后续继续 S4–S8。

## 证据

- [恢复补丁及已完成结果哈希](../../outputs/gpu/cumulative-example-only-v1-20261023/recovery-transport01/transport01-patch.json)
- [S3 原中断与新运行说明](../../outputs/gpu/cumulative-example-only-v1-20261023/recovery-transport01/training/round-02/infrastructure-retry.json)
- [保留的前两阶段结果](../../outputs/gpu/cumulative-example-only-v1-20261023/recovery-transport01/results.json)

运行代码：experiments/gpu/lab/full_window.py；部署恢复：experiments/gpu/lab/recover_baseline_transport.py。基础设施恢复不构成 Skill 性能改善证据。
