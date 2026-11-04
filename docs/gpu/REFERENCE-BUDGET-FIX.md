# Reference 与一小时搜索预算修复

日期：2026-10-20。新实验：`cumulative-v4-20261020`。

## 修复的边界

Reference 的完整基线测量由协调器在每次独立执行前完成，之后才启动执行 Agent 的 3600 秒单调时钟。基线通过 `tools/reference-baseline.json` 交接，并与 TASK.md、评分客户端一起纳入只读输入及哈希校验。执行 Agent 无需重新测量 reference。

一小时用于当前冻结 Skill 指导下的候选算子编写、正确性调试、编译和完整评分。允许阅读 reference 理解语义，也允许用小案例作正确性 oracle；评分器内部必要的 reference 比较不变。禁止在搜索窗口内重复优化、基准测试或 profiling 未改变的 reference。候选评分和必要的 oracle 比较仍计入搜索时间，不人为扣除。

作者生成 Skill 单独计时。作者收到基础设施约束，元 Skill 本身不改；任务 Skill 仍由作者 AI 从训练案例生成，五阶段之间按原定方式累计训练反馈。

## 实际命令超时

使用 Harness 自带配置，未重写 Bash 工具：

| 配置 | 新值 |
|---|---|
| `tool-bash.enableRunInBackground` | `false` |
| `tool-bash.promoteOnTimeout` | `false` |
| `bash-sandbox.timeoutMs` | 120000 |
| `bash-sandbox.maxTimeoutMs` | 300000 |
| `bash-sandbox.graceMs` | 2000 |

超时后由原生进程管理终止命令及其子进程，并向 Agent 返回真实超时信息，不再成为无限后台作业。正式容器继续使用 `--init` 回收孤儿进程。任务指令要求可选的候选 profiler 使用代表性小案例及 30 秒硬限制；超时后回到候选实现与测量，不能只提高超时重跑同一诊断。30 秒诊断要求是执行规范，通用命令上限由运行时配置执行。

GPU 利用率不是目标分数，不用空转、虚假工作或重复不变代码人为占满 GPU。

## 验证

- 本地 26 项相关测试通过，包括基线先测、执行者独享完整预算、基线文件只读交接、同一截止时间续接、原生硬超时配置和模型凭据隔离。
- A100 两次真实隔离 DSh 测试通过：1000ms 超时正确反馈，无后台提升，子进程已回收，超时后下一次工具写入成功，耗时约 10.75 / 11.41 秒。
- 首次测试漏加生产环境已有的 `--init`，子进程回收断言失败，记录保留；补齐相同容器配置后重测通过。未隐藏失败记录。

## 运行与证据

新运行目录：`/data/sunjh/example2skill/cumulative-v4-20261020`。五阶段、每阶段两个新隔离执行者，各 3600 秒；仅 Conv2D，不运行对比或测试集。使用用户当前 `experiments/gpu/.env`，部署核对原始文件哈希，模型配置不在公开包中。

公开冻结包：`outputs/gpu/cumulative-v4-20261020/frozen-final/bundle/`。镜像沿用已修复 SSE 的 `e2s-cumulative:20261020-sse1`，部署校验镜像 ID。无需重新上传大型依赖。

旧运行 `/data/sunjh/example2skill/cumulative-v3-20261019` 已停止并保留全部材料，标记被新协议替代。其首轮有人为终止 profiler 的干预，不能当作完全无人干预的有效重复；不把旧结果混入新链的作者反馈。

真实超时测试保留在 `/data/sunjh/example2skill/timeout-preflight-20261020/`；首次结果为 `tests/`，通过的生产配置重测为 `tests-init/`。新运行有 30 秒 GPU/子任务监控及 900 秒阶段归档。观察日志增长不足以证明搜索正常；应同时检查子任务时长、CPU/GPU 活动和有效评测进展。
