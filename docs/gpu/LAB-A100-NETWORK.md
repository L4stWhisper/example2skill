# 实验室 A100 网络与保守锁频配置

验证日期：2026-10-19（Asia/Shanghai）。首次配置仅检查模型列表；随后按用户要求完成小型真实生成和作者 Harness 工具调用测试。未启动正式 GPU 训练/测试实验。

## 已验证状态

- 学校入口机：lab157，10.103.10.157，账户 sunjh。
- A100：laba100，192.168.2.241，账户 sunjh，A100-SXM4-80GB × 2。
- 两台服务器原先不能直接互访；A100 原先不能直连 10.103.10.157:3100。
- 学校机已部署隔离的 OpenVPN 客户端，使用用户已有的客户端配置及证书。
- 通过 VPN 及 SSH 反向转发，A100 的回环端口 18083 可访问学校机 API。
- 从 A100 发起带认证的 GET /v1/models 返回 HTTP 200，153 个模型条目，耗时约 0.13 秒。没有发起 chat/completions 或其他模型生成请求。
- API 服务列出了 glm-5.3、gpt-5.6-sol 等模型 ID；列表可见不等于所有模型的生成、工具调用和价格均已验证。

## 链路和实际配置

学校机运行的 SSH 客户端通过本机回环 22241 进入 VPN 容器，再连接 A100 SSH。该客户端建立反向端口转发：

```text
A100 127.0.0.1:18083
    → SSH 反向转发（穿过学校机的 OpenVPN 网络容器）
    → 学校机 10.103.10.157:3100
```

**A100 上使用的配置：**

```dotenv
E2S_AUTHOR_BASE_URL=http://127.0.0.1:18083/v1
E2S_AUTHOR_API_FORMAT=openai-chat
```

令牌沿用用户已有的私有配置，不写入本文件。模型保持各实验显式配置；不覆盖已冻结实验的 GLM/DeepSeek 设置。未来新实验若换成 gpt-5.6-sol，需单独验证工具协议和预算，不能与旧实验混成同一模型对照。

此方案没有为 A100 增加校园网直连路由；应用通过上面的回环 URL 访问 API。也没有修改学校服务器宿主默认路由。容器中使用 route-nopull，并仅增加 192.168.2.241/32 的路由；它不会把整台学校机流量导入 VPN。

## 学校服务器上的资源

| 资源 | 名称或路径 |
|---|---|
| VPN 容器 | e2s-sunjh-a100-vpn |
| VPN 到 A100 的 SSH 代理 | 学校机 127.0.0.1:22241；没有绑定公网接口 |
| API 转发 tmux 会话 | e2s-a100-api-forward |
| 私有配置目录 | /home/sunjh/.config/example2skill/a100-vpn/，目录 700、敏感文件 600 |
| 日志、缓存、启动脚本 | /data/sunjh/example2skill/network/ |
| 转发启动脚本 | /home/sunjh/.config/example2skill/a100-vpn/forward-api.sh |

转发私钥在学校服务器生成，没有复制用户本机主私钥。A100 上相应公钥限制远端监听为 127.0.0.1:18083、禁用 PTY/agent/X11 并禁用命令执行。A100 主机密钥通过原有已认证 SSH 会话读取并固定，转发使用 StrictHostKeyChecking=yes。

容器仅取得 TUN 和必要的网络管理权限，未使用 host 网络或 privileged 模式。OpenVPN 安装在该容器内；软件包缓存和日志在数据盘。

## 启停与验证

在学校机上查看：

```bash
docker inspect -f '{{.State.Status}}' e2s-sunjh-a100-vpn
tmux has-session -t e2s-a100-api-forward
```

VPN 容器采用 unless-stopped 重启策略；SSH 转发脚本遇到断连会重试。学校机整机重启后，tmux 不自动恢复，需要重新启动转发：

```bash
tmux new-session -d -s e2s-a100-api-forward \
  '/home/sunjh/.config/example2skill/a100-vpn/forward-api.sh >> /data/sunjh/example2skill/network/api-forward.log 2>&1'
```

仅在会话不存在时执行上述命令；若已手动停止 VPN，则先 docker start e2s-sunjh-a100-vpn。

停止本项目链路：

```bash
tmux kill-session -t e2s-a100-api-forward
docker stop e2s-sunjh-a100-vpn
```

从本机经学校机链路进行只读认证验证：

```powershell
python -X utf8 experiments/gpu/lab/verify_school_network.py
```

该验证读取现有 experiments/gpu/.env 中的令牌，经 SSH stdin 传到 A100 进程内，仅请求模型列表，不打印令牌、不把令牌写入项目或日志。即使本机没有 A100 VPN，此命令仍可通过可达的学校入口机访问 A100；仍需本机能访问校园网入口。

部署脚本 deploy_school_vpn.py 仅用于首次部署，检测到同名容器会拒绝覆盖，不应当作日常启动命令。

## GPU 0 锁频

使用现有 Docker 授权，在只暴露 GPU 0、无网络、无宿主挂载的临时容器中执行了 NVML 管理命令。GPU 0 核心频率上下界设为 **900 MHz**，持久化模式 Enabled；显存频率未改。GPU 1 未修改，核对时仍为持久化 Disabled、空闲 210 MHz。

900 MHz 是本次保守起点，不是实测最优频率。空闲观测为 GPU 0 约 42–43°C、GPU 1 约 39°C；没有负载下热稳定性证据，因此不能断言散热故障或已经消除降频。

GPU 重启或驱动重载后应重新核对，不假设锁频永久保留。读状态：

```bash
gpustat
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,persistence_mode,temperature.gpu,memory.used --format=csv
```

有管理员权限时对应设置为 nvidia-smi -i 0 -lgc 900,900 和 nvidia-smi -i 0 -pm 1；恢复核心动态频率使用 nvidia-smi -i 0 -rgc。恢复原先的持久化状态可使用 nvidia-smi -i 0 -pm 0，但须先确认没有本项目仍在运行的任务。不要对全部 GPU 批量执行。

后续计算实验须先执行 gpustat，使用同一卡、同锁频测 reference、案例对照和候选，记录温度、功耗、实际时钟及 thermal/power 降频原因。不要将这台 80GB SXM4 的成绩与旧 AutoDL 40GB PCIe 的成绩直接视作相同硬件对照。先做短、小样本测试，再决定是否扩大运行。

参考：[NVIDIA nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)、[OpenVPN route-nopull 文档](https://openvpn.net/community-docs/community-articles/openvpn-2-7-manual.html)。

## 模型与费用约束

用户要求每月总费用不超过 1000 美元，日常在预算允许时优先较强模型，实验先用小样本验证。项目计划采用 900 美元主动停止阈值，余下 100 美元保留给计费延迟、并发请求及其他使用；这只是执行预算政策，不是已安装的服务端硬限额。

正式发起付费实验前必须检查当月累计费用（包括同账户其他调用）、实际模型单价、输入/输出 token 上限及预计作者/执行轮数。无法得到可靠账单或价格时不自动启动长实验；不能按其他服务商同名模型的价格估算为本服务价格。新流程将模型与实验费用分开记录，触及停止阈值后停止安排新调用。

网络初验只做模型列表请求；后续真实作者测试见下节。尚未验证该账号的服务端月度配额设置。硬性月限额仍需服务端计费/配额机制或后续统一调用网关落实，不能仅靠此文档保证其他客户端的总消费。

## 真实作者 Agent 验证（2026-10-19 补充）

A100 原先没有可用的 Z-code 作者运行时，现已将旧实验同版本 3.14.4 安装到 `/data/sunjh/example2skill/runtime/zcode-3.14.4/`，复用该服务器的 Node v24.14.0。模型采用 GLM-5.3、openai-chat，Base URL 为 `http://127.0.0.1:18083/v1`。本次为小型通信及工具测试，没有加载训练案例或恢复旧实验。

| 检查 | 实际结果 |
|---|---|
| 真实 chat/completions 请求 | HTTP 200，返回模型 glm-5.3，正文为 OK |
| 上述小请求耗时 | 4.022 秒 |
| 上述小请求 usage | 输入 17、输出 49，共 66 tokens；输出中含 46 reasoning tokens |
| 实际作者 Harness | Z-code 3.14.4，命令与旧作者均使用 node zcode.cjs --json --prompt |
| 作者任务 | 使用工具创建 author-api-ok.txt，内容为本次随机生成的指定标记 |
| 作者结果 | 文件已创建且标记匹配，退出码 0，stderr 为 0 字节 |
| 作者运行耗时 | 16.423 秒 |
| GPU / 正式实验 | 未使用 GPU，未启动正式实验 |

66 tokens 仅是第一条直接 API 小请求的 usage，不包含作者 Harness 的请求量，不应冒充整次验证的总 token 或总费用。本次未核算服务商美元账单，不估写费用。

服务器完整测试目录：`/data/sunjh/example2skill/network-check/author-smoke-20261019-150531/`。凭据只存于该目录下的私有 state 配置，不包含在公开回执中。

本地可审核的[结构化结果](../../outputs/gpu/operations/lab-author-api-smoke-20261019.json)。复现脚本为 experiments/gpu/lab/verify_author_harness.py；每次执行会发起真实付费请求，不能当作无成本的健康检查循环。

### 过程中发现的网络中断

第一次真实测试（目录 author-smoke-20261019-145731）因 ConnectionResetError 失败。当时学校端 VPN 进程仍显示已连接，但到 A100 的 SSH 握手超时，A100 回环 API 监听也已消失。重连本项目的学校 VPN 容器后恢复，第二次真实请求及作者工具测试均通过。失败目录保留，未覆盖为成功。

本机旧 VPN 与学校 VPN 当时均在运行，地址分别为 10.9.0.14 和 10.9.0.18；现有证据不足以确定中断由客户端冲突、VPN 服务端路由状态还是其他网络因素引起。没有关闭本机 VPN，也没有擅自修改服务器防火墙。已有 SSH 自动重试能处理一般断连，但没有实现 VPN 数据链路失效时的自动重连监管，不能声称长期实验网络稳定性已获保证。

### 为什么旧 AutoDL 能调用学校 API

旧 AutoDL 实验也将作者及执行者运行在服务器上，但二者 API 路径不同：

```text
旧作者：AutoDL 127.0.0.1:18083 → 本机维持的 SSH 反向隧道 → 学校 10.103.10.157:3100
旧执行者：AutoDL → https://api.deepseek.com（配置的 DeepSeek 官方公网 API）

本次作者：A100 127.0.0.1:18083 → 学校服务器维持、经 VPN 的 SSH 反向转发 → 学校 API
```

因此旧 AutoDL 能使用中转，是因为先前已经配置过隧道和模型凭据，不代表 AutoDL 能直接访问校园私网 IP。旧链路依赖本机及其校园网连接；本次 API 转发运行在学校服务器上，本机仅用于发起管理 SSH 和查看结果。

## 当前累计反馈实验的网络及安装记录（2026-10-19）

本节更新当前运行配置；上面的 18083 为早先验证记录。新实验使用 A100 回环端口 **18183**，由 lab157 的专用 SSH 转发至学校 `10.103.10.157:3100`。仅映射传输地址，不改写用户 `.env` 的模型、密钥或原文件。

作者和执行者都读取 `experiments/gpu/.env`。本次冻结时作者为 `glm-5.3`，执行者为 `deepseek-v4.1-flash`，两端原始地址都是学校中转 `/v1`。执行者 Harness 使用中转的 Anthropic messages 兼容接口。

| 小型真实验证 | 结果 |
|---|---|
| 作者，18 点前的最新验证 | API HTTP 200；Z-code 工具写入随机标记正确，退出码 0，工具任务 15.868 秒 |
| 执行者，最新验证 | DSh 工具写入随机标记正确，退出码 0，工具任务 19.689 秒 |
| 资源及实验范围 | 两个验证都未用 GPU、未加载训练案例、未开始正式搜索预算 |

无密钥的[结构化回执](../../outputs/gpu/cumulative-v3-20261019/harness-connectivity-probes.json)已取回。这两次是宿主机用户下各自私有 HOME 的连通测试；正式运行仍须在实验容器内验证独立降权身份及访问隔离。

依赖安装改为本机 D 盘下载 Linux/Python 3.12 软件包，官方 SHA256 校验通过后通过 SSH/SFTP 传入 `/data/sunjh/example2skill/setup-cumulative/`。47 个 Python 包约 3.96 GB，另有 Node 安装包。公开 DSh 运行包复用服务器上的 `0.2.0-rc.2` 安装；其配置、密钥和 Agent HOME 不进入镜像。新镜像用本地包离线安装 Python 依赖。

上传使用四个互不重叠的队列，限制在途缓冲，断线后续传并核对完整文件哈希。安装等待不计入执行者的一小时预算。用户指定的五阶段、每阶段两次隔离搜索仍在队列中；此条记录不代表正式实验已经启动，也不代表已有本轮性能结果。

当前传输链路偏慢，且观察到多路 SSH 同时重置。18:06:20–18:11:20 暂停本实验的学校侧 VPN 做单客户端诊断，结束后 VPN 与 API 转发自动恢复；没有关闭用户本机 VPN。现有证据还不能确定并发 VPN 登录是否为原因。模型真实调用曾成功，但短时健康探测仍会超时，不能把进程存活等同于链路长期稳定。

本地监督入口是 `experiments/gpu/lab/watch_runtime_progress.py`，每分钟采样公开状态；当前快照为 [latest-progress.json](../../outputs/gpu/runtime-transfer/latest-progress.json)，历史为 `outputs/gpu/runtime-transfer/monitor-events.jsonl`。上传恢复守护为 `watch_runtime_transfer.py`。它们不读取原始 Agent 日志或输出凭据。

### 失效监听与恢复（同日后续）

随后确认专用 18183 端口仍由旧 sunjh SSH 服务会话持有；lab157 新转发持续报告 `remote port forwarding failed`，A100 请求则超时。按端口 socket、UID、进程名及启动标识核对后，以普通 sunjh 身份终止了这一旧会话。新转发自动绑定成功，无密钥 `/v1/models` 探测连续返回预期 401。由此定位了一个转发无法恢复的具体原因，仍不能据此判断底层 SSH 重置是否来自 VPN 并发登录。

已在 A100 启动 `tmux: e2s-api-relay-health`，源码为 `experiments/gpu/lab/relay_health.py`。每 30 秒做不带密钥的 HTTP 探测，两次传输失败后，最多每小时恢复六次本用户的专用 SSH 监听。临时 Python 容器的根文件系统只读，SYS_PTRACE 权限用于识别不可转储 SSH 描述符，检查代码仅读取本用户的相关元数据；实际恢复信号由普通 sunjh 用户发出，并复核 UID、进程名和启动标识。检查容器没有暴露 GPU、挂载用户数据或授予 CAP_KILL。状态记录在 A100 数据盘 `network/relay-health.json` 和 `.jsonl` 中。


### ?????????????2026-10-19 ???

??????????????????????????????????????????????????? Agent ??????????????? Python ?? torch?triton?ninja?????????????? Python ?????????????? PyTorch ?????????? CUDA 12.9.1/cuDNN ????????? Agent Harness?

48 ??????? 3,993,103,264 ???? lab157 ?????????? SHA256 ???? Windows ???????????????? tmux `e2s-campus-runtime-transfer` ????????????????? SHA256??? SSH ??????????????? RPC?????????????? shell??????? `/data/sunjh/example2skill/runtime-staging/transfer-status.json`??? `source_bytes_written_to_ssh` ???? SSH ????????????????

?????????????????????????????????????????????????? Agent ??????????????????????????????


## SSE compatibility repair (2026-10-20)

The school relay was observed emitting two JSON-identical `message_start` events consecutively before content in actual DSh tool requests. Both unpatched isolated tool probes failed; the earlier simple text-only streaming probe did not reproduce it. This is direct evidence of a relay response compatibility issue, not evidence of duplicate model execution. No credentials or message contents were retained in protocol receipts.

The runtime-only overlay `e2s-cumulative:20261020-sse1` changes the installed DSh translator to accept only an identical repeated start before any content blocks and before settlement. Different IDs, usage, or other fields still fail; duplicates after content still fail. The actual translator passed 7 regression checks. Both patched isolated tool probes completed with verified random file contents, including one response that still contained the duplicate start. Receipt: `outputs/gpu/cumulative-v3-20261019/sse-compat-tool-tests.json`. Build source: `experiments/gpu/lab/patch_dsh_sse.py`; A100 build audit: `/data/sunjh/example2skill/setup-sse-compat/`.

Failed preflight records and the old stopped container were archived. Before resuming, recovery checked no training rounds existed, all frozen source hashes matched, and private model configuration hash was unchanged. Only the launch image tag changed; scientific inputs and the five-stage/two-repeat protocol did not. The recovered queue performs the network gate and normal fresh-UID preflight again. No training success is implied by these tool tests.


### First-repeat low GPU utilization investigation (2026-10-20)

Stage 1 / repeat 1 passed reference scoring (2.9597920735677086 s), then only one candidate completed formal evaluation and failed correctness; compile_rc was 0 and shared build-tool preflight passed. Subsequent low GPU utilization was traced to the executor running `torch.profiler` on the largest deterministic convolution: the Python process consumed one CPU core and approximately 14 GB RSS for more than 14 minutes while GPU utilization was 0%. The observed bash tool response explicitly says timeoutMs backgrounds the job rather than terminating it. The executor then waited on job_output. This is not evidence of a failed GPU or an API wait. The exact native profiler stack was not inspected, so the precise internal CPU operation remains unconfirmed.

The operator verified PID 2456, UID 995, exact command `python /tmp/prof.py`, and process start ticks, then sent SIGTERM using pidfd. The budget clock, Skill, and kernel code were unchanged. Audit is in the experiment root under `operations/profiler-abort-*.json`. This repeat has an external operational intervention and MUST NOT be described as an entirely unassisted executor run. The executor resumed, then retried the same profiler redirected to a file; terminating a process alone did not correct its search policy. No algorithm hints or forged tool-output messages were injected.

The 30-second read-only active monitor now includes GPU utilization and alerts for long high-CPU child processes. Log growth alone is insufficient evidence of useful search progress. Future protocol revisions should distinguish tool backgrounding from hard time limits and bound diagnostic overhead, with any changed search rules applied consistently and disclosed. These revisions have not been silently inserted into the running frozen Skill.
