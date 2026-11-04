# 实验室服务器配置与使用规范

记录日期：2026-10-04（Asia/Shanghai）。来源：用户提供的《实验室服务器快速上手指南》、SSH 配置及后续更正。用户已确认四台 3090 服务器修复，`nvidia-smi` 恢复可用；这条更新替代原指南的故障和命令不可用说明。未进行网络、账户、VPN、密钥或实时 GPU 状态实测。

## 账户与实验目标

- 用户名：`sunjh`。
- 普通入口：`ssh sunjh@10.103.10.157`。
- Example2Skill 接下来的实验计划使用实验室 A100 节点。
- 优先 SSH Key 登录，用户提供的 IdentityFile 为 `~/.ssh/id_ed25519`，指本地客户端路径；不代表已经确认该密钥存在或服务器接受它。
- 不在长期资料、仓库、脚本或日志中保存登录密码、私钥、API key。用户提供的初始密码未收录。

## 节点

| SSH 别名 | IP | GPU 配置 | Home | Data | 访问与状态 |
|---|---|---|---|---|---|
| lab151 | 10.103.11.151 | RTX 3090 24 GB × 8 | /home/sunjh | /data/sunjh | 校园网；服务器已修复，账户是否补开通待确认 |
| lab154 | 10.103.11.154 | RTX 3090 24 GB × 8 | /home/sunjh | /date/sunjh | 校园网；服务器已修复，账户是否补开通待确认 |
| lab157 | 10.103.10.157 | RTX 3090 24 GB × 8 | /home/sunjh | /data/sunjh | 校园网；登录入口/跳板 |
| lab158 | 10.103.10.158 | RTX 3090 24 GB × 8 | /home/sunjh | /data/sunjh | 校园网；通过 lab157 跳转 |
| laba100 | 192.168.2.241 | A100 80 GB × 2 | /home/sunjh | /data/sunjh | 需要 VPN；本项目计划使用 |

`lab154` 的 `/date/sunjh` 按指南原样保存，不擅自更改为 `/data/sunjh`。使用前核实挂载路径。A100 VPN 详情另见实验室《A100连接指南》，用户尚未提供具体配置；不假设普通校园网或 3090 跳板可替代 VPN。

## 必须遵守的存储规则

1. `/home/sunjh` 仅存代码和配置文件。
2. 数据集、模型权重、实验输出、日志、Conda 环境全部存入 `/data/sunjh`；lab154 按其实际挂载使用 `/date/sunjh`。
3. 安排实验时，将下载缓存、模型缓存、编译缓存、临时大文件也放到数据盘，避免它们默认落入 Home/系统盘。可按需指定 `HF_HOME`、`TORCH_EXTENSIONS_DIR`、`TRITON_CACHE_DIR`、`PIP_CACHE_DIR`、`TMPDIR` 及 Conda prefix/cache 等，具体目录在部署时创建。
4. 实验完成后及时清理确定不再需要的中间 checkpoint；保留最终产物、复现所需记录和仍有用途的结果。只清理自己的、已核实的路径。

第 3 条是根据存储规则推导的操作落实方式，不是声称原指南列出了这些环境变量。

## 使用 GPU 与持久运行

- 运行程序前先执行 `gpustat`，检查 GPU 占用和显存；严禁在显存已满的卡上强行启动程序。
- 根据当前可用资源选择设备并固定设备范围，不能把“机器有两张 A100”当作两张都可用。性能实验还应记录争用情况。
- 用户于 2026-10-04 更正：四台 3090 均已修复，`nvidia-smi` 可正常使用，也可继续使用 `gpustat`。原先因故障只能用 `gpustat` 的限制已撤销；启动前检查 GPU 占用的要求仍适用。A100 的工具可用性需实查。
- 训练与长时间实验必须运行在 `tmux` 或 `screen` 会话中，避免网络中断终止任务。
- 每次实际运行前核对数据盘路径并按指南检查 GPU 占用；历史状态不能代替当前检查。

## 用户提供的本地 SSH 配置

以下供后续配置/核对使用，本次保存资料不代表已写入 `~/.ssh/config`：

```sshconfig
Host lab157
    HostName 10.103.10.157
    User sunjh
    Port 22
    IdentityFile ~/.ssh/id_ed25519

Host lab158
    HostName 10.103.10.158
    User sunjh
    Port 22
    IdentityFile ~/.ssh/id_ed25519
    ProxyJump lab157

Host lab151
    HostName 10.103.11.151
    User sunjh
    IdentityFile ~/.ssh/id_ed25519

Host lab154
    HostName 10.103.11.154
    User sunjh
    IdentityFile ~/.ssh/id_ed25519

Host laba100
    HostName 192.168.2.241
    User sunjh
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 16080 127.0.0.1:6080
```

未显式设置 Port 的条目使用 SSH 默认端口 22。`laba100` 的转发对应本地端口 16080 → 远端回环地址 127.0.0.1:6080；未验证远端服务。

Quickstart 也给出 `lab-jump` → `10.103.10.157`、`lab158 ProxyJump lab-jump` 的写法。用户最后提供的配置以 `lab157` 为跳板别名，后续优先使用上面的配置，避免混淆别名。

## Example2Skill 部署时的落地提醒

- 服务器与 A100 规格已由用户提供；登录、VPN、软件环境与实时显存仍待验证。
- `/home/sunjh` 可放源码；Conda 环境、角色运行包、评分工作目录、生成输出与日志安排在 `/data/sunjh`。
- 当前 `tools/bench.py` 在 episode 下创建 `runs/`。执行用 episode 应位于数据盘，结果文件也写入数据盘，不能把含运行输出的 episode 放在 Home。
- 使用原 scorer CLI 时，显式将 `--runs-root`、`--state-dir` 和结果路径设到数据盘。
- 每次目标优化任务的 24h 上限是项目实验预算约定；`tmux/screen` 提供持久会话，但不会自动实施超时，需由任务运行器落实。
- 服务器账户信息不等于模型 API 配置；DeepSeek endpoint、凭证环境变量及实际模型仍需单独确认。

## 持久化方式

用户明确要求长期保留这些信息。Codex 全局 `~/.codex/AGENTS.md` 记录关键规则并指向 `~/.codex/lab-server-guide.md` 的完整副本；本文件是工作区可查看副本。

这是持久化的文件指导，不声称已向自动生成的记忆数据库写入条目。官方建议把强制团队规则保存在 AGENTS.md，而不是仅依赖自动回忆：[Memories](https://learn.chatgpt.com/docs/customization/memories)、[Customization](https://learn.chatgpt.com/docs/customization/overview)。
