# 第一轮运行说明

Current status (2026-10-04): the real Z-code / GLM-5.3 author completed S0;
coordinator verified output hashes and approved the independent X/S handoff.
The fresh DeepSeek Harness executor is now running Conv2D on AutoDL A100 PCIe
40 GB. Its native session read all three Skill files; Linux permission probes
confirmed it cannot read the author artifact, coordinator credentials or
exemplar measurement source. Histogram remains sealed. See
`runs/round0-status.json`, `runs/round0-author/gateway-diagnosis.md`, and
`runs/round0-executor/isolation-audit.json` for current evidence.

Earlier gateway diagnosis was incomplete: interrupted requests had produced
reasoning. OpenAI SSE tools passed, and the completed author used the repaired
runtime. Runtime interventions are archived separately from model-generated
`generation.json`; no meta-skill optimization or hand-written S0 was applied.

## 安装与配置

本地填写 [`experiments/gpu/.env`](.env)：作者的 key/base URL，以及执行者的 key；如走代理，修改对应 base URL 和模型 ID。协议不确定时 `E2S_AUTHOR_API_FORMAT` 可留空。该文件已忽略，不进入任务包；可提交的空模板为 `.env.example`。这是项目配置输入，ZCode 不会自动读取它；填写后再按服务商协议生成隔离 Harness 的原生配置并核验模型，不要仅把 `configuration_verified` 手动改为 true 就启动实验。

`model_config.py` 只解析文本、不执行 shell。`native_config.py` 在每次新建的私有 HOME 写入角色原生配置：GLM 网关已验证 Messages 协议，空协议字段采用 `anthropic`；DSH 对官方 Chat 根地址自动使用官方 Messages 根 `/anthropic`。自定义网关可通过 `E2S_EXECUTOR_MESSAGES_BASE_URL` 明确指定 Messages 根，不会自动拼接第三方地址。只向角色提供自己的凭据。

当前 GLM 服务位于内网，AutoDL 经本机维护的 SSH 反向转发 `127.0.0.1:18083` 访问；仅监听远端回环，不公开服务。作者运行期间本机网络和 SSH 转发必须保持在线。转发 PID 记录在 `runs/author-api-forward.pid`。实际命令需传 `--env-file`；已封装在 `autodl-round0.sh`，在 tmux 中传 `author` 或 `executor`。运行器和配置位于服务器 `coordinator/experiments/gpu/`，作者包位于 `episodes/round0-author`。

官方入口：[ZCode 安装](https://zcode.z.ai/en/docs/install)、[DeepSeek Harness 仓库](https://github.com/deepseek-ai/deepseek-harness)。DSH 使用 npm 包 `@deepseek-ai/dsh`，正式镜像应固定版本及 image digest。

[官方 headless 文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/README.md)确认 `dsh --profile headless --json` 从 stdin 接收任务，默认新会话。模型由配置选择，不能凭模型自述证明实际版本。用户提供配置后，在隔离环境核验 provider、模型及原生 session 日志，再置 `configuration_verified=true`。

`runtime.example.json` 缺镜像或模型核验时拒绝执行。作者镜像安装 Linux 版 ZCode runtime 并配置 GLM-5.3；执行者镜像安装固定版本 DSH、GPU 编译与评测依赖，配置 DeepSeek-V4.1-Flash。Windows 原生依赖不能直接当作 Linux runtime。镜像不能含示例、旧会话或测试答案；密钥只由外部环境注入，不写入镜像或项目。

AutoDL 实查没有 Docker，且用户命名空间被禁用；本机容器入口保留为其他宿主的选项。当前 AutoDL 改用 `run_unix_agent.py`：每次新建无特权 UID，清空继承环境、独立 HOME、角色目录 0700、禁止提权，超时杀死该 UID 下全部进程。合成探针已验证执行者读取作者目录被拒绝；正式每轮仍需检查目录、共享服务和配置是否暴露材料。此隔离基于独立 OS 身份，不声称是独立容器。

## 准备首轮作者包

```powershell
python -B -X utf8 experiments/gpu/baseline.py author --output experiments/gpu/runs/round0-author
python -B -X utf8 -m unittest discover -s tests -v
```

这是当前协议下的首轮快照，并非恢复最早的历史 M0；不复用 author-v1 的 S，不把 CPU fixture 当成模型输出。

登录后核验 GPU、数据挂载、依赖与 Docker GPU 支持。将运行器及所需角色包部署到数据盘，在 tmux 中运行：

```bash
python experiments/gpu/run_unix_agent.py --config runtime.json --episode /root/autodl-tmp/example2skill/episodes/round0-author --output /root/autodl-tmp/example2skill/agent-runs/author0
```

作者输出 `generated/gpu-kernel-opt/`、`executor-task.md`、`inferred-task.md`、`evidence.json`、`generation.json`。协调者审查 X/S 不夹带答案，填写下述模板中的 reviewer、reason、approved；哈希绑定实际审查的内容，不需要用户手写任务 Skill。

```bash
python experiments/gpu/baseline.py review-template --author ROUND0_AUTHOR --output ROUND0_AUTHOR/handoff-review.json
python experiments/gpu/baseline.py executor --author ROUND0_AUTHOR --output ROUND0_EXECUTOR
python experiments/gpu/run_unix_agent.py --config runtime.json --episode /root/autodl-tmp/example2skill/episodes/round0-executor --output /root/autodl-tmp/example2skill/agent-runs/executor0
```

Unix 入口要求角色包置于 `episodes/`，状态位于 `agent-runs/`，都在数据盘；不上传完整研究仓库或 Histogram。协调者运行器以 root 管理身份，实际 Agent 降到全新无特权 UID。原生会话状态持久保存在独立 state 目录。Docker 入口则仅挂角色包和全新状态，不挂仓库或 Docker socket。

## 评测与反馈

在评估环境运行公开评分器；候选退出后验证输入哈希。训练示例在执行者不可访问的空间同环境重测，不能放回 executor。

```bash
python ROUND0_EXECUTOR/tools/bench.py --episode ROUND0_EXECUTOR --submission ROUND0_EXECUTOR/submission.py --repeat 3 --output EVALUATION_JSON
python experiments/gpu/baseline.py feedback --author ROUND0_AUTHOR --executor ROUND0_EXECUTOR --evaluation EVALUATION_JSON --output TRAINING_FEEDBACK
```

反馈包包含冻结 M/S/X、候选与完整评分回执；作者侧可另读取执行者原生轨迹，勿将反馈挂给执行者。首轮到此停止，下一轮才用反馈修改 M 并重新生成 S。此入口没有 Histogram 执行命令，也拒绝其反馈。最终测试的冻结及一次性运行登记留到后续阶段实现。
