> ????????????? AutoDL `region-9.autodl.pro:35546`?GPU 0 ? A100 PCIe 40GB??? [AutoDL ????](AUTODL.md)??? laba100 ??????????

# 实验室 GPU 0：直接优化任务 Skill

这是用户于 2026-10-04 指定的新实验分支：Example2Skill 用于从成果提炼方法，后续作者直接优化任务 Skill S，不再通过修改元 Skill M 间接更新 S。旧 AutoDL 结果保留为历史，不与本机结果混作对照。

作者可以自主获取、比较和判断三类信息：**示例案例材料 + Conv2D 实验反馈 + 已有 GPU 算子优化 Skill**。案例包括成果代码、公开任务/reference、平台事实和已有案例分析；实验反馈包括成绩、失败、执行代码与工具轨迹；Skill 信息包括当前版本和历史版本。作者据此撰写、修改通用 Skill，也可研究一般技术知识。限制的是不能用 Histogram 等封存任务的答案或反馈选版，并非只能阅读 Conv2D 反馈。

- SSH：`laba100`，用户 `sunjh`。
- 设备：物理 GPU 0，A100-SXM4-80GB，UUID 固定在 `config.json`；不使用 GPU 1。
- 数据、环境、容器、日志均位于数据盘；本轮根目录 `/data/sunjh/example2skill/lab-direct-v1`，Docker 全局存储经检查为 `/data/docker`。
- 作者 / 独立 Skill 审查器：Z-code + GLM-5.3。执行器：DeepSeek Harness + `deepseek-flash`。实际模型版本仍以原生运行证据为准。
- Conv2D reference 通过薄适配器调用原 `ref_kernel`；次优解保持原文件。两者各执行一组 3 次完整评分，保留原始结果与环境。
- 最多 3 轮，每轮作者最多 1h、审查器 30min、全新执行器最多 24h。每轮重新从 starter 开始，执行器退出后独立评测最终代码 3 次。
- 每版 S 的哈希和独立 AI 审查意见留档；审查拒绝进入下一轮作者反馈。候选正确性失败也作为训练反馈；基础设施或清理失败则停止并标记 blocked，等待协调器检查。
- 成绩达到同卡次优解对照中位数时停止，否则到轮数上限停止。接近噪声范围的成绩不称为显著超过。单任务训练达标不等于跨算子泛化已验证。
- Histogram 不打包、不运行、不进入反馈。

作者容器可见成果、上版 S 与训练反馈；执行器只挂载本轮公开任务与已审查 S。每个角色独立容器和 HOME，执行器输入只读挂载，不挂载宿主 HOME、Docker socket 或其他角色目录。GPU 仅传入指定 UUID。所有 GPU 容器启动前检查 gpustat；不强占已有任务的卡。

GLM 网关暂经本机 SSH 反向转发到实验室 `127.0.0.1:18083`，本机与 VPN 需要保持在线。密钥只在 `private/models.env` 和对应角色私有配置中，不进入镜像或反馈。

启动入口：在 tmux 中运行 `setup/start.sh`。它等待构建完成、补齐最终镜像层，然后执行 `bundle/loop.py`。控制器含进程锁，已完成阶段复用回执；中断/失败阶段不会偷偷重跑或覆盖证据。检查 `status.json`、`best.json`、`controls.json` 和 `rounds/round-*/round-result.json`。

本地 `prepare_bundle.py` 生成 Conv2D 白名单包。`tests/test_lab_loop.py` 验证候选绑定与失败处理；这类离线测试不计为真实模型或 GPU 实验成绩。
