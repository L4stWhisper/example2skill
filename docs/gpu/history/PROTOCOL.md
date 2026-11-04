> ????????????? AutoDL `region-9.autodl.pro:35546`?GPU 0 ? A100 PCIe 40GB??? [AutoDL ????](lab/AUTODL.md)??? laba100 ??????????

# Conv2D 单样本训练与 Histogram 一次性泛化协议

更新：2026-10-04。当前按用户最新指示启用 **直接优化任务 Skill S** 的实验室分支，详见 [lab/README.md](lab/README.md)。作者自主获取、比较和判断 **示例案例材料 + Conv2D 实验反馈 + 已有 GPU 算子优化 Skill（含历史版本）**，据此撰写修改通用 S，也可研究一般技术知识；M 冻结。设备为 `ssh laba100` 的物理 GPU 0。reference 与次优解均在新设备重测。自动循环不使用 Histogram。

下文保留先前“优化 M”分支的历史协议，不能用它覆盖上述新指示。AutoDL 首个独立候选已通过完整评分，记录见 `runs/ROUND0-FIRST-PASS.md`；其结果不是新实验室 GPU 的对照。

## 方法与反馈

`M_t + Conv2D artifact + task family → author → (X_t, S_t)`

`fresh executor(X_t, S_t, public contract, GPU) → candidate → evaluator → training feedback`

作者接收 S_t、执行产物、训练成绩及失败轨迹，修改 **Example2Skill 元 Skill M**，再从同一个 Conv2D 成果重新生成 X/S。不能只手工补 S 却声称 M 的自动生成能力提高。人工负责归因、方法调整及最终质量验收。模型权重固定，迭代对象是元 Skill 文本。

第一轮固定当前 M0，不做性能驱动修订；完成生成、独立重做、评估及反馈归档后停止。“未优化”指元方法尚未经过本轮反馈优化，不是要求执行者放弃优化 kernel。

## 固定角色

| 角色 | 工具与模型 | 可见材料 |
|---|---|---|
| 作者 | Z-code + GLM-5.3 | M、Conv2D 成果、公开定义；后续仅 Conv2D 反馈 |
| 新执行者 | DeepSeek Harness + DeepSeek-V4.1-Flash | 纯输入 X、S、当前题公开定义与 starter、公共评测工具 |
| 评估器 | 确定性程序 | 当前候选；隔离重测训练成果 |

作者和执行者不能共享历史、记忆、HOME、源码缓存或答案挂载。每轮从 starter 开始，执行者可在本轮预算内自行迭代 kernel。S 的语义审查应排除复制的源码、专属常量表和对答案逐步改写的指令；打包哈希不能代替该审查。公共 reference.py 是正确性 oracle，不是隐藏优化答案。

保存 harness 版本、请求模型、实际返回模型、会话 ID、工具记录、成本和挂载范围。请求字段不是实际模型运行的证据。之前 author-v0/v1 是 Codex 上下文的结构 pilot，不能充当本次指定模型结果。

## 封存测试

Histogram 是一次性近分布泛化测试，**不是开发验证集**。训练期间不运行它，不读取其优化答案或反馈。只用 Conv2D 选版和调整 M；冻结 M、S、运行器、模型、预算及评测策略后，再开启一次新的 Histogram episode。测试 episode 内按固定预算优化自己的 kernel 是正常任务执行；不得用其任何结果回头调整方法或重选版本。

计时可按预先固定的重复次数测量同一个最终候选，不等于重复启动 Agent 挑分。测试结果与轨迹不进入作者反馈包。基础设施失败如需重试须单独记录原因，不能覆盖首次记录。单个 held-out 任务只能提供一次迁移证据，不能支持广泛跨算子/跨设备的统计结论。

## 计算与验收

本次使用 AutoDL：root@region-9.autodl.pro:48137。已验证 A100 PCIe 40GB × 1，数据目录 `/root/autodl-tmp/example2skill` 位于 50GB 数据盘。无 Docker 且 unshare 被禁用，采用独立无特权 Unix 用户隔离；合成读取探针通过，正式模型执行仍待配置验收。实验室节点规则仍保留，不能将 sunjh 路径套到 AutoDL。

GPU 前检查 gpustat，选择空闲卡；长实验用 tmux/screen。运行包、状态、缓存及评分 runs 放数据盘。执行者墙钟上限 86400 秒，允许提前完成；作者首轮工程上限暂设 3600 秒，独立计费。首轮不会自动开始后续优化或 Histogram。

bench.py 严格检查原评分器 test、benchmark、leaderboard 三段全部成功及唯一有限正数排名延迟，保留原始回执。示例需在同 GPU 同环境重测，历史 A800 延迟不能直接作为 AutoDL 验收线。第一轮报告原始结果；尚无预注册重现门槛，不宣称达到示例或榜一。无 Skill 对照需要相同 X 与预算，未运行时不宣称 Skill 增益。

## 已知限制

本会话在隔离要求提出前已看过 Histogram 优化源码和报告；保留该污染声明。新作者/执行者只接收白名单包，可减少后续直接泄漏，但不能把整个方法开发过程描述为绝对盲测。联网可查一般技术文档，记录来源；意外遇到目标答案须标注。

代码与步骤见 [FIRST-ROUND.md](FIRST-ROUND.md)。Docker 入口须实机核验；若 AutoDL 不支持容器，先实施等效隔离，不能静默降级为 root 读取整个项目。
