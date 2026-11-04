# 当前协议更正（2026-10-04）

以下记录保留历史原貌。Histogram 只做冻结后一次测试，不做开发选版；既有 transfer 包未执行且不作为第一轮入口。正式作者使用 Z-code + GLM-5.3，执行者使用 DeepSeek Harness + DeepSeek-V4.1-Flash。当前代码见 FIRST-ROUND.md。

# 开发记录

日期：2026-10-03。元 Skill 与工具由当前助手开发；最终人工质量验收尚未进行。所有 GPU 性能字段保持未测。

## M0 → S0：一次自动作者试用

材料：`runs/author-v0/`，只允许读取包内材料，新上下文，不提供 Histogram 解、历史成绩或作者报告。模型继承当前会话，不是 DeepSeek。没有进行模型 API 调用。

AI 自动生成：`runs/author-v0/generated/gpu-kernel-opt/`，8 条证据卡、恢复的任务输入、版本哈希与结构检查记录。支持从成品转向有条件决策规则的完整文档流程；不能证明任何 GPU 加速或迁移性能。

观察到的任务契约问题：公开描述说两个输入，实际调用链是三个；starter 写输出 buffer，而 exemplar 返回新分配输出，checker 主要验证返回值。S0 和恢复输入将“保守保留 starter 写法”提升成了一条较强的默认限制，缺乏它是任务要求的证据。

## M1：修订恢复输入的规则

只在元 Skill 及其输入契约中增加来源冲突的处理：区分明确要求、观察到的实现选择和未知条件；不能凭未知的 private 规则新增限制。保留 S0 不手改，让新的 author-v1 包重新生成 S1。

预测：恢复输入应报告 alias 约束的证据边界，不凭 starter 单方面增加要求；任务 Skill 应按实际契约选择合法输出行为。这是结构性反馈修订，不是根据性能选版。独立生成有模型随机性，不能仅靠两份文档差异声称因果增益。

另一个独立修复属于基础设施：初版裁剪 scorer 包漏掉 `__init__.py` 引用的 `config.py`。更新两份清单并加入实际打包后导入的集成测试；未改用户原评分器。`author-v0` 与不带 `-v1` 的 baseline 包保留为历史，**不要用于 GPU 评测**。后续包应从当前清单新建。

## 已执行验证

- 单样本角色隔离、排除答案无需读取、路径限制、拒绝覆盖、输入哈希改变检测。
- 完整 scorer 导入依赖与 Conv2D task.yml 读取。
- 计分接受逻辑：完整三段通过、一个 ranked 行、ns→µs；拒绝部分流水线、失败/超时、NaN/Inf/非正数及多行成绩。
- 14 项 CPU 测试通过；元 Skill 与 S0 格式校验通过。
- Windows 环境 smoke check 正确返回失败，并保存 `runs/replay-baseline/checks/windows-environment.json`；失败原因是官方 driver 的 POSIX `pass_fds` 要求，没有被记成 GPU 成绩。

这些检查没有执行 CUDA kernel，也没有证明与当前线上平台完全一致。benchmark wrapper 不管理完整 Agent 的 24h 生命周期，正式运行依赖外部 Agent harness 与 GPU Linux 环境。

## M1 → S1：重新自动生成后的结构观察

第二个新上下文 Agent 只读 `runs/author-v1/`，重新写出 `generated/gpu-kernel-opt/`，没有由主作者直接编辑 S0 来冒充生成。恢复输入明确区分了 starter 的写 buffer 行为、checker 实际检查的性质与未知的 private 约束，未把 starter 做法升级成硬要求。任务 Skill 保留跨算子/设备的条件式成本比较，并把通用技术先验标明为先验。

S1 与 M1 格式校验通过；这是预期结构变化的观察，不是速度提升或严格因果证明。正式 GPU 重做、对照、反事实与迁移仍全部未运行。

可实跑的最新包：

| 角色 | 无任务 Skill | 使用自动生成 S1 |
|---|---|---|
| Conv2D 重做 | `runs/replay-baseline-v1/` | `runs/replay-skill-v1/` |
| Histogram 开发迁移 | `runs/transfer-baseline-v1/` | `runs/transfer-skill-v1/` |

包中包含 `TASK.md` 与 `episode.json`。实际运行时单独挂载相应包，指定模型与 GPU 环境并从 TASK.md 开始；不要把 author 包挂给 executor。
