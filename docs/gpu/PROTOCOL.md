# 当前协议：直接训练 S，单次测试 Histogram

更新：2026-10-06。正式设备为 AutoDL A100 PCIe 40 GB，端口 35546；旧实验室/旧端口文档仅作为历史。

训练：冻结 Example2Skill 元 Skill M；作者自主分析 Conv2D 示例、Conv2D 反馈和已有 S，直接迭代通用 GPU Skill S。作者 Z-code + GLM-5.3；执行者 DeepSeek Harness + deepseek-flash。每轮执行者新会话、新 Unix UID，只读公开任务与冻结 S。训练已在第二轮达标。

测试：使用 `artifacts/gpu-kernel-opt/conv2d-trained-v1/` 的完整冻结 Skill，只创建一个 Histogram 执行 episode。单个 episode 内允许优化自己的 kernel，墙钟上限 86400 秒，可提前完成。退出后独立评估最终提交三次。固定预算和评分工具，不根据 Histogram 反馈更改 S、M、提示词或重启多个 Agent 挑分。基础设施故障单独记录，不覆盖首次尝试。

执行者只接收 Histogram manifest 中公开定义/reference/starter、评分工具、公共平台事实和 S。不接收 Conv2D 答案、训练代码、作者上下文、历史 Histogram 包或优化答案。联网可查一般资料，意外答案暴露须记录。测试反馈与训练作者隔离。

历史协议记录：早期协调上下文在隔离要求提出前看过 Histogram 优化源码和报告。保留此限制；白名单和新身份保证本次执行者不直接接收这些材料，不能声称整个方法开发完全盲测。本次整理未读取 Histogram 隐藏答案。

GPU 启动前检查 gpustat，固定 GPU 0 和 UUID，输出、日志、缓存放数据盘，长任务用 tmux。凭证不进入公开包或日志。冻结 Skill 通过 AI 审查；用户于 2026-10-06 明确指示启动当前冻结版 Histogram 测试。重启后更换的物理卡单独记录于测试 runtime-config.json，不覆盖训练设备记录。
