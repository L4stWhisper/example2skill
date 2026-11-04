# v6：修复后的五阶段双卡正式实验

2026-10-20，用户授权更新执行模型并在 smoke 通过后启动。

- 作者：Z-code + `glm-5.3`。
- 执行者：DeepSeek Harness + `deepseek-v4.1-flash-1017`。
- 模型配置来源：`experiments/gpu/.env`；原始文件 SHA-256 为 `1ffb12a59eede0ea2e341a9fa7c318e3a0d6647863c19c848b4e76c5fd724e88`。
- 最新模型 smoke：作者与执行者均完成真实工具调用，执行者的短前台等待没有杀死后台命令。
- 服务器：`laba100`，GPU0/GPU1，均为 A100 SXM4 80GB，900 MHz。
- 五个 Skill 进化阶段；每阶段两个独立 UID/HOME/上下文的执行者，各使用一张卡，并行搜索一小时。
- 示例和训练任务仅 Conv2D；作者累计读取本批次全部历史反馈；不运行测试集或对比实验。
- Reference 测量和环境预检位于执行者一小时预算之前；一小时到期后仅选预算内完整评测通过的最佳快照。
- 不添加 120/300 秒命令强杀；冻结评分器使用物理 GPU UUID，核验实际设备。
- v5 等历史失败批次保留，不作为 v6 作者的训练反馈。
- 主要目标为 reference 归一化对数延迟面积与最终延迟对数的等权组合，越低越好；另保留原始/线性面积。

本地冻结包：`frozen-1017/bundle/`，旧的未启动冻结包 `frozen/bundle/` 保留。

服务器目录：`/data/sunjh/example2skill/cumulative-v6-20261020`。

tmux：`e2s-cumulative-v6`；30 秒只读监控：`e2s-active-monitor-v6`；15 分钟归档监控：`e2s-cumulative-monitor-v6`。监控只记录状态、成绩、GPU 进程归属、温度、时钟和热降频，不自动修改代码或中止执行者子命令。

读取进度：`python experiments/gpu/lab/check_runtime_progress.py --compact`。

环境验收：`../runtime-validation-20261020-r2/latest.json`；旧模型回执保存在该目录的 `before-model-1017.json` 中。运行包不包含模型密钥。

?????????????????????????????/??? smoke ???????????? 1/5 ???? Skill ???????? `start-progress.json`?
