# 评分流程与 Histogram 环境故障

## 环境故障为何发生

运行器给执行 Agent 和独立评估器分配不同的 Unix UID、HOME 和编译缓存，这是为了隔离答案与上下文。执行 Agent 在自己的 HOME 中安装了 Ninja 1.13.2；退出后，新评估身份无法读取这项私人依赖。

最终提交用 `load_inline` 构建 CUDA 扩展，却用 `except Exception: return None` 吞掉构建错误，随后回退到 `torch.bincount`。评分器只检查输出正确性，不检查走的是哪条实现路径，所以完整评分可以通过，而速度从约 21.5 μs 退回 567.9 μs。

协调器没有把执行者安装的构建依赖移交给评估环境，也没有在原独立复评中验证扩展确实启用。这是基础设施验证缺口。源代码和 Skill 是否冻结，与软件依赖是否可复现，是两个都需要验证的条件。

为后续用户要求的次优解对照，公共运行环境补入 Ninja 1.13.2，评分前显式检查扩展已成功加载；原 Histogram 首次独立成绩不覆盖。导入时额外 GPU 预热的可比性问题仍单独保留，Ninja 问题解决不能自动消除它。

## 谁能看评分规则，两阶段评估意味着什么

Histogram 约 21.5 μs 的原始成绩来自 DeepSeek Harness 执行 Agent 调用公开 `tools/bench.py`；不是 Z-code 作者 Agent 的测量。Histogram episode 未启动作者 Agent，也不向训练作者传回测试反馈。

`experiments/gpu/manifests/test-histogram.json` 将 task、reference、评分器源码和 bench 工具标为 `audience: both`。执行者可读取全部公开评分规则，包括排名行、输入生成、正确性比较和计时循环。Unix 权限保护这些文件不被执行者改写，退出后另有哈希验证；这些保护不等于隐藏规则，也不能阻止所有运行时评分投机。

执行者在单个 episode 内评测并优化自己生成的 kernel，冻结 Skill 不变；退出后，协调器在新评估 UID / HOME / 编译缓存中重新测量冻结提交。前者提供开发反馈，后者验证可复现性和正式记录，不是启动第二个优化 Agent，也不依据独立复评结果重新挑选候选。

本次首次独立评估和修复后复评的评分 JSON 均记录 `secret_seed: null` / `synthetic_secret_seed: null`，使用相同公开用例和排名 shape。因此，这是独立环境复测，不是隐藏测试集。公开评分反馈本身属于当前允许的优化过程，但此设计不能排除对公开 shape、输入分布和计时机制过拟合。提交的导入阶段额外 GPU 预热也保留为计时可比性限制；成绩复现不代表该限制已消除。

当前“单次 Histogram 测试”指一个冻结 Skill 的新执行 episode，允许执行者内部迭代 kernel；不表示只生成一个候选或只调用一次评分器。未利用 Histogram 反馈修改 Skill，是任务层面的留出；不是执行者完全不接触测试任务反馈。后续实验如需更严格区分开发反馈与最终评分，应事先固定公开开发评测和由协调器保管的最终输入，并给所有对照相同预算与工具权限。当前结果不能追溯称为这种隐藏评测，也不因此重新启动本次 Agent 或修改冻结 Skill。

## 三段流水线

| 阶段 | 输入 | 做什么 | 是否作为最终分数 |
|---|---|---|---|
| `test` | task.yml 的全部 tests 行（Histogram 为 5 行） | 逐行生成输入，与 reference 比较，Histogram 要求整数结果完全相等 | 通过门槛 |
| `benchmark` | benchmarks 最后一行，即排名 shape | 预热、初次正确性检查，再对相同输入多次 CUDA event 计时，每次清 L2 | 通过门槛及诊断计时 |
| `leaderboard` | 同一排名 shape | 预热、初次检查；正式循环每次重新生成输入，seed 增加 13，清 L2、计时并重新检查正确性 | **使用该阶段 mean** |

Histogram 排名行是 `size=10485760, seed=8841, contention=10`。benchmark / leaderboard 都只测这一行，不是把六个 benchmarks 全部计入总分。任一阶段失败，整次完整评测不出有效分。

## 外层三次与内层计时

`bench.py --repeat 3` 是 **3 次完整流水线**：

```text
完整评测 1：test → benchmark → leaderboard → 分数 1
完整评测 2：test → benchmark → leaderboard → 分数 2
完整评测 3：test → benchmark → leaderboard → 分数 3
最终报告：三个 leaderboard mean 的中位数
```

按阶段数计，确实是 3 × 3 = **9 个阶段**；按最终成绩计，是 **3 个样本**，不是 9 个最终分数。每次 test 还包括 5 个公开用例，每次计时阶段有多次 kernel 调用、额外预热和正确性调用。

当前源码中，正式计时循环最多 100 次，至少收集 3 次后可根据误差或时间上限提前停止。以代码为准，不能直接相信源码中与实现不一致的旧注释。实际 stop 条件之一是标准误差/均值 < 0.001（0.1%），另有累计计时时间与 120 秒墙钟限制。

本次 Histogram 原独立复评的三组 benchmark 计时次数分别为 **8 / 100 / 100**；leaderboard 计时次数都是 **100**。这些次数不包含额外预热/初次检查。

三次外层重复是本实验为降低启动与时钟噪声设置的测量策略，不是 GPU MODE 强制要求，也不是三次 AI 优化。独立评估器是确定性程序；所谓“独立”指新身份、独立环境、冻结代码重新测量，不是 AI 审查三遍。单次测试 episode 仍然只启动了一个执行 Agent。

实现来源：`skills/example2skill/scripts/bench.py`；原始快照 `data/raw/gpumode-export-20261002/gpumode-export-20261002/scorer/gpumode_scorer/eval_runner.py` 和 `ref/eval.py`。
