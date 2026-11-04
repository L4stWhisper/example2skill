# Example2Skill 跨领域通用性审查

日期：2026-10-25。对象：experiments/gpu/method_candidates/algorithm-first-v1/example2skill。本次只审查与复现，不修改候选 Skill，不调用外部模型，不运行 GPU 实验。

## 结论

“元 Skill 通用、生成的任务 Skill 专业”是正确目标。当前候选已有可复用的核心：区分任务要求与实现选择、根据成果提出机制假设、独立重做、用条件与反例限制归纳、按反馈修订并删除失效规则。

但其包装脚本仍固定 GPU 任务，评价与迭代参考仍混入具体 Conv2D 实验约定。描述通用不等于入口、产物契约和反馈流程实际通用。优先修复流程硬编码，再改善领域无关的评价与归纳，不是简单删掉 GPU 词汇，也不是把生成的 S 写得更空泛。

## 已确认的问题

### P0-1 打包脚本会把非 GPU 输入改成 GPU 任务

位置：[prepare_episode.py:133](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/scripts/prepare_episode.py#L133)、同文件135与146行。

作者 TASK 固定引用 artifact/submission.py，要求生成 GPU 优化 Skill、输出 generated/gpu-kernel-opt/SKILL.md，并要求 GPU replay。执行者 TASK 固定要求使用 assigned GPU 和交付 submission.py。

本次可复现：给脚本传 task_family=Evidence-grounded report writing，优秀示例为 artifact/paper.md。脚本复制文件成功，却仍生成上述 GPU 指令。作者收到的指定示例路径实际上不存在。非 GPU 作者/执行者尚未启动就已经被错误引导。

证据：[复现结果](reproduction.json)、[写作作者包的 TASK](writing-author-package/TASK.md)、[写作执行者包的 TASK](writing-executor-package/TASK.md)。这是包装反例，不是完成了跨领域 Skill 生成实验。

建议：从清单提供任务类型、成果清单、公开输入、目标 Skill 名称与交付格式；默认任务提示只陈述角色、实际材料和目标。GPU 特有指令仅由选中的适配器提供。没有 starter、schema 或程序评估器的任务应能正常进入流程。工具中的86400秒上限也应移到具体运行协议，不作为通用方法限制。

### P0-2 缺少真正领域无关的评价契约

位置：[anytime.md:7](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/anytime.md#L7)、[iteration.md:19](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/iteration.md#L19)。

anytime.md 主体采用正延迟、Lref、合法最佳快照和对数面积。它注明协议优先，但仍容易让新任务沿用错误默认值。写作可能没有可运行 reference，也可能是多维 rubric、序数评分或人类判断；分数可能为零或负，不能直接取对数。确定性程序适合检查可计算性质，却不能覆盖所有开放任务的质量。

建议：生成任务 Skill 前先定义质量契约：硬约束、主要质量维度、比较方向、反馈来源、可接受差距和不确定性。具备正确性判定的任务使用程序检查；开放成果使用独立、固定标准的 rubric、人类或模型评审，说明偏差与重复性。多个目标不自动压成单一分数。只有明确满足条件且协议要求时才使用 AUC/J；否则报告对应任务的质量和成本，不伪造统一指标。

### P1-3 通用正文夹带了当前 GPU 研究协议

位置：[SKILL.md:71](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/SKILL.md#L71)、[iteration.md:40](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/iteration.md#L40)、同文件48、50与64行。

Conv2D、Histogram、另外七题、shape/seed、GPU时钟和算术成本属于本项目的领域或实验条件，不属于任意成果到 Skill 的必要步骤。主入口已有按需 GPU 引用，但另一些 GPU 内容仍强制进入正文与通用迭代材料。

建议：主入口保留“已知契约→观察与假设→条件化规则→独立执行→失败归因→修订”的方法；GPU 实例化保留为按需参考，具体训练/测试任务名和阶段安排放入外部实验配置。对写作使用事实/论证/证据反馈，对设计使用层级/一致性/可用性反馈，而非全部翻译成算术和性能。

### P1-4 需要补充“没有唯一参考答案”的成果分析

位置：[SKILL.md:21](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/SKILL.md#L21)、[contracts.md:10](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/contracts.md#L10)。

已有“反推输入不唯一”的说明是优点，但缺少如何选择可迁移质量特征、如何避免复刻偶然内容的操作指导。文章的结论、作者身份、配色或段落长度不自动是能力；代码的某个函数也不能唯一证明作者当时的推理路径。

建议：把观察分为用户硬要求、可评价的质量特征、可能起作用的领域机制和偶然细节；把机制记为待验证假设。明确复现的是哪些质量特征，而不是逐字或逐像素相似。在材料不足时区分未知任务输入与不可复制的外部资源，不为接近优秀成果而编造事实、数据或实验。

### P1-5 尚未正面规定“任务 Skill 应专业到什么程度”

位置：[SKILL.md:29](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/SKILL.md#L29)、同文件39与43行。

禁止直接复制答案、强调可迁移性是必要的，但容易被理解成所有具体算法或领域细节都应该删掉。这样可能生成“先分析、再执行、再检查”的空泛 Skill，无法指导专业工作。

建议：输出范围由用户的 task_family 决定。M 不绑定领域；S 应明确目标问题族、专业决策、工具与适用边界。允许有机制依据的算法、检查表、结构模板和简短示例；禁止把目标答案、专属常量表和逐步复刻处方当泛化。专业性应体现在会改变决策的具体知识，而不是历史故事或目标题名。GPU S 不必会写文章；写作 S 也不必会优化 GPU。

### P1-6 科研记录与 Skill 生成方法混在一起

位置：[contracts.md:16](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/contracts.md#L16)、[SKILL.md:49](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/SKILL.md#L49)。

固定的多个 JSON/Markdown 产物、哈希、重复次数、选版、对照与恢复是科研复现要求，其中有些对本项目必要，但不应让所有领域的普通 Skill 生成都承担同样的文件开销。另一方面，本研究的作者/执行者隔离仍然必要，不能为了简化删掉。

建议：将研究记录格式放在实验 profile 中；通用方法要求信息可追溯，但不强迫所有场景相同文件名。产出给执行者的 S 应精简，只保留指导实际专业任务的内容；证据推导、版本比较、指标定义留给作者与研究运行器。保留隔离、诚实报告和无答案执行等核心研究边界。

### P1-7 反馈适配还不够通用，也缺少故障与能力的严格区分

位置：[iteration.md:27](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/iteration.md#L27)、[anytime.md:42](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/anytime.md#L42)。

目前较多问题被解释成瓶颈、精度、算法族或评分交接。不同领域会出现事实缺口、资料不足、结构失衡、论证跳跃或工具访问失败。类似本批 S3 的经验还表明：基础设施中断与执行者耗尽预算不能仅因发生在重跑中就归为同一类。

建议：反馈至少区分成果质量、可观察的执行决策、资源成本、基础设施故障与证据不足。依据工具记录、产出和任务评审定位缺口，不要求读取模型隐藏推理，也不把缺少日志补写成故事。环境异常先核查，不直接写成“所有任务应采取某策略”；修改规则要有可验证行为预测。

### P2-8 文件结构“看起来通用”仍需可执行验证

位置：[bench.py:93](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/scripts/bench.py#L93)、[contracts.md:38](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/references/contracts.md#L38)。

bench.py 明确仅支持 GPU MODE，这作为适配器没有问题，问题是它与通用入口共用 scripts 且缺少其他任务的实际入口示范。不能只改描述后宣称工具通用。

建议：保留 GPU 评分器为明确可选的领域工具；通用打包器只传递给定的评价契约和资源。不要为了目录完整而预制很多未验证的领域适配器。先用 GPU 和一个非 GPU 成果完成作者生成、隔离执行与评价的真实流程，验证后再声称跨领域可用。

## 推荐的三个层次

| 层次 | 应负责的内容 | 不应负责的内容 |
|---|---|---|
| 通用元 Skill M | 如何从成果推断需求、识别质量特征、提出机制假设、生成有条件的专业规则，并依据独立反馈修订 | 固定 Conv2D、某种模型、某个预算、某套评分公式 |
| 任务 Skill S | 某个用户指定任务族的专业方法、决策条件、验证手段和失败回退 | 元方法论文叙述、作者推导、示例答案全文、训练运行故事 |
| 实验运行配置与工具 | 输入清单、模型、预算、联网、隔离、评价器、选版、恢复与日志 | 替作者规定每次任务都必须采用某个算法或固定写作套路 |

通用 M 的精简流程可以是：明确任务族和允许输入 → 定义质量契约 → 分析成果中的可观察机制与适用条件 → 编写独立可用的专业 S → 由无答案的新执行者重做 → 对照行为与成果修订规则并删除无效规则。

## 专业化应该体现在哪里

| 目标任务族 | 生成的 S 应包含的专业内容举例 | 不应从单个示例照搬 |
|---|---|---|
| GPU 算子优化 | 算法成本、布局、精度与数值验证的选择条件 | 某道题的固定参数和整份答案 |
| 证据型长文写作 | 受众、论证结构、事实和来源核查、证据与结论的对应、修改标准 | 示例文章的独有事实、结论和句子 |
| 演示文稿制作 | 信息层级、叙事顺序、图文分工、版面与可读性检查 | 原稿的文字和逐页布局作为通用定律 |

以上是设计说明，不是已验证的多领域任务 Skill。写作输入应包含真正可用的主题、受众、资料和事实来源；不能把参考成稿内容偷偷作为执行者的输入，也不能在资料缺失时要求其编造原文成果。

## 建议的改动顺序

1. 先修通用打包器的 GPU 硬编码与成果路径/输出格式，使非代码任务可以实际进入流程。
2. 引入质量契约与“有无程序 oracle”的分支；将 GPU 延迟/J 留在按需适配中。
3. 精简通用 M，移走具体实验协议；明确输出 S 的专业范围与证据边界。
4. 做一个非 GPU 端到端验证；仅凭 YAML 校验或本次反例不能证明通用性。

本次未改候选 Skill、未启动模型或 GPU 实验。复现样例均为合成短文本，未使用未来测试集。
