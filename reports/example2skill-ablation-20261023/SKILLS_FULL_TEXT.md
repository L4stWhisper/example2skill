# 元 Skill 和十个任务 Skill 的 Markdown 全文

本文件方便集中审阅；原始文件及其 supporting resources 仍按目录保留。字符数不是 token 数。

## M

### 00_meta_skill/references/anytime.md

[原文件](00_meta_skill/references/anytime.md)

````markdown
# 从单成果学习限时优化策略

当用户关心在固定时间预算内逐步得到的性能，而不只最终解时，按预注册的面积指标诊断训练执行。GPU 延迟越小越好；其他领域应由任务契约定义方向和合法的初始值。

## 定义而非事后选指标

固定执行预算 T。执行秒数 L 是 kernel 的评分延迟，不是 Agent 搜索用时 t。以同卡正确 reference 的实测延迟 L_ref 作为 t=0 的共同初始值。这是运行器提供的基线，不算执行者发现的成绩。每个候选必须完成全部正确性与评分阶段，且反馈在预算截止前产生，才可更新历史最优值：

`b(t) = min(L_ref, 所有在 t 之前完成且合法的候选延迟)`。

使用右连续阶梯曲线；编译开始或评测开始的时间不能替代反馈完成时间。失败、不完整评测、超时、截止后才返回的分数不改善曲线。原始 `AUC = integral_0^T b(t) dt`，单位为秒²；时间平均延迟为 AUC/T，单位为秒；跨任务参考归一化 `nAUC = AUC/(T*L_ref)`，无量纲，越小越好。没有改进的执行 nAUC=1；执行者提前完成时最后值延续到 T，不通过提前退出缩小积分窗口。比较的是这条历史最优曲线，不能把每个有噪声的尝试直接连线积分。

参数、计分行、计时重复次数、模型、资源、合法性条件与 T 在运行前冻结。当前 GPU 实例 T=3600 秒，完整评测重复一次；不要针对后来的测试表现调整它们。允许普通 JIT 与评分器预热，禁止额外 dummy GPU 循环改善设备时钟。

## 作者如何使用训练曲线

若实验协议更换目标函数，按冻结协议优化，不能沿用旧 Skill 对线性 AUC 权重的经验判断。对搜索耗时 t 使用 log(1+t/τ) 会增大早期权重；对算子延迟 L/reference 取对数才会压缩慢 reference 与已加速候选之间的数量级差异。二者不能混称“时间取对数”。显式末端权重、后期加权和对数延迟都是不同目标，需训练前确定；事后重算只能作敏感性分析，不能改写旧成绩。用于展示的前向区间回填曲线不能冒充在线可获得的历史最优轨迹。

当前一小时 GPU 协议要求持续搜索到固定截止时间，而不是允许提前结束的最长运行时间。作者应让生成的 S 指导执行者重复进行瓶颈判断、可证伪假设、候选实现、正确性测试与性能测量；已有加速或自认为无优化空间不能成为停止条件。尝试失败后，应依据成本模型选择尚未验证的算法、精度、布局或调度方案。保留已完整通过的最好代码，仅预留实际需要的最终验证和恢复时间，禁止空等、无意义 GPU 工作或对相同代码重复提交以挑选测量噪声。

运行器必须落实该要求：一次提前交付只是检查点，在原身份、原工作区、原 Skill 和原会话中续接，始终使用同一个单调时钟截止时间，不给每次续接重新分配一小时。会话丢失或运行错误应记录为异常，不能换成新上下文冒充连续搜索。到期终止执行进程及其子进程，采用预算内已完整评测通过的最好快照；reference 实测和环境预检在该窗口开始前完成。旧实验的提前结束记录仍按完整窗口积分并保留，不能声称旧实验持续优化了一小时。

只接收同一个训练任务的原始回执、有效发现时间、候选代码、失败诊断与此前 S。图区分所有尝试和确立新纪录的候选，作者应定位面积较大的时间段：早期没有正确基线、迟迟未探索一个算法族、编译或测量占用过多时间、误差诊断反复失败，还是末段没有性能空间。

将具体轨迹转成条件化决策规则，避免固定答案和时间表。例如“在成本模型存在不确定参数时，先实测最低成本原型”比“第 5 分钟必须使用 FFT”更可迁移。每轮写出观察→机制假设→Skill 修改→预期行为→反证条件。面积下降与最终延迟改善分别报告；不能只根据一个标量补写原因。

当前协议让作者使用冻结 M 迭代 S。每轮输出完整 Skill 目录，`changes.json`、证据卡、恢复输入和元 Skill 使用说明留在作者目录；运行器另保存逐文件 diff。每轮执行者从干净 starter 与新上下文开始，不能继承前一轮代码或答案缓存。

多阶段研究应将三个数量独立记录：进化阶段数、每个固定 S 的独立执行次数、从示例重新开始的独立作者进化链数。增加阶段数不等于测量了方差，重复计时同一 kernel 也不等于重复 Agent 搜索。作者可按协议自主读取此前全部训练阶段的 Skill、各次执行结果、代码与失败证据，保留负面证据；只能使用同一实验分支及作者链内的训练历史，不能混入对照分支或测试集反馈。对有较大运行间差异的改动，先报告分布和不确定性，再提出规则原因；不得把一次变好或变差归结为已证实的机制。

评分器命令中的 --repeat 1 表示每个候选的一套完整评分流程，与同一个 S 启动五次独立 Agent 搜索不是同一参数。保持候选评分口径一致，另行安排每次独立搜索；不能把五次计时或五次同代码提交当成五个独立执行者。

## 冻结与报告

固定轮数后采用最后一轮 S，不从测试反馈挑选最佳训练版。测试每题新会话、同 T，反馈只存评估区，不进入作者。逐题报告 baseline、AUC、nAUC、最终有效延迟、首次改进时间和原始尝试点；不同任务原始 AUC 不可直接平均来解释方法能力。

记录 M 全文和哈希、每轮 S 全文和哈希、全部变化及反馈依据、最终 S 完整目录。没有实际运行就只能提供空的图表格式和未运行状态，不能用旧的 24h 结果推造 1h 曲线。

````

### 00_meta_skill/references/contracts.md

[原文件](00_meta_skill/references/contracts.md)

````markdown
# 输入、产物与证据契约

## 最小输入

`artifact`：一个最终成果；`task_family`：希望任务 Skill 解决的任务类型。可选输入包括官方任务定义、starter、工具契约、成果质量记录、运行环境、预算和解释报告。

区分两种实验条件，不能合并汇报：

- **artifact-only**：成果 + 公开任务契约 + 同等工具。通过观察成品反推决策。
- **artifact+notes**：另有作者解释或历史测量。测量和失败信息属于额外监督，不声称仅从一个成品获得。

任务输入恢复不要求找到唯一原始 prompt。恢复足以表达真实需求的输入集合，并验证它没有泄露解法。对于已给出的 schema、测试列表和正确性 oracle，直接复用；缺少 oracle 时设计独立质量判据并标注主观成分。不得为了使重建通过而改变原任务语义。

用冲突表区分 `explicit_requirement`（真实要求）、`observed_implementation_choice`（starter/成果做法）和 `unknown`。不把“保守起见照抄 starter 的行为”写成所有候选必须满足的新增要求。例如 output 参数存在、starter 写入它、checker 只校验返回值，是三个不同事实；实际 alias 约束需独立证据。

## 作者必须产出的研究记录

保存在任务 Skill 外：

1. `inferred-task.md`：输入、未知量、支持/反对各解释的证据，以及与原要求的关系。
   另写 `executor-task.md`：只包含可交给执行者的纯任务输入 X；分析报告、答案对照与证据卡不随之传递。
2. `evidence.json`：证据卡列表，至少含 `id, source, status, observation, mechanism, rule, guard, falsifier, probe`。
3. `generation.json`：元 Skill/输入/输出哈希，作者模型（未知则写 unknown）、允许信息、生成时间、人工介入、执行状态。
4. 实跑后保存 `iterations.jsonl`：父版本、诊断、单次修改、预计行为变化、实际行为、正确性/质量/成本、接受或拒绝原因。

核心任务 Skill 不复制这些研究记录。可提供少量不带答案的独立执行工具；记录哪个工具是公共基础设施，哪个由技能生成，以便对照公平。

## 比较与复现

设 executor 为 E，A'=E(X,S;environment,budget)。验收优先级：语义正确 → 用户合法性约束 → 与 A* 的任务质量差距 → 可迁移性探针 → 成本与复杂度。

“相同成果”由领域定义：代码任务比较功能和性能，写作比较结构、论证和证据质量而不是抄写句子。不要用字符串相似度替代任务完成度，也不要放宽语义来追求性能。

每次独立执行记录模型提供方、请求与返回的 model ID、agent/harness 版本、采样参数、上下文、工具、网络策略、完整起止时间、token/API 费用与 GPU 时间。无法取得的字段写 null 并说明原因。不得把当前助手产生的文件标成某个未调用模型的结果。

预算由用户设定；GPU 默认目标执行上限 86400 秒，允许更早结束。**这不是元 Skill 生成或全部科研迭代的总预算。** 正式运行必须另行固定总研究预算，给所有比较组同样的任务执行额度。

## JSON 清单与打包

`prepare_episode.py` 从 `--source-root` 读取用户确认的材料，不递归复制整个研究仓库。清单格式为：

```json
{
  "schema_version": 1,
  "task_id": "conv2d_v2",
  "task_family": "GPU operator optimization across tasks and devices",
  "executor_budget_seconds": 86400,
  "adapter": "gpumode",
  "evaluator": {"problem": "conv2d_v2", "ref_root": "ref", "scorer_root": "scorer"},
  "files": [
    {"source": "path/to/example.py", "dest": "artifact/submission.py", "audience": "author"},
    {"source": "path/to/task.py", "dest": "ref/conv2d_py/task.py", "audience": "both"}
  ]
}
```

`author` 只给生成者，`executor` 只给执行者，`both` 是共享任务输入。角色标签由研究人员审核，脚本只能执行标签，不能自动判断答案是否藏在文字里。作者记录与优化答案不能标为 `both`。

清单的 source 必须在 source-root 内，dest 是包内相对路径；拒绝符号链接、目录、重复路径和未知字段角色。首次生成后保存哈希，变更应创建新包，禁止就地覆盖。

打包后新目录的 `episode.json` 只记录被选中角色的文件哈希，不把另一角色的路径或成绩写入。executor 的 `TASK.md` 是用户任务简述，不包含从参考成果提取的算法。`--skill` 可加入已经冻结的任务 Skill；不加时用于无任务 Skill 对照。作者使用 `--meta-skill` 加入 Example2Skill。

训练重做使用 `--task-input path/to/executor-task.md`，只复制该纯输入为 `task-input.md` 并记录哈希；禁止拿含推导的 `inferred-task.md` 充当纯输入。同一轮 baseline 与 skilled executor 应使用同一个 X，才能区分输入改善和 Skill 改善。脚本不会自动判定自然语言是否夹带答案，调用前必须检查内容；文件哈希也不证明会话/主机隔离。未提供此选项时仍使用公开任务的默认简述，metadata 会明确记录为 `public_contract_default`，不能称已检验作者反推输入。

````

### 00_meta_skill/references/gpu-instantiation.md

[原文件](00_meta_skill/references/gpu-instantiation.md)

````markdown
# GPU 算子优化适配

目标 Skill 面向算子与设备类别，不能写成某个 Conv2D 的复刻脚本。平台规则、官方 evaluator 和 starter 是用户已给的公共条件，所有对照组共享。只解决优化决策，不重新调查平台。

## 从 Artifact 中提炼什么

检查入口、输入输出契约、数据布局、计算分解、中间存储、精度、调用期工作与初始化期工作的边界。对每个显著选择问：减少了哪项真实成本？引入了什么代价？在什么规模/设备/容差下可能反转？

可以提炼“同时核算算术、数据搬运和临时存储的算法选择”，不可以从单个使用某算法的示例推导“所有算子都采用它”。示例中的尺寸、GPU、线程数或变换大小是待检验的实例参数，不自动成为经验常数。

任务 Skill 应引导 executor 在新设备上测量实际瓶颈并选择有根据的候选。roofline、算法复杂度和硬件文档可作为 external_prior；他们不是示例自身证明的性能上限。没有相应支持时不能强制使用某语言、库或芯片特性。

## 质量与正确性

保持官方 schema、dtype、数值容差、输出写入/别名约定。正确性由不可修改的 oracle 检验。随机种子、接近零的数值、输入边界和多次调用应按任务定义验证。

禁止把改参考实现、改判官可见全局状态、缓存输入对应结果或把工作移出计时窗口当优化。允许合法的预编译和工作缓冲复用，但每次计时调用仍须完成该输入的计算。检查实际执行路径，不能因编译失败悄悄 fallback 后继续声称测到了优化 kernel。

## 复用 GPU MODE 快照

本项目快照的默认 leaderboard 链路是 test（完整 tests）→ benchmark（ranked 行）→ leaderboard（ranked 行），前段失败即停。只有最终 leaderboard 段完整通过才提取 `benchmark.0.mean`（ns），换为 µs 除以 1000。默认 ranked 行来自 `benchmarks` 最后一行；`--all` 或手写 spec 不是同一计分条件。

复用官方缓存处理、CUDA event 和每轮重抽/重查逻辑。不要用自己手写的小计时循环替代最终计分。快速 A/B 可以筛选候选，最终入选必须回到官方口径。

静态约束使用提供的快照：UTF-8、非空、文件大小限制、提交件中不包含大小写不敏感的 `stream` 子串等。公共适配器给各组同样信息。该规则针对快照，不代表已验证在线平台今天的规则。

## 比较、预算与目标

同一 GPU、软件栈、计分 spec、隔离条件下重测 exemplar、starter 和候选；记录 GPU 型号/UUID、驱动、torch/CUDA/Triton、时钟与争用状态。A800 历史延迟不能直接作为 A100、消费卡或其它 GPU 的阈值。

候选排名使用固定的重复与选版协议，交错顺序以减少温度/争用偏差。保留完整样本，报告中位/范围和正确率；不能只选择最低一次。除 µs、baseline speedup 外，还记录首个正确解时间、达到目标时间、最终最佳合法解、API/token/GPU 成本。

预算以当前实验协议为准：早期设置的 24h 为上限；当前 AUC 实验每个执行者必须持续使用 3600 秒搜索窗口，不能沿用 24h，也不能因自认为没有优化空间主动结束。从 Agent 开始任务计 wall time，记录模型等待与编译开销，不重启预算掩盖耗时。反复提出有依据的优化假设、编写候选并测试，根据反馈选择下一步；保留当前最好验证版本。根据首次编译和验证耗时仅预留必要的最后一次完整验证、交付与恢复时间。运行器续接提前交付的同一会话直到截止，到期选取预算内通过完整评测的最佳快照。reference 基线和环境预检不占此窗口。完整机制见 [anytime.md](anytime.md)。

24h 是上限，不是保证榜一的承诺。材料中的示例若是次优解，先证明相对它的复现/改进，再另报与固定榜单的差距。线上名次需要真实回执与匹配 GPU；不能将离线 rank 或本地更快等同榜一。

## 工具

在准备好的 GPU Linux 包内运行：

```bash
python tools/bench.py --episode . --submission ref/conv2d_py/submission.py --repeat 3 --output baseline.json
python tools/bench.py --episode . --submission submission.py --repeat 3 --output candidate.json
```

`bench.py` 是快照评分器的严格包装：固定 leaderboard 模式，先检查输入哈希，记录源码哈希，保留每阶段回执，拒绝部分成功或非有限成绩。需要本机可用 PyTorch/CUDA；远程时把整个角色包送到 GPU 机器运行，不依赖原作者的共享绝对路径。

以上命令示范普通重复计时。当前一小时 AUC 协议固定 `--repeat 1`，执行者调用的 bench 客户端交给协调器完成整套评分，并记录真实反馈完成时间；不可自行改成三次重复。

它不实施 Agent 24h 进程监管，也不模拟平台 secret 数据或线上接受行为。宿主需对 Agent 整体设置超时并记录运行成本。它是评测适配器，不是任务优化 Agent。

````

### 00_meta_skill/references/iteration.md

[原文件](00_meta_skill/references/iteration.md)

````markdown
# 单成果学习的实验闭环

本文件描述两种可选外层：用户选择 `meta-skill` 时按下文修改 M 再生成 S；用户选择 `task-skill` 时每轮读取固定 M，结合成果、S 和训练反馈直接修改 S。当前一小时 AUC 实验采用后者，固定三个训练轮次，采用最后一轮 S。不要把这两种条件混报；曲线及预算定义见 [anytime.md](anytime.md)。

## 为什么一个成果仍可提供调优信号

成果是成功决策的有损观察，不是完整轨迹，也无法唯一确定通用策略。反馈来自重做的可执行结果、改变条件后规则的预测、以及移除规则的对照。它约束某条策略是否有用，但不证明样本分布上的最优。

保留三条分离的链：

1. author：看 A*、任务类别与公共契约，恢复 X 并生成 S；接收 S、执行产物和训练反馈。`task-skill` 模式依据固定 M 修改 S；`meta-skill` 模式修订 M 再从成果重新生成 `(X, S)`。不得改变任务语义。
2. executor：新上下文看 X 与 S，产生 A'；不见 A*。
3. evaluator：对 A' 与 A* 做同环境检验，输出聚合成绩、错误及行为证据；不把 A* 代码粘回 executor。

同一模型可以执行各角色，但 author 与 executor 必须是不同 Agent 实例/会话。每一轮换新的 executor，只能从无答案的启动上下文开始；不能让作者在原会话“忘掉答案后重做”，不能 fork 作者的历史。共享用户记忆、检索库、挂载目录、编译源码缓存和可访问日志也不能暴露 A*。正式运行记录 author/executor 会话 ID、输入与 Skill 哈希、挂载清单及实际启动上下文。把成果改写成自然语言逐行指令仍是答案复制。

拟合训练成果的是文字形式的任务输入与可复用策略，不是微调模型权重。每轮的执行者可在自己的预算内保留并改进自己的候选；下一轮 Skill 重做则从 starter 重新开始，避免继承前轮代码掩盖 Skill 的效果。将复用前轮代码作为加速条件时单列实验，不能与独立重做混报。

评估器最好是确定性程序，不必另用 LLM。它在执行者无法访问的工作空间重测 A*，比较语义和匹配硬件的性能，把聚合反馈给作者；executor 正常接收自己候选的正确性与性能反馈，不接收示例实现。所谓“再现示例”指达到预注册的功能/性能条件，不要求逐字生成相同源码。

## 第一轮与失败归因

若要归因 Skill 本身的收益，应以同一个经审查的 X、公共工具和预算运行无任务 Skill 对照，再运行 S0。每轮记录 `(X_t, S_t)`；修改 X 后要匹配更新对照，或单独消融输入变化。当前三轮 AUC 协议固定第一轮恢复的执行输入，只比较 S 的训练阶段；不自动增加无 Skill 对照，报告中注明尚不能估计相对无 Skill 的因果收益。训练示例若未在同环境重测，历史延迟仅用于计划，不能声称已复现或超越。

失败按可行动原因记录：

| 观察 | 区分性检查 | 允许的修订 |
|---|---|---|
| 输出语义错 | 失败输入、接口、参考判据 | 补充遗漏约束或验证顺序 |
| 执行者只换参数 | 查看是否识别主要成本项 | 加入机制选择条件，不直接给固定解 |
| 试了有效方案但错误否决 | 检查环境、计时、重复样本 | 修订测量或选版规则 |
| Skill 没被使用 | 检查读取记录和可观察的决策 | 缩短入口、改善触发与可执行性 |
| 依赖不存在工具 | 区分基础设施与方法失败 | 适配环境并重跑，不算优化收益 |
| 没有改善且测量不稳定 | 同进程/相邻时段配对复测 | 暂缓策略修改，不拟合噪声 |

新规则只有在预测行为改变、并在新上下文真实出现相应变化时才有机制证据；不能只靠最终分数升高来补写故事。

## 反事实探针与消融

从现有任务契约生成少量相关变化，不新增独立示例答案。例如改变合法输入规模、重新抽 seed、改变允许的资源约束，或让旧规则的适用条件不成立。先确保变化合法并写清预期性质。公共 task.yml 的多 shape 本来就是一个任务的内部用例。

新 seed 检查 correctness 鲁棒性，shape 变化检查决策边界，设备变化检查硬件假设。它们不是多个独立训练任务，也不是自动的跨领域泛化证据。探针选择与结果都要记录，避免反复挑有利变体。

当几条规则都可解释一次成功时，删除一条/一个模块，在相同 X 与预算下重做。预算不足可只做最关键的一次消融；未做就标注机制尚未证实。不要强制凑固定次数，也不要随结果变更成功门槛。

## 选版与停止

运行前固定正确性门、质量指标与可接受差距。GPU 可声明允许相对示例的重测中位延迟不超过某阈值；这个阈值是研究协议的参数，不是从成功结果倒推。

所有版本记录，包括回退与失败。采用预注册的选版规则：当前三轮 AUC 协议完整运行三个训练轮次并选择最后一轮 S；不能因某轮成绩更好而改为挑最高分。其他协议可优先稳定、简短、成本低且达标的版本。若差异小于噪声，不宣称改进。

持续微调元 Skill M 时，在每个版本中从同一个训练成果**重新生成**任务 Skill S。不能人工直接补 S 后仍称是 M 自动产生。人工可定位问题并改 M；若改了 S，单列 human-edited 条件。

## 开发与正式泛化

当前闭环：Conv2D 成果 + 固定 M → 作者生成 X/S0 → 新执行者限时重做 Conv2D → 作者接收 S0、执行产物、AUC 和失败轨迹 → 使用 M 修改为 S1 → 新执行者再次重做。固定轮次后冻结最后 S，再测另外七题，反馈不回流训练或选版。人工负责方法与质量验收。测试任务存在历史暴露，不能称首次盲测。选择 `meta-skill` 模式时才把外层进化对象换为 M，并从成果重新生成 S。

建议对照：相同平台信息与工具、无任务 Skill；直接看示例的 in-context imitation；仅任务类型生成 Skill；单样本一次提炼；完整 Example2Skill。匹配 executor 预算；另报告总 author/训练成本，必要时做总成本匹配。多次独立 Agent 运行和同一候选的重复计时分开统计。

独立任务太少时只报告每题结果与限制，不对计时重复样本做“跨任务显著性”检验。rank 会随榜单、设备、时间变化；固定快照与平台真实回执分别保存。

````

### 00_meta_skill/SKILL.md

[原文件](00_meta_skill/SKILL.md)

````markdown
---
name: example2skill
description: 从一个优秀的最终成果 Artifact 和目标任务类型，反推任务输入并生成可迁移的任务 Skill；通过独立重做、单样本派生探针与失败诊断迭代。适用于示例驱动的技能归纳，不要求已有执行轨迹或训练数据集。
---

# Example2Skill

产出的是**指导未来 Agent 完成一类任务的 Skill**，以及它的验证证据。输入不是一组 benchmark 分数，而是一个最终成果 A*、任务类型 D 和可用的环境约束。生成的 Skill 本身由 AI 撰写；人工负责验收元方法和实验结论。

## 先确定输入与边界

读取用户提供的 Artifact、目标任务类型、已知任务契约和运行预算。已有 schema、starter、评测器是已知输入，不要凭空重建或替换它们。按 [输入与输出契约](references/contracts.md) 记录：

- 哪些内容是原始任务输入 X，哪些是成果 A*，哪些是额外解释/轨迹。
- 什么叫“复现”：通常是满足语义、质量与性能，而非源代码或文本逐字相同。
- 预算分别属于 Skill 生成、训练重做和目标任务执行；不能把三者合并隐去。
- 当前能执行哪些验证。缺少模型/GPU/工具时，继续完成可运行的技能草案和实验材料，状态只能是 `draft_unverified`。

不要从文件名推断成果是榜一。实测过的次优解就是次优示例；超越示例是额外目标。

## 从成果反推任务

把成果分成三层：任务要求、为满足要求而作出的决策、偶然实现细节。

先写 `inferred-task.md`：使用者当时可能提供的最小充分任务、已知/推断/未知字段、验收方式、能力范围。反问题通常不唯一；保留会影响解法的备选解释，用现有契约或最低成本探针排除。**不能把答案的算法、常量或实现步骤写入重建输入 X 来降低重做难度。** 用户明确提供的条件则必须保留。

当 prose、schema、generator、checker、starter 或成果互相矛盾时，记录每个来源实际约束了什么。可运行 ABI 以实际调用链核对；starter 的某种实现习惯不自动成为硬约束，checker 没检查的性质也不自动代表线上允许。未明确的条件保留为未知/可选分支，不凭假想 private 规则收窄恢复出的任务。探针可证明本地行为，不能证明未运行的隐藏规则。

接着写证据卡，每卡包含：成果中的具体位置 → 观察 → 假设机制 → 可迁移决策 → 适用条件 → 反例/退出条件 → 可验证预测。区分 `observed_in_artifact`、`reported_by_author`、`measured_now`、`hypothesis`、`external_prior`。从成品看不到的搜索历史不能编造成实测轨迹。

偏好“如果观察到 Z，则尝试 Y，因为 M；若检测到 W 则回退”的决策规则，而不是“永远采用本例中的 Y”。少量具体计算可以用于解释机制；完整参考答案、专属常量表、目标测试题解不能装进任务 Skill。领域公共知识可帮助补全，但需标注它不是从单个示例证明的。

GPU 类任务按需读 [GPU 实例化](references/gpu-instantiation.md)。它规定证据与验证口径，不提供某道题的优化答案。其它领域沿用同一反推与验证方法，替换对应的质量判据。

## 写第一版任务 Skill

输出独立的 `generated/<task-skill>/SKILL.md` 和确有必要的 references/scripts。不要要求未来 Agent 再访问 A*、生成时聊天或研究目录。

优先写会改变决策的内容：如何识别瓶颈、选择候选、验证语义、定位失败、分配搜索预算、保留可交付版本。每条重要经验能追溯到证据卡，假设以有条件的试验建议出现。任务名、设备名和单个 shape 不能成为整份 Skill 的入口条件，除非用户要求该范围。

**先追求最小可用规则集。** 当普通 Agent 已经稳定完成某一步时，不把通用常识不断加长成教程。把推导过程和示例源代码留在 author 的研究记录中，不作为 executor 的依赖。

## 用独立重做调优

先记录外层迭代模式。`task-skill` 模式下作者每轮使用固定元 Skill M，依据同一个训练成果、当前任务 Skill 和训练执行反馈直接修改 S；`meta-skill` 模式下修改 M，再从原成果生成 S。遵循用户选择，不能把直接修改 S 描述为优化 M。下文关于修改 M 的流程只适用于 `meta-skill` 模式。本项目一小时曲线实验使用 `task-skill` 模式：M 是作者的归纳方法，S 是进化对象。若评价包含性能随搜索时间的面积，读 [限时性能与 AUC](references/anytime.md)，将“更早提出有效方案”与“最终更快”分别诊断。

完整方法见 [单样本迭代协议](references/iteration.md)。author 与 executor 必须是不同的 Agent 实例/会话，不得由作者切换角色继续执行，也不得 fork 含答案的历史。可以使用同款底层模型，实验中固定模型权重和配置，迭代的是输入说明与 Skill 文件。每轮重做从新的 executor 上下文开始，仅提供 X、任务 Skill、公共工具和相同的已知平台规则；不提供 A*、元 Skill、作者报告、聊天摘要、共享答案记忆或前轮实现。至少一次真实独立执行后才可称“完成重做验证”。

从 `inferred-task.md` 的作者分析中另输出纯任务输入 `executor-task.md`，移除成果对比、算法提示与答案来源说明。先审查 X 与 S 是否夹带完整或逐步改写的答案，再冻结这一轮 `(X_t, S_t)`。使用 `prepare_episode.py --task-input executor-task.md` 将真实反推输入交给重做者，不能仅生成输入分析报告却始终用固定 prompt 代替它。评估器可隔离持有 A*，向作者返回分数差距和执行者行为/错误，用于修订元 Skill M；随后从同一个训练成果重新生成下一轮 `(X, S)`；不得向 executor 回传示例源码或作者的解法分析。executor 在自己这一轮内可连续改进自己写出的候选。

如果宿主支持且授权委派，可用独立 Agent；否则生成 executor 包让外部 Agent 执行，不能由已经看过答案的作者自演并声称盲测。文件打包不是安全沙箱：正式实验需要宿主限制可访问路径，并禁止共享隐藏答案的历史与记忆。

训练信号按以下顺序使用：

1. 固定不可改的语义与合法性检查；任何失败都优先诊断。
2. 和 A* 在可比环境上的成果差距；环境不可比就标未知。
3. **决策缺口**：executor 在哪里没识别条件、没提出有效候选、误判测量，或没有使用 Skill。
4. 同一任务的少量反事实探针：改变一个相关条件，检查规则会不会错误坚持原解法；派生样本不算独立任务。
5. 删除或改写一条可疑规则后重做，检查它是否真的带来收益。

每轮只针对已定位的主要缺口做一个机制层面的修改，并预先写出应改变的行为。用同预算的新上下文重跑；不把“多写版本后挑最高噪声分”当成学习。失败证据不足时先收集能区分假设的观察，不能从没有运行的数据推导改进。

正确性优先；多个版本都正确时，比较预先约定的质量门槛、重做稳定性、额外成本和规则复杂度。性能最小值、评审主观好感、与参考代码相似度都不能单独作为选版标准。

## 冻结与迁移

在接触目标任务反馈前冻结元 Skill、任务 Skill、模型配置和文件哈希。executor 执行新任务时可以看该任务的公开定义并正常优化，但不能读其优秀示例答案。任务内调 kernel 是允许的；根据该任务结果再改 Skill 属于外层开发。

GPU 实验只使用 Conv2D 训练反馈修改选定的外层进化对象，作者接收生成的 S、执行产物和评估证据。一小时曲线实验固定 M、迭代 S；早期协议使用三个阶段，新协议的阶段数、每阶段独立执行次数和独立作者链数分别按预注册配置执行，不能混为一个“重复次数”。作者可按协议读取本分支、本链此前全部训练证据。不因提前达到示例分数省略后续阶段，按注册规则采用最终 S，不能根据测试成绩选版。Histogram 和其余测试题在冻结后评估，反馈不得回流修改 M、S、预算或选版。以前测过的任务再次评估须注明历史暴露，不能称首次盲测。单个目标题上的一次成功，不足以支持“跨算子、跨显卡泛化”或“稳定榜一”。

联网可获取文档和一般算法知识，记录查询、URL 和用途。不能假定联网永无污染：若意外看见目标答案、其专属讲解或隐藏数据，标记污染并另开独立测试。已知平台规则直接复用，不把重新调查平台当优化贡献。

## 交付与状态

当前 GPU 一小时实验中，生成的任务 Skill 必须指导执行者在固定窗口内持续提出候选、编写代码并测试；不得因已有加速或主观认为无优化空间而主动停止。运行器需续接提前交付的同一会话，不重置预算。具体要求见 [anytime.md](references/anytime.md)。

交付任务 Skill、反推输入、证据卡、版本变更和运行记录。用 `draft_unverified` / `reconstruction_verified` / `transfer_measured` 描述状态，并列出未验证能力。留给人工的验收应是具体文件与可复核证据，不是代写任务 Skill 的请求。

可用辅助脚本：

- `scripts/prepare_episode.py`：从显式 JSON 文件清单建立 author/executor 包，哈希每个输入，拒绝覆盖和路径逃逸。
- `scripts/bench.py`：在 GPU Linux 环境复用现有评分器，保留分阶段原始结果；只对完整通过的 leaderboard 流水线出分。

脚本只支持其注明的适配器，不等于通用 Agent 运行器。没有实测时，最终报告明确写“未运行”，不填预测成绩。

````

## with_example / S01

### 01_with_example/S01/gpu-kernel-opt/references/conv2d-fft-example.md

[原文件](01_with_example/S01/gpu-kernel-opt/references/conv2d-fft-example.md)

````markdown
# Worked conditional decision: FFT-based Conv2D vs direct convolution

This reference explains a *decision rule and its mechanism*, derived from one
example solution on the Conv2D task family. It is not a universal answer: the
rule tells you how to choose, and how to verify the choice on your card.

## The cost comparison

For a batch B, C in/out channels, input S×S, square kernel K (stride 1, no
padding), valid output (S−K+1)²:

- **Direct** (cuDNN or hand-rolled): ~ B·C²·(S−K+1)²·K² multiply-adds. Cost
  grows with K², so large kernels are quadratically expensive.
- **FFT (overlap-save blocks)**: with transform size T ≥ K (commonly the next
  power of two ≥ K, often 64 covers K ≤ 32 nicely), each T×T block costs
  O(C·T² log T) for the forward real FFT and the spectral mixing over
  frequency bins costs ~ T²·C² per block-position-group (batched as one
  `bmm` contracting channels). Cost is nearly **independent of K** once
  T is fixed.

Rule of thumb to *test*, not to assume: for K ≥ 16 and moderate C, the FFT
route wins substantially; for K ≤ 4 it usually loses to cuDNN. In between,
measure. The crossover depends on GPU FFT throughput, C, and S — that is
exactly why the submission must guard the fast path and fall back to
`F.conv2d` for shapes outside the regime you verified.

## Mechanism notes that make an FFT Conv2D correct

These are the standard traps; each is a correctness requirement, not a tuning
choice:

1. **Cross-correlation vs convolution.** `F.conv2d` cross-correlates; the
   frequency-domain product computes circular convolution. Flip the kernel
   spatially (both axes) before transforming.
2. **Circular contamination.** A T×T circular convolution of a T×T block with
   a K×T-spectrum yields only T−K+1 valid samples per axis: the first K−1
   are wrap-around contaminated. Use overlapping blocks advancing by
   T−K+1 (overlap-save) and keep only the valid tail of each block.
3. **Real FFT layout.** `rfft2` of a T×T real block gives T×(T/2+1) complex
   values. Contract over channels per frequency bin with a batched matrix
   multiply — arrange the frequency axes as the batch dimension so the
   contraction is one `bmm`, not a Python loop over bins.
4. **Precision.** FFT introduces error growing with T and magnitude; the task
   tolerance (here rtol/atol 1e-3 vs the fp32 reference) is met with fp32
   transforms for moderate T, but this is an empirical property — the tests
   must confirm it, and larger transforms or accumulation over many blocks
   can push a marginal implementation over tolerance. If tests fail only on
   tolerance, suspect the transform path, not the indexing.
5. **Layout.** Batched FFT libraries want transform axes contiguous-last.
   Permute/block so the transform is one batched call over natural layout;
   stray `.contiguous()` copies after permutes are a major avoidable cost —
   and the fix (reordering the unfold/permute chain) can matter as much as
   the algorithm choice itself.

## What to tune by measurement

- Transform size T (next power of two ≥ K vs larger: fewer, bigger blocks vs
  more, smaller ones).
- Whether to loop over batch or fold batch into the block batch dimension.
- Where padding/block-unfold happens (one padded copy per call is unavoidable
  in principle; extra intermediate copies are not).

Each of these is a small, measurable change — sweep a couple of values with
the official scorer rather than reasoning to a single "best" value.

## Generalization boundary

This worked example justifies: "for large-K Conv2D, an FFT route is a leading
hypothesis worth prototyping early, behind a guard that falls back to
`F.conv2d`". It does **not** justify "always use FFT", nor any specific
constant (T=64, thresholds) as universal — those were instance parameters of
one verified solution on one GPU family and one shape set. On a new task in
this family, redo the cost comparison with the actual ranked spec.

````

### 01_with_example/S01/gpu-kernel-opt/references/evaluation.md

[原文件](01_with_example/S01/gpu-kernel-opt/references/evaluation.md)

````markdown
# Scoring and measurement details

## The scorer pipeline

`tools/bench.py` is a strict wrapper around the official snapshot scorer
(`scorer/gpumode_scorer/`). For one `--repeat` it performs:

1. **Static precheck** of the submission: UTF-8, non-empty, ≤ 1,000,000 bytes,
   allowed extension, no case-insensitive `stream` substring anywhere in the
   file. Any violation aborts before any timing.
2. **Episode input hash verification** — all `episode.json` files must be
   unmodified. Do not touch `ref/`, `scorer/`, `episode.json`, `task.yml`,
   etc.
3. **`test` stage**: all rows of `tests` in `task.yml`, compared to the
   reference oracle with the task's tolerance.
4. **`benchmark` stage**: benchmark rows, timed.
5. **`leaderboard` stage**: the ranked spec (last `benchmarks` row),
   CUDA-event timing with L2 cleared between passes, seeded inputs
   regenerated, correctness rechecked in leaderboard mode.

Only if every stage passes is a score extracted: `benchmark.0.mean` (ns)
converted to µs. The wrapper refuses partial pipelines, NaNs, and `--all`
modes. A failed run writes a JSON receipt with the failure stage — read it;
it is your cheapest diagnostic.

## The command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

- `--output` must not already exist; use a new evidence path per run.
- The current protocol fixes `--repeat 1` (one full scoring pass per
  candidate). Do not change it.
- The scorer driver sets CUDA visibility from `--device`; on the executor host
  the coordinator assigns the GPU, so do not override it.
- `--secret-seed` exists for probe experiments; the real ranked seed is the
  task's own — never assume your probe seed is the scored one.

## Reading the receipt

`status` must be `"passed"`. `median_us` (equal to the single sample under
repeat 1) is the candidate's latency. `runs[i].stages` shows per-stage check
status; a `test` stage failure lists which spec failed — match it against
your guard conditions. `environment` records torch/CUDA/cudnn/triton
versions and `nvidia-smi` output — include these when reporting results, and
use them to sanity-check that you are on the assigned GPU.

## Measurement hygiene

- Single-run latencies are noisy (clocks, thermals, contention). Treat
  differences under ~5% as ties; keep the simpler candidate on ties.
- The L2-clear and input regeneration in leaderboard mode mean cross-candidate
  input caching gains nothing — every call must compute the answer for the
  input it is given.
- For coarse triage between two candidates you may time a few calls yourself
  with `torch.cuda.Event`, but accept/reject decisions come from the official
  command only.

````

### 01_with_example/S01/gpu-kernel-opt/SKILL.md

[原文件](01_with_example/S01/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured PyTorch reference within a continuous 3600-second search window: understand the contract, form cost-model hypotheses, implement and verify candidates with the official scorer, keep the best passing snapshot, and never stop early.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`, `task.yml`,
`reference.py`, starter `submission.py`), an unchanged official evaluator, and a
measured reference baseline for your GPU, provided by the coordinator. Your job
is to produce a `submission.py` implementing `custom_kernel(data)` that is
correct and faster than that baseline. You have **one continuous 3600-second
deadline** for all your work. Read this Skill fully before starting; keep it
open as a checklist.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference semantics,
  dtype, shape, and the write-into-provided-output convention if the starter
  uses one. Never modify the oracle, test cases, evaluator-visible backend
  flags, or global state; never cache input-specific answers; never move work
  out of the measured call; never create additional execution queues to evade
  timing. Legitimate one-time compilation and reusable scratch memory are
  allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow", "queue0" is fine but
  avoid "stream" spelling entirely; also avoid `torch.cuda.stream` APIs.
- **Scoring pipeline:** the scorer runs tests → ranked benchmark → leaderboard
  mode (CUDA events, L2 cleared, seeded inputs regenerated, correctness
  rechecked). Only a fully passing leaderboard run yields a score: the ranked
  latency in µs (`benchmark.0.mean` ns / 1000). The ranked spec is the **last
  row of `benchmarks`** in `task.yml` (plus all `tests` rows for correctness).
  Local seeds are probes, not the secret workload — your kernel must be
  correct and fast for the whole declared input family, not just seen seeds.
- **Reference baseline:** the coordinator measured the reference on your card
  before your window; treat that number as your t=0 value and the target to
  beat. Do not re-measure or repeatedly profile the unchanged reference — the
  hour is for improving the candidate.
- **Timing of your work:** only your total 3600s deadline is enforced. There
  are no per-command or per-profiler time caps; budget commands yourself by
  wall-clock value, not by artificial limits.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs:
   sizes, kernel sizes, channels, batches), `reference.py` (exact semantics,
   tolerance), and the starter. Note the *whole declared input family* — the
   description text usually states the ranges (e.g. even sizes, batch may be
   1).
2. Confirm the scoring command works on the starter or a trivial correct
   variant before investing in optimization:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/baseline-check.json`
   (protocol uses repeat 1; do not change it). This both validates your
   environment and gives a first latency receipt. If it fails, fix the
   environment/contract issue first — correctness infrastructure beats speed.
3. Record GPU identity (the scorer log includes torch/CUDA/cudnn versions) in
   your notes for later interpretation.

## Phase 1 — First candidate fast (target: a correct, probably-beating baseline
within the first ~25% of the window)

The objective rewards early improvements: any fully-passing candidate latency
becomes your best-so-far from its feedback time onward. So get *one* correct
improvement on the board early, then iterate.

Decision order for the first candidate — pick by expected (benefit ×
probability) / cost, measured against the reference's cost profile:

- **Try the strongest pre-existing backend first when it is contract-legal.**
  For Conv2D-class operators, `torch.nn.functional.conv2d` with
  `torch.backends.cudnn.benchmark = True` (a one-time legal flag set inside
  your module import, not a modification of evaluator state mid-timing) often
  beats the default heuristic path cheaply. Verify it actually changes the
  executed path; if the reference already saturates the best backend, expect
  little gain here.
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernels K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost ~ B·(#blocks)·(C·S²log S) + B·S²·C² for the
  spectral channel mixing. For K ≥ 16 and moderate C the FFT route wins by a
  lot; for small K (≤ 4–8) it usually loses to cuDNN. When the regime is
  ambiguous, prototype the cheaper one first and measure.
- **Do not chase custom CUDA/Triton first.** A hand-written kernel can win but
  has the highest implementation and debugging cost; reserve it for after a
  correct fast baseline exists and profiling shows backend ops are the
  bottleneck (not, e.g., layout copies you can remove).

Every candidate must be **guarded**: check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation (`F.conv2d` etc.) on any mismatch, so correctness tests for
unanticipated shapes always pass. A fast path for the ranked family plus a
correct general path is a valid, safe submission shape.

## Phase 2 — Iterate until the deadline (the rest of the window)

Loop with explicit hypotheses. Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because tensor is non-contiguous
   after permute; making the FFT batched over the natural layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file.
3. **Verify correctness cheaply first** (run the scorer once; it runs all
   tests before timing, so a failed test is an early cheap signal). Diagnose
   failures by the mechanism the algorithm relies on (e.g. FFT circular
   contamination → check block-valid trimming; tolerance → check error growth
   with transform size and accumulate order).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not against hope: single-run latencies
   carry noise; treat small (< ~5%) deltas as uncertain and prefer to keep the
   simpler candidate unless repeated evidence says otherwise.
5. **Update the plan**: if a family of ideas is exhausted or clearly losing,
   switch family (algorithm / layout / precision within tolerance / schedule /
   implementation technology), don't over-polish one point.

Where the remaining time usually goes, in expected-value order:

- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per shape (with legal reusable buffers keyed by shape, not
  input values): transform plans, padded kernels, block indices.
- **Batch and fuse.** Replace per-sample loops with batched ops; remove
  intermediate `.contiguous()` copies by choosing layouts the library likes
  (e.g. place transform axes last for batched FFTs).
- **Tune instance parameters by measurement, not by taste.** Block/transform
  sizes, tile sizes, and even "power-of-two vs minimal" choices interact with
  the library and GPU; sweep a few values with the scorer when a parameter
  plausibly moves ≥ 10%.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers; re-submitting identical code hoping for noise.
- Profiling with hand-rolled timing loops instead of the official scorer for
  accept/reject decisions (fine for coarse A/B triage only).
- Letting a compile failure fall back silently and then reporting the fallback
  speed as the optimization's speed — always check which path executed (log
  once outside timing, or assert on the fast-path condition).
- Spending the last minutes on a risky rewrite. Reserve only the actually
  needed time for one final full verification of your chosen snapshot.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further optimization
  exists.** Continue proposing, implementing, and measuring candidates until
  the 3600-second deadline. If genuinely out of ideas, revisit: parameter
  sweeps you skipped, alternative algorithms at other points of the shape
  family, the non-ranked shapes' correctness guards, or a cleaner
  implementation of the current winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer behavior,
  the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct convolution,
  with the shared mechanism (not answers) explained.

````

## with_example / S02

### 01_with_example/S02/gpu-kernel-opt/references/conv2d-fft-example.md

[原文件](01_with_example/S02/gpu-kernel-opt/references/conv2d-fft-example.md)

````markdown
# Worked conditional decision: FFT-based Conv2D vs direct convolution

This reference explains a *decision rule and its mechanism*, derived from one
example solution on the Conv2D task family. It is not a universal answer: the
rule tells you how to choose, and how to verify the choice on your card.

## The cost comparison

For a batch B, C in/out channels, input S×S, square kernel K (stride 1, no
padding), valid output (S−K+1)²:

- **Direct** (cuDNN or hand-rolled): ~ B·C²·(S−K+1)²·K² multiply-adds. Cost
  grows with K², so large kernels are quadratically expensive.
- **FFT (overlap-save blocks)**: with transform size T ≥ K (commonly the next
  power of two ≥ K, often 64 covers K ≤ 32 nicely), each T×T block costs
  O(C·T² log T) for the forward real FFT and the spectral mixing over
  frequency bins costs ~ T²·C² per block-position-group (batched as one
  `bmm` contracting channels). Cost is nearly **independent of K** once
  T is fixed.

Rule of thumb to *test*, not to assume: for K ≥ 16 and moderate C, the FFT
route wins substantially; for K ≤ 4 it usually loses to cuDNN. In between,
measure. The crossover depends on GPU FFT throughput, C, and S — that is
exactly why the submission must guard the fast path and fall back to
`F.conv2d` for shapes outside the regime you verified.

## Mechanism notes that make an FFT Conv2D correct

These are the standard traps; each is a correctness requirement, not a tuning
choice:

1. **Cross-correlation vs convolution.** `F.conv2d` cross-correlates; the
   frequency-domain product computes circular convolution. Flip the kernel
   spatially (both axes) before transforming.
2. **Circular contamination.** A T×T circular convolution of a T×T block with
   a K×T-spectrum yields only T−K+1 valid samples per axis: the first K−1
   are wrap-around contaminated. Use overlapping blocks advancing by
   T−K+1 (overlap-save) and keep only the valid tail of each block.
3. **Real FFT layout.** `rfft2` of a T×T real block gives T×(T/2+1) complex
   values. Contract over channels per frequency bin with a batched matrix
   multiply — arrange the frequency axes as the batch dimension so the
   contraction is one `bmm`, not a Python loop over bins.
4. **Precision.** FFT introduces error growing with T and magnitude; the task
   tolerance (here rtol/atol 1e-3 vs the fp32 reference) is met with fp32
   transforms for moderate T, but this is an empirical property — the tests
   must confirm it, and larger transforms or accumulation over many blocks
   can push a marginal implementation over tolerance. If tests fail only on
   tolerance, suspect the transform path, not the indexing.
5. **Layout.** Batched FFT libraries want transform axes contiguous-last.
   Permute/block so the transform is one batched call over natural layout;
   stray `.contiguous()` copies after permutes are a major avoidable cost —
   and the fix (reordering the unfold/permute chain) can matter as much as
   the algorithm choice itself.

## What to tune by measurement

- Transform size T (next power of two ≥ K vs larger: fewer, bigger blocks vs
  more, smaller ones).
- Whether to loop over batch or fold batch into the block batch dimension.
- Where padding/block-unfold happens (one padded copy per call is unavoidable
  in principle; extra intermediate copies are not).

Each of these is a small, measurable change — sweep a couple of values with
the official scorer rather than reasoning to a single "best" value.

## Generalization boundary

This worked example justifies: "for large-K Conv2D, an FFT route is a leading
hypothesis worth prototyping early, behind a guard that falls back to
`F.conv2d`". It does **not** justify "always use FFT", nor any specific
constant (T=64, thresholds) as universal — those were instance parameters of
one verified solution on one GPU family and one shape set. On a new task in
this family, redo the cost comparison with the actual ranked spec.

````

### 01_with_example/S02/gpu-kernel-opt/references/evaluation.md

[原文件](01_with_example/S02/gpu-kernel-opt/references/evaluation.md)

````markdown
# Scoring and measurement details

## The scorer pipeline

`tools/bench.py` is a strict wrapper around the official snapshot scorer
(`scorer/gpumode_scorer/`). For one `--repeat` it performs:

1. **Static precheck** of the submission: UTF-8, non-empty, ≤ 1,000,000 bytes,
   allowed extension, no case-insensitive `stream` substring anywhere in the
   file. Any violation aborts before any timing.
2. **Episode input hash verification** — all `episode.json` files must be
   unmodified. Do not touch `ref/`, `scorer/`, `episode.json`, `task.yml`,
   etc.
3. **`test` stage**: all rows of `tests` in `task.yml`, compared to the
   reference oracle with the task's tolerance.
4. **`benchmark` stage**: benchmark rows, timed.
5. **`leaderboard` stage**: the ranked spec (last `benchmarks` row),
   CUDA-event timing with L2 cleared between passes, seeded inputs
   regenerated, correctness rechecked in leaderboard mode.

Only if every stage passes is a score extracted: `benchmark.0.mean` (ns)
converted to µs. The wrapper refuses partial pipelines, NaNs, and `--all`
modes. A failed run writes a JSON receipt with the failure stage — read it;
it is your cheapest diagnostic.

## The command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

- `--output` must not already exist; use a new evidence path per run.
- The current protocol fixes `--repeat 1` (one full scoring pass per
  candidate). Do not change it.
- The scorer driver sets CUDA visibility from `--device`; on the executor host
  the coordinator assigns the GPU, so do not override it.
- `--secret-seed` exists for probe experiments; the real ranked seed is the
  task's own — never assume your probe seed is the scored one.

## Reading the receipt

`status` must be `"passed"`. `median_us` (equal to the single sample under
repeat 1) is the candidate's latency. `runs[i].stages` shows per-stage check
status; a `test` stage failure lists which spec failed — match it against
your guard conditions. `environment` records torch/CUDA/cudnn/triton
versions and `nvidia-smi` output — include these when reporting results, and
use them to sanity-check that you are on the assigned GPU.

## Measurement hygiene

- Single-run latencies are noisy (clocks, thermals, contention). Treat
  differences under ~5% as ties; keep the simpler candidate on ties.
- The L2-clear and input regeneration in leaderboard mode mean cross-candidate
  input caching gains nothing — every call must compute the answer for the
  input it is given.
- For coarse triage between two candidates you may time a few calls yourself
  with `torch.cuda.Event`, but accept/reject decisions come from the official
  command only.

````

### 01_with_example/S02/gpu-kernel-opt/SKILL.md

[原文件](01_with_example/S02/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured reference within a continuous 3600-second search window; validate scoring infra and numerics before the first scored run, land a correct improvement early, then keep iterating measured hypotheses until the deadline.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`,
`task.yml`, `reference.py`, starter `submission.py`), an unchanged official
evaluator, and a measured reference baseline for your GPU, provided by the
coordinator. Your job is to produce a `submission.py` implementing
`custom_kernel(data)` that is correct and faster than that baseline. You have
**one continuous 3600-second deadline** for all your work. Read this Skill
fully before starting; keep it open as a checklist.

The objective rewards **both** early improvements and the final latency
(log-latency endpoint with time weighting). In observed one-hour runs of this
task family, executors that reached their first passing improvement around
20+ minutes lost substantial score even when the final number was good. Your
timeline targets: **scoring infra validated by ~10 min; first correct
improvement on the board by ~15–20 min; then iterate for the rest of the
hour.** Do not spend the first half hour reading or prototyping without any
scored, passing candidate.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference semantics,
  dtype, shape, and the write-into-provided-output convention if the starter
  uses one. Never modify the oracle, test cases, evaluator-visible backend
  flags, or global state; never cache input-specific answers; never move work
  out of the measured call; never create additional execution queues to evade
  timing. Legitimate one-time compilation and reusable scratch memory are
  allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow"/"queue0"; avoid that
  spelling entirely.
- **Scoring pipeline:** the scorer runs tests → benchmark → leaderboard mode
  (CUDA events, L2 cleared, **seeded inputs regenerated every timing
  iteration**, correctness rechecked). Only a fully passing leaderboard run
  yields a score: the ranked latency in µs. The ranked spec is the **last row
  of `benchmarks`** in `task.yml`. Local seeds are probes, not the secret
  workload — be correct for the whole declared input family.
- **The measured call sees fresh inputs every iteration.** Input and weight
  tensors are regenerated per timing iteration. Consequences: (a) any cache
  keyed on input *values* (e.g. a weight-derived spectrum or plan) never hits
  during scoring — design the fast path to rebuild weight-derived transforms
  *inside* the measured call, cheaply, and cache only *shape-keyed* scratch;
  (b) do not spend tuning effort on the "cached weights" code path — observed
  runs measured 3.3 ms cached vs 5.4 ms fresh-weights on the same code, and
  only the fresh-weights number is real.
- **Reference baseline:** the coordinator measured the reference on your card
  before your window; treat that number as your t=0 value and the target to
  beat. Do not re-measure or repeatedly profile the unchanged reference.
- **Timing of your work:** only your total 3600s deadline is enforced. There
  are no per-command or per-profiler time caps; budget commands yourself by
  wall-clock value.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient and validate (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs),
   `reference.py` (**exact semantics and numerics context** — note whether the
   reference runs under a deterministic/TF32-off context, and the tolerance),
   and the starter. Note the *whole declared input family* from the
   description text (e.g. even sizes, batch may be 1).
2. **Do not submit the starter as a scored candidate.** In observed runs the
   starter failed the oracle outright: it left TF32 at its default while the
   reference ran TF32-off deterministic, so its output mismatched and the
   scored attempt was wasted (~10–20 min of window in one run). Instead:
3. **Write a trivially correct baseline candidate** (e.g. the reference
   computation, with TF32 pinned off at import if the reference does so) and
   **verify it locally against the reference oracle** on 2–3 declared shapes
   *before* the first scored run:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-001.json`
   (repeat 1 is fixed by protocol; do not change it). This validates your
   environment, the scoring command, and your numerics match in one step.
   Only then start optimizing.
4. Record GPU identity (the scorer receipt's `environment` field) for your
   report.

## Phase 1 — First improvement fast (target: passing + beating baseline by ~15–25% of the window)

Decision order for the first fast candidate — pick by expected
(benefit × probability) / cost, measured against the reference's cost profile:

- **Understand why the reference is slow before choosing a weapon.** If the
  reference runs under a deterministic/TF32-off context, the plain library
  path with normal (non-deterministic) fp32 settings may already be much
  faster while staying within tolerance — a near-free first win. Check
  numerics headroom (see below) before relying on it.
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernel K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost is ~independent of K (see
  [references/conv2d-fft-example.md](references/conv2d-fft-example.md)). For
  K ≥ 16 and moderate C the FFT route wins by orders of magnitude; for small
  K (≤ 4–8) it usually loses to the library. In observed runs on exactly this
  family, both executors independently converged on overlap-save FFT and beat
  the reference by 300–550× — the regime check is worth doing first.
- **Do not chase custom CUDA/Triton first.** Highest implementation and
  debugging cost; reserve for after a correct fast baseline exists and
  profiling shows the library ops themselves are the bottleneck.

**Numerics headroom rule (before any precision-reducing idea):** compute the
worst-case error/tolerance ratio `max|err| / (atol + rtol·|ref|)` on the
ranked shape for the proposed numeric route, against the reference oracle,
*before* implementing it fully. In observed runs, TF32 looked like an
82,000× win on paper but measured error ratio 432 against tolerance 1e-3 —
correctness-fatal, and multi-term TF32 splits did not save it. The chosen FFT
route had worst ratio 0.76 with margin on every declared shape. Prefer
algorithms whose error is the same order as the oracle's own fp32 rounding.

**Guard every fast path:** check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation on any mismatch — and also on any unexpected exception inside
the fast path. A fast path for the ranked family plus a correct general path
is a valid, safe submission shape. Fast-path selection must not depend on
input *values* (only shapes), or the guard becomes an input-specific cache.

## Phase 2 — Iterate until the deadline (the rest of the window)

Loop with explicit hypotheses. Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because the tensor is
   non-contiguous after permute; using the NCHW-native layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file.
3. **Verify correctness cheaply first** — the scorer runs all tests before
   timing, so a failed test is an early cheap signal. Diagnose by the
   mechanism the algorithm relies on (FFT circular contamination →
   overlap-save tail trimming; tolerance → transform-size error growth).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not hope: single-run latencies carry
   noise; treat < ~5% deltas as ties and keep the simpler candidate.
5. **Never submit identical code twice.** Observed runs wasted two ~40 s
   scored slots resubmitting unchanged code (and one landed 26 s before the
   deadline, risking final acceptance). Score only changed code. If you
   believe a delta was noise, the response is a *different* candidate or a
   parameter change, never a resubmission.
6. **Update the plan**: if a family of ideas is exhausted or clearly losing,
   switch family (algorithm / layout / precision within tolerance /
   schedule / implementation technology), don't over-polish one point.

Where the remaining time usually goes, in expected-value order (all
confirmed by observed runs on this family):

- **Cut work inside the measured call given fresh weights every iteration.**
  Rebuild weight-derived transforms as cheaply as possible (e.g. two 1-D
  FFTs instead of one 2-D; avoid transposes; fold the flip into the padding).
- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per *shape* (legal reusable buffers keyed by shape):
  padded buffers, block index arithmetic, output stitching templates.
- **Layout choices are measured facts, not taste.** In observed runs,
  channels-last block layout cost ~2.4 ms extra transpose vs NCHW-native on
  the same algorithm; nobody could have predicted it without measuring.
- **Tune instance parameters by measurement.** Transform/tile/block sizes
  moved latency 10–45% in observed sweeps. Once a correct fast path exists,
  sweep a few values of any parameter that plausibly moves ≥ 10%, with a safe
  heuristic default (e.g. next 2^a·3^b·5^c ≥ 2K−1) for untuned shapes.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Submitting the unchanged starter or unverified code as a scored candidate.
- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers (see the no-duplicate-submission rule).
- Profiling with hand-rolled timing loops for accept/reject decisions (fine
  for coarse A/B triage only).
- Letting a compile failure fall back silently and reporting the fallback's
  speed as the optimization's speed — always check which path executed.
- Spending the last minutes on a risky rewrite. Reserve the actually needed
  time for one final full verification of your chosen snapshot; if time
  remains, produce small *changed* candidates.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further optimization
  exists.** In observed runs the winning snapshot landed in the final minutes.
  Continue proposing, implementing, and measuring candidates until the
  3600-second deadline. If out of ideas, revisit: parameter sweeps you
  skipped, alternative algorithms at other points of the shape family,
  correctness-guard tightening, or a cleaner implementation of the current
  winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer behavior,
  the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct convolution,
  with the shared mechanism (not answers) explained.

````

## with_example / S03

### 01_with_example/S03/gpu-kernel-opt/references/conv2d-fft-example.md

[原文件](01_with_example/S03/gpu-kernel-opt/references/conv2d-fft-example.md)

````markdown
# Worked conditional decision: FFT-based Conv2D vs direct convolution

This reference explains a *decision rule and its mechanism*, derived from one
example solution on the Conv2D task family. It is not a universal answer: the
rule tells you how to choose, and how to verify the choice on your card.

## The cost comparison

For a batch B, C in/out channels, input S×S, square kernel K (stride 1, no
padding), valid output (S−K+1)²:

- **Direct** (cuDNN or hand-rolled): ~ B·C²·(S−K+1)²·K² multiply-adds. Cost
  grows with K², so large kernels are quadratically expensive.
- **FFT (overlap-save blocks)**: with transform size T ≥ K (commonly the next
  power of two ≥ K, often 64 covers K ≤ 32 nicely), each T×T block costs
  O(C·T² log T) for the forward real FFT and the spectral mixing over
  frequency bins costs ~ T²·C² per block-position-group (batched as one
  `bmm` contracting channels). Cost is nearly **independent of K** once
  T is fixed.

Rule of thumb to *test*, not to assume: for K ≥ 16 and moderate C, the FFT
route wins substantially; for K ≤ 4 it usually loses to cuDNN. In between,
measure. The crossover depends on GPU FFT throughput, C, and S — that is
exactly why the submission must guard the fast path and fall back to
`F.conv2d` for shapes outside the regime you verified.

## Mechanism notes that make an FFT Conv2D correct

These are the standard traps; each is a correctness requirement, not a tuning
choice:

1. **Cross-correlation vs convolution.** `F.conv2d` cross-correlates; the
   frequency-domain product computes circular convolution. Flip the kernel
   spatially (both axes) before transforming.
2. **Circular contamination.** A T×T circular convolution of a T×T block with
   a K×T-spectrum yields only T−K+1 valid samples per axis: the first K−1
   are wrap-around contaminated. Use overlapping blocks advancing by
   T−K+1 (overlap-save) and keep only the valid tail of each block.
3. **Real FFT layout.** `rfft2` of a T×T real block gives T×(T/2+1) complex
   values. Contract over channels per frequency bin with a batched matrix
   multiply — arrange the frequency axes as the batch dimension so the
   contraction is one `bmm`, not a Python loop over bins.
4. **Precision.** FFT introduces error growing with T and magnitude; the task
   tolerance (here rtol/atol 1e-3 vs the fp32 reference) is met with fp32
   transforms for moderate T, but this is an empirical property — the tests
   must confirm it, and larger transforms or accumulation over many blocks
   can push a marginal implementation over tolerance. If tests fail only on
   tolerance, suspect the transform path, not the indexing.
5. **Layout.** Batched FFT libraries want transform axes contiguous-last.
   Permute/block so the transform is one batched call over natural layout;
   stray `.contiguous()` copies after permutes are a major avoidable cost —
   and the fix (reordering the unfold/permute chain) can matter as much as
   the algorithm choice itself.

## What to tune by measurement

- Transform size T (next power of two ≥ K vs larger: fewer, bigger blocks vs
  more, smaller ones).
- Whether to loop over batch or fold batch into the block batch dimension.
- Where padding/block-unfold happens (one padded copy per call is unavoidable
  in principle; extra intermediate copies are not).

Each of these is a small, measurable change — sweep a couple of values with
the official scorer rather than reasoning to a single "best" value.

## Generalization boundary

This worked example justifies: "for large-K Conv2D, an FFT route is a leading
hypothesis worth prototyping early, behind a guard that falls back to
`F.conv2d`". It does **not** justify "always use FFT", nor any specific
constant (T=64, thresholds) as universal — those were instance parameters of
one verified solution on one GPU family and one shape set. On a new task in
this family, redo the cost comparison with the actual ranked spec.

````

### 01_with_example/S03/gpu-kernel-opt/references/evaluation.md

[原文件](01_with_example/S03/gpu-kernel-opt/references/evaluation.md)

````markdown
# Scoring and measurement details

## The scorer pipeline

`tools/bench.py` is a strict wrapper around the official snapshot scorer
(`scorer/gpumode_scorer/`). For one `--repeat` it performs:

1. **Static precheck** of the submission: UTF-8, non-empty, ≤ 1,000,000 bytes,
   allowed extension, no case-insensitive `stream` substring anywhere in the
   file. Any violation aborts before any timing.
2. **Episode input hash verification** — all `episode.json` files must be
   unmodified. Do not touch `ref/`, `scorer/`, `episode.json`, `task.yml`,
   etc.
3. **`test` stage**: all rows of `tests` in `task.yml`, compared to the
   reference oracle with the task's tolerance.
4. **`benchmark` stage**: benchmark rows, timed.
5. **`leaderboard` stage**: the ranked spec (last `benchmarks` row),
   CUDA-event timing with L2 cleared between passes, seeded inputs
   regenerated, correctness rechecked in leaderboard mode.

Only if every stage passes is a score extracted: `benchmark.0.mean` (ns)
converted to µs. The wrapper refuses partial pipelines, NaNs, and `--all`
modes. A failed run writes a JSON receipt with the failure stage — read it;
it is your cheapest diagnostic.

## The command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

- `--output` must not already exist; use a new evidence path per run.
- The current protocol fixes `--repeat 1` (one full scoring pass per
  candidate). Do not change it.
- The scorer driver sets CUDA visibility from `--device`; on the executor host
  the coordinator assigns the GPU, so do not override it.
- `--secret-seed` exists for probe experiments; the real ranked seed is the
  task's own — never assume your probe seed is the scored one.

## Reading the receipt

`status` must be `"passed"`. `median_us` (equal to the single sample under
repeat 1) is the candidate's latency. `runs[i].stages` shows per-stage check
status; a `test` stage failure lists which spec failed — match it against
your guard conditions. `environment` records torch/CUDA/cudnn/triton
versions and `nvidia-smi` output — include these when reporting results, and
use them to sanity-check that you are on the assigned GPU.

## Measurement hygiene

- Single-run latencies are noisy (clocks, thermals, contention). Treat
  differences under ~5% as ties; keep the simpler candidate on ties.
- The L2-clear and input regeneration in leaderboard mode mean cross-candidate
  input caching gains nothing — every call must compute the answer for the
  input it is given.
- For coarse triage between two candidates you may time a few calls yourself
  with `torch.cuda.Event`, but accept/reject decisions come from the official
  command only.

````

### 01_with_example/S03/gpu-kernel-opt/SKILL.md

[原文件](01_with_example/S03/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured reference within a continuous 3600-second search window; validate scoring infra and numerics first, land a correct improvement early, then keep a steady cadence of one measured, changed candidate every few minutes until the deadline.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`,
`task.yml`, `reference.py`, starter `submission.py`), an unchanged official
evaluator, and a measured reference baseline for your GPU, provided by the
coordinator. Your job is to produce a `submission.py` implementing
`custom_kernel(data)` that is correct and faster than that baseline. You have
**one continuous 3600-second deadline** for all your work. Read this Skill
fully before starting; keep it open as a checklist.

The objective rewards **both** early improvements and the final latency
(log-latency endpoint with linear time weighting). In observed one-hour runs
of this task family, executors that reached their first passing improvement
around 20+ minutes lost substantial score even when the final number was
good, and an executor that stopped scoring after a single early success lost
more than the ones whose final latency was worse. Your timeline targets:
**scoring infra validated by ~10 min; first correct improvement on the board
by ~15–20 min; from then on, one scored, *changed* candidate every ~10–15
minutes until the deadline.**

## The cadence budget (the single most common failure mode)

A full scoring pass (test → benchmark → leaderboard) costs **~2.5–3 minutes
of wall clock** on this family (measured: 151 s per pass). Your hour
therefore holds **on the order of 10–15 scoring slots** after the first
improvement. Treat slots as the scarce resource and never let one go unused:

- **Never end the window with unspent slots.** In an observed run the
  executor made exactly one scored attempt (completing at t=1351 s) and then
  spent the remaining ~37 minutes implementing and locally testing a
  better algorithm without ever scoring it — final accepted latency 10.2 ms
  was only found by the post-hoc acceptance harness, and the run scored far
  worse than a sibling run whose *final* latency was 4× worse but which
  scored four improving attempts. The scored curve, not your local
  measurements, is the objective.
- **A locally measured improvement counts for nothing until it is scored.**
  Local timing is for triage between candidate ideas; the leaderboard
  receipt is the only number that exists. When a candidate passes local
  checks, score it — do not accumulate unscored improvements.
- **Overlap work with scoring.** While a scoring pass runs (~2.5–3 min),
  prepare the next candidate: write it, reason about its numerics, or set up
  the next sweep value. Never sit idle, and never serialize
  reading/thinking after a scoring run that you could have done during it.
- **Bank improvements incrementally.** Score a small improvement as soon as
  it exists, even if a bigger one is half-built. A banked 2× improvement
  plus a later 10× beats a planned 10× that lands (or fails) once at the
  end.
- **Keep a visible clock and slot ledger.** From the first scored
  improvement on, know at all times: minutes remaining, ~minutes per scoring
  pass on your card (measure it once), and how many changed candidates you
  still intend to score. If the ledger shows idle slots, the next action is
  a scored candidate, not more local iteration.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference
  semantics, dtype, shape, and the write-into-provided-output convention if
  the starter uses one. Never modify the oracle, test cases,
  evaluator-visible backend flags, or global state; never cache
  input-specific answers; never move work out of the measured call; never
  create additional execution queues to evade timing. Legitimate one-time
  compilation and reusable scratch memory are allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow"/"queue0"; avoid that
  spelling entirely.
- **Scoring pipeline:** the scorer runs tests → benchmark → leaderboard mode
  (CUDA events, L2 cleared, **seeded inputs regenerated every timing
  iteration**, correctness rechecked). Only a fully passing leaderboard run
  yields a score: the ranked latency in µs. The ranked spec is the **last
  row of `benchmarks`** in `task.yml`. Local seeds are probes, not the
  secret workload — be correct for the whole declared input family.
- **The measured call sees fresh inputs every iteration.** Input and weight
  tensors are regenerated per timing iteration. Consequences: (a) any cache
  keyed on input *values* (e.g. a weight-derived spectrum or plan) never
  hits during scoring — design the fast path to rebuild weight-derived
  transforms *inside* the measured call, cheaply, and cache only
  *shape-keyed* scratch; (b) do not spend tuning effort on the "cached
  weights" code path — observed runs measured 3.3 ms cached vs 5.4 ms
  fresh-weights on the same code, and only the fresh-weights number is real.
- **Reference baseline:** the coordinator measured the reference on your
  card before your window; treat that number as your t=0 value and the
  target to beat. Do not re-measure or repeatedly profile the unchanged
  reference.
- **Timing of your work:** only your total 3600s deadline is enforced.
  There are no per-command or per-profiler time caps; budget commands
  yourself by wall-clock value.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient and validate (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs),
   `reference.py` (**exact semantics and numerics context** — note whether the
   reference runs under a deterministic/TF32-off context, and the tolerance),
   and the starter. Note the *whole declared input family* from the
   description text (e.g. even sizes, batch may be 1).
2. **Do not submit the starter as a scored candidate.** In observed runs the
   starter failed the oracle outright: it left TF32 at its default while the
   reference ran TF32-off deterministic, so its output mismatched and the
   scored attempt was wasted (~10–20 min of window in one run). Instead:
3. **Write a trivially correct baseline candidate** (e.g. the reference
   computation, with TF32 pinned off at import if the reference does so) and
   **verify it locally against the reference oracle** on 2–3 declared shapes
   *before* the first scored run:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-001.json`
   (repeat 1 is fixed by protocol; do not change it). This validates your
   environment, the scoring command, and your numerics match in one step —
   and **measures your per-pass scoring cost**, which sets your slot ledger.
   Only then start optimizing.
4. Record GPU identity (the scorer receipt's `environment` field) for your
   report.

## Phase 1 — First improvement fast (target: passing + beating baseline by ~15–25% of the window)

Decision order for the first fast candidate — pick by expected
(benefit × probability) / cost, measured against the reference's cost profile:

- **Understand why the reference is slow before choosing a weapon.** If the
  reference runs under a deterministic/TF32-off context, the plain library
  path with normal (non-deterministic) fp32 settings may already be much
  faster while staying within tolerance — a near-free first win. Check
  numerics headroom (see below) before relying on it.
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernel K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost is ~independent of K (see
  [references/conv2d-fft-example.md](references/conv2d-fft-example.md)). For
  K ≥ 16 and moderate C the FFT route wins by orders of magnitude; for small
  K (≤ 4–8) it usually loses to the library. In observed runs on exactly this
  family, executors converged on overlap-save FFT and beat the reference by
  hundreds× — the regime check is worth doing first.
- **Do not chase custom CUDA/Triton first.** Highest implementation and
  debugging cost; reserve for after a correct fast baseline exists and
  profiling shows the library ops themselves are the bottleneck.

**Numerics headroom rule (before any precision-reducing idea):** compute the
worst-case error/tolerance ratio `max|err| / (atol + rtol·|ref|)` on the
ranked shape for the proposed numeric route, against the reference oracle,
*before* implementing it fully. In observed runs, TF32 looked like an
82,000× win on paper but measured error ratio 432 against tolerance 1e-3 —
correctness-fatal, and multi-term TF32 splits did not save it. The chosen FFT
route had worst ratio 0.74 with margin on every declared shape. Prefer
algorithms whose error is the same order as the oracle's own fp32 rounding.

**Guard every fast path:** check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation on any mismatch — and also on any unexpected exception inside
the fast path. A fast path for the ranked family plus a correct general path
is a valid, safe submission shape. Fast-path selection must not depend on
input *values* (only shapes), or the guard becomes an input-specific cache.

## Phase 2 — Iterate on a fixed cadence until the deadline

**Each iteration is one scored slot.** Target one scoring pass every
~10–15 minutes at most; if more than ~15 minutes pass without a scoring
pass in flight or running, you are off cadence — cut the current local
effort short and score what you have (if correct), or score the next
smallest parameter change.

Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because the tensor is
   non-contiguous after permute; using the NCHW-native layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file. While the idea is larger,
   identify its first scoreable increment and score that increment instead
   of waiting for the whole design.
3. **Verify correctness cheaply first** — the scorer runs all tests before
   timing, so a failed test is an early cheap signal. Diagnose by the
   mechanism the algorithm relies on (FFT circular contamination →
   overlap-save tail trimming; tolerance → transform-size error growth).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not hope: single-run latencies carry
   noise; treat < ~5% deltas as ties and keep the simpler candidate.
5. **Never submit identical code twice.** Observed runs wasted ~40 s scored
   slots resubmitting unchanged code. Score only changed code. If you
   believe a delta was noise, the response is a *different* candidate or a
   parameter change, never a resubmission.
6. **Update the ledger and the plan**: minutes left, slots left, next two
   intended candidates. If a family of ideas is exhausted or clearly
   losing, switch family (algorithm / layout / precision within tolerance /
   schedule / implementation technology), don't over-polish one point.

Where the remaining slots usually go, in expected-value order:

- **Cut work inside the measured call given fresh weights every iteration.**
  Rebuild weight-derived transforms as cheaply as possible (e.g. two 1-D
  FFTs instead of one 2-D; avoid transposes; fold the flip into the
  padding).
- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per *shape* (legal reusable buffers keyed by shape):
  padded buffers, block index arithmetic, output stitching templates.
- **Layout choices are measured facts, not taste.** In observed runs,
  channels-last block layout cost ~2.4 ms extra transpose vs NCHW-native on
  the same algorithm; nobody could have predicted it without measuring.
- **Tune instance parameters by measurement.** Transform/tile/block sizes
  moved latency 10–45% in observed sweeps. Once a correct fast path exists,
  sweep a few values of any parameter that plausibly moves ≥ 10%, with a
  safe heuristic default (e.g. next 2^a·3^b·5^c ≥ 2K−1) for untuned
  shapes. A parameter sweep is also the cheapest filler slot when a big
  redesign is not ready: it is always a changed, correct, scoreable
  candidate.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Making only one scored attempt all hour, or leaving large stretches of the
  window with no scoring pass in flight (see the cadence budget).
- Submitting the unchanged starter or unverified code as a scored candidate.
- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers (see the no-duplicate-submission rule).
- Profiling with hand-rolled timing loops for accept/reject decisions (fine
  for coarse A/B triage only).
- Letting a compile failure fall back silently and reporting the fallback's
  speed as the optimization's speed — always check which path executed.
- Spending the last minutes on a risky rewrite. Reserve the actually needed
  time for one final full verification of your chosen snapshot; if time
  remains, produce small *changed* candidates.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further
  optimization exists.** In observed runs the winning snapshot landed in the
  final minutes. Continue proposing, implementing, and **scoring** candidates
  until the 3600-second deadline. If out of ideas, revisit: parameter sweeps
  you skipped, alternative algorithms at other points of the shape family,
  correctness-guard tightening, or a cleaner implementation of the current
  winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer
  behavior, the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct
  convolution, with the shared mechanism (not answers) explained.

````

## with_example / S04

### 01_with_example/S04/gpu-kernel-opt/references/conv2d-fft-example.md

[原文件](01_with_example/S04/gpu-kernel-opt/references/conv2d-fft-example.md)

````markdown
# Worked conditional decision: FFT-based Conv2D vs direct convolution

This reference explains a *decision rule and its mechanism*, derived from one
example solution on the Conv2D task family. It is not a universal answer: the
rule tells you how to choose, and how to verify the choice on your card.

## The cost comparison

For a batch B, C in/out channels, input S×S, square kernel K (stride 1, no
padding), valid output (S−K+1)²:

- **Direct** (cuDNN or hand-rolled): ~ B·C²·(S−K+1)²·K² multiply-adds. Cost
  grows with K², so large kernels are quadratically expensive.
- **FFT (overlap-save blocks)**: with transform size T ≥ K (commonly the next
  power of two ≥ K, often 64 covers K ≤ 32 nicely), each T×T block costs
  O(C·T² log T) for the forward real FFT and the spectral mixing over
  frequency bins costs ~ T²·C² per block-position-group (batched as one
  `bmm` contracting channels). Cost is nearly **independent of K** once
  T is fixed.

Rule of thumb to *test*, not to assume: for K ≥ 16 and moderate C, the FFT
route wins substantially; for K ≤ 4 it usually loses to cuDNN. In between,
measure. The crossover depends on GPU FFT throughput, C, and S — that is
exactly why the submission must guard the fast path and fall back to
`F.conv2d` for shapes outside the regime you verified.

## Mechanism notes that make an FFT Conv2D correct

These are the standard traps; each is a correctness requirement, not a tuning
choice:

1. **Cross-correlation vs convolution.** `F.conv2d` cross-correlates; the
   frequency-domain product computes circular convolution. Flip the kernel
   spatially (both axes) before transforming.
2. **Circular contamination.** A T×T circular convolution of a T×T block with
   a K×T-spectrum yields only T−K+1 valid samples per axis: the first K−1
   are wrap-around contaminated. Use overlapping blocks advancing by
   T−K+1 (overlap-save) and keep only the valid tail of each block.
3. **Real FFT layout.** `rfft2` of a T×T real block gives T×(T/2+1) complex
   values. Contract over channels per frequency bin with a batched matrix
   multiply — arrange the frequency axes as the batch dimension so the
   contraction is one `bmm`, not a Python loop over bins.
4. **Precision.** FFT introduces error growing with T and magnitude; the task
   tolerance (here rtol/atol 1e-3 vs the fp32 reference) is met with fp32
   transforms for moderate T, but this is an empirical property — the tests
   must confirm it, and larger transforms or accumulation over many blocks
   can push a marginal implementation over tolerance. If tests fail only on
   tolerance, suspect the transform path, not the indexing.
5. **Layout.** Batched FFT libraries want transform axes contiguous-last.
   Permute/block so the transform is one batched call over natural layout;
   stray `.contiguous()` copies after permutes are a major avoidable cost —
   and the fix (reordering the unfold/permute chain) can matter as much as
   the algorithm choice itself.

## What to tune by measurement

- Transform size T (next power of two ≥ K vs larger: fewer, bigger blocks vs
  more, smaller ones).
- Whether to loop over batch or fold batch into the block batch dimension.
- Where padding/block-unfold happens (one padded copy per call is unavoidable
  in principle; extra intermediate copies are not).

Each of these is a small, measurable change — sweep a couple of values with
the official scorer rather than reasoning to a single "best" value.

## Generalization boundary

This worked example justifies: "for large-K Conv2D, an FFT route is a leading
hypothesis worth prototyping early, behind a guard that falls back to
`F.conv2d`". It does **not** justify "always use FFT", nor any specific
constant (T=64, thresholds) as universal — those were instance parameters of
one verified solution on one GPU family and one shape set. On a new task in
this family, redo the cost comparison with the actual ranked spec.

````

### 01_with_example/S04/gpu-kernel-opt/references/evaluation.md

[原文件](01_with_example/S04/gpu-kernel-opt/references/evaluation.md)

````markdown
# Scoring and measurement details

## The scorer pipeline

`tools/bench.py` is a strict wrapper around the official snapshot scorer
(`scorer/gpumode_scorer/`). For one `--repeat` it performs:

1. **Static precheck** of the submission: UTF-8, non-empty, ≤ 1,000,000 bytes,
   allowed extension, no case-insensitive `stream` substring anywhere in the
   file. Any violation aborts before any timing.
2. **Episode input hash verification** — all `episode.json` files must be
   unmodified. Do not touch `ref/`, `scorer/`, `episode.json`, `task.yml`,
   etc.
3. **`test` stage**: all rows of `tests` in `task.yml`, compared to the
   reference oracle with the task's tolerance.
4. **`benchmark` stage**: benchmark rows, timed.
5. **`leaderboard` stage**: the ranked spec (last `benchmarks` row),
   CUDA-event timing with L2 cleared between passes, seeded inputs
   regenerated, correctness rechecked in leaderboard mode.

Only if every stage passes is a score extracted: `benchmark.0.mean` (ns)
converted to µs. The wrapper refuses partial pipelines, NaNs, and `--all`
modes. A failed run writes a JSON receipt with the failure stage — read it;
it is your cheapest diagnostic.

## The command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

- `--output` must not already exist; use a new evidence path per run.
- The current protocol fixes `--repeat 1` (one full scoring pass per
  candidate). Do not change it.
- The scorer driver sets CUDA visibility from `--device`; on the executor host
  the coordinator assigns the GPU, so do not override it.
- `--secret-seed` exists for probe experiments; the real ranked seed is the
  task's own — never assume your probe seed is the scored one.

## Reading the receipt

`status` must be `"passed"`. `median_us` (equal to the single sample under
repeat 1) is the candidate's latency. `runs[i].stages` shows per-stage check
status; a `test` stage failure lists which spec failed — match it against
your guard conditions. `environment` records torch/CUDA/cudnn/triton
versions and `nvidia-smi` output — include these when reporting results, and
use them to sanity-check that you are on the assigned GPU.

## Measurement hygiene

- Single-run latencies are noisy (clocks, thermals, contention). Treat
  differences under ~5% as ties; keep the simpler candidate on ties.
- The L2-clear and input regeneration in leaderboard mode mean cross-candidate
  input caching gains nothing — every call must compute the answer for the
  input it is given.
- For coarse triage between two candidates you may time a few calls yourself
  with `torch.cuda.Event`, but accept/reject decisions come from the official
  command only.

````

### 01_with_example/S04/gpu-kernel-opt/SKILL.md

[原文件](01_with_example/S04/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured reference within a continuous 3600-second search window; validate scoring infra and numerics first, land a correct improvement early, then keep a steady cadence of one measured, changed candidate every few minutes until the deadline.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`,
`task.yml`, `reference.py`, starter `submission.py`), an unchanged official
evaluator, and a measured reference baseline for your GPU, provided by the
coordinator. Your job is to produce a `submission.py` implementing
`custom_kernel(data)` that is correct and faster than that baseline. You have
**one continuous 3600-second deadline** for all your work. Read this Skill
fully before starting; keep it open as a checklist.

The objective rewards **both** early improvements and the final latency
(log-latency endpoint with linear time weighting). In observed one-hour runs
of this task family, executors that reached their first passing improvement
around 20+ minutes lost substantial score even when the final number was
good, and an executor that stopped scoring after a single early success lost
more than ones whose final latency was worse. Your timeline targets:
**scoring infra validated by ~10 min; first correct improvement on the board
by ~10–15 min; from then on, one scored, *changed* candidate every ~10–15
minutes until the deadline.** A well-paced run in this family scored
at t≈695 s, 1070 s, 1794 s, 2671 s and 3530 s (five improving attempts,
final ≈ 470–560× over baseline) — that cadence, not the raw final number,
produced the best observed objective.

## The cadence budget (the single most common failure mode)

A full scoring pass (test → benchmark → leaderboard) costs **~40 s to ~3
minutes of wall clock** on this family depending on candidate speed (a fast
candidate passes in ~40–50 s; a slow first candidate costs ~2.5–3 min).
Your hour therefore holds **well over 10 scoring slots** after the first
improvement. Treat slots as the scarce resource and never let one go unused:

- **Never end the window with unspent slots.** In observed runs the executor
  made exactly one scored attempt (completing at t=1351 s) and then
  spent the remaining ~37 minutes implementing and locally testing a
  better algorithm without ever scoring it — the run scored far worse than
  a sibling run whose *final* latency was 4× worse but which scored four
  improving attempts. The scored curve, not your local measurements, is
  the objective.
- **A locally measured improvement counts for nothing until it is scored.**
  Local timing is for triage between candidate ideas; the leaderboard
  receipt is the only number that exists. When a candidate passes local
  checks, score it — do not accumulate unscored improvements.
- **Overlap work with scoring.** While a scoring pass runs (under a minute
  once candidates are fast), prepare the next candidate: write it, reason
  about its numerics, or set up the next sweep value. Never sit idle, and
  never serialize reading/thinking after a scoring run that you could have
  done during it.
- **Bank improvements incrementally.** Score a small improvement as soon as
  it exists, even if a bigger one is half-built. A banked 2× improvement
  plus a later 10× beats a planned 10× that lands (or fails) once at the
  end.
- **Keep a visible clock and slot ledger.** From the first scored
  improvement on, know at all times: minutes remaining, ~minutes per
  scoring pass on your card (measure it once), and how many changed
  candidates you still intend to score. If the ledger shows idle slots,
  the next action is a scored candidate, not more local iteration.

## Do not open with a long private prototyping phase

The mirror image of the idle-tail failure is the **idle head**: in an
observed run the executor's first scored attempt only *started* at
t=1224 s — it spent the first ~20 minutes prototyping and locally timing
before touching the scorer — and finished with a far worse objective
(-5.07) than a sibling (-5.43) whose first improvement landed at t=695 s
despite a *slower* start on the algorithm (1.16 ms first attempt vs 6.4 ms
in the slow-opening sibling). Early in the window:

- The first scored candidate does **not** need to be your best idea. It
  needs to be correct and any amount faster than the reference. In the
  observed slow-opening run the very first scored attempt already achieved
  6.35 ms vs the 2935 ms baseline (≈ 460×) — the algorithm was never the
  problem; deferring contact with the scorer was.
- **Get the scoring pipeline itself running within the first ~10 minutes**
  with a trivially correct candidate, then score the first real
  improvement as soon as it passes local checks — target under 15 minutes.
- A locally good but unscored prototype at t=20 min is worth less to the
  objective than a scored 2× improvement at t=12 min plus iteration from
  there. Linear time weighting makes the whole first quarter of the window
  count at full weight.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference
  semantics, dtype, shape, and the write-into-provided-output convention if
  the starter uses one. Never modify the oracle, test cases,
  evaluator-visible backend flags, or global state; never cache
  input-specific answers; never move work out of the measured call; never
  create additional execution queues to evade timing. Legitimate one-time
  compilation and reusable scratch memory are allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow"/"queue0"; avoid that
  spelling entirely.
- **Scoring pipeline:** the scorer runs tests → benchmark → leaderboard mode
  (CUDA events, L2 cleared, **seeded inputs regenerated every timing
  iteration**, correctness rechecked). Only a fully passing leaderboard run
  yields a score: the ranked latency in µs. The ranked spec is the **last
  row of `benchmarks`** in `task.yml`. Local seeds are probes, not the
  secret workload — be correct for the whole declared input family.
- **The measured call sees fresh inputs every iteration.** Input and weight
  tensors are regenerated per timing iteration. Consequences: (a) any cache
  keyed on input *values* (e.g. a weight-derived spectrum or plan) never
  hits during scoring — design the fast path to rebuild weight-derived
  transforms *inside* the measured call, cheaply, and cache only
  *shape-keyed* scratch; (b) do not spend tuning effort on the "cached
  weights" code path — observed runs measured 3.3 ms cached vs 5.4 ms
  fresh-weights on the same code, and only the fresh-weights number is real.
- **Reference baseline:** the coordinator measured the reference on your
  card before your window; treat that number as your t=0 value and the
  target to beat. Do not re-measure or repeatedly profile the unchanged
  reference.
- **Timing of your work:** only your total 3600s deadline is enforced.
  There are no per-command or per-profiler time caps; budget commands
  yourself by wall-clock value.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient and validate (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs),
   `reference.py` (**exact semantics and numerics context** — note whether the
   reference runs under a deterministic/TF32-off context, and the tolerance),
   and the starter. Note the *whole declared input family* from the
   description text (e.g. even sizes, batch may be 1).
2. **Do not submit the starter as a scored candidate.** In observed runs the
   starter failed the oracle outright: it left TF32 at its default while the
   reference ran TF32-off deterministic, so its output mismatched and the
   scored attempt was wasted (~10–20 min of window in one run). Instead:
3. **Write a trivially correct baseline candidate** (e.g. the reference
   computation, with TF32 pinned off at import if the reference does so) and
   **verify it locally against the reference oracle** on 2–3 declared shapes
   *before* the first scored run:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-001.json`
   (repeat 1 is fixed by protocol; do not change it). This validates your
   environment, the scoring command, and your numerics match in one step —
   and **measures your per-pass scoring cost**, which sets your slot ledger.
   Only then start optimizing.
4. Record GPU identity (the scorer receipt's `environment` field) for your
   report.

## Phase 1 — First improvement fast (target: passing + beating baseline by ~10–25% of the window)

Decision order for the first fast candidate — pick by expected
(benefit × probability) / cost, measured against the reference's cost profile:

- **Understand why the reference is slow before choosing a weapon.** If the
  reference runs under a deterministic/TF32-off context, the plain library
  path with normal (non-deterministic) fp32 settings may already be much
  faster while staying within tolerance — a near-free first win. Check
  numerics headroom (see below) before relying on it.
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernel K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost is ~independent of K (see
  [references/conv2d-fft-example.md](references/conv2d-fft-example.md)). For
  K ≥ 16 and moderate C the FFT route wins by orders of magnitude; for small
  K (≤ 4–8) it usually loses to the library. In observed runs on exactly this
  family, executors converged on overlap-save FFT and beat the reference by
  hundreds× — the regime check is worth doing first.
- **Do not chase custom CUDA/Triton first.** Highest implementation and
  debugging cost; reserve for after a correct fast baseline exists and
  profiling shows the library ops themselves are the bottleneck.

**Numerics headroom rule (before any precision-reducing idea):** compute the
worst-case error/tolerance ratio `max|err| / (atol + rtol·|ref|)` on the
ranked shape for the proposed numeric route, against the reference oracle,
*before* implementing it fully. In observed runs, TF32 looked like an
82,000× win on paper but measured error ratio 432 against tolerance 1e-3 —
correctness-fatal, and multi-term TF32 splits did not save it. The chosen FFT
route had worst ratio 0.74 with margin on every declared shape. Prefer
algorithms whose error is the same order as the oracle's own fp32 rounding.

**Guard every fast path:** check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation on any mismatch — and also on any unexpected exception inside
the fast path. A fast path for the ranked family plus a correct general path
is a valid, safe submission shape. Fast-path selection must not depend on
input *values* (only shapes), or the guard becomes an input-specific cache.

## Phase 2 — Iterate on a fixed cadence until the deadline

**Each iteration is one scored slot.** Target one scoring pass every
~10–15 minutes at most; if more than ~15 minutes pass without a scoring
pass in flight or running, you are off cadence — cut the current local
effort short and score what you have (if correct), or score the next
smallest parameter change.

Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because the tensor is
   non-contiguous after permute; using the NCHW-native layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file. While the idea is larger,
   identify its first scoreable increment and score that increment instead
   of waiting for the whole design.
3. **Verify correctness cheaply first** — the scorer runs all tests before
   timing, so a failed test is an early cheap signal. Diagnose by the
   mechanism the algorithm relies on (FFT circular contamination →
   overlap-save tail trimming; tolerance → transform-size error growth).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not hope: single-run latencies carry
   noise; treat < ~5% deltas as ties and keep the simpler candidate.
5. **Never submit identical code twice.** Observed runs wasted ~40 s scored
   slots resubmitting unchanged code. Score only changed code. If you
   believe a delta was noise, the response is a *different* candidate or a
   parameter change, never a resubmission.
6. **Update the ledger and the plan**: minutes left, slots left, next two
   intended candidates. If a family of ideas is exhausted or clearly
   losing, switch family (algorithm / layout / precision within tolerance /
   schedule / implementation technology), don't over-polish one point.

Where the remaining slots usually go, in expected-value order:

- **Cut work inside the measured call given fresh weights every iteration.**
  Rebuild weight-derived transforms as cheaply as possible (e.g. two 1-D
  FFTs instead of one 2-D; avoid transposes; fold the flip into the
  padding).
- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per *shape* (legal reusable buffers keyed by shape):
  padded buffers, block index arithmetic, output stitching templates.
- **Layout choices are measured facts, not taste.** In observed runs,
  channels-last block layout cost ~2.4 ms extra transpose vs NCHW-native on
  the same algorithm; nobody could have predicted it without measuring.
- **Tune instance parameters by measurement.** Transform/tile/block sizes
  moved latency 10–45% in observed sweeps. Once a correct fast path exists,
  sweep a few values of any parameter that plausibly moves ≥ 10%, with a
  safe heuristic default (e.g. next 2^a·3^b·5^c ≥ 2K−1) for untuned
  shapes. A parameter sweep is also the cheapest filler slot when a big
  redesign is not ready: it is always a changed, correct, scoreable
  candidate.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Opening the window with ~20 minutes of unscored local prototyping before
  the first scored attempt, or leaving large stretches of the window with
  no scoring pass in flight (see the cadence budget and the idle-head
  section above).
- Making only one or two scored attempts all hour. In an observed run with
  exactly two passing attempts (t=1264 s and t=2658 s), the stretches
  t=0–1224 s and t=1264–2612 s contained no scoring activity; the same
  algorithm family scored five times by a sibling produced a better
  objective.
- Submitting the unchanged starter or unverified code as a scored candidate.
- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers (see the no-duplicate-submission rule).
- Profiling with hand-rolled timing loops for accept/reject decisions (fine
  for coarse A/B triage only).
- Letting a compile failure fall back silently and reporting the fallback's
  speed as the optimization's speed — always check which path executed.
- Spending the last minutes on a risky rewrite. Reserve the actually needed
  time for one final full verification of your chosen snapshot; if time
  remains, produce small *changed* candidates.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further
  optimization exists.** In observed runs the winning snapshot landed in
  the final minutes. Continue proposing, implementing, and **scoring** candidates
  until the 3600-second deadline. If out of ideas, revisit: parameter sweeps
  you skipped, alternative algorithms at other points of the shape family,
  correctness-guard tightening, or a cleaner implementation of the current
  winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer
  behavior, the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct
  convolution, with the shared mechanism (not answers) explained.

````

## with_example / S05

### 01_with_example/S05/gpu-kernel-opt/references/conv2d-fft-example.md

[原文件](01_with_example/S05/gpu-kernel-opt/references/conv2d-fft-example.md)

````markdown
# Worked conditional decision: FFT-based Conv2D vs direct convolution

This reference explains a *decision rule and its mechanism*, derived from one
example solution on the Conv2D task family. It is not a universal answer: the
rule tells you how to choose, and how to verify the choice on your card.

## The cost comparison

For a batch B, C in/out channels, input S×S, square kernel K (stride 1, no
padding), valid output (S−K+1)²:

- **Direct** (cuDNN or hand-rolled): ~ B·C²·(S−K+1)²·K² multiply-adds. Cost
  grows with K², so large kernels are quadratically expensive.
- **FFT (overlap-save blocks)**: with transform size T ≥ K (commonly the next
  power of two ≥ K, often 64 covers K ≤ 32 nicely), each T×T block costs
  O(C·T² log T) for the forward real FFT and the spectral mixing over
  frequency bins costs ~ T²·C² per block-position-group (batched as one
  `bmm` contracting channels). Cost is nearly **independent of K** once
  T is fixed.

Rule of thumb to *test*, not to assume: for K ≥ 16 and moderate C, the FFT
route wins substantially; for K ≤ 4 it usually loses to cuDNN. In between,
measure. The crossover depends on GPU FFT throughput, C, and S — that is
exactly why the submission must guard the fast path and fall back to
`F.conv2d` for shapes outside the regime you verified.

## Mechanism notes that make an FFT Conv2D correct

These are the standard traps; each is a correctness requirement, not a tuning
choice:

1. **Cross-correlation vs convolution.** `F.conv2d` cross-correlates; the
   frequency-domain product computes circular convolution. Flip the kernel
   spatially (both axes) before transforming.
2. **Circular contamination.** A T×T circular convolution of a T×T block with
   a K×T-spectrum yields only T−K+1 valid samples per axis: the first K−1
   are wrap-around contaminated. Use overlapping blocks advancing by
   T−K+1 (overlap-save) and keep only the valid tail of each block.
3. **Real FFT layout.** `rfft2` of a T×T real block gives T×(T/2+1) complex
   values. Contract over channels per frequency bin with a batched matrix
   multiply — arrange the frequency axes as the batch dimension so the
   contraction is one `bmm`, not a Python loop over bins.
4. **Precision.** FFT introduces error growing with T and magnitude; the task
   tolerance (here rtol/atol 1e-3 vs the fp32 reference) is met with fp32
   transforms for moderate T, but this is an empirical property — the tests
   must confirm it, and larger transforms or accumulation over many blocks
   can push a marginal implementation over tolerance. If tests fail only on
   tolerance, suspect the transform path, not the indexing.
5. **Layout.** Batched FFT libraries want transform axes contiguous-last.
   Permute/block so the transform is one batched call over natural layout;
   stray `.contiguous()` copies after permutes are a major avoidable cost —
   and the fix (reordering the unfold/permute chain) can matter as much as
   the algorithm choice itself.

## What to tune by measurement

- Transform size T (next power of two ≥ K vs larger: fewer, bigger blocks vs
  more, smaller ones).
- Whether to loop over batch or fold batch into the block batch dimension.
- Where padding/block-unfold happens (one padded copy per call is unavoidable
  in principle; extra intermediate copies are not).

Each of these is a small, measurable change — sweep a couple of values with
the official scorer rather than reasoning to a single "best" value.

## Generalization boundary

This worked example justifies: "for large-K Conv2D, an FFT route is a leading
hypothesis worth prototyping early, behind a guard that falls back to
`F.conv2d`". It does **not** justify "always use FFT", nor any specific
constant (T=64, thresholds) as universal — those were instance parameters of
one verified solution on one GPU family and one shape set. On a new task in
this family, redo the cost comparison with the actual ranked spec.

````

### 01_with_example/S05/gpu-kernel-opt/references/evaluation.md

[原文件](01_with_example/S05/gpu-kernel-opt/references/evaluation.md)

````markdown
# Scoring and measurement details

## The scorer pipeline

`tools/bench.py` is a strict wrapper around the official snapshot scorer
(`scorer/gpumode_scorer/`). For one `--repeat` it performs:

1. **Static precheck** of the submission: UTF-8, non-empty, ≤ 1,000,000 bytes,
   allowed extension, no case-insensitive `stream` substring anywhere in the
   file. Any violation aborts before any timing.
2. **Episode input hash verification** — all `episode.json` files must be
   unmodified. Do not touch `ref/`, `scorer/`, `episode.json`, `task.yml`,
   etc.
3. **`test` stage**: all rows of `tests` in `task.yml`, compared to the
   reference oracle with the task's tolerance.
4. **`benchmark` stage**: benchmark rows, timed.
5. **`leaderboard` stage**: the ranked spec (last `benchmarks` row),
   CUDA-event timing with L2 cleared between passes, seeded inputs
   regenerated, correctness rechecked in leaderboard mode.

Only if every stage passes is a score extracted: `benchmark.0.mean` (ns)
converted to µs. The wrapper refuses partial pipelines, NaNs, and `--all`
modes. A failed run writes a JSON receipt with the failure stage — read it;
it is your cheapest diagnostic.

## The command

```bash
python tools/bench.py --episode . --submission submission.py --repeat 1 \
  --output results/candidate-NNN.json
```

- `--output` must not already exist; use a new evidence path per run.
- The current protocol fixes `--repeat 1` (one full scoring pass per
  candidate). Do not change it.
- The scorer driver sets CUDA visibility from `--device`; on the executor host
  the coordinator assigns the GPU, so do not override it.
- `--secret-seed` exists for probe experiments; the real ranked seed is the
  task's own — never assume your probe seed is the scored one.

## Reading the receipt

`status` must be `"passed"`. `median_us` (equal to the single sample under
repeat 1) is the candidate's latency. `runs[i].stages` shows per-stage check
status; a `test` stage failure lists which spec failed — match it against
your guard conditions. `environment` records torch/CUDA/cudnn/triton
versions and `nvidia-smi` output — include these when reporting results, and
use them to sanity-check that you are on the assigned GPU.

## Measurement hygiene

- Single-run latencies are noisy (clocks, thermals, contention). Treat
  differences under ~5% as ties; keep the simpler candidate on ties.
- The L2-clear and input regeneration in leaderboard mode mean cross-candidate
  input caching gains nothing — every call must compute the answer for the
  input it is given.
- For coarse triage between two candidates you may time a few calls yourself
  with `torch.cuda.Event`, but accept/reject decisions come from the official
  command only.

````

### 01_with_example/S05/gpu-kernel-opt/SKILL.md

[原文件](01_with_example/S05/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) to beat a same-card measured reference within a continuous 3600-second search window; validate scoring infra and numerics first, land a correct improvement early, then keep a steady cadence of one measured, changed candidate every few minutes until the deadline.
---

# GPU operator optimization (one-hour continuous search)

You are given a public operator contract (`ref/<operator>_py/task.py`,
`task.yml`, `reference.py`, starter `submission.py`), an unchanged official
evaluator, and a measured reference baseline for your GPU, provided by the
coordinator. Your job is to produce a `submission.py` implementing
`custom_kernel(data)` that is correct and faster than that baseline. You have
**one continuous 3600-second deadline** for all your work. Read this Skill
fully before starting; keep it open as a checklist.

The objective rewards **both** early improvements and the final latency
(log-latency endpoint with linear time weighting). In observed one-hour runs
of this task family, executors that reached their first passing improvement
around 20+ minutes lost substantial score even when the final number was
good, and an executor that stopped scoring after a single early success lost
more than ones whose final latency was worse. Your timeline targets:
**scoring infra validated by ~10 min; first correct improvement on the board
by ~10–15 min; from then on, one scored, *changed* candidate every ~10–15
minutes until the deadline.** A well-paced run in this family scored
at t≈695 s, 1070 s, 1794 s, 2671 s and 3530 s (five improving attempts,
final ≈ 470–560× over baseline) — that cadence, not the raw final number,
produced the best observed objective.

## The cadence budget (the single most common failure mode)

A full scoring pass (test → benchmark → leaderboard) costs **~40 s to ~3
minutes of wall clock** on this family depending on candidate speed (a fast
candidate passes in ~40–50 s; a slow first candidate costs ~2.5–3 min).
Your hour therefore holds **well over 10 scoring slots** after the first
improvement. Treat slots as the scarce resource and never let one go unused:

- **Never end the window with unspent slots.** In observed runs the executor
  made exactly one scored attempt (completing at t=1351 s) and then
  spent the remaining ~37 minutes implementing and locally testing a
  better algorithm without ever scoring it — the run scored far worse than
  a sibling run whose *final* latency was 4× worse but which scored four
  improving attempts. The scored curve, not your local measurements, is
  the objective.
- **A locally measured improvement counts for nothing until it is scored.**
  Local timing is for triage between candidate ideas; the leaderboard
  receipt is the only number that exists. When a candidate passes local
  checks, score it — do not accumulate unscored improvements.
- **Overlap work with scoring.** While a scoring pass runs (under a minute
  once candidates are fast), prepare the next candidate: write it, reason
  about its numerics, or set up the next sweep value. Never sit idle, and
  never serialize reading/thinking after a scoring run that you could have
  done during it.
- **Bank improvements incrementally.** Score a small improvement as soon as
  it exists, even if a bigger one is half-built. A banked 2× improvement
  plus a later 10× beats a planned 10× that lands (or fails) once at the
  end.
- **Keep a visible clock and slot ledger.** From the first scored
  improvement on, know at all times: minutes remaining, ~minutes per
  scoring pass on your card (measure it once), and how many changed
  candidates you still intend to score. If the ledger shows idle slots,
  the next action is a scored candidate, not more local iteration.

## The mid-window plateau is where runs die (observed twice)

Getting the first improvement on the board early is necessary but **not
sufficient**. In the most recent observed pair of runs — both of which nailed
the opening (first improvements at t=920 s and t=937 s) — both executors then
fell into the same hole: after the first fast attempt, they spent the entire
middle of the window locally tuning an already-good algorithm, and the second
scored attempt did not start until t=3150 s and t=2641 s respectively
(**~28–37 minutes with zero scoring activity**). The objective gap those
idle stretches opened was larger than anything their final tuning recovered;
both runs finished well behind the five-attempt exemplar pace despite good
final latencies (≈ 5.1–5.2 ms). Rules that follow:

- **After every completed scoring pass, decide the *next* scored candidate
  before doing anything else.** If the next big idea needs more than ~10
  minutes of local work, bank its smallest scoreable increment now (a
  parameter change, a guard tweak, a layout A/B on the existing winner) and
  score that while you build.
- **Once your first fast candidate passes, a parameter sweep is always
  available and always scoreable.** The winner's block/tile/transform size,
  guard thresholds, and layout choices are all one-line changes that produce
  *changed, correct, scoreable* code. In an observed run a T-size sweep
  (T = 56→96) moved latency 5.2–8.6 ms — these sweeps are not busywork.
- **Local timing cannot sharpen a plateau that the scorer's shared-card
  noise (±15–30% run to run) dominates.** If your local A/B deltas are under
  ~10%, scoring is the only measurement that matters; stop polishing locally
  and spend the slot.
- **If > ~15 minutes have passed with no scoring pass completed or in
  flight, you are off cadence — score something changed immediately.**

## Do not open with a long private prototyping phase

The mirror image of the idle-tail failure is the **idle head**: in an
observed run the executor's first scored attempt only *started* at
t=1224 s — it spent the first ~20 minutes prototyping and locally timing
before touching the scorer — and finished with a far worse objective
(-5.07) than a sibling (-5.43) whose first improvement landed at t=695 s
despite a *slower* start on the algorithm (1.16 ms first attempt vs 6.4 ms
in the slow-opening sibling). Early in the window:

- The first scored candidate does **not** need to be your best idea. It
  needs to be correct and any amount faster than the reference. In the
  observed slow-opening run the very first scored attempt already achieved
  6.35 ms vs the 2935 ms baseline (≈ 460×) — the algorithm was never the
  problem; deferring contact with the scorer was.
- **Get the scoring pipeline itself running within the first ~10 minutes**
  with a trivially correct candidate, then score the first real
  improvement as soon as it passes local checks — target under 15 minutes.
- A locally good but unscored prototype at t=20 min is worth less to the
  objective than a scored 2× improvement at t=12 min plus iteration from
  there. Linear time weighting makes the whole first quarter of the window
  count at full weight.

## Endgame: the deadline cuts both ways

The window does not end at "enough time for one more pass" — it ends when
the attempt *completes*. In an observed run the executor started a scoring
pass at t=3501 s; the evaluator was still running at t=3600 s, the attempt
was recorded as failed (`evaluator did not finish`), and the run's last
~100 s of preparation were wasted. Also, its *second* attempt of the hour
had regressed to 262 ms — an unscored-risk change submitted with too few
slots left to recover from a bad reading.

- **Treat t ≈ 3400 s as the last safe start for a scoring pass** on this
  family (a fast candidate's pass is 40–90 s; leave margin for a slow
  stage). After that, do not launch a pass you cannot finish; prefer small,
  certain changes over speculative ones as the deadline approaches.
- **An attempt that cannot complete still costs the wall clock it
  consumed.** Check the clock immediately before invoking the scorer, not
  after.
- **Late-window submissions should be the safest variants** (guard tweaks,
  parameter points near the measured optimum), not unproven rewrites: a
  failed or regressed final attempt cannot be recovered once slots run out.
- **The last fully-passing snapshot is what counts.** Never let the working
  `submission.py` hold an unverified experimental state at the deadline;
  experiment on copies, keep the root file at the current best.

## Ground rules (from the public contract)

- **Correctness and the evaluator are untouchable.** Match reference
  semantics, dtype, shape, and the write-into-provided-output convention if
  the starter uses one. Never modify the oracle, test cases,
  evaluator-visible backend flags, or global state; never cache
  input-specific answers; never move work out of the measured call; never
  create additional execution queues to evade timing. Legitimate one-time
  compilation and reusable scratch memory are allowed.
- **Static snapshot constraints:** `submission.py`, UTF-8, non-empty, under
  1,000,000 bytes, and the submission text must NOT contain the
  case-insensitive substring `stream` — anywhere, including comments,
  identifiers, and strings. Choose names like "flow"/"queue0"; avoid that
  spelling entirely.
- **Scoring pipeline:** the scorer runs tests → benchmark → leaderboard mode
  (CUDA events, L2 cleared, **seeded inputs regenerated every timing
  iteration**, correctness rechecked). Only a fully passing leaderboard run
  yields a score: the ranked latency in µs. The ranked spec is the **last
  row of `benchmarks`** in `task.yml`. Local seeds are probes, not the
  secret workload — be correct for the whole declared input family.
- **The measured call sees fresh inputs every iteration.** Input and weight
  tensors are regenerated per timing iteration. Consequences: (a) any cache
  keyed on input *values* (e.g. a weight-derived spectrum or plan) never
  hits during scoring — design the fast path to rebuild weight-derived
  transforms *inside* the measured call, cheaply, and cache only
  *shape-keyed* scratch; (b) do not spend tuning effort on the "cached
  weights" code path — observed runs measured 3.3 ms cached vs 5.4 ms
  fresh-weights on the same code, and only the fresh-weights number is real.
- **Reference baseline:** the coordinator measured the reference on your
  card before your window; treat that number as your t=0 value and the
  target to beat. Do not re-measure or repeatedly profile the unchanged
  reference.
- **Timing of your work:** only your total 3600s deadline is enforced.
  There are no per-command or per-profiler time caps; budget commands
  yourself by wall-clock value.
- **You run alone.** Concurrent executors on other GPUs cannot share code,
  context, or results with you. Your comparisons are against your own
  same-card baseline.

## Phase 0 — Orient and validate (target ≤ 10 minutes)

1. Read `task.py` (input/output types), `task.yml` (tests + benchmark specs),
   `reference.py` (**exact semantics and numerics context** — note whether the
   reference runs under a deterministic/TF32-off context, and the tolerance),
   and the starter. Note the *whole declared input family* from the
   description text (e.g. even sizes, batch may be 1).
2. **Do not submit the starter as a scored candidate.** In observed runs the
   starter failed the oracle outright: it left TF32 at its default while the
   reference ran TF32-off deterministic, so its output mismatched and the
   scored attempt was wasted (~10–20 min of window in one run). Instead:
3. **Write a trivially correct baseline candidate** (e.g. the reference
   computation, with TF32 pinned off at import if the reference does so) and
   **verify it locally against the reference oracle** on 2–3 declared shapes
   *before* the first scored run:
   `python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-001.json`
   (repeat 1 is fixed by protocol; do not change it). This validates your
   environment, the scoring command, and your numerics match in one step —
   and **measures your per-pass scoring cost**, which sets your slot ledger.
   Only then start optimizing.
4. Record GPU identity (the scorer receipt's `environment` field) for your
   report.

## Phase 1 — First improvement fast (target: passing + beating baseline by ~10–25% of the window)

Decision order for the first fast candidate — pick by expected
(benefit × probability) / cost, measured against the reference's cost profile:

- **Understand why the reference is slow before choosing a weapon.** If the
  reference runs under a deterministic/TF32-off context, the plain library
  path with normal (non-deterministic) fp32 settings may already be much
  faster while staying within tolerance — a near-free first win. Check
  numerics headroom (see below) before relying on it. (In one observed run
  this free win did *not* materialize — same latency with flags changed —
  so treat it as a cheap hypothesis to test, not a promise.)
- **Check the transformational-algorithm regime.** Estimate arithmetic cost of
  the direct algorithm vs an asymptotically better one for the ranked shapes.
  Conv2D with square kernel K and channels C on input S×S: direct cost
  ~ B·C²·(S−K+1)²·K²; FFT-based cost is ~independent of K (see
  [references/conv2d-fft-example.md](references/conv2d-fft-example.md)). For
  K ≥ 16 and moderate C the FFT route wins by orders of magnitude; for small
  K (≤ 4–8) it usually loses to the library. In observed runs on exactly this
  family, executors converged on overlap-save FFT and beat the reference by
  hundreds× — the regime check is worth doing first.
- **Do not chase custom CUDA/Triton first.** Highest implementation and
  debugging cost; reserve for after a correct fast baseline exists and
  profiling shows the library ops themselves are the bottleneck.

**Numerics headroom rule (before any precision-reducing idea):** compute the
worst-case error/tolerance ratio `max|err| / (atol + rtol·|ref|)` on the
ranked shape for the proposed numeric route, against the reference oracle,
*before* implementing it fully. In observed runs, TF32 looked like an
82,000× win on paper but measured error ratio 432 against tolerance 1e-3 —
correctness-fatal, and multi-term TF32 splits did not save it. The chosen FFT
route had worst ratio 0.74 with margin on every declared shape. Prefer
algorithms whose error is the same order as the oracle's own fp32 rounding.

**Guard every fast path:** check input assumptions (CUDA, dtype,
contiguity, dims, shape relations) and fall back to the plain reference
computation on any mismatch — and also on any unexpected exception inside
the fast path. A fast path for the ranked family plus a correct general path
is a valid, safe submission shape. Fast-path selection must not depend on
input *values* (only shapes), or the guard becomes an input-specific cache.

## Phase 2 — Iterate on a fixed cadence until the deadline

**Each iteration is one scored slot.** Target one scoring pass every
~10–15 minutes at most; if more than ~15 minutes pass without a scoring
pass in flight or running, you are off cadence — cut the current local
effort short and score what you have (if correct), or score the next
smallest parameter change.

Each iteration:

1. **State a falsifiable hypothesis** grounded in a cost model or profile:
   "layout copies between stages cost ~X µs because the tensor is
   non-contiguous after permute; using the NCHW-native layout removes them."
2. **Implement the smallest change that tests it.** Keep the previous best
   file untouched; work on a new candidate file. While the idea is larger,
   identify its first scoreable increment and score that increment instead of
   waiting for the whole design.
3. **Verify correctness cheaply first** — the scorer runs all tests before
   timing, so a failed test is an early cheap signal. Diagnose by the
   mechanism the algorithm relies on (FFT circular contamination →
   overlap-save tail trimming; tolerance → transform-size error growth).
4. **Score with the official command.** Only a full passing run counts.
   Compare against your current best, not hope: single-run latencies carry
   noise; treat < ~5% deltas as ties and keep the simpler candidate.
5. **Never submit identical code twice.** Observed runs wasted ~40 s scored
   slots resubmitting unchanged code. Score only changed code. If you
   believe a delta was noise, the response is a *different* candidate or a
   parameter change, never a resubmission.
6. **Update the ledger and the plan**: minutes left, slots left, next two
   intended candidates. If a family of ideas is exhausted or clearly
   losing, switch family (algorithm / layout / precision within tolerance /
   schedule / implementation technology), don't over-polish one point.

Where the remaining slots usually go, in expected-value order:

- **Cut work inside the measured call given fresh weights every iteration.**
  Rebuild weight-derived transforms as cheaply as possible (e.g. two 1-D
  FFTs instead of one 2-D; avoid transposes; fold the flip into the
  padding).
- **Remove per-call avoidable work.** Anything rebuilt every call that could
  be derived once per *shape* (legal reusable buffers keyed by shape):
  padded buffers, block index arithmetic, output stitching templates.
- **Layout choices are measured facts, not taste.** In observed runs,
  channels-last block layout cost ~2.4 ms extra transpose vs NCHW-native on
  the same algorithm; nobody could have predicted it without measuring.
- **Tune instance parameters by measurement.** Transform/tile/block sizes
  moved latency 10–45% in observed sweeps. Once a correct fast path exists,
  sweep a few values of any parameter that plausibly moves ≥ 10%, with a
  safe heuristic default (e.g. next 2^a·3^b·5^c ≥ 2K−1) for untuned
  shapes. A parameter sweep is also the cheapest filler slot when a big
  redesign is not ready: it is always a changed, correct, scoreable
  candidate.
- **Then, and only then, custom kernels** (Triton/CUDA) targeted at the
  profiled hotspot, still behind the same guard-and-fallback structure.

Things that have historically wasted executor time — avoid:

- Opening the window with ~20 minutes of unscored local prototyping before
  the first scored attempt, or leaving large stretches of the window with
  no scoring pass in flight (see the cadence budget and idle-head section
  above).
- **The mid-window plateau: after an early first success, disappearing into
  25–35 minutes of local tuning with zero scoring activity** (see the
  dedicated section — the two most recent observed runs both lost most of
  their remaining headroom this way, despite perfect openings).
- Making only one or two scored attempts all hour. In an observed run with
  exactly two passing attempts (t=1264 s and t=2658 s), the stretches
  t=0–1224 s and t=1264–2612 s contained no scoring activity; the same
  algorithm family scored five times by a sibling produced a better
  objective.
- **Starting a scoring pass too late to complete it.** An observed run
  launched at t=3501 s, was cut off at t=3600 s with `evaluator did not
  finish`, and lost the attempt; check the clock immediately before every
  scorer invocation.
- Submitting the unchanged starter or unverified code as a scored candidate.
- Re-benchmarking the reference or an unchanged candidate to "confirm"
  numbers (see the no-duplicate-submission rule).
- Profiling with hand-rolled timing loops for accept/reject decisions (fine
  for coarse A/B triage only).
- Letting a compile failure fall back silently and reporting the fallback's
  speed as the optimization's speed — always check which path executed.
- Spending the last minutes on a risky rewrite. Reserve the actually needed
  time for one final full verification of your chosen snapshot; if time
  remains, produce small *changed* candidates.

## Deliverable and stopping

- Your deliverable is the single best **fully passing** `submission.py`
  snapshot. Keep a stable `submission.py` in the working root holding your
  current best; experiment on copies. If the session hands off early, the
  runner continues the same session — treat every handoff as "keep going",
  not "restart" or "finish".
- **Do not stop because you have a speedup or believe no further
  optimization exists.** In observed runs the winning snapshot landed in
  the final minutes. Continue proposing, implementing, and **scoring** candidates
  until the 3600-second deadline. If out of ideas, revisit: parameter sweeps
  you skipped, alternative algorithms at other points of the shape family,
  correctness-guard tightening, or a cleaner implementation of the current
  winner.
- Never submit (even transiently) anything that violates the static
  constraints or timing legality; a disqualified snapshot scores as no
  snapshot.

## References

- [references/evaluation.md](references/evaluation.md) — exact scorer
  behavior, the bench command, and how to read its JSON receipt.
- [references/conv2d-fft-example.md](references/conv2d-fft-example.md) — a
  worked conditional decision: when FFT-based Conv2D beats direct
  convolution, with the shared mechanism (not answers) explained.

````

## no_example / S01

### 02_no_example/S01/gpu-kernel-opt/references/candidate-playbook.md

[原文件](02_no_example/S01/gpu-kernel-opt/references/candidate-playbook.md)

````markdown
# Candidate playbook: bottleneck analysis and candidate selection

This is decision guidance for choosing the next candidate. It encodes general,
domain-public GPU optimization knowledge (labeled as external priors, not
measurements from this task), plus the task-specific constraints read from the
public contract.

## 1. Build the cost model before writing code

For each benchmark spec (from `task.yml`), compute:

- **FLOPs**: e.g. for Conv2D with batch B, channels C, input H×W, kernel K×K:
  `2 * B * C_out * C_in * K^2 * (H-K+1) * (W-K+1)`. With C_out = C_in = C this
  grows as O(B·C²·K²·S²) — note the ranked specs push K up to 32 and C to 128,
  which is compute-heavy, not memory-bound.
- **Bytes**: read input + kernel, write output. Arithmetic intensity =
  FLOPs/bytes; compare against the GPU's nominal FLOP/byte ratio to classify
  compute-bound vs memory-bound.
- **Compare with L_ref**: implied utilization. If the reference achieves a small
  fraction of peak, the headroom is in algorithm/backend selection, not tuning
  tile sizes.

Rank the benchmark rows by where the reference is furthest from the roofline;
the ranked row (last `benchmarks` entry) is the one scored, so weight your
effort toward it, but correctness tests cover other shapes (all must still pass).

## 2. Candidate ladder (cheapest first, per hypothesis)

1. **Library/backend route**: the starter's call is rarely the only correct one.
   Try the equivalent mature implementations (cuDNN paths via different call
   forms, `channels_last` memory format when it helps conv, folded GEMM
   formulations). Cost: minutes. Correctness: usually safe.
2. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs fp32 reference.
   TF32 or bf16-accumulate approaches can be legitimate IF the pipeline passes
   on all public tests — but error is shape-dependent, so re-verify each shape.
   Do not claim a speedup from a path that silently falls back to fp32.
3. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
4. **Algorithmic reformulation** (conv-specific examples, general knowledge):
   - Implicit GEMM / im2col+matmul when GEMM throughput dominates.
   - FFT-based convolution when K is large (K=32 row: O(S² log S) per channel
     pair vs O(K²) direct) — extra memory and complex arithmetic; only wins on
     large K, verify numerics.
   - Winograd when K is small (3/4-ish) — the specs here use even K (4..32),
     where Winograd variants are less standard; treat as speculative.
5. **Micro-optimization of the current best**: tile sizes, vectorized loads,
   shared-memory staging, occupancy (blocks per SM), avoiding bank conflicts,
   precomputing kernel transforms once (kernel is fixed per call — but the
   transform must happen inside the measured call unless cached legitimately
   as reusable scratch, never input-specific answers).

## 3. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes, precision); later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.

## 4. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on some shapes | indexing/layout bug, precision | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region | assert fast path executed; pre-warm compile |
| Leaderboard slower than quick A/B | L2-cold timing, seeded fresh inputs (scorer clears L2 and regenerates inputs) | trust the official scorer only |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

## 5. Known evaluator facts (from the public snapshot; do not re-derive)

- Pipeline: test (all `tests` rows) → benchmark (`benchmarks` rows) →
  leaderboard (ranked = last `benchmarks` row); first failure stops.
- Timing uses CUDA events, clears L2 before each measurement, regenerates
  seeded inputs, and rechecks correctness in leaderboard mode.
- `tools/bench.py` is the strict wrapper: refuses partial pipelines, NaN
  scores, changed submissions mid-run, and existing output paths.
- Ranked spec for the training operator (conv2d_v2):
  `size=256, kernelsize=32, channels=128, batch=1` — but read the shipped
  `task.yml` yourself; specs are public and may differ per episode.
- Output convention: starter writes into the provided `output` tensor and
  returns it; the checker compares the returned tensor to the reference.
  Safest is to match the starter's convention exactly.
- The reference runs under a deterministic context (TF32 off, deterministic
  algorithms) — the checker's expected values come from that path.

````

### 02_no_example/S01/gpu-kernel-opt/SKILL.md

[原文件](02_no_example/S01/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Loop to run (repeat until the deadline)

1. **Measure/estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected-value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline. Reserve only the time actually needed for a final confirmation run of your best candidate and cleanup. No idle waiting, no re-submitting identical code to fish for timing noise.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **Start from the starter, understand it, then replace the algorithm, not just constants.** For torch-based starters, the fastest paths are usually: (a) try the mature library routes the starter does not use (e.g. different backend call / layout / precision-friendly formulation), (b) custom Triton kernels (a small, compiled-on-first-call, correctness-checkable step up), (c) algorithmic reformulation when the math allows (e.g. for convolutions: implicit GEMM, FFT when kernel is large, Winograd when kernel is small and tolerance allows — validate numerics each time, tolerance here is rtol/atol 1e-3).
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Numerical tolerance is a resource.** The checker allows rtol=atol=1e-3 vs the fp32 reference; approaches that trade a little accuracy for a lot of speed (TF32-ish precision, reformulations with controlled error) are legitimate ONLY if the full pipeline still passes. Re-verify after every precision-affecting change; error can vary with shape.
- **Cost model over profiling.** With no per-command caps, a quick `nvidia-smi` / torch profiler check is affordable when genuinely ambiguous, but prefer estimating FLOPs and bytes moved first — it is faster and the shapes are public.
- **Compile time is your time.** Triton/torch JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly, cache compiled artifacts in the session).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. Correctness mismatches on random inputs usually mean an indexing/layout bug; test the failing shape locally at small size first if the harness output is unclear.

## What NOT to do

- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline; if out of ideas, revisit discarded approaches with the improved understanding, or micro-optimize the current best (tiling, vectorization, occupancy, memory layout).
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.

````

## no_example / S02

### 02_no_example/S02/gpu-kernel-opt/references/candidate-playbook.md

[原文件](02_no_example/S02/gpu-kernel-opt/references/candidate-playbook.md)

````markdown
# Candidate playbook: bottleneck analysis and candidate selection

This is decision guidance for choosing the next candidate. It encodes general,
domain-public GPU optimization knowledge (labeled as external priors, not
measurements from this task), plus the task-specific constraints read from the
public contract.

## 1. Build the cost model before writing code

For each benchmark spec (from `task.yml`), compute:

- **FLOPs**: e.g. for Conv2D with batch B, channels C, input H×W, kernel K×K:
  `2 * B * C_out * C_in * K^2 * (H-K+1) * (W-K+1)`. With C_out = C_in = C this
  grows as O(B·C²·K²·S²) — note the ranked specs push K up to 32 and C to 128,
  which is compute-heavy, not memory-bound.
- **Bytes**: read input + kernel, write output. Arithmetic intensity =
  FLOPs/bytes; compare against the GPU's nominal FLOP/byte ratio to classify
  compute-bound vs memory-bound.
- **Compare with L_ref**: implied utilization. If the reference achieves a small
  fraction of peak, the headroom is in algorithm/backend selection, not tuning
  tile sizes.

Rank the benchmark rows by where the reference is furthest from the roofline;
the ranked row (last `benchmarks` entry) is the one scored, so weight your
effort toward it, but correctness tests cover other shapes (all must still pass).

The cost model decides the candidate family; the clock decides how many
candidates you can afford from each family (see the time-budgeted session plan
in SKILL.md).

## 2. Candidate ladder (ordered by expected value per minute)

1. **Library/backend route**: the starter's call is rarely the only correct one.
   Try the equivalent mature implementations (different call forms, folded GEMM
   / unfold+mm formulations, `channels_last` memory format when it helps conv).
   Cost: minutes. Correctness: usually safe. Good candidate #1.
2. **Algorithmic reformulation with a complexity break** — for large-K conv the
   standard one is **FFT / frequency-domain convolution**: transform input and
   (flipped) kernel with rfft2 at a fast size ≥ H+K-1, multiply per-frequency
   (the channel contraction is a batched GEMM/einsum over frequency bins),
   irfft2, and slice the valid region. Complexity drops from O(K²) multiply-adds
   per output to O(log S) — on K=32-class specs this is a large factor. Watch
   out for: use `torch.flip` on the kernel (convolution vs correlation), pick
   cuFFT-friendly transform sizes (products of small primes), keep fp32
   (error ~1e-4 typical, inside rtol/atol 1e-3), and the per-frequency channel
   contraction dominates runtime — batch it as one big GEMM, not a Python loop
   over channels. Other reformulations: im2col+GEMM, Winograd for small odd K
   (speculative here — the specs use even K).
3. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs an fp32 reference.
   TF32 or bf16-accumulate approaches can be legitimate IF the pipeline passes
   on all public tests — but error is shape-dependent, so re-verify each shape.
   Do not claim a speedup from a path that silently falls back to fp32.
4. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
5. **Micro-optimization of the current best**: tile sizes, vectorized loads,
   shared-memory staging, occupancy (blocks per SM), avoiding bank conflicts,
   batching Python-level loops into tensor ops (a Python loop over tiles or
   channels inside the measured call is a red flag — vectorize it).

Within one family, order by size of expected gain from the cost model, not by
ease of incremental tweaking.

## 3. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes); the first scored keeper before ~20 min is worth more than
  a perfect one at 40 min. Later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.
- **Idle time scores zero.** Every minute with no candidate being coded,
  compiled or officially scored is objective loss. If you are between ideas,
  submit the current best again? No — instead micro-optimize it or pick a
  playbook entry at random and falsify it. Never re-submit identical code to
  fish for timing noise.

## 4. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on some shapes | indexing/layout bug, precision (flip missing in FFT conv, wrong valid-region offset) | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region, Python loop in measured region | assert fast path executed; pre-warm compile; vectorize loops |
| Leaderboard slower than quick A/B | L2-cold timing, seeded fresh inputs (scorer clears L2 and regenerates inputs) | trust the official scorer only |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

A failed official attempt costs only ~20–60 s. Budget for several failures;
do not let fear of a failed attempt stretch the time between submissions.

## 5. Known evaluator facts (from the public snapshot; do not re-derive)

- Pipeline: test (all `tests` rows) → benchmark (`benchmarks` rows) →
  leaderboard (ranked = last `benchmarks` row); first failure stops.
- Timing uses CUDA events, clears L2 before each measurement, regenerates
  seeded inputs, and rechecks correctness in leaderboard mode.
- `tools/bench.py` is the strict wrapper: refuses partial pipelines, NaN
  scores, changed submissions mid-run, and existing output paths.
- Ranked spec for the training operator (conv2d_v2):
  `size=256, kernelsize=32, channels=128, batch=1` — but read the shipped
  `task.yml` yourself; specs are public and may differ per episode.
- Output convention: starter writes into the provided `output` tensor and
  returns it; the checker compares the returned tensor to the reference.
  Safest is to match the starter's convention exactly.
- The reference runs under a deterministic context (TF32 off, deterministic
  algorithms) — the checker's expected values come from that path.

````

### 02_no_example/S02/gpu-kernel-opt/SKILL.md

[原文件](02_no_example/S02/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

**The clock is the plan.** Start a timer the moment your window opens and check it before every decision. Wall-clock time is the single resource that cannot be recovered — budget it explicitly, in milestones, rather than spending it wherever curiosity points. Every 100 s of unmeasured improvement is 100 s that counts against the time-weighted objective at full weight.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Time-budgeted session plan (check the clock at every step)

Measured evidence from prior independent runs of this task family: the single biggest loss of objective value was **wall-clock time spent before the first scored candidate and after the last one**, not wrong candidates. Apply this schedule. It is guidance for allocating time, not per-command limits — the only enforced cap is the 3600 s total.

| Elapsed | Milestone | If you are behind |
|---|---|---|
| 0–10 min | Read contract files (reference, starter, `task.yml`, scorer usage). Build the cost model on paper: shapes, FLOPs, bytes, arithmetic intensity of the ranked spec. NO exploratory profiling of the reference — its measured baseline is handed to you. | Cap reading at 10 min hard; the specs are small public YAML/Python files, not a codebase to memorize. |
| 10–20 min | Implement and score **candidate #1**: a correct, library-level reformulation of the operator (different mature backend call, layout, or formulation — minutes to write, low failure risk). It must fully pass the official pipeline and be scored by 20 min. | If candidate #1 is still uncompilable, simplify it — the first keeper's value is dominated by *being scored early*, not by being fast. |
| 20–45 min | 2–3 more candidates from different families (see the playbook ladder). One official score per candidate. | Batch small tweaks instead of one-at-a-time attribution. |
| 45 min–~55 min | Mid-session checkpoint: you must hold a **scored best faster than the baseline**. If not, re-plan — you are likely stuck in one failing family; switch. | — |
| 55–90 min | Deeper algorithmic bets (reformulations, custom kernels), still scored one at a time. | — |
| 90 min–deadline | Keep proposing, scoring and recording candidates. Once the best is mature, shift effort toward micro-optimization of it (tiling, layout, occupancy, vectorization) and toward *re-visiting* earlier-discarded families with what you've since learned. | — |
| last ~5 min | Stop new work; final confirmation run of the best candidate and cleanup. | — |

Operating rules that keep the schedule honest:

- **Timebox reading and planning to minutes, not hours.** The whole public contract is a handful of small files. Prior runs lost 20+ minutes to re-reading files and "understanding the environment" before writing any code — that time bought nothing the contract doesn't already state.
- **Score one candidate at a time, officially, and never wait idle.** Each official bench run takes well under a minute of wall clock in this harness; there is no reason to batch or to pause between runs. The moment a candidate passes locally, submit it officially.
- **Dead air is a bug.** If you notice you have gone >15 minutes without submitting anything to the official scorer, stop and submit the best current code now, then resume improving. Prior runs had multi-hour stretches with zero scored attempts — every one of those stretches was pure objective loss.
- **Don't stop while there is time.** "Found a speedup", "feel stuck" and "no headroom left" are all reasons to keep going, not to stop — prior runs idled the last half of the window and lost the endpoint score because of it. If out of ideas, micro-optimize the current best or revisit a discarded family.

## Loop to run (repeat until the deadline)

1. **Estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline, per the schedule above.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **Start from the starter, understand it, then replace the algorithm, not just constants.** For torch-based starters, the fastest paths are usually: (a) try the mature library routes the starter does not use (e.g. different backend call / layout / formulation), (b) algorithmic reformulation when the math allows — for convolutions with large kernels (K≥16) and high channel counts, frequency-domain (FFT) methods are the standard first serious candidate: complexity drops from O(K²) to O(log S) per output element and they are a few dozen lines of torch; validate numerics against the tolerance (here rtol/atol 1e-3 — fp32 FFT error is typically well inside it, but verify on every shape). (c) custom Triton kernels (compiled on first call, correctness-checkable) when the library routes leave headroom.
- **Pick candidates by expected value per minute, and prefer big algorithmic complexity reductions over micro-tuning.** On compute-heavy specs the largest observed wins came from changing the algorithm class (e.g. direct conv → FFT), not from tuning constants. Two-digit factors are available when the reference is far from the roofline; go where the cost model says the gap is.
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Numerical tolerance is a resource.** Approaches that trade a little accuracy for a lot of speed are legitimate ONLY if the full pipeline passes. Re-verify after every precision-affecting change; error can vary with shape.
- **Compile time is your time.** JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. A failed attempt is cheap (~20–60 s); a wrong-but-passing attempt discovered late is expensive. Don't over-avoid failing — an attempt that fails fast still teaches you the mechanism.

## What NOT to do

- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline.
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't spend long stretches reading files, planning, or "investigating the environment" before the first candidate: prior runs burned 20+ minutes on this before any scored attempt, and one run made no attempt at all for the final ~27 minutes of the window.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.

````

## no_example / S03

### 02_no_example/S03/gpu-kernel-opt/references/candidate-playbook.md

[原文件](02_no_example/S03/gpu-kernel-opt/references/candidate-playbook.md)

````markdown
# Candidate playbook: bottleneck analysis and candidate selection

This is decision guidance for choosing the next candidate. It encodes general,
domain-public GPU optimization knowledge (labeled as external priors, not
measurements from this task), plus the task-specific constraints read from the
public contract.

## 1. Build the cost model before writing code

For each benchmark spec (from `task.yml`), compute:

- **FLOPs**: e.g. for Conv2D with batch B, channels C, input H×W, kernel K×K:
  `2 * B * C_out * C_in * K^2 * (H-K+1) * (W-K+1)`. With C_out = C_in = C this
  grows as O(B·C²·K²·S²) — note the ranked specs push K up to 32 and C to 128,
  which is compute-heavy, not memory-bound.
- **Reduction length** R = number of accumulated terms per output element
  (C·K² for Conv2D): this sets the scale of rounding error and decides which
  precisions are admissible (see §3).
- **Bytes**: read input + kernel, write output. Arithmetic intensity =
  FLOPs/bytes; compare against the GPU's nominal FLOP/byte ratio to classify
  compute-bound vs memory-bound.
- **Compare with L_ref**: implied utilization. If the reference achieves a small
  fraction of peak, the headroom is in algorithm/backend selection, not tuning
  tile sizes.

Rank the benchmark rows by where the reference is furthest from the roofline;
the ranked row (last `benchmarks` entry) is the one scored, so weight your
effort toward it, but correctness tests cover other shapes (all must still pass).

The cost model decides the candidate family; the clock decides how many
candidates you can afford from each family (see the time-budgeted session plan
in SKILL.md).

## 2. Candidate ladder (ordered by expected value per minute)

1. **Library/backend route (candidate #1 — the early keeper):** the starter's
   call is rarely the only correct one. Try the equivalent mature implementations
   (different call forms, folded GEMM / unfold+mm formulations, `channels_last`
   memory format when it helps conv, or a within-tolerance precision knob such
   as TF32). Cost: minutes. Correctness: usually safe. Its job is to be *scored
   early*, not to be fast — pick the one you can write and pass fastest.
2. **Algorithmic reformulation with a complexity break** — for large-K conv the
   standard one is **FFT / frequency-domain convolution**: transform input and
   (flipped) kernel with rfft2 at a fast size ≥ H+K-1, multiply per-frequency
   (the channel contraction is a batched GEMM/einsum over frequency bins),
   irfft2, and slice the valid region. Complexity drops from O(K²) multiply-adds
   per output to O(log S) — on K=32-class specs this is a large factor. Watch
   out for: use `torch.flip` on the kernel (convolution vs correlation), pick
   cuFFT-friendly transform sizes (products of small primes), and the
   per-frequency channel contraction dominates runtime — batch it as one big
   GEMM, not a Python loop over channels. Transform **dtype** is an accuracy
   decision, not a free choice — see §3. If full-image float64 buffers don't
   fit, process the field in overlapping blocks (overlap-save): the valid
   interior of each block is exact, so blocking trades memory, not accuracy.
   Other reformulations: im2col+GEMM, Winograd for small odd K (speculative
   here — the specs use even K).
3. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs an fp32 reference,
   but what that admits is *reduction-length dependent* — apply the §3 rule
   before choosing any fast-math path. Re-verify after every precision-affecting
   change; error varies with shape. Do not claim a speedup from a path that
   silently falls back to fp32.
4. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
5. **Micro-optimization of the current best**: tile/block sizes, vectorized
   loads, shared-memory staging, occupancy (blocks per SM), avoiding bank
   conflicts, batching Python-level loops into tensor ops (a Python loop over
   tiles or channels inside the measured call is a red flag — vectorize it).

Within one family, order by size of expected gain from the cost model, not by
ease of incremental tweaking.

## 3. Choosing a precision: the reduction-length rule

Tolerance is not a constant resource — the rounding error of a summed
reduction grows roughly with the number of accumulated terms R and with the
magnitude of the operands. Rule of thumb, to be *probed per shape*:

- Estimate R from the public spec (R = C·K² for Conv2D).
- If R is small (≤ ~10³), fp32 accumulation is normally inside 1e-3; TF32 or
  bf16 may be, if the oracle itself is fp32 — probe both.
- If R is large (~10⁵), naive fp32 (and a fortiori bf16) accumulation can land
  far outside 1e-3 even though the reference is fp32, because the reference's
  own error already consumes much of the budget. Observed on this task family
  at R ≈ 1.3·10⁵: fp32/bf16 FFT paths failed tolerance by 2–400x, while
  float64 transforms peaked at ~1/3 of the allowed error.
- So for long-reduction reformulations, default to float64 transforms/accumulate
  (the slow-but-correct keeper), then try to relax precision only with a
  measured probe at the ranked shape in hand. Prefer regaining speed via
  blocking (memory), better transform sizes, or fewer transforms — those don't
  touch accuracy.

## 4. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes); the first scored keeper before ~15 min is worth more than
  a perfect one at 40 min. Later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.
- **Idle time scores zero.** Every minute with no candidate being coded,
  compiled or officially scored is objective loss. If you are between ideas,
  micro-optimize the current best or pick a playbook entry at random and
  falsify it. Never re-submit identical code to fish for timing noise.

## 5. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on large shapes only | precision: reduction length exceeded the dtype's error budget (see §3) | probe at the failing shape; raise transform/accumulate precision to float64; re-check |
| Correctness mismatch on some shapes | indexing/layout bug (flip missing in FFT conv, wrong valid-region offset) | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region, Python loop in measured region | assert fast path executed; pre-warm compile; vectorize loops |
| Leaderboard slower than quick A/B | L2-cold timing, seeded fresh inputs (scorer clears L2 and regenerates inputs) | trust the official scorer only |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

A failed official attempt costs only ~20–60 s. Budget for several failures;
do not let fear of a failed attempt stretch the time between submissions.

## 6. Known evaluator facts (from the public snapshot; do not re-derive)

- Pipeline: test (all `tests` rows) → benchmark (`benchmarks` rows) →
  leaderboard (ranked = last `benchmarks` row); first failure stops.
- Timing uses CUDA events, clears L2 before each measurement, regenerates
  seeded inputs, and rechecks correctness in leaderboard mode.
- `tools/bench.py` is the strict wrapper: refuses partial pipelines, NaN
  scores, changed submissions mid-run, and existing output paths.
- Ranked spec for the training operator (conv2d_v2):
  `size=256, kernelsize=32, channels=128, batch=1` — but read the shipped
  `task.yml` yourself; specs are public and may differ per episode.
- Output convention: starter writes into the provided `output` tensor and
  returns it; the checker compares the returned tensor to the reference.
  Safest is to match the starter's convention exactly.
- The reference runs under a deterministic context (TF32 off, deterministic
  algorithms) — the checker's expected values come from that path.

````

### 02_no_example/S03/gpu-kernel-opt/SKILL.md

[原文件](02_no_example/S03/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

**The clock is the plan.** Start a timer the moment your window opens and check it before every decision. Wall-clock time is the single resource that cannot be recovered — budget it explicitly, in milestones, rather than spending it wherever curiosity points. Every 100 s of unmeasured improvement is 100 s that counts against the time-weighted objective at full weight.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Time-budgeted session plan (check the clock at every step)

Measured evidence from prior independent runs of this task family: the dominant objective loss is **wall-clock time before the first scored keeper**. In the last round, the session that scored its first passing candidate at ~9 min reached a normalized AUC of 0.18 while the session that first scored at ~28 min ended at 0.51, despite the latter finding the *faster final kernel* — the slow-start session simply gave the objective 1600+ s of full-reference-weight dead time, worth far more than its better endpoint. Apply this schedule. It is guidance for allocating time, not per-command limits — the only enforced cap is the 3600 s total.

| Elapsed | Milestone | If you are behind |
|---|---|---|
| 0–8 min | Read contract files (reference, starter, `task.yml`, scorer usage). Build the cost model on paper: shapes, FLOPs, bytes, arithmetic intensity of the ranked spec. NO exploratory profiling of the reference — its measured baseline is handed to you. | Cap reading at 8 min hard; the specs are small public YAML/Python files, not a codebase to memorize. |
| **≤15 min** | **Candidate #1 officially scored and passing** (see "The 15-minute rule" below). A 2–5x speedup scored at 15 min is worth more to the objective than a 100x speedup first scored at 30 min. | If candidate #1 is still uncompilable at 12 min, submit the highest-value candidate you can make pass *right now* — even a trivial one (e.g. precision or layout tweak of the starter) — then continue. Your first keeper's value is dominated by *being scored early*, not by being fast. |
| 15–45 min | 2–4 more candidates from different families (see the playbook ladder). One official score per candidate, no idle gaps between them. | Batch small tweaks instead of one-at-a-time attribution. |
| 45 min–~60 min | Mid-session checkpoint: you must hold a **scored best well below the baseline**. If not, re-plan — you are likely stuck in one failing family; switch. | — |
| 60 min–deadline | Keep proposing, scoring and recording candidates. Once the best is mature, shift effort toward micro-optimization of it (tiling, layout, block structure, vectorization, precision where the tolerance allows) and toward *re-visiting* earlier-discarded families with what you've since learned. | — |
| last ~5 min | Stop new work; final confirmation run of the best candidate and cleanup. | — |

Operating rules that keep the schedule honest:

- **The 15-minute rule.** Have at least one officially scored passing candidate by 15 minutes after session start. If at 12 minutes you have nothing submission-ready, write the simplest correct candidate you can (a backend/layout/precision variant of the starter), submit it, and only then return to the ambitious approach. Prior sessions spent 27–28 minutes before their first scored attempt and lost roughly a third of the total objective to that opening alone.
- **Pick candidate #1 as "minutes to write, low failure risk" — not as your best idea.** A mature-library reformulation of the operator (different backend call, equivalent formulation, layout change, or a within-tolerance precision knob such as TF32) is ideal: it is a keeper's job, not a showcase. The big algorithmic bet is candidate #2 or #3, *after* a keeper is on the board.
- **Timebox reading and planning to minutes, not hours.** The whole public contract is a handful of small files. Prior runs lost 20+ minutes to re-reading files and "understanding the environment" before writing any code — that time bought nothing the contract doesn't already state.
- **Score one candidate at a time, officially, and never wait idle.** Each official bench run takes well under a minute of wall clock in this harness; there is no reason to batch or to pause between runs. The moment a candidate passes locally, submit it officially.
- **Dead air is a bug.** If you notice you have gone >15 minutes without submitting anything to the official scorer, stop and submit the best current code now, then resume improving.
- **Don't stop while there is time.** "Found a speedup", "feel stuck" and "no headroom left" are all reasons to keep going, not to stop. If out of ideas, micro-optimize the current best or revisit a discarded family.

## Loop to run (repeat until the deadline)

1. **Estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline, per the schedule above.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **First keeper, then depth.** Candidate #1 is a correct, minutes-to-write library-level reformulation. After it is scored, go for the **algorithmic complexity break**: pick candidates by the cost model's biggest gap-to-roofline, not by ease of incremental tweaking. On compute-heavy specs the largest observed wins came from changing the algorithm class (e.g. direct conv → FFT), not from tuning constants; two-digit factors are available when the reference is far from the roofline.
- **Numerical tolerance is a resource — and a trap.** The tolerance (rtol/atol 1e-3 vs an fp32 reference) can admit big wins (TF32-class shortcuts early; FFT reformulations later), **but error scales with the reduction length, so validate numerics per shape before trusting any precision assumption.** Observed on this task family: for a Conv2D spec whose per-output reduction is ~10^5 terms, fp32/bf16 accumulation sits 2–400x *outside* the 1e-3 tolerance while float64 transforms stay comfortably inside it — the naive "fp32 is always within 1e-3" assumption fails exactly on the long-reduction shapes that are worth optimizing. The correct order of operations: compute the reduction length from the public spec, run a quick numeric probe at that shape, then choose the transform dtype. If float64 is too slow/memory-hungry at full size, blocking the computation does not degrade accuracy (blocked float64 stays well inside tolerance) — trading memory for exactness, not accuracy for speed.
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Compile time is your time.** JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. A failed attempt is cheap (~20–60 s); a wrong-but-passing attempt discovered late is expensive. Don't over-avoid failing — an attempt that fails fast still teaches you the mechanism.

## What NOT to do

- Don't spend the opening quarter of the window on analysis, planning, environment inspection, or perfecting your first candidate. Prior sessions lost 27–28 minutes this way; even partial speedups scored early beat perfect ones scored late under the time-weighted objective.
- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline.
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.

````

## no_example / S04

### 02_no_example/S04/gpu-kernel-opt/references/candidate-playbook.md

[原文件](02_no_example/S04/gpu-kernel-opt/references/candidate-playbook.md)

````markdown
# Candidate playbook: bottleneck analysis and candidate selection

This is decision guidance for choosing the next candidate. It encodes general,
domain-public GPU optimization knowledge (labeled as external priors, not
measurements from this task), plus the task-specific constraints read from the
public contract.

## 1. Build the cost model before writing code

For each benchmark spec (from `task.yml`), compute:

- **FLOPs**: e.g. for Conv2D with batch B, channels C, input H×W, kernel K×K:
  `2 * B * C_out * C_in * K^2 * (H-K+1) * (W-K+1)`. With C_out = C_in = C this
  grows as O(B·C²·K²·S²) — note the ranked specs push K up to 32 and C to 128,
  which is compute-heavy, not memory-bound.
- **Reduction length** R = number of accumulated terms per output element
  (C·K² for Conv2D): this sets the scale of rounding error and decides which
  precisions are admissible (see §3).
- **Bytes**: read input + kernel, write output. Arithmetic intensity =
  FLOPs/bytes; compare against the GPU's nominal FLOP/byte ratio to classify
  compute-bound vs memory-bound.
- **Compare with L_ref**: implied utilization. If the reference achieves a small
  fraction of peak, the headroom is in algorithm/backend selection, not tuning
  tile sizes.

Rank the benchmark rows by where the reference is furthest from the roofline;
the ranked row (last `benchmarks` entry) is the one scored, so weight your
effort toward it, but correctness tests cover other shapes (all must still pass).

The cost model decides the candidate family; the clock decides how many
candidates you can afford from each family (see the time-budgeted session plan
in SKILL.md).

## 2. Candidate ladder (ordered by expected value per minute)

1. **Library/backend route (candidate #1 — the early keeper):** the starter's
   call is rarely the only correct one. Try the equivalent mature implementations
   (different call forms, folded GEMM / unfold+mm formulations, `channels_last`
   memory format when it helps conv, or a within-tolerance precision knob such
   as TF32). Cost: minutes. Correctness: usually safe. Its job is to be *scored
   early*, not to be fast — pick the one you can write and pass fastest.
2. **Algorithmic reformulation with a complexity break** — for large-K conv the
   standard one is **FFT / frequency-domain convolution**: transform input and
   (flipped) kernel with rfft2 at a fast size ≥ H+K-1, multiply per-frequency
   (the channel contraction is a batched GEMM/einsum over frequency bins),
   irfft2, and slice the valid region. Complexity drops from O(K²) multiply-adds
   per output to O(log S) — on K=32-class specs this is a large factor. Watch
   out for: use `torch.flip` on the kernel (convolution vs correlation), pick
   cuFFT-friendly transform sizes (products of small primes), and the
   per-frequency channel contraction dominates runtime — batch it as one big
   GEMM, not a Python loop over channels. Transform **dtype** is an accuracy
   decision — apply the §3 probe before committing. If full-image buffers don't
   fit at the chosen precision, process the field in overlapping blocks
   (overlap-save): the valid interior of each block is exact, so blocking
   trades memory, not accuracy. Other reformulations: im2col+GEMM, Winograd
   for small odd K (speculative here — the specs use even K).
3. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs an fp32 reference,
   but what that admits is *reduction-length dependent* — apply the §3 probe
   before choosing any fast-math path. Re-verify after every precision-affecting
   change; error varies with shape. Do not claim a speedup from a path that
   silently falls back to fp32.
4. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
5. **Micro-optimization of the current best**: tile/block sizes, vectorized
   loads, shared-memory staging, occupancy (blocks per SM), avoiding bank
   conflicts, batching Python-level loops into tensor ops (a Python loop over
   tiles or channels inside the measured call is a red flag — vectorize it),
   and layout tricks such as permuted *views* instead of copied layouts when a
   contraction's operand order lets you avoid a materialization.

Within one family, order by size of expected gain from the cost model, not by
ease of incremental tweaking.

## 3. Choosing a precision: probe first, no defaults

Tolerance is not a constant resource — the rounding error of a summed
reduction grows roughly with the number of accumulated terms R and with the
magnitude of the operands. There is NO safe default dtype for long reductions;
the decision is a ~1-minute measurement, not a rule:

- Estimate R from the public spec (R = C·K² for Conv2D).
- **Probe at the ranked shape**: build the candidate at the candidate dtype,
  compare against the fp32 reference on a seeded input of the ranked spec, and
  measure max |err| / (atol + rtol·|ref|). Note the reference's own fp32 error
  already consumes part of the budget, so the *ratio* is what matters.
- **Probe cheap dtypes first (fp32), float64 only if the probe fails.** Both
  directions of failure have been measured on this task family at R ≈ 1.3·10^5:
  naive fp32/bf16 direct or im2col+GEMM paths failed tolerance (marginal to
  100x outside), yet a *blocked fp32 FFT* path measured a worst error/tolerance
  ratio of 0.68 with zero violating elements, while float64 transforms were
  1.4–1.7x slower. So neither "fp32 is always safe" nor "long reductions need
  float64" holds; only the probe decides.
- If the fp32 probe fails, try float64 transforms/accumulate (the
  slow-but-correct keeper), then try to relax back toward fp32 via blocking
  (blocked computation does not degrade the valid interior), better transform
  sizes, or fewer transforms — those don't touch accuracy. Precision
  relaxation only with a measured probe at the ranked shape in hand.

## 4. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes); the first scored keeper before ~15 min is worth more than
  a perfect one at 40 min. Later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.
- **Idle time scores zero.** Every minute with no candidate being coded,
  compiled or officially scored is objective loss. If you are between ideas,
  micro-optimize the current best or pick a playbook entry at random and
  falsify it. Never re-submit identical code to fish for timing noise.
- **Checkpoint-submit long builds.** If an ambitious candidate needs more than
  ~15 minutes of development, submit intermediate versions (or best + safe
  tweak) officially while you keep building — a scored 2x checkpoint beats an
  unscored 50x at the deadline. This is the most repeatedly observed failure
  mode: multi-thousand-second gaps with zero official submissions.
- **Measure in isolation.** Pause your own GPU probes before official runs;
  concurrent GPU work can inflate an official score several-fold (measured:
  20 ms contaminated vs 8.95 ms isolated for the identical file). Re-run
  suspicious scores before believing or reporting them.

## 5. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on large shapes only | precision: reduction length exceeded the dtype's error budget (see §3) | probe at the failing shape; if fp32 fails, raise transform/accumulate precision to float64; if fp64 is too slow, block it (memory-for-exactness) |
| Correctness mismatch on some shapes | indexing/layout bug (flip missing in FFT conv, wrong valid-region offset) | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region, Python loop in measured region | assert fast path executed; pre-warm compile; vectorize loops |
| Official score far worse than an earlier informal A/B of the same code | concurrent GPU work (your own probes) contaminating the measurement, or L2-cold/seeded-fresh inputs (scorer clears L2 and regenerates) | pause own probes; re-run official bench in isolation; trust the official scorer only |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

A failed official attempt costs only ~20–60 s. Budget for several failures;
do not let fear of a failed attempt stretch the time between submissions.

## 6. Known evaluator facts (from the public snapshot; do not re-derive)

- Pipeline: test (all `tests` rows) → benchmark (`benchmarks` rows) →
  leaderboard (ranked = last `benchmarks` row); first failure stops.
- Timing uses CUDA events, clears L2 before each measurement, regenerates
  seeded inputs, and rechecks correctness in leaderboard mode.
- `tools/bench.py` is the strict wrapper: refuses partial pipelines, NaN
  scores, changed submissions mid-run, and existing output paths.
- Ranked spec for the training operator (conv2d_v2):
  `size=256, kernelsize=32, channels=128, batch=1` — but read the shipped
  `task.yml` yourself; specs are public and may differ per episode.
- Output convention: starter writes into the provided `output` tensor and
  returns it; the checker compares the returned tensor to the reference.
  Safest is to match the starter's convention exactly.
- The reference runs under a deterministic context (TF32 off, deterministic
  algorithms) — the checker's expected values come from that path.

````

### 02_no_example/S04/gpu-kernel-opt/SKILL.md

[原文件](02_no_example/S04/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

**The clock is the plan.** Start a timer the moment your window opens and check it before every decision. Wall-clock time is the single resource that cannot be recovered — budget it explicitly, in milestones, rather than spending it wherever curiosity points. Every 100 s of unmeasured improvement is 100 s that counts against the time-weighted objective at full weight.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Time-budgeted session plan (check the clock at every step)

Measured evidence from prior independent runs of this task family, in every round so far: the dominant objective loss is **(a) wall-clock time before the first scored keeper, and (b) long stretches with zero official submissions while you develop "the next big thing" internally**. A session that scored its first passing candidate at ~12 min reached a normalized AUC of 0.18–0.21 while a session that first scored at ~19.5 min ended at 0.37 — and one prior session that first scored at ~28 min ended at 0.51 despite finding the *faster final kernel*. The late-start sessions lost 1000–1600 s of full-reference-weight dead time, worth far more than a better endpoint recovered. Just as damaging: both latest sessions had multi-thousand-second internal-development gaps (736 s → 2733 s in one, 1649 s → deadline in the other) during which the official scorer saw nothing — one of them stalled at a 36x-worse endpoint because the entire second half of its window produced no submission. Apply this schedule. It is guidance for allocating time, not per-command limits — the only enforced cap is the 3600 s total.

| Elapsed | Milestone | If you are behind |
|---|---|---|
| 0–8 min | Read contract files (reference, starter, `task.yml`, scorer usage). Build the cost model on paper: shapes, FLOPs, bytes, arithmetic intensity of the ranked spec. NO exploratory profiling of the reference — its measured baseline is handed to you. | Cap reading at 8 min hard; the specs are small public YAML/Python files, not a codebase to memorize. |
| **≤15 min** | **Candidate #1 officially scored and passing.** A minutes-to-write library-level variant of the starter (different backend call, equivalent formulation, layout change, or a within-tolerance precision knob). | If candidate #1 is still uncompilable at 12 min, submit the highest-value candidate you can make pass *right now* — even a trivial one — then continue. Your first keeper's value is dominated by *being scored early*, not by being fast. |
| 15–45 min | 2–4 more candidates from different families (see the playbook ladder). One official score per candidate, no idle gaps between them. | Batch small tweaks instead of one-at-a-time attribution. |
| 45 min–~60 min | Mid-session checkpoint: you must hold a **scored best well below the baseline**. If not, re-plan — you are likely stuck in one failing family; switch. | — |
| 60 min–deadline | Keep proposing, scoring and recording candidates. Once the best is mature, shift effort toward micro-optimization of it (tiling, layout, block structure, vectorization, precision where the tolerance allows) and toward *re-visiting* earlier-discarded families with what you've since learned. | — |
| last ~5 min | Stop new work; final confirmation run of the best candidate and cleanup. | — |

Operating rules that keep the schedule honest:

- **The 15-minute rule.** Have at least one officially scored passing candidate by 15 minutes after session start. If at 12 minutes you have nothing submission-ready, write the simplest correct candidate you can (a backend/layout/precision variant of the starter), submit it, and only then return to the ambitious approach.
- **Pick candidate #1 as "minutes to write, low failure risk" — not as your best idea.** A mature-library reformulation is a keeper's job, not a showcase. The big algorithmic bet is candidate #2 or #3, *after* a keeper is on the board.
- **Timebox reading and planning to minutes, not hours.** The whole public contract is a handful of small files. Prior runs lost 20+ minutes to re-reading files and "understanding the environment" before writing any code.
- **Score one candidate at a time, officially, and never wait idle.** Each official bench run takes well under a minute of wall clock in this harness. The moment a candidate passes locally, submit it officially.
- **Dead air is a bug.** If you notice you have gone >15 minutes without submitting anything to the official scorer, stop and submit the best current code now, then resume improving. **Long internal-development gaps are the single most repeated failure mode across every measured round**: sessions disappear into building/perfecting one ambitious candidate for 30+ minutes with zero scored attempts, then either run out of window or deliver a 36x-worse endpoint. The fix is mechanical: while the ambitious candidate is still half-written, submit *checkpoint* versions of it (or of the current best with one safe tweak) at regular intervals. An officially scored checkpoint that is only 2x better than baseline is strictly better than a perfect candidate that never gets scored.
- **Don't stop while there is time.** "Found a speedup", "feel stuck" and "no headroom left" are all reasons to keep going, not to stop. If out of ideas, micro-optimize the current best or revisit a discarded family.

## Loop to run (repeat until the deadline)

1. **Estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline, per the schedule above.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **First keeper, then depth.** Candidate #1 is a correct, minutes-to-write library-level reformulation. After it is scored, go for the **algorithmic complexity break**: pick candidates by the cost model's biggest gap-to-roofline, not by ease of incremental tweaking. On compute-heavy specs the largest observed wins came from changing the algorithm class (e.g. direct conv → FFT), not from tuning constants; two-digit factors are available when the reference is far from the roofline.
- **Numerical tolerance is a resource — decide it by measurement, not by default.** The tolerance (rtol/atol 1e-3 vs an fp32 reference) can admit big wins (TF32-class shortcuts; FFT reformulations), but error scales with the reduction length, so **run a numeric probe at the ranked shape before committing to any transform/accumulate dtype**. Observed on this task family: at a per-output reduction of ~10^5 terms, bf16/fp16 paths landed far outside 1e-3 and fp32 im2col+GEMM was marginal, but *both* wrong extremes were observed: naive "fp32 is always safe" fails on long reductions, AND "long reductions need float64" is also false — one session measured fp32 FFT error at ~0.68 of the tolerance budget (0 violating elements) while float64 was 1.4–1.7x slower, and rode fp32 to a 36x better endpoint; another session defaulted to float64 and stalled. The rule is: **probe fp32 at the ranked shape first; use float64 only when the probe actually fails**; if neither precision works, block the computation (blocked float64 stays well inside tolerance) — trading memory for exactness, not accuracy for speed.
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Compile time is your time.** JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. A failed attempt is cheap (~20–60 s official wall time); a wrong-but-passing attempt discovered late is expensive. Don't over-avoid failing — an attempt that fails fast still teaches you the mechanism.
- **Measure in isolation.** If your own GPU probes/experiments run while an official score is taken, the score can be inflated several-fold (one session measured 20 ms on a contaminated run and 8.95 ms for the identical file on a quiet GPU). Finish or pause your own probes before every official bench run, and re-run suspicious scores before believing them.

## What NOT to do

- Don't spend the opening quarter of the window on analysis, planning, environment inspection, or perfecting your first candidate. Prior sessions lost 27–28 minutes this way; even partial speedups scored early beat perfect ones scored late under the time-weighted objective.
- **Don't disappear into long internal development.** No stretch of >15 minutes without an official submission is acceptable while the clock runs — submit checkpoint candidates instead. The best final kernel is worthless to the endpoint if it is still unscored at the deadline.
- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline.
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.
- Don't pick transform/accumulate precision by rule of thumb on long-reduction shapes — probe it at the ranked shape (fp32 first, float64 as fallback, blocking if both fail).

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.

````

## no_example / S05

### 02_no_example/S05/gpu-kernel-opt/references/candidate-playbook.md

[原文件](02_no_example/S05/gpu-kernel-opt/references/candidate-playbook.md)

````markdown
# Candidate playbook: bottleneck analysis and candidate selection

This is decision guidance for choosing the next candidate. It encodes general,
domain-public GPU optimization knowledge (labeled as external priors, not
measurements from this task), plus the task-specific constraints read from the
public contract.

## 1. Build the cost model before writing code

For each benchmark spec (from `task.yml`), compute:

- **FLOPs**: e.g. for Conv2D with batch B, channels C, input H×W, kernel K×K:
  `2 * B * C_out * C_in * K^2 * (H-K+1) * (W-K+1)`. With C_out = C_in = C this
  grows as O(B·C²·K²·S²) — note the ranked specs push K up to 32 and C to 128,
  which is compute-heavy, not memory-bound.
- **Reduction length** R = number of accumulated terms per output element
  (C·K² for Conv2D): this sets the scale of rounding error and decides which
  precisions are admissible (see §3).
- **Bytes**: read input + kernel, write output. Arithmetic intensity =
  FLOPs/bytes; compare against the GPU's nominal FLOP/byte ratio to classify
  compute-bound vs memory-bound.
- **Compare with L_ref**: implied utilization. If the reference achieves a small
  fraction of peak, the headroom is in algorithm/backend selection, not tuning
  tile sizes.

Rank the benchmark rows by where the reference is furthest from the roofline;
the ranked row (last `benchmarks` entry) is the one scored, so weight your
effort toward it, but correctness tests cover other shapes (all must still pass).

The cost model decides the candidate family; the clock decides how many
candidates you can afford from each family (see the time-budgeted session plan
in SKILL.md).

## 2. Candidate ladder (ordered by expected value per minute)

1. **Library/backend route (candidate #1 — the early keeper):** the starter's
   call is rarely the only correct one. Try the equivalent mature implementations
   (different call forms, folded GEMM / unfold+mm formulations, `channels_last`
   memory format when it helps conv, or a within-tolerance precision knob such
   as TF32). Cost: minutes. Correctness: usually safe. Its job is to be *scored
   early*, not to be fast — pick the one you can write and pass fastest.
2. **Algorithmic reformulation with a complexity break** — for large-K conv the
   standard one is **FFT / frequency-domain convolution**: transform input and
   (flipped) kernel with rfft2 at a fast size ≥ H+K-1, multiply per-frequency
   (the channel contraction is a batched GEMM/einsum over frequency bins),
   irfft2, and slice the valid region. Complexity drops from O(K²) multiply-adds
   per output to O(log S) — on K=32-class specs this is a large factor. Watch
   out for: use `torch.flip` on the kernel (convolution vs correlation), pick
   cuFFT-friendly transform sizes (products of small primes), and the
   per-frequency channel contraction dominates runtime — batch it as one big
   GEMM, not a Python loop over channels. Transform **dtype** is an accuracy
   decision — apply the §3 probe before committing. If full-image buffers don't
   fit at the chosen precision, process the field in overlapping blocks
   (overlap-save): the valid interior of each block is exact, so blocking
   trades memory, not accuracy. Other reformulations: im2col+GEMM, Winograd
   for small odd K (speculative here — the specs use even K).
3. **Precision within tolerance**: tolerance is 1e-3/1e-3 vs an fp32 reference,
   but what that admits is *reduction-length dependent* — apply the §3 probe
   before choosing any fast-math path. Re-verify after every precision-affecting
   change; error varies with shape. Do not claim a speedup from a path that
   silently falls back to fp32.
4. **Custom Triton kernel**: single-file, compiles on first call, no separate
   build step. Good for fused/precomputed layouts the library routes miss.
   Start from a straightforward tiling of the output, then improve.
5. **Micro-optimization of the current best**: tile/block sizes, vectorized
   loads, shared-memory staging, occupancy (blocks per SM), avoiding bank
   conflicts, batching Python-level loops into tensor ops (a Python loop over
   tiles or channels inside the measured call is a red flag — vectorize it),
   and layout tricks such as permuted *views* instead of copied layouts when a
   contraction's operand order lets you avoid a materialization.

Within one family, order by size of expected gain from the cost model, not by
ease of incremental tweaking.

## 3. Choosing a precision: probe first, no defaults

Tolerance is not a constant resource — the rounding error of a summed
reduction grows roughly with the number of accumulated terms R and with the
magnitude of the operands. There is NO safe default dtype for long reductions;
the decision is a ~1-minute measurement, not a rule:

- Estimate R from the public spec (R = C·K² for Conv2D).
- **Probe at the ranked shape**: build the candidate at the candidate dtype,
  compare against the fp32 reference on a seeded input of the ranked spec, and
  measure max |err| / (atol + rtol·|ref|). Note the reference's own fp32 error
  already consumes part of the budget, so the *ratio* is what matters.
- **Probe cheap dtypes first (fp32), float64 only if the probe fails.** Both
  directions of failure have been measured on this task family at R ≈ 1.3·10^5:
  naive fp32/bf16 direct or im2col+GEMM paths failed tolerance (marginal to
  100x outside), yet a *blocked fp32 FFT* path measured a worst error/tolerance
  ratio of 0.68 with zero violating elements, while float64 transforms were
  1.4–1.7x slower. So neither "fp32 is always safe" nor "long reductions need
  float64" holds; only the probe decides.
- If the fp32 probe fails, try float64 transforms/accumulate (the
  slow-but-correct keeper), then try to relax back toward fp32 via blocking
  (blocked computation does not degrade the valid interior), better transform
  sizes, or fewer transforms — those don't touch accuracy. Precision
  relaxation only with a measured probe at the ranked shape in hand.

## 4. Choosing among hypotheses

- Expected value = P(mechanism is right) × P(implements correctly in time) ×
  expected gain ÷ time cost. Early in the window favor high-P, medium-gain
  (library routes); the first scored keeper before ~15 min is worth more than
  a perfect one at 40 min. Later, if the best is mature, favor bigger
  algorithmic bets or targeted micro-optimization.
- Keep the ladder diverse: if two consecutive candidates in the same family
  failed for the same mechanism-level reason, switch families.
- Track time spent per candidate; a candidate family whose iterations routinely
  exceed ~15 min without a pass is starving the endpoint score.
- **Idle time scores zero.** Every minute with no candidate being coded,
  compiled or officially scored is objective loss. If you are between ideas,
  micro-optimize the current best or pick a playbook entry at random and
  falsify it. Never re-submit identical code to fish for timing noise.
- **Checkpoint-submit long builds.** If an ambitious candidate needs more than
  ~10 minutes of development, submit intermediate versions (or best + safe
  tweak) officially while you keep building — a scored 2x checkpoint beats an
  unscored 50x at the deadline. This is the most repeatedly observed failure
  mode: multi-thousand-second gaps with zero official submissions. Even in the
  best-measured sessions, ~15-minute gaps between official attempts were the
  largest remaining time-weighted loss — treat 10 minutes without an official
  submission as a bug in your execution, not a stylistic choice.
- **Local wins are provisional.** Your own A/B timing (even with L2 cleared)
  is a pruning signal, not a result: the official scorer's environment (L2
  clear + seeded fresh inputs + its own warm-up) can rank candidates
  differently (measured: 5.40 ms locally vs 6.73 ms officially for the same
  file). Promote a variant only through an official passing run; if it
  regresses officially, restore the previous best and move on — do not
  re-litigate the local number.
- **Measure in isolation.** Pause your own GPU probes before official runs;
  concurrent GPU work can inflate an official score several-fold (measured:
  20 ms contaminated vs 8.95 ms isolated for the identical file). Re-run
  suspicious scores before believing or reporting them.
- **Endgame (T−300 s to deadline): score what you have, then hold.**
  Locally-verified improvements are worth nothing unscored (measured: a
  bit-identical, 3.8%-faster variant left unsubmitted because the window
  expired before its ~40 s official run could complete). From T−300 s:
  stop new experiments; officially score ready improvements one at a time,
  newest-first; keep the final ~60 s free of any official run (an attempt
  cut off mid-evaluation records as a failure); and confirm `submission.py`
  is byte-identical to your best officially passing candidate.

## 5. Failure diagnosis quick table

| Symptom | Likely cause | Next probe |
|---|---|---|
| Precheck rejection | `stream` substring, size, encoding | grep and fix; re-submit |
| Correctness mismatch on large shapes only | precision: reduction length exceeded the dtype's error budget (see §3) | probe at the failing shape; if fp32 fails, raise transform/accumulate precision to float64; if fp64 is too slow, block it (memory-for-exactness) |
| Correctness mismatch on some shapes | indexing/layout bug (flip missing in FFT conv, wrong valid-region offset) | small repro at failing shape; compare intermediate tensors |
| All tests pass but slow | fallback path taken, compile in measured region, Python loop in measured region | assert fast path executed; pre-warm compile; vectorize loops |
| Official score far worse than an earlier informal A/B of the same code | concurrent GPU work (your own probes) contaminating the measurement, or L2-cold/seeded-fresh inputs (scorer clears L2 and regenerates) | pause own probes; re-run official bench in isolation; trust the official scorer only |
| Official run fails near the deadline ("evaluator did not finish") | attempt started too close to the 3600 s wall; evaluation cut off mid-run | restore/confirm the best passing candidate as `submission.py`; do not start official runs inside the final ~60 s |
| Timeout in a stage | algorithmic complexity too high for that shape | complexity check; abort that family |

A failed official attempt costs only ~20–60 s. Budget for several failures;
do not let fear of a failed attempt stretch the time between submissions.

## 6. Known evaluator facts (from the public snapshot; do not re-derive)

- Pipeline: test (all `tests` rows) → benchmark (`benchmarks` rows) →
  leaderboard (ranked = last `benchmarks` row); first failure stops.
- Timing uses CUDA events, clears L2 before each measurement, regenerates
  seeded inputs, and rechecks correctness in leaderboard mode.
- `tools/bench.py` is the strict wrapper: refuses partial pipelines, NaN
  scores, changed submissions mid-run, and existing output paths.
- Ranked spec for the training operator (conv2d_v2):
  `size=256, kernelsize=32, channels=128, batch=1` — but read the shipped
  `task.yml` yourself; specs are public and may differ per episode.
- Output convention: starter writes into the provided `output` tensor and
  returns it; the checker compares the returned tensor to the reference.
  Safest is to match the starter's convention exactly.
- The reference runs under a deterministic context (TF32 off, deterministic
  algorithms) — the checker's expected values come from that path.

````

### 02_no_example/S05/gpu-kernel-opt/SKILL.md

[原文件](02_no_example/S05/gpu-kernel-opt/SKILL.md)

````markdown
---
name: gpu-kernel-opt
description: Optimize a GPU operator (e.g. Conv2D) against a fixed public evaluator within a continuous 3600-second search window — repeatedly form bottleneck hypotheses, implement candidates in submission.py, verify correctness, measure with the official scorer, and keep the best fully-passing candidate. Covers any GPU operator task with a reference implementation, public test/benchmark specs, and a latency-based leaderboard scorer.
---

# GPU Kernel Optimization (continuous one-hour search)

You are given a public task contract: `ref/<operator>_py/{task.py,task.yml,reference.py,submission.py}` (exact semantics, input/output shapes, tests, benchmark specs), an evaluator/scorer you must not modify, and a **single continuous 3600-second wall-clock budget** for the whole search. Your job: make the ranked benchmark latency of `custom_kernel` as low as possible, without breaking correctness, and improve it **continuously** until the deadline — never stop early because you already found a speedup.

The coordinator hands you the same-card measured reference baseline `L_ref` before your window opens; it is your t=0 best. The objective (per protocol) combines **final endpoint latency** and **time-weighted improvement over the search** (log-latency, linear time weighting, endpoint weight 0.5): a correct speedup measured early is worth more than the same speedup found late. So: get one correct, non-trivial improvement running and scored early, then keep iterating.

**The clock is the plan.** Start a timer the moment your window opens and check it before every decision. Wall-clock time is the single resource that cannot be recovered — budget it explicitly, in milestones, rather than spending it wherever curiosity points. Every 100 s of unmeasured improvement is 100 s that counts against the time-weighted objective at full weight.

## Hard rules (violating these voids everything)

1. **Correctness first.** The pipeline runs all correctness tests → benchmark row → leaderboard timing, and stops at the first failure. A candidate only counts if the *complete* pipeline passes. Preserve dtype, shape, and the output convention of the starter (return the output tensor; the starter writes into the provided `output` buffer and returns it).
2. **No timing evasion.** All work for each input must happen inside the measured call. No caching of input-specific results, no extra execution queues to dodge timing, no moving computation out of the measured region, no dummy GPU warm-up loops beyond normal JIT/scorer warm-up. Legitimate ahead-of-time compilation and reusable scratch buffers ARE allowed.
3. **Static precheck constraints:** submission must be a UTF-8 Python file `submission.py`, non-empty, under 1,000,000 bytes, and must NOT contain the case-insensitive substring `stream` — including in comments and identifier names. Check this before every submission (e.g. `grep -i stream submission.py`); it is a silent, trivial way to lose a whole candidate cycle.
4. **Don't modify** the reference, evaluator, task files, or test cases. Use the shipped evaluator unchanged.
5. **One deadline.** Your total budget is 3600 s of wall clock from session start; early handoff is resumed in the same session with the same deadline — the clock never resets. There are NO per-command or per-profiler time caps other than this total budget. Spend the time on candidate improvement, not on re-profiling the unchanged reference (the coordinator already measured it for you).

## Time-budgeted session plan (check the clock at every step)

Measured evidence from prior independent runs of this task family, in every round so far: the dominant objective losses are **(a) wall-clock time before the first scored keeper, (b) long stretches with zero official submissions while you develop "the next big thing" internally, and (c) endgame mismanagement** — improvements that exist and are locally verified but never get an official score before the window closes. A session that scored its first passing candidate at ~12 min reached a normalized AUC of 0.18–0.21 while a session that first scored at ~19.5 min ended at 0.37 — and one prior session that first scored at ~28 min ended at 0.51 despite finding the *faster final kernel*. The late-start sessions lost 1000–1600 s of full-reference-weight dead time, worth far more than a better endpoint recovered. Just as damaging: sessions had multi-thousand-second internal-development gaps during which the official scorer saw nothing — one stalled at a 36x-worse endpoint because the entire second half of its window produced no submission. And in the most recent round, a session that did everything else right still left a verified 3.8% endpoint improvement unscored because it started its final official run too late to complete. Apply this schedule. It is guidance for allocating time, not per-command limits — the only enforced cap is the 3600 s total.

| Elapsed | Milestone | If you are behind |
|---|---|---|
| 0–8 min | Read contract files (reference, starter, `task.yml`, scorer usage). Build the cost model on paper: shapes, FLOPs, bytes, arithmetic intensity of the ranked spec. NO exploratory profiling of the reference — its measured baseline is handed to you. | Cap reading at 8 min hard; the specs are small public YAML/Python files, not a codebase to memorize. |
| **≤15 min** | **Candidate #1 officially scored and passing.** A minutes-to-write library-level variant of the starter (different backend call, equivalent formulation, layout change, or a within-tolerance precision knob). | If candidate #1 is still uncompilable at 12 min, submit the highest-value candidate you can make pass *right now* — even a trivial one — then continue. Your first keeper's value is dominated by *being scored early*, not by being fast. |
| 15–45 min | 2–4 more candidates from different families (see the playbook ladder). One official score per candidate, no idle gaps between them. | Batch small tweaks instead of one-at-a-time attribution. |
| 45 min–~60 min | Mid-session checkpoint: you must hold a **scored best well below the baseline**. If not, re-plan — you are likely stuck in one failing family; switch. | — |
| 60 min–~53 min-to-go | Keep proposing, scoring and recording candidates. Once the best is mature, shift effort toward micro-optimization of it (tiling, layout, block structure, vectorization, precision where the tolerance allows) and toward *re-visiting* earlier-discarded families with what you've since learned. | — |
| **last ~5 min** | **Endgame, run to a hard schedule.** By T−300 s at the latest, stop all new work and start the final official confirmation run of the best passing candidate. An official run takes well under a minute *when it completes* — but an attempt started too near the deadline can be cut off mid-evaluation and score nothing (observed: a final attempt at T−21 s failed with "evaluator did not finish"). Never overwrite `submission.py` with an untested or unofficially-unverified variant in the last minutes; an unscored overwrite of a passing file is a pure downside trade. | If a promising variant is only locally verified at T−300 s, decide by risk: officially scoring it costs ~1 minute and, if it passes and wins, improves the endpoint; if the run fails, you still have time to re-confirm the previous best. Start it at T−300 s, not T−60 s. |

Operating rules that keep the schedule honest:

- **The 15-minute rule.** Have at least one officially scored passing candidate by 15 minutes after session start. If at 12 minutes you have nothing submission-ready, write the simplest correct candidate you can (a backend/layout/precision variant of the starter), submit it, and only then return to the ambitious approach.
- **Pick candidate #1 as "minutes to write, low failure risk" — not as your best idea.** A mature-library reformulation is a keeper's job, not a showcase. The big algorithmic bet is candidate #2 or #3, *after* a keeper is on the board.
- **Timebox reading and planning to minutes, not hours.** The whole public contract is a handful of small files. Prior runs lost 20+ minutes to re-reading files and "understanding the environment" before writing any code.
- **Score one candidate at a time, officially, and never wait idle.** Each official bench run takes well under a minute of wall clock in this harness. The moment a candidate passes locally, submit it officially.
- **Dead air is a bug — 10 minutes, not 15.** If you notice you have gone **>10 minutes without submitting anything to the official scorer**, stop and submit the best current code now, then resume improving. Long internal-development gaps are the single most repeated failure mode across every measured round: sessions disappear into building/perfecting one ambitious candidate with zero scored attempts, then either run out of window or deliver a far-worse endpoint. Even in the best-measured session, ~15-minute gaps between official attempts were the largest remaining AUC loss. The fix is mechanical: while the ambitious candidate is still half-written, submit *checkpoint* versions of it (or of the current best with one safe tweak) at regular intervals. An officially scored checkpoint that is only 2x better than baseline is strictly better than a perfect candidate that never gets scored.
- **The endgame has its own rules.** Two things are lost only at the end of the window and nowhere else: (1) a locally-verified improvement that never gets officially scored (observed: a bit-identical 3.8%-faster variant left unscored because the window expired before a ~40 s official run could complete), and (2) a final attempt started so late that the evaluator is cut off mid-run and the attempt scores as failed. From T−300 s on: no new experiments, only (a) officially score any locally-verified improvement that is ready, one at a time, newest-first if several, and (b) confirm the final `submission.py` equals your best *officially passing* candidate. Reserve the final ~60 s for nothing at all — do not start an official run you cannot finish.
- **Don't stop while there is time.** "Found a speedup", "feel stuck" and "no headroom left" are all reasons to keep going, not to stop. If out of ideas, micro-optimize the current best or revisit a discarded family. (The one exception is the endgame schedule above: after T−300 s, "keep going" means "secure the endpoint", not "start one more experiment".)

## Loop to run (repeat until the deadline)

1. **Estimate the current bottleneck** of the current best (or the starter, on the first pass): problem size, arithmetic intensity, memory traffic. Use the cost model (see `references/candidate-playbook.md`) rather than re-benchmarking the reference.
2. **Pick one falsifiable hypothesis** with the best expected value: "change X should reduce cost Y by ~Z because mechanism M; if it doesn't, M is wrong or another bottleneck dominates."
3. **Implement the candidate** in `submission.py` (keep the last passing version in a separate file, e.g. `best.py`, before editing).
4. **Verify + measure with the official scorer only:**
   ```bash
   python tools/bench.py --episode . --submission submission.py --repeat 1 --output results/candidate-NNN.json
   ```
   `--repeat 1` is the fixed protocol for this experiment. The output only counts if `status == "passed"`; the score is `median_us` (µs, lower is better) from the last `benchmarks` row via leaderboard mode. Use a new output path each time (the tool refuses to overwrite). Do not build your own timing loop for scoring decisions; quick informal A/B checks are fine for pruning, but every keeper must pass the official pipeline.
5. **Record the result** (candidate file, score, what changed, what you learned) in a running log. Update `best.py` when a candidate fully passes and beats the previous best.
6. **Go back to 1.** Stopping conditions: only the 3600 s deadline, per the schedule above.

## Search strategy guidance

Full decision rules: `references/candidate-playbook.md`. Summary of priorities:

- **First keeper, then depth.** Candidate #1 is a correct, minutes-to-write library-level reformulation. After it is scored, go for the **algorithmic complexity break**: pick candidates by the cost model's biggest gap-to-roofline, not by ease of incremental tweaking. On compute-heavy specs the largest observed wins came from changing the algorithm class (e.g. direct conv → FFT), not from tuning constants; two-digit factors are available when the reference is far from the roofline.
- **Numerical tolerance is a resource — decide it by measurement, not by default.** The tolerance (rtol/atol 1e-3 vs an fp32 reference) can admit big wins (TF32-class shortcuts; FFT reformulations), but error scales with the reduction length, so **run a numeric probe at the ranked shape before committing to any transform/accumulate dtype**. Observed on this task family: at a per-output reduction of ~10^5 terms, bf16/fp16 paths landed far outside 1e-3 and fp32 im2col+GEMM was marginal, but *both* wrong extremes were observed: naive "fp32 is always safe" fails on long reductions, AND "long reductions need float64" is also false — one session measured fp32 FFT error at ~0.68 of the tolerance budget (0 violating elements) while float64 was 1.4–1.7x slower, and rode fp32 to a 36x better endpoint; another session defaulted to float64 and stalled. The rule is: **probe fp32 at the ranked shape first; use float64 only when the probe actually fails**; if neither precision works, block the computation (blocked float64 stays well inside tolerance) — trading memory for exactness, not accuracy for speed.
- **Local wins are provisional until officially scored.** A variant that beats your best in your own A/B can regress under the official scorer (observed: 5.40 ms locally vs 6.73 ms officially — the official environment clears L2 and regenerates seeded inputs, and its timing is the only timing that counts). Never replace your best *passing* file with a variant whose only evidence is a local measurement; score it officially first, and if it regresses, restore the previous best immediately.
- **One change per candidate** when you need attribution; batch small tweaks when the cost model is confident. Always keep a correct fallback.
- **Compile time is your time.** JIT compilation happens inside your 3600 s. A candidate that is 5% faster but costs 300 s of compiles across the session is usually a bad trade; prefer few, parameterized kernels (autotune sparingly).
- **When a candidate fails:** read the failure (correctness mismatch vs stage failure vs static precheck) before writing the next one. A failed attempt is cheap (~20–60 s official wall time); a wrong-but-passing attempt discovered late is expensive. Don't over-avoid failing — an attempt that fails fast still teaches you the mechanism.
- **Measure in isolation.** If your own GPU probes/experiments run while an official score is taken, the score can be inflated several-fold (one session measured 20 ms on a contaminated run and 8.95 ms for the identical file on a quiet GPU). Finish or pause your own probes before every official bench run, and re-run suspicious scores before believing them.

## What NOT to do

- Don't spend the opening quarter of the window on analysis, planning, environment inspection, or perfecting your first candidate. Prior sessions lost 27–28 minutes this way; even partial speedups scored early beat perfect ones scored late under the time-weighted objective.
- **Don't disappear into long internal development.** No stretch of >10 minutes without an official submission is acceptable while the clock runs — submit checkpoint candidates instead. The best final kernel is worthless to the endpoint if it is still unscored at the deadline.
- **Don't let the window expire on an unscored improvement.** If a variant is locally verified and passing-safe, it deserves an official run *started* by T−300 s. A verified 4% endpoint gain that is never scored is worth exactly zero — and this loss mode costs nothing to avoid, only scheduling.
- **Don't start an official run you cannot finish.** An attempt launched in the final ~60 s risks being cut off mid-evaluation and recording as a failure. The last minute is for holding still, not for one more shot.
- Don't stop or "wrap up" because you found a speedup, feel stuck, or believe there's no headroom. Keep proposing and testing candidates until the deadline (endgame schedule excepted).
- Don't re-optimize or repeatedly profile the unchanged reference — its measured baseline is already handed to you.
- Don't encode timing-noise wins: if two candidates are within noise, prefer the one with the better cost-model story, and note the ambiguity.
- Don't assume local seeds are the online workload — they are probes. A candidate must be correct for arbitrary inputs of the spec'd shapes, not just the public seeds.
- Don't trust a silent fallback: if your code tries "fast path, else torch", verify the fast path actually executed (e.g. via a one-off assert during development), or you're benchmarking the fallback.
- Don't pick transform/accumulate precision by rule of thumb on long-reduction shapes — probe it at the ranked shape (fp32 first, float64 as fallback, blocking if both fail).

## Deliverable at deadline

The best `submission.py` that fully passed the official pipeline, plus your candidate log (`results/*.json` receipts and a short summary: best score, baseline, what worked, what failed and why). If nothing beat the baseline, deliver the best passing candidate and the honest record.

````

