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

预算、阶段数与停止条件由用户和冻结协议设定；区分允许提前结束的执行上限与必须持续使用的搜索窗口，不自行套用旧实验的小时数。**任务执行预算不是元 Skill 生成或全部科研迭代的总预算。** 正式运行另报作者和研究总成本，给比较组同等执行条件。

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
