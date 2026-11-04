# 通用元 Skill 修订落实与方法组启动

日期：2026-10-25（用户时区 Asia/Shanghai）。用户明确要求按审查问题优化元 Skill，完成验证后开展实验。

## 当前入口

- [修订后的元 Skill](../../experiments/gpu/method_candidates/algorithm-first-v1/example2skill/SKILL.md)
- [修订范围和验证边界](../../experiments/gpu/method_candidates/algorithm-first-v1/GENERALIZATION-20261025.md)
- [冻结方法组协议](../../outputs/gpu/cumulative-general-meta-v1-20261025/frozen/bundle/protocol-freeze.json)
- [与真实 baseline 冻结包的输入匹配核对](../../outputs/gpu/cumulative-general-meta-v1-20261025/matched-input-audit.json)

保留原目录名便于定位，内容版本为 generality-20261025。旧版完整归档在 experiments/gpu/method_candidates/archives/algorithm-first-v1-before-generality-20261025。已完成 baseline 文件不改。

## 六项主要落实

1. 通用打包器不再固定 artifact/submission.py、gpu-kernel-opt、GPU、submission.py 或24小时上限，按清单传递真实任务与产物。
2. 先建立质量契约，支持硬约束、多维评价、独立评审和未知项，不默认所有任务都能计算 reference 比率与 J。
3. 通用流程中移出 Conv2D/Histogram、固定测试集、阶段数和GPU时钟等安排，交由实验协议控制。
4. 元 Skill 归纳专业决策的机制与适用条件，生成的 S 保留专业知识，不以表面相似或完整答案复制作为学习。
5. 作者证据与科研记录不写进执行入口，依宿主协议交付；对工具、环境、任务质量和证据不足分别诊断。
6. GPU MODE scorer 原样移到可选适配器，未改公共评分逻辑。正式GPU方法组沿用同一实验运行基础设施。

## 验证结果

50项相关测试通过。检查覆盖非代码任务打包、作者/执行者答案边界、路径与预算、安全输入哈希、方法组与baseline的真实配对输入、既有传输恢复、模型配置和双卡同步。

另有真实GLM作者与独立DeepSeek执行者的合成写作前向smoke：生成证据型报告写作Skill，执行原事实任务与一个改变计数及方向的派生探针。人工核对两份报告的数值、百分比/百分点、比较方向和不越出证据的限制说明，均符合该夹具要求。

- [写作任务 Skill](../../outputs/gpu/generality-smoke-20261025/downloaded/author/evidence-report-writing/SKILL.md)
- [原任务报告](../../outputs/gpu/generality-smoke-20261025/downloaded/executor-work/report.md)
- [改变数据后的探针报告](../../outputs/gpu/generality-smoke-20261025/downloaded/probe-work/report.md)
- [前向smoke公开回执](../../outputs/gpu/generality-smoke-20261025/downloaded/result.json)

该smoke只说明新入口可以完成一个非GPU的独立前向流程，不证明相对无M的收益或跨领域泛化。作者把研究记录放入Skill目录的布局问题经过原样迁移解决，没有人工修改生成的任务Skill正文。现有GPU启动器的只读文件清单仍需为未来非GPU正式任务适配；此次非GPU诊断使用执行后哈希核对与实际答案访问隔离，不冒充完整跨领域生产运行器。

## 正式GPU方法组

run id：cumulative-general-meta-v1-20261025。服务器：laba100；数据盘目录 /data/sunjh/example2skill/cumulative-general-meta-v1-20261025。

作者 Z-code + GLM-5.3，执行者 DeepSeek Harness + deepseek-v4.1-flash-1017。固定本版 M，只进化 S；同一Conv2D优秀示例、同一公共题目，8阶段，每阶段两路7200秒，分别在GPU0/GPU1隔离执行。按协议选择S8，不启动测试集。

两卡同300MHz SM、1593MHz应用显存频率、400W上限，新的五分钟并行负载资格验证通过。使用baseline同一组reference凭证，记录实际频率和热状态；硬件异常停止，不静默掩盖。

与baseline真实冻结包逐项核对：示例字节、全部公共执行输入、模型、预算、GPU UUID、reference、计分目标相同；作者普通TASK只增加“使用元Skill”一行，额外M内容只在作者包中。作者不接收baseline的Skill、代码、成绩或写作smoke材料。

保留同会话、同截止时间的有界传输重试。baseline的S3替换重跑及成本仍披露，不将其说成无中断链，也不因本组结果事后改变选版或补跑条件。

部署与实时阶段以服务器 status.json 和进度工具为准；本文记录配置与验证，不将部署完成等同于八阶段完成。
