# AutoDL 与实验室 A100：同代码复放对照

2026-10-20。只进行诊断复放，没有运行 Agent 搜索或启动 v6 正式实验。

## 实测结论

实验室 GPU 并没有把同一份 4.591 ms 解拖慢到几十毫秒：同一份历史代码在实验室两卡分别达到 **5.528 ms、5.492 ms**，均通过完整 `test → benchmark → leaderboard`。

| 环境 | 显卡 | Reference 延迟（ms） | 同一份历史优化解（ms） |
|---|---|---:|---:|
| 历史 AutoDL | A100 PCIe 40 GB | 3000.596 | 4.591 |
| 实验室 GPU0，900 MHz | A100 SXM4 80 GB | 2971.890 | 5.528 |
| 实验室 GPU1，900 MHz | A100 SXM4 80 GB | 2959.816 | 5.492 |

Reference 相比 AutoDL 分别低约 0.96%、1.36%，没有数量级退化。同代码优化解延迟分别高约 20.4%、19.6%，仍在约 5.5 ms。这是一次诊断性对照，不是严格的硬件性能基准：AutoDL 为三次完整评分的中位数，本次实验室每卡只跑一次完整评分；每次评分本身仍有内部计时采样。

复放源码 SHA-256：`85077eb1afc33982894bdda24f3269d182eea6fcdf2505bfab26ca2b856d26c4`，保持原始字节不变。计分 shape 与种子均相同：`size=256, kernelsize=32, channels=128, batch=1, seed=6252`。

两端 PyTorch `2.8.0+cu128`、CUDA runtime `12.8`、cuDNN `91002`、Triton `3.4.0` 相同。驱动、系统与显卡版本不同；实验室固定 900 MHz，历史 AutoDL 回执只记录了评测前的空闲时钟，无法据此还原当时负载时钟。因此目前不能把约 20% 的差异确定归因于时钟、驱动或某个硬件特征。

## 为什么新训练出现几十毫秒

**首先比较的是不同生成代码，不是同一份代码迁移前后。** 历史 4.591 ms 解使用 64×64 分块 FFT、频域批量矩阵乘法与输出拼接。检查实验室 v5 的最终源码可见：第二阶段两次执行分别采用整幅 FP64 FFT 加广播乘法归约、整幅 FP32 FFT 加频域矩阵乘法；第三阶段两次执行则转向 cuDNN 卷积与执行计划/布局调整。这些实现与历史分块 FFT 的计算、内存和布局成本不同，不能把差异直接算到显卡上。具体每项成本仍需要逐算子计时才能分摊。

**其次 v5 存在已证实的实验基础设施问题。** 评分器把两路分配的 UUID 覆盖为设备 0，导致正式评分争用 GPU0；期间观察到软件热降频。其 reference 曾升到约 5–11 秒，而修复后重新测量回到约 3 秒。环境缺失 `Python.h` 还阻碍了部分候选编译，消耗搜索时间，甚至导致没有有效优化候选。这些旧结果不适合用于纯粹的硬件或 Skill 优劣比较。

**最后，搜索过程本身有方差且协议不同。** AutoDL 同一服务器上也出现过第一轮约 40.357 ms、后来 4.591 ms，以及另一次三阶段实验中最后一轮约 129.940 ms 的结果。仅仅在 AutoDL 上执行并不保证 Agent 每次找到同样好的算法。当前也未通过对照实验分离 Skill、模型后端、搜索随机性和预算的影响。

Reference 接近只能排除它所覆盖路径的明显退化，不能单凭 reference 就证明 FFT 等所有优化路径都同速；这也是本次额外原样复放历史优化代码的原因。

## 证据

- 历史完整回执：`outputs/gpu/conv2d-direct-v1/round-01/coordinator-evaluation.json`。
- 历史同卡对照：`outputs/gpu/conv2d-direct-v1/controls.json`。
- 本次汇总：`outputs/gpu/runtime-validation-20261020-r2/autodl-code-comparison.json`。
- 服务器完整评分记录：`/data/sunjh/example2skill/runtime-validation-20261020-r2/autodl-code-control/`。
- 旧流程修复记录：[RUNTIME-VALIDATION-20261020.md](RUNTIME-VALIDATION-20261020.md)。
