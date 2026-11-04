# AutoDL 实查记录（2026-10-04）

- SSH：root@region-9.autodl.pro:48137，使用本机 id_ed25519 已验证成功；不保存私钥或密码。
- GPU：NVIDIA A100-PCIE-40GB × 1。并非实验室的 80GB 型号。
- OS：Ubuntu 22.04.5；数据盘 `/root/autodl-tmp` 50GB，首次检查几乎空闲。
- 现有 Python 3.12、PyTorch 2.8.0+cu128、Triton 3.4.0 位于 `/root/miniconda3`，复用其环境。
- 新增 Python 依赖 gpustat/PyYAML 等置于数据盘 `example2skill/runtime/python`；pip/npm 缓存也在数据盘。
- tmux 3.2a 与 ACL 工具已安装。
- Node 24.21.0 下载自 nodejs.org，按官方 SHA256 清单校验。
- DeepSeek Harness 0.2.0-rc.2 已安装；保存 package-lock、installed-version、headless-help。尚未调用模型。
- ZCode 官方 Linux 3.14.4 AppImage 已在数据盘解包，原生 CLI 版本 0.16.9；help 验证通过，未调用 GLM。
- Docker 不存在；unshare 返回 Operation not permitted。改用独立无特权 Unix UID；合成跨角色文件读取探针通过。正式 Agent 运行器尚未在模型配置完成后验收。

## 评分连通测试

仅上传 `round0-infrastructure-smoke` 公开 Conv2D 包；没有上传优化答案或 Histogram 材料。候选就是公开 starter，没有编写优化 kernel。

| 环境 | 结果 | 回执 |
|---|---|---|
| 默认 | 正确性失败，严格评分器拒绝出分 | `runs/round0-infrastructure-smoke/starter-smoke.remote.json` |
| `NVIDIA_TF32_OVERRIDE=0` | 三阶段全部通过，单次 3004006.103515625 µs | `runs/round0-infrastructure-smoke/starter-fp32-smoke.remote.json` |

这支持数值精度设置是默认失败的相关因素；没有修改公共 reference、starter、checker 或容差。FP32 开关只用于独立诊断，不能悄悄作为平台等价性证明或已冻结正式实验条件。正式各组应明确固定并记录一致的精度环境。单次计时不是稳定性能估计，更不是方法增益。

第二次查询时远端回执尚未出现；再次启动诊断后因首轮回执已存在而被安全拒绝覆盖。重复启动未生成新成绩，首次成功回执保留。

目前完成的是 CPU 流程测试与 GPU 评分连通测试。M0→GLM→S0→DeepSeek→Conv2D 的真实链路仍等待模型 provider/凭证配置。没有生成正式 S0，没有运行 Histogram，没有做反馈驱动的元 Skill 优化。
