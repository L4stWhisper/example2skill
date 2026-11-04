# GPU 实验代码

- `lab/`：当前正式自动流程。`loop.py` 为 Conv2D 训练，`native_backend.py` 为独立 Unix UID 执行，`prepare_holdout.py` / `heldout.py` 为一次性 Histogram 测试。
- `manifests/`：训练和测试的公开文件白名单。
- `model_config.py` / `native_config.py`：读取环境变量和生成角色独立配置；凭证在 `.env`，模板在 `.env.example`。
- `baseline.py` / `run_agent.py` / `run_unix_agent.py`：较早的显式分阶段运行器及其测试。正式直接 S 流程以 `lab/` 为准。
- `probe_models.py` / `probe_stream.py` / `harness_probe.py`：模型与工具链连通检查。
- `legacy/`：旧环境安装、首轮启动和调试脚本，仅保留历史，不用于当前实验。

输出统一位于仓库 `outputs/gpu/`，可交付 Skill 位于 `artifacts/gpu-kernel-opt/`。服务器既有目录不随本地整理改变。当前协议见 [docs/gpu/PROTOCOL.md](../../docs/gpu/PROTOCOL.md)。
