# GPU 自动实验模块

当前服务器是 AutoDL，部署说明见 [AUTODL.md](AUTODL.md)。旧实验室部署文档在 [历史目录](../../../docs/gpu/history/LAB-README.md)，不能覆盖当前配置。

- loop.py：Conv2D 直接优化任务 Skill 的训练循环；已在第二轮达标。
- native_backend.py：新 Unix UID、独立 HOME、输入只读、答案权限探针和整体超时。
- prepare_bundle.py：训练包生成；config-autodl.json 为当前配置。
- prepare_holdout.py / heldout.py：一次性 Histogram 公开包与执行流程，须先有用户对具体 Skill 哈希的审核通过记录。
- monitor.py / inspect-*.py：只读状态与工具事件检查。
- setup-autodl.sh / start-autodl.sh：AutoDL 运行时与 tmux 训练启动脚本。
- Dockerfile / build.sh / start.sh / config.json：旧实验室 Docker 后端，保留支持，不是当前运行入口。

统一协议见 [当前协议](../../../docs/gpu/PROTOCOL.md)，输出见仓库 outputs/gpu/，可审核 Skill 见 artifacts/gpu-kernel-opt/。
