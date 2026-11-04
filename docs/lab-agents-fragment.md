<!-- BEGIN SUNJH LAB SERVER GUIDANCE -->
## sunjh 实验室服务器（用户于 2026-10-04 要求持久保留）

仅在涉及该用户的实验室服务器或部署 GPU 实验时应用。先读 Codex home 下的 `lab-server-guide.md`（当前为 `C:/Users/86157/.codex/lab-server-guide.md`），其中包含完整节点、网络、SSH 配置与来源说明。

- 账户 `sunjh`；本项目计划使用 `laba100` = `192.168.2.241`，A100 80 GB × 2，必须 VPN；VPN 具体指南尚未提供，连接未验证。
- `lab157` = `10.103.10.157` 为入口；`lab158` = `10.103.10.158` 经 `ProxyJump lab157`；四台 3090 均需校园网。用户于 2026-10-04 确认四台均已修复；`lab151`/`lab154` 原先未开通的账户是否补开通仍待确认。
- `/home/sunjh` 仅放代码/配置。数据、权重、实验输出、日志、Conda 环境及大缓存放 `/data/sunjh`；lab154 的特殊路径是 `/date/sunjh`，不要自行纠正。
- 启动任何 GPU 程序前执行 `gpustat` 查看占用；不得在显存已满的 GPU 上强行启动。用户于 2026-10-04 确认四台 3090 的 `nvidia-smi` 已恢复可用，可正常使用，不再适用旧的命令不可用限制；A100 工具状态另行实查。
- 长时间训练/实验必须用 `tmux` 或 `screen`。结束后清理确认不再需要的中间 checkpoint，保留最终结果和复现证据。
- 优先密钥 `~/.ssh/id_ed25519`（客户端路径）；A100 配置含 `LocalForward 16080 127.0.0.1:6080`。这些是提供的配置，不代表已经部署或连接成功。
- 不把密码、私钥或 API key 写入长期记忆、项目或日志。用户提供的初始密码不保存在这些文件中。
- 涉及 Example2Skill 时，运行包和 `bench.py` 的 episode/runs、评分状态与输出必须位于数据盘；24h 执行预算另由运行器实施。
<!-- END SUNJH LAB SERVER GUIDANCE -->
