# Current deployment: AutoDL (2026-10-04)

Status update (2026-10-06): Conv2D completed with `training_target_met`;
independent median 4591.411 us versus suboptimal 5867.179 us. Histogram is
prepared but awaits explicit human review. The latest SSH check was refused;
recheck power/endpoint before deployment. Local artifacts have moved to
`outputs/gpu/` and `artifacts/gpu-kernel-opt/`; remote historical paths stay fixed.

The user replaced laba100 with `ssh -p 35546 root@region-9.autodl.pro`.
The lab retry watcher was stopped. This fresh server has one A100-PCIE-40GB,
GPU 0, UUID `GPU-f17f89bf-1869-9c98-381c-a4084990393a`.

Configuration: `config-autodl.json`. Data, runtimes, logs and role workspaces
live under `/root/autodl-tmp/example2skill`. The loop base is `direct-v1`.
The loop runs in tmux session `e2s-direct-loop`; inspect `direct-v1/status.json`
and `logs/direct-loop.log`. Setup uses `setup-autodl.sh`; startup uses
`start-autodl.sh`. Never start a second loop alongside the active one.

Shared build fix (2026-10-06): provision Ninja 1.13.2 in
`runtime/ninja-1.13.2/bin`. Native GPU executor/evaluator roles prepend this
public tool path and check Ninja, nvcc and c++ under the actual role identity
before execution. Record `runtime-preflight.json`; a failed preflight stops
the role. Private HOME/cache isolation remains in place. The frozen Histogram
submission independently reproduced 21.504 us after this dependency repair;
the first fallback result is retained. Future bootstrap installs the versioned
Ninja binary in its own directory to avoid pip target/bin merge omissions.

This server uses fresh unprivileged Unix accounts per author, reviewer,
executor and evaluator invocation, with private directories and separate HOME.
Executor input trees are root-owned and read-only; the sticky workspace root
prevents replacing those inputs. Permission probes verify that the executor
cannot read the exemplar, control answer or shared model credentials.
This is filesystem/identity isolation, not a Docker network namespace.

Z-code/GLM-5.3 and DeepSeek Harness/deepseek-flash both passed real file-tool
smoke tests. GLM uses the local computer's SSH reverse forward on remote
127.0.0.1:18083; the computer and its access to the GLM gateway must stay online.
Credentials are private and excluded from bundles and feedback.

The experiment policy is unchanged: example case + Conv2D feedback + existing
Skills inform direct author revisions of general Skill S. M is frozen.
Histogram remains sealed. Controls are measured anew on this server; old
AutoDL results are historical only. Three bounded rounds are configured,
with a maximum 24 hours per fresh executor.
