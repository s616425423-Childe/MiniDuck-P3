# MiniDuck 组员交接操作指南

## 交付件（必须两份）

1. **Git 仓库**：当前工程源码、实验版本快照、环境锁定清单、V28 ONNX 和使用说明。
2. **`MiniDuck_Checkpoint_Handoff.tar.gz`**：原电脑的 V18 / V22 左移 / V28 前进 PPO Checkpoint 权重与 provenance 信息。**这个文件需要由原训练电脑运行导出脚本生成**；仅克隆 Git 仓库不能获得 PPO 权重。

请优先把仓库设为 GitHub **Private**，邀请组员。原课堂程序含第三方与课程材料，不确认许可之前不要公开发布。Checkpoint 不要直接反复 commit 到普通 Git 历史；用私有共享文件夹或 GitHub Release 附件提供。勿上传 SSH 密钥、access token、私人配置或整个 Conda 目录。

## A. 原训练电脑（Ubuntu，普通终端）

**不要直接修改你目前正在使用的 `~/miniducktraining_classroom` 工程。** 先把本 ZIP 解压成一个全新的 `~/MiniDuck_GitHub_Team_Handoff_Starter` 文件夹，在该文件夹中建立 Git 仓库；原项目继续保持原样。导出脚本通过 `--project` 指向原项目，读取真实 Checkpoint。

项目根目录下运行：

```bash
conda activate miniduck-training
cd ~/MiniDuck_GitHub_Team_Handoff_Starter
python scripts/export_checkpoints.py \
  --project "$HOME/miniducktraining_classroom" \
  --dest /mnt/e/ROSE5720/MiniDuck_Checkpoint_Handoff.tar.gz
```

脚本要求 3 个必需 Checkpoint 均存在，检查 PPO 配置文件和真实权重，生成 SHA-256 manifest；如果缺少，会**报错而不是制造一个不完整的“可续训包”**。它会尝试额外包含 V27 后退种子 Checkpoint（若存在），方便后续继续研究后退。

**不要**把过去的 `P3_vXX_results.zip` 当成 PPO 权重包，它们主要用于报告/ONNX/录像。

Git 初始化、commit、push 全部在**新起步工程文件夹**内完成。任何原有的 V1–V33 训练文件都不需要迁移或删除。

## B. 组员新 Ubuntu（普通终端）

1. 安装 Git、Miniforge、NVIDIA 驱动。原始工程建议 Ubuntu 22.04/24.04、NVIDIA CUDA GPU。实际 Python 与依赖以 `environment/server.lock.txt`、`environment/cuda13.txt` 为准；原始 README 指定 Python 3.13.11/JAX 0.9.2/CUDA 13 路线，并不保证适用所有显卡和驱动。依赖安装需要联网。
2. 克隆你分享的**私有** Git 仓库，建议位置：`~/miniducktraining_classroom`（路径和目录名与本地硬编码兼容）。

```bash
cd ~
git clone https://github.com/OWNER/REPO.git miniducktraining_classroom
cd ~/miniducktraining_classroom
```

将 `OWNER/REPO` 替换为真实私有仓库 URL。**不要**让 `git clone` 覆盖同名旧工程。

3. 创建独立环境（示例，实际依赖以工程锁定文件为准）：

```bash
conda create -n miniduck-training python=3.13.11 pip -y
conda activate miniduck-training
python -m pip install -r environment/server.lock.txt
python -m pip install -r environment/cuda13.txt
python -m pip check
nvidia-smi
```

4. 把从你收到的 `MiniDuck_Checkpoint_Handoff.tar.gz` 复制进 Ubuntu 可访问路径，校验并导入：

```bash
cd ~/miniducktraining_classroom
python scripts/import_checkpoints.py \
  --archive /path/to/MiniDuck_Checkpoint_Handoff.tar.gz \
  --project "$PWD"
```

已存在同名但哈希不一致的文件会拒绝覆盖。

5. 选择要继续的运动技能，例如前进：

```bash
python scripts/prepare_skill.py --skill forward
python scripts/warmstart_ppo.py --skill forward \
  --samples 2048000 --output outputs/teammate_forward_001
```

也可用 `--skill left` 和 `--skill base` 分别从 V22 左移、V18 基础权重继续研究。脚本只会新建输出目录；从零训练不会自动发生。**这是 PPO 权重热启动，优化器重新初始化**；新实验采样预算与历史累计采样要分开记录。

6. **验收**：核对 `outputs/teammate_forward_001/run_config.json` 中 `restored_from`、`from_random_weights:false`、新增样本数及 `progress.json` 的 Checkpoint；按原工程 `docs/ASSESSMENT.md` 评估，不修改教师验收阈值。先验证训练链路和模型接口，再做正式预算。

## C. 离线传递（不使用 GitHub）

把本仓库完整文件夹压成一份 ZIP，再加上 **Checkpoint Handoff.tar.gz**，通过团队共享盘分别传给组员。只发 GitHub 自动生成的 Source ZIP 仍然缺少 Checkpoint。

## D. 一定要区分三种文件

- `model/*.onnx`：用于推理与课程评估。V28 是多个技能网络经 ONNX 路由组成，不是一个可直接恢复 PPO 优化器的状态。
- `outputs/.../checkpoints/...`：PPO 训练中间权重；从这个目录重新加载 actor / critic / 归一化参数。
- `environment/server.lock.txt` + 源码版本：恢复软件行为的先决条件。完全复制整个 Conda 文件夹未必可移植，且可能包含本地路径。

## E. 重要限制

`export_checkpoints.py` 只有在原训练电脑上的三个 Checkpoint 真实存在时才会生成接力包；本起步 ZIP 只来自此前对话提供的原始工程和评估 ZIP，**并不包含这些 PPO 权重**。初始自检、JAX 编译、MuJoCo、真实同机热启动仍需组员运行验证。课程仿真验收通过率不能当作真实机器人的安全证明。
