# ROSE5720 P3 MiniDuck V22：分技能训练与命令路由整合

**实验性方案，纯仿真；没有获得实物机器人运行许可。** 不修改老师的模型关节限制、原始评估器、75 维观察量或 10 维动作接口。

## 背景及选择

V21 的 24,576,000 新增样本已经完成，但 `geometry72 + clock96` 中 V18 仍为 32/168，六个 V21 Checkpoint 没有一个达到安全改进标准。V21 自动回退到了 V18，完整 816 项验收仍为 149 项通过、18 项跌倒。

V22 改变了训练组织：

- 后退专家：从 **V18 最终 Checkpoint** 独立训练 16,384,000 样本，70% 左右训练权重集中在后退（非静止命令中 68%），对后退超速和横向漂移单独施加奖励约束。
- 左移专家：从 **同一个 V18 最终 Checkpoint** 独立训练 16,384,000 样本，非静止命令中 68% 为左移，增加完整摆腿后双脚抬升和水平步幅均衡奖励。
- 两者各保存 4 个 Checkpoint，全部用不修改的 `geometry72` + `clock96` 开发测试筛选。
- 只有专项通过数增加、且跌倒和平滑不恶化超过规定量才选择专家；否则相应命令仍由 V18 处理。
- **合成一个 ONNX 文件**：根据 75 维输入的 `observation[6:9]` 命令选择后退专家、左移专家或 V18 基线，输出仍为 10 维。**这是命令路由专家组合，不是网络权重平均，也不是 Policy Distillation（策略蒸馏）。** 单个 ONNX 文件内部可能包含多个网络，不能解释为单一轻量化学生网络。
- 最后用课程原始 816 项评估综合模型；只有在完整通过数超过 V18 的 149 且跌倒不超过 18，或在通过数不低于 149 的同时跌倒少于 18，并保持至少 815 项平滑达标，才保留合成模型；否则自动恢复 V18 并重新评估。独立的训练 Checkpoint 和被拒绝的结果仍然保留。

新训练预算合计 **32,768,000 样本（两条独立分支各 16,384,000，不是一个策略连续训练 32,768,000）**。不应与教师之前已完成的 131,072,000 原始样本预算混淆。

## 操作步骤

**Windows 文件资源管理器**

将 `ROSE5720_V22_SkillSpecialists.zip` 放到 `E:\ROSE5720\`。

**Ubuntu 普通终端**

```bash
conda activate miniduck-training
cd ~/miniducktraining_classroom
mkdir -p ~/rose5720_v22
unzip -q /mnt/e/ROSE5720/ROSE5720_V22_SkillSpecialists.zip -d ~/rose5720_v22
python ~/rose5720_v22/ROSE5720_V22_SkillSpecialists/install_v22.py
```

**Ubuntu 普通终端**

```bash
tmux new -s miniduck-v22
```

**Ubuntu 中 tmux 内**

```bash
bash ~/rose5720_v22/ROSE5720_V22_SkillSpecialists/run_v22_specialists.sh
```

训练执行完后自动导出 ONNX、六个 12 秒方向视频、六组 816 项不改阈值的评估，自动保存到：

`E:\ROSE5720\P3_v22_skill_specialists_results.zip`

## 重要保护及恢复

- 安装器只接受 **V21 完成后的准确源码校验值**；检查 V18 和 V21 完整 Checkpoint，拒绝覆盖。
- V22 训练时按阶段暂时更换训练环境源码；脚本退出后自动恢复 V21 源码备份 `~/miniducktraining_classroom/backups/v22_before_install/classroom_environment.py`。如果遇到断电或强制重启，重新进入 Ubuntu 检查文件后再继续，不要在训练中途修改源码。
- 每个专家的部分训练目录如果存在但未 `complete: true`，脚本会拒绝自动清除或从头覆盖。这是保护数据而非训练无法恢复；应根据剩余 Checkpoint 单独处理。
- 第一条专家运行完、第二条未开始时，可以重新运行同一个脚本：它会跳过完整专家；评估阶段已有文件时将拒绝覆盖。
- 如果需要手动恢复训练环境（Ubuntu 普通终端，确保没有训练在运行）：

```bash
cp ~/miniducktraining_classroom/backups/v22_before_install/classroom_environment.py \
   ~/miniducktraining_classroom/training/classroom_environment.py
```

- 训练期间保持 Windows 不休眠、WSL/TMUX 会话运行；tmux 离开快捷键是 Ctrl+B 然后 D。
- 本地静态检查无法替代你显卡上的 Brax/JAX 完整训练和 ONNX 组合运行验证。合成模型会增加 ONNX 文件体积和推理计算量，后续必须用原始仿真测评，不能直接上实物。

## 关键结果文件

- `outputs/3050ti_v22_backward/`、`outputs/3050ti_v22_left/`：独立 Checkpoint 和 PPO 日志。
- `outputs/v22_specialist_validation/selection.json`：目标方向 28 项测试筛选依据。
- `outputs/v22_specialist_validation/full_decision.json`：完整 816 项通过数及回退判定。
- `student_models/miniduck_v22_selected.onnx` 与同名 `.json`：最终选择的策略及契约。
- `outputs/evaluation_v22_selected/`：最终 816 项官方开发仿真评估。
- `outputs/videos_v22_specialists/`：六方向录像。
- 如果组合模型被淘汰，`outputs/v22_rejected_candidate/` 和 `outputs/evaluation_v22_rejected_candidate/` 会保留它的证据。

**最终材料提醒：** 教师 P3 要求完整的原始训练、日志、导出和仿真质量证据；V22 仅是已完成正式训练后的额外优化实验。完整模拟通过并不代表实物安全认证。
