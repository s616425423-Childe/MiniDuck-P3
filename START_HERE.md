# MiniDuck locomotion — team handoff (V28 validated baseline)

**先读 `docs/TEAM_HANDOFF_中文.md`。** 本仓库基于使用者提供的 `miniducktraining_classroom.tar.gz`，附加了 V18/V22/V28 的实际训练脚本快照、V28 已评估的 ONNX、以及训练 Checkpoint 的导出/导入工具。

> **Important**: 这是一个**供课题组内部使用的交接起点**，不是声称能在新设备上零配置运行的 Docker 镜像。没有本地 `outputs/.../checkpoints/...` 真实权重文件就不能继续 PPO。原始课程包还包含第三方与课堂材料；未经授权请将 GitHub 仓库设为 **Private**，不要公开分发。保留 `THIRD_PARTY_NOTICES.md` 和 `licenses/`。

## 已验证（来自上传的课程评估记录）

- V28 selected composite ONNX (`models/baseline_v28/`)：完整通过 **185/816**、跌倒 **18/816**、动作平滑达标 **816/816**。这些是仿真开发/课程评估，**不代表真机安全认证**。
- 选中的 V28 主要由 V18 基础策略、V22 left_02 左移专家与 V28 forward_03 前进专家组成。
- V29~V32 实验最终均回退 V28；V33 是尚未在本交接中验证的融合方案。

## 快速定位

| 文件夹 | 作用 |
|---|---|
| `training/`, `tools/`, `configs/`, `vendor/`, `data/` | 教师原始课堂工程与锁定依赖 |
| `experiments/v18/`, `experiments/v22/`, `experiments/v28/` | 对应的真实历史训练脚本与奖励源码 |
| `models/baseline_v28/` | 已验证 V28 ONNX + 元数据（用于推理/评估，不是 PPO Checkpoint） |
| `scripts/export_checkpoints.py` | 在原训练电脑收集真正的 PPO Checkpoint 和环境元数据 |
| `scripts/import_checkpoints.py` | 组员校验并放回原有相对路径 |
| `scripts/prepare_skill.py` | 为继续某个专项步态准备准确的奖励源码与配置 |
| `scripts/warmstart_ppo.py` | 从已有权重热启动新 PPO 训练，自动生成新输出目录 |
| `docs/TEAM_HANDOFF_中文.md` | 从 Git clone 到运行的完整操作步骤 |
| `docs/GIT_FIRST_STEPS_中文.md` | 零基础 Git / GitHub 教程 |

⚠️ **恢复能力**：历史脚本将已有 actor / critic / normalization 权重载入后继续采样，但 PPO optimizer 状态和仿真状态不恢复。因此是 **weight warm start**，不等同于训练中断瞬间无缝续跑。

**状态说明**：本工程包的代码已做静态和导入/导出测试，但无法在当前环境替组员完成 CUDA/JAX 真实训练。使用前需在自己的 Ubuntu 校验依赖、GPU 和复现一致性。
