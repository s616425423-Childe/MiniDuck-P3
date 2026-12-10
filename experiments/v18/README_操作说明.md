# ROSE5720 MiniDuck · V18 PathControl（轨迹约束与步态对称）

## V17 实验结果基线（用户上传的 816 项正式评估）
- V17 训练 16,384,000 新增样本完成；正式完整通过 103/816；动作 RMS 阈值通过 815/816；跌倒 16/816。
- 后退最大难点：左右脚摆腿峰值中位数的评估平均值约 65/39 mm；左移约 56/30 mm。
- 前进非目标方向最大位移不超 5 cm 的案例 29/136；左右转向平移半径不超 8 cm 的案例仅 11/136 与 12/136。

## V18 研究性变更
- 从 V17 最终 Checkpoint `outputs/3050ti_v17_balance/checkpoints/000016384000` 热启动。
- 新增 12,288,000 PPO actor samples；64 并行环境，4 个评估节点，学习率 0.000035。
- 保留 V17 已经起效的**完整步态周期步幅反馈**与第一、第二阶动作平滑惩罚。
- 新增每次运动命令建立的世界位置锚点，连续惩罚**偏离命令轴的累计横向位移**，并限制转向时**机身离起始点的半径**。
- 对过高抬脚增加缓和惩罚，并增强后退、左/右平移、转向的左右脚抬升高度平衡项，避免只让较短一侧继续猛抬。
- 保留教师评估器原始阈值、75→10 动作接口、40 帧接触相位及原始关节安全限制。
- 实验性奖励，**尚未在你的 3050 Ti 上实际验证**；不能保证比 V17 更好，旧结果均保留。

## 安装（Ubuntu 普通终端）

将 ZIP 放在 Windows `E:\ROSE5720\ROSE5720_V18_PathControl.zip`，随后执行：

```bash
conda activate miniduck-training
cd ~/miniducktraining_classroom
mkdir -p ~/rose5720_v18
unzip -q /mnt/e/ROSE5720/ROSE5720_V18_PathControl.zip -d ~/rose5720_v18
python ~/rose5720_v18/ROSE5720_V18_PathControl/install_v18.py
```

## 启动（Ubuntu 普通终端新建 tmux 后，在 tmux 中执行）

```bash
tmux new -s miniduck-v18
bash ~/rose5720_v18/ROSE5720_V18_PathControl/run_v18_path_control.sh
```

运行完毕 Windows 文件：`E:\ROSE5720\P3_v18_path_control_results.zip`。上传结果包后检查是否提高 103/816 正式通过数、减小两侧抬脚差异、缩小偏航/横向漂移和原地转向半径；保留 V17 为回退基线。

如安装器源码校验失败，不要强行覆盖。 如需回退源文件，Ubuntu 普通终端运行：

```bash
python ~/rose5720_v18/ROSE5720_V18_PathControl/restore_v17_code.py
```
