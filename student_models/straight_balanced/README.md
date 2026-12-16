# MiniDuck 直线折中版 · 两米仿真复测

本目录只包含一个策略版本。请同时保留 [miniduck_policy.onnx](miniduck_policy.onnx) 和 [miniduck_policy.json](miniduck_policy.json)，文件名保持一致。同目录的 [simulation_results.json](simulation_results.json) 记录本机仿真汇总。

基于主分支 `106e66d` 的 V28，仅替换纯前进策略，其他五个方向沿用原版。网络使用 75 维观测、40 步相位周期和 10 维动作。两个存档来源路径已缩短，推理不依赖本地训练目录。此处仅提供推理权重，继续 PPO 训练仍需原始 checkpoint。

## 从仓库根目录复测

如尚未取得此分支，在单独的空目录下用以下命令下载。在已有工程中也可直接从本分支取得本目录。按仓库 [环境说明](../../README.md) 准备依赖并激活组内训练环境。

```bash
git clone --single-branch -b codex/miniduck-straight-balanced https://github.com/s616425423-Childe/MiniDuck-P3.git MiniDuck-balanced
cd MiniDuck-balanced
```

在仓库根目录执行以下命令。前两项检查文件和 12 秒无窗口仿真。第三项逐个复测 40 个起步相位，最后一行输出统计结果。

```bash
P=student_models/straight_balanced/miniduck_policy.onnx
sha256sum "$P"
python miniduck.py view --headless --policy "$P" --seconds 12 --command 0.06 0 0
python student_models/straight_balanced/check_straight.py
```

ONNX SHA-256 为 `ca89e16f17a931e34c674562ca91fe3dba7bc37acf6087c894da4451c99168a4`。

另测仓库自带的 clock96 套件时，请使用新的输出路径。

```bash
mkdir -p outputs
python miniduck.py evaluate --policy "$P" --suite clock96 --output "outputs/balanced_clock96_$(date +%s).json"
```

## 本机参考值

| 测试 | 原 V28 | 本版 |
|---|---:|---:|
| 标称两米到达 | 40/40 | 40/40 |
| 两米平均用时 | 30.74 秒 | 29.84 秒 |
| 平均最大横偏 | 13.81 cm | 4.94 cm |
| 最差横偏 | 17.20 cm | 7.01 cm |
| 前进步态通过 | 64/136 | 81/136 |
| 六方向步态通过 | 185/816 | 202/816 |
| 六方向摔倒 | 18 | 18 |

两米复测使用标称地面、摩擦系数 0.6、前进指令 0.06 m/s 和起步相位 0 至 39。以初始航向上的前进距离首次达到 2 m 为准，限时 50 秒。每次取轨迹最大绝对横偏，再对 40 次求平均。两版均零摔倒。这里没有判定赛道边界。clock96 本版通过 29/96，摔倒 1 次。不同软件版本可能影响结果。

**测试限制**　仅在 MuJoCo 验证，未验证真机。压力测试 42 组中 40 组到达，但最大横偏达 2.38 m。另测全幅传感器偏差时只有 15/20 到达。后退和转向仍有摔倒。请记录模型哈希、环境、到达数、用时、横偏、跌倒与出界情况，区分仿真和真机结果。
