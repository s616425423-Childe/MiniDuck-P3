# MiniDuck 从零训练与部署教材

本项目面向第一次使用强化学习服务器的学生。目标是训练一只无头 MiniDuck，完成前进、后退、左平移、右平移、左转和右转，并在真实机器人上用键盘操作。

**交付包不提供老师的 ONNX、PT、checkpoint 或教师动作标签。** 每位学生从随机初始化的 actor、critic 和观测归一化统计开始。训练期间生成的 checkpoint 是学生自己的作业。

这里的 `model` 有两个不同含义：XML/STL 是机器人的结构与物理描述，必须提供；ONNX/checkpoint 是训练得到的策略权重，由学生自己生成。`data/reference/motion.npz` 是程序化参考步态，`geometry_bank.npz` 是物理扰动参数，不是神经网络。

## 目录与阅读顺序

```text
miniducktraining_classroom/
  README.md                    本文：空服务器到训练、推理、录像
  docs/TRAINING_PARAMETERS.md   reward、课程、随机化、PPO 参数
  docs/ROBOT_DEPLOYMENT.md      香橙派系统、接线、标定、键盘部署
  docs/TROUBLESHOOTING.md       常见错误与排查顺序
  docs/ASSESSMENT.md            分阶段检查与学生作业验收
  configs/                     网络、训练预算和输入输出约定
  data/                        参考步态、物理扰动和结构参数
  training/                    MuJoCo/MJX 训练环境与评价器
  deployment/                  无头香橙派真实机器人运行时
  vendor/                      随包锁定的 Brax/Playground Python 源码
  environment/                 安装依赖与软件版本记录
  tools/                       自检、训练、推理、录像、日志工具
```

先完成本文的第 1 至第 8 节，再读部署文档。不要上来就执行 `turnon.py`。

## 1. 准备设备

需要三部分：自己的电脑、训练服务器、组装完成的机器人。自己的电脑用于 SSH、看视频和编辑文件；服务器负责训练；香橙派只负责真机推理，不运行 PPO。

建议服务器配置：

| 项目 | 建议 |
|---|---|
| 系统 | Ubuntu 22.04/24.04，x86_64 |
| GPU | 支持 CUDA 的 NVIDIA 显卡，建议至少 12 GB 显存 |
| 内存 | 建议 32 GB 或更多 |
| 磁盘 | 至少 40 GB 可用，建议 80 GB，用于环境、缓存和作业 |
| 网络 | 能访问 Python 包源，服务器开放 SSH |

参考机器是 RTX 3060 Laptop 6 GB。小显存需要先跑自检，必要时减小并行数；不要把建议配置当作已经在所有型号上实测通过。

课堂用机器人：无头 MiniDuck、10 个 STS3215 舵机、BNO055 IMU、两个真实脚底微动开关、Orange Pi Zero 2 W、与硬件相匹配的电源和急停。机器人的质量、零位和传感器方向要和模型约定一致。

## 2. 从打开终端开始连接服务器

在服务器本机打开终端，安装基础工具：

```bash
sudo apt update
sudo apt install -y openssh-server git curl wget unzip rsync tmux htop \
  build-essential ffmpeg libgl1 libegl1 libglfw3 libosmesa6
sudo systemctl enable --now ssh
hostname -I
whoami
```

记下输出的用户名和局域网 IP。在自己的电脑打开终端连接，例如：

```bash
ssh student@192.168.1.100
```

`student`、`192.168.1.100` 都是示例，替换成你自己的值。首次连接核对指纹后确认。输入密码时屏幕不显示字符，是正常行为。

云服务器还需要在服务商控制台设置 SSH 的入站规则。优先只允许自己的 IP，不要为了训练关闭整个防火墙。先用密码登录成功，再按学校要求配置 SSH 密钥。

## 3. 上传并校验项目

在自己的电脑终端操作，不是在已登录的服务器终端里：

```bash
scp miniducktraining_classroom.tar.gz student@192.168.1.100:~/
scp miniducktraining_classroom.tar.gz.sha256 student@192.168.1.100:~/
```

回到服务器终端：

```bash
cd ~
sha256sum -c miniducktraining_classroom.tar.gz.sha256
tar -xzf miniducktraining_classroom.tar.gz
cd ~/miniducktraining_classroom
python3 tools/verify_release.py
```

应看到校验成功。整个目录可以放在其他位置，不要求用户名叫 `robot`，也不要求存在老师电脑上的其他工程。路径里尽量不要使用空格。

## 4. 配置 NVIDIA 驱动

在服务器执行：

```bash
nvidia-smi
```

必须看到显卡型号和驱动版本。若命令不存在，在服务器本机按 Ubuntu 推荐驱动安装并重启；云服务器优先使用服务商的 NVIDIA GPU 镜像，不要重复覆盖已有驱动。

```bash
sudo apt install -y ubuntu-drivers-common
ubuntu-drivers devices
```

核对推荐驱动支持自己的显卡后，按系统说明安装。驱动升级需要管理员处理，并可能需要关闭或正确配置 Secure Boot。

本教材默认锁定 JAX 0.9.2 的 CUDA 13 安装路线。JAX 官方说明 CUDA 13 需要 Linux 驱动至少 580，并有显卡架构要求；不符合时不要强行执行默认安装，可按官方文档选择匹配版本，之后重新跑全部自检。[JAX 安装说明](https://docs.jax.dev/en/latest/installation.html)

`nvidia-smi` 的 `CUDA Version` 表示驱动支持能力，不代表你已经手动安装了所有 CUDA 工具包。本教材使用 pip 提供的 CUDA 依赖，不需要额外安装 Isaac Gym。

## 5. 创建独立 Python 环境

已有 conda 的同学跳过安装 Miniforge，直接创建环境。没有 conda 时，在服务器执行：

```bash
cd ~
curl -L -o Miniforge3-Linux-x86_64.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
curl -L -o Miniforge3-Linux-x86_64.sh.sha256 \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh.sha256
sha256sum -c Miniforge3-Linux-x86_64.sh.sha256
bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda init bash
```

新开终端或重新连接后：

```bash
conda create -n miniduck-training python=3.13.11 pip -y
conda activate miniduck-training
cd ~/miniducktraining_classroom
python -m pip install --upgrade pip
python -m pip install -r environment/server.lock.txt
python -m pip install -r environment/cuda13.txt
python -m pip check
```

所有 `pip` 都写成 `python -m pip`，避免把包安装进另一个环境。不要使用 `sudo pip`。第一次下载可能需要较长时间和数 GB 空间。

设置当前终端的环境变量：

```bash
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1
```

不要把老师整个 `base` 环境复制给别人，也不要把旧的 `PYTHONPATH` 指向其他鸭子工程。入口会优先使用随包提供的 Brax/Playground 源码，其余依赖由当前环境提供。

主要锁定版本为 Python 3.13.11、JAX/JAXlib 0.9.2、MuJoCo/MJX 3.6.0、Brax 0.14.2、Flax 0.12.6、ONNX Runtime 1.24.4。`server.lock.txt` 还锁定全部传递依赖；`server.txt` 是较短的核心依赖清单。详细记录见 `environment/`。

安装时 NumPy 2.4.0 可能提示发行版被撤回的兼容性警告。本包为保持数值环境一致而显式固定此版本，文件仍可按精确版本安装；不要忽略其他安装错误，也不要未经对照就把所有库升级为最新版。

## 6. 训练前自检

```bash
cd ~/miniducktraining_classroom
python tools/verify_release.py
JAX_PLATFORMS=cuda,cpu python miniduck.py doctor --require-gpu
python miniduck.py preflight --envs 8 --steps 4 --output outputs/preflight.json
python miniduck.py train --output outputs/first_walk --plan
```

检查以下内容：

- `doctor` 显示 GPU、10 个动作、75 维 actor、175 维 critic。
- 自检完成，状态没有 NaN/Inf，参考步态和物理参数校验通过。
- 训练计划显示 `from_random_weights: true`、`restore_checkpoint_path: null`。
- 计划没有读取老师 checkpoint，没有教师重放。

先做一次极短训练链路检查：

```bash
python miniduck.py train --smoke --output outputs/smoke
```

该命令只有 1,280 个环境采样，用来验证随机初始化、优化器、保存与读取，不用于学会走路。正式训练不会读取它。

首次 JAX 编译会持续一段时间，显存有占用而日志暂时没有新采样不一定是卡住。另一个终端可执行 `nvidia-smi`。只有 `metrics.jsonl` 的 `steps` 增长才代表新增训练采样。

## 7. 从零开始正式训练

### 7.1 启动

建议使用 tmux，关闭 SSH 窗口不会让训练中断：

```bash
tmux new -s miniduck-training
conda activate miniduck-training
cd ~/miniducktraining_classroom
mkdir -p outputs
python -u miniduck.py train --output outputs/first_walk 2>&1 | tee outputs/first_walk.console.log
```

按 `Ctrl-B` 后松开，再按 `D` 离开 tmux。重新连接时：

```bash
tmux attach -t miniduck-training
```

不要为了再看日志重复启动同一条训练命令。输出目录必须全新，程序不会静默覆盖已有训练。

### 7.2 课程顺序

默认总预算 **131,072,000 个环境采样**，512 个并行环境，10 个保存间隔。这不是“131072000 轮 PPO”，也不是老师旧日志的累计轮次。

`训练年龄 = 全局环境采样数 / 并行环境数`，默认最终年龄约 256,000 步/环境。课程年龄跨 episode 保留，摔倒重置不让课程退回起点。

| 阶段 | 大致全局采样 | 训练重点 |
|---|---:|---|
| 基础探索 | 0 至 7,680,000 | 六方向都有，低速起步，参考姿态/接触帮助发现交替动作 |
| 交替步态过渡 | 7,680,000 至 25,600,000 | 逐步退出关节姿态引导，转为真实接触与离地净空约束 |
| 扰动增强 | 25,600,000 至 51,200,000 | 运动与走直约束保留，物理随机化和 push 继续增长 |
| 鲁棒性巩固 | 51,200,000 至 131,072,000 | 完整随机化与接触/舵机历史扰动，保留六方向训练 |

这些是连续课程，不需要学生拿老师的模型切换训练。六方向从一开始就一起采样，不是只训练左移再遗忘前进。具体哪些量渐增、哪些从一开始就存在，见参数文档，不要理解成所有误差都统一缩小十倍。

不要只看总 reward 判断会走。每个保存点都应按第 8 节导出并抽查；完整验收见 `docs/ASSESSMENT.md`。发现站着混分、单腿不动或持续摔倒，先分析指标与录像，不直接上真机。

### 7.3 查看进度与预计时间

在另一个终端：

```bash
cd ~/miniducktraining_classroom
tail -n 5 outputs/first_walk/metrics.jsonl
python tools/status.py outputs/first_walk
find outputs/first_walk/checkpoints -maxdepth 1 -type d
```

输出包括实际新增采样、近似课程年龄、保存点和各项奖励。`progress.json` 在保存点更新，保存点之间优先看 `metrics.jsonl`。

不要提前承诺固定训练小时数。待有两个非零采样日志点后，用它们的采样差除以时间差估算吞吐，再计算剩余时间；首次编译、保存和离线测试还要另外计时。不同服务器不能直接照搬老师的耗时。

### 7.4 改什么参数

先读 `docs/TRAINING_PARAMETERS.md`。预算、并行数、学习率在 `configs/train_scratch.json`；环境课程在 `training/classroom_environment.py`；最终 reward 在 `training/stability_priority/environment.py` 和 `training/stability_recovery.py`。

第一次完整作业先使用默认配置。需要对照实验时复制配置，例如：

```bash
cp configs/train_scratch.json configs/my_experiment.json
nano configs/my_experiment.json
python miniduck.py train --config configs/my_experiment.json --output outputs/my_experiment --plan
```

确认计划后去掉 `--plan` 才真正训练。不要在训练运行过程中修改源码。

## 8. 导出、推理、可视化和录像

### 8.1 选择学生自己的保存点

```bash
ls outputs/first_walk/checkpoints
```

默认正式训练最后一个目录为 `000131072000`。训练中途请使用已经保存完成的目录，不要用尚未写完的文件。示例：

```bash
python miniduck.py export \
  outputs/first_walk/checkpoints/000131072000 \
  student_models/miniduck_policy.onnx
```

导出器会同时生成 `miniduck_policy.onnx` 和同名 `miniduck_policy.json`。JSON 包含输入输出顺序、归一化/动作合同和校验值，不能丢掉或拿其他模型的 JSON 混用。导出会做 514 条 ONNX/Brax 对照；已有文件不会覆盖。

从零作业不是 PT 格式：训练保存 Brax/Orbax checkpoint，部署导出 ONNX。不要把任意 PT 仅改后缀作为 ONNX。

### 8.2 只看机器人结构

在有桌面的 Linux 电脑上：

```bash
python miniduck.py view --model-only
```

这是 MuJoCo 原生查看器，检查身体、腿、脚、碰撞几何及初始倾斜站姿。包中的 XML 是 MJCF，不是 URDF；本项目训练使用 MuJoCo/MJX，不使用 Isaac Gym。

### 8.3 看学生自己训练的策略

```bash
python miniduck.py view --policy student_models/miniduck_policy.onnx
```

点击仿真窗口使其获得键盘焦点：上下箭头前后、左右箭头侧移、Q/E 旋转、0 停止、R 重置。仿真查看器的方向命令按一次持续，和真机终端的按住/续键机制不同；不要混淆。窗口右上角关闭即可退出。

也可以一开始给固定命令：

```bash
python miniduck.py view --policy student_models/miniduck_policy.onnx \
  --command 0.04 0 0 --seconds 12
```

### 8.4 没有桌面的服务器做推理

```bash
python miniduck.py view --policy student_models/miniduck_policy.onnx \
  --headless --seconds 8 --command 0.04 0 0
```

没有弹窗是正常的。要看画面，用下一条录像命令再下载视频，不需要为训练开远程桌面。

### 8.5 录制视频

```bash
MUJOCO_GL=egl python miniduck.py record \
  --policy student_models/miniduck_policy.onnx \
  --seconds 12 --command 0.04 0 0 --video outputs/videos/forward.mp4
```

替换命令分别录六方向：前进 `[0.04,0,0]`、后退 `[-0.04,0,0]`、左移 `[0,0.06,0]`、右移 `[0,-0.06,0]`、左转 `[0,0,0.25]`、右转 `[0,0,-0.25]`。不要只展示最好的一段。

EGL 不可用时，可在另一个进程改为 `MUJOCO_GL=osmesa`；不要在 JAX 训练终端随意改 CUDA 库路径。下载视频到自己的电脑：

```bash
scp student@192.168.1.100:~/miniducktraining_classroom/outputs/videos/forward.mp4 .
```

MuJoCo 的 Python viewer 和渲染由官方 Python 包提供，无需旧版 `mujoco-py`。[MuJoCo Python 文档](https://mujoco.readthedocs.io/en/stable/python.html)

## 9. 离线压力测试

先测时序和基本扰动：

```bash
python miniduck.py evaluate --policy student_models/miniduck_policy.onnx \
  --suite clock96 --output outputs/evaluation/clock96.json
python miniduck.py evaluate --policy student_models/miniduck_policy.onnx \
  --suite pressure120 --output outputs/evaluation/pressure120.json
```

其余测试依次为 `response48`、`geometry72`、`combined144`、`history336`。其中组合测试必须引用同一个模型先完成的几何报告：

```bash
python miniduck.py evaluate --policy student_models/miniduck_policy.onnx \
  --suite geometry72 --output outputs/evaluation/geometry72.json
python miniduck.py evaluate --policy student_models/miniduck_policy.onnx \
  --suite combined144 --geometry-reference outputs/evaluation/geometry72.json \
  --output outputs/evaluation/combined144.json
```

每个输出文件只创建一次，重测时换新文件名。报告里分开看 `falls`、`motion_passed`、`gait_acceptance_passed`。没有摔倒不等于走得好，更不等于真实机器人的全部验收已完成。详见作业验收表。

## 10. 部署学生自己的机器人

必须先完成环境、训练、导出、六方向仿真检查，再阅读并执行：

[香橙派完整部署教程](docs/ROBOT_DEPLOYMENT.md)

部署包不附老师的 `duck_config.json`、IMU 标定或模型。每只机器人都有自己的舵机零位、接线和传感器标定。不要通过复制老师 offset 或放大动作限幅来让自己的机器人“看起来能走”。

真机命令保留 W/S、A/D、Q/E 和空格/P。默认暂停，无方向命令时回初始姿态保持；退出或保护停止会断力矩，测试者必须准备接住机器人。

## 11. 作业提交

每位学生提交配置文件、训练日志、保存点编号、导出的 ONNX 与 JSON、六方向视频、完整测试报告、自己的硬件标定记录和实机日志。老师的版本名不作为评分依据，比较的是相同指令、地面条件和测量方法下的真实结果。

不得将只通过软件自检的策略直接当作已验收成品。课程目标是逐项达到验收标准；强化学习有随机性，应按 checkpoint 的实际结果筛选，而非把训练跑完视为自动合格。
