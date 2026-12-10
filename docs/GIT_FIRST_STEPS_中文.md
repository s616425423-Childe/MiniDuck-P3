# Git / GitHub 零基础：以 MiniDuck 为例

- **Git**：本地版本记录工具。`commit` 是一次可回溯的代码快照。
- **GitHub**：放 Git 仓库、让组员协作的平台。它不是 Conda 环境镜像，也不会自动存储忽略的大型 PPO Checkpoint。
- **branch（分支）**：独立修改的实验路线，例如 `experiment/backward`，避免覆盖当前经过验证的主线。
- **clone（克隆）**：组员复制整个 Git 代码与提交历史。
- **pull / push**：拉取 / 上传代码变更。与拉取、上传模型训练数据是两回事。

## 先在新整理好的工程文件夹里操作（Ubuntu 普通终端）

```bash
sudo apt update && sudo apt install -y git
git --version
cd ~/MiniDuck_GitHub_Team_Handoff_Starter
git config --global user.name "你的英文名"
git config --global user.email "你的 GitHub 邮箱"
git init -b main
git status
git add .
git status                 # 检查是否误加入输出、权重、token
git commit -m "Initial MiniDuck research handoff"
```

先在 GitHub 网页建立一个 **Private** 的空仓库，**不要自动创建 README / .gitignore**，以免与本地初始提交冲突。然后（替换真实 URL）：

```bash
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

HTTPS push 可能要求浏览器授权、Credential Manager 或 GitHub token；不要把 token 粘贴到代码文件，GitHub 已不接受普通账户密码直接作为 Git HTTPS 密码。

## 日常实验最常用的 7 条命令

```bash
git status                          # 哪些文件改了
git diff                            # 看具体改动
git switch -c experiment/left-gait  # 新建并切换实验分支
git add training/ configs/ scripts/  # 暂存需要的源码
git commit -m "Improve left gait"   # 固定可追溯的版本
git push -u origin experiment/left-gait  # 分享分支
git pull                            # 同步团队最新变更
```

不要把所有历史 V1–V33 的输出和 Checkpoint 都 commit 进 Git；如已有大文件提交到 Git 历史，光加入 `.gitignore` 无法从历史删除它们。

## GitHub 组织建议

Private 仓库 + 邀请组员为 Collaborator。用 GitHub Issues 记录每个方向的待解决问题（例如后退横滚、后退超速、左移对称）。每条独立训练实验使用一个 branch；完成评估再通过 Pull Request 合并。模型二进制通过受控的 Release 附件或团队共享盘传递，建议加 SHA-256 和 provenance manifest。

## 不要公开的内容

未经授权的课程课件和评估代码、组内私有硬件参数、账号口令、SSH 密钥、个人网络配置、训练日志中的敏感数据、老师专有资源。第三方源码应保留 `THIRD_PARTY_NOTICES.md` 与 `licenses/`，公开前确认源代码与数据发布许可。
