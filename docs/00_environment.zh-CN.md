# 00 · 环境搭建（Windows + WSL2）

[English](00_environment.md) · **简体中文**

这一章的目标：在 Windows 11 笔记本上，通过 WSL2 装好**两套**训练环境，跑通一次冒烟测试，再测出这台电脑的训练速度。

- microduck_rl（mjlab 1.3）：走路基线（第 2 章）和录动作（第 5 章）
- mjlab_research（mjlab 1.6）：跟踪任务的训练和评测（第 3–7 章）

## 1. 为什么用 WSL2:

Lerobot 项目用原生 Windows，因为它要直接接串口和摄像头。这个项目**只做仿真**，不需要任何硬件接口。
但训练框架 mjlab 底下是 **MuJoCo Warp**：用 NVIDIA Warp 写的 GPU 版 MuJoCo，几千个机器人同时在显卡上仿真。上游仓库的文档和命令都是按 Linux 写的 → 所以用 WSL2。
WSL2 是什么：Windows 里的一个真 Linux，能直接用 Windows 的 NVIDIA 驱动跑 CUDA。

| 方案 | MuJoCo Warp | CUDA | 结论 |
|---|---|---|---|
| 原生 Windows | 上游没说支持，我们也没测过 | 可用 | 不走这条路 |
| **WSL2（Ubuntu 24.04）** | 可用 | 可用：直接用 Windows 的驱动 | ✅ |
| VMware 虚拟机 | — | **不可用**：虚拟机拿不到 GPU | ❌ |

PS: WSL 里**不要**再装 NVIDIA 驱动。Windows 上装好以后，WSL 里自动就有 `nvidia-smi`。

## 2. 检查 WSL 和 GPU:

在 PowerShell 里：

```powershell
wsl -l -v
```

能看到一个 Ubuntu 发行版、`VERSION` 是 `2` 就行。用本节最后 PS 里那条命令装的话，名字是 `Ubuntu-24.04`；名字不一样的话，把各章命令里的 `Ubuntu-24.04` 都换成你自己的。再看 WSL 里能不能看到显卡：

```powershell
wsl -d Ubuntu-24.04 -- nvidia-smi
```

看到 `NVIDIA GeForce RTX 3070 Laptop GPU` 就说明 WSL 能用 GPU。

PS: 还没有 WSL 的话，用管理员 PowerShell 运行 `wsl --install -d Ubuntu-24.04`，重启，按提示设用户名和密码。

## 3. 安装 uv:

这个项目用 **uv** 管理 Python 环境，不用 conda。它做的事和 conda + pip 一样，但有两个好处：

1). 快：几个 GB 的 CUDA 包也只要几分钟。
2). 可复现：上游仓库自带 `uv.lock`，把每个包的版本都锁死了，`uv sync` 装出来的环境和作者的一模一样。

在 WSL 里：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

| 命令 | 作用 | 类比 conda / pip |
|---|---|---|
| `uv sync` | 按 `pyproject.toml` + `uv.lock` 在当前目录建一个 `.venv/`，装好所有包 | `conda env create -f environment.yml` |
| `uv run xxx` | 在这个目录的 `.venv/` 里运行命令，**不用先 activate** | `conda activate xx && xxx` |

## 4. 获取代码:

本仓库可以放在 Windows 的 D 盘，WSL 里通过 `/mnt/d/...` 访问。
但**上游仓库和训练日志要放在 WSL 自己的硬盘里**（`~/projects/microduck_ws/`）。Why：训练会频繁读写成千上万个小文件，WSL 访问 `/mnt/d` 要慢好几倍。

```bash
cd /mnt/d/桌面/Microduck     # 本仓库（WSL 里看到的 D 盘路径）
bash scripts/setup.sh         # 克隆两个上游仓库到固定版本，装两套环境，检查 GPU
```

`setup.sh` 克隆的是这两个（可以反复运行，克隆过的不会重新下载）：

| 上游仓库 | 固定的提交 | 用途 |
|---|---|---|
| [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) | `0daab16`（2026-11-10） | 鸭子的模型、BAM 舵机、PPO 训练任务 |
| [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) | `379c55e`（2026-11-20） | mjlab 1.6：BeyondMimic 跟踪任务和 PPO 训练器 |

PS: 固定到具体提交是为了可复现。这几个仓库更新很快，一周之内接口就可能变。

第一次运行要下载约 2 GB 的 CUDA 包，大概十几分钟。最后看到两行 `CUDA True` 就装好了：

```
microduck_rl: 2.9.1+cu128 CUDA True
mjlab 1.6:    2.14.0+cu130 CUDA True
```

## 5. 为什么是两套环境:

两边对版本的要求是冲突的，装不进同一个环境：

| | microduck_rl | mjlab_research |
|---|---|---|
| Python | 3.12 | 3.13 |
| mjlab | 1.3.0（PyPI） | 1.6.0（`../mjlab_research`） |
| mujoco | 3.10 | 4.0.1 |
| torch | 2.9.1 | 2.14.0（cu130） |

卡住的是 **BAM**（舵机模型，见第 1 章 §6）：它的安装信息里写死了 `Python<3.13`，它接 mjlab 的那部分（`[mjlab]` extra）还要求 `mjlab<1.4`、`mujoco<3.8`，而跟踪任务用的 mjlab 1.6 要的正好是更新的版本。
→ 所以每套环境各在自己的文件夹里，各有一个 `.venv/`，互不干扰。

PS: 两套环境的用法不一样。microduck_rl 那套用 `uv run`（自动用当前文件夹的环境）；mjlab_research 那套直接调用 `mjlab_research/.venv/bin/python`（`scripts/env.sh` 里的 `$PY16`）。Why：它的 PyTorch 要用 `uv sync --extra cu130` 装，而 `uv run` 会按默认重新同步，把这个版本换掉。

## 6. 冒烟测试（约 2 分钟）:

正式训练要几个小时，所以先用 64 个机器人跑 5 次迭代，确认整条链路是通的：建场景 → 仿真 → 算 reward → PPO 更新 → 存 checkpoint。

```bash
bash scripts/train_ppo.sh smoke
```

最后打印出 `Iteration time` 和一长串 `Episode_Reward/...`，就说明通了。

## 7. 测速：这台电脑能跑多大规模:

```bash
bash scripts/bench.sh 4096 40     # 4096 个机器人，40 次迭代
```

实测（RTX 3070 Laptop 8 GB，2026-11-27）：

| 并行机器人数 | 每次迭代 | 其中仿真（采样）| 显存峰值 | GPU 占用 |
|---|---|---|---|---|
| 64 | 1.7–1.9 s | — | — | — |
| **4096** | **3.6 s** | 3.3 s | **6.7 GB**（含 Windows 桌面占的约 1.7 GB） | 75% |

- 每次迭代 = 4096 个机器人 × 24 步 = 98,304 步，大约 2.7 万步/秒。
- 90% 的时间花在仿真上，神经网络那部分很小 → 换更大的显卡，主要是让仿真变快。
- 结论：全规模（4096 个，和官方一样）在 8 GB 笔记本上就能跑，不用租卡。2000 次迭代大约 2 小时。

PS: 训练时 Windows 桌面也在用这块显卡。显存紧张的话，关掉浏览器里的视频、游戏这类程序。

## 8. 训练前准备（笔记本）:

和 Lerobot 项目一样：

- 插着电源：用电池时 GPU 会降频。
- 关掉自动睡眠：Windows 设置 → 系统 → 电源 → "接通电源时进入睡眠"改成"从不"。电脑一睡，训练就停住。
- 垫高散热：连续几小时满载，笔记本底部的进风口不要被挡住。

## 9. 踩坑记录:

| 现象 | 原因 | 解决 |
|---|---|---|
| `uv sync` 报 `failed to create directory ~/.local/share/uv/python: Permission denied` | `~/.local` 的所有者是 root（之前用 sudo 装过东西） | `scripts/env.sh` 把 `UV_PYTHON_INSTALL_DIR` 指到 `~/projects/microduck_ws/.uv-python`；想彻底修好就运行一次 `sudo chown -R $USER:$USER ~/.local` |
| 第一次 `uv sync` 下载到一半超时 | uv 默认 30 秒超时，CUDA 包太大 | `env.sh` 里设了 `UV_HTTP_TIMEOUT=600` |
| 训练开头报要登录 wandb | 默认的日志后端是 wandb | 脚本都加了 `--agent.logger tensorboard`，不需要账号 |
| 在 Windows 的 Git Bash 里运行 `wsl ...`，路径变成 `D:/Git/home/...`，`$变量` 也消失了 | Git Bash 会自动"翻译"看起来像 Linux 路径的参数 | 从 **PowerShell** 调用 `wsl`，或者先 `wsl` 进去再运行 |
| `bash: $'\r': command not found` | `.sh` 文件是 Windows 换行（CRLF） | `.gitattributes` 规定 `*.sh` 用 LF；编辑器右下角把 CRLF 改成 LF |

## 10. 每次开始干活的固定流程:

```powershell
wsl -d Ubuntu-24.04
```

进去之后：

```bash
cd /mnt/d/桌面/Microduck
nvidia-smi                                   # 确认 GPU 空闲
bash scripts/train_ppo.sh velocity --resume  # 比如：接着训上次的 PPO
```
