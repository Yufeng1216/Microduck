# 项目导读：每个文件是干什么的

[English](how_this_repo_works.md) · **简体中文**

写给"深度学习会、强化学习和 Linux 工具不熟"的人。读完这一页，就知道代码放在哪、在哪运行、为什么这样分。

## 1. 先建立一个心智模型

这个项目要做的是一个**对比实验**：同一只鸭子、同一套舵机模型、同一个任务，只换"怎么学"，看哪种方法学得更快、更好。

```
            ┌──────────── 同一个世界：Microduck 身体 + BAM M6 舵机 + 同一个任务 ────────────┐
            │                                                                              │
  方法 A：MLP + PPO                                              方法 B：MLP + SuperMimic
  在 GPU 仿真器里大量试错，用优势估计梯度                         先学世界模型，在模型里求解析梯度
  （rsl_rl，mjlab 1.6）                                          （supermimic，mjlab 1.6）
            │                                                                              │
            └──────────────▶ 都导出成 ONNX ◀──────────────────────────────────────────────┘
                                    │
                                    ▼
             同一个评测：CPU 版 MuJoCo + BAM，同样的参考动作、同样的指标（sim2sim）
```

两种方法在 mjlab 1.6 上训练同一个跟踪任务（第 5 章）。参考动作来自一个用 microduck_rl（mjlab 1.3）训出来的 PPO 走路策略（第 2 章）。

训练是在 GPU 仿真器（MuJoCo Warp）里做的，评测换到标准的 CPU 版 MuJoCo 里做。
这样能证明策略不是钻了某一个仿真器的空子，这也是官方上真机之前的最后一道检验。

## 2. 三个上游仓库 + 本仓库

这个项目自己不重写机器人模型和训练框架，而是**站在三个开源仓库上**：

| 仓库 | 谁做的 | 我们用它的什么 |
|---|---|---|
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl) | Pollen Robotics（官方） | 鸭子的 MJCF 模型、BAM 舵机接入、PPO 训练任务、CPU MuJoCo 推理脚本 |
| [supermimic](https://github.com/HybridRobotics/supermimic) | UC Berkeley Hybrid Robotics | 世界模型 + 策略的训练循环 |
| [mjlab_research](https://github.com/HybridRobotics/mjlab_research) | 同上 | SuperMimic 依赖的新版 mjlab |
| **本仓库** | 我们 | 安装和训练脚本、教程、Microduck 的跟踪任务、BAM 移植、（后续）统一评测和结果 |

为什么不把上游代码复制进来？上游一直在更新，复制进来就和原作者脱节了，也说不清哪些是自己写的。
所以 `scripts/setup.sh` 把它们**克隆到固定的提交**，本仓库只放我们自己的东西。别人复现时运行同一个脚本，就能拿到一模一样的版本。

## 3. 文件放在哪：Windows 和 WSL 两边

| 位置 | 放什么 | 为什么 |
|---|---|---|
| `D:\桌面\Microduck\`（本仓库，WSL 里是 `/mnt/d/桌面/Microduck`） | 脚本、教程、结果：都是小文本文件，进 git | 在 Windows 上用 VS Code 编辑方便 |
| `~/projects/microduck_ws/`（WSL 自己的硬盘） | 三个上游仓库、两个 `.venv/`、训练 checkpoint 和日志 | 训练要频繁读写大量文件，WSL 访问 `/mnt/d` 慢好几倍 |

PS：在 Windows 资源管理器里也能看到 WSL 的文件，地址栏输入 `\\wsl.localhost\Learning\home\yufeng\projects\microduck_ws`。

## 4. 目录结构

```
Microduck/
├── README.md              项目门面（英文；中文版 README.zh-CN.md）：做了什么、结果如何
├── .gitignore             不上传哪些文件：checkpoint、日志、动作数据、notes/
├── .gitattributes         规定 .sh 用 LF 换行（Windows 换行的 .sh 在 Linux 里会报错）
├── LICENSE                MIT 许可证（只管本仓库的代码）
├── scripts/               在 WSL 里运行的脚本
│   ├── env.sh             所有脚本共用的设置：工作区路径、uv 的设置、上游仓库固定的提交
│   ├── setup.sh           一次性：克隆三个上游仓库、装两套环境、检查 GPU
│   ├── bench.sh           测速：每次迭代多少秒、显存峰值
│   ├── train_ppo.sh       PPO 走路训练（microduck_rl）：smoke / velocity 两个预设，支持 --resume
│   ├── train_supermimic.sh / .py   在鸭子任务上训 SuperMimic（第 3 章的本地配置已写好）
│   ├── make_test_motion.py         生成测试用的 motion.npz：站着点头（第 5 章）
│   ├── check_microduck_env.py      不训练，只把跟踪环境建起来走几步（第 5 章）
│   ├── record_motions.sh / .py     用走路策略录动作库（第 6 章）
│   └── bam_port/          验证移植版 BAM 和原版一致（第 4 章）
├── src/microduck_bench/   我们在 mjlab 1.6 上写的代码（第 5 章）
│   ├── robot.py           鸭子 + BAM 舵机
│   ├── tracking.py        两种方法共用的跟踪任务
│   └── supermimic_task.py 注册 PPO 版和 SuperMimic 版两个任务
├── third_party/bam/       复制过来、改成能在 mjlab 1.6 上跑的 BAM；仍是 Apache-2.0（第 4 章）
├── docs/                  教程，一个阶段一个文件（英文 *.md，中文 *.zh-CN.md）
├── results/               （后续）每种方法的评测结果
├── assets/                README 的封面和 GIF（scripts/make_hero.py、scripts/render_motion.py 生成）
└── notes/                 个人开发日志（只在本地，不上传）

~/projects/microduck_ws/   （WSL 里，setup.sh 建的）
├── microduck_rl/          + .venv/（Python 3.12），训练产物在 logs/rsl_rl/<实验名>/<时间>_<run名>/
├── supermimic/            + .venv/（Python 3.13）
├── mjlab_research/        被 supermimic 以"可编辑安装"的方式引用
├── .uv-python/            uv 下载的 Python 解释器
├── data/motions/          动作库（21 段，第 6 章），不进 git
├── policies/official/     Pollen 官方的 alpha_walking.onnx（第 6 章），不进 git
└── logs/                  我们的脚本写的日志：测速结果、训练时终端的完整输出
```

## 5. 文件类型速查（Lerobot 项目里没出现过的）

| 文件 | 是什么 | 本项目例子 |
|---|---|---|
| `.sh` | bash 脚本：把一串 Linux 命令打包成一个，作用和 Windows 的 `.ps1` 一样 | `scripts/train_ppo.sh` |
| `pyproject.toml` | Python 项目的"说明书"：项目名、依赖哪些包、Python 版本要求 | 每个上游仓库根目录 |
| `uv.lock` | uv 自动生成的**锁文件**：每个包精确到小版本和哈希值。有它才能装出一模一样的环境 | 每个上游仓库根目录 |
| `.xml`（MJCF） | MuJoCo 的机器人模型：每个零件的形状、质量、关节、碰撞体 | `microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml` |
| `.stl` | 3D 网格：零件的外形，MJCF 引用它们 | 同目录下的 `assets/`（CC BY-NC-SA 许可，**不能**放进本仓库） |
| `model_<N>.pt` | PyTorch checkpoint：第 N 次迭代时 actor、critic、优化器的全部状态。每 250 次迭代存一个 | `logs/rsl_rl/velocity/.../model_250.pt` |
| `.onnx` | 和框架无关的模型格式：部署时用，不需要 PyTorch。观测归一化已经打包在里面 | 训练时自动写在 checkpoint 旁边，也可以用 `scripts/export.py` 导出 |
| `events.out.tfevents.*` | TensorBoard 的日志：训练曲线的原始数据 | 和 checkpoint 在同一个目录 |
| `motion.npz` | numpy 的压缩数组包：一段参考动作，每帧的身体位置、朝向、速度、关节角度 | （后续）两种方法共用的动作库 |

## 6. 几个"环境"概念

| 概念 | 类比 | 本项目里 |
|---|---|---|
| **WSL2** | Windows 里的一台 Linux 电脑，共用 CPU、内存和显卡 | 发行版名字 `Learning`，Ubuntu 24.04 |
| **bash** | Linux 的命令行，相当于 PowerShell | 进了 WSL 以后用的就是它 |
| **uv** | conda + pip 的合体，更快、更严格 | `uv sync` 装环境，`uv run` 运行 |
| **`.venv/`** | 一个独立的 Python + 一套库，和 conda 环境一样，只不过放在项目文件夹里 | 两个上游仓库各有一个，`uv run` 自动用当前目录那个 |
| **`--agent.max-iterations 2000`** | 命令行参数，点号表示嵌套：配置里 `agent` 下面的 `max_iterations` | 和 Lerobot 的 `--policy.type=act` 一个道理 |
| **TensorBoard** | 训练曲线面板，和 Lerobot 用的 Trackio 一样 | `uv run tensorboard --logdir logs/rsl_rl` |

## 7. 每次开始干活的固定流程

```powershell
wsl -d Learning
```

```bash
cd /mnt/d/桌面/Microduck
nvidia-smi                               # GPU 空闲吗？有没有上次没关掉的训练
bash scripts/train_ppo.sh smoke          # 改过任何配置，先跑冒烟测试
```
