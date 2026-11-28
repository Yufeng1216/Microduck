<div align="center">

# Microduck：MLP + PPO vs MLP + SuperMimic

[English](README.md) · **简体中文**

![mjlab](https://img.shields.io/badge/mjlab-1.3_%7C_1.6-4B8BBE?style=flat-square)
![MuJoCo](https://img.shields.io/badge/MuJoCo-Warp_%7C_CPU-1E90FF?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12_%7C_3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![WSL2](https://img.shields.io/badge/Windows_11-WSL2-0078D4?style=flat-square&logo=windows&logoColor=white)

</div>

在一只 800 g、25 cm 高的双足鸭子机器人 **[Microduck](https://github.com/pollen-robotics/microduck)**（Pollen Robotics）上，
对比两种训练同一个 MLP 策略的方法：

- **PPO**：无模型强化学习，在 GPU 仿真器里大量试错。
- **[SuperMimic](https://supermimic.github.io)**：先学一个可微的世界模型，再在世界模型里用解析梯度训练策略。

两种方法用**同一只鸭子、同一个舵机模型（BAM M6，按真实 XL330 舵机测出来的）、同一个任务**。
训练完都导出成 ONNX，放到**标准 CPU 版 MuJoCo** 里用同一套指标评测（sim2sim）。
全程在一台 RTX 3070 笔记本上完成，云端算力预算不超过 $20。

> **状态：** 🔄 进行中。已完成：环境、PPO 行走基线、SuperMimic 显存实测、BAM 移植到 mjlab 1.6。两种方法共用的 Microduck 跟踪任务和动作库（21 段）也已完成。没开始：两种方法的正式训练、评测。

## 工作原理

| 方法 | 论文 | 策略网络 | 思路 | 框架 |
|---|---|---|---|---|
| **MLP + PPO** | [Schulman et al., 2017](https://arxiv.org/abs/1707.06347) | MLP 512-256-128 | 4096 只鸭子同时在 GPU 上仿真，用优势估计策略梯度，每次更新限制改动幅度 | mjlab 1.6 + rsl_rl（造参考动作用的走路基线：[microduck_rl](https://github.com/pollen-robotics/microduck_rl)，mjlab 1.3） |
| **MLP + SuperMimic** | [Liao et al., CoRL 2026](https://supermimic.github.io) | MLP | 用仿真数据学一个世界模型，策略在模型里想象几步，跟踪误差直接反向传播（BPTT）回策略；梯度不经过仿真器 | [supermimic](https://github.com/HybridRobotics/supermimic)（mjlab 1.6） |

- **同一个世界。** 两种方法在 mjlab 1.6 上训练同一个跟踪任务，都用 BAM M6 舵机模型（电压控制、反电动势、负载相关摩擦）和同样的域随机化。只换"怎么学"。
- **同一个测试。** 训练在 MuJoCo Warp（GPU）里，评测换到 CPU 版 MuJoCo + BAM，跑同样的参考动作：跟踪误差、摔倒率、各动作成功率。
- **消费级硬件。** 全规模（4096 个并行环境）在 8 GB 笔记本 GPU 上就能跑，每次迭代 3.6 秒（[docs/00](docs/00_environment.zh-CN.md) §6）。

## 结果

> 还没有结果。两种方法都训练、评测完以后填这一节。

## 仓库结构

```text
scripts/         在 WSL 里运行：安装、测速、PPO 和 SuperMimic 训练、环境检查、BAM 移植验证
src/             我们自己的代码：mjlab 1.6 上的 Microduck 跟踪任务（microduck_bench/）
third_party/bam/ 移植到 mjlab 1.6 的 BAM（Apache-2.0，改动见它的 README）
docs/            教程，一个阶段一个文件（英文 *.md，中文 *.zh-CN.md）
results/         （后续）每种方法的评测结果
assets/          （后续）本页用的 GIF 和图
```

上游仓库（microduck_rl、supermimic、mjlab_research）由 `scripts/setup.sh` 克隆到 WSL 里的 `~/projects/microduck_ws/`，固定到具体提交（[项目导读](docs/how_this_repo_works.zh-CN.md) §2）。

## 快速开始

在 WSL2（Ubuntu 24.04）里，需要 NVIDIA GPU 和 [uv](https://docs.astral.sh/uv/)：

```bash
bash scripts/setup.sh                        # 克隆上游仓库、装两套环境、检查 GPU（docs/00）
bash scripts/train_ppo.sh smoke              # 冒烟测试，约 2 分钟
bash scripts/bench.sh 4096 40                # 测这台电脑的速度和显存
bash scripts/train_ppo.sh velocity           # PPO 行走基线，2000 次迭代，RTX 3070 Laptop 上约 2 小时
bash scripts/train_ppo.sh velocity --resume  # 中断了就从最后一个 checkpoint 接着训
```

## 教程

强化学习基础薄弱的话，先看第 1 章：它从 MDP 讲起，一直讲到 PPO 的每个超参数，以及 BAM 舵机模型。
Linux 和工具不熟的话，先看 [项目导读](docs/how_this_repo_works.zh-CN.md)。

| # | 阶段 | 文档 |
|---|---|---|
| 0 | 环境搭建：WSL2、uv、两套环境、测速 | [docs/00_environment.zh-CN.md](docs/00_environment.zh-CN.md) |
| 1 | 强化学习基础：MDP、价值函数、PPO、BAM 舵机模型 | [docs/01_rl_basics.zh-CN.md](docs/01_rl_basics.zh-CN.md) |
| 2 | PPO 行走基线：之后用来造参考动作的策略 | [docs/02_ppo_walking_baseline.zh-CN.md](docs/02_ppo_walking_baseline.zh-CN.md) |
| 3 | SuperMimic 怎么学，以及在 8 GB 显卡上怎么装得下 | [docs/03_supermimic_and_memory.zh-CN.md](docs/03_supermimic_and_memory.zh-CN.md) |
| 4 | 把 BAM 舵机模型搬到 mjlab 1.6 | [docs/04_bam_port.zh-CN.md](docs/04_bam_port.zh-CN.md) |
| 5 | 两种方法共用的动作跟踪任务 | [docs/05_tracking_task.zh-CN.md](docs/05_tracking_task.zh-CN.md) |
| 6 | 动作库：把走路策略录成 `motion.npz` | [docs/06_motion_library.zh-CN.md](docs/06_motion_library.zh-CN.md) |
| 7 | 正式训练：PPO vs SuperMimic | ⏳ |
| 8 | 评测：CPU MuJoCo sim2sim | ⏳ |
| – | 项目导读（每个文件是干什么的） | [docs/how_this_repo_works.zh-CN.md](docs/how_this_repo_works.zh-CN.md) |

## 硬件

- 笔记本：Windows 11 + WSL2（Ubuntu 24.04），RTX 3070 Laptop GPU（8 GB），12 核 CPU
- 云端（可选）：Hugging Face Jobs，总预算 ≤ $20
- 不需要真机：全部在仿真里完成

## 许可证

本仓库的代码使用 MIT 许可证（[LICENSE](LICENSE)），`third_party/bam/` 除外：
那是修改过的 BAM 副本，仍然是 Apache-2.0（改了什么见[它的 README](third_party/bam/README.md)）。
上游的 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)、[supermimic](https://github.com/HybridRobotics/supermimic)、[BAM](https://github.com/Rhoban/bam) 都是 Apache-2.0；
Microduck 的 3D 模型文件是 CC BY-NC-SA 4.0，本仓库不包含这些文件，由 `setup.sh` 从上游获取。
