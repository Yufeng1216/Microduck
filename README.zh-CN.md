<div align="center">

<img src="assets/hero.webp" alt="Microduck" width="100%" />

<br />

[English](README.md) · **简体中文**

![mjlab](https://img.shields.io/badge/mjlab-1.3_%7C_1.6-4B8BBE?style=flat-square)
![MuJoCo](https://img.shields.io/badge/MuJoCo-Warp_%7C_CPU-1E90FF?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12_%7C_3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![WSL2](https://img.shields.io/badge/Windows_11-WSL2-0078D4?style=flat-square&logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX_3070_Laptop_8_GB-76B900?style=flat-square&logo=nvidia&logoColor=white)

</div>

在一只 800 g、25 cm 高的双足鸭子机器人 **[Microduck](https://github.com/pollen-robotics/microduck)**（Pollen Robotics）上做**动作跟踪**：
用 **PPO** 训练一个 MLP 策略，让它在仿真里照着参考动作做（前进、后退、侧移、转向），
舵机用按真实 XL330 测出来的模型（**BAM M6**：电压控制、反电动势、和负载有关的摩擦）。
全程在一台 RTX 3070 笔记本上完成，云端算力预算不超过 $20。

**任务：** 逐段跟踪参考动作。
**动作库：** 21 段 × 12 秒，用 Pollen 官方的走路策略在仿真里录的（[docs/05](docs/05_motion_library.zh-CN.md)）。

| | 前进 | 侧移 | 原地转向 | 边走边转 |
|---|---|---|---|---|
| **参考动作** | ![前进，参考](assets/ref_fwd.gif) | ![侧移，参考](assets/ref_left.gif) | ![原地转向，参考](assets/ref_turn_left.gif) | ![边走边转，参考](assets/ref_fwd_turn_left.gif) |
| **PPO 策略** | ![前进，策略](assets/ppo_fwd.gif) | ![侧移，策略](assets/ppo_left.gif) | ![原地转向，策略](assets/ppo_turn_left.gif) | ![边走边转，策略](assets/ppo_fwd_turn_left.gif) |

<sub>上排：动作库里的参考动作，在 MuJoCo 里按真实速度回放。下排：训好的策略在物理仿真里（带 BAM 舵机模型）跟着做同样的动作（[docs/07 §3](docs/07_evaluation.zh-CN.md)）。上下两排是同一段时间。</sub>

> **状态：** ✅ 完成：训练、评测、鲁棒性测试。

## 工作原理

```
microduck_rl（mjlab 1.3）     Pollen 官方走路策略        mjlab 1.6 + 移植版 BAM
PPO 走路基线           -->    录 21 段参考动作    -->    跟踪任务 --> PPO，3 万次迭代 --> 逐段评测
docs/02                       docs/05                    docs/03、04   docs/06              docs/07
```

| 部分 | 内容 | 在哪 |
|---|---|---|
| **舵机模型** | XL330 的 BAM M6（电池 6.5–8.2 V 且会压降、命令延迟 3–6 步），从 mjlab 1.3 移植到 1.6，和原版对比单摆轨迹误差 0.003° | [docs/03](docs/03_bam_port.zh-CN.md)，`third_party/bam/` |
| **任务** | mjlab 里 G1 的 BeyondMimic 跟踪任务改成鸭子：长度相关的数字 ×0.2，速度 ×0.4 | [docs/04](docs/04_tracking_task.zh-CN.md)，`src/microduck_bench/` |
| **学习** | PPO（[Schulman et al., 2017](https://arxiv.org/abs/1707.06347)），MLP 512-256-128，4096 只鸭子在 GPU 上并行，mjlab 官方设置 | [docs/06](docs/06_training.zh-CN.md) |
| **测试** | 每段动作、每段 4 只鸭子（固定随机种子）：成功率、存活时间、跟踪误差；再逐项加大扰动测鲁棒性 | [docs/07](docs/07_evaluation.zh-CN.md) |

## 结果

`model_29999.pt`（30,000 次迭代，笔记本上约 13 小时），21 段动作 × 4 只鸭子，每段 12 秒（[docs/07](docs/07_evaluation.zh-CN.md)）：

| 成功率（12 秒内没摔） | 身体部位误差 | 关节误差 | 12 秒内根部漂移 |
|---|---|---|---|
| **100%**（84/84） | **4.3 mm** | 0.16 rad | 2.5 cm |

站立时 1.4 mm；走路、转向、侧移时 3–6 mm，约为鸭子身高的 4%。

**鲁棒性**（[docs/07 §4](docs/07_evaluation.zh-CN.md)）：推搡、地面摩擦、电池电压、命令延迟在训练范围以内都不摔；推力到训练时的 2 倍、延迟到 2 倍才开始摔。

## 仓库结构

```text
scripts/         在 WSL 里运行：安装、测速、训练、录动作、评测、BAM 移植验证
src/             我们自己的代码：mjlab 1.6 上的 Microduck 跟踪任务（microduck_bench/）
third_party/bam/ 移植到 mjlab 1.6 的 BAM（Apache-2.0，改动见它的 README）
docs/            教程，一个阶段一个文件（英文 *.md，中文 *.zh-CN.md）
results/         评测结果（JSON，含每段明细）
assets/          封面、GIF、训练曲线（scripts/ 里的脚本生成）
```

上游仓库（microduck_rl、mjlab_research）由 `scripts/setup.sh` 克隆到 WSL 里的 `~/projects/microduck_ws/`，固定到具体提交（[项目导读](docs/how_this_repo_works.zh-CN.md) §2）。

## 快速开始

在 WSL2（Ubuntu 24.04）里，需要 NVIDIA GPU 和 [uv](https://docs.astral.sh/uv/)：

```bash
bash scripts/setup.sh                                   # 克隆上游仓库、装两套环境（docs/00）
bash scripts/record_motions.sh <policy.onnx>            # 录动作库（docs/05）
bash scripts/train_ppo_tracking.sh smoke                # 冒烟测试，约 2 分钟
bash scripts/train_ppo_tracking.sh full                 # PPO 跟踪，30,000 次迭代，约 13 小时（docs/06）
bash scripts/evaluate.sh                                # 逐段评测，结果写到 results/ppo.json（docs/07）
```

## 教程

强化学习基础薄弱的话，先看第 1 章：它从 MDP 讲起，一直讲到 PPO 的每个超参数，以及 BAM 舵机模型。
Linux 和工具不熟的话，先看 [项目导读](docs/how_this_repo_works.zh-CN.md)。

| # | 阶段 | 文档 |
|---|---|---|
| 0 | 环境搭建：WSL2、uv、两套环境、测速 | [docs/00_environment.zh-CN.md](docs/00_environment.zh-CN.md) |
| 1 | 强化学习基础：MDP、价值函数、PPO、BAM 舵机模型 | [docs/01_rl_basics.zh-CN.md](docs/01_rl_basics.zh-CN.md) |
| 2 | PPO 行走基线（microduck_rl） | [docs/02_ppo_walking_baseline.zh-CN.md](docs/02_ppo_walking_baseline.zh-CN.md) |
| 3 | 把 BAM 舵机模型搬到 mjlab 1.6 | [docs/03_bam_port.zh-CN.md](docs/03_bam_port.zh-CN.md) |
| 4 | 动作跟踪任务 | [docs/04_tracking_task.zh-CN.md](docs/04_tracking_task.zh-CN.md) |
| 5 | 动作库：把走路策略录成 `motion.npz` | [docs/05_motion_library.zh-CN.md](docs/05_motion_library.zh-CN.md) |
| 6 | 在跟踪任务上训练 PPO | [docs/06_training.zh-CN.md](docs/06_training.zh-CN.md) |
| 7 | 逐段评测 | [docs/07_evaluation.zh-CN.md](docs/07_evaluation.zh-CN.md) |
| – | 项目导读（每个文件是干什么的） | [docs/how_this_repo_works.zh-CN.md](docs/how_this_repo_works.zh-CN.md) |

## 硬件

- 笔记本：Windows 11 + WSL2（Ubuntu 24.04），RTX 3070 Laptop GPU（8 GB），12 核 CPU
- 云端（可选）：Hugging Face Jobs，总预算 ≤ $20
- 不需要真机：全部在仿真里完成

## 许可证

本仓库的代码使用 MIT 许可证（[LICENSE](LICENSE)），`third_party/bam/` 除外：
那是修改过的 BAM 副本，仍然是 Apache-2.0（改了什么见[它的 README](third_party/bam/README.md)）。
上游的 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)、[mjlab_research](https://github.com/HybridRobotics/mjlab_research)、[BAM](https://github.com/Rhoban/bam) 都是 Apache-2.0；
Microduck 的 3D 模型文件是 CC BY-NC-SA 4.0，本仓库不包含这些文件，由 `setup.sh` 从上游获取。
`assets/` 里的封面和 GIF 是这个 3D 模型（作者 Pollen Robotics）的渲染图，所以也是 CC BY-NC-SA 4.0，不是 MIT。
