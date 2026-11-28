# 07 · 正式训练：PPO vs SuperMimic

[English](07_training.md) · **简体中文**

两种方法在同一个跟踪任务（第 5 章）、同一个动作库（第 6 章）上训练，各给 **3 小时**。这一章讲怎么定的规则、怎么跑、训练时看什么。
前置：[第 3 章](03_supermimic_and_memory.zh-CN.md)（SuperMimic 的训练循环和本地配置），[第 5 章](05_tracking_task.zh-CN.md)，[第 6 章](06_motion_library.zh-CN.md)。

## 1. 比赛规则：各按官方配置训练

一开始的方案是"两边同样 3 小时"。后来改成**各按官方配置训练，再比最终表现**（和"网络各用默认大小"一个思路：比的是两种方法各自按作者的设计训练出来的结果）。

| | 官方的训练长度 | 本项目怎么做 |
|---|---|---|
| PPO（mjlab 的 G1 跟踪任务，即 BeyondMimic 的设置） | 30,000 次迭代 | 照做：30,000 次，本机约 13 小时 |
| SuperMimic | **没有终点**：默认 100 万步，相当于"一直跑到手动停"；论文里 G1 是 1 张 H100 训 3 小时 | 训到跟踪误差不再下降为止，最多 13 小时（`scripts/stop_on_plateau.py`） |

"误差不再下降"的判断：每 10 分钟算一次最近 30 分钟 `error_body_pos` 的平均值；如果连续 2 小时都没有比最好的一次再低 2%，就停。至少训 3 小时。

两个方法不能同时跑（PPO 要 6.7 GB 显存，SuperMimic 要 6.2 GB），所以先 PPO、后 SuperMimic，一共最多约 26 小时。
最后报告每个方法实际用了多少时间、多少仿真步，训练曲线按"时间"和"仿真步数"两种横轴都画。

## 2. 两边的配置

| | PPO | SuperMimic |
|---|---|---|
| 任务 | `Mjlab-Tracking-Flat-Microduck` | `SuperMimic-GenCoord-Microduck` |
| 仿真器 | mjlab 1.6 + 移植版 BAM | 同 |
| 动作库 | `data/motions/*.npz`，21 段 | 同 |
| 并行鸭子数 | 4096 | 2048（显存限制，第 3 章） |
| 策略网络 | MLP 512-256-128 | MLP 2048-1024-512-256（SuperMimic 默认） |
| 测得的速度 | 1.64 秒 / 迭代（每次迭代 4096 × 24 ≈ 9.8 万步） | 约 3.8 秒 / 10 步（每步 2048 只鸭子） |
| 训练长度 | 30,000 次迭代，约 29 亿仿真步 | 到误差不降为止，最多 13 小时（约 2.5 亿仿真步） |
| checkpoint | 每 500 次迭代一个 `model_N.pt` | 每 1000 步覆盖保存一次 `world_model.pt`、actor、critic |

PS：PPO 跟踪的速度（1.64 秒）比第 2 章走路任务（3.6 秒）快一倍多，因为跟踪任务没有地形高度传感器，仿真轻很多。

## 3. 怎么跑

一条命令，先 PPO 后 SuperMimic：

```bash
bash scripts/train_official.sh both          # 或者只跑一个：ppo / supermimic
```

PPO 部分会自动找最新的 `*_ppo_tracking` 训练接着训到 30,000 次（没有就从头开始）。
SuperMimic 部分由 `stop_on_plateau.py` 包着运行：它把训练日志原样打印出来，同时盯着误差，该停的时候发 Ctrl+C。

（`scripts/train_benchmark.sh` 是最早"同样 3 小时"方案的脚本，留着备用。）

改过配置的话，先跑冒烟测试：

```bash
bash scripts/train_ppo_tracking.sh smoke     # 64 只鸭子 × 5 次迭代，约 2 分钟
```

训练结果在：

| | 目录 |
|---|---|
| PPO | `~/projects/microduck_ws/supermimic/logs/rsl_rl/microduck_tracking/<时间>_ppo_tracking/` |
| SuperMimic | `~/projects/microduck_ws/supermimic/logs/SuperMimic-GenCoord-Microduck/` |
| 终端输出 | `~/projects/microduck_ws/logs/train_ppo_tracking_*.log`、`train_supermimic_*.log` |

## 4. 中断了怎么办

| | 能接着训吗 |
|---|---|
| PPO | 能。和第 2 章一样，用 `--agent.resume True --agent.load-run <目录名> --agent.load-checkpoint model_N.pt`，`--agent.max-iterations` 传**剩下的**次数 |
| SuperMimic | **不能**。它只会定期保存模型，没有"从中间接着训"的功能（回放缓冲区也没存）。中断了只能重新开始 |

所以要关电脑的话，尽量在 PPO 那 3 小时里关，别在 SuperMimic 那段关。

## 5. 训练时看什么

两个任务用的是**同一套跟踪指标**（日志里的 `Metrics/motion/...`），可以直接对比：

| 指标 | 含义 | 单位 |
|---|---|---|
| `error_body_pos` | 9 个身体部位的位置和参考差多少（相对根部） | m |
| `error_anchor_pos` | 身体（根部）的位置和参考差多少 | m |
| `error_anchor_rot` | 身体朝向和参考差多少 | rad |
| `error_joint_pos` | 14 个关节角度和参考差多少 | rad |
| `Episode_Termination/anchor_pos` | 因为"身体太低"结束的回合数 | 次 |
| `Mean episode length`（PPO） | 每回合平均活了多少步 | 步 |

越小越好的是误差；"活得越久"说明摔得越少。

PS：训练时的指标是带着随机扰动（推搡、域随机化）算的，只能看趋势。最终比较要在第 8 章的统一评测里做：同样的动作、CPU 版 MuJoCo、不加训练时的扰动。

## 6. 结果

> 训练中，跑完填这一节。

## 7. 踩坑记录

| 现象 | 原因 | 解决 |
|---|---|---|
| — | | |
