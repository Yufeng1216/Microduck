# 06 · 正式训练：PPO 动作跟踪

[English](06_training.md) · **简体中文**

用第 4 章的跟踪任务、第 5 章的动作库，按官方配置训练 PPO。这一章讲怎么跑、中断了怎么办、训练时看什么。
前置：[第 1 章](01_rl_basics.zh-CN.md)（PPO），[第 4 章](04_tracking_task.zh-CN.md)，[第 5 章](05_motion_library.zh-CN.md)。

## 1. 配置

用 mjlab 的 G1 跟踪任务（BeyondMimic）的官方 PPO 设置，只把机器人换成鸭子：

| 项 | 值 |
|---|---|
| 任务 | `Mjlab-Tracking-Flat-Microduck`（mjlab 1.6 + 移植版 BAM） |
| 动作库 | `data/motions/*.npz`，21 段 |
| 并行鸭子数 | 4096 |
| 网络 | actor、critic 都是 MLP 512-256-128 |
| 训练长度 | **30,000 次迭代**（官方值），每次迭代 4096 × 24 ≈ 9.8 万步，共约 29 亿仿真步 |
| 速度 | RTX 3070 Laptop 上 1.6–1.7 秒 / 迭代，30,000 次约 13 小时 |
| checkpoint | 每 500 次迭代一个 `model_N.pt`，最后一个是 `model_29999.pt` |

PS：跟踪任务（1.64 秒 / 迭代）比第 2 章的走路任务（3.6 秒）快一倍多，因为跟踪任务没有地形高度传感器，仿真轻很多。

## 2. 怎么跑

```bash
bash scripts/train_ppo_tracking.sh smoke            # 先冒烟：64 只鸭子 × 5 次迭代，约 2 分钟
bash scripts/train_ppo_tracking.sh full             # 正式：30,000 次迭代
bash scripts/train_ppo_tracking.sh full --resume    # 中断了：从最新训练的最后一个 checkpoint 接着训到 30,000
```

训练结果在 `~/projects/microduck_ws/runs/rsl_rl/microduck_tracking/<时间>_ppo_tracking/`，终端输出在 `~/projects/microduck_ws/logs/train_ppo_tracking_*.log`。

PS：`--resume` 会自动算剩下的次数（rsl_rl 续训时 `max-iterations` 是"再训多少次"，见第 2 章 §4）。每次续训会新建一个目录，训练日志分在几个目录里（§4 的画图脚本会把它们拼起来）。

### 2.1 几个小时以上的训练：和启动它的终端脱钩

如果训练是从某个终端或会话里启动的，那个终端被关掉、会话被结束，训练也会跟着被结束。
这次就遇到了：训到第 11,720 次迭代时，启动它的后台任务被停掉，训练也停了（日志里没有任何报错）。损失不大，从 `model_11500.pt` 续训就行。

之后改成在 Windows 上用独立进程启动，和任何终端都无关：

```powershell
Start-Process -WindowStyle Hidden -FilePath "wsl.exe" -ArgumentList "-d Learning -- bash /mnt/d/桌面/Microduck/scripts/train_ppo_tracking.sh full --resume"
```

另外记得：插着电源，Windows 的"睡眠"设成"从不"。电脑一睡，训练也会停。

## 3. 训练时看什么

| 日志项 | 含义 | 单位 |
|---|---|---|
| `Metrics/motion/error_body_pos` | 9 个身体部位的位置和参考差多少（相对根部） | m |
| `Metrics/motion/error_anchor_pos` | 身体（根部）的位置和参考差多少 | m |
| `Metrics/motion/error_joint_pos` | 14 个关节角度和参考差多少 | rad |
| `Episode_Termination/anchor_pos` | 因为"身体太低"结束的回合数 | 次 |
| `Mean episode length` | 每回合平均持续多少步（50 步 = 1 秒） | 步 |

误差越小越好；活得越久说明摔得越少。

PS：训练时的指标是带着随机扰动（推搡、随机起点、观测噪声）算的，只能看趋势。正式成绩见[第 7 章](07_evaluation.zh-CN.md)的评测。

## 4. 结果

整个训练的曲线：

![训练曲线](../assets/training_curves.png)

怎么看这张图：

- 横轴是迭代次数，一共 3 万次，约 13 小时。
- 浅色线是每次迭代的原始值，抖得厉害；深色线是前后 200 次迭代的平均，看趋势用它。
- 每段训练记下的第一次迭代没画：那一次记下的误差约 2 m，第 2 次迭代起就是 60 mm 左右，明显是记录的问题，不是鸭子真的差了 2 m。

几个时间点的数字：

| 时间 | 迭代 | 每回合持续 | 身体部位误差 | 关节误差 |
|---|---|---|---|---|
| 开始 | 1–5 | 约 0.5 秒 | 约 60 mm | 约 1.1 rad |
| 15 分钟 | 577 | 3.8 秒 | 8.5 mm | 0.37 rad |
| 约 3 小时 | 7,172 | 4.9 秒 | 6.4 mm | 0.30 rad |
| 约 13 小时 | **29,999** | **5.1 秒** | 9.7 mm | **0.28 rad** |

读出来的结论：

- **前 15 分钟进步最大**：一开始鸭子几乎马上就摔，15 分钟后已经能跟着动作做。之后的十几个小时是慢慢磨，主要是关节误差还在降。
- **身体部位误差后期不再降**，在 6–10 mm 之间抖：训练时有推搡和随机起点，这个数本来就抖。
- **每回合只持续 5 秒左右，不是因为摔**：训练时每个回合从一段动作的随机一帧开始，做到这段的最后一帧就结束。最后 500 次迭代里结束的回合，85% 是做完了这段，14% 是到了时间上限，摔倒的不到 1%。
- 奖励和回合长度在 6.5k、11.5k 处各有一次向下的尖刺，是两次续训的起点（§2.1）：续训时所有鸭子同时从头开始，最先结束的回合偏短，几次迭代后就恢复了。

```bash
bash scripts/plot_training.sh     # 读三个目录的训练日志，按迭代拼起来画图 -> assets/training_curves.png
```

## 5. 踩坑记录

| 现象 | 原因 | 解决 |
|---|---|---|
| 训练在第 11,720 次迭代突然停了，没有报错 | 训练挂在启动它的后台任务下面，任务被停掉，训练跟着结束 | 从 `model_11500.pt` 续训；长训练用 `Start-Process` 启动成独立进程 |
| 一个命令传进 WSL 后报参数错误 | PowerShell 把 `*.npz` 外面的引号吃掉了，bash 把它展开成 21 个参数 | 复杂命令写进 `.sh` 文件再调用 |

## 下一步

[第 7 章](07_evaluation.zh-CN.md)：用固定的规则逐段评测这个策略。
