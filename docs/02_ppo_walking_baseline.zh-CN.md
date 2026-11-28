# 02 · PPO 行走基线：先让鸭子学会走路

[English](02_ppo_walking_baseline.md) · **简体中文**

这一章用 PPO 训练一个会走路的策略。读完知道：为什么第一步是"走路"、训练命令怎么跑、中断了怎么接着训、训完的数字怎么看。
前置：[第 0 章](00_environment.zh-CN.md)（环境装好）和 [第 1 章](01_rl_basics.zh-CN.md)（PPO 是什么）。

## 1. 为什么先训走路

这个项目最终比的是**动作跟踪**：给鸭子一段参考动作，看谁跟得准（第 5 章）。
跟踪需要参考动作，但我们没有鸭子的动作捕捉数据。办法是：

1. 先用 PPO 训一个会走路的策略（**这一章**）。
2. 让它在仿真里按不同速度走，把每一帧的姿态录下来，就是参考动作（后续章节）。

所以这一步的策略本身不参加最终对比，它是**造数据的工具**。
PS：顺便它也是一个检查。如果连官方的走路任务都训不出来，说明环境有问题，后面的都不用做了。

## 2. 训的是什么任务

用的是 microduck_rl 官方的 `Mjlab-Velocity-Flat-MicroDuck`：在平地上，按指令的速度走。

| 项 | 内容 |
|---|---|
| 指令 | 前后速度、左右速度、转向速度，每隔几秒随机换一次；还有头部和身体姿态指令 |
| 奖励 | 跟上指令速度（+）、身体直立（+）、抬脚（+）、动作抖动（−）、脚打滑（−）等十几项 |
| 舵机 | BAM XL330 M6，电池电压、延迟、摩擦都随机 |
| 网络 | actor 和 critic 都是 MLP 512-256-128 |
| 规模 | 4096 只鸭子同时训练，2000 次迭代 |

这些都是官方的设置，我们一个都没改。第 1 章 §2 和 §5 解释了每一项。

## 3. 怎么跑

```bash
cd /mnt/d/桌面/Microduck
bash scripts/train_ppo.sh smoke       # 先跑冒烟测试：64 只鸭子 × 5 次迭代，约 2 分钟，确认能跑通
bash scripts/train_ppo.sh velocity    # 正式训练：4096 只 × 2000 次迭代
```

`train_ppo.sh` 做的事很简单：进到 microduck_rl 的目录，用 `uv run train` 启动训练，把终端输出同时存一份到 `~/projects/microduck_ws/logs/`。

训练结果存在：

```
~/projects/microduck_ws/microduck_rl/logs/rsl_rl/velocity/<日期时间>_ppo_velocity_baseline/
├── model_0.pt, model_250.pt, ..., model_1999.pt   每 250 次迭代一个 checkpoint
├── *.onnx                                          自动导出的部署模型
├── events.out.tfevents.*                           TensorBoard 曲线
└── params/                                         这次训练用的完整配置
```

## 4. 中断了怎么接着训

训练要将近 2 小时。中途要关电脑，按 `Ctrl+C` 停掉；下次接着训：

```bash
bash scripts/train_ppo.sh velocity --resume
```

它会找到最新的那次训练和里面编号最大的 checkpoint，从那里接着训到 2000 次。

PS：**只能从最近的 checkpoint 接着训**。checkpoint 每 250 次迭代才存一个，所以在第 361 次停下，251–361 这段就白训了。要停的话，尽量在刚过 250 的整数倍时停。

PS：rsl_rl 的 `--agent.max-iterations` 在续训时的意思是"**再**训这么多次"，不是"总共训到这么多次"。
第一次续训时我没注意，从 250 接着训，日志显示 `250/2250`，多了 250 次。现在 `train_ppo.sh` 会自动算剩下的次数（2000 − 250 = 1750）再传进去。

PS：每次续训都会新建一个目录，所以一条训练曲线会分散在几个目录里。在 TensorBoard 里一起看就行。

## 5. 结果

在 RTX 3070 Laptop（8 GB）上：

| 项 | 数值 |
|---|---|
| 每次迭代 | 3.2–3.7 秒（采样约 3.3 秒，学习约 0.3 秒） |
| 显存峰值 | 6.7 GB（含 Windows 桌面占用的约 1.7 GB） |
| 总时间 | 约 2 小时（250 → 2000 这段用了 1 小时 46 分） |

最后几次迭代的日志：

| 日志项 | 数值 | 怎么读 |
|---|---|---|
| `Mean episode length` | 954–960 | 接近每回合的上限，说明**基本不摔** |
| `Mean reward` | 119–120 | 只能和自己的其他训练比，绝对值没有意义 |
| `Mean action std` | 0.18 | 一开始是 1.0。变小说明策略越来越"确定"，探索噪声收得很小了 |
| `Metrics/twist/error_vel_xy` | 0.42 | 直线速度的跟踪误差 |
| `Metrics/twist/error_vel_yaw` | 1.07–1.13 | 转向速度的跟踪误差，看起来偏大 |

PS：**后来发现这个策略还没学会听指令**（第 6 章录动作时）：它在 0.3 m/s 前进时能走（实际 0.195 m/s），但更小的速度、后退、侧移基本站着不动。
原因是只训了 2000 次迭代，官方配置默认 50,000 次。`Mean episode length` 高只说明"不摔"，不说明"会按指令走"，要看速度误差。

## 6. 看训练曲线

另开一个 WSL 终端：

```bash
cd ~/projects/microduck_ws/microduck_rl
uv run tensorboard --logdir logs/rsl_rl
```

在 Windows 浏览器里打开 <http://localhost:6006>。每一项曲线的含义见第 1 章 §8。

## 7. 踩坑记录

| 现象 | 原因 | 解决 |
|---|---|---|
| 续训时日志显示 `250/2250` | rsl_rl 续训的迭代数是"再训多少次" | `train_ppo.sh` 自动只传剩下的次数 |
| 刚续训时 `Mean reward` 只有 3.9、`Mean episode length` 只有 36 | 这两个数是"最近结束的回合"的平均；刚续训时最早结束的回合必然很短 | 不用管，几十次迭代后就恢复 |
| 停下后丢了 100 多次迭代 | checkpoint 每 250 次才存一个 | 尽量在 250 的整数倍之后停 |

## 下一步

走路策略有了。下一步本来是用它录参考动作，但在那之前要先解决一个问题：SuperMimic 只能跑在新版 mjlab 1.6 上，而 BAM 只支持旧版。
[第 3 章](03_supermimic_and_memory.zh-CN.md)先讲 SuperMimic 是什么、它在 8 GB 显卡上怎么装得下。
