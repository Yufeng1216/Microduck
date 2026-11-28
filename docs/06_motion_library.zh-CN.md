# 06 · 动作库：把走路策略录成参考动作

[English](06_motion_library.md) · **简体中文**

跟踪任务（第 5 章）需要参考动作。这一章用一个走路策略在仿真里按不同的速度走，把每一帧录成 `motion.npz`，攒成一个动作库。
前置：[第 2 章](02_ppo_walking_baseline.zh-CN.md)（走路策略），[第 5 章](05_tracking_task.zh-CN.md)（`motion.npz` 的格式）。

## 1. 思路

```
走路策略 + 固定的速度指令 ──▶ 在 microduck_rl 的仿真里走 12 秒 ──▶ 每一帧记下身体位置/朝向/速度、14 个关节角度/速度
                                                              │
                                                              ▼
                                          一段动作 = 一个 .npz；21 段 = 动作库
```

录制在 microduck_rl 的环境里做（mjlab 1.3 + 原版 BAM），也就是训练走路策略的那个环境。
录下来的只是"身体和关节怎么动"，和用哪个仿真器无关，所以 1.6 的跟踪任务可以直接用。

## 2. 用哪个走路策略

本来打算用第 2 章我们自己训的 PPO 策略，但录出来发现它**大部分指令下站着不动**：只训了 2000 次迭代（官方默认 50,000 次），学会了不摔，没学会听指令。

所以改用 Pollen 官方发布的走路策略：

| 项 | 内容 |
|---|---|
| 文件 | `alpha_walking.onnx`，794 kB |
| 来源 | Hugging Face [`pollen-robotics/microduck-policies`](https://huggingface.co/pollen-robotics/microduck-policies)，Apache-2.0 |
| 输入 / 输出 | 61 维观测 → 14 个舵机目标角度，50 Hz；观测归一化已经打包在里面 |
| 放在哪 | `~/projects/microduck_ws/policies/official/`（不进 git） |

```bash
mkdir -p ~/projects/microduck_ws/policies/official && cd $_
curl -L -o alpha_walking.onnx https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/alpha_walking.onnx
```

PS：参考动作只是"考题"，不参加最终对比，所以用官方策略来出题不影响公平。反而动作更像真机上的步态。

ONNX 文件里存着元数据：观测的顺序、关节的顺序、站姿。录制脚本加载时会和环境**逐项核对**，有一项对不上就报错停下：

```
[onnx] alpha_walking.onnx: observation order, joint order and default pose match the env
```

## 3. 录哪些动作

| 片段 | 指令（前后 m/s, 左右 m/s, 转向 rad/s） |
|---|---|
| `stand` | 0, 0, 0 |
| `fwd_slow` / `fwd` | 0.2 / 0.4 前进 |
| `back_slow` / `back` | −0.2 / −0.4 后退 |
| `left` / `right` | ±0.3 侧移 |
| `turn_left` / `turn_right` | ±1.0 原地转 |
| `fwd_turn_left` / `fwd_turn_right` | 0.3 前进 + ±0.5 转向 |

每种指令 2 只鸭子（域随机化不同：脚摩擦、重心、电池电压……），每段 12 秒。
录的时候关掉推搡（不然推一下也会被录进参考动作里），开局固定在原点、朝 +x、站着。

## 4. 两个坑

### 4.1 小指令下站着不动：要"推一把"

第一次录的时候，前进 0.15、后退、侧移、原地转，**两个策略**（我们的和官方的）都站着不动，腿几乎没动（关节变化 < 0.02 rad）。
两个不同的策略表现一样，说明问题不在策略本身。排查步骤：

1. 确认指令确实送到了策略输入里：打印观测的第 48–51 维，一直是设定值 ✅
2. 打开观测噪声：还是不动 → 不是"太安静、卡在站姿"
3. 指令加大到训练范围的上限：能走了
4. 先用大指令走 1 秒，再换成小指令：**能继续走**

结论：策略**从站立起步**需要一个足够大的指令，起步以后小指令也能维持。
所以每段的前 1 秒用"同方向、放大到训练范围上限"的指令起步，然后换成这段自己的指令。
参考动作因此都是"站着 → 起步 → 稳定行走"，正好覆盖了起步这个过程。

PS：实际速度大约是指令的一半（指令 0.4 m/s，实际 0.18–0.21 m/s）。不影响：参考动作要的是"自然的走路"，指令只是个标签。

### 4.2 原地转有时转不起来

即使起步推了一把，原地转向时还是偶尔有一只鸭子不动（同样的指令，另一只能转）。不动的那段只是另一段"站立"，没用。
所以脚本加了一条：**不是站立指令、但腿几乎不动（关节变化 < 0.05 rad）的片段丢掉**。走路片段的关节变化是 0.24–0.45 rad，站立是 0.006–0.03 rad，很好区分。

## 5. 怎么跑

```bash
bash scripts/record_motions.sh ~/projects/microduck_ws/policies/official/alpha_walking.onnx
```

不给参数时默认用我们自己 PPO 训练的最后一个 checkpoint。输出在 `~/projects/microduck_ws/data/motions/`，每段一个 `walk_<名字>_<编号>.npz`。

结果（每次跑会略有不同，因为域随机化是随机的）：

| 片段 | 指令 | 实际平均速度（2 秒以后） |
|---|---|---|
| stand ×2 | 0, 0, 0 | 0 |
| fwd_slow ×2 | 0.2 | 0.10 m/s |
| fwd ×2 | 0.4 | 0.05 / 0.18 m/s |
| back_slow ×2 | −0.2 | −0.08 / −0.09 m/s |
| back ×2 | −0.4 | −0.20 / −0.21 m/s |
| left / right ×4 | ±0.3 | ±0.05–0.06 m/s |
| turn_left ×2 | +1.0 | +0.35 / +0.43 rad/s |
| turn_right ×1 | −1.0 | −0.58 rad/s（另一段腿没动，丢掉） |
| fwd_turn ×4 | 0.3, ±0.5 | 0.14–0.15 m/s，±0.18–0.24 rad/s |

一共 **21 段 × 12 秒 ≈ 4.2 分钟**。没有一段摔倒。

## 6. 检查：在 1.6 的跟踪任务里能不能加载

```bash
cd ~/projects/microduck_ws/supermimic
export PYTHONPATH=/mnt/d/桌面/Microduck/src:/mnt/d/桌面/Microduck/third_party
uv run python /mnt/d/桌面/Microduck/scripts/check_microduck_env.py SuperMimic-GenCoord-Microduck "$HOME/projects/microduck_ws/data/motions/*.npz"
```

`motion_file` 可以写成通配符 `*.npz`，mjlab 会把所有片段拼成一个动作库，训练时从里面随机挑片段、随机挑起始帧。
PPO 版和 SuperMimic 版两个任务都能正常加载 21 段。

## 7. 踩坑记录

| 现象 | 原因 | 解决 |
|---|---|---|
| 我们自己的策略大多数指令下不动 | 只训了 2000 次迭代，还没学会听指令 | 改用官方 `alpha_walking.onnx` |
| 官方策略在小指令下也不动 | 从站立起步需要大指令 | 前 1 秒用放大到上限的同方向指令起步 |
| 原地转偶尔转不起来 | 和域随机化有关，同样的指令有的鸭子不动 | 丢掉腿几乎不动的走路片段 |
| 录的动作里会有被推的样子 | 走路任务的 play 模式每 0.5–1 秒推一次 | 录制时关掉推搡 |

## 下一步

动作库有了。第 7 章（还没写）：两种方法在这个动作库上正式训练。
