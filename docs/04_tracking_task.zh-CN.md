# 04 · 动作跟踪任务：让鸭子照着参考动作做

[English](04_tracking_task.md) · **简体中文**

这一章写任务本身：给鸭子一段参考动作，让它在仿真里照着做。后面用 PPO 在这个任务上训练、评分。
前置：[第 1 章](01_rl_basics.zh-CN.md)（奖励、回合），[第 3 章](03_bam_port.zh-CN.md)（为什么 1.6 上也有 BAM）。

## 1. 跟踪任务是什么

第 2 章的走路任务，指令是"以 0.3 m/s 往前走"。怎么走，策略自己决定。
跟踪任务的指令是一整段**参考动作**：每一帧身体在哪、朝哪、每个关节多少度。策略要做的就是**照着做**。

| | 走路任务（第 2 章） | 跟踪任务（本章） |
|---|---|---|
| 指令 | 目标速度（3 个数） | 参考动作的接下来几帧（几百个数） |
| 奖励 | 速度跟上了吗、站直了吗、抬脚了吗…… | **身体各部位和参考差多少**（位置、朝向、速度） |
| 摔倒 | 身体倾斜太大 | 身体比参考低太多，或者朝向差太多 |
| 怎么开始一回合 | 从站姿开始 | 从参考动作里**随机挑一帧**，把鸭子摆成那一帧的样子开始 |

最后一行叫**参考状态初始化**（Reference State Initialization）。好处是策略能从动作的任意位置开始练，不用每次都从头练起。

为什么做跟踪，而不是只做走路？跟踪是一种通用的接口：同一个策略，换一段参考动作就能做不同的事，不用为每个动作单独设计奖励。

## 2. 照着 G1 的任务改成鸭子

mjlab 1.6 自带人形机器人 G1 的跟踪任务（BeyondMimic 的复现）。
我们照着它，把机器人换成鸭子。需要换的东西：

| 要换的 | G1 | 鸭子 |
|---|---|---|
| 机器人模型 | G1 的 XML | microduck_rl 的 `robot_walk.xml`（直接读上游的文件，不复制） |
| 舵机 | G1 的电机 | BAM XL330 M6，参数照抄 microduck_rl：增益 200、电池 6.5–8.2 V、延迟 3–6 步 |
| 根部 | `torso_link` | `trunk_base`（鸭子的身体） |
| 比较哪些部位 | 骨盆、髋、膝、踝、躯干、肩、肘、腕，共 14 个 | 身体、两边的髋/膝/踝、脖子、头，共 9 个（鸭子没有手臂） |

### 2.1 数字怎么缩放

G1 约 0.8 m 高，鸭子约 0.12 m，小了 6–7 倍。G1 的很多数字是按人的尺寸定的，直接照抄会出问题。
比如"身体比参考低 0.25 m 就算摔倒"：鸭子整个才 0.12 m 高，永远不会触发。

规则：

| 数字的类型 | 怎么缩放 | 例子 |
|---|---|---|
| 长度 | × 约 0.2 | 位置奖励的容差 0.3 m → 0.05 m；"摔倒"阈值 0.25 m → 0.05 m；开局位置随机 ±5 cm → ±1 cm |
| 线速度 | × 约 0.4 | 速度奖励的容差 1.0 → 0.4 m/s；开局速度随机 ±0.5 → ±0.2 m/s |
| 角度、角速度 | 不变 | 朝向奖励的容差 0.4 rad |

PS：速度为什么是 × 0.4，不是 × 0.2？形状相似、只是大小不同的两个机器人做同一个动作，速度和身高的**平方根**成正比（物理上叫弗劳德缩放）。
√(0.12 / 0.8) ≈ 0.4。直觉上：小狗的腿短，但步子迈得快，所以速度没有缩小得那么多。

每个改过的数字在 `src/microduck_bench/tracking.py` 里都有注释，写着 G1 原来是多少。

### 2.2 域随机化

| 随机什么 | 范围（照抄 microduck_rl 走路任务） |
|---|---|
| 脚底摩擦 | 0.7–1.3 |
| 身体重心 | ±3 mm |
| 关节编码器偏差 | ±0.015 rad |
| BAM：电池电压、负载压降、命令延迟 | 6.5–8.2 V、0–0.2 V/Nm、3–6 个物理步（在舵机配置里，自动生效） |

## 3. 策略能看到什么

| | 内容 |
|---|---|
| actor 输入（85 维） | 参考动作的当前帧：关节角度和角速度（28）+ 参考的身体位置/朝向相对鸭子自己（3 + 6）+ IMU 的线速度、角速度（6）+ 关节角度/速度（28）+ 上一步的动作（14） |
| critic 输入（166 维） | actor 的全部 + 9 个身体部位相对根部的位置和朝向（只在训练时用，见第 1 章 §3.2 的"非对称 actor-critic"） |
| 动作 | 14 个舵机的目标角度（相对站姿，缩放 1.0，和 microduck_rl 一样） |
| 推搡 | 每 1–3 秒随机推一下（训练时） |

PS：跟踪任务在 mjlab 1.6 上训，而不是 microduck_rl 的 1.3：1.6 自带最新的 BeyondMimic 跟踪任务和它的 PPO 训练器。代价是 BAM 要搬过去（第 3 章）。

## 4. 代码

| 文件 | 作用 |
|---|---|
| `src/microduck_bench/robot.py` | 鸭子 + BAM 舵机的配置，对应 microduck_rl 的 `MICRODUCK_WALK_ROBOT_CFG` |
| `src/microduck_bench/tracking.py` | 跟踪任务本身，以及 PPO 的超参数（和 G1 一样，512-256-128） |
| `src/microduck_bench/tasks.py` | 把任务注册进 mjlab，名字是 `Mjlab-Tracking-Flat-Microduck` |
| `scripts/make_test_motion.py` | 生成一段测试动作：站着，头慢慢点（±0.25 rad，4 秒一个来回），10 秒 |
| `scripts/check_microduck_env.py` | 不训练，只把环境建起来走 3 秒，几秒钟就能发现配置写错的地方 |
| `scripts/train_ppo_tracking.sh` | PPO 训练入口：`smoke` / `full`，支持 `--resume`（第 6 章） |

PS：为什么任务代码放在本仓库的 `src/`，而不是改上游？上游的代码我们一行没动，所有改动都在自己的文件里，谁写了什么一目了然。
`train_ppo_tracking.py` 只是先 `import` 我们的任务（把它注册进 mjlab），再调用 mjlab 自己的训练脚本。

## 5. 动作文件 `motion.npz`

mjlab 的跟踪任务读的格式：

| 字段 | 形状 | 含义 |
|---|---|---|
| `root_pos_w` | (帧数, 3) | 身体在世界坐标里的位置 |
| `root_quat_w` | (帧数, 4) | 身体朝向（四元数，w x y z） |
| `root_lin_vel_w` / `root_ang_vel_w` | (帧数, 3) | 身体的线速度 / 角速度 |
| `joint_pos` / `joint_vel` | (帧数, 14) | 14 个关节的角度 / 角速度 |
| `joint_names` | (14,) | 关节名字，顺序要和机器人模型里一致 |
| `fps` | 标量 | 每秒几帧（我们用 50） |

现在只有一段**测试动作**（站着点头），只用来检查流水线能不能跑通。真正的动作库见[第 5 章](05_motion_library.zh-CN.md)。

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
$PY16 $MICRODUCK_REPO/scripts/make_test_motion.py ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

站姿的身体高度是算出来的：先把鸭子摆成站姿，再往下移，直到脚底刚好碰到地面（0.1189 m）。

## 6. 先检查，再训练

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
export PYTHONPATH=$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party
$PY16 $MICRODUCK_REPO/scripts/check_microduck_env.py Mjlab-Tracking-Flat-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

它会打印每组观测的维度，然后用全 0 的动作走 3 秒，报告身体高度和每种结束条件触发了几次。

PS：**动作全 0 时鸭子会倒，这是正常的**。全 0 = 目标角度一直是站姿，但 XL330 在增益 200 下比较"软"，光靠一个固定目标撑不住身体，关节会慢慢塌下去，1–2 秒后倒下。
在原版（microduck_rl，mjlab 1.3）上测是一样的（第 3 章 §4.3）。所以站稳要靠策略主动调整，这正是要训练的东西。

PS：倒下以后身体高度会变成负数（掉到地面以下了）。因为 `robot_walk.xml` 只有脚底有碰撞体。
microduck_rl 的走路任务也是这样，摔倒后回合马上结束，所以不影响训练。

然后跑一次冒烟训练（64 只鸭子 × 5 次迭代，约 2 分钟），确认"建环境 → 仿真 → 算奖励 → PPO 更新 → 存 checkpoint"整条链路能跑：

```bash
bash scripts/train_ppo_tracking.sh smoke
```

## 7. 踩坑记录

| 现象 | 原因 | 解决 |
|---|---|---|
| `CollisionCfg.__init__() missing 2 required positional arguments: 'contype' and 'conaffinity'` | 1.3 里这两个参数默认是 1，1.6 改成必填 | 显式写 `contype=1, conaffinity=1`（行为不变） |
| 动作全 0 时 8 个环境 3 秒"摔倒"25 次 | 不是 bug：舵机软，必须靠策略主动平衡（见 §6） | 无需处理 |
| 第一次训练很久没有日志 | 编译 GPU 代码，约 4 分钟 | 等 |

## 下一步

- 录真正的动作库（不同速度、转向的走路片段）：[第 5 章](05_motion_library.zh-CN.md)。
- 在这个任务上正式训练 PPO：[第 6 章](06_training.zh-CN.md)。
