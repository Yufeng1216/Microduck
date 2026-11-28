# 05 · 动作跟踪任务：两种方法共用的考题

[English](05_tracking_task.md) · **简体中文**

这一章写"考题"本身：给鸭子一段参考动作，让它在仿真里照着做。PPO 和 SuperMimic 都在这道题上训练、在这道题上评分。
前置：[第 1 章](01_rl_basics.zh-CN.md)（奖励、回合），[第 4 章](04_bam_port.zh-CN.md)（为什么 1.6 上也有 BAM）。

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

为什么 benchmark 比的是跟踪？SuperMimic 是专门做动作跟踪的方法。在它擅长的任务上比，才公平。

## 2. 照着 G1 的任务改成鸭子

mjlab 1.6 自带人形机器人 G1 的跟踪任务（BeyondMimic 的复现），SuperMimic 也是在它上面做的。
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

前三项也会作为"背景信息"告诉 SuperMimic 的世界模型（它知道这只鸭子的脚有多滑）。

## 3. 一个任务，两个版本

两种方法训练在**同一个任务定义**上，只在"策略能看到什么"上按各自的官方做法不同：

| | PPO 版 `Mjlab-Tracking-Flat-Microduck` | SuperMimic 版 `SuperMimic-GenCoord-Microduck` |
|---|---|---|
| 策略输入 | 85 维：参考动作 + 身体相对参考的位置朝向 + IMU + 关节 + 上一步动作 | **48 维**：重力方向、角速度、关节角度/速度、上一步动作（真机上都能测到）；参考动作单独作为 `goal`（未来 10 帧，370 维） |
| 世界模型预测的 | — | `full_state` 41 维：身体位置(3)、朝向(4)、关节角度(14)、身体速度(6)、关节速度(14) |
| 动作 | 14 个舵机的目标角度 | 同 |
| 推搡 | 有（每 1–3 秒随机推一下） | 没有（SuperMimic 上游也去掉了） |
| 关节超限惩罚 | −10 | −2（SuperMimic 的值） |

PS：PPO 跟踪**也在 mjlab 1.6 上训**，而不是 microduck_rl 的 1.3。这样两种方法的仿真器版本、任务定义、BAM 完全一样，差别只剩"怎么学"。mjlab 1.6 自带 PPO 跟踪的训练器。

## 4. 代码

| 文件 | 作用 |
|---|---|
| `src/microduck_bench/robot.py` | 鸭子 + BAM 舵机的配置，对应 microduck_rl 的 `MICRODUCK_WALK_ROBOT_CFG` |
| `src/microduck_bench/tracking.py` | 跟踪任务本身，以及 PPO 的超参数（和 G1 一样，512-256-128） |
| `src/microduck_bench/supermimic_task.py` | 注册上面两个版本的任务 |
| `scripts/make_test_motion.py` | 生成一段测试动作：站着，头慢慢点（±0.25 rad，4 秒一个来回），10 秒 |
| `scripts/check_microduck_env.py` | 不训练，只把环境建起来走 3 秒，几秒钟就能发现配置写错的地方 |
| `scripts/train_supermimic.sh` | SuperMimic 训练入口（第 3 章的本地配置已经写在里面） |

PS：为什么任务代码放在本仓库的 `src/`，而不是改上游？上游的代码我们一行没动，所有改动都在自己的文件里，谁写了什么一目了然。
`train_supermimic.py` 只是先 `import` 我们的任务（把它注册进 mjlab），再调用 SuperMimic 自己的训练脚本。

## 5. 动作文件 `motion.npz`

mjlab 的跟踪任务和 SuperMimic 读的是同一种格式：

| 字段 | 形状 | 含义 |
|---|---|---|
| `root_pos_w` | (帧数, 3) | 身体在世界坐标里的位置 |
| `root_quat_w` | (帧数, 4) | 身体朝向（四元数，w x y z） |
| `root_lin_vel_w` / `root_ang_vel_w` | (帧数, 3) | 身体的线速度 / 角速度 |
| `joint_pos` / `joint_vel` | (帧数, 14) | 14 个关节的角度 / 角速度 |
| `joint_names` | (14,) | 关节名字，顺序要和机器人模型里一致 |
| `fps` | 标量 | 每秒几帧（我们用 50） |

现在只有一段**测试动作**（站着点头），只用来检查流水线能不能跑通。真正的动作库见[第 6 章](06_motion_library.zh-CN.md)。

```bash
cd ~/projects/microduck_ws/supermimic
PYTHONPATH=/mnt/d/桌面/Microduck/src:/mnt/d/桌面/Microduck/third_party \
  uv run python /mnt/d/桌面/Microduck/scripts/make_test_motion.py ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

站姿的身体高度是算出来的：先把鸭子摆成站姿，再往下移，直到脚底刚好碰到地面（0.1189 m）。

## 6. 先检查，再训练

```bash
cd ~/projects/microduck_ws/supermimic
export PYTHONPATH=/mnt/d/桌面/Microduck/src:/mnt/d/桌面/Microduck/third_party
uv run python /mnt/d/桌面/Microduck/scripts/check_microduck_env.py Mjlab-Tracking-Flat-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
uv run python /mnt/d/桌面/Microduck/scripts/check_microduck_env.py SuperMimic-GenCoord-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

它会打印每组观测的维度，然后用全 0 的动作走 3 秒，报告身体高度和每种结束条件触发了几次。

PS：**动作全 0 时鸭子会倒，这是正常的**。全 0 = 目标角度一直是站姿，但 XL330 在增益 200 下比较"软"，光靠一个固定目标撑不住身体，关节会慢慢塌下去，1–2 秒后倒下。
在原版（microduck_rl，mjlab 1.3）上测是一样的（第 4 章 §4.3）。所以站稳要靠策略主动调整，这正是要训练的东西。

PS：倒下以后身体高度会变成负数（掉到地面以下了）。因为 `robot_walk.xml` 只有脚底有碰撞体。
microduck_rl 的走路任务也是这样，摔倒后回合马上结束，所以不影响训练。

然后跑一个短的 SuperMimic 训练，确认整条流水线能跑：

```bash
bash scripts/train_supermimic.sh ~/projects/microduck_ws/data/microduck_stand_nod.npz --runner.max-iterations 2000
```

PS：SuperMimic 的 `max-iterations` 数的是**仿真步**，日志每 10 步打印一次，所以 2000 步会打印 200 次（`Learning iteration N/200`）。

第一次冒烟训练的结果（2048 只鸭子，站着点头的测试动作，RTX 3070 Laptop）：

| 项 | 第 1 次打印 | 第 200 次打印 |
|---|---|---|
| 累计仿真步数 | 2.3 万 | 408 万 |
| 世界模型的预测误差 `Loss/state` | 2.12 | **0.055** |
| 每 10 步用时 | 384 秒（第一次要编译） | 3.8 秒（采样 0.5 + 世界模型 1.4 + 策略 1.9） |
| 总用时 | | 18 分 39 秒 |

能看出来的：**整条流水线能跑通**，世界模型在学（误差降了约 40 倍）。
还看不出来的：策略好不好。408 万步对 SuperMimic 来说也只是刚开始，回合还经常因为"身体太低"结束，而且测试动作只是站着点头。真正的效果要在正式的动作库上训完才知道。

## 7. 踩坑记录

| 现象 | 原因 | 解决 |
|---|---|---|
| `CollisionCfg.__init__() missing 2 required positional arguments: 'contype' and 'conaffinity'` | 1.3 里这两个参数默认是 1，1.6 改成必填 | 显式写 `contype=1, conaffinity=1`（行为不变） |
| `AttributeError: 'float' object has no attribute 'to'`（SuperMimic 启动时） | SuperMimic 默认动作缩放是"每个关节一个数"的张量（G1 就这样配），鸭子照抄 microduck_rl 写了数字 `1.0` | 写成 `{".*": 1.0}`：每个关节都是 1.0，意思一样 |
| 动作全 0 时 8 个环境 3 秒"摔倒"25 次 | 不是 bug：舵机软，必须靠策略主动平衡（见 §6） | 无需处理 |
| 第一次训练很久没有日志 | 编译 GPU 代码，约 4 分钟 | 等 |

## 下一步

- 录真正的动作库（不同速度、转向的走路片段）：[第 6 章](06_motion_library.zh-CN.md)。
- 两种方法在这个任务上正式训练。
