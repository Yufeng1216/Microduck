# 04 · 把 BAM 舵机模型搬到 mjlab 1.6

[English](04_bam_port.md) · **简体中文**

这一章讲：为什么要搬、搬的时候改了什么、怎么证明搬过去以后算出来的东西和原版一样。
前置：[第 1 章](01_rl_basics.zh-CN.md) §6（BAM 是什么）。

## 1. 问题：两个库要的版本对不上

| | 要求 |
|---|---|
| BAM 官方包（`better-actuator-models`） | Python **< 3.13**，mjlab **< 1.4**，mujoco < 3.8 |
| SuperMimic | Python **3.13**，mjlab_research **1.6**，mujoco 4.0 |

两者装不进同一个环境（[第 0 章](00_environment.zh-CN.md)里两套环境就是这么来的）。
可是要求"两种方法都用 BAM M6 舵机"，所以 SuperMimic 那边也必须有 BAM。

可选的办法：

| 办法 | 问题 |
|---|---|
| 把 SuperMimic 降级到 mjlab 1.3 | SuperMimic 用了很多 1.6 的新功能，改动量巨大 |
| 不用 BAM，SuperMimic 用普通 PD 舵机 | 两边舵机不一样，对比就不公平了 |
| **把 BAM 的源码拷过来，改成能在 1.6 上跑** ✅ | 要证明改完以后算得和原版一样 |

## 2. 做法：只拷仿真需要的部分

BAM 是纯 Python 写的，许可证是 Apache-2.0，允许复制和修改，前提是保留许可证并注明改了什么。

拷到了 `third_party/bam/`：

| 拷了 | 没拷 |
|---|---|
| 舵机模型（`model.py`、`actuator.py`）、每种舵机的参数（`params/`）、mjlab 接口（`mjlab.py`）、测试台（`testbench*.py`） | 连接真舵机的驱动和录数据的脚本（要 dynamixel_sdk、zmq 等，仿真用不到） |

用的时候不安装，而是把这个文件夹加进 Python 的搜索路径：

```bash
PYTHONPATH=/mnt/d/桌面/Microduck/third_party uv run python ...
```

这样 `import bam` 就会找到我们这份。`scripts/train_supermimic.sh` 已经自动设好了。

PS：`PYTHONPATH` 是一个环境变量，告诉 Python "除了已安装的包，还去这些文件夹里找模块"。

## 3. 改了什么：只有 3 处

先逐个对比了 BAM 用到的 mjlab 接口在 1.3 和 1.6 里的样子（类名、函数参数、文件位置），大部分没变。真正要改的只有：

| # | 改动 | 原因 |
|---|---|---|
| 1 | `RecomputeLevel.set_const` → `mujoco_warp.SetConstGroup.ALL` | 1.6 删了这个枚举。只在测试台里用到 |
| 2 | 环境重置时调用的 `compute()` **不再改任何状态** | 见下面 |
| 3 | `message.py` 里的 colorama（终端彩色输出）改成可选 | SuperMimic 环境里没装 |

### 第 2 处为什么最重要

BAM 的 `compute()` 每一步除了算力矩，还有两个"副作用"：

- 把这一步的摩擦写进 MuJoCo（`dof_frictionloss`），**所有**鸭子一起写；
- 记住这一步的力矩，下一步算电池压降要用。

mjlab 1.6 新增了一个行为：某几只鸭子重置以后，会**马上**调一次 `compute()`，给它们算一个初始力矩（`reset_env_ids` 不为空）。
原来的 BAM 不知道有这次调用，会用"一步并没有发生的时间"去覆盖**其他**鸭子的摩擦和压降状态。

这不会报错，只会让仿真悄悄变得和 1.3 不一样。改法：这次调用只算力矩，不改任何状态。
下一个真正的物理步之前反正会完整重算一次，所以结果和 1.3 完全一致。

PS：这种问题只看函数名对不对是发现不了的。要看 1.6 **在什么时候**调用这个函数。这是读 1.3 → 1.6 的 diff 时发现的。

## 4. 怎么证明搬得对

### 4.1 单摆对比

BAM 自带一个"单摆测试台"：一个舵机带一根摆杆。给它一串目标角度，看它实际怎么转。
同一组输入，分别用 **1.3 + 原版 BAM** 和 **1.6 + 移植版**跑，逐步比较：

```bash
bash scripts/bam_port/run_check.sh
```

6 条测试轨迹，XL330 M6，每条 4 秒（800 步）：正弦、阶跃、方波、不同电压、不同摆长，最后一条在 2 秒时断电，让摆自己落下去（考的是舵机被反向带动时的摩擦）。

| 轨迹 | 摆动幅度 | 最大位置差 | 最大力矩差 | 力矩峰值 |
|---|---|---|---|---|
| 0 | 1.65 rad | 5.0e-5 rad | 6.3e-5 Nm | 0.20 Nm |
| 1 | 2.17 rad | 4.9e-6 rad | 6.2e-6 Nm | 0.64 Nm |
| 2 | 1.86 rad | 2.8e-5 rad | 6.5e-5 Nm | 0.64 Nm |
| 3 | 2.45 rad | 1.0e-5 rad | 1.2e-5 Nm | 0.64 Nm |
| 4 | 0.91 rad | 2.0e-6 rad | 1.9e-6 Nm | 0.48 Nm |
| 5（2 秒后断电） | 2.09 rad | 7.3e-6 rad | 3.7e-6 Nm | 0.64 Nm |

最大位置差 5e-5 rad，也就是 **0.003°**。来源是 float32 的精度和两个版本 MuJoCo 求解器的细微差别。

PS：第一次测的时候我把舵机增益设成了 32（那是另一种舵机的值），摆几乎不动，误差当然很小，但什么也说明不了。
改成 XL330 的默认值 400 以后，摆幅到 2.5 rad、力矩打到上限 0.64 Nm，测试才有说服力。
**误差很小的时候，要先确认被测的东西真的在动。**

### 4.2 重置测试

```bash
cd ~/projects/microduck_ws/supermimic
PYTHONPATH=/mnt/d/桌面/Microduck/third_party uv run python /mnt/d/桌面/Microduck/scripts/bam_port/check_reset_path.py
```

4 只鸭子里只重置 1 号，检查另外 3 只的摩擦和压降状态是不是一个数都没变。结果：`PASS`。

### 4.3 整只鸭子上的对比

写第 5 章的跟踪任务时，又在整只鸭子上对比了一次：动作全给 0（目标角度一直是站姿），看关节怎么"塌"、多久倒：

| | 0.24 秒时关节误差 | 0.48 秒 | 倒下的时间 |
|---|---|---|---|
| 1.3 + 原版 BAM | 0.064–0.073 rad | 0.09–0.12 rad | 1.2–1.9 s |
| 1.6 + 移植版 | 0.071–0.076 rad | 0.10–0.12 rad | 1.2–1.7 s |

两边一样。

## 5. 文件

| 文件 | 作用 |
|---|---|
| `third_party/bam/` | 移植后的 BAM；`README.md` 写着来源（commit `62bd8ce`）和每处改动 |
| `scripts/bam_port/rollout_pendulum.py` | 跑 6 条单摆轨迹，存成 npz。两个环境里各跑一次 |
| `scripts/bam_port/compare.py` | 比较两个 npz，打印上面那张表 |
| `scripts/bam_port/run_check.sh` | 一条命令跑完上面三步 |
| `scripts/bam_port/check_reset_path.py` | 重置测试（只能在 1.6 环境里跑） |

## 下一步

两边都有 BAM 了。[第 5 章](05_tracking_task.zh-CN.md)写两种方法共用的动作跟踪任务。
