# 代码讲解：从环境搭建到 sim2sim

[English](code_walkthrough.md) · **简体中文**

这篇按**项目推进的顺序**，把仓库里每一个脚本逐段讲清楚：它解决什么问题、每段代码在做什么、为什么这样写，以及它调用的 mjlab / BAM 内部代码在做什么。

和其他教程的分工：`00`–`07` 讲**怎么操作、结果是什么**；这篇讲**代码在干什么**。Python / bash 语法第一次出现时解释（标为 📘）。

| 阶段 | 脚本 | 一句话 |
|---|---|---|
| 0 环境 | [`env.sh`](#1-scriptsenvsh) | 所有脚本共用的路径和设置 |
| 0 环境 | [`setup.sh`](#2-scriptssetupsh) | 克隆两个上游仓库到固定提交，装两套环境 |
| 2 走路 | [`train_ppo.sh`、`bench.sh`](#3-scriptstrain_pposh-和-benchsh) | 走路基线的训练预设和续训；测速 |
| 3 BAM | [`third_party/bam/`、`bam_port/*`](#4-third_partybam-和-scriptsbam_port) | 移植改了哪几行；怎么和原版对比 |
| 4 任务 | [`robot.py`](#5-srcmicroduck_benchrobotpy) | 鸭子 + BAM 舵机的配置 |
| 4 任务 | [`tracking.py`](#6-srcmicroduck_benchtrackingpy) | 从 G1 的 tracking 任务改成鸭子 |
| 4 任务 | [`tasks.py`、`train_ppo_tracking.*`](#7-taskspy-和-train_ppo_tracking) | 注册任务、训练入口 |
| 4 任务 | [`make_test_motion.py`、`check_microduck_env.py`](#8-make_test_motionpy-和-check_microduck_envpy) | 测试动作；不训练先检查环境 |
| 5 动作库 | [`record_motions.py`](#9-scriptsrecord_motionspy) | 用走路策略录 21 段参考动作 |
| 7 评测 | [`evaluate.py`](#10-scriptsevaluatepy) | 逐段打分，顺便录轨迹 |
| 7 评测 | [`robustness.py`](#11-scriptsrobustnesspy) | 把一项扰动调大再评测 |
| 7 评测 | [`render_motion.py`、`render_policy.py`、`make_hero.py`](#12-渲染render_motionpyrender_policypymake_heropy) | GIF 和封面 |
| 6 训练 | [`plot_training.py`](#13-scriptsplot_trainingpy) | 拼三段日志画训练曲线 |
| 7 sim2sim | [`sim2sim_gpu.py`、`sim2sim.py`](#14-sim2sim_gpupy-和-sim2simpy) | 换一个仿真器跑同一个策略 |
| 内部 | [mjlab 内部做了什么](#15-mjlab-内部一次-envstep-和-motioncommand) | 一次 `env.step` 的顺序、MotionCommand |

---

## 1. `scripts/env.sh`

**问题：** 十几个脚本都要知道"上游仓库在哪、本仓库在哪、用哪个 Python"。每个脚本各写一遍，改一处就要改十处。

```bash
export MICRODUCK_WS="${MICRODUCK_WS:-$HOME/projects/microduck_ws}"
export MICRODUCK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY16="$MICRODUCK_WS/mjlab_research/.venv/bin/python"
export MICRODUCK_RUNS="$MICRODUCK_WS/runs"
```

- 📘 `export 名字=值`：设置**环境变量**，当前 shell 和它启动的所有程序（比如 Python）都能读到。
- 📘 `${变量:-默认值}`：变量没设过就用默认值。所以想把工作区放到别处，运行前 `export MICRODUCK_WS=...` 就行，不用改脚本。
- 📘 `$(命令)`：运行命令，把它的输出当成字符串。`${BASH_SOURCE[0]}` 是这个文件自己的路径，`dirname` 取它所在的文件夹（`scripts/`），`/..` 再往上一级就是仓库根目录。→ 不管从哪个目录运行脚本，`MICRODUCK_REPO` 都对。
- `PY16`：mjlab 1.6 那套环境的 Python。直接调用它而不是 `uv run`，原因见第 0 章 §5。

```bash
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$MICRODUCK_WS/.uv-python}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export PIN_MICRODUCK_RL="0daab160..."
```

- `PATH`：uv 装在 `~/.local/bin`。从 Windows 用 `wsl -- bash 脚本.sh` 启动时，bash 不读登录配置，这个目录不在 `PATH` 里，会报 `uv: command not found`。
- 后两行对应第 0 章 §9 的两个坑（`~/.local` 是 root 的、下载超时）。
- `PIN_*`：上游仓库固定的提交，`setup.sh` 用它们。

📘 其他脚本开头都有一行 `source "$(dirname "${BASH_SOURCE[0]}")/env.sh"`。`source` 在**当前** shell 里运行另一个脚本，它 `export` 的变量在当前脚本里继续有效；直接 `bash env.sh` 的话，变量在那个子进程结束时就没了。

---

## 2. `scripts/setup.sh`

```bash
set -euo pipefail
command -v uv >/dev/null || { echo "uv not found: ..."; exit 1; }
```

- 📘 `set -euo pipefail`：bash 的"安全模式"。`-e` 任何命令失败就停；`-u` 用到没定义的变量就报错；`-o pipefail` 管道 `a | b` 里任何一段失败都算失败。
- 📘 `A || B`：A 失败才执行 B。`command -v uv` 找不到 uv 就返回失败 → 打印提示退出。`>/dev/null` 把输出扔掉。

```bash
clone_at() {  # clone_at <dir> <url> <commit>
  local dir=$1 url=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then git clone "$url" "$dir"; fi
  git -C "$dir" fetch --quiet origin
  git -C "$dir" checkout --quiet "$commit"
}
```

- 📘 bash 函数的参数是 `$1`、`$2`……；`local` 让变量只在函数里有效。
- 📘 `[ ! -d 路径 ]`：路径**不是**文件夹时为真。→ 已经克隆过就不再下载，所以**可以反复运行**。
- `git -C 目录`：在那个目录里执行 git，不用先 `cd`。
- `checkout 提交号`：切到固定的那个版本（第 0 章 §4 讲了为什么要固定）。

```bash
(cd microduck_rl && uv sync)
(cd mjlab_research && uv sync --extra cu130)
```

📘 `( ... )` 在**子 shell** 里运行：里面的 `cd` 不会影响外面，执行完还在原来的目录。`--extra cu130` 装 CUDA 13 版的 PyTorch（mjlab_research 的 `pyproject.toml` 里定义的可选依赖）。

---

## 3. `scripts/train_ppo.sh` 和 `bench.sh`

**问题：** 走路基线的命令很长；续训时还要找到最新的那次训练、最大的 checkpoint，再算剩下几次。

### 预设

```bash
PRESET=${1:?usage: train_ppo.sh <smoke|velocity> [--resume] [extra train args]}
shift
case "$PRESET" in
  smoke)    ENVS=64;   ITERS=5;    NAME=smoke ;;
  velocity) ENVS=4096; ITERS=2000; NAME=ppo_velocity_baseline ;;
esac
```

- 📘 `${1:?提示}`：第 1 个参数没传就打印提示并退出。`shift` 把参数整体左移一位（原来的 `$2` 变成 `$1`）。
- 📘 `case ... in 模式) 命令 ;; esac`：bash 的 switch。

### 续训

```bash
RUN=$(ls -d logs/rsl_rl/velocity/*_"$NAME" | sort | tail -1)
CKPT=$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
LEFT=$((ITERS - CKPT))
ARGS[3]=$LEFT
ARGS+=(--agent.load-run "$(basename "$RUN")" --agent.load-checkpoint "model_$CKPT.pt" --agent.resume True)
```

Logic：
1). 目录名以时间开头（`2026-11-27_19-59-34_...`），`sort | tail -1` 取最新的一个。
2). `sed 's/.*model_\([0-9]*\)\.pt/\1/'`：用正则把 `.../model_1750.pt` 变成 `1750`；`sort -n` 按数字排序（不加 `-n` 的话 `750` 会排在 `1750` 后面）。
3). 📘 `$((...))`：bash 的整数运算。剩下的次数 = 目标 − 已训的，因为 rsl_rl 续训时 `max-iterations` 是"再训多少次"（第 2 章 §4）。
4). 📘 `ARGS=(...)` 是数组，`ARGS[3]=...` 改第 4 个元素（`--agent.max-iterations` 后面那个数），`ARGS+=(...)` 往后追加。

```bash
uv run train "$TASK" "${ARGS[@]}" "$@" 2>&1 | tee "$LOG"
```

- 📘 `"${ARGS[@]}"`：把数组展开成一个个独立参数；`"$@"` 是用户多传的其他参数，原样交给训练程序。
- 📘 `2>&1 | tee 文件`：错误输出也并进来，一边显示在屏幕上，一边存进日志文件。

### `bench.sh`

```bash
( while true; do
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$GPU"
    sleep 3
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
```

- 📘 末尾的 `&` 让这段循环在**后台**跑，同时前台去训练；`$!` 是刚放到后台的进程号。
- 📘 `trap '命令' EXIT`：脚本结束时（不管正常结束还是出错）一定执行这条命令 → 把后台的显存记录器关掉。
- 最后 `sort -t, -k1 -n | tail -1`：按第一列（显存）排序取最大的一行，就是显存峰值。

---

## 4. `third_party/bam/` 和 `scripts/bam_port/`

为什么要移植、改了哪 3 处，见第 3 章。这里看代码。

### 最重要的一处：重置时不改状态

在 `third_party/bam/mjlab.py` 的 `BamActuator.compute()` 里，mjlab 1.6 重置几只鸭子后会马上调一次 `compute()`，这时 `cmd.reset_env_ids` 不为空。移植版在这种调用里**只算力矩**，跳过"把摩擦写进 MuJoCo"和"记住这一步的力矩"两件事。

PS: 每处改动在 `third_party/bam/README.md` 里都有一行说明，文件开头也标了 `Modified 2026 by ...`。这是 Apache-2.0 许可证的要求：改过的文件要注明改了。

### `rollout_pendulum.py`：两边跑同一组输入

```python
cases = [
    # (mass kg, length m, firmware kp, vin V, goal(t), torque_enable(t))
    (0.20, 0.10, 400, 7.4, 1.0 * np.sin(2 * np.pi * 0.5 * t), np.ones(STEPS, bool)),
    ...
    (0.50, 0.15, 400, 7.4, np.full(STEPS, 1.5), t < 2.0),   # 2 秒后断电
]
sim = Simulator(motor_name="xl330", model="m6")
pos, vel, ctrl = sim.rollout_logs(make_logs())
```

- 📘 `np.sin(2 * np.pi * f * t)`：`t` 是一个数组，numpy 对每个元素都算一次，得到整条正弦轨迹，不用写循环。
- 📘 `t < 2.0` 得到一个布尔数组：前 2 秒是 `True`（通电），之后 `False`（断电）。
- `Simulator` 是 BAM 自带的单摆测试台：`import bam` 时，原版环境里拿到的是原版 BAM，`PYTHONPATH=third_party` 时拿到的是我们的移植版。**同一个脚本在两个环境里各跑一次**，输入完全一样，差别只能来自移植。

### `compare.py`

```python
d = {k: np.abs(a[k][i] - b[k][i]).max() for k in units}
```

📘 **字典推导式**：一行生成 `{"pos": ..., "vel": ..., "ctrl": ...}`，每个值是两边差值绝对值的最大值。

### `check_reset_path.py`

```python
fl_before = sim.model.dof_frictionloss[:, act._dof_ids].clone()
entity.reset(env_ids)
act.reset(env_ids)
entity.write_data_to_sim(env_ids=env_ids)   # 1.6 的重置路径 → compute(reset_env_ids=[1])
ok_fl = torch.equal(fl_before[others], fl_after[others])
```

- 只重置 1 号鸭子，走一遍 1.6 的重置路径，然后检查 0、2、3 号的摩擦和压降状态**一个数都没变**（`torch.equal` 要求完全相等，不是"差不多"）。
- 📘 `.clone()`：复制一份。不复制的话 `fl_before` 和 `fl_after` 指向同一块显存，后面一改两个都变，比较就没意义了。

---

## 5. `src/microduck_bench/robot.py`

**问题：** microduck_rl 里有鸭子的配置（`MICRODUCK_WALK_ROBOT_CFG`），但它是给 mjlab 1.3 写的，在 1.6 里 import 不了。

```python
MICRODUCK_WALK_XML = _WS / "microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml"

def get_walk_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))
```

- 直接读上游仓库里的 XML，不复制 → 两边仿真的是同一只鸭子；而且模型文件是 CC BY-NC-SA 许可，不能放进本仓库。
- 📘 `Path / "子路径"`：`pathlib` 用 `/` 拼路径。
- `MjSpec`：MuJoCo 的"可编辑模型"。mjlab 先拿到 spec，按配置改（碰撞、执行器……），最后才编译成真正仿真用的 `MjModel`。

```python
HOME_FRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.125),
  joint_pos={r".*left_hip_roll.*": -0.0873, r".*right_hip_roll.*": 0.0873, ...},
)
```

站姿，照抄 microduck_rl 的 `HOME_FRAME`。📘 `r"..."` 是**原始字符串**：反斜杠不转义，写正则表达式时常用。这里的键是正则，`.*` 表示"任意字符任意多个"。

```python
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1, conaffinity=1,
  condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot_collision$": 1, ".*": 0},
  friction={r"^(left|right)_foot_collision$": (1.0,)},
)
```

- 名字以 `_collision` 结尾的 geom 才碰撞，其实就是两只脚底。脚底 `condim=3`（有摩擦的接触），`priority=1`（和地面接触时用脚底的摩擦参数）。
- PS: `CollisionCfg` 默认 `disable_other_geoms=True`：**没被匹配的 geom 全部关掉碰撞**。sim2sim 时要在 CPU 上原样复现这一点（§14）。
- 1.6 要求 `contype`、`conaffinity` 必须写，1.3 默认是 1（第 4 章 §7 的坑）。

```python
BAM_ACTUATOR = BamActuatorCfg(
  motor_name="xl330", model="m6",
  target_names_expr=(r"^(?!passive_).*",),
  kp_fw=200.0, vin_range=(6.5, 8.2), vin_drop_gain_range=(0.0, 0.2), vin_min=6.0,
  delay_min_lag=3, delay_max_lag=6,
)
```

- 📘 `(?!passive_)` 是正则的"否定前瞻"：名字**不以** `passive_` 开头的关节都用 BAM。
- `vin_range`、`vin_drop_gain_range`、`delay_*`：域随机化的范围，每只鸭子开局各抽一个值（第 4 章 §2.2）。

---

## 6. `src/microduck_bench/tracking.py`

**问题：** mjlab 自带 G1 的 tracking 任务配置（`make_tracking_env_cfg()`），我们要在它的基础上改成鸭子，而不是从零写。

### 思路：先拿 G1 的，再一项一项改

```python
def microduck_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_microduck_robot_cfg()}
  cfg.rewards.pop("self_collisions", None)
```

- `cfg` 是一个大的配置对象：场景、观测、动作、reward、终止条件、事件（域随机化、推搡）……都在里面。
- 📘 `字典.pop(键, None)`：删掉这个键；不存在也不报错。

```python
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = {".*": float(os.environ.get("MICRODUCK_ACTION_SCALE", "1.0"))}
```

- 📘 `assert 条件`：条件不成立就立刻报错停下。这里顺便告诉读代码的人（和编辑器）`action` 是什么类型。
- 动作缩放 1.0（和 microduck_rl 一样）：目标角度 = 站姿 + 1.0 × 网络输出。写成 `{".*": 值}` 的字典，mjlab 会把它变成每个关节一个值的张量。
- `os.environ.get(...)`：读环境变量，没有就用 `"1.0"`。正式训练不设它；它是排查 SuperMimic 时做对照实验留下的开关。

```python
  motion = cfg.commands["motion"]
  motion.anchor_body_name = ROOT_BODY        # "trunk_base"
  motion.body_names = TRACKED_BODIES         # 9 个部位
  motion.pose_range = dict(POSE_RANGE)       # 开局位置随机 ±1 cm ...
  cfg.rewards["motion_body_pos"].params["std"] = 0.05  # G1 0.3 m
```

缩放规则（长度 ×0.2，速度 ×0.4）见第 4 章 §2.1。每个数字后面的注释写着 G1 原来是多少。

### 一个"什么都不做"的事件

```python
@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(env, env_ids) -> None:
  """No-op startup event. ..."""
```

- **问题：** BAM 每一步都会把**每只鸭子自己的**摩擦写进 `dof_frictionloss`。但 MuJoCo Warp 默认所有鸭子共用一份模型参数，要"每只鸭子一份"必须先声明。mjlab 只会为"有事件声明要改"的字段做这个扩展。
- → 所以写一个函数体为空的启动事件，只用装饰器声明"我要改这两个字段"，让 mjlab 去扩展。microduck_rl 里也是这么做的。
- 📘 `@装饰器` 写在函数定义上面，相当于 `函数 = 装饰器(函数)`。这里装饰器只是给函数挂上"需要哪些字段"的标记。

### play 模式

```python
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion.pose_range = {}
    motion.sampling_mode = "start"
```

play 模式就是评测用的设置：回合不限时、observation 不加噪声、不推、开局不随机、从动作的开头开始。第 7 章 §1 的评测规则就建在它上面。

### PPO 设置

```python
def microduck_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True, ...),
    algorithm=RslRlPpoAlgorithmCfg(clip_param=0.2, entropy_coef=0.005, learning_rate=1.0e-3, ...),
    save_interval=500, num_steps_per_env=24, max_iterations=30_000,
  )
```

和 mjlab 的 G1 tracking 完全一样，每个参数的意思见第 1 章 §5。📘 `30_000`：数字里的下划线只是为了好读，等于 `30000`。

---

## 7. `tasks.py` 和 `train_ppo_tracking.*`

**问题：** mjlab 的训练脚本按**名字**找任务（`Mjlab-Tracking-Flat-Microduck`），我们的任务得先登记进它的任务表。

```python
if TASK not in list_tasks():
  register_mjlab_task(
    task_id=TASK,
    env_cfg=microduck_tracking_env_cfg(),
    play_env_cfg=microduck_tracking_env_cfg(play=True),
    rl_cfg=microduck_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
  )
```

- 训练用的配置和 play 用的配置一起登记；`runner_cls` 是 tracking 专用的 PPO runner（会在保存时顺便导出 ONNX）。
- `if TASK not in list_tasks()`：同一个进程里被 import 两次也不会重复登记报错。

```python
import microduck_bench.tasks  # noqa: F401  (registers the task)
from mjlab.scripts.train import main
```

`train_ppo_tracking.py` 就这两行：**先 import 我们的任务（import 的副作用就是登记）**，再调用 mjlab 自己的训练入口。📘 `# noqa: F401` 告诉代码检查工具"这个 import 看起来没用到，但是故意的"。

`train_ppo_tracking.sh` 的结构和 `train_ppo.sh` 一样（预设 + 续训），多了三件事：
- `export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party..."`：让 Python 找得到 `microduck_bench` 和移植版 `bam`（第 3 章 §2）。
- `--env.commands.motion.motion-file "$MOTIONS"`：动作库，默认 `data/motions/*.npz`。
- `--log-root "$MICRODUCK_RUNS/rsl_rl"`：训练结果放到 `runs/`。

---

## 8. `make_test_motion.py` 和 `check_microduck_env.py`

### 测试动作：站着点头

```python
data.qpos[:3] = (0.0, 0.0, 0.3)
...
mujoco.mj_forward(model, data)
for g in feet:
  centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
  local = centre + signs * half
  world = data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T
  lows.append(world[:, 2].min())
root_z = 0.3 - min(lows)
```

**问题：** 站姿下身体离地多高？XML 里没写。
Method：先把身体放在 0.3 m 高、腿摆成站姿，`mj_forward` 算出每个零件的位置；取两只脚底包围盒（aabb）8 个角里最低的那个点；身体高度 = 0.3 − 那个点的高度 → 脚底刚好贴地（0.1189 m）。

- 📘 `signs` 是 8 行 3 列的 ±1 矩阵，`centre + signs * half` 一次算出 8 个角（numpy 的**广播**：形状不同的数组按规则自动对齐）。
- 📘 `@` 是矩阵乘法：把局部坐标转到世界坐标。

```python
nod = 0.25 * np.sin(2 * np.pi * 0.25 * t)
joint_pos[:, names.index("head_pitch")] += nod
joint_vel = np.gradient(joint_pos, 1 / FPS, axis=0)
```

头 ±0.25 rad、4 秒一个来回。角速度用 `np.gradient` 对时间求数值导数得到。

### 不训练，先检查

```python
obs, _ = env.reset()
for _ in range(150):  # 3 s
  obs, rew, term, trunc, extras = env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
  for name in counts:
    counts[name] += int(tm.get_term(name).sum())
```

- 动作全 0 走 3 秒，统计每种终止条件触发了几次。配置写错（关节名、观测维度、碰撞……）几秒钟就会报错，不用等训练启动好几分钟。
- 鸭子会倒，这是正常的（第 4 章 §6）。

---

## 9. `scripts/record_motions.py`

**问题：** 让一个走路策略按固定的速度指令走 12 秒，把每一帧存下来。但走路任务的指令是**每隔几秒随机换一次**的。

### 用 ONNX 策略前先核对

```python
meta = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
assert terms == meta["observation_names"].split(","), ...
assert list(robot.joint_names) == meta["joint_names"].split(","), "joint order differs"
```

ONNX 文件里存着导出时的 observation 顺序、关节顺序、站姿。**顺序错一个，策略看到的就是乱码**，而且不会报错，只会走得很怪 → 所以先逐项核对，对不上就停。

### 换掉指令的"重新采样"

```python
def set_twist(env_ids: torch.Tensor) -> None:
  twist.vel_command_b[env_ids] = fixed[env_ids]
  ...
twist._resample_command = set_twist
```

- mjlab 的指令每隔一段时间调用 `_resample_command` 随机换一个。我们把这个方法**换成自己的函数**：到时间了也只是把指令设回固定值。这叫 monkey patch（运行时替换别人代码里的函数），不用改上游。
- 📘 `张量[env_ids] = 值`：只改这几只鸭子的那几行。

### 起步推一把

```python
peak = (target.abs() / ranges).amax(dim=1, keepdim=True)
kick = torch.where(peak > 0, target / peak.clamp(min=1e-6), target)
...
if k == int(FPS * KICK_S):
  fixed[:] = target
```

- `target / ranges` 看每个分量离训练范围上限有多近，`amax` 取最大的那个；`target / peak` 就是"同方向、放大到正好碰到上限"。
- 📘 `torch.where(条件, A, B)`：逐个元素选，条件为真取 A，否则取 B。站立指令（全 0）的 `peak` 是 0，保持原样，不除以 0。
- 前 1 秒用 `kick`，之后换成这段自己的指令（为什么见第 5 章 §4.1）。

### 存之前筛一遍

```python
leg_range = np.ptp(data["joint_pos"][i, sl][:, legs], axis=0).mean()
ok = not bool(fell[i]) and not (walking and leg_range < LEG_RANGE_MIN)
np.savez(out_dir / f"{clip}.npz", **{k: data[k][i] for k in keys}, joint_names=joint_names, fps=...)
```

- 📘 `np.ptp`（peak to peak）= 最大值 − 最小值，就是每个腿关节在这段里摆动了多大。
- 摔了的、或者是走路指令但腿几乎没动的，不存（第 5 章 §4.2）。
- 📘 `**字典` 把字典展开成一个个关键字参数：`np.savez(文件, root_pos_w=..., root_quat_w=..., ...)`。

---

## 10. `scripts/evaluate.py`

**问题：** 训练日志带着随机扰动，要一个固定规则的考试（规则见第 7 章 §1）。

### 建环境

```python
def make_env(task: str, n: int, device: str, tweak=None):
  cfg = load_env_cfg(task, play=True)
  if tweak is not None:
    tweak(cfg)
  cfg.scene.num_envs = n
  cfg.seed = SEED
  cfg.commands["motion"].motion_file = files
```

- `play=True`：用 §6 的 play 配置。
- `tweak`：一个"改配置的函数"，鲁棒性测试和 sim2sim 用它改条件（§11、§14）；平时是 `None`。
- `cfg.seed = SEED`：固定随机种子 → 开局抽到的 84 只鸭子每次都一样。

### 每只鸭子摆到自己那段动作的第 1 帧

```python
clip_of = torch.arange(n, device=device) % n_clips
wrapped.reset()
for c in range(n_clips):
  cmd.reset_to_frame(torch.nonzero(clip_of == c).flatten(), int(starts[c]))
```

- 84 只鸭子，第 i 只做第 `i % 21` 段 → 每段 4 只。
- 21 段动作在 mjlab 里是首尾相接的一长条，`starts[c]` 是第 c 段在这一长条里的起始帧。
- 📘 `torch.nonzero(布尔张量)` 返回所有为真的位置，就是"做第 c 段的那 4 只鸭子"的编号。

```python
env.sim.forward()
cmd.update_relative_body_poses()
obs = wrapped._to_tensordict(env.observation_manager.compute(update_history=True))
```

Limit：`reset_to_frame` 只把状态写进仿真，不会重新算 observation；`wrapped.get_observations()` 返回的是 `reset()` 时缓存的那一份，那时鸭子还没被摆到第 1 帧。
→ 所以先 `forward()`（由状态算出各零件的位置等），再更新相对位姿，最后重新算一次 observation。这个 bug 是 sim2sim 的 check 查出来的（§14），只影响第 0 步。

### 主循环

```python
for k in range(steps):
  action = policy(obs)
  obs, _, _, _ = wrapped.step(action)
  fell = env.termination_manager.terminated & active
  fell_at[fell] = k
  active &= ~fell
  for m in METRICS:
    sums[m] += torch.where(active, cmd.metrics[m], 0.0)
  counts += active.float()
```

- `terminated` 是这一步触发了摔倒类终止条件的鸭子（不含"时间到"）。
- 📘 `&` 和 `~` 是布尔张量的"且"和"非"。`active &= ~fell`：摔了的从"还在场"里去掉。
- 误差只加还在场的鸭子；最后每只鸭子的平均误差 = 总和 ÷ 在场步数。→ 摔倒以后的步不算，所以第 7 章说"先看成功率"。
- 📘 `with torch.no_grad():`：评测不需要梯度，关掉能省显存、更快。

### 顺便录轨迹（`record=True`）

```python
traj: dict[str, list] = {k: [] for k in (
  "root_pos_w", "root_quat_w", "joint_pos", "obs", "action",
  *(f"state_{s}" for s in STATE), *(f"metric_{m}" for m in METRICS))}
```

- 每段的第 1 只鸭子（编号 0–20），每一步记下：身体位姿和关节角（做 GIF 用），完整状态、策略看到的 observation、输出的动作、mjlab 算的误差（sim2sim 核对用）。
- 📘 `*(... for ...)` 把生成器展开进外面的元组里。
- 📘 `def record_state()` 定义在 `evaluate()` 里面，叫**闭包**：它能直接用外面的 `robot`、`traj`、`n_clips`，不用一个个传参数。

---

## 11. `scripts/robustness.py`

**问题：** 12 种条件，每种只改一个东西，其他和 §10 完全一样。

```python
def friction(mu: float):
  def tweak(cfg):
    cfg.events["foot_friction"].params["ranges"] = (mu, mu)
  return tweak

CONDITIONS = (
  ("foot friction", "0.4 (below training)", friction(0.4)),
  ...
)
for group, label, tweak in CONDITIONS:
  summary, _ = evaluate(model, tweak=tweak)
```

- 📘 **返回函数的函数**：`friction(0.4)` 返回一个"把摩擦设成 0.4 的 tweak 函数"，交给 `evaluate()` 在建环境前调用。这样每种条件只要一行。
- 范围设成 `(mu, mu)`：上下限相同，随机抽到的就一定是 `mu`。

```python
def pushes(scale: float):
  def tweak(cfg):
    push = load_env_cfg(TASK, play=False).events["push_robot"]
    push.params["velocity_range"] = {k: (lo * scale, hi * scale) for k, (lo, hi) in ...}
    cfg.events["push_robot"] = push
```

play 模式把推搡整个删了（§6），所以从**训练配置**里把它拿回来，再按倍数放大。

```python
def actuator(**changes):
  def tweak(cfg):
    art = cfg.scene.entities["robot"].articulation
    acts = tuple(dataclasses.replace(a, **changes) for a in art.actuators)
    cfg.scene.entities["robot"].articulation = dataclasses.replace(art, actuators=acts)
```

- 📘 `**changes` 收集任意多个关键字参数成一个字典：`actuator(delay_min_lag=9, delay_max_lag=9)`。
- 📘 `dataclasses.replace(对象, 字段=新值)`：复制一个 dataclass，只改指定的字段。配置对象可能是"冻结"的（不能直接改字段），所以用复制 + 替换。

```python
out.write_text(json.dumps({"model": model, "conditions": rows}, indent=2))  # after each, in case it stops
```

每跑完一种条件就写一次文件 → 中途停了，已经跑完的结果也不会丢。

---

## 12. 渲染：`render_motion.py`、`render_policy.py`、`make_hero.py`

### `render_motion.py`：运动学回放

```python
def set_frame(model, data, motion, k: int) -> None:
  data.qpos[:3] = motion["root_pos_w"][k]
  data.qpos[3:7] = motion["root_quat_w"][k]
  for j, name in enumerate(motion["joint_names"]):
    data.qpos[model.jnt_qposadr[model.joint(str(name)).id]] = motion["joint_pos"][k, j]
  mujoco.mj_forward(model, data)
```

- 只把每一帧的姿态**摆**进模型，`mj_forward` 只算运动学，不做物理仿真 → GIF 里看到的就是文件里存的东西本身。
- 📘 `enumerate(列表)` 同时给出序号和元素。
- `jnt_qposadr`：每个关节在 `qpos` 这个大数组里从第几位开始。自由关节（身体）占 7 位（位置 3 + 四元数 4），每个转动关节占 1 位。

```python
frames.append(Image.fromarray(r.render()).quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 * step / fps), loop=0, optimize=True)
```

- GIF 最多 256 色。地板是格子纹理，默认的"抖动"会让它满是噪点、文件很大 → 用 96 色、不抖动。
- 每 4 帧取 1 帧（50 fps → 12.5 fps），`duration` 按真实时间设 → 播放速度和真实一样。

### `render_policy.py`

```python
summary, _, trajs = evaluate(model, repeats=1, record=True)
for clip in clips:
  np.savez(out_dir / f"{clip}.npz", **trajs[clip])
```

调 `evaluate()` 录下每段的运行轨迹，存成和动作库一样格式的 npz，再交给 `render_motion.py` 画 → 上下两排 GIF 用的是同一个渲染脚本。

### `make_hero.py`

用 Pillow 一层层画封面：渐变背景 + 网格 → 虚线圆 → 鸭子（`render_motion.py still` 渲染的透明背景图）+ 阴影 → 标题 → 圆角。📘 `Image.alpha_composite(下层, 上层)` 按透明度把两张图叠起来。

---

## 13. `scripts/plot_training.py`

**问题：** 3 万次训练分在三个目录里（中途停过两次），要拼成一条曲线。

```python
for run in sorted(runs.glob("*_ppo_tracking")):
  acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
  acc.Reload()
  for tag in acc.Tags()["scalars"]:
    events = acc.Scalars(tag)[1:]
    data.setdefault(tag, {}).update({e.step: e.value for e in events})
```

- `EventAccumulator`：TensorBoard 自带的读日志工具。`size_guidance={"scalars": 0}` 表示全读，不抽样（默认只留 1 万个点）。
- 目录名以时间开头，`sorted` 就是从早到晚；用 `{迭代次数: 值}` 的字典存，后一段的同一个迭代会**覆盖**前一段的 → 重叠部分用后一段。
- `[1:]`：每段的第一次迭代是错误值（约 2 m），去掉（第 6 章 §4）。
- 📘 `字典.setdefault(键, {})`：键不存在就先放一个空字典，再返回它。

```python
def smooth(y, n=200):
  k = np.ones(n) / n
  return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")
```

200 点滑动平均：卷积核是 200 个 1/200。两头先用边上的值补齐（`pad ... "edge"`），这样平均后长度不变，开头和结尾也不会被拉向 0。

---

## 14. `sim2sim_gpu.py` 和 `sim2sim.py`

**问题：** 训练和评测用的是同一个仿真器（MuJoCo Warp + 移植版 BAM）。换一个仿真器（CPU 上的标准 MuJoCo + 原版 BAM 包），策略还能不能做？结果见第 7 章 §5，这里看代码。

难点不在"跑起来"，而在"**跑的是不是同一件事**"：observation 差一点、参考帧错一帧，策略都会做得更差，但不会报错。→ 所以分两步：先核对（check），再闭环跑（run）。

### GPU 那边：固定条件，全部录下来

```python
VIN, SAG_GAIN, LAG, FOOT_FRICTION = 7.35, 0.1, 4, 1.0

def nominal(cfg) -> None:
  for event in ("encoder_bias", "base_com"):
    cfg.events.pop(event)
  friction(FOOT_FRICTION)(cfg)
  actuator(vin_range=(VIN, VIN), vin_drop_gain_range=(SAG_GAIN, SAG_GAIN),
           delay_min_lag=LAG, delay_max_lag=LAG)(cfg)
```

- 两边要比，条件就得一样 → 不用随机，每一项取训练范围的中间值；编码器偏差、重心偏移直接去掉。
- 直接复用 `robustness.py` 的 `friction()`、`actuator()`（§11）。
- `evaluate(model, tweak=nominal, repeats=1, record=True)`：每段 1 只鸭子（条件固定，多只也一样），把 §10 说的状态、observation、动作、误差全部存进一个 npz。条件本身也存进去，CPU 那边读同一份，不用两边各写一遍。

### CPU 那边：把训练时的环境手工搭一遍

```python
for geom in spec.geoms:
  if geom.name == "floor":
    continue
  if geom.name in ("left_foot_collision", "right_foot_collision"):
    geom.contype, geom.conaffinity, geom.condim, geom.priority = 1, 1, 3, 1
    ...
  else:
    geom.contype, geom.conaffinity = 0, 0
```

照 `robot.py` 的 `CollisionCfg`（§5）：只有两只脚底碰撞，其他全关。XML 里其实还有一些 `self_collision_only` 的 geom，**不关的话 CPU 上会多出 mjlab 里没有的碰撞**。

```python
for act in spec.actuators:
  act.set_to_motor()
  act.forcerange = (-force_limit, force_limit)
  ...
  joint.damping = np.zeros((3, 1))
  joint.frictionloss = 0.0
  joint.solref_friction = STIFF_SOLREF_FRICTION
ctrl = MujocoController(bam, act_names, model, data, vin_drop_gain=sag_gain, vin_min=VIN_MIN)
```

- 这段照抄 microduck_rl 官方的 CPU 推理脚本（`scripts/infer_policy.py`）：XML 里的位置执行器改成**力矩电机**，力矩由 BAM 的 `MujocoController` 算；关节的阻尼、摩擦清零（BAM 每一步自己写）。
- `MujocoController.update()` 每个物理步调用一次：读关节角和角速度 → 按目标角度、电池电压算出力矩写进 `data.ctrl` → 更新这一步的摩擦。

```python
o.timestep, o.integrator, o.cone, o.solver = 0.005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, ...
o.iterations, o.ls_iterations, o.tolerance, o.ls_tolerance, o.impratio = 10, 20, 1e-8, 0.01, 1.0
```

物理参数和 mjlab tracking 任务一样（`tracking_env_cfg.py` 里设了 timestep、iterations、ls_iterations，其余是 mjlab `MujocoCfg` 的默认值）。

### 参考动作：自己做 FK

```python
self.ref = mujoco.MjData(model)  # forward kinematics of the reference
for f in range(n):
  self.ref.qpos[:3] = self.clip["root_pos_w"][f]
  ...
  mujoco.mj_kinematics(self.m, self.ref)
  for i, b in enumerate(BODIES):
    self.ref_pos[f, i] = self.ref.xpos[self.body[b]]
```

mjlab 的参考部位位置是 FK 现算的（§15），CPU 这边用**第二个 `MjData`**（不参与仿真）把参考姿态摆进去，`mj_kinematics` 算出 9 个部位的位置和朝向。一段动作加载时一次算完。

### observation：85 维，一项一项对上

```python
pos_b = qmat(rquat).T @ (apos - rpos)
ori_b = qmat(qmul(qconj(rquat), aquat))[:, :2].reshape(-1)
return np.concatenate([
  c["joint_pos"][f], c["joint_vel"][f], pos_b, ori_b,
  imu_lin_vel, imu_ang_vel,
  self.d.qpos[self.qadr] - DEFAULT_POSE, self.d.qvel[self.vadr], self.last_action,
])
```

- `pos_b`：参考身体相对鸭子身体的位置，转到**鸭子自己的坐标系**里（乘旋转矩阵的转置 = 反着转）。
- `ori_b`：相对朝向的旋转矩阵，只取前两列（6 个数）。和 mjlab 的 `matrix_from_quat(...)[..., :2].reshape(...)` 一样，按行展开。
- 顺序必须和训练时一模一样：`command`(28) → `motion_anchor_pos_b`(3) → `motion_anchor_ori_b`(6) → IMU 线速度(3) → 角速度(3) → 关节角(14) → 关节角速度(14) → 上一步动作(14)。
- 📘 四元数用 `(w, x, y, z)` 顺序，和 MuJoCo、mjlab 一致。`qmul`、`qconj` 是最基本的四元数乘法和共轭，`qmat` 用 MuJoCo 自带的 `mju_quat2Mat` 转成旋转矩阵。

### 一步：延迟 + 4 个物理步 + 判断 + 换帧

```python
for _ in range(DECIMATION):
  self.targets.append(target)
  self.ctrl.q_target[:] = self.targets[max(0, len(self.targets) - 1 - self.lag)]
  self.ctrl.update()
  mujoco.mj_step(self.m, self.d)
fell, metrics = self.check()
self.frame += 1
self.update_relative()
```

- 命令延迟：每个物理步把当前目标存进列表，取 `lag` 步之前的那个；一开始历史不够，就取最早的那个。这就是 mjlab `DelayBuffer` 的规则。
- 先在**当前帧**判断摔倒、算误差，**再**换到下一帧、更新 `body_pos_relative_w` → 和 §15 里 mjlab 一步的顺序一致。

### check：拿 GPU 的状态，喂给 CPU 的代码

```python
duck.set_state(*gpu_state(z, clip, k))
duck.frame = k
duck.last_action = act_gpu[k - 1] if k > 0 else np.zeros(14)
obs = duck.observation()
err = np.abs(obs[i:i + size] - obs_gpu[k, i:i + size]).max()
```

Logic：把 GPU 录下来的第 k 步状态原样写进 CPU 的 MuJoCo，用 CPU 的代码算 observation，和 mjlab 当时给策略的那一份逐项比。**物理还没参与**，所以这里应该完全一样，有差就是 observation 写错了。同样的办法核对误差的算法、ONNX 和 PyTorch 的输出。

PS: 就是这一步查出了 `evaluate.py` 的一个小 bug：第 0 步的 observation 是 `reset()` 时算的，那时鸭子还没被摆到动作的第 1 帧。修法见 §10 的 `env.sim.forward()` 那几行。

### run：CPU 上闭环

```python
for k in range(steps):
  action = sess.run(None, {inp: duck.observation()[None]})[0][0]
  fell, met = duck.step(action)
  if fell:
    fell_at = k
    break
```

- 这次 observation 来自 CPU 自己的仿真，动作由 ONNX 算 → 整条链路都和 GPU 无关。
- 📘 `x[None]`：在最前面加一维，`(85,)` 变成 `(1, 85)`，因为 ONNX 模型要的输入是一个 batch。`[0][0]`：取第一个输出、batch 里的第一个。
- 每段从第 1 帧开始做到最后，规则和 §10 一样，最后打印 CPU 和 GPU（同样条件）的对比。

---

## 15. mjlab 内部：一次 `env.step` 和 MotionCommand

### 一次 `env.step(action)` 的顺序

```
动作 → 目标角度 = 站姿 + 1.0 × action
重复 4 次（decimation，每次 5 ms）：
    BAM：按（带延迟的）目标角度算力矩，写摩擦 → MuJoCo 走一个物理步
回合计数 +1
终止条件（摔了吗）  ← 用当前参考帧
reward
摔了的鸭子重置
指令更新（MotionCommand）：先算误差 metrics，再把参考帧 +1
算 observation       ← 用新的参考帧
```

这个顺序决定了"误差和 observation 各对应哪一帧"，sim2sim 在 CPU 上要一模一样地照做（§14）。

### MotionCommand：参考动作是怎么喂给策略的

- 21 段动作在内存里首尾相接成一长条，`time_steps` 记着每只鸭子现在在第几帧。每一步 `time_steps += 1`。
- 参考的 9 个身体部位的位置，不是存在文件里的，是用参考的身体位姿 + 关节角做**正向运动学**（FK）现算的。
- **`body_pos_relative_w`**：把参考动作"搬"到鸭子现在的位置和朝向上：水平位置和朝向（yaw）跟着鸭子，高度跟着参考。→ 身体部位误差（`error_body_pos`）比的是"姿态像不像"，不管鸭子整体走偏了多少；走偏多少单独看根部误差（`error_anchor_pos`）。
- observation 里的 `command` = 参考这一帧的 14 个关节角 + 14 个关节角速度；`motion_anchor_pos_b` / `ori_b` = 参考的身体在**鸭子自己的坐标系**里在哪、朝哪 → 策略知道"该往哪走、该转多少"。
