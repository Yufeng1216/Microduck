# 03 · Moving the BAM servo model to mjlab 1.6

**English** · [简体中文](03_bam_port.zh-CN.md)

This chapter covers why BAM had to move, what was changed, and how we know the moved version computes the same thing as the original.
Before: [chapter 1](01_rl_basics.md) §6 (what BAM is).

## 1. The problem: the two libraries want different versions

| | Requires |
|---|---|
| The official BAM package (`better-actuator-models`) | Python **< 3.13**, mjlab **< 1.4**, mujoco < 3.8 |
| mjlab_research, used by the tracking task | mjlab **1.6**, mujoco 4.0 |

They can't live in one environment (that's why [chapter 0](00_environment.md) has two).
But all training must use BAM M6 servos, so the 1.6 side needs BAM too.

Options:

| Option | Problem |
|---|---|
| Downgrade the tracking task to mjlab 1.3 | the 1.6 tracking task and trainer changed a lot; it would be a rewrite |
| Use plain PD servos on 1.6 | different servos from the walking task, and against the BAM-only requirement |
| **Copy BAM's source and make it run on 1.6** ✅ | must prove it then computes the same as the original |

## 2. Approach: copy only what simulation needs

BAM is pure Python under Apache-2.0, which allows copying and changing it as long as the license is kept and the changes are stated.

Copied into `third_party/bam/`:

| Copied | Left out |
|---|---|
| the servo model (`model.py`, `actuator.py`), the per-servo parameters (`params/`), the mjlab interface (`mjlab.py`), the testbench (`testbench*.py`) | drivers for real servos and recording scripts (they need dynamixel_sdk, zmq, …; simulation doesn't) |

It is not installed; the folder is added to Python's search path instead:

```bash
PYTHONPATH=/mnt/d/桌面/Microduck/third_party uv run python ...
```

Then `import bam` finds our copy. `scripts/train_ppo_tracking.sh` sets this already.

PS: `PYTHONPATH` is an environment variable telling Python "besides installed packages, also look for modules in these folders".

## 3. What changed: 3 places

First, every mjlab interface BAM uses was compared between 1.3 and 1.6 (class names, function arguments, file locations). Almost all were the same. What had to change:

| # | Change | Why |
|---|---|---|
| 1 | `RecomputeLevel.set_const` → `mujoco_warp.SetConstGroup.ALL` | the enum is gone in 1.6; only the testbench uses it |
| 2 | the `compute()` call made at an environment reset **no longer changes any state** | see below |
| 3 | colorama (colored terminal output) in `message.py` made optional | not installed in the mjlab_research env |

### Why change 2 matters most

Besides returning torques, BAM's `compute()` has two side effects every step:

- it writes this step's friction into MuJoCo (`dof_frictionloss`), for **all** ducks at once;
- it remembers this step's torque, used next step for the battery voltage drop.

mjlab 1.6 adds a new call: right after some ducks are reset, it calls `compute()` once to give them a starting torque (`reset_env_ids` is set).
The original BAM doesn't know about this call, and would overwrite the **other** ducks' friction and voltage-drop state with a step that never happened.

That raises no error; the simulation just quietly drifts away from 1.3. The fix: that call computes torques and changes nothing.
The next real physics step recomputes everything anyway, so the result is exactly what 1.3 does.

PS: you can't find this kind of problem by checking that function names still match. You have to see **when** 1.6 calls the function. It turned up while reading the 1.3 → 1.6 diff.

## 4. How we know it's right

### 4.1 Pendulum comparison

BAM ships a "pendulum testbench": one servo driving one arm. Give it a sequence of target angles and see how it actually moves.
The same inputs were run with **1.3 + original BAM** and **1.6 + the port**, and compared step by step:

```bash
bash scripts/bam_port/run_check.sh
```

6 test trajectories, XL330 M6, 4 s (800 steps) each: sine, step, square wave, different voltages and arm lengths; the last one cuts the torque at 2 s and lets the arm fall (this tests the friction when the load drives the servo backwards).

| Trajectory | Swing | Max position diff | Max torque diff | Peak torque |
|---|---|---|---|---|
| 0 | 1.65 rad | 5.0e-5 rad | 6.3e-5 Nm | 0.20 Nm |
| 1 | 2.17 rad | 4.9e-6 rad | 6.2e-6 Nm | 0.64 Nm |
| 2 | 1.86 rad | 2.8e-5 rad | 6.5e-5 Nm | 0.64 Nm |
| 3 | 2.45 rad | 1.0e-5 rad | 1.2e-5 Nm | 0.64 Nm |
| 4 | 0.91 rad | 2.0e-6 rad | 1.9e-6 Nm | 0.48 Nm |
| 5 (torque off at 2 s) | 2.09 rad | 7.3e-6 rad | 3.7e-6 Nm | 0.64 Nm |

The largest position difference is 5e-5 rad, i.e. **0.003°**, from float32 precision and small differences between the two MuJoCo solver versions.

PS: in the first test I set the servo gain to 32 (another servo's value). The arm barely moved, so the error was tiny, which proved nothing.
With the XL330 default of 400 the arm swings up to 2.5 rad and torque hits its 0.64 Nm limit, and only then does the test mean something.
**When an error is tiny, first check that the thing under test actually moves.**

### 4.2 Reset test

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
PYTHONPATH=$MICRODUCK_REPO/third_party $PY16 $MICRODUCK_REPO/scripts/bam_port/check_reset_path.py
```

Of 4 ducks, only number 1 is reset; it checks that not one value of the other 3 ducks' friction and voltage-drop state changed. Result: `PASS`.

### 4.3 On the whole duck

While writing chapter 4's tracking task, the two were compared again on the full duck: all-zero actions (targets fixed at the standing pose), watching how the joints sag and when it falls:

| | Joint error at 0.24 s | at 0.48 s | Falls at |
|---|---|---|---|
| 1.3 + original BAM | 0.064–0.073 rad | 0.09–0.12 rad | 1.2–1.9 s |
| 1.6 + port | 0.071–0.076 rad | 0.10–0.12 rad | 1.2–1.7 s |

The same.

## 5. Files

| File | Purpose |
|---|---|
| `third_party/bam/` | the ported BAM; its `README.md` gives the source (commit `62bd8ce`) and every change |
| `scripts/bam_port/rollout_pendulum.py` | runs the 6 pendulum trajectories and saves an npz; run once in each environment |
| `scripts/bam_port/compare.py` | compares the two npz files and prints the table above |
| `scripts/bam_port/run_check.sh` | runs all three in one command |
| `scripts/bam_port/check_reset_path.py` | the reset test (1.6 environment only) |

## Next

mjlab 1.6 now has BAM. [Chapter 4](04_tracking_task.md) writes the motion-tracking task.
