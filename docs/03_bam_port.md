# 03 · Moving the BAM servo model to mjlab 1.6

**English** · [简体中文](03_bam_port.zh-CN.md)

This chapter: why it had to move, what changed in the move, and how we proved that the moved version computes the same thing as the original.
Before: [chapter 1](01_rl_basics.md) §6 (what BAM is).

## 1. Problem: BAM won't install in the mjlab 1.6 environment:

The official BAM package (`better-actuator-models`) requires Python < 3.13 and mjlab < 1.4, while the tracking task runs on mjlab 1.6 (version comparison in [chapter 0](00_environment.md) §5).
But this project trains everything with BAM M6 -> so the 1.6 side needs BAM too.

Options:

| Option | Limit |
|---|---|
| downgrade the tracking task to mjlab 1.3 | 1.6's tracking task and trainer changed a lot; downgrading means rewriting |
| use a plain PD servo on 1.6 instead of BAM | different servos from the walking task, and breaks "BAM only" |
| **copy BAM's source over and make it run on 1.6** ✅ | we have to prove it computes the same as the original (§4) |

## 2. Method: copy only what simulation needs:

BAM is pure Python under Apache-2.0: copying and modifying are allowed as long as the license stays and the changes are stated.

Copied to `third_party/bam/`:

| Copied | Not copied |
|---|---|
| the servo model (`model.py`, `actuator.py`), per-servo parameters (`params/`), the mjlab interface (`mjlab.py`), the test benches (`testbench*.py`) | the drivers for real servos and data-recording scripts (need dynamixel_sdk, zmq, ...; not needed in simulation) |

It isn't installed; the folder is put on Python's search path instead:

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
PYTHONPATH=$MICRODUCK_REPO/third_party $PY16 ...
```

Then `import bam` finds our copy. The training and evaluation scripts already set this up.

PS: `PYTHONPATH` is an environment variable that tells Python "besides installed packages, also look for modules in these folders".

## 3. What changed: only 3 things:

First we compared, one by one, every mjlab interface BAM uses in 1.3 vs 1.6 (class names, function arguments, file locations). Most didn't change. What really had to change:

| # | Change | Why |
|---|---|---|
| 1 | `RecomputeLevel.set_const` -> `mujoco_warp.SetConstGroup.ALL` | 1.6 removed that enum; only the test bench uses it |
| 2 | the `compute()` call made on env reset **no longer changes any state** | see below |
| 3 | colorama (colored terminal output) in `message.py` made optional | not installed in the mjlab_research environment |

### 3.1 Why change 2 matters most:

Besides computing torque, BAM's `compute()` has two "side effects" every step:

- it writes this step's friction into MuJoCo (`dof_frictionloss`), for **all** ducks at once;
- it remembers this step's torque, which the next step needs for battery sag.

mjlab 1.6 added a new behavior: right after some ducks are reset, it **immediately** calls `compute()` once to give them an initial torque (`reset_env_ids` not empty).
Limit: the original BAM doesn't know about this call, so it overwrites the friction and sag state of the **other** ducks with a "step that never happened". No error, the simulation just silently differs from 1.3.
-> Fix: on this call, compute the torque only and change no state. The next real physics step recomputes everything anyway, so results match 1.3 exactly.

PS: you can't find this kind of problem by checking that function names match; you have to look at **when** 1.6 calls the function. We found it reading the 1.3 -> 1.6 diff.

## 4. Proving the port is right:

### 4.1 Pendulum comparison:

BAM comes with a "pendulum test bench": one servo swinging a rod. Give it a sequence of target angles and see how it actually moves.
Method: the same inputs through **1.3 + original BAM** and **1.6 + ported BAM**, compared step by step:

```bash
bash scripts/bam_port/run_check.sh
```

6 test trajectories, XL330 M6, 4 s (800 steps) each: sine, step, square wave, different voltages, different rod lengths; the last one cuts power at 2 s and lets the rod fall (this tests friction when the load drives the servo backwards).

| Trajectory | Swing | Max position diff | Max torque diff | Peak torque |
|---|---|---|---|---|
| 0 | 1.65 rad | 5.0e-5 rad | 6.3e-5 Nm | 0.20 Nm |
| 1 | 2.17 rad | 4.9e-6 rad | 6.2e-6 Nm | 0.64 Nm |
| 2 | 1.86 rad | 2.8e-5 rad | 6.5e-5 Nm | 0.64 Nm |
| 3 | 2.45 rad | 1.0e-5 rad | 1.2e-5 Nm | 0.64 Nm |
| 4 | 0.91 rad | 2.0e-6 rad | 1.9e-6 Nm | 0.48 Nm |
| 5 (power cut at 2 s) | 2.09 rad | 7.3e-6 rad | 3.7e-6 Nm | 0.64 Nm |

The largest position difference is 5e-5 rad, i.e. **0.003°**. It comes from float32 precision and small differences between the two MuJoCo solver versions.

PS: in the first test I set the servo gain to 32 (a value for another servo), the rod barely moved, and the error was of course tiny, but it proved nothing. With the XL330 default of 400 the swing reaches 2.5 rad and torque hits the 0.64 Nm limit; only then does the test mean something.
-> When an error looks tiny, first check that the thing being tested actually moves.

### 4.2 Reset test:

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
PYTHONPATH=$MICRODUCK_REPO/third_party $PY16 $MICRODUCK_REPO/scripts/bam_port/check_reset_path.py
```

Of 4 ducks, reset only number 1 and check that the friction and sag state of the other 3 didn't change by a single value. Result: `PASS`.

### 4.3 Whole-duck comparison:

While writing the tracking task (chapter 4) we compared once more on the whole duck: all actions 0 (target angles stay at the standing pose), and see how the joints "sag" and how long until it falls:

| | Joint error at 0.24 s | at 0.48 s | Falls after |
|---|---|---|---|
| 1.3 + original BAM | 0.064–0.073 rad | 0.09–0.12 rad | 1.2–1.9 s |
| 1.6 + ported BAM | 0.071–0.076 rad | 0.10–0.12 rad | 1.2–1.7 s |

Same on both sides.

## 5. Files:

| File | Purpose |
|---|---|
| `third_party/bam/` | the ported BAM; its `README.md` states the source (commit `62bd8ce`) and every change |
| `scripts/bam_port/rollout_pendulum.py` | runs the 6 pendulum trajectories and saves an npz; run once in each environment |
| `scripts/bam_port/compare.py` | compares the two npz files and prints the table above |
| `scripts/bam_port/run_check.sh` | the three steps above in one command |
| `scripts/bam_port/check_reset_path.py` | the reset test (1.6 environment only) |

## Next:

mjlab 1.6 has BAM now -> [chapter 4](04_tracking_task.md) writes the motion-tracking task.
