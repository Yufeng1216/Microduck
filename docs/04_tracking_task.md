# 04 · The motion-tracking task: make the duck copy a reference motion

**English** · [简体中文](04_tracking_task.zh-CN.md)

This chapter writes the task itself: give the duck a reference motion and make it copy it in simulation. Later chapters train and score PPO on this task.
Before: [chapter 1](01_rl_basics.md) (reward, episode), [chapter 3](03_bam_port.md) (why 1.6 has BAM too).

## 1. What is the tracking task:

In chapter 2's walking task the command is "walk forward at 0.3 m/s"; how to walk is up to the policy.
In the tracking task the command is a whole **reference motion**: where the body is, which way it faces and every joint angle, frame by frame. The policy just has to **copy it**.

| | Walking task (chapter 2) | Tracking task (this chapter) |
|---|---|---|
| Command | target velocity (3 numbers) | the next few frames of the reference (hundreds of numbers) |
| Reward | following the velocity? upright? feet lifted? ... | **how far each body part is from the reference** (position, orientation, velocity) |
| Fall | body tilted too much | body too far below the reference, or orientation too far off |
| Episode start | from the standing pose | from a **random frame** of the reference, with the duck set to that frame's pose |

The last row is called **Reference State Initialization**. Why: the policy can practise from anywhere in a motion instead of always from the beginning.

Why tracking and not just walking: tracking is a general interface. One policy can do different things just by swapping the reference motion, without designing a reward for each motion.

## 2. From the G1 task to the duck:

mjlab 1.6 ships a tracking task for the humanoid G1 (a re-implementation of BeyondMimic). We follow it and swap the robot for the duck. What has to change:

| What | G1 | Duck |
|---|---|---|
| robot model | G1's XML | microduck_rl's `robot_walk.xml` (read from upstream, not copied) |
| actuators | G1's motors | BAM XL330 M6 with microduck_rl's settings: gain 200, battery 6.5–8.2 V, delay 3–6 steps |
| root body | `torso_link` | `trunk_base` (the duck's body) |
| body parts compared | pelvis, hips, knees, ankles, torso, shoulders, elbows, wrists: 14 | body, hip/knee/ankle on each side, neck, head: 9 (the duck has no arms) |

### 2.1 Scaling the numbers:

G1 is about 0.8 m tall, the duck about 0.12 m: 6–7 times smaller. Many of G1's numbers are set for a human-sized robot, and copying them breaks things.
Example: "a fall is the body 0.25 m below the reference": the duck is only 0.12 m tall, so it never triggers.

Rules:

| Kind of number | Scaling | Examples |
|---|---|---|
| length | × ~0.2 | position-reward tolerance 0.3 m -> 0.05 m; fall threshold 0.25 m -> 0.05 m; random start position ±5 cm -> ±1 cm |
| linear speed | × ~0.4 | velocity-reward tolerance 1.0 -> 0.4 m/s; random start velocity ±0.5 -> ±0.2 m/s |
| angles, angular velocities | unchanged | orientation-reward tolerance 0.4 rad |

PS: why speeds × 0.4 and not × 0.2? For two robots of the same shape but different size doing the same motion, speed scales with the **square root** of height (Froude scaling): √(0.12 / 0.8) ≈ 0.4. Intuition: a small dog has short legs but steps fast, so its speed doesn't shrink as much.

Every changed number is commented in `src/microduck_bench/tracking.py` with the G1 value it replaces.

### 2.2 Domain randomization:

In training each duck draws these conditions at the start, so the policy learns to handle a range (chapter 7 §4 tests the edge of that range and beyond):

| What is randomized | Range (copied from microduck_rl's walking task) |
|---|---|
| foot friction | 0.7–1.3 |
| body center of mass | ±3 mm |
| joint encoder bias | ±0.015 rad |
| BAM: battery voltage, load sag, command delay | 6.5–8.2 V, 0–0.2 V/Nm, 3–6 physics steps (inside the actuator config, applied automatically) |

## 3. What the policy sees:

| | Content |
|---|---|
| actor input (85-D) | the reference's current frame: joint angles and velocities (28) + reference body position/orientation relative to the duck (3 + 6) + IMU linear and angular velocity (6) + joint angles/velocities (28) + last action (14) |
| critic input (166-D) | all of the actor's + position and orientation of the 9 body parts relative to the root (training only: chapter 1 §3.2's asymmetric actor-critic) |
| action | target angles of the 14 servos (relative to the standing pose, scale 1.0, same as microduck_rl) |
| pushes | a random push every 1–3 s during training |

## 4. Code:

| File | Purpose |
|---|---|
| `src/microduck_bench/robot.py` | the duck + BAM servo config, counterpart of microduck_rl's `MICRODUCK_WALK_ROBOT_CFG` |
| `src/microduck_bench/tracking.py` | the tracking task itself, plus the PPO hyperparameters (same as G1, 512-256-128) |
| `src/microduck_bench/tasks.py` | registers the task with mjlab as `Mjlab-Tracking-Flat-Microduck` |
| `scripts/make_test_motion.py` | makes a test motion: standing, slowly nodding (±0.25 rad, 4 s per cycle), 10 s |
| `scripts/check_microduck_env.py` | no training; builds the env and steps it for 3 s, catches config mistakes in seconds |

PS: why is the task code in this repo's `src/` instead of a patched upstream? We didn't touch a single upstream line; every change is in our own files, so who wrote what is obvious. `train_ppo_tracking.py` just `import`s our task (registering it with mjlab) and then calls mjlab's own training script.

## 5. The motion file `motion.npz`:

The format mjlab's tracking task reads:

| Field | Shape | Meaning |
|---|---|---|
| `root_pos_w` | (frames, 3) | body position in world coordinates |
| `root_quat_w` | (frames, 4) | body orientation (quaternion, w x y z) |
| `root_lin_vel_w` / `root_ang_vel_w` | (frames, 3) | body linear / angular velocity |
| `joint_pos` / `joint_vel` | (frames, 14) | the 14 joint angles / velocities |
| `joint_names` | (14,) | joint names, in the same order as the robot model |
| `fps` | scalar | frames per second (we use 50) |

This chapter only uses a **test motion** (standing and nodding) to check the pipeline. The real motion library is in [chapter 5](05_motion_library.md).

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
$PY16 $MICRODUCK_REPO/scripts/make_test_motion.py ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

PS: the standing body height is computed: set the duck to the standing pose, then lower it until the soles just touch the floor (0.1189 m).

## 6. Check first, then train:

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
export PYTHONPATH=$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party
$PY16 $MICRODUCK_REPO/scripts/check_microduck_env.py Mjlab-Tracking-Flat-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

It prints the size of each observation group, steps with all-zero actions for 3 s, and reports the body height and how often each termination fired.

PS: **with all-zero actions the duck falls, and that's expected** (25 "falls" across 8 envs in 3 s). All zeros = the target stays at the standing pose, but the XL330 at gain 200 is fairly "soft": a fixed target can't hold the body up, the joints slowly sag and it falls after 1–2 s. The original (microduck_rl, mjlab 1.3) does the same (chapter 3 §4.3).
-> So standing still needs the policy to actively correct; that is exactly what training is for.

PS: after falling the body height goes negative (below the floor), because `robot_walk.xml` only has collision geometry on the soles. microduck_rl's walking task is the same; the episode ends right at the fall, so training isn't affected.

Once the check passes, run a smoke training to check the whole chain (chapter 6 §2).

## 7. Pitfalls:

| Symptom | Cause | Fix |
|---|---|---|
| `CollisionCfg.__init__() missing 2 required positional arguments: 'contype' and 'conaffinity'` | both defaulted to 1 in 1.3 and are required in 1.6 | write `contype=1, conaffinity=1` explicitly (same behavior) |
| no log output for a long time on the first training | compiling GPU code, ~4 minutes | just wait |

## Next:

- Record the real motion library (walking clips at different speeds and turns): [chapter 5](05_motion_library.md).
- Train PPO on this task for real: [chapter 6](06_training.md).
