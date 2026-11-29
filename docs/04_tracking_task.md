# 04 · The motion-tracking task: have the duck copy a reference motion

**English** · [简体中文](04_tracking_task.zh-CN.md)

This chapter writes the task itself: give the duck a reference motion and have it copy it in simulation. PPO is trained and scored on this task in the following chapters.
Before: [chapter 1](01_rl_basics.md) (rewards, episodes), [chapter 3](03_bam_port.md) (why 1.6 has BAM too).

## 1. What a tracking task is

In chapter 2's walking task the command is "walk forward at 0.3 m/s"; how to walk is up to the policy.
In a tracking task the command is a whole **reference motion**: where the body is, which way it faces, and every joint's angle, frame by frame. The policy has to **copy it**.

| | Walking task (chapter 2) | Tracking task (this chapter) |
|---|---|---|
| Command | target speed (3 numbers) | the next few frames of the reference (hundreds of numbers) |
| Reward | keeping the speed, staying upright, lifting the feet, … | **how far each body part is from the reference** (position, orientation, velocity) |
| Falling | body tilts too much | body much lower than the reference, or facing too differently |
| Start of an episode | standing pose | a **random frame** of the reference; the duck is placed in that frame's pose |

The last row is called **reference state initialization**. It lets the policy practise any part of a motion, instead of always starting from the beginning.

Why tracking rather than just walking? Tracking is a general interface: the same policy does different things given different reference motions, with no reward designed per motion.

## 2. From G1 to the duck

mjlab 1.6 ships a tracking task for the G1 humanoid (a re-implementation of BeyondMimic).
We follow it and swap the robot for the duck:

| What changes | G1 | Duck |
|---|---|---|
| Robot model | G1's XML | microduck_rl's `robot_walk.xml` (read from upstream, not copied) |
| Servos | G1's motors | BAM XL330 M6, settings from microduck_rl: gain 200, battery 6.5–8.2 V, 3–6 step delay |
| Root | `torso_link` | `trunk_base` (the duck's body) |
| Bodies compared | pelvis, hips, knees, ankles, torso, shoulders, elbows, wrists: 14 | body, both hips/knees/ankles, neck, head: 9 (the duck has no arms) |

### 2.1 Scaling the numbers

G1 is ~0.8 m tall, the duck ~0.12 m: 6–7 times smaller. Many of G1's numbers are set for a human size and break if copied.
For example "fallen if the body is 0.25 m below the reference": the duck is only 0.12 m tall, so this never triggers.

The rule:

| Kind of number | Scaling | Examples |
|---|---|---|
| Lengths | × ~0.2 | position reward tolerance 0.3 → 0.05 m; fall threshold 0.25 → 0.05 m; start-position noise ±5 → ±1 cm |
| Linear speeds | × ~0.4 | velocity reward tolerance 1.0 → 0.4 m/s; start-velocity noise ±0.5 → ±0.2 m/s |
| Angles, angular speeds | unchanged | orientation reward tolerance 0.4 rad |

PS: why × 0.4 for speeds rather than × 0.2? For two robots of the same shape and different size doing the same motion, speed scales with the **square root** of height (Froude scaling).
√(0.12 / 0.8) ≈ 0.4. Intuitively: a small dog has short legs but steps quickly, so its speed shrinks less than its size.

Each changed number is commented in `src/microduck_bench/tracking.py` with G1's original value.

### 2.2 Domain randomization

| Randomized | Range (from microduck_rl's walking task) |
|---|---|
| Foot friction | 0.7–1.3 |
| Body centre of mass | ±3 mm |
| Joint encoder offset | ±0.015 rad |
| BAM: battery voltage, voltage drop under load, command delay | 6.5–8.2 V, 0–0.2 V/Nm, 3–6 physics steps (part of the servo config, always on) |

## 3. What the policy sees

| | Content |
|---|---|
| Actor input (85 numbers) | the reference's current frame: joint angles and speeds (28) + the reference body position/orientation relative to the duck (3 + 6) + IMU linear and angular velocity (6) + joint angles/speeds (28) + last action (14) |
| Critic input (166 numbers) | everything the actor sees + position and orientation of the 9 body parts relative to the root (training only; chapter 1 §3.2, asymmetric actor-critic) |
| Action | 14 servo target angles (relative to the standing pose, scale 1.0 as in microduck_rl) |
| Pushes | a random push every 1–3 s (training) |

PS: the tracking task trains on mjlab 1.6 rather than microduck_rl's 1.3: 1.6 ships the latest BeyondMimic tracking task and its PPO trainer. The price is moving BAM over (chapter 3).

## 4. Code

| File | Purpose |
|---|---|
| `src/microduck_bench/robot.py` | the duck with BAM servos; mirrors microduck_rl's `MICRODUCK_WALK_ROBOT_CFG` |
| `src/microduck_bench/tracking.py` | the tracking task, and PPO's hyperparameters (same as G1, 512-256-128) |
| `src/microduck_bench/tasks.py` | registers the task with mjlab as `Mjlab-Tracking-Flat-Microduck` |
| `scripts/make_test_motion.py` | makes a test motion: stand and nod slowly (±0.25 rad, 4 s period), 10 s |
| `scripts/check_microduck_env.py` | builds the env and steps it for 3 s without training; finds config mistakes in seconds |
| `scripts/train_ppo_tracking.sh` | PPO training entry point: `smoke` / `full`, with `--resume` (chapter 6) |

PS: why does the task code live in this repo's `src/` instead of a modified upstream? Upstream code is untouched; every change is in our own files, so it is clear who wrote what.
`train_ppo_tracking.py` only imports our task (registering it with mjlab) and then calls mjlab's own train script.

## 5. The motion file `motion.npz`

The format mjlab's tracking task reads:

| Field | Shape | Meaning |
|---|---|---|
| `root_pos_w` | (frames, 3) | body position in the world |
| `root_quat_w` | (frames, 4) | body orientation (quaternion, w x y z) |
| `root_lin_vel_w` / `root_ang_vel_w` | (frames, 3) | body linear / angular velocity |
| `joint_pos` / `joint_vel` | (frames, 14) | the 14 joint angles / speeds |
| `joint_names` | (14,) | joint names, in the robot model's order |
| `fps` | scalar | frames per second (we use 50) |

For now there is only a **test motion** (standing and nodding), just to check the pipeline runs. The real motion library is in [chapter 5](05_motion_library.md).

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
$PY16 $MICRODUCK_REPO/scripts/make_test_motion.py ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

The standing height is computed: pose the duck, then lower it until the soles just touch the ground (0.1189 m).

## 6. Check first, then train

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
export PYTHONPATH=$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party
$PY16 $MICRODUCK_REPO/scripts/check_microduck_env.py Mjlab-Tracking-Flat-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

It prints the size of each observation group, steps 3 s with all-zero actions, and reports the body height and how often each termination fired.

PS: **with all-zero actions the duck falls, and that is expected.** Zero actions keep the targets at the standing pose, but the XL330 at gain 200 is soft: a fixed target can't hold the body up, the joints sag slowly and it falls after 1–2 s.
The original (microduck_rl, mjlab 1.3) does the same (chapter 3 §4.3). Standing needs the policy to balance actively, which is what training is for.

PS: after falling the body height goes negative (below the floor), because `robot_walk.xml` gives only the soles collision shapes.
microduck_rl's walking task is the same; a fall ends the episode at once, so training isn't affected.

Then a smoke run (64 ducks × 5 iterations, ~2 minutes) checks the chain "build env → simulate → reward → PPO update → save checkpoint":

```bash
bash scripts/train_ppo_tracking.sh smoke
```

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `CollisionCfg.__init__() missing 2 required positional arguments: 'contype' and 'conaffinity'` | both defaulted to 1 in mjlab 1.3 and are required in 1.6 | write `contype=1, conaffinity=1` (same behaviour) |
| With zero actions, 25 "falls" in 3 s across 8 envs | not a bug: soft servos, balance must come from the policy (§6) | nothing |
| No log output for a long time on the first run | GPU code is compiling, ~4 minutes | wait |

## Next

- Record the real motion library (walking clips at different speeds and turns): [chapter 5](05_motion_library.md).
- Train PPO on this task: [chapter 6](06_training.md).
