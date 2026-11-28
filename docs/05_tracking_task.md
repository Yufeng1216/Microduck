# 05 · The motion-tracking task: the exam both methods take

**English** · [简体中文](05_tracking_task.zh-CN.md)

This chapter writes the "exam" itself: give the duck a reference motion and have it copy it in simulation. PPO and SuperMimic both train and are scored on this task.
Before: [chapter 1](01_rl_basics.md) (rewards, episodes), [chapter 4](04_bam_port.md) (why 1.6 has BAM too).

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

Why does the benchmark compare tracking? SuperMimic is a motion-tracking method; comparing on the task it was built for is fair.

## 2. From G1 to the duck

mjlab 1.6 ships a tracking task for the G1 humanoid (a re-implementation of BeyondMimic), and SuperMimic is built on it.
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

The first three are also passed to SuperMimic's world model as context (it knows how slippery this duck's feet are).

## 3. One task, two versions

Both methods train on **the same task definition**; they differ only in what the policy sees, following each method's official setup:

| | PPO: `Mjlab-Tracking-Flat-Microduck` | SuperMimic: `SuperMimic-GenCoord-Microduck` |
|---|---|---|
| Policy input | 85 numbers: reference motion + body pose relative to the reference + IMU + joints + last action | **48 numbers**: gravity direction, angular velocity, joint angles/speeds, last action (all measurable on the real robot); the reference is a separate `goal` (next 10 frames, 370 numbers) |
| What the world model predicts | — | `full_state`, 41 numbers: body position (3), orientation (4), joint angles (14), body velocities (6), joint speeds (14) |
| Action | 14 servo target angles | same |
| Pushes | yes (a random push every 1–3 s) | no (removed upstream as well) |
| Joint-limit penalty | −10 | −2 (SuperMimic's value) |

PS: PPO tracking **also trains on mjlab 1.6**, not on microduck_rl's 1.3. That way both methods share the simulator version, the task definition and BAM, and only "how it learns" differs. mjlab 1.6 includes a PPO tracking trainer.

## 4. Code

| File | Purpose |
|---|---|
| `src/microduck_bench/robot.py` | the duck with BAM servos; mirrors microduck_rl's `MICRODUCK_WALK_ROBOT_CFG` |
| `src/microduck_bench/tracking.py` | the tracking task, and PPO's hyperparameters (same as G1, 512-256-128) |
| `src/microduck_bench/supermimic_task.py` | registers both versions of the task |
| `scripts/make_test_motion.py` | makes a test motion: stand and nod slowly (±0.25 rad, 4 s period), 10 s |
| `scripts/check_microduck_env.py` | builds the env and steps it for 3 s without training; finds config mistakes in seconds |
| `scripts/train_supermimic.sh` | SuperMimic training entry point (chapter 3's local settings included) |

PS: why does the task code live in this repo's `src/` instead of a modified upstream? Upstream code is untouched; every change is in our own files, so it is clear who wrote what.
`train_supermimic.py` only imports our task (registering it with mjlab) and then calls SuperMimic's own train script.

## 5. The motion file `motion.npz`

mjlab's tracking task and SuperMimic read the same format:

| Field | Shape | Meaning |
|---|---|---|
| `root_pos_w` | (frames, 3) | body position in the world |
| `root_quat_w` | (frames, 4) | body orientation (quaternion, w x y z) |
| `root_lin_vel_w` / `root_ang_vel_w` | (frames, 3) | body linear / angular velocity |
| `joint_pos` / `joint_vel` | (frames, 14) | the 14 joint angles / speeds |
| `joint_names` | (14,) | joint names, in the robot model's order |
| `fps` | scalar | frames per second (we use 50) |

For now there is only a **test motion** (standing and nodding), just to check the pipeline runs. The real motion library is recorded with chapter 2's walking policy, which is the next step.

```bash
cd ~/projects/microduck_ws/supermimic
PYTHONPATH=/mnt/d/桌面/Microduck/src:/mnt/d/桌面/Microduck/third_party \
  uv run python /mnt/d/桌面/Microduck/scripts/make_test_motion.py ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

The standing height is computed: pose the duck, then lower it until the soles just touch the ground (0.1189 m).

## 6. Check first, then train

```bash
cd ~/projects/microduck_ws/supermimic
export PYTHONPATH=/mnt/d/桌面/Microduck/src:/mnt/d/桌面/Microduck/third_party
uv run python /mnt/d/桌面/Microduck/scripts/check_microduck_env.py Mjlab-Tracking-Flat-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
uv run python /mnt/d/桌面/Microduck/scripts/check_microduck_env.py SuperMimic-GenCoord-Microduck ~/projects/microduck_ws/data/microduck_stand_nod.npz
```

It prints the size of each observation group, steps 3 s with all-zero actions, and reports the body height and how often each termination fired.

PS: **with all-zero actions the duck falls, and that is expected.** Zero actions keep the targets at the standing pose, but the XL330 at gain 200 is soft: a fixed target can't hold the body up, the joints sag slowly and it falls after 1–2 s.
The original (microduck_rl, mjlab 1.3) does the same (chapter 4 §4.3). Standing needs the policy to balance actively, which is what training is for.

PS: after falling the body height goes negative (below the floor), because `robot_walk.xml` gives only the soles collision shapes.
microduck_rl's walking task is the same; a fall ends the episode at once, so training isn't affected.

Then a short SuperMimic run to check the whole pipeline:

```bash
bash scripts/train_supermimic.sh ~/projects/microduck_ws/data/microduck_stand_nod.npz --runner.max-iterations 2000
```

PS: SuperMimic's `max-iterations` counts **simulation steps**, and the log prints every 10 steps, so 2000 steps print 200 times (`Learning iteration N/200`).

The first smoke run (2048 ducks, the stand-and-nod test motion, RTX 3070 Laptop):

| Item | 1st print | 200th print |
|---|---|---|
| Simulation steps so far | 23k | 4.08 M |
| World-model prediction error `Loss/state` | 2.12 | **0.055** |
| Time per 10 steps | 384 s (the first one compiles) | 3.8 s (collect 0.5 + world model 1.4 + policy 1.9) |
| Total time | | 18 min 39 s |

What it shows: **the whole pipeline runs**, and the world model is learning (error down ~40x).
What it doesn't show yet: whether the policy is any good. 4 M steps is only the start even for SuperMimic, episodes still often end with "body too low", and the test motion is just standing and nodding. Real results come from training on the actual motion library.

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `CollisionCfg.__init__() missing 2 required positional arguments: 'contype' and 'conaffinity'` | both defaulted to 1 in mjlab 1.3 and are required in 1.6 | write `contype=1, conaffinity=1` (same behaviour) |
| `AttributeError: 'float' object has no attribute 'to'` when SuperMimic starts | SuperMimic expects the action scale as a per-joint tensor (as G1 sets it); the duck copied microduck_rl's plain `1.0` | write `{".*": 1.0}`: 1.0 for every joint, same meaning |
| With zero actions, 25 "falls" in 3 s across 8 envs | not a bug: soft servos, balance must come from the policy (§6) | nothing |
| No log output for a long time on the first run | GPU code is compiling, ~4 minutes | wait |

## Next

- Record the real motion library with chapter 2's walking policy (walking clips at different speeds and turns).
- Train both methods on this task.
