# 05 · Motion library: recording a walking policy as reference motions

**English** · [简体中文](05_motion_library.zh-CN.md)

The tracking task (chapter 4) needs reference motions. This chapter lets a walking policy walk at different speeds in simulation, records every frame as a `motion.npz`, and collects them into a motion library.
Before: [chapter 2](02_ppo_walking_baseline.md) (the walking policy), [chapter 4](04_tracking_task.md) (the `motion.npz` format).

## 1. Idea:

```
walking policy + fixed velocity command ──▶ walk 12 s in microduck_rl's simulation ──▶ record body position/orientation/velocity and the 14 joint angles/velocities every frame
                                                                     │
                                                                     ▼
                                                 one clip = one .npz; 21 clips = the library
```

Recording happens in microduck_rl's environment (mjlab 1.3 + original BAM), the one the walking policy was trained in.
What gets recorded is only "how the body and joints move", which doesn't depend on the simulator -> so the 1.6 tracking task can use it directly.

## 2. Which walking policy:

The plan was our own policy from chapter 2, but it hadn't learned to follow commands yet (chapter 2 §5) and stood still for most of them.
-> So we use the walking policy Pollen published:

| Item | Content |
|---|---|
| File | `alpha_walking.onnx`, 794 kB |
| Source | Hugging Face [`pollen-robotics/microduck-policies`](https://huggingface.co/pollen-robotics/microduck-policies), Apache-2.0 |
| Input / output | 61-D observation -> 14 servo target angles, 50 Hz; observation normalization is baked in |
| Location | `~/projects/microduck_ws/policies/official/` (not in git) |

```bash
mkdir -p ~/projects/microduck_ws/policies/official && cd $_
curl -L -o alpha_walking.onnx https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/alpha_walking.onnx
```

PS: the reference motions are just the "exam questions"; what matters is how well our tracking policy follows them. So letting the official policy write the questions is fine, and its gait is even closer to the real robot's.

PS: the ONNX file stores metadata: observation order, joint order, standing pose. The recording script **checks each one** against the environment when loading, and stops with an error if anything doesn't match:

```
[onnx] alpha_walking.onnx: observation order, joint order and default pose match the env
```

## 3. Which motions:

| Clip | Command (forward m/s, sideways m/s, turn rad/s) |
|---|---|
| `stand` | 0, 0, 0 |
| `fwd_slow` / `fwd` | 0.2 / 0.4 forward |
| `back_slow` / `back` | −0.2 / −0.4 backward |
| `left` / `right` | ±0.3 sideways |
| `turn_left` / `turn_right` | ±1.0 turning in place |
| `fwd_turn_left` / `fwd_turn_right` | 0.3 forward + ±0.5 turning |

2 ducks per command (different domain randomization: foot friction, center of mass, battery voltage, ...), 12 s per clip. Each starts at the origin, facing +x, standing.

PS: pushes are turned off while recording. The walking task's play mode pushes every 0.5–1 s; left on, the pushes would end up in the reference motions.

## 4. Two pitfalls:

### 4.1 Standing still on small commands: it needs a "kick-start":

The first recording: forward 0.15, backward, sideways, turning in place, and **both policies** (ours and the official one) stood still, legs barely moving (joint change < 0.02 rad).
Two different policies behaving the same -> the problem is not the policy itself. Steps to find it:

1). Check the command really reaches the policy input: print observation dims 48–51, always the set value ✅
2). Turn observation noise on: still still -> it's not "too quiet, stuck at the standing pose"
3). Raise the command to the top of the training range: it walks
4). Walk with the big command for 1 s, then switch to the small one: **it keeps walking**

Conclusion: the policy needs a large enough command to **start from standing**; once moving, a small command keeps it going.
-> So the first second of each clip uses a command "in the same direction, scaled up to the top of the training range", then switches to the clip's own command. Every reference motion is therefore "stand -> start -> steady walking", which covers the start-up as well.

PS: the actual speed is about half the command (0.4 m/s commanded, 0.18–0.21 m/s actual). It is not a big deal: the reference just has to be "natural walking"; the command is only a label.

### 4.2 Turning in place sometimes doesn't start:

Even with the kick-start, one duck occasionally doesn't move when turning in place (same command, the other duck turns; it depends on the conditions drawn by domain randomization). A clip like that is just another "stand" and useless.
-> So the script drops **clips with a non-standing command whose legs barely move (joint change < 0.05 rad)**. Walking clips change their joints by 0.24–0.45 rad, standing by 0.006–0.03 rad, easy to tell apart.

## 5. Running it:

```bash
bash scripts/record_motions.sh ~/projects/microduck_ws/policies/official/alpha_walking.onnx
```

Without an argument it uses our own PPO run's last checkpoint. Output goes to `~/projects/microduck_ws/data/motions/`, one `walk_<name>_<index>.npz` per clip.

Results (slightly different each run, since domain randomization is random):

| Clip | Command | Mean actual speed (after 2 s) |
|---|---|---|
| stand ×2 | 0, 0, 0 | 0 |
| fwd_slow ×2 | 0.2 | 0.10 m/s |
| fwd ×2 | 0.4 | 0.05 / 0.18 m/s |
| back_slow ×2 | −0.2 | −0.08 / −0.09 m/s |
| back ×2 | −0.4 | −0.20 / −0.21 m/s |
| left / right ×4 | ±0.3 | ±0.05–0.06 m/s |
| turn_left ×2 | +1.0 | +0.35 / +0.43 rad/s |
| turn_right ×1 | −1.0 | −0.58 rad/s (the other clip's legs didn't move, dropped) |
| fwd_turn ×4 | 0.3, ±0.5 | 0.14–0.15 m/s, ±0.18–0.24 rad/s |

**21 clips × 12 s ≈ 4.2 minutes** in all; none of them fell.

## 6. Check: does it load in the 1.6 tracking task:

```bash
source /mnt/d/桌面/Microduck/scripts/env.sh
export PYTHONPATH=$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party
$PY16 $MICRODUCK_REPO/scripts/check_microduck_env.py Mjlab-Tracking-Flat-Microduck "$HOME/projects/microduck_ws/data/motions/*.npz"
```

`motion_file` accepts a wildcard `*.npz`: mjlab joins all clips into one library and, in training, picks a random clip and a random start frame. All 21 clips load fine.

## Next:

We have the motion library -> [chapter 6](06_training.md): train PPO on it for real.
