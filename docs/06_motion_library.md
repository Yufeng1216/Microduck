# 06 · Motion library: recording a walking policy as reference motions

**English** · [简体中文](06_motion_library.zh-CN.md)

The tracking task (chapter 5) needs reference motions. This chapter has a walking policy walk at different speeds in simulation and records every frame as `motion.npz`, building a motion library.
Before: [chapter 2](02_ppo_walking_baseline.md) (walking policy), [chapter 5](05_tracking_task.md) (the `motion.npz` format).

## 1. The idea

```
walking policy + fixed speed command ──▶ walk 12 s in microduck_rl's simulator ──▶ every frame: body position/orientation/velocity, 14 joint angles/speeds
                                                              │
                                                              ▼
                                          one clip = one .npz; 21 clips = the library
```

Recording happens in microduck_rl's environment (mjlab 1.3 + the original BAM), where the walking policies were trained.
What gets recorded is only "how the body and joints move", independent of the simulator version, so the 1.6 tracking task can use it as is.

## 2. Which walking policy

The plan was our own PPO policy from chapter 2, but recording showed it **stands still for most commands**: after 2000 iterations (the official default is 50,000) it has learned not to fall, not to follow commands.

So we use the walking policy Pollen publishes:

| Item | Value |
|---|---|
| File | `alpha_walking.onnx`, 794 kB |
| Source | Hugging Face [`pollen-robotics/microduck-policies`](https://huggingface.co/pollen-robotics/microduck-policies), Apache-2.0 |
| Input / output | 61 observations → 14 servo targets, 50 Hz; the observation normalizer is baked in |
| Location | `~/projects/microduck_ws/policies/official/` (not in git) |

```bash
mkdir -p ~/projects/microduck_ws/policies/official && cd $_
curl -L -o alpha_walking.onnx https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/alpha_walking.onnx
```

PS: the reference motions are only the "exam questions" and take no part in the comparison, so writing them with the official policy doesn't affect fairness. If anything, they look more like the real robot's gait.

The ONNX file carries metadata: observation order, joint order, standing pose. The recording script **checks each against the environment** when it loads the file and stops on any mismatch:

```
[onnx] alpha_walking.onnx: observation order, joint order and default pose match the env
```

## 3. What gets recorded

| Clip | Command (forward m/s, sideways m/s, turn rad/s) |
|---|---|
| `stand` | 0, 0, 0 |
| `fwd_slow` / `fwd` | 0.2 / 0.4 forward |
| `back_slow` / `back` | −0.2 / −0.4 backward |
| `left` / `right` | ±0.3 sideways |
| `turn_left` / `turn_right` | ±1.0 turning in place |
| `fwd_turn_left` / `fwd_turn_right` | 0.3 forward + ±0.5 turning |

Two ducks per command (different domain randomization: foot friction, centre of mass, battery voltage, …), 12 s per clip.
Pushes are off during recording (a push would end up in the reference motion); each clip starts at the origin, facing +x, standing.

## 4. Two pitfalls

### 4.1 Small commands don't start a walk: give it a kick

In the first recording, at 0.15 forward, backward, sideways and turning in place, **both policies** (ours and the official one) stood still, legs barely moving (joint range < 0.02 rad).
Two different policies doing the same thing means the policies weren't the problem. The steps:

1. Check that the command reaches the policy's input: observation entries 48–51 hold the set values throughout ✅
2. Turn observation noise on: still standing → not "too quiet, stuck in the standing pose"
3. Raise the command to the top of the training range: it walks
4. Walk 1 s with a large command, then switch to the small one: **it keeps walking**

Conclusion: **starting from standing** needs a large enough command; once walking, small commands keep it going.
So each clip spends its first second on the same direction scaled out to the training range limit, then switches to its own command.
Every reference motion therefore goes "stand → start → steady walking", which also covers starting to walk.

PS: actual speed is about half the command (0.4 m/s commanded, 0.18–0.21 m/s measured). That's fine: the reference needs natural walking, and the command is only a label.

### 4.2 Turning in place sometimes never starts

Even with the kick, a duck turning in place sometimes stays still (same command, the other duck turns). That clip is just one more "standing" clip.
So the script drops **walking clips whose legs barely move (joint range < 0.05 rad)**. Walking clips have a joint range of 0.24–0.45 rad and standing ones 0.006–0.03 rad, so the line is easy to draw.

## 5. Running it

```bash
bash scripts/record_motions.sh ~/projects/microduck_ws/policies/official/alpha_walking.onnx
```

Without an argument it uses the last checkpoint of our own PPO run. Output goes to `~/projects/microduck_ws/data/motions/`, one `walk_<name>_<n>.npz` per clip.

Results (each run differs a little, because domain randomization is random):

| Clips | Command | Mean speed from 2 s on |
|---|---|---|
| stand ×2 | 0, 0, 0 | 0 |
| fwd_slow ×2 | 0.2 | 0.10 m/s |
| fwd ×2 | 0.4 | 0.05 / 0.18 m/s |
| back_slow ×2 | −0.2 | −0.08 / −0.09 m/s |
| back ×2 | −0.4 | −0.20 / −0.21 m/s |
| left / right ×4 | ±0.3 | ±0.05–0.06 m/s |
| turn_left ×2 | +1.0 | +0.35 / +0.43 rad/s |
| turn_right ×1 | −1.0 | −0.58 rad/s (the other clip's legs didn't move; dropped) |
| fwd_turn ×4 | 0.3, ±0.5 | 0.14–0.15 m/s, ±0.18–0.24 rad/s |

In total **21 clips × 12 s ≈ 4.2 minutes**. None fell.

## 6. Check: does the 1.6 tracking task load it?

```bash
cd ~/projects/microduck_ws/supermimic
export PYTHONPATH=/mnt/d/桌面/Microduck/src:/mnt/d/桌面/Microduck/third_party
uv run python /mnt/d/桌面/Microduck/scripts/check_microduck_env.py SuperMimic-GenCoord-Microduck "$HOME/projects/microduck_ws/data/motions/*.npz"
```

`motion_file` may be a wildcard `*.npz`: mjlab joins all clips into one library and, during training, picks clips and start frames at random.
Both the PPO and the SuperMimic task load all 21 clips.

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Our own policy stands still for most commands | only 2000 iterations: it hasn't learned to follow commands | use the official `alpha_walking.onnx` |
| The official policy also stands still for small commands | starting from standing needs a large command | kick-start for 1 s with the same direction at the range limit |
| Turning in place sometimes never starts | depends on the domain randomization; some ducks don't move for the same command | drop walking clips whose legs barely move |
| Recorded motions would include pushes | the walking task's play mode pushes every 0.5–1 s | pushes off while recording |

## Next

The library is ready. Chapter 7 (not written yet): both methods train on it.
