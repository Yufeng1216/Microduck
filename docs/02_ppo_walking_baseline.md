# 02 · PPO walking baseline: teach the duck to walk first

**English** · [简体中文](02_ppo_walking_baseline.zh-CN.md)

This chapter trains a walking policy with PPO. By the end you know why walking comes first, how to run training, how to resume it, and how to read the final numbers.
Before: [chapter 0](00_environment.md) (environment installed) and [chapter 1](01_rl_basics.md) (what PPO is).

## 1. Why walking first

The benchmark itself compares **motion tracking**: give the duck a reference motion and see which method follows it more closely (chapter 5).
Tracking needs reference motions, and there is no motion-capture data for the duck. So:

1. Train a walking policy with PPO (**this chapter**).
2. Let it walk at different speeds in simulation and record every frame of its pose: those are the reference motions (a later chapter).

This policy is not part of the final comparison; it is **the tool that makes the data**.
PS: it is also a check. If the official walking task does not train, something is wrong with the setup and nothing later will work.

## 2. The task

microduck_rl's official `Mjlab-Velocity-Flat-MicroDuck`: walk on flat ground at the commanded speed.

| Item | What it is |
|---|---|
| Command | forward, sideways and turning speed, resampled every few seconds; plus head and body pose commands |
| Reward | follow the commanded speed (+), stay upright (+), lift the feet (+), jerky actions (−), foot slip (−), a dozen terms in all |
| Servos | BAM XL330 M6, with randomized battery voltage, delay and friction |
| Network | actor and critic are both MLP 512-256-128 |
| Scale | 4096 ducks in parallel, 2000 iterations |

All of this is the official setup, unchanged. Chapter 1 §2 and §5 explain each part.

## 3. Running it

```bash
cd /mnt/d/桌面/Microduck
bash scripts/train_ppo.sh smoke       # smoke test first: 64 ducks x 5 iterations, ~2 min, checks that everything runs
bash scripts/train_ppo.sh velocity    # the real run: 4096 x 2000 iterations
```

`train_ppo.sh` only goes into the microduck_rl folder, starts `uv run train`, and keeps a copy of the terminal output in `~/projects/microduck_ws/logs/`.

Outputs:

```
~/projects/microduck_ws/microduck_rl/logs/rsl_rl/velocity/<date-time>_ppo_velocity_baseline/
├── model_0.pt, model_250.pt, ..., model_1999.pt   a checkpoint every 250 iterations
├── *.onnx                                          deployment model, exported automatically
├── events.out.tfevents.*                           TensorBoard curves
└── params/                                         the full config of this run
```

## 4. Resuming

Training takes close to 2 hours. To stop, press `Ctrl+C`; to continue later:

```bash
bash scripts/train_ppo.sh velocity --resume
```

It finds the newest run and its highest-numbered checkpoint and trains on from there to 2000.

PS: **you can only resume from the last checkpoint**, and one is saved every 250 iterations. Stopping at 361 throws away 251–361. If you have to stop, do it just after a multiple of 250.

PS: on resume, rsl_rl's `--agent.max-iterations` means "train this many **more**", not "train up to this many".
The first time I resumed from 250, the log said `250/2250`: 250 too many. `train_ppo.sh` now passes only what is left (2000 − 250 = 1750).

PS: every resume makes a new run folder, so one training curve is spread over several folders. Open them together in TensorBoard.

## 5. Results

On an RTX 3070 Laptop (8 GB):

| Item | Value |
|---|---|
| Per iteration | 3.2–3.7 s (collection ~3.3 s, learning ~0.3 s) |
| Peak GPU memory | 6.7 GB (including ~1.7 GB used by the Windows desktop) |
| Total time | ~2 h (iterations 250 → 2000 took 1 h 46 min) |

The last iterations of the log:

| Log entry | Value | How to read it |
|---|---|---|
| `Mean episode length` | 954–960 | close to the episode limit: it **hardly falls** |
| `Mean reward` | 119–120 | only comparable with other runs of the same task |
| `Mean action std` | 0.18 | starts at 1.0; smaller means the policy is more certain and explores less |
| `Metrics/twist/error_vel_xy` | 0.42 | tracking error of the straight-line speed |
| `Metrics/twist/error_vel_yaw` | 1.07–1.13 | tracking error of the turning speed; looks high |

PS: **it later turned out this policy has not learned to follow commands** (while recording motions, chapter 6): it walks at 0.3 m/s forward (0.195 m/s actual), but at smaller speeds, backwards and sideways it mostly stands still.
The cause is training for only 2000 iterations; the official config defaults to 50,000. A high `Mean episode length` only means it doesn't fall, not that it follows commands; the speed errors show that.

## 6. Training curves

In a second WSL terminal:

```bash
cd ~/projects/microduck_ws/microduck_rl
uv run tensorboard --logdir logs/rsl_rl
```

Open <http://localhost:6006> in a Windows browser. Chapter 1 §8 explains each curve.

## 7. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| The log says `250/2250` after resuming | rsl_rl's iteration count on resume means "this many more" | `train_ppo.sh` passes only the remaining count |
| Right after resuming, `Mean reward` is 3.9 and `Mean episode length` 36 | both average the episodes that ended recently, and the first ones to end after a restart are necessarily short | nothing to do; back to normal after a few dozen iterations |
| 100+ iterations lost after stopping | a checkpoint is saved only every 250 iterations | stop just after a multiple of 250 |

## Next

We have a walking policy. The next step would be recording reference motions with it, but first there is a problem: SuperMimic only runs on the newer mjlab 1.6, and BAM only supports the older one.
[Chapter 3](03_supermimic_and_memory.md) first explains what SuperMimic is and how it fits on an 8 GB GPU.
