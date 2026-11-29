# 02 · PPO walking baseline: teach the duck to walk first

**English** · [简体中文](02_ppo_walking_baseline.zh-CN.md)

This chapter trains a walking policy with PPO: why walking comes first, how to run it, how to resume after a stop, and how to read the numbers.
Before: [chapter 0](00_environment.md) (environment installed) and [chapter 1](01_rl_basics.md) (what PPO is).

## 1. Why walking first:

The main task of this project is **motion tracking**: give the duck a reference motion and make it follow as closely as it can (chapter 4).
Limit: tracking needs reference motions, and we have no motion-capture data of the duck.
-> So:

1). First train a walking policy with PPO (this chapter).
2). Let it walk at different speeds in simulation and record every frame: those are the reference motions (chapter 5).

So this policy is not the main result; it is a **tool for making data**.

PS: it is also a check on the way. If even the official walking task can't be trained, something is wrong with the environment and nothing after it is worth doing.

## 2. Which task:

microduck_rl's official `Mjlab-Velocity-Flat-MicroDuck`: walk on flat ground at a commanded velocity.

| Item | Content |
|---|---|
| Command | forward, sideways and turning velocity, resampled every few seconds; plus head and body pose commands |
| Reward | follow the commanded velocity (+), stay upright (+), lift the feet (+), jittery actions (−), foot slip (−), a dozen terms in all |
| Servos | BAM XL330 M6, with random battery voltage, delay and friction |
| Network | actor and critic are both MLP 512-256-128 |
| Scale | 4096 ducks at once, 2000 iterations |

All official settings, none changed. What each one means: chapter 1 §2 and §5.

## 3. Running it:

```bash
cd /mnt/d/桌面/Microduck
bash scripts/train_ppo.sh smoke       # smoke test first: 64 ducks × 5 iterations, ~2 minutes, checks it runs
bash scripts/train_ppo.sh velocity    # the real run: 4096 ducks × 2000 iterations
```

`train_ppo.sh` is simple: it goes into microduck_rl, starts training with `uv run train`, and copies the terminal output to `~/projects/microduck_ws/logs/`.

The results end up in:

```
~/projects/microduck_ws/microduck_rl/logs/rsl_rl/velocity/<date-time>_ppo_velocity_baseline/
├── model_0.pt, model_250.pt, ..., model_1999.pt   a checkpoint every 250 iterations
├── *.onnx                                          the exported deployment model
├── events.out.tfevents.*                           TensorBoard curves (how to view: chapter 1 §7)
└── params/                                         the full config of this run
```

## 4. Resuming after a stop:

Training takes almost 2 hours. If the laptop has to go off, stop with `Ctrl+C`; next time:

```bash
bash scripts/train_ppo.sh velocity --resume
```

It finds the newest run and its highest-numbered checkpoint and continues from there up to 2000.

PS: it can only continue from the latest checkpoint. Checkpoints are saved every 250 iterations, so stopping at 361 throws away 251–361 -> if you stop, stop just after a multiple of 250.

PS: on resume, rsl_rl's `--agent.max-iterations` means "train **this many more**", not "train up to this many". The first time I resumed from 250 the log showed `250/2250`, 250 too many. Now `train_ppo.sh` computes the remaining count (2000 − 250 = 1750) and passes that.

PS: every resume creates a new folder, so one training curve is spread over several folders. Just view them together in TensorBoard.

## 5. Results:

On an RTX 3070 Laptop (8 GB):

| Item | Value |
|---|---|
| Per iteration | 3.2–3.7 s (collection ~3.3 s, learning ~0.3 s) |
| Peak GPU memory | 6.7 GB (incl. ~1.7 GB used by the Windows desktop) |
| Total time | ~2 hours (250 -> 2000 took 1 h 46 min) |

The last few iterations:

| Log entry | Value | How to read it |
|---|---|---|
| `Mean episode length` | 954–960 | close to the episode limit -> **almost never falls** |
| `Mean reward` | 119–120 | only comparable with our other runs; the absolute value means nothing |
| `Mean action std` | 0.18 | starts at 1.0; shrinking means the policy is more "certain", little exploration noise left |
| `Metrics/twist/error_vel_xy` | 0.42 | tracking error of linear velocity |
| `Metrics/twist/error_vel_yaw` | 1.07–1.13 | tracking error of turning velocity, looks large |

Limit: **we found out later that this policy hadn't learned to follow commands** (while recording motions in chapter 5): it walks at 0.3 m/s forward (actually 0.195 m/s), but at lower speeds, backwards or sideways it mostly stands still.
Why: only 2000 iterations; the official config defaults to 50,000. A high `Mean episode length` only says "doesn't fall", not "walks as commanded"; look at the velocity errors for that.
-> So chapter 5 ended up recording with Pollen's official walking policy instead.

## 6. Pitfalls:

| Symptom | Cause | Fix |
|---|---|---|
| on resume the log shows `250/2250` | rsl_rl's resume iteration count means "this many more" (§4) | `train_ppo.sh` passes only the remaining count |
| right after resuming, `Mean reward` is only 3.9 and `Mean episode length` only 36 | both are averages over "recently finished episodes"; on a resume every duck starts over at once, so the first episodes to finish are short | nothing to do; it recovers within a few dozen iterations |

## Next:

We have a walking policy. The tracking task is built on the newer mjlab 1.6, but BAM only supports 1.3 -> [chapter 3](03_bam_port.md) moves BAM over first.
