# 06 · Training: PPO motion tracking

**English** · [简体中文](06_training.zh-CN.md)

PPO on chapter 4's tracking task with chapter 5's motion library, using the official configuration. This chapter covers running it, interruptions, and what to watch.
Before: [chapter 1](01_rl_basics.md) (PPO), [chapter 4](04_tracking_task.md), [chapter 5](05_motion_library.md).

## 1. Configuration

The official PPO settings of mjlab's G1 tracking task (BeyondMimic), with the robot swapped for the duck:

| Item | Value |
|---|---|
| Task | `Mjlab-Tracking-Flat-Microduck` (mjlab 1.6 + the ported BAM) |
| Motion library | `data/motions/*.npz`, 21 clips |
| Parallel ducks | 4096 |
| Networks | actor and critic: MLP 512-256-128 |
| Length | **30,000 iterations** (the official count), 4096 × 24 ≈ 98k steps each, ~2.9 B sim steps in total |
| Speed | 1.6–1.7 s / iteration on an RTX 3070 Laptop, ~13 h for 30,000 |
| Checkpoints | `model_N.pt` every 500 iterations; the last is `model_29999.pt` |

PS: the tracking task (1.64 s / iteration) is more than twice as fast as chapter 2's walking task (3.6 s): it has no terrain-height sensor, so simulation is much lighter.

## 2. Running it

```bash
bash scripts/train_ppo_tracking.sh smoke            # smoke test first: 64 ducks x 5 iterations, ~2 min
bash scripts/train_ppo_tracking.sh full             # the real run: 30,000 iterations
bash scripts/train_ppo_tracking.sh full --resume    # after an interruption: continue the newest run to 30,000
```

Runs go to `~/projects/microduck_ws/runs/rsl_rl/microduck_tracking/<time>_ppo_tracking/`, terminal output to `~/projects/microduck_ws/logs/train_ppo_tracking_*.log`.

PS: `--resume` works out the remaining count (on resume rsl_rl's `max-iterations` means "this many more", chapter 2 §4). Each resume makes a new folder, so the training logs are split across several (§4's plotting script stitches them).

### 2.1 Runs of many hours: detach from the terminal that started them

A run started from a terminal or session ends when that terminal or session does.
That happened here: at iteration 11,720 the background task that had started training was stopped, and training stopped with it (no error in the log). Little was lost; it resumed from `model_11500.pt`.

From then on training was started from Windows as an independent process, tied to no terminal:

```powershell
Start-Process -WindowStyle Hidden -FilePath "wsl.exe" -ArgumentList "-d Learning -- bash /mnt/d/桌面/Microduck/scripts/train_ppo_tracking.sh full --resume"
```

Also: keep the laptop plugged in and set Windows sleep to "never". A sleeping computer stops training too.

## 3. What to watch

| Log entry | Meaning | Unit |
|---|---|---|
| `Metrics/motion/error_body_pos` | position error of the 9 tracked body parts (relative to the root) | m |
| `Metrics/motion/error_anchor_pos` | position error of the body (root) | m |
| `Metrics/motion/error_joint_pos` | error of the 14 joint angles | rad |
| `Episode_Termination/anchor_pos` | episodes ended by "body too low" | count |
| `Mean episode length` | mean steps per episode (50 steps = 1 s) | steps |

Errors: lower is better; surviving longer means fewer falls.

PS: training metrics include random perturbations (pushes, random start states, observation noise) and only show trends. The real score is [chapter 7](07_evaluation.md)'s evaluation.

## 4. Results

The whole run:

![training curves](../assets/training_curves.png)

How to read it:

- The x-axis is the iteration: 30,000 in all, about 13 hours.
- The light line is the raw value of each iteration and is very noisy; the dark line is the average over 200 iterations. Read trends from the dark line.
- The first logged iteration of each training piece is left out: it logs an error of about 2 m, while from the next iteration on it is around 60 mm: a logging glitch, not a duck that was really 2 m off.

Numbers at a few points:

| Time | Iteration | Episode length | Body error | Joint error |
|---|---|---|---|---|
| start | 1–5 | ~0.5 s | ~60 mm | ~1.1 rad |
| 15 min | 577 | 3.8 s | 8.5 mm | 0.37 rad |
| ~3 h | 7,172 | 4.9 s | 6.4 mm | 0.30 rad |
| ~13 h | **29,999** | **5.1 s** | 9.7 mm | **0.28 rad** |

What it shows:

- **The first 15 minutes matter most**: at first the duck falls almost immediately; 15 minutes later it already follows the motions. The next dozen hours are slow polishing, mostly of the joint error.
- **The body error stops falling** late in training and wobbles between 6 and 10 mm: with pushes and random starts the training number is noisy anyway.
- **Episodes last only about 5 s, but not because of falls**: in training each episode starts at a random frame of a clip and ends at the clip's last frame. Over the last 500 iterations, 85% of finished episodes reached the end of their clip, 14% hit the time limit, and under 1% were falls.
- Reward and episode length each dip once at 6.5k and 11.5k: those are the two resumes (§2.1). On a resume every duck starts over at once, so the first episodes to finish are short; it recovers within a few iterations.

```bash
bash scripts/plot_training.sh     # read the three folders' training logs, stitch by iteration, plot -> assets/training_curves.png
```

## 5. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Training stopped at iteration 11,720 with no error | it ran under the background task that started it; stopping the task ended it | resumed from `model_11500.pt`; long runs are started with `Start-Process` as independent processes |
| A command passed into WSL failed with an argument error | PowerShell dropped the quotes around `*.npz` and bash expanded it into 21 arguments | put complex commands in a `.sh` file |

## Next

[Chapter 7](07_evaluation.md): score the policy clip by clip with fixed rules.
