# 03 · How SuperMimic learns, and how it fits on an 8 GB GPU

**English** · [简体中文](03_supermimic_and_memory.zh-CN.md)

Chapter 1 §7 previewed SuperMimic. This chapter explains each step of its training loop, why it needs more GPU memory than PPO, and the local settings that were measured to fit.
Before: [chapter 1](01_rl_basics.md) (value function, GAE, critic).

## 1. The difference in one table

| | PPO | SuperMimic |
|---|---|---|
| Where the gradient comes from | try many times and **estimate** which way is better, from advantages | the world model is differentiable, so the direction is **computed** |
| What the gradient passes through | the policy network only | policy → world model → policy → world model … for 32 steps |
| How often data is used | a batch is learned 5 times, then thrown away (on-policy) | stored in a replay buffer and sampled again and again (off-policy) |
| Simulation steps needed | many | far fewer (the paper's claim) |

## 2. The training loop: three things in turn

```
        ┌──────────── ① one step in the simulator (all ducks at once) ────────────┐
        │                  (MuJoCo Warp + BAM, does not need gradients)            │
        ▼                                                                          │
  replay buffer: each duck's last 1000 steps of (state, action, next state)        │
        │                                                                          │
        ├──▶ ② train the world model: sample 8-step clips, learn "state + action → next state"
        │                                                                          │
        └──▶ ③ train the policy: sample start states, "imagine" 32 steps in the world model
                      (all 32 steps are neural networks, so gradients flow all the way back)
```

### ① Collect

All ducks take one step in the simulator with the current policy; the result goes into the **replay buffer**, which keeps each duck's last 1000 steps (`buffer_size`).
Unlike PPO, old data is not thrown away at once; it is sampled again later.

### ② Train the world model

The **world model** is an MLP (3 layers, 2048 wide). Input: the current state and action. Output: the next state.
The state is the simulator's `full_state`: body position, orientation, velocities, and every joint's angle and speed (41 numbers for the duck).

Training is plain supervised learning: sample 10 batches of 2048 real 8-step clips from the buffer, let the world model predict them step by step, and compare with what really happened.
Predicting 8 steps in a row (not just 1) keeps its errors from snowballing.

PS: what the world model learns is "how this duck with BAM servos moves in simulation", so it has to learn the servo effects (voltage, friction, delay) too.
This is one of the questions of the project: can a world model learn a small robot whose servos matter this much?

### ③ Train the policy (BPTT)

1. Sample 4096 real states from the buffer as start points (`policy.batch_size`).
2. From each, the policy picks an action → the world model predicts the next state → the policy picks again → … for **32 imagined steps** (`policy.horizon`).
3. Each step is rewarded by how close it is to the reference motion; the rewards are summed, and a critic estimates everything after step 32 (the same kind of critic as in chapter 1).
4. That total return is **differentiated directly**; the gradient flows back through all 32 steps into the policy weights (**BPTT**, backpropagation through time).
5. The critic is trained on these imagined trajectories with GAE (chapter 1 §3.1).

PS: the gradient passes **through the world model, not the simulator**. So the simulator (BAM included) needs no gradients and is used as it is.

### How often each happens

It does not train after every step. `replay_ratio=16` sets the balance: on average the world model uses each collected sample 16 times.
One training round uses 10 × 2048 × 8 ≈ 160k samples; with 2048 ducks collecting 2048 per step, that is **one round every 5 steps** (one world-model and one policy update).

## 3. Why it needs more memory than PPO

| What takes GPU memory | PPO | SuperMimic |
|---|---|---|
| Simulating 4096 ducks | ~5 GB | same |
| Replay buffer | none | 1000 steps per duck, **on the GPU** |
| Networks | 512-256-128, small | world model 3×2048, policy 2048-1024-512-256 |
| Intermediate results kept for backprop | one step | **4096 start points × 32 steps**, each through a 2048-wide world model and policy, all kept until the backward pass |

The last row is the largest, and it **does not depend on the number of ducks**, only on the policy batch (number of start points).

## 4. Measurements

At the time SuperMimic had no duck task, so the test used G1 with a synthetic motion. G1 has 29 joints and the duck 14, so the duck can only need less.
Each run did 200 steps, with `nvidia-smi` sampling every 0.5 s. The idle GPU used 0.5 GB.

| Ducks | Policy batch | Peak memory | Per 10 steps | Result |
|---|---|---|---|---|
| 512 | 4096 (default) | 8.0 GB (full) | — | **stalled**: memory full as soon as learning starts, no new log lines for minutes |
| 512 | 1024 | 5.0 GB | 0.36 s | ✅ |
| 2048 | 1024 | 6.2 GB | 2.4 s | ✅ |
| 4096 | 1024 | 7.8 GB | 4.3 s | ✅ but at the limit |
| 2048 | 1024 × 4 batches | 6.8 GB (idle 0.66 GB) | 3.2 s | ✅ **chosen** |

Observations:

- **Running out of memory does not raise an error.** Under WSL2 / Windows the driver quietly borrows system RAM as GPU memory; training becomes hundreds of times slower but never says `out of memory`.
  Always watch `nvidia-smi` and whether the log is moving.
- Even 512 ducks don't fit with the default batch, which confirms the bottleneck is the BPTT of section 3.
- **The first training update waits ~4 minutes** (compilation). It is not stuck.
- With 4096 ducks it does ~9,500 steps/s against PPO's ~27,000: **each simulation step costs ~3x more**. To win, SuperMimic has to need far fewer steps in total.

## 5. The local settings

```bash
--num-envs 2048                   # default 4096
--runner.policy.batch-size 1024   # default 4096
--runner.policy.num-batches 4     # default 1
```

`num-batches 4`: each training round runs 4 updates of 1024 start points, one after another.
That is 4 × 1024 = 4096 start points in total, as by default, while memory only has to hold 1024 at a time. The cost is a longer policy step.

The three flags are already in `scripts/train_supermimic.sh`.

PS: this is **not exactly** the default "one big update on 4096 start points" (4 small steps vs 1 big one), and the results will say so.
Running the exact default needs a bigger GPU (A100 80 GB, ~$2.5/hour).

## 6. What to keep in mind when comparing with PPO

| Difference | How it is handled |
|---|---|
| Network size: SuperMimic's default policy is 2048-1024-512-256, PPO's 512-256-128 | each keeps its default (we compare the two methods' official setups); stated with the results |
| Policy batch: 1024 × 4 locally, 1 × 4096 by default | stated with the results |
| Ducks: SuperMimic 2048, PPO 4096 | mostly affects speed; the replay buffer also holds half as much |

## Reproducing the memory test

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 500 > ~/mem.csv &
bash scripts/train_supermimic.sh <motion file> --runner.max-iterations 200
kill %1; sort -n ~/mem.csv | tail -1    # peak, in MiB
```

## Next

SuperMimic runs on mjlab 1.6, but the BAM servo model only supports 1.3. [Chapter 4](04_bam_port.md) covers moving BAM over and proving it was done right.
