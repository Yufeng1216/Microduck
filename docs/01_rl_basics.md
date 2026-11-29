# 01 · RL basics: MDPs, PPO and the BAM servo model

**English** · [简体中文](01_rl_basics.zh-CN.md)

For people who have done imitation learning but never studied RL properly. After this chapter, every entry in the training log and every parameter in the config should make sense. All later chapters build on this one.

## 1. How is it different from imitation learning:

ACT and Diffusion Policy in the Lerobot project are **behavior cloning**: someone records demonstrations, every frame has a "correct action" as the label, and we do supervised learning.
Limit: walking can't be done this way. Nobody can teleoperate a duck to walk; even if they could, nobody could say what the "correct" angle of each of the 14 servos is right now.
-> So RL uses a different supervision signal: **it never says what to do, only how well it did**.

| | Behavior cloning (Lerobot) | RL (this project) |
|---|---|---|
| Supervision | the correct action $a^*$ at every frame | a score $r$ (reward) at every step |
| Where the data comes from | a fixed dataset recorded by a person | the policy **itself**, trying things in simulation while it trains |
| Loss | $\|a - a^*\|$ | make the "sum of future rewards" as large as possible |
| Compounding errors | the main problem (training never shows the states after its own mistakes) | none by design: training sees exactly the states after its own mistakes |
| Cost | recording data | **designing the reward**, and lots of trial and error (hundreds of millions of steps) -> it has to happen in simulation |

## 2. The setting: Markov Decision Process (MDP):

RL writes the problem as a loop:

```
     observation o_t                action a_t
  ┌──────────────────▶ policy π ─────────────────┐
  │                   (MLP)                      ▼
environment (the simulated duck + floor + BAM servos) ◀─┘
  │
  └──▶ reward r_t (how good this step was), fell or not (episode ends)
```

Example: in Microduck's walking task, each piece is:

| Symbol | Name | In Microduck's walking task |
|---|---|---|
| $o_t$ | observation | **61-D**: 48-D proprioception (joint angles, joint velocities, last action, IMU, ...) + 13-D command (target velocity 3, head pose 4, body pose 6) |
| $a_t$ | action | **14-D**: target angles of the 14 servos (5 per leg, 4 for neck and head) |
| control rate | | 50 Hz: one decision every 0.02 s |
| $r_t$ | reward | a weighted sum of a dozen terms: follow the target velocity (+), stay upright (+), jittery actions (−), foot slip (−), ... |
| episode | | from standing until it falls or times out, then reset |

Goal: find a policy $\pi_\theta(a \mid o)$ that maximizes the expected **discounted return** per episode:

$$J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{T} \gamma^t r_t\Big],\qquad \gamma = 0.99$$

- $\gamma$ (discount factor) discounts rewards far in the future. $\gamma=0.99$ means rewards within about $1/(1-\gamma)=100$ steps (2 s) count. Whether a step was good depends on whether the duck falls in the next second or two, so 2 s is about right.

PS: "Markov" means the next moment depends only on the current state and action, not on older history. Reality doesn't fully satisfy this (the servos have delay, for example), so the observation includes the last action to bring back a bit of history.

### 2.1 What the policy looks like:

The policy here is just a plain **MLP**:

```
61-D observation → normalize → Linear 512 → ELU → Linear 256 → ELU → Linear 128 → ELU → Linear 14 → action mean μ
```

During training the policy is **stochastic**: actions are sampled from a Gaussian $a \sim \mathcal{N}(\mu_\theta(o), \sigma^2)$, with $\sigma$ a learned number (starting at 1.0).
Why: randomness is how it **explores**. Trying different things in the same state is the only way to find out which is better. When deployed it just uses the mean $\mu$, no noise.

PS: "normalize" means subtracting each observation dimension's mean and dividing by its standard deviation (`obs_normalization=True`); the mean and std are updated from the data during training. Same idea as `stats.json` normalization in Lerobot, and it is packed into the ONNX export.

## 3. Value function and advantage: how to tell an action is "good":

Rewards come step by step, but the consequences of an action show up later: a bad step may cause a fall 0.5 s afterwards. -> So the "future" has to be counted too.

- **Value function** $V(s)$: the discounted return we **expect** to get from state $s$ if we keep following the current policy. It is a "judge" answering "how good is this situation". It is also an MLP, called the **critic**, same 512-256-128 shape as the policy; the policy MLP is the **actor**.
- **Advantage** $A_t$: how much better the action actually taken was than "average".

$$A_t \approx \underbrace{r_t + \gamma V(s_{t+1})}_{\text{what actually happened after } a_t} - \underbrace{V(s_t)}_{\text{what we expected}}$$

$A_t > 0$: better than expected, do it more; $A_t < 0$: worse than expected, do it less.

### 3.1 GAE: a steadier advantage estimate:

Limit: the formula above looks only one step ahead: low noise but biased (it depends entirely on how good $V$ is). Looking more steps ahead: less bias but more noise.
-> So **GAE** (Generalized Advantage Estimation) takes a $\lambda$-weighted average over all horizons:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),\qquad A_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l},\qquad \lambda = 0.95$$

$\lambda=0$ looks one step ahead; $\lambda=1$ adds up the whole actual return. 0.95 is the default in almost every robot PPO.

### 3.2 Asymmetric actor-critic:

The critic is only used in training and thrown away at deployment -> so it is allowed to "cheat" and see information the real robot doesn't have.
Example: Microduck's critic also sees the **true linear velocity of the body** (`base_lin_vel`). No sensor on the real robot measures it directly, but the simulator knows it.
The more the critic sees, the more accurate $V$, the more accurate the advantage, the faster the actor learns. The actor only sees observations the real robot also has, so it can still be deployed.

## 4. Policy gradient: how the actor is updated:

Core idea: **make actions with advantage > 0 more likely, and those < 0 less likely**.

$$\nabla_\theta J \approx \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid o_t)\cdot A_t\big]$$

PS: this is very close to behavior cloning. Behavior cloning maximizes $\log \pi(a^* \mid o)$, every demonstrated action with weight 1; policy gradient maximizes $\log \pi(a_t \mid o_t)$ with each action **weighted** by its advantage $A_t$: positive for good actions, negative for bad ones.

Limit: if one update step is too big, the policy suddenly changes, the next batch is full of states it has never seen, and training easily collapses. -> PPO in the next section fixes exactly this.

## 5. PPO (on-policy, actor-critic): change only a little each time:

PPO (Proximal Policy Optimization, [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) has one core idea: **the new policy must not move far from the old policy that collected the data**.

With the probability ratio $\rho_t = \dfrac{\pi_\theta(a_t \mid o_t)}{\pi_{\text{old}}(a_t \mid o_t)}$ (how many times more likely the new policy is to take this action), PPO maximizes:

$$L^{\text{CLIP}} = \mathbb{E}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\big)\Big],\qquad \epsilon = 0.2$$

Logic: how to read the `min` and `clip`:

- $A_t > 0$ (good action): we want $\rho_t$ larger, but beyond 1.2 there is **no more gain**, the gradient is 0 and it stops pushing.
- $A_t < 0$ (bad action): we want $\rho_t$ smaller, but below 0.8 it also stops pushing.
- => each action's probability changes by at most about ±20% per round, so the policy changes slowly and steadily.

The total loss has two more terms:

$$\mathcal{L} = -L^{\text{CLIP}} + c_v\, \big(V_\phi(s_t) - \hat R_t\big)^2 - c_e\, \mathcal{H}[\pi_\theta]$$

| Term | Purpose | Config |
|---|---|---|
| value loss | trains the critic: fit $V$ to the actual return $\hat R_t = A_t + V(s_t)$ | `value_loss_coef=1.0`, `use_clipped_value_loss=True` (the critic's change per round is limited too) |
| entropy bonus $\mathcal{H}$ | keeps some randomness so the policy doesn't settle on one gait too early and stop exploring | `entropy_coef=0.01` |

### 5.1 What one iteration does:

Each `Learning iteration N/2000` in the log is one pass of this loop:

1. Collect (`Collection time`, 3.3 s): 4096 ducks take 24 steps each on the GPU at once, **98,304** $(o, a, r)$ samples.
2. Compute advantages: the critic scores every state, GAE gives 98,304 values of $A_t$.
3. Learn (`Learning time`, ~0.3 s): split the batch into 4 (24,576 samples each), go over it 5 times, **20 gradient updates** in all.
4. Throw the batch away (PPO is **on-policy**: it only uses data from the current policy) and go back to step 1.

| Parameter | Value | Meaning |
|---|---|---|
| `num_envs` | 4096 | ducks simulated at once |
| `num_steps_per_env` | 24 | steps per duck per round (0.48 s) |
| `num_learning_epochs` | 5 | passes over the same batch |
| `num_mini_batches` | 4 | pieces per pass |
| `clip_param` | 0.2 | the $\epsilon$ above |
| `gamma` / `lam` | 0.99 / 0.95 | discount factor / GAE $\lambda$ |
| `learning_rate` | 1e-3, `schedule="adaptive"` | adaptive: if the KL divergence between old and new policy after a round is above `desired_kl=0.01`, lower it; if well below, raise it |
| `max_grad_norm` | 1.0 | gradient clipping |

PS: why thousands at once? PPO needs a lot of data to estimate the advantage well. GPU simulation makes "collect 100k steps" take 3 s, which is the key reason robot RL can learn a gait in a few hours these days.

## 6. BAM: why the servos get their own model:

In the loop above, the "environment" includes the duck's body, the floor, and the **servos**. The policy only outputs a "target angle"; how far the joint actually moves depends on how the servo executes it.

### 6.1 Ideal PD vs a real servo:

The simplest servo model in simulation is **PD control**: torque = $k_p \times$ (target − current angle) − $k_d \times$ angular velocity, any torque you ask for.
Limit: Microduck uses tiny **Dynamixel XL330** servos, and reality is quite different:

| Real effect | In ideal PD? | Consequence |
|---|---|---|
| **voltage control**: the firmware computes a PWM duty cycle, torque is limited by battery voltage | ❌ | weaker when the battery is low |
| **back-EMF**: the faster it spins, the less torque the motor can give | ❌ | can't keep up with fast leg swings |
| **friction**: static friction, larger Stribeck friction at low speed, load-dependent friction | one constant only | joints "stick" on small corrections |
| **delay**: a few milliseconds from command to execution | ❌ | sluggish control |

The duck weighs 800 g and its servos are small, so these effects are large in proportion. The official repo puts it this way: at this scale, **how accurately the actuator is modeled is most of the sim2real gap**.
-> A policy trained on ideal PD walks nicely in simulation, but shakes and falls on the real robot.

### 6.2 What BAM does:

**BAM** (Better Actuator Models, [Duclusaud et al., ICRA 2025](https://github.com/Rhoban/bam)) is a servo-model library from the Rhoban team. Method: measure real servos and fit a more realistic model:

1). Firmware control law: duty cycle $= \mathrm{clip}(\text{error\_gain} \cdot k_p \cdot \Delta q,\ -1,\ 1)$, $\Delta q$ being the angle error.
2). DC motor equations: current $i = (V_{\text{in}} \cdot \text{duty} - k_t\,\omega)/R$ ($k_t\omega$ is the back-EMF), torque $\tau = k_t\, i$.
3). A friction model in 6 levels, from simple to complete:

| Level | Friction included |
|---|---|
| M1 | Coulomb (constant) |
| M2 | + Stribeck (more friction near standstill) |
| M3 | Coulomb + load-dependent (more load, more friction) |
| M4 | Stribeck + load-dependent |
| M5 | + direction-dependent (motor driving the load vs load driving the motor) |
| **M6** | + a quadratic term. **This project uses this level** (`load_model("xl330", "m6")`) |

In training, microduck_rl also applies **domain randomization** to BAM: each duck gets a random battery voltage in 6.5–8.2 V, and different voltage sag under load, command delay and friction.
-> The policy has to walk under all of these, which makes it more likely to also walk on the real robot.

### 6.3 BAM and PPO are two different things:

| | BAM | PPO |
|---|---|---|
| Which part | **environment** (part of the simulator) | **agent** (how to learn) |
| Question it answers | given a servo command, how does the joint actually move? | given rewards, how to change the policy's parameters? |
| Swap it out and... | the simulation stops looking like the real robot, sim2real gets worse | learning speed and final quality change |
| In this project | both walking and tracking simulate with BAM M6 | every policy is trained with PPO |

In one sentence: PPO is "how to learn"; "the world it learns in" (duck + BAM servos) is made as close to the real robot as possible.

## 7. Reading the training log:

`train_ppo.sh` prints a block every iteration. The ones to watch:

| Log entry | Meaning | Healthy |
|---|---|---|
| `Mean reward` | average total reward per episode | rises steadily, flattens late |
| `Mean episode length` | average steps survived per episode | rises: fewer falls |
| `Episode_Reward/track_linear_velocity` | score for following the target velocity | rises; the most important term for walking |
| `Episode_Termination/fell_over` | episodes this round that ended in a fall | falls |
| `Metrics/twist/error_vel_xy` | error between actual and target velocity (m/s) | falls |
| `Curriculum/...` | curriculum learning progress: the task gets harder as training goes | grows |
| `Mean action std` | the policy's Gaussian $\sigma$ | slowly shrinks: the policy gets more certain |

PS: in the first few hundred iterations the reward may dip before rising, or hover below zero. That's normal: the policy flails at first and the penalty terms dominate. Worry only if it hasn't moved at all after thousands of iterations, or `Mean action std` suddenly blows up.

To see the curves (in a second WSL terminal):

```bash
cd ~/projects/microduck_ws/microduck_rl
uv run tensorboard --logdir logs/rsl_rl
```

Then open <http://localhost:6006> in a Windows browser.
