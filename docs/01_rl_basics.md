# 01 · RL basics: MDPs, PPO and the BAM servo model

**English** · [简体中文](01_rl_basics.zh-CN.md)

For readers who have done imitation learning but never studied reinforcement learning properly. After this chapter every line of the training log and every parameter in the config should make sense.
The PPO and SuperMimic chapters build on it.

## 1. How it differs from imitation learning

ACT and Diffusion Policy in the Lerobot project are **behavior cloning**: recorded demonstrations give a "correct action" label for every frame, and training is supervised learning.
Walking can't be done that way: nobody can teleoperate a duck into walking, and even then nobody could say what the "correct" angle of each of the 14 servos is at this instant.

Reinforcement learning uses a different signal: **it is never told what to do, only how well it did**.

| | Behavior cloning (Lerobot) | Reinforcement learning (this project) |
|---|---|---|
| Supervision | the correct action $a^*$ at every frame | a score $r$ at every step (the reward) |
| Where data comes from | a fixed dataset recorded by a person | the policy **itself** tries things in simulation, generating data as it trains |
| Loss | $\|a - a^*\|$ | make the sum of future rewards as large as possible |
| Compounding error | the main problem (training never shows states after its own mistakes) | absent by construction: training sees exactly the states after its own mistakes |
| Cost | recording data | **designing rewards**, and lots of trial and error (hundreds of millions of steps), which is why it has to happen in simulation |

## 2. The setup: a Markov decision process (MDP)

Reinforcement learning writes the problem as a loop:

```
       observation o_t                action a_t
  ┌──────────────────▶ policy π ──────────────────┐
  │                    (MLP)                       ▼
environment (simulated duck + floor + BAM servos) ◀┘
  │
  └──▶ reward r_t (how good this step was), whether it fell (end of episode)
```

In Microduck's walking task each piece is:

| Symbol | Name | In Microduck's walking task |
|---|---|---|
| $o_t$ | observation | **61 dims**: 48 of proprioception (joint angles, joint velocities, previous action, IMU, …) + 13 of commands (target velocity 3, head pose 4, body pose 6) |
| $a_t$ | action | **14 dims**: target angles for the 14 servos (5 per leg, 4 for neck and head) |
| control rate | | 50 Hz: one decision every 0.02 s |
| $r_t$ | reward | a weighted sum of a dozen terms: follow the target velocity (+), stay upright (+), jerky actions (−), foot slip (−), … |
| episode | | starts standing, ends on a fall or a timeout, then resets |

**Goal**: find a policy $\pi_\theta(a \mid o)$ that maximizes the expected **discounted return** of an episode:

$$J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{T} \gamma^t r_t\Big],\qquad \gamma = 0.99$$

- The discount factor $\gamma$ shrinks distant rewards. $\gamma=0.99$ means rewards within roughly $1/(1-\gamma)=100$ steps (2 s) count.
  For walking, whether this step was good depends on whether it falls in the next second or two, so 2 s fits.
- PS: "Markov" means the next state depends only on the current state and action, not on earlier history. Reality doesn't quite satisfy this (servos have delay, for one), so the observation includes the previous action to supply a bit of history.

### 2.1 What the policy looks like

The policy is a plain **MLP** (the "MLP" in "MLP + PPO"):

```
61-dim observation → normalize → Linear 512 → ELU → Linear 256 → ELU → Linear 128 → ELU → Linear 14 → action mean μ
```

During training the policy is **stochastic**: actions are sampled from a Gaussian $a \sim \mathcal{N}(\mu_\theta(o), \sigma^2)$ with a learned $\sigma$ (initially 1.0).
Randomness is how it **explores**: trying different things in the same state is the only way to find out which is better.
At deployment it uses the mean $\mu$ with no noise.

PS: "normalize" subtracts each dimension's mean and divides by its standard deviation (`obs_normalization=True`), with the statistics updated from the data during training.
Same idea as normalizing with `stats.json` in Lerobot. The ONNX export bakes it in.

## 3. Value function and advantage: telling whether an action was "good"

Rewards arrive step by step, but an action's consequences show up later: a bad step may cause a fall 0.5 s afterwards. So the future has to be counted.

- **Value function** $V(s)$: the discounted return **expected** from state $s$ under the current policy. A judge answering "how good is this situation".
  It is also an MLP (the **critic**), 512-256-128 like the policy. The policy MLP is called the **actor**.
- **Advantage** $A_t$: how much better the action actually taken was than average.

$$A_t \approx \underbrace{r_t + \gamma V(s_{t+1})}_{\text{what actually happened after } a_t} - \underbrace{V(s_t)}_{\text{what was expected}}$$

$A_t > 0$: better than expected, do it more; $A_t < 0$: worse, do it less.

### 3.1 GAE: a steadier advantage

The formula above looks one step ahead: low noise but biased (it relies entirely on $V$ being accurate). Looking further ahead lowers the bias but adds noise.
**GAE** (Generalized Advantage Estimation) blends all horizons with weight $\lambda$:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),\qquad A_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l},\qquad \lambda = 0.95$$

$\lambda=0$ is the one-step estimate; $\lambda=1$ sums the whole actual return. 0.95 is the default in nearly all robot PPO.

### 3.2 Asymmetric actor-critic

The critic is only used during training and thrown away at deployment. So it may "cheat" and see information the real robot doesn't have.
Microduck's critic additionally sees the **true linear velocity of the body** (`base_lin_vel`). No sensor on the robot measures it directly, but the simulator knows it.
The more the critic sees, the better $V$, the better the advantages, the faster the actor learns. The actor only sees what the real robot also has, so it can be deployed.

## 4. Policy gradient: how the actor is updated

The simplest idea: **raise the probability of actions with positive advantage, lower it for negative ones**.

$$\nabla_\theta J \approx \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid o_t)\cdot A_t\big]$$

PS: this is very close to behavior cloning. Behavior cloning maximizes $\log \pi(a^* \mid o)$ with weight 1 on every demonstrated action;
the policy gradient maximizes $\log \pi(a_t \mid o_t)$ with each action **weighted** by its advantage $A_t$: positive for good actions, negative for bad ones.

The catch: a step that is too large changes the policy abruptly, the next batch of data is full of unfamiliar situations, and training easily collapses.

## 5. PPO: change only a little at a time

PPO (Proximal Policy Optimization, [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) has one core idea: **the new policy must not move far from the old policy that collected the data**.

With the probability ratio $\rho_t = \dfrac{\pi_\theta(a_t \mid o_t)}{\pi_{\text{old}}(a_t \mid o_t)}$ (how many times more likely the new policy is to take this action), PPO maximizes:

$$L^{\text{CLIP}} = \mathbb{E}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\big)\Big],\qquad \epsilon = 0.2$$

How to read the `min` and `clip`:

- $A_t > 0$ (good action): it wants $\rho_t$ larger, but past 1.2 there is **no further gain**; the gradient is 0 and it stops pushing.
- $A_t < 0$ (bad action): it wants $\rho_t$ smaller, and likewise stops pushing below 0.8.
- Result: each action's probability changes by about ±20% at most per round, so the policy moves in small, stable steps.

The total loss has two more terms:

$$\mathcal{L} = -L^{\text{CLIP}} + c_v\, \big(V_\phi(s_t) - \hat R_t\big)^2 - c_e\, \mathcal{H}[\pi_\theta]$$

| Term | Purpose | Config |
|---|---|---|
| value loss | trains the critic: fit $V$ to the actual return $\hat R_t = A_t + V(s_t)$ | `value_loss_coef=1.0`, `use_clipped_value_loss=True` (the critic's updates are clipped too) |
| entropy bonus $\mathcal{H}$ | keeps some randomness so the policy doesn't settle on one gait too early and stop exploring | `entropy_coef=0.01` |

### 5.1 What one iteration does

Each `Learning iteration N/2000` in the log is one pass of this loop:

1. **Collect** (`Collection time`, 3.3 s): 4096 ducks each take 24 steps on the GPU, **98,304** $(o, a, r)$ samples in total.
2. **Advantages**: the critic scores every state; GAE turns that into 98,304 values of $A_t$.
3. **Learn** (`Learning time`, about 0.3 s): split the batch into 4 minibatches (24,576 each) and go over it 5 times: **20 gradient updates**.
4. Discard the batch (PPO is **on-policy**: it only uses data from the current policy) and go back to step 1.

| Parameter | Value | Meaning |
|---|---|---|
| `num_envs` | 4096 | ducks simulated at once |
| `num_steps_per_env` | 24 | steps per duck per round (0.48 s) |
| `num_learning_epochs` | 5 | passes over the same batch |
| `num_mini_batches` | 4 | minibatches per pass |
| `clip_param` | 0.2 | the $\epsilon$ above |
| `gamma` / `lam` | 0.99 / 0.95 | discount factor / GAE $\lambda$ |
| `learning_rate` | 1e-3, `schedule="adaptive"` | adaptive learning rate: lowered when the KL divergence between new and old policy after an update exceeds `desired_kl=0.01`, raised when it is much smaller |
| `max_grad_norm` | 1.0 | gradient clipping |

PS: why thousands of ducks at once? PPO needs a lot of data to estimate advantages well. GPU simulation makes "collect 100k steps" a 3-second job, which is the main reason robot RL now learns gaits in hours.

## 6. BAM: why the simulated servo gets its own model

In the loop above, the "environment" includes the duck's body, the floor and the **servos**. The policy outputs target angles; how far a joint actually turns depends on how the servo executes that command.

### 6.1 Ideal PD vs a real servo

The simplest servo model in simulation is **PD control**: torque = $k_p \times$ (target − current angle) − $k_d \times$ angular velocity, with whatever torque is asked for.
Microduck uses tiny **Dynamixel XL330** servos, and the real thing is very different:

| Real effect | In ideal PD? | Consequence |
|---|---|---|
| **voltage control**: the firmware computes a PWM duty cycle; torque is limited by battery voltage | ❌ | weaker when the battery is low |
| **back-EMF**: the faster it spins, the less torque the motor can produce | ❌ | can't keep up with fast leg swings |
| **friction**: static friction, larger Stribeck friction at low speed, load-dependent friction | one constant | the joint "sticks" on small corrections |
| **delay**: a few ms between command and action | ❌ | sluggish control |

At 800 g with tiny servos these effects are large. In the upstream repo's words, at this scale **actuator fidelity is most of the sim2real gap**.
A policy trained on ideal PD walks nicely in simulation and shakes or falls on the real robot.

### 6.2 What BAM does

**BAM** (Better Actuator Models, [Duclusaud et al., ICRA 2025](https://github.com/Rhoban/bam)) is a servo model library from the Rhoban team. It is fitted to measurements on real servos:

1. **Firmware control law**: duty cycle $= \mathrm{clip}(\text{error\_gain} \cdot k_p \cdot \Delta q,\ -1,\ 1)$, where $\Delta q$ is the angle error.
2. **DC motor equation**: current $i = (V_{\text{in}} \cdot \text{duty} - k_t\,\omega)/R$ (the $k_t\omega$ term is back-EMF), torque $\tau = k_t\, i$.
3. **Friction model**, in 6 levels from simple to complete:

| Level | Friction included |
|---|---|
| M1 | Coulomb (constant) |
| M2 | + Stribeck (more friction near standstill) |
| M3 | Coulomb + load-dependent (more load, more friction) |
| M4 | Stribeck + load-dependent |
| M5 | + directional (motor driving the load vs load driving the motor differ) |
| **M6** | + quadratic term. **This project uses this level** (`load_model("xl330", "m6")`) |

During training microduck_rl also **randomizes** the BAM parameters: each duck gets a battery voltage between 6.5 and 8.2 V, and its own voltage sag under load, command delay and friction scale.
A policy that walks under all of these also walks on the real robot.

### 6.3 BAM and PPO are different things

| | BAM | PPO / SuperMimic |
|---|---|---|
| Part of | the **environment** (part of the simulator) | the **agent** (how it learns) |
| Question answered | given a command, how does the joint actually move? | given rewards, how should the policy's parameters change? |
| Swapping it out | the simulation stops resembling the real robot; sim2real gets worse | learning speed and final quality change |
| In this project | **both** methods use the same BAM M6, for fairness | this is what is being compared |

So the benchmark only changes how the policy learns (PPO vs SuperMimic) and keeps the world it learns in (duck + BAM servos) fixed.

## 7. Preview: SuperMimic changes how it learns

PPO is **model-free**: it knows nothing about the physics and has to **estimate** the gradient from advantages by trial and error. The estimate is noisy, hence hundreds of millions of steps.

[SuperMimic](https://supermimic.github.io) (Liao et al., CoRL 2026) is **model-based**, in two parts:

1. **Learn a world model**: a neural network that takes the current state and action and predicts the next state, trained on trajectories collected in the simulator (the BAM simulator here).
2. **Train the policy inside the world model**: the world model is a neural network, so it is **differentiable**. The policy "imagines" a few steps inside it, and the tracking error is **backpropagated through those steps** into the policy parameters (BPTT). That is an **analytic gradient**, not an estimated one.

With far less gradient noise it needs far less data and time. On the G1 humanoid the paper reports surpassing a PPO-trained tracker that took 7 days on 128 GPUs after 3 hours on 1 GPU.
Gradients go **only through the world model**, never through the simulator, so the simulator (BAM included) does not need to be differentiable.

The question this project asks: **does that advantage hold on an 800 g duck with strongly nonlinear servos?** The details are in the SuperMimic chapter.

## 8. Reading the training log

`train_ppo.sh` prints a block per iteration. The lines that matter:

| Log line | Meaning | Healthy |
|---|---|---|
| `Mean reward` | average total reward per episode | rises steadily, flattens later |
| `Mean episode length` | average number of steps survived | rises: fewer falls |
| `Episode_Reward/track_linear_velocity` | score for following the target velocity | rises; the most important term for walking |
| `Episode_Termination/fell_over` | episodes this round that ended in a fall | falls |
| `Metrics/twist/error_vel_xy` | error between actual and target velocity (m/s) | falls |
| `Curriculum/...` | curriculum progress: the task gets harder over training | grows |
| `Mean action std` | the policy's Gaussian $\sigma$ | slowly shrinks: the policy grows more certain |

PS: in the first few hundred iterations the reward may dip before it rises, or hover below zero. That's normal: the policy flails at first and the penalty terms dominate.
Worry if it still hasn't moved after a few thousand iterations, or if `Mean action std` suddenly grows large.

Curves in a browser (in a second WSL terminal):

```bash
cd ~/projects/microduck_ws/microduck_rl
uv run tensorboard --logdir logs/rsl_rl
```

Then open <http://localhost:6006> in a Windows browser.
