# 01 · RL 基础：MDP、PPO 和 BAM 舵机模型

[English](01_rl_basics.md) · **简体中文**

写给"做过模仿学习、没系统学过 RL"的人。读完这一章，训练日志里的每一项、配置里的每个参数都能看懂，后面所有章节都建立在这一章上。

## 1. 和模仿学习有什么不同:

Lerobot 项目里的 ACT、Diffusion Policy 都是 **behavior cloning**：有人录好的示范，每一帧都有一个"正确动作"当 label，做 supervised learning。
Limit：走路这件事没法这样做。没有人能遥操作一只鸭子走路；就算能，也说不清 14 个舵机此刻"正确"的角度是多少。
→ 所以 RL 换了一种监督信号：**不告诉它该怎么做，只告诉它做得好不好**。

| | Behavior cloning（Lerobot） | RL（本项目） |
|---|---|---|
| 监督信号 | 每一帧的正确动作 $a^*$ | 每一步一个打分 $r$（reward） |
| 数据从哪来 | 人录好的固定数据集 | 策略**自己**在仿真里试出来，边训边产生 |
| Loss | $\|a - a^*\|$ | 让"未来 reward 总和"尽量大 |
| 误差累积 | 主要问题（训练时没见过自己犯错后的状态） | 天然没有：训练时看到的就是自己犯错后的状态 |
| 代价 | 要录数据 | 要**设计 reward**，要大量试错（几亿步）→ 必须在仿真里做 |

## 2. 问题设定：Markov Decision Process（MDP）:

RL 把问题写成一个循环：

```
        观测 o_t                    动作 a_t
  ┌──────────────────▶ 策略 π ──────────────────┐
  │                   (MLP)                      ▼
环境（仿真里的鸭子 + 地面 + BAM 舵机）◀───────────┘
  │
  └──▶ reward r_t（这一步做得好不好）、是否摔倒（episode 结束）
```

Example：Microduck 的走路任务里，每一项具体是：

| 符号 | 名字 | Microduck 走路任务里是什么 |
|---|---|---|
| $o_t$ | observation | **61 维**：48 维本体感知（关节角度、关节速度、上一步的动作、IMU 等）+ 13 维指令（目标速度 3 维、头部姿态 4 维、身体姿态 6 维） |
| $a_t$ | action | **14 维**：14 个舵机的目标角度（左腿 5 个、脖子和头 4 个、右腿 5 个） |
| 控制频率 | | 50 Hz：每 0.02 秒决策一次 |
| $r_t$ | reward | 十几项加权求和：跟上目标速度（+）、身体保持直立（+）、动作抖动（−）、脚打滑（−）…… |
| episode | 一回合 | 从站着开始，直到摔倒或超时，然后重置 |

目标：找一个策略 $\pi_\theta(a \mid o)$，让每个回合的 **discounted return** 期望最大：

$$J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{T} \gamma^t r_t\Big],\qquad \gamma = 0.99$$

- $\gamma$（discount factor）让远处的 reward 打折扣。$\gamma=0.99$ 的意思是：大约 $1/(1-\gamma)=100$ 步（2 秒）以内的 reward 都算数。走路时"这一步迈得好不好"要看接下来一两秒会不会摔，所以 2 秒差不多合适。

PS: "Markov"指下一刻只取决于现在的状态和动作，和更早的历史无关。真实情况不完全满足（比如舵机有延迟），所以 observation 里放了"上一步的动作"，补一点历史。

### 2.1 策略长什么样:

本项目的策略就是一个普通的 **MLP**：

```
61 维观测 → 归一化 → Linear 512 → ELU → Linear 256 → ELU → Linear 128 → ELU → Linear 14 → 动作均值 μ
```

训练时策略是**随机的**：动作从高斯分布 $a \sim \mathcal{N}(\mu_\theta(o), \sigma^2)$ 里采样，$\sigma$ 是一个可学习的数（初始 1.0）。
Why：随机才能 **exploration**。同一个状态下有时这样试、有时那样试，才能比较出哪种更好。部署时直接用均值 $\mu$，不再加噪声。

PS: "归一化"就是每一维 observation 减均值、除以标准差（`obs_normalization=True`），均值和标准差在训练中一边看数据一边更新。和 Lerobot 里用 `stats.json` 归一化是一个意思，导出 ONNX 时会一起打包进去。

## 3. Value function 和 advantage：怎么判断一个动作"好":

Reward 是一步一步给的，但一个动作的后果要过一会儿才显现：迈错一步，可能 0.5 秒以后才摔。→ 所以要把"未来"也算进来。

- **Value function** $V(s)$：从状态 $s$ 出发，按当前策略走下去，**预计**能拿到的 discounted return。它就是一个"打分员"，回答"现在这个局面有多好"。它也是一个 MLP，叫 **critic**，结构和策略一样是 512-256-128；策略那个 MLP 叫 **actor**。
- **Advantage** $A_t$：这一步实际做的动作，比"平均水平"好多少。

$$A_t \approx \underbrace{r_t + \gamma V(s_{t+1})}_{\text{做了 } a_t \text{ 之后的实际结果}} - \underbrace{V(s_t)}_{\text{本来预计的}}$$

$A_t > 0$：比预期好，以后多这样做；$A_t < 0$：比预期差，少这样做。

### 3.1 GAE：更稳的 advantage 估计:

Limit：上面的式子只往前看了一步，噪声小但有偏差（全靠 $V$ 估得准不准）；往前多看几步，偏差小但噪声大。
→ 所以 **GAE**（Generalized Advantage Estimation）把不同步数的估计按 $\lambda$ 加权平均：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),\qquad A_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l},\qquad \lambda = 0.95$$

$\lambda=0$ 就是只看一步；$\lambda=1$ 就是把整段实际回报加起来。0.95 是几乎所有机器人 PPO 的默认值。

### 3.2 Asymmetric actor-critic:

Critic 只在训练时用，部署时扔掉 → 所以它可以"作弊"，看真机上拿不到的信息。
Example：Microduck 的 critic 多看了一项**身体的真实线速度**（`base_lin_vel`）。真机上没有传感器能直接测它，但仿真里有。
Critic 看得越全，$V$ 估得越准，advantage 就越准，actor 学得就越快。Actor 只看真机上也有的 observation，所以还是能部署。

## 4. Policy gradient：怎么更新 actor:

Core idea：**让 advantage 大于 0 的动作概率变大，小于 0 的变小**。

$$\nabla_\theta J \approx \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid o_t)\cdot A_t\big]$$

PS: 这和 behavior cloning 很像。Behavior cloning 是最大化 $\log \pi(a^* \mid o)$，每个示范动作的权重都是 1；policy gradient 是最大化 $\log \pi(a_t \mid o_t)$，但每个动作按它的 advantage $A_t$ **加权**，好动作权重为正，坏动作为负。

Limit：这样一步更新太大的话，策略会突然变样，下一轮采到的数据全是没见过的情况，训练很容易崩。→ 下一节的 PPO 就是来解决这个的。

## 5. PPO（on-policy, actor-critic）：每次只改一点:

PPO（Proximal Policy Optimization，[Schulman et al., 2017](https://arxiv.org/abs/1707.06347)）的核心只有一个想法：**新策略不能离采数据的旧策略太远**。

定义 probability ratio $\rho_t = \dfrac{\pi_\theta(a_t \mid o_t)}{\pi_{\text{old}}(a_t \mid o_t)}$（新策略做这个动作的概率是旧策略的几倍），PPO 最大化：

$$L^{\text{CLIP}} = \mathbb{E}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\big)\Big],\qquad \epsilon = 0.2$$

Logic：这个 `min` 和 `clip` 怎么理解：

- $A_t > 0$（好动作）：想让 $\rho_t$ 变大，但超过 1.2 以后就**不再有好处**，梯度为 0，不会继续推。
- $A_t < 0$（坏动作）：想让 $\rho_t$ 变小，但低于 0.8 以后同样不再推。
- ⇒ 每个动作的概率每轮最多改 ±20% 左右，策略一点一点稳定地变。

总 loss 还有两项：

$$\mathcal{L} = -L^{\text{CLIP}} + c_v\, \big(V_\phi(s_t) - \hat R_t\big)^2 - c_e\, \mathcal{H}[\pi_\theta]$$

| 项 | 作用 | 配置 |
|---|---|---|
| Value loss | 训练 critic，让 $V$ 去拟合实际回报 $\hat R_t = A_t + V(s_t)$ | `value_loss_coef=1.0`，`use_clipped_value_loss=True`（critic 每次的改动也限制住） |
| Entropy bonus $\mathcal{H}$ | 鼓励策略保持一点随机性，别太早"认定"一种走法、不再探索 | `entropy_coef=0.01` |

### 5.1 一次迭代在干什么:

日志里每打印一次 `Learning iteration N/2000`，就是走完了下面这个循环：

1. 采样（`Collection time`，3.3 秒）：4096 只鸭子同时在 GPU 上各走 24 步，共 **98,304 条** $(o, a, r)$。
2. 算 advantage：critic 给每个状态打分，用 GAE 算出 98,304 个 $A_t$。
3. 学习（`Learning time`，约 0.3 秒）：把这批数据分成 4 份（每份 24,576 条），来回学 5 遍，共 **20 次梯度更新**。
4. 扔掉这批数据（PPO 是 **on-policy**：只用当前策略采的数据），回到第 1 步。

| 参数 | 值 | 含义 |
|---|---|---|
| `num_envs` | 4096 | 同时仿真的鸭子数 |
| `num_steps_per_env` | 24 | 每轮每只走几步（0.48 秒） |
| `num_learning_epochs` | 5 | 同一批数据学几遍 |
| `num_mini_batches` | 4 | 每遍分几份 |
| `clip_param` | 0.2 | 上面的 $\epsilon$ |
| `gamma` / `lam` | 0.99 / 0.95 | discount factor / GAE 的 $\lambda$ |
| `learning_rate` | 1e-3，`schedule="adaptive"` | 自适应学习率：一轮更新后新旧策略的 KL divergence 大于 `desired_kl=0.01` 就调小，太小就调大 |
| `max_grad_norm` | 1.0 | gradient clipping |

PS: 为什么要几千只同时训？PPO 需要大量数据才能把 advantage 估准。GPU 仿真让"采 10 万步"只要 3 秒，这是近几年机器人 RL 能在几小时内训出步态的关键。

## 6. BAM：仿真里的舵机为什么要单独建模:

上面的循环里，"环境"那一块包括鸭子的身体、地面，还有**舵机**。策略输出的只是"目标角度"，关节实际转多少，要看舵机怎么执行这个命令。

### 6.1 理想 PD vs 真实舵机:

仿真里最简单的舵机模型是 **PD control**：力矩 = $k_p \times$（目标角度 − 当前角度）− $k_d \times$ 角速度，要多大力矩就给多大。
Limit：Microduck 用的是很小的 **Dynamixel XL330**，真实情况差很多：

| 真实效应 | 理想 PD 里有吗 | 影响 |
|---|---|---|
| **电压控制**：舵机固件算出的是 PWM 占空比，力矩受电池电压限制 | ❌ | 电池电量低时力气变小 |
| **反电动势（back-EMF）**：转得越快，电机能输出的力矩越小 | ❌ | 快速迈腿时跟不上 |
| **摩擦**：静摩擦、低速时更大的 Stribeck 摩擦、和负载有关的摩擦 | 只有一个常数 | 小幅调整时关节"卡住"不动 |
| **延迟**：命令到执行有几毫秒延迟 | ❌ | 控制变迟钝 |

鸭子只有 800 g，舵机很小，这些效应占的比例就很大。官方仓库的说法是：在这个尺度上，**执行器建模准不准就是 sim2real 差距的大头**。
→ 在理想 PD 上训出来的策略，仿真里走得很好，上真机却会抖、会摔。

### 6.2 BAM 怎么做:

**BAM**（Better Actuator Models，[Duclusaud et al., ICRA 2025](https://github.com/Rhoban/bam)）是 Rhoban 团队做的舵机模型库。Method：在真舵机上测数据，拟合出一个更真实的模型：

1). 固件控制律：占空比 $= \mathrm{clip}(\text{error\_gain} \cdot k_p \cdot \Delta q,\ -1,\ 1)$，$\Delta q$ 是角度误差。
2). 直流电机方程：电流 $i = (V_{\text{in}} \cdot \text{占空比} - k_t\,\omega)/R$（$k_t\omega$ 就是反电动势），力矩 $\tau = k_t\, i$。
3). 摩擦模型，从简单到完整分 6 档：

| 档位 | 包含的摩擦 |
|---|---|
| M1 | 库仑摩擦（常数） |
| M2 | + Stribeck（静止附近摩擦更大） |
| M3 | 库仑 + 负载相关（负载越大摩擦越大） |
| M4 | Stribeck + 负载相关 |
| M5 | + 方向相关（电机带动负载 vs 负载带动电机，摩擦不同） |
| **M6** | + 二次项。**本项目用的就是这一档**（`load_model("xl330", "m6")`） |

训练时 microduck_rl 还会对 BAM 的参数做 **domain randomization**：每只鸭子的电池电压随机取 6.5–8.2 V，负载下的电压跌落、命令延迟、摩擦大小也各不相同。
→ 策略要在所有这些条件下都能走，上了真机才更可能也能走。

### 6.3 BAM 和 PPO 是两回事:

| | BAM | PPO |
|---|---|---|
| 属于哪一块 | **环境**（仿真器的一部分） | **agent**（怎么学） |
| 回答的问题 | 给舵机一个命令，关节实际会怎么动？ | 根据 reward，怎么改策略的参数？ |
| 换掉它会怎样 | 仿真变得不像真机，sim2real 变差 | 学得快慢、最终效果不同 |
| 本项目里 | 走路和跟踪的仿真**都用** BAM M6 | 所有策略都用 PPO 训练 |

一句话：本项目"怎么学"用 PPO，"在什么样的世界里学"（鸭子 + BAM 舵机）尽量做得和真机一样。

## 7. 怎么看训练日志:

`train_ppo.sh` 每次迭代打印一段，重点看这几项：

| 日志项 | 含义 | 健康的样子 |
|---|---|---|
| `Mean reward` | 每回合的平均总 reward | 稳定上升，后期趋平 |
| `Mean episode length` | 每回合平均活了多少步 | 上升：说明摔得越来越少 |
| `Episode_Reward/track_linear_velocity` | 跟随目标速度这一项拿了多少分 | 上升，是走路任务最重要的一项 |
| `Episode_Termination/fell_over` | 这一轮有多少回合因为摔倒结束 | 下降 |
| `Metrics/twist/error_vel_xy` | 实际速度和目标速度的误差（m/s） | 下降 |
| `Curriculum/...` | curriculum learning 的进度：任务难度随训练慢慢加大 | 逐渐变大 |
| `Mean action std` | 策略高斯分布的 $\sigma$ | 慢慢变小：策略越来越确定 |

PS: 前几百次迭代 reward 可能先降后升，或者在负数徘徊，这很正常：一开始策略在乱动，各种惩罚项先占了上风。真正要担心的是几千次迭代以后还完全不涨，或者 `Mean action std` 突然变得很大。

图形化看曲线（另开一个 WSL 终端）：

```bash
cd ~/projects/microduck_ws/microduck_rl
uv run tensorboard --logdir logs/rsl_rl
```

然后在 Windows 浏览器里打开 <http://localhost:6006>。
