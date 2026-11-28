<div align="center">

<img src="assets/hero.webp" alt="Microduck: PPO vs SuperMimic, model-free RL vs a differentiable world model on BAM servo models" width="100%" />

<br />

**English** · [简体中文](README.zh-CN.md)

![mjlab](https://img.shields.io/badge/mjlab-1.3_%7C_1.6-4B8BBE?style=flat-square)
![MuJoCo](https://img.shields.io/badge/MuJoCo-Warp_%7C_CPU-1E90FF?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12_%7C_3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![WSL2](https://img.shields.io/badge/Windows_11-WSL2-0078D4?style=flat-square&logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX_3070_Laptop_8_GB-76B900?style=flat-square&logo=nvidia&logoColor=white)

</div>

Two ways to train the same kind of MLP policy for **[Microduck](https://github.com/pollen-robotics/microduck)** (Pollen Robotics), an 800 g, 25 cm bipedal duck robot:

- **PPO**: model-free reinforcement learning, by massive trial and error in a GPU simulator.
- **[SuperMimic](https://supermimic.github.io)**: first learn a differentiable world model, then train the policy with analytic gradients through it.

Both train on **the same motion-tracking task, the same servo model (BAM M6, identified on the real XL330 servos) and the same simulator version**, each with its official training configuration.
Both are exported to ONNX and scored with the same metrics in **standard CPU MuJoCo** (sim2sim).
Everything runs on one RTX 3070 laptop, with a cloud budget of at most $20.

**Task:** follow a reference motion: walking forward, backward, sideways, turning in place and while walking.
**Motion library:** 21 clips × 12 s, recorded in simulation from Pollen's official walking policy ([docs/06](docs/06_motion_library.md)).

| Forward | Sideways | Turning in place | Turning while walking |
|---|---|---|---|
| ![walking forward](assets/ref_fwd.gif) | ![walking sideways](assets/ref_left.gif) | ![turning in place](assets/ref_turn_left.gif) | ![turning while walking](assets/ref_fwd_turn_left.gif) |

<sub>Reference motions from the library, played back in MuJoCo at real speed. These are what both methods learn to track; their own rollouts go here once training is done.</sub>

> **Status:** 🔄 training. Done: environments, BAM ported to mjlab 1.6, the shared tracking task and its motion library. Running now: PPO (official 30,000 iterations), then SuperMimic (until its tracking error plateaus). Not started: the evaluation.

## How it works

| Method | Paper | Policy | Idea | Framework |
|---|---|---|---|---|
| **MLP + PPO** | [Schulman et al., 2017](https://arxiv.org/abs/1707.06347) | MLP 512-256-128 | 4096 ducks simulated at once on the GPU; the policy gradient is estimated from advantages, and each update is clipped to stay close to the old policy | mjlab 1.6 + rsl_rl (the walking baseline that makes the reference motions: [microduck_rl](https://github.com/pollen-robotics/microduck_rl), mjlab 1.3) |
| **MLP + SuperMimic** | [Liao et al., CoRL 2026](https://supermimic.github.io) | MLP | learn a world model from simulator data; the policy imagines a few steps inside it and the tracking error is backpropagated through them (BPTT); gradients never pass through the simulator | [supermimic](https://github.com/HybridRobotics/supermimic) (mjlab 1.6) |

- **Same world.** Both train on one tracking task on mjlab 1.6, with the BAM M6 servo model (voltage control, back-EMF, load-dependent friction) and the same randomization. Only the learning method changes.
- **Same test.** Training runs in MuJoCo Warp (GPU); evaluation moves to CPU MuJoCo + BAM on the same reference motions: tracking error, fall rate, per-motion success.
- **Consumer hardware.** The full scale (4096 parallel environments) fits on an 8 GB laptop GPU at 3.6 s per iteration ([docs/00](docs/00_environment.md) §6).

## Results

> No results yet. This section is filled in once both methods are trained and evaluated.

## Repository

```text
scripts/         run inside WSL: setup, speed test, PPO and SuperMimic training, env checks, the BAM port check
src/             our code: the Microduck tracking task for mjlab 1.6 (microduck_bench/)
third_party/bam/ BAM, ported to mjlab 1.6 (Apache-2.0, changes listed in its README)
docs/            the tutorial, one file per stage (English *.md, Chinese *.zh-CN.md)
results/         (later) evaluation results per method
assets/          the cover (made by scripts/make_hero.py) and GIFs (scripts/render_motion.py)
```

The upstream repos (microduck_rl, supermimic, mjlab_research) are cloned by `scripts/setup.sh` into `~/projects/microduck_ws/` inside WSL, pinned to exact commits ([how this repo works](docs/how_this_repo_works.md) §2).

## Quick start

Inside WSL2 (Ubuntu 24.04), with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/):

```bash
bash scripts/setup.sh                        # clone upstream repos, install both environments, check the GPU (docs/00)
bash scripts/train_ppo.sh smoke              # smoke test, about 2 minutes
bash scripts/bench.sh 4096 40                # measure this machine's speed and memory
bash scripts/train_ppo.sh velocity           # PPO walking baseline, 2000 iterations, about 2 h on an RTX 3070 Laptop
bash scripts/train_ppo.sh velocity --resume  # continue from the last checkpoint after an interruption
```

## Tutorial

New to reinforcement learning? Start with chapter 1: it builds up from MDPs to every PPO hyperparameter and the BAM servo model.
New to Linux and the tooling? Start with [how this repo works](docs/how_this_repo_works.md).

| # | Stage | Doc |
|---|---|---|
| 0 | Environment: WSL2, uv, two environments, speed test | [docs/00_environment.md](docs/00_environment.md) |
| 1 | RL basics: MDPs, value functions, PPO, the BAM servo model | [docs/01_rl_basics.md](docs/01_rl_basics.md) |
| 2 | PPO walking baseline: the policy that will make the reference motions | [docs/02_ppo_walking_baseline.md](docs/02_ppo_walking_baseline.md) |
| 3 | How SuperMimic learns, and fitting it on an 8 GB GPU | [docs/03_supermimic_and_memory.md](docs/03_supermimic_and_memory.md) |
| 4 | Moving the BAM servo model to mjlab 1.6 | [docs/04_bam_port.md](docs/04_bam_port.md) |
| 5 | The motion-tracking task both methods share | [docs/05_tracking_task.md](docs/05_tracking_task.md) |
| 6 | Motion library: record a walking policy as `motion.npz` | [docs/06_motion_library.md](docs/06_motion_library.md) |
| 7 | Training: PPO vs SuperMimic on the tracking task | ⏳ |
| 8 | Evaluation: CPU MuJoCo sim2sim | ⏳ |
| – | How this repo works (what every file is for) | [docs/how_this_repo_works.md](docs/how_this_repo_works.md) |

## Hardware

- Laptop: Windows 11 + WSL2 (Ubuntu 24.04), RTX 3070 Laptop GPU (8 GB), 12-core CPU
- Cloud (optional): Hugging Face Jobs, total budget ≤ $20
- No physical robot: everything is in simulation

## License

Code in this repository is under the MIT License ([LICENSE](LICENSE)), except `third_party/bam/`:
a modified copy of BAM, which stays Apache-2.0 ([its README](third_party/bam/README.md) lists the changes).
The upstream [microduck_rl](https://github.com/pollen-robotics/microduck_rl), [supermimic](https://github.com/HybridRobotics/supermimic) and [BAM](https://github.com/Rhoban/bam) are Apache-2.0;
the Microduck 3D model files are CC BY-NC-SA 4.0. They are not included here and are fetched from upstream by `setup.sh`.
The cover and GIFs in `assets/` are renders of that 3D model (by Pollen Robotics), so they are CC BY-NC-SA 4.0 too, not MIT.
