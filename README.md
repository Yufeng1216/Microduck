<div align="center">

<img src="assets/hero.webp" alt="Microduck" width="100%" />

<br />

**English** · [简体中文](README.zh-CN.md)

![mjlab](https://img.shields.io/badge/mjlab-1.3_%7C_1.6-4B8BBE?style=flat-square)
![MuJoCo](https://img.shields.io/badge/MuJoCo-Warp_%7C_CPU-1E90FF?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12_%7C_3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![WSL2](https://img.shields.io/badge/Windows_11-WSL2-0078D4?style=flat-square&logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX_3070_Laptop_8_GB-76B900?style=flat-square&logo=nvidia&logoColor=white)

</div>

**What is this project:** motion tracking on **[Microduck](https://github.com/pollen-robotics/microduck)** (Pollen Robotics' bipedal duck robot, 800 g, 25 cm tall).
We give it a reference motion (walking forward, backward, sideways, turning), and it has to do the same motion in simulation with its own 14 servos, without falling.
The policy is an MLP trained with **PPO**; the servos use **BAM M6**, a servo model identified on the real XL330 (voltage control, back-EMF, load-dependent friction).
Everything runs on one RTX 3070 laptop, with a cloud budget ≤ $20.

**Where the reference motions come from:** we have no motion-capture data of the duck, so we let Pollen's official walking policy walk in simulation and record every frame: 21 clips × 12 s ([docs/05](docs/05_motion_library.md)).

| | Forward | Sideways | Turning in place | Turning while walking |
|---|---|---|---|---|
| **Reference** | ![walking forward, reference](assets/ref_fwd.gif) | ![walking sideways, reference](assets/ref_left.gif) | ![turning in place, reference](assets/ref_turn_left.gif) | ![turning while walking, reference](assets/ref_fwd_turn_left.gif) |
| **PPO policy** | ![walking forward, policy](assets/ppo_fwd.gif) | ![walking sideways, policy](assets/ppo_left.gif) | ![turning in place, policy](assets/ppo_turn_left.gif) | ![turning while walking, policy](assets/ppo_fwd_turn_left.gif) |

<sub>Top: the reference, just poses set frame by frame, no physics. Bottom: the trained policy doing it by itself in the physics simulation, with BAM servos ([docs/07 §3](docs/07_evaluation.md)). Same seconds of each clip.</sub>

> **Status:** ✅ training, evaluation, robustness check and sim2sim are done. This project is a reproduction, not a new method.

## How it works

```
microduck_rl (mjlab 1.3)        Pollen's walking policy        mjlab 1.6 + BAM (ported)
PPO walking baseline     -->    records 21 reference clips --> tracking task --> PPO, 30k iterations --> clip-by-clip evaluation
docs/02                         docs/05                        docs/03, 04       docs/06                   docs/07
```

| Part | What | Where |
|---|---|---|
| **Servo model** | BAM M6 for the XL330 (battery 6.5–8.2 V with sag, 3–6 step command delay). The original only supports mjlab 1.3, so we ported it to 1.6: 0.003° from the original on pendulum rollouts | [docs/03](docs/03_bam_port.md), `third_party/bam/` |
| **Task** | mjlab's BeyondMimic tracking task for G1, with the robot swapped for the duck: length-based numbers ×0.2, speeds ×0.4 | [docs/04](docs/04_tracking_task.md), `src/microduck_bench/` |
| **Learning** | PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), MLP 512-256-128, 4096 ducks in parallel on the GPU, mjlab's official settings | [docs/06](docs/06_training.md) |
| **Test** | every clip, 4 ducks each, fixed random seed: success, survival, tracking error; disturbances turned up one at a time for robustness; the ONNX policy in standard MuJoCo on the CPU (sim2sim) | [docs/07](docs/07_evaluation.md) |

## Results

`model_29999.pt` (30,000 iterations, ~13 h on the laptop), 21 clips × 4 ducks, 12 s each ([docs/07](docs/07_evaluation.md)):

| Success (no fall in 12 s) | Body-part error | Joint error | Root drift over 12 s |
|---|---|---|---|
| **100%** (84/84) | **4.3 mm** | 0.16 rad | 2.5 cm |

Standing it is only 1.4 mm off; walking, turning and sidestepping 3–6 mm, about 4% of the duck's height.

**Sim2sim** ([docs/07 §5](docs/07_evaluation.md)): the exported ONNX policy in standard MuJoCo on the CPU with the original BAM package still completes all 21 clips without a fall, body-part error 4.48 mm (4.20 mm on the GPU under the same conditions).

**Robustness** ([docs/07 §4](docs/07_evaluation.md)): pushes, floor friction, battery voltage and command delay cause no falls inside their training ranges; it starts falling only at 2× the training push or 2× the training delay.

## Repository

```text
scripts/         run inside WSL: setup, speed test, training, motion recording, evaluation, the BAM port check
src/             our code: the Microduck tracking task for mjlab 1.6 (microduck_bench/)
third_party/bam/ BAM, ported to mjlab 1.6 (Apache-2.0, changes listed in its README)
docs/            the tutorial, one file per stage (English *.md, Chinese *.zh-CN.md)
results/         evaluation results (JSON, per clip)
assets/          the cover, GIFs and training curves (made by scripts in scripts/)
```

PS: the upstream repos (microduck_rl, mjlab_research) are not in here. `scripts/setup.sh` clones them into `~/projects/microduck_ws/` inside WSL, pinned to exact commits ([how this repo works](docs/how_this_repo_works.md) §2).

## Quick start

Inside WSL2 (Ubuntu 24.04), with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/):

```bash
bash scripts/setup.sh                                   # clone upstream repos, install both environments (docs/00)
bash scripts/record_motions.sh <policy.onnx>            # record the motion library (docs/05)
bash scripts/train_ppo_tracking.sh smoke                # smoke test, ~2 minutes
bash scripts/train_ppo_tracking.sh full                 # PPO tracking, 30,000 iterations, ~13 h (docs/06)
bash scripts/evaluate.sh                                # clip-by-clip evaluation -> results/ppo.json (docs/07)
bash scripts/sim2sim.sh                                 # sim2sim: the ONNX policy in standard MuJoCo on the CPU -> results/sim2sim.json (docs/07 §5)
```

## Tutorial

Not familiar with RL? Start with chapter 1: from MDPs all the way to every PPO hyperparameter, then BAM.
Not familiar with Linux and the tools? Start with [how this repo works](docs/how_this_repo_works.md).

| # | Stage | Doc |
|---|---|---|
| 0 | Environment: WSL2, uv, two environments, speed test | [docs/00_environment.md](docs/00_environment.md) |
| 1 | RL basics: MDPs, value functions, PPO, BAM | [docs/01_rl_basics.md](docs/01_rl_basics.md) |
| 2 | PPO walking baseline (microduck_rl) | [docs/02_ppo_walking_baseline.md](docs/02_ppo_walking_baseline.md) |
| 3 | Moving BAM to mjlab 1.6 | [docs/03_bam_port.md](docs/03_bam_port.md) |
| 4 | The motion-tracking task | [docs/04_tracking_task.md](docs/04_tracking_task.md) |
| 5 | Motion library: record a walking policy as `motion.npz` | [docs/05_motion_library.md](docs/05_motion_library.md) |
| 6 | Training PPO on the tracking task | [docs/06_training.md](docs/06_training.md) |
| 7 | Evaluation, GIFs, robustness, sim2sim | [docs/07_evaluation.md](docs/07_evaluation.md) |
| – | Code walkthrough (every script, piece by piece) | [docs/code_walkthrough.md](docs/code_walkthrough.md) |
| – | How this repo works (what every file is for) | [docs/how_this_repo_works.md](docs/how_this_repo_works.md) |

## Hardware

- Laptop: Windows 11 + WSL2 (Ubuntu 24.04), RTX 3070 Laptop GPU (8 GB), 12-core CPU
- Cloud (optional): Hugging Face Jobs, total budget ≤ $20
- No physical robot: everything is in simulation

## License

Code in this repository is MIT ([LICENSE](LICENSE)), except `third_party/bam/`:
a modified copy of BAM, which stays Apache-2.0 ([its README](third_party/bam/README.md) lists the changes).
The upstream [microduck_rl](https://github.com/pollen-robotics/microduck_rl), [mjlab_research](https://github.com/HybridRobotics/mjlab_research) and [BAM](https://github.com/Rhoban/bam) are Apache-2.0.
The Microduck 3D model is CC BY-NC-SA 4.0; it is not included here, `setup.sh` fetches it from upstream.

PS: the cover and GIFs in `assets/` are renders of that 3D model (by Pollen Robotics), so they are CC BY-NC-SA 4.0 too, not MIT.
