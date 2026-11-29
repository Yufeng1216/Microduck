# How this repo works: what every file is for

**English** · [简体中文](how_this_repo_works.zh-CN.md)

For people who know deep learning but not RL or the Linux tooling. After this page you know where the code lives, where it runs, and why it is split this way.

## 1. A mental model first:

What this project does: make a duck robot **copy reference motions** in simulation (motion tracking), trained with PPO, with servos simulated by BAM, a model measured on the real ones. The whole pipeline:

```
① train a PPO walking policy on microduck_rl (mjlab 1.3)                    chapter 2
② port the BAM servo model to mjlab 1.6                                    chapter 3
③ write the duck's tracking task on mjlab 1.6                              chapter 4
④ let Pollen's walking policy walk in simulation, record 21 reference clips chapter 5
⑤ train PPO on the tracking task for 30k iterations                        chapter 6
⑥ clip-by-clip evaluation, GIFs, robustness, sim2sim                       chapter 7
```

PS: training and evaluation both run in the GPU simulator (MuJoCo Warp); every simulated servo is BAM M6.

## 2. Two upstream repos + this repo:

This project doesn't rewrite the robot model or the training framework; it **stands on two open-source repos**:

| Repo | By | What we use |
|---|---|---|
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl) | Pollen Robotics (official) | the duck's MJCF model, the BAM servo integration, the PPO walking task |
| [mjlab_research](https://github.com/HybridRobotics/mjlab_research) | UC Berkeley Hybrid Robotics | mjlab 1.6: the BeyondMimic tracking task and PPO trainer |
| **this repo** | us | setup and training scripts, tutorials, the Microduck tracking task, the BAM port, evaluation and results |

Why not copy upstream code in: upstream keeps changing; a copy drifts away from the authors and blurs what we wrote ourselves.
-> So `scripts/setup.sh` **clones them at fixed commits** and this repo holds only our own work. Anyone reproducing runs the same script and gets identical versions.

## 3. Where files live: Windows and WSL:

This repo (small text files, in git) lives at `D:\桌面\Microduck\`, which is `/mnt/d/桌面/Microduck` inside WSL; upstream repos, environments and training output live on WSL's own disk at `~/projects/microduck_ws/` (why: chapter 0 §4).

PS: Windows Explorer can browse WSL's files too: type `\\wsl.localhost\Ubuntu-24.04\home\<your WSL user name>\projects\microduck_ws` in the address bar.

## 4. Layout:

```
Microduck/
├── README.md              front page (Chinese: README.zh-CN.md): what was done, how it turned out
├── .gitignore             what not to upload: checkpoints, logs, motion data, notes/
├── .gitattributes         forces LF line endings for .sh (a CRLF .sh breaks in Linux)
├── LICENSE                MIT (covers this repo's code only)
├── scripts/               run inside WSL
│   ├── env.sh             shared settings: workspace path, uv settings, upstream commit pins, $PY16
│   ├── setup.sh           one-time: clone the two upstream repos, install both environments, check the GPU
│   ├── bench.sh           speed test: seconds per iteration, peak GPU memory
│   ├── train_ppo.sh       PPO walking training (microduck_rl): smoke / velocity presets, --resume
│   ├── bam_port/          checks that the ported BAM matches the original (chapter 3)
│   ├── make_test_motion.py         a test motion.npz: stand and nod (chapter 4)
│   ├── check_microduck_env.py      build a tracking env and step it, without training (chapter 4)
│   ├── record_motions.sh / .py     record the motion library with a walking policy (chapter 5)
│   ├── train_ppo_tracking.sh / .py PPO tracking training: smoke / full presets, --resume (chapter 6)
│   ├── plot_training.sh / .py      training curves (chapter 6)
│   ├── evaluate.sh / .py           clip-by-clip evaluation (chapter 7)
│   ├── render_policy.sh / .py      record the policy's own runs as README GIFs (chapter 7)
│   ├── robustness.sh / .py         robustness check: pushes, friction, battery, delay turned up (chapter 7)
│   ├── sim2sim.sh / sim2sim_gpu.py / sim2sim.py  sim2sim: the same policy in standard MuJoCo on the CPU + original BAM (chapter 7)
│   └── render_motion.py / make_hero.py  render GIFs and the cover
├── src/microduck_bench/   our code for mjlab 1.6 (chapter 4)
│   ├── robot.py           the duck + BAM servos
│   ├── tracking.py        the tracking task
│   └── tasks.py           registers the task with mjlab
├── third_party/bam/       BAM copied and ported to mjlab 1.6; stays Apache-2.0 (chapter 3)
├── docs/                  the tutorial, one file per stage (English *.md, Chinese *.zh-CN.md); code_walkthrough explains the code
├── results/               evaluation results: ppo.json (chapter 7 §2), robustness.json (§4), sim2sim.json (§5)
├── assets/                the README cover, GIFs and training curves (made by scripts in scripts/)
└── notes/                 personal dev log (local only, not uploaded)

~/projects/microduck_ws/   (inside WSL, created by setup.sh)
├── microduck_rl/          + .venv/ (Python 3.12); walking runs in logs/rsl_rl/<experiment>/<time>_<run name>/
├── mjlab_research/        + .venv/ (Python 3.13): mjlab 1.6, where the tracking task runs
├── .uv-python/            Python interpreters downloaded by uv
├── runs/                  tracking checkpoints and TensorBoard logs (chapter 6)
├── data/motions/          the motion library (21 clips, chapter 5)
├── data/rollouts/         the policy's own runs (for the GIFs, chapter 7)
├── data/sim2sim/          the GPU recording for sim2sim (chapter 7 §5)
├── policies/official/     Pollen's alpha_walking.onnx (chapter 5)
└── logs/                  logs written by our scripts: speed tests, full terminal output of training
```

PS: nothing under `~/projects/microduck_ws/` goes into git.

## 5. File types (the ones the Lerobot project didn't have):

| File | What it is | Example here |
|---|---|---|
| `.sh` | bash script: a list of Linux commands in one file, like a Windows `.ps1` | `scripts/train_ppo.sh` |
| `pyproject.toml` | a Python project's "spec sheet": name, dependencies, Python version | the root of each upstream repo |
| `uv.lock` | uv's **lock file**: every package pinned to an exact version and hash; it is what makes an identical environment possible | the root of each upstream repo |
| `.xml` (MJCF) | MuJoCo's robot model: shape, mass, joints, collision geometry of every part | `microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml` |
| `.stl` | 3D meshes: the parts' shapes, referenced by the MJCF | `assets/` next to it (CC BY-NC-SA, **can't** go in this repo) |
| `model_<N>.pt` | PyTorch checkpoint: the full state of actor, critic and optimizer at iteration N | walking every 250 iterations, tracking every 500 |
| `.onnx` | framework-neutral model format for deployment, no PyTorch needed; observation normalization is baked in | written next to the checkpoints during training |
| `events.out.tfevents.*` | TensorBoard log: the raw data of the training curves | in the same folder as the checkpoints |
| `motion.npz` | a compressed bundle of numpy arrays: one reference motion, per-frame body position, orientation, velocity, joint angles | the motion library (chapter 5) |
| `.json` | plain-text data format, readable by people and programs | `results/ppo.json` |

## 6. A few "environment" concepts:

| Concept | Analogy | Here |
|---|---|---|
| **WSL2** | a Linux computer inside Windows, sharing CPU, memory and GPU | distro `Ubuntu-24.04` (chapter 0 §2) |
| **bash** | Linux's command line, the counterpart of PowerShell | what you're in once inside WSL |
| **uv** and **`.venv/`** | conda + pip in one; a `.venv/` is a conda environment that lives inside the project folder | each upstream repo has its own `.venv/`; how to use them: chapter 0 §3, §5 |
| **`--agent.max-iterations 2000`** | a command-line argument; dots mean nesting: `max_iterations` under `agent` in the config | same idea as Lerobot's `--policy.type=act` |
| **TensorBoard** | a training-curve dashboard, like the Trackio Lerobot used | how to open it: chapter 1 §7 |

PS: the routine at the start of every session is in chapter 0 §10.
