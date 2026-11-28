# How this repo works: what every file is for

**English** · [简体中文](how_this_repo_works.zh-CN.md)

For readers who know deep learning but are new to reinforcement learning and Linux tooling. After this page you'll know where the code lives, where it runs, and why it is split this way.

## 1. The mental model

The project is a **controlled comparison**: same duck, same servo model, same task; only the learning method changes, to see which learns faster and better.

```
            ┌──────────── one world: Microduck body + BAM M6 servos + one task ────────────┐
            │                                                                              │
  Method A: MLP + PPO                                            Method B: MLP + SuperMimic
  massive trial and error in a GPU simulator,                    learn a world model first,
  gradient estimated from advantages                             analytic gradients inside it
  (rsl_rl on mjlab 1.6)                                          (supermimic, mjlab 1.6)
            │                                                                              │
            └──────────────▶ both exported to ONNX ◀──────────────────────────────────────┘
                                    │
                                    ▼
             one evaluation: CPU MuJoCo + BAM, same reference motions, same metrics (sim2sim)
```

Both train on the same tracking task on mjlab 1.6 (chapter 5). The reference motions come from a PPO walking policy trained with microduck_rl on mjlab 1.3 (chapter 2).

Training happens in the GPU simulator (MuJoCo Warp); evaluation moves to standard CPU MuJoCo.
That shows a policy isn't exploiting one simulator's quirks, and it is the last check upstream runs before the real robot.

## 2. Three upstream repos + this one

The project doesn't rewrite the robot model or the training framework; it **builds on three open-source repos**:

| Repo | By | What we use |
|---|---|---|
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl) | Pollen Robotics (official) | the duck's MJCF model, BAM servo integration, PPO training tasks, CPU MuJoCo inference script |
| [supermimic](https://github.com/HybridRobotics/supermimic) | UC Berkeley Hybrid Robotics | the world model + policy training loop |
| [mjlab_research](https://github.com/HybridRobotics/mjlab_research) | same | the newer mjlab SuperMimic depends on |
| **this repo** | us | setup and training scripts, tutorials, the Microduck tracking task, the BAM port, and (later) the shared evaluation and results |

Why not copy upstream code in? Upstream keeps changing; a copy drifts from the authors and blurs what we wrote ourselves.
So `scripts/setup.sh` **clones them at fixed commits** and this repo holds only our own work. Anyone reproducing runs the same script and gets identical versions.

## 3. Where files live: the Windows side and the WSL side

| Location | Holds | Why |
|---|---|---|
| `D:\桌面\Microduck\` (this repo; `/mnt/d/桌面/Microduck` in WSL) | scripts, tutorials, results: small text files, tracked in git | easy to edit with VS Code on Windows |
| `~/projects/microduck_ws/` (WSL's own disk) | the three upstream repos, both `.venv/`, training checkpoints and logs | training reads and writes lots of files; WSL is several times slower on `/mnt/d` |

PS: Windows Explorer can browse WSL's files too: type `\\wsl.localhost\Learning\home\yufeng\projects\microduck_ws` in the address bar.

## 4. Layout

```
Microduck/
├── README.md              front page (Chinese: README.zh-CN.md): what was done, how it turned out
├── .gitignore             what not to upload: checkpoints, logs, motion data, notes/
├── .gitattributes         forces LF line endings for .sh (a CRLF .sh breaks in Linux)
├── LICENSE                MIT (covers this repo's code only)
├── scripts/               run inside WSL
│   ├── env.sh             shared settings: workspace path, uv settings, upstream commit pins
│   ├── setup.sh           one-time: clone the three upstream repos, install both environments, check the GPU
│   ├── bench.sh           speed test: seconds per iteration, peak GPU memory
│   ├── train_ppo.sh       PPO walking training (microduck_rl): smoke / velocity presets, --resume
│   ├── train_supermimic.sh / .py   SuperMimic training on the Microduck task (chapter 3's local settings)
│   ├── make_test_motion.py         a test motion.npz: stand and nod (chapter 5)
│   ├── check_microduck_env.py      build a tracking env and step it, without training (chapter 5)
│   ├── record_motions.sh / .py     record the motion library with a walking policy (chapter 6)
│   └── bam_port/          checks that the ported BAM matches the original (chapter 4)
├── src/microduck_bench/   our code for mjlab 1.6 (chapter 5)
│   ├── robot.py           the duck + BAM servos
│   ├── tracking.py        the tracking task both methods use
│   └── supermimic_task.py registers the PPO and SuperMimic versions of the task
├── third_party/bam/       BAM copied and ported to mjlab 1.6; stays Apache-2.0 (chapter 4)
├── docs/                  the tutorial, one file per stage (English *.md, Chinese *.zh-CN.md)
├── results/               (later) evaluation results per method
├── assets/                the README cover and GIFs (scripts/make_hero.py, scripts/render_motion.py)
└── notes/                 personal dev log (local only, not uploaded)

~/projects/microduck_ws/   (inside WSL, created by setup.sh)
├── microduck_rl/          + .venv/ (Python 3.12); training output in logs/rsl_rl/<experiment>/<time>_<run name>/
├── supermimic/            + .venv/ (Python 3.13)
├── mjlab_research/        installed into supermimic as an editable dependency
├── .uv-python/            Python interpreters downloaded by uv
├── data/motions/          the motion library (21 clips, chapter 6), not in git
├── policies/official/     Pollen's alpha_walking.onnx (chapter 6), not in git
└── logs/                  logs written by our scripts: speed tests, full terminal output of training
```

## 5. File types (the ones the Lerobot project didn't have)

| File | What it is | Example here |
|---|---|---|
| `.sh` | bash script: a bundle of Linux commands, the counterpart of a Windows `.ps1` | `scripts/train_ppo.sh` |
| `pyproject.toml` | a Python project's manifest: name, dependencies, required Python version | the root of each upstream repo |
| `uv.lock` | the **lock file** uv generates: every package down to the patch version and hash. It is what makes environments identical | the root of each upstream repo |
| `.xml` (MJCF) | a MuJoCo robot model: each part's shape, mass, joints, collision geometry | `microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml` |
| `.stl` | 3D mesh: a part's outer shape, referenced by the MJCF | `assets/` next to it (CC BY-NC-SA: **not** allowed in this repo) |
| `model_<N>.pt` | PyTorch checkpoint: actor, critic and optimizer state at iteration N, saved every 250 iterations | `logs/rsl_rl/velocity/.../model_250.pt` |
| `.onnx` | framework-neutral model format for deployment, no PyTorch needed; the observation normalizer is baked in | written next to the checkpoints during training, or exported with `scripts/export.py` |
| `events.out.tfevents.*` | TensorBoard log: the raw data behind the training curves | same folder as the checkpoints |
| `motion.npz` | a compressed bundle of numpy arrays: one reference motion, with body position, orientation, velocities and joint angles per frame | (later) the motion library both methods share |

## 6. A few "environment" concepts

| Concept | Analogy | Here |
|---|---|---|
| **WSL2** | a Linux computer inside Windows, sharing CPU, memory and GPU | distribution `Learning`, Ubuntu 24.04 |
| **bash** | Linux's command line, the counterpart of PowerShell | what you're in after entering WSL |
| **uv** | conda + pip in one, faster and stricter | `uv sync` installs, `uv run` runs |
| **`.venv/`** | a separate Python + libraries, like a conda env, but stored in the project folder | one per upstream repo; `uv run` picks the current folder's |
| **`--agent.max-iterations 2000`** | a command-line flag; dots mean nesting: `max_iterations` under `agent` in the config | same idea as Lerobot's `--policy.type=act` |
| **TensorBoard** | training-curve dashboard, like Trackio in Lerobot | `uv run tensorboard --logdir logs/rsl_rl` |

## 7. Routine at the start of every session

```powershell
wsl -d Learning
```

```bash
cd /mnt/d/桌面/Microduck
nvidia-smi                               # is the GPU idle, or is an old run still going?
bash scripts/train_ppo.sh smoke          # after changing any config, smoke-test first
```
