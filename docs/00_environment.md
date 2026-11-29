# 00 · Environment (Windows + WSL2)

**English** · [简体中文](00_environment.zh-CN.md)

Goal of this chapter: on a Windows 11 laptop, install **two** training environments through WSL2, pass one smoke test, then measure how fast this machine trains.

- microduck_rl (mjlab 1.3): the walking baseline (chapter 2) and motion recording (chapter 5)
- mjlab_research (mjlab 1.6): training and evaluating the tracking task (chapters 3–7)

## 1. Why WSL2:

The Lerobot project used native Windows because it talks to serial ports and cameras. This project is **simulation only**, no hardware at all.
But under mjlab sits **MuJoCo Warp**: a GPU MuJoCo written in NVIDIA Warp, thousands of robots simulated on the graphics card at once. The upstream docs and commands are all written for Linux -> so WSL2.
What is WSL2: a real Linux inside Windows that uses the Windows NVIDIA driver to run CUDA.

| Option | MuJoCo Warp | CUDA | Verdict |
|---|---|---|---|
| native Windows | not stated by upstream, not tested by us | works | not this way |
| **WSL2 (Ubuntu 24.04)** | works | works: uses the Windows driver | ✅ |
| VMware VM | — | **doesn't work**: a VM gets no GPU | ❌ |

PS: do **not** install an NVIDIA driver inside WSL. Once the Windows driver is installed, `nvidia-smi` just works in WSL.

## 2. Check WSL and the GPU:

In PowerShell:

```powershell
wsl -l -v
```

An Ubuntu distro with `VERSION` `2` is all we need. Installed with the command in the PS at the end of this section, it is called `Ubuntu-24.04`; if yours has another name, use it wherever these tutorials say `Ubuntu-24.04`. Then check that WSL sees the GPU:

```powershell
wsl -d Ubuntu-24.04 -- nvidia-smi
```

If it shows `NVIDIA GeForce RTX 3070 Laptop GPU`, WSL can use the GPU.

PS: no WSL yet? Run `wsl --install -d Ubuntu-24.04` in an admin PowerShell, reboot, and set a user name and password.

## 3. Install uv:

This project manages Python with **uv**, not conda. It does what conda + pip do, with two advantages:

1). Fast: several GB of CUDA packages in a few minutes.
2). Reproducible: upstream ships a `uv.lock` that pins every package version, so `uv sync` builds exactly the authors' environment.

Inside WSL:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

| Command | What it does | conda / pip analogue |
|---|---|---|
| `uv sync` | builds a `.venv/` in the current folder from `pyproject.toml` + `uv.lock` and installs everything | `conda env create -f environment.yml` |
| `uv run xxx` | runs a command in this folder's `.venv/`, **no activate needed** | `conda activate xx && xxx` |

## 4. Get the code:

This repo can live on the Windows D: drive and is reached from WSL as `/mnt/d/...`.
But **the upstream repos and training logs go on WSL's own disk** (`~/projects/microduck_ws/`). Why: training reads and writes thousands of small files, and WSL is several times slower on `/mnt/d`.

```bash
cd /mnt/d/桌面/Microduck     # this repo (the D: drive path as seen from WSL)
bash scripts/setup.sh         # clone two upstream repos at fixed commits, install both environments, check the GPU
```

`setup.sh` clones these two (safe to re-run; already-cloned repos are not downloaded again):

| Upstream repo | Pinned commit | Used for |
|---|---|---|
| [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) | `0daab16` (2026-11-10) | the duck model, BAM servos, PPO training tasks |
| [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) | `379c55e` (2026-11-20) | mjlab 1.6: the BeyondMimic tracking task and PPO trainer |

PS: pinning exact commits is for reproducibility. These repos move fast; an interface can change within a week.

The first run downloads about 2 GB of CUDA packages, roughly ten-odd minutes. Two `CUDA True` lines at the end mean it worked:

```
microduck_rl: 2.9.1+cu128 CUDA True
mjlab 1.6:    2.14.0+cu130 CUDA True
```

## 5. Why two environments:

The two sides need conflicting versions, so they can't share one environment:

| | microduck_rl | mjlab_research |
|---|---|---|
| Python | 3.12 | 3.13 |
| mjlab | 1.3.0 (PyPI) | 1.6.0 (`../mjlab_research`) |
| mujoco | 3.10 | 4.0.1 |
| torch | 2.9.1 | 2.14.0 (cu130) |

The blocker is **BAM** (the servo model, chapter 1 §6): its package metadata hard-codes `Python<3.13`, and its mjlab interface (the `[mjlab]` extra) also requires `mjlab<1.4`, `mujoco<3.8`, while the tracking task's mjlab 1.6 needs exactly the newer versions.
-> So each environment lives in its own folder with its own `.venv/`.

PS: the two are used differently. microduck_rl through `uv run` (which picks the current folder's environment); mjlab_research by calling `mjlab_research/.venv/bin/python` directly (`$PY16` in `scripts/env.sh`). Why: its PyTorch is installed with `uv sync --extra cu130`, and `uv run` would re-sync to the default and swap it.

## 6. Smoke test (~2 minutes):

A real run takes hours, so first 64 robots × 5 iterations to check the whole chain works: build scene -> simulate -> compute reward -> PPO update -> save checkpoint.

```bash
bash scripts/train_ppo.sh smoke
```

If it ends with `Iteration time` and a long list of `Episode_Reward/...`, it works.

## 7. Speed test: how big can this laptop go:

```bash
bash scripts/bench.sh 4096 40     # 4096 robots, 40 iterations
```

Measured (RTX 3070 Laptop 8 GB, 2026-11-27):

| Robots in parallel | Per iteration | Of which simulation (collection) | Peak GPU memory | GPU use |
|---|---|---|---|---|
| 64 | 1.7–1.9 s | — | — | — |
| **4096** | **3.6 s** | 3.3 s | **6.7 GB** (incl. ~1.7 GB used by the Windows desktop) | 75% |

- One iteration = 4096 robots × 24 steps = 98,304 steps, about 27k steps/s.
- 90% of the time is simulation; the neural network part is small -> a bigger GPU mainly makes the simulation faster.
- Verdict: full scale (4096, same as official) runs on this 8 GB laptop, no rented GPU needed. 2000 iterations take about 2 hours.

PS: the Windows desktop shares this GPU during training. If memory is tight, close videos in the browser, games and the like.

## 8. Before training (laptop):

Same as the Lerobot project:

- Plug in the charger: on battery the GPU throttles.
- Turn off sleep: Windows Settings -> System -> Power -> "When plugged in, put my device to sleep" -> "Never". If the laptop sleeps, training stops.
- Raise it for cooling: hours at full load, keep the air intake underneath free.

## 9. Pitfalls:

| Symptom | Cause | Fix |
|---|---|---|
| `uv sync`: `failed to create directory ~/.local/share/uv/python: Permission denied` | `~/.local` is owned by root (something was installed with sudo before) | `scripts/env.sh` points `UV_PYTHON_INSTALL_DIR` at `~/projects/microduck_ws/.uv-python`; for a permanent fix run `sudo chown -R $USER:$USER ~/.local` once |
| first `uv sync` times out halfway | uv's default timeout is 30 s, the CUDA packages are big | `env.sh` sets `UV_HTTP_TIMEOUT=600` |
| training asks to log in to wandb at the start | the default logger is wandb | every script passes `--agent.logger tensorboard`, no account needed |
| `wsl ...` from Windows Git Bash: paths become `D:/Git/home/...`, `$variables` vanish | Git Bash "translates" arguments that look like Linux paths | call `wsl` from **PowerShell**, or enter `wsl` first and run the command there |
| `bash: $'\r': command not found` | the `.sh` file has Windows line endings (CRLF) | `.gitattributes` forces LF for `*.sh`; switch CRLF to LF in the editor's status bar |

## 10. Routine at the start of every session:

```powershell
wsl -d Ubuntu-24.04
```

Then:

```bash
cd /mnt/d/桌面/Microduck
nvidia-smi                                   # check the GPU is free
bash scripts/train_ppo.sh velocity --resume  # e.g. continue the last PPO run
```
