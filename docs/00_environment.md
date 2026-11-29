# 00 · Environment setup (Windows + WSL2)

**English** · [简体中文](00_environment.zh-CN.md)

Goal: on a Windows 11 laptop, install **two** training environments through WSL2:

- microduck_rl (mjlab 1.3): the walking baseline (chapter 2) and motion recording (chapter 5)
- mjlab_research (mjlab 1.6): training and evaluating the tracking task (chapters 3–7)

Then pass a smoke test and measure how fast this machine trains.

## Why WSL2 (unlike the Lerobot project)

The Lerobot project used native Windows because it talks to serial ports and cameras directly. This project is **simulation only** and needs no hardware interface.
But the training framework mjlab runs on **MuJoCo Warp**: a GPU version of MuJoCo written in NVIDIA Warp that simulates thousands of robots on the graphics card at once.
The upstream repos document and script everything for Linux, so we use WSL2. WSL2 is a real Linux inside Windows that runs CUDA through the Windows NVIDIA driver.

| Option | MuJoCo Warp | CUDA | Verdict |
|---|---|---|---|
| Native Windows | not documented upstream, not tested here | works | not this route |
| **WSL2 (Ubuntu 24.04)** ✅ | works | works, through the Windows driver | ✅ |
| VMware VM | — | **no**: a VM cannot reach the GPU | ❌ |

PS: do **not** install an NVIDIA driver inside WSL. Once the Windows driver is installed, `nvidia-smi` is already available in WSL.

## 1. Check WSL and the GPU

In PowerShell:

```powershell
wsl -l -v
```

You need an Ubuntu distribution with `VERSION` `2` (on this machine it is called `Learning`). Then check that it sees the GPU:

```powershell
wsl -d Learning -- nvidia-smi
```

If it lists `NVIDIA GeForce RTX 3070 Laptop GPU`, WSL can use the GPU.

PS: no WSL yet? In an administrator PowerShell run `wsl --install -d Ubuntu-24.04`, reboot, and set a username and password when asked.

## 2. Install uv

This project manages Python with **uv** instead of conda. It does what conda + pip do, with two advantages:

- **Fast**: several GB of CUDA packages install in minutes.
- **Reproducible**: the upstream repos ship a `uv.lock` that pins every package; `uv sync` gives exactly the authors' environment.

Inside WSL:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

| Command | What it does | conda / pip equivalent |
|---|---|---|
| `uv sync` | builds `.venv/` in the current folder from `pyproject.toml` + `uv.lock` | `conda env create -f environment.yml` |
| `uv run xxx` | runs a command in this folder's `.venv/`, **no activate needed** | `conda activate xx && xxx` |

## 3. Get the code

This repo can live on the Windows D: drive and be reached from WSL as `/mnt/d/...`.
But **the upstream repos and training logs go on WSL's own disk** (`~/projects/microduck_ws/`): training reads and writes thousands of small files, and WSL is several times slower on `/mnt/d`.

```bash
cd /mnt/d/桌面/Microduck     # this repo (the D: drive as seen from WSL)
bash scripts/setup.sh         # clone two upstream repos at fixed commits, install both environments, check the GPU
```

What `setup.sh` does (safe to re-run; existing clones are not downloaded again):

| Upstream repo | Pinned commit | Used for |
|---|---|---|
| [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) | `0daab16` (2026-11-10) | the duck model, BAM servos, PPO training tasks |
| [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) | `379c55e` (2026-11-20) | mjlab 1.6: the BeyondMimic tracking task and PPO trainer |

PS: pinning exact commits keeps the project reproducible. These repos move fast; interfaces can change within a week.

The first run downloads about 2 GB of CUDA packages and takes roughly ten-plus minutes. Two `CUDA True` lines at the end mean it worked:

```
microduck_rl: 2.9.1+cu128 CUDA True
mjlab 1.6:    2.14.0+cu130 CUDA True
```

## 4. Why two environments

The two projects need conflicting versions and cannot share one environment:

| | microduck_rl | mjlab_research |
|---|---|---|
| Python | 3.12 | 3.13 |
| mjlab | 1.3.0 (PyPI) | 1.6.0 (`../mjlab_research`) |
| mujoco | 3.7 | 4.0.1 |
| torch | 2.9.1 | 2.14.0 (cu130) |

The blocker is **BAM** (the servo model, see [docs/01](01_rl_basics.md) §6). Its package metadata pins `Python<3.13`, `mjlab<1.4` and `mujoco<3.8`,
while the tracking task's mjlab 1.6 needs exactly the newer versions. So each environment lives in its own folder with its own `.venv/`.
The microduck_rl one is used through `uv run` (which picks the current folder's environment). Scripts call the mjlab_research one directly as `mjlab_research/.venv/bin/python` (`$PY16` in `scripts/env.sh`): its PyTorch is installed with `uv sync --extra cu130`, and `uv run` would re-sync to the default and swap it.

## 5. Smoke test (about 2 minutes)

Real training takes hours, so first run 64 robots for 5 iterations to check the whole chain: build the scene → simulate → compute rewards → PPO update → save a checkpoint.

```bash
bash scripts/train_ppo.sh smoke
```

It works if it ends by printing `Iteration time` and a long list of `Episode_Reward/...`.

## 6. Speed test: how big can this machine go

```bash
bash scripts/bench.sh 4096 40     # 4096 robots, 40 iterations
```

Measured (RTX 3070 Laptop 8 GB, 2026-11-27):

| Parallel robots | Per iteration | Of which simulation (collection) | Peak GPU memory | GPU utilization |
|---|---|---|---|---|
| 64 | 1.7–1.9 s | — | — | — |
| **4096** | **3.6 s** | 3.3 s | **6.7 GB** (includes ~1.7 GB used by the Windows desktop) | 75% |

- One iteration = 4096 robots × 24 steps = **98,304 steps**, about **27k steps per second**.
- 90% of the time is **simulation**; the neural network part is small. A bigger GPU mostly makes the simulation faster.
- **Conclusion: the full scale (4096, same as upstream) runs on an 8 GB laptop; no rented GPU needed.** 2000 iterations take about 2 hours.

PS: the Windows desktop shares this GPU while training. If memory gets tight, close video tabs, games and the like.

## 7. Before training (laptop)

Same as in the Lerobot project:

- **Plugged in**: on battery the GPU throttles.
- **No automatic sleep**: Windows Settings → System → Power → "When plugged in, put my device to sleep after" → Never. Sleep pauses training.
- **Airflow**: hours at full load; keep the intake under the laptop clear.

## 8. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `uv sync` fails with `failed to create directory ~/.local/share/uv/python: Permission denied` | `~/.local` is owned by root (something was once installed with sudo) | `scripts/env.sh` points `UV_PYTHON_INSTALL_DIR` to `~/projects/microduck_ws/.uv-python`; to fix it for good run `sudo chown -R $USER:$USER ~/.local` once |
| the first `uv sync` times out halfway | uv's default timeout is 30 s; CUDA wheels are huge | `env.sh` sets `UV_HTTP_TIMEOUT=600` |
| training asks for a wandb login at start | the default logger is wandb | the scripts pass `--agent.logger tensorboard`; no account needed |
| running `wsl ...` from Windows Git Bash turns paths into `D:/Git/home/...` and drops `$variables` | Git Bash rewrites arguments that look like Linux paths | call `wsl` from **PowerShell**, or enter `wsl` first and run commands inside |
| `bash: $'\r': command not found` | the `.sh` file has Windows line endings (CRLF) | `.gitattributes` makes `*.sh` LF; switch CRLF to LF in the editor's status bar |

## 9. Routine at the start of every session

```powershell
wsl -d Learning
```

Then inside:

```bash
cd /mnt/d/桌面/Microduck
nvidia-smi                                   # is the GPU idle?
bash scripts/train_ppo.sh velocity --resume  # e.g. continue the last PPO run
```
