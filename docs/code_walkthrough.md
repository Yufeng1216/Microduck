# Code walkthrough: from setup to sim2sim

**English** · [简体中文](code_walkthrough.zh-CN.md)

This page goes through every script in the repo **in the order the project went**: what problem it solves, what each piece of code does, why it is written that way, and what the mjlab / BAM code it calls does inside.

Division of labor with the other tutorials: `00`–`07` say **how to run things and what came out**; this page says **what the code does**. Python / bash syntax is explained the first time it appears (marked 📘).

| Stage | Script | In one line |
|---|---|---|
| 0 setup | [`env.sh`](#1-scriptsenvsh) | paths and settings shared by every script |
| 0 setup | [`setup.sh`](#2-scriptssetupsh) | clone the two upstream repos at fixed commits, install both environments |
| 2 walking | [`train_ppo.sh`, `bench.sh`](#3-scriptstrain_pposh-and-benchsh) | walking-baseline presets and resume; speed test |
| 3 BAM | [`third_party/bam/`, `bam_port/*`](#4-third_partybam-and-scriptsbam_port) | which lines the port changed; how it is compared with the original |
| 4 task | [`robot.py`](#5-srcmicroduck_benchrobotpy) | the duck + BAM servo config |
| 4 task | [`tracking.py`](#6-srcmicroduck_benchtrackingpy) | G1's tracking task turned into the duck's |
| 4 task | [`tasks.py`, `train_ppo_tracking.*`](#7-taskspy-and-train_ppo_tracking) | register the task; the training entry point |
| 4 task | [`make_test_motion.py`, `check_microduck_env.py`](#8-make_test_motionpy-and-check_microduck_envpy) | a test motion; check the env without training |
| 5 motions | [`record_motions.py`](#9-scriptsrecord_motionspy) | record 21 reference clips with a walking policy |
| 7 evaluation | [`evaluate.py`](#10-scriptsevaluatepy) | clip-by-clip scores, recording trajectories on the way |
| 7 evaluation | [`robustness.py`](#11-scriptsrobustnesspy) | turn one disturbance up and evaluate again |
| 7 evaluation | [`render_motion.py`, `render_policy.py`, `make_hero.py`](#12-rendering-render_motionpy-render_policypy-make_heropy) | GIFs and the cover |
| 6 training | [`plot_training.py`](#13-scriptsplot_trainingpy) | stitch three log folders into training curves |
| 7 sim2sim | [`sim2sim_gpu.py`, `sim2sim.py`](#14-sim2sim_gpupy-and-sim2simpy) | the same policy in another simulator |
| internals | [what mjlab does inside](#15-mjlab-internals-one-envstep-and-motioncommand) | the order of one `env.step`, MotionCommand |

---

## 1. `scripts/env.sh`

**Problem:** a dozen scripts all need to know "where are the upstream repos, where is this repo, which Python to use". Writing it in every script means changing ten places for one change.

```bash
export MICRODUCK_WS="${MICRODUCK_WS:-$HOME/projects/microduck_ws}"
export MICRODUCK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY16="$MICRODUCK_WS/mjlab_research/.venv/bin/python"
export MICRODUCK_RUNS="$MICRODUCK_WS/runs"
```

- 📘 `export NAME=value` sets an **environment variable**: the current shell and every program it starts (Python, for example) can read it.
- 📘 `${VAR:-default}`: use the default if the variable isn't set. So to put the workspace somewhere else, `export MICRODUCK_WS=...` before running; no script changes.
- 📘 `$(command)` runs a command and uses its output as a string. `${BASH_SOURCE[0]}` is this file's own path, `dirname` gives its folder (`scripts/`), `/..` goes one up: the repo root. -> `MICRODUCK_REPO` is right whichever folder you run from.
- `PY16`: the Python of the mjlab 1.6 environment. Called directly instead of through `uv run`; why: chapter 0 §5.

```bash
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$MICRODUCK_WS/.uv-python}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export PIN_MICRODUCK_RL="0daab160..."
```

- `PATH`: uv lives in `~/.local/bin`. When a script is started from Windows with `wsl -- bash script.sh`, bash doesn't read the login config, that folder isn't on `PATH`, and you get `uv: command not found`.
- The next two lines are the two pitfalls of chapter 0 §9 (`~/.local` owned by root, download timeout).
- `PIN_*`: the fixed upstream commits, used by `setup.sh`.

📘 Every other script starts with `source "$(dirname "${BASH_SOURCE[0]}")/env.sh"`. `source` runs another script **in the current** shell, so what it `export`s stays set here; `bash env.sh` would run it in a child process whose variables vanish when it ends.

---

## 2. `scripts/setup.sh`

```bash
set -euo pipefail
command -v uv >/dev/null || { echo "uv not found: ..."; exit 1; }
```

- 📘 `set -euo pipefail`: bash's "safe mode". `-e` stop on any failed command; `-u` error on undefined variables; `-o pipefail` a pipe `a | b` fails if any part fails.
- 📘 `A || B`: run B only if A fails. `command -v uv` fails when uv isn't found -> print a hint and exit. `>/dev/null` throws the output away.

```bash
clone_at() {  # clone_at <dir> <url> <commit>
  local dir=$1 url=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then git clone "$url" "$dir"; fi
  git -C "$dir" fetch --quiet origin
  git -C "$dir" checkout --quiet "$commit"
}
```

- 📘 bash function arguments are `$1`, `$2`, ...; `local` keeps a variable inside the function.
- 📘 `[ ! -d path ]` is true when the path is **not** a folder. -> an existing clone isn't downloaded again, so the script **can be re-run**.
- `git -C folder` runs git in that folder without `cd`.
- `checkout <commit>` switches to the pinned version (why pin: chapter 0 §4).

```bash
(cd microduck_rl && uv sync)
(cd mjlab_research && uv sync --extra cu130)
```

📘 `( ... )` runs in a **subshell**: the `cd` inside doesn't affect the outside, and afterwards we're back where we were. `--extra cu130` installs the CUDA 13 PyTorch (an optional dependency defined in mjlab_research's `pyproject.toml`).

---

## 3. `scripts/train_ppo.sh` and `bench.sh`

**Problem:** the walking-baseline command is long, and resuming means finding the newest run, its highest checkpoint, and how many iterations are left.

### Presets

```bash
PRESET=${1:?usage: train_ppo.sh <smoke|velocity> [--resume] [extra train args]}
shift
case "$PRESET" in
  smoke)    ENVS=64;   ITERS=5;    NAME=smoke ;;
  velocity) ENVS=4096; ITERS=2000; NAME=ppo_velocity_baseline ;;
esac
```

- 📘 `${1:?hint}`: if the first argument is missing, print the hint and exit. `shift` moves all arguments one to the left (the old `$2` becomes `$1`).
- 📘 `case ... in pattern) commands ;; esac`: bash's switch.

### Resume

```bash
RUN=$(ls -d logs/rsl_rl/velocity/*_"$NAME" | sort | tail -1)
CKPT=$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
LEFT=$((ITERS - CKPT))
ARGS[3]=$LEFT
ARGS+=(--agent.load-run "$(basename "$RUN")" --agent.load-checkpoint "model_$CKPT.pt" --agent.resume True)
```

Logic:
1). Folder names start with the time (`2026-11-27_19-59-34_...`), so `sort | tail -1` gives the newest.
2). `sed 's/.*model_\([0-9]*\)\.pt/\1/'` turns `.../model_1750.pt` into `1750` with a regex; `sort -n` sorts numerically (without `-n`, `750` would come after `1750`).
3). 📘 `$((...))` is bash integer arithmetic. Iterations left = target − done, because on resume rsl_rl's `max-iterations` means "this many more" (chapter 2 §4).
4). 📘 `ARGS=(...)` is an array; `ARGS[3]=...` replaces the 4th element (the number after `--agent.max-iterations`); `ARGS+=(...)` appends.

```bash
uv run train "$TASK" "${ARGS[@]}" "$@" 2>&1 | tee "$LOG"
```

- 📘 `"${ARGS[@]}"` expands the array into separate arguments; `"$@"` is whatever else the user passed, forwarded unchanged.
- 📘 `2>&1 | tee file`: merge the error output in, show it on screen and save it to the log at the same time.

### `bench.sh`

```bash
( while true; do
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$GPU"
    sleep 3
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
```

- 📘 The trailing `&` runs the loop in the **background** while training runs in the foreground; `$!` is the background process's id.
- 📘 `trap 'command' EXIT`: run this command whenever the script ends, normally or on error -> the background memory logger is always stopped.
- At the end, `sort -t, -k1 -n | tail -1` sorts by the first column (memory) and keeps the largest row: the peak.

---

## 4. `third_party/bam/` and `scripts/bam_port/`

Why port and which 3 things changed: chapter 3. Here, the code.

### The key change: no state changes on reset

In `BamActuator.compute()` (`third_party/bam/mjlab.py`), mjlab 1.6 calls `compute()` right after some ducks are reset, with `cmd.reset_env_ids` not empty. The port **only computes the torque** on that call and skips the two side effects: writing friction into MuJoCo and remembering this step's torque.

PS: every change has a line in `third_party/bam/README.md`, and the changed files are marked `Modified 2026 by ...` at the top. Apache-2.0 requires stating changes in modified files.

### `rollout_pendulum.py`: the same inputs on both sides

```python
cases = [
    # (mass kg, length m, firmware kp, vin V, goal(t), torque_enable(t))
    (0.20, 0.10, 400, 7.4, 1.0 * np.sin(2 * np.pi * 0.5 * t), np.ones(STEPS, bool)),
    ...
    (0.50, 0.15, 400, 7.4, np.full(STEPS, 1.5), t < 2.0),   # power off after 2 s
]
sim = Simulator(motor_name="xl330", model="m6")
pos, vel, ctrl = sim.rollout_logs(make_logs())
```

- 📘 `np.sin(2 * np.pi * f * t)`: `t` is an array and numpy computes every element, giving the whole sine trajectory without a loop.
- 📘 `t < 2.0` gives a boolean array: `True` for the first 2 s (powered), `False` after.
- `Simulator` is BAM's own pendulum test bench. In the original environment `import bam` finds the original; with `PYTHONPATH=third_party` it finds our port. **The same script runs once in each environment** with identical inputs, so any difference comes from the port.

### `compare.py`

```python
d = {k: np.abs(a[k][i] - b[k][i]).max() for k in units}
```

📘 A **dict comprehension**: builds `{"pos": ..., "vel": ..., "ctrl": ...}` in one line, each value the largest absolute difference.

### `check_reset_path.py`

```python
fl_before = sim.model.dof_frictionloss[:, act._dof_ids].clone()
entity.reset(env_ids)
act.reset(env_ids)
entity.write_data_to_sim(env_ids=env_ids)   # the 1.6 reset path -> compute(reset_env_ids=[1])
ok_fl = torch.equal(fl_before[others], fl_after[others])
```

- Reset only duck 1, go through 1.6's reset path, then check that the friction and sag state of ducks 0, 2, 3 **didn't change by a single value** (`torch.equal` means exactly equal, not "close").
- 📘 `.clone()` makes a copy. Without it, `fl_before` and `fl_after` would point at the same GPU memory, change together, and the comparison would mean nothing.

---

## 5. `src/microduck_bench/robot.py`

**Problem:** microduck_rl has the duck's config (`MICRODUCK_WALK_ROBOT_CFG`), but it is written for mjlab 1.3 and can't be imported in 1.6.

```python
MICRODUCK_WALK_XML = _WS / "microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml"

def get_walk_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))
```

- The XML is read straight from the upstream repo, not copied -> both sides simulate the same duck; and the model files are CC BY-NC-SA and can't be in this repo anyway.
- 📘 `Path / "sub/path"`: `pathlib` joins paths with `/`.
- `MjSpec`: MuJoCo's "editable model". mjlab takes the spec, edits it from the config (collisions, actuators, ...), and only then compiles the `MjModel` that is actually simulated.

```python
HOME_FRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.125),
  joint_pos={r".*left_hip_roll.*": -0.0873, r".*right_hip_roll.*": 0.0873, ...},
)
```

The standing pose, copied from microduck_rl's `HOME_FRAME`. 📘 `r"..."` is a **raw string**: backslashes aren't escapes, handy for regexes. The keys here are regexes; `.*` means "any characters, any number of them".

```python
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1, conaffinity=1,
  condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot_collision$": 1, ".*": 0},
  friction={r"^(left|right)_foot_collision$": (1.0,)},
)
```

- Only geoms named `..._collision` collide, which here means the two soles. Soles get `condim=3` (contact with friction) and `priority=1` (against the floor, the sole's friction parameters win).
- PS: `CollisionCfg` defaults to `disable_other_geoms=True`: **every geom not matched gets collisions turned off**. Sim2sim has to reproduce this on the CPU (§14).
- 1.6 requires `contype` and `conaffinity`; 1.3 defaulted them to 1 (the pitfall in chapter 4 §7).

```python
BAM_ACTUATOR = BamActuatorCfg(
  motor_name="xl330", model="m6",
  target_names_expr=(r"^(?!passive_).*",),
  kp_fw=200.0, vin_range=(6.5, 8.2), vin_drop_gain_range=(0.0, 0.2), vin_min=6.0,
  delay_min_lag=3, delay_max_lag=6,
)
```

- 📘 `(?!passive_)` is a regex "negative lookahead": every joint whose name does **not** start with `passive_` gets BAM.
- `vin_range`, `vin_drop_gain_range`, `delay_*`: domain-randomization ranges; each duck draws its own value at startup (chapter 4 §2.2).

---

## 6. `src/microduck_bench/tracking.py`

**Problem:** mjlab ships G1's tracking-task config (`make_tracking_env_cfg()`); we want to turn it into the duck's, not write one from scratch.

### Idea: take G1's, then change one thing at a time

```python
def microduck_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_microduck_robot_cfg()}
  cfg.rewards.pop("self_collisions", None)
```

- `cfg` is one big config object: scene, observations, actions, rewards, terminations, events (domain randomization, pushes), ...
- 📘 `dict.pop(key, None)` removes the key, and doesn't fail if it isn't there.

```python
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = {".*": float(os.environ.get("MICRODUCK_ACTION_SCALE", "1.0"))}
```

- 📘 `assert condition` stops with an error right away if the condition is false. Here it also tells the reader (and the editor) what type `action` is.
- Action scale 1.0 (as in microduck_rl): target angle = standing pose + 1.0 × network output. Written as a dict `{".*": value}`; mjlab turns it into one value per joint.
- `os.environ.get(...)` reads an environment variable, `"1.0"` if unset. Real training doesn't set it; it is a switch left over from a control experiment while debugging SuperMimic.

```python
  motion = cfg.commands["motion"]
  motion.anchor_body_name = ROOT_BODY        # "trunk_base"
  motion.body_names = TRACKED_BODIES         # 9 body parts
  motion.pose_range = dict(POSE_RANGE)       # random start position ±1 cm ...
  cfg.rewards["motion_body_pos"].params["std"] = 0.05  # G1 0.3 m
```

Scaling rules (lengths ×0.2, speeds ×0.4): chapter 4 §2.1. The comment after each number gives G1's original.

### An event that does nothing

```python
@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(env, env_ids) -> None:
  """No-op startup event. ..."""
```

- **Problem:** every step BAM writes **each duck's own** friction into `dof_frictionloss`. But MuJoCo Warp shares one set of model parameters across all ducks by default; "one per duck" must be declared, and mjlab only expands the fields some event declares it will change.
- -> So: a startup event with an empty body, whose decorator declares "I change these two fields", so mjlab expands them. microduck_rl does the same.
- 📘 `@decorator` above a function means `function = decorator(function)`. This decorator just tags the function with the fields it needs.

### Play mode

```python
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion.pose_range = {}
    motion.sampling_mode = "start"
```

Play mode is the evaluation setting: no episode time limit, no observation noise, no pushes, no random start, start at the beginning of a motion. Chapter 7 §1's rules are built on it.

### PPO settings

```python
def microduck_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True, ...),
    algorithm=RslRlPpoAlgorithmCfg(clip_param=0.2, entropy_coef=0.005, learning_rate=1.0e-3, ...),
    save_interval=500, num_steps_per_env=24, max_iterations=30_000,
  )
```

Exactly mjlab's G1 tracking settings; what each parameter means: chapter 1 §5. 📘 `30_000`: underscores in numbers are just for reading, it equals `30000`.

---

## 7. `tasks.py` and `train_ppo_tracking.*`

**Problem:** mjlab's training script looks tasks up **by name** (`Mjlab-Tracking-Flat-Microduck`), so our task has to be registered in its task table first.

```python
if TASK not in list_tasks():
  register_mjlab_task(
    task_id=TASK,
    env_cfg=microduck_tracking_env_cfg(),
    play_env_cfg=microduck_tracking_env_cfg(play=True),
    rl_cfg=microduck_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
  )
```

- The training config and the play config are registered together; `runner_cls` is the tracking-specific PPO runner (it also exports ONNX when saving).
- `if TASK not in list_tasks()`: importing twice in one process doesn't register twice and fail.

```python
import microduck_bench.tasks  # noqa: F401  (registers the task)
from mjlab.scripts.train import main
```

That's all of `train_ppo_tracking.py`: **import our task first (registering it is the import's side effect)**, then call mjlab's own training entry point. 📘 `# noqa: F401` tells the linter "this import looks unused, but it is on purpose".

`train_ppo_tracking.sh` has the same structure as `train_ppo.sh` (presets + resume), plus three things:
- `export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party..."`: so Python finds `microduck_bench` and the ported `bam` (chapter 3 §2).
- `--env.commands.motion.motion-file "$MOTIONS"`: the motion library, `data/motions/*.npz` by default.
- `--log-root "$MICRODUCK_RUNS/rsl_rl"`: training output goes to `runs/`.

---

## 8. `make_test_motion.py` and `check_microduck_env.py`

### Test motion: stand and nod

```python
data.qpos[:3] = (0.0, 0.0, 0.3)
...
mujoco.mj_forward(model, data)
for g in feet:
  centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
  local = centre + signs * half
  world = data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T
  lows.append(world[:, 2].min())
root_z = 0.3 - min(lows)
```

**Problem:** how high is the body above the floor in the standing pose? The XML doesn't say.
Method: put the body at 0.3 m with the legs in the standing pose, `mj_forward` computes where every part is; take the lowest of the 8 corners of the two soles' bounding boxes (aabb); body height = 0.3 − that corner's height -> the soles just touch the floor (0.1189 m).

- 📘 `signs` is an 8×3 matrix of ±1; `centre + signs * half` gives all 8 corners at once (numpy **broadcasting**: arrays of different shapes are lined up automatically by rule).
- 📘 `@` is matrix multiplication: local coordinates to world coordinates.

```python
nod = 0.25 * np.sin(2 * np.pi * 0.25 * t)
joint_pos[:, names.index("head_pitch")] += nod
joint_vel = np.gradient(joint_pos, 1 / FPS, axis=0)
```

Head ±0.25 rad, 4 s per cycle. Joint velocities are the numerical time derivative from `np.gradient`.

### Check before training

```python
obs, _ = env.reset()
for _ in range(150):  # 3 s
  obs, rew, term, trunc, extras = env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
  for name in counts:
    counts[name] += int(tm.get_term(name).sum())
```

- All-zero actions for 3 s, counting how often each termination fires. Config mistakes (joint names, observation sizes, collisions, ...) show up in seconds instead of after a training run's minutes of start-up.
- The duck falls, and that's expected (chapter 4 §6).

---

## 9. `scripts/record_motions.py`

**Problem:** let a walking policy walk 12 s at a fixed velocity command and save every frame. But the walking task **resamples its command randomly every few seconds**.

### Check an ONNX policy before using it

```python
meta = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
assert terms == meta["observation_names"].split(","), ...
assert list(robot.joint_names) == meta["joint_names"].split(","), "joint order differs"
```

The ONNX file stores the observation order, joint order and standing pose it was exported with. **One item out of order and the policy sees garbage**, with no error, just weird walking -> so check each one first and stop if anything differs.

### Replace the command's resampling

```python
def set_twist(env_ids: torch.Tensor) -> None:
  twist.vel_command_b[env_ids] = fixed[env_ids]
  ...
twist._resample_command = set_twist
```

- mjlab's command calls `_resample_command` every so often to pick a new random one. We **swap that method for our own function**: when the time comes, it just sets the fixed command again. This is called a monkey patch (replacing a function in someone else's code at runtime), with no upstream edits.
- 📘 `tensor[env_ids] = value` changes only those ducks' rows.

### The kick-start

```python
peak = (target.abs() / ranges).amax(dim=1, keepdim=True)
kick = torch.where(peak > 0, target / peak.clamp(min=1e-6), target)
...
if k == int(FPS * KICK_S):
  fixed[:] = target
```

- `target / ranges` says how close each component is to the top of the training range; `amax` takes the largest. `target / peak` is "same direction, scaled until it just hits the limit".
- 📘 `torch.where(cond, A, B)` picks element by element: A where true, B otherwise. A standing command (all zeros) has `peak` 0 and stays as it is, no division by 0.
- `kick` for the first second, then the clip's own command (why: chapter 5 §4.1).

### Filter before saving

```python
leg_range = np.ptp(data["joint_pos"][i, sl][:, legs], axis=0).mean()
ok = not bool(fell[i]) and not (walking and leg_range < LEG_RANGE_MIN)
np.savez(out_dir / f"{clip}.npz", **{k: data[k][i] for k in keys}, joint_names=joint_names, fps=...)
```

- 📘 `np.ptp` (peak to peak) = max − min: how far each leg joint swung in this clip.
- Clips that fell, or have a walking command but barely moving legs, aren't saved (chapter 5 §4.2).
- 📘 `**dict` unpacks a dict into keyword arguments: `np.savez(file, root_pos_w=..., root_quat_w=..., ...)`.

---

## 10. `scripts/evaluate.py`

**Problem:** training logs include random perturbations; we need an exam with fixed rules (rules: chapter 7 §1).

### Build the env

```python
def make_env(task: str, n: int, device: str, tweak=None):
  cfg = load_env_cfg(task, play=True)
  if tweak is not None:
    tweak(cfg)
  cfg.scene.num_envs = n
  cfg.seed = SEED
  cfg.commands["motion"].motion_file = files
```

- `play=True`: §6's play config.
- `tweak`: a "function that edits the config", used by the robustness check and sim2sim to change conditions (§11, §14); `None` normally.
- `cfg.seed = SEED`: a fixed random seed -> the same 84 ducks are drawn at startup every time.

### Every duck to the first frame of its clip

```python
clip_of = torch.arange(n, device=device) % n_clips
wrapped.reset()
for c in range(n_clips):
  cmd.reset_to_frame(torch.nonzero(clip_of == c).flatten(), int(starts[c]))
```

- 84 ducks; duck i does clip `i % 21` -> 4 per clip.
- In mjlab the 21 clips are joined end to end into one long strip; `starts[c]` is where clip c starts in that strip.
- 📘 `torch.nonzero(bool_tensor)` returns every position that is true: the ids of "the 4 ducks doing clip c".

```python
env.sim.forward()
cmd.update_relative_body_poses()
obs = wrapped._to_tensordict(env.observation_manager.compute(update_history=True))
```

Limit: `reset_to_frame` only writes the state into the simulation; it doesn't recompute the observation, and `wrapped.get_observations()` returns the one cached by `reset()`, from before the ducks were moved to frame 1.
-> So first `forward()` (compute part positions etc. from the state), then update the relative poses, then compute the observation again. Sim2sim's check found this bug (§14); it only affected step 0.

### Main loop

```python
for k in range(steps):
  action = policy(obs)
  obs, _, _, _ = wrapped.step(action)
  fell = env.termination_manager.terminated & active
  fell_at[fell] = k
  active &= ~fell
  for m in METRICS:
    sums[m] += torch.where(active, cmd.metrics[m], 0.0)
  counts += active.float()
```

- `terminated` are the ducks that hit a fall-type termination this step (not "time's up").
- 📘 `&` and `~` are "and" and "not" on boolean tensors. `active &= ~fell` removes the fallen from "still in play".
- Errors are added only for ducks still in play; each duck's mean error = sum ÷ steps in play. -> Steps after a fall don't count, which is why chapter 7 says "look at success first".
- 📘 `with torch.no_grad():` evaluation needs no gradients; turning them off saves memory and time.

### Recording trajectories on the way (`record=True`)

```python
traj: dict[str, list] = {k: [] for k in (
  "root_pos_w", "root_quat_w", "joint_pos", "obs", "action",
  *(f"state_{s}" for s in STATE), *(f"metric_{m}" for m in METRICS))}
```

- For the first duck of each clip (ids 0–20), every step records: body pose and joint angles (for GIFs), the full state, the observation the policy saw, the action, and mjlab's errors (for sim2sim's check).
- 📘 `*(... for ...)` unpacks a generator into the enclosing tuple.
- 📘 `def record_state()` is defined inside `evaluate()`: a **closure**. It can use the enclosing `robot`, `traj`, `n_clips` directly, without passing them in.

---

## 11. `scripts/robustness.py`

**Problem:** 12 conditions, each changing one thing, everything else as in §10.

```python
def friction(mu: float):
  def tweak(cfg):
    cfg.events["foot_friction"].params["ranges"] = (mu, mu)
  return tweak

CONDITIONS = (
  ("foot friction", "0.4 (below training)", friction(0.4)),
  ...
)
for group, label, tweak in CONDITIONS:
  summary, _ = evaluate(model, tweak=tweak)
```

- 📘 **A function that returns a function**: `friction(0.4)` returns "a tweak that sets friction to 0.4", which `evaluate()` calls before building the env. One line per condition.
- A range of `(mu, mu)`: lower and upper bound equal, so the random draw is always `mu`.

```python
def pushes(scale: float):
  def tweak(cfg):
    push = load_env_cfg(TASK, play=False).events["push_robot"]
    push.params["velocity_range"] = {k: (lo * scale, hi * scale) for k, (lo, hi) in ...}
    cfg.events["push_robot"] = push
```

Play mode removes pushes entirely (§6), so we take them back from the **training config** and scale them.

```python
def actuator(**changes):
  def tweak(cfg):
    art = cfg.scene.entities["robot"].articulation
    acts = tuple(dataclasses.replace(a, **changes) for a in art.actuators)
    cfg.scene.entities["robot"].articulation = dataclasses.replace(art, actuators=acts)
```

- 📘 `**changes` collects any keyword arguments into a dict: `actuator(delay_min_lag=9, delay_max_lag=9)`.
- 📘 `dataclasses.replace(obj, field=new)` copies a dataclass with only the given fields changed. Config objects may be "frozen" (fields can't be assigned), hence copy + replace.

```python
out.write_text(json.dumps({"model": model, "conditions": rows}, indent=2))  # after each, in case it stops
```

The file is written after every condition -> if the run stops halfway, the finished conditions aren't lost.

---

## 12. Rendering: `render_motion.py`, `render_policy.py`, `make_hero.py`

### `render_motion.py`: kinematic playback

```python
def set_frame(model, data, motion, k: int) -> None:
  data.qpos[:3] = motion["root_pos_w"][k]
  data.qpos[3:7] = motion["root_quat_w"][k]
  for j, name in enumerate(motion["joint_names"]):
    data.qpos[model.jnt_qposadr[model.joint(str(name)).id]] = motion["joint_pos"][k, j]
  mujoco.mj_forward(model, data)
```

- Each frame's pose is just **set** in the model; `mj_forward` computes kinematics only, no physics -> the GIF shows exactly what the file contains.
- 📘 `enumerate(list)` gives index and element together.
- `jnt_qposadr`: where each joint starts in the big `qpos` array. The free joint (the body) takes 7 slots (position 3 + quaternion 4), each hinge joint 1.

```python
frames.append(Image.fromarray(r.render()).quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 * step / fps), loop=0, optimize=True)
```

- A GIF has at most 256 colors. The floor is a checker texture, and the default "dithering" fills it with noise and makes the file huge -> 96 colors, no dithering.
- One frame in 4 (50 fps -> 12.5 fps), with `duration` set from real time -> plays at real speed.

### `render_policy.py`

```python
summary, _, trajs = evaluate(model, repeats=1, record=True)
for clip in clips:
  np.savez(out_dir / f"{clip}.npz", **trajs[clip])
```

Calls `evaluate()` to record each clip's run, saves it in the motion-library format, and hands it to `render_motion.py` -> both rows of GIFs use the same renderer.

### `make_hero.py`

Draws the cover with Pillow, layer by layer: gradient background + grid -> dashed circle -> the duck (a transparent cut-out rendered by `render_motion.py still`) + shadow -> title -> rounded corners. 📘 `Image.alpha_composite(below, above)` stacks two images by transparency.

---

## 13. `scripts/plot_training.py`

**Problem:** the 30k-iteration run is split across three folders (it stopped twice); stitch them into one curve.

```python
for run in sorted(runs.glob("*_ppo_tracking")):
  acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
  acc.Reload()
  for tag in acc.Tags()["scalars"]:
    events = acc.Scalars(tag)[1:]
    data.setdefault(tag, {}).update({e.step: e.value for e in events})
```

- `EventAccumulator`: TensorBoard's own log reader. `size_guidance={"scalars": 0}` means read everything, no subsampling (it keeps only 10k points by default).
- Folder names start with the time, so `sorted` is oldest first; values are stored as `{iteration: value}`, and a later piece's iteration **overwrites** an earlier one -> where pieces overlap, the later one wins.
- `[1:]`: each piece's first iteration is a bogus value (~2 m) and is dropped (chapter 6 §4).
- 📘 `dict.setdefault(key, {})` puts an empty dict in if the key is missing, then returns it.

```python
def smooth(y, n=200):
  k = np.ones(n) / n
  return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")
```

A 200-point moving average: the convolution kernel is 200 values of 1/200. Both ends are padded with the edge value first (`pad ... "edge"`), so the length stays the same and the ends aren't pulled towards 0.

---

## 14. `sim2sim_gpu.py` and `sim2sim.py`

**Problem:** training and evaluation use the same simulator (MuJoCo Warp + ported BAM). Does the policy still work in a different one (standard MuJoCo on the CPU + the original BAM package)? Results: chapter 7 §5; here, the code.

The hard part is not "make it run" but "**is it running the same thing**": an observation slightly off or a reference one frame late makes the policy worse, with no error. -> So two steps: check first, then run closed loop.

### GPU side: fixed conditions, record everything

```python
VIN, SAG_GAIN, LAG, FOOT_FRICTION = 7.35, 0.1, 4, 1.0

def nominal(cfg) -> None:
  for event in ("encoder_bias", "base_com"):
    cfg.events.pop(event)
  friction(FOOT_FRICTION)(cfg)
  actuator(vin_range=(VIN, VIN), vin_drop_gain_range=(SAG_GAIN, SAG_GAIN),
           delay_min_lag=LAG, delay_max_lag=LAG)(cfg)
```

- To compare two sides, the conditions must be identical -> nothing random, each item at the middle of its training range; encoder bias and center-of-mass offset removed.
- Reuses `robustness.py`'s `friction()` and `actuator()` (§11).
- `evaluate(model, tweak=nominal, repeats=1, record=True)`: one duck per clip (with fixed conditions more ducks would be identical), and everything listed in §10 (state, observation, action, errors) goes into one npz. The conditions are saved in it too, so the CPU side reads the same values instead of having its own copy.

### CPU side: rebuild the training environment by hand

```python
for geom in spec.geoms:
  if geom.name == "floor":
    continue
  if geom.name in ("left_foot_collision", "right_foot_collision"):
    geom.contype, geom.conaffinity, geom.condim, geom.priority = 1, 1, 3, 1
    ...
  else:
    geom.contype, geom.conaffinity = 0, 0
```

As `robot.py`'s `CollisionCfg` (§5): only the two soles collide, everything else is off. The XML also has some `self_collision_only` geoms; **left on, the CPU would get collisions mjlab doesn't have**.

```python
for act in spec.actuators:
  act.set_to_motor()
  act.forcerange = (-force_limit, force_limit)
  ...
  joint.damping = np.zeros((3, 1))
  joint.frictionloss = 0.0
  joint.solref_friction = STIFF_SOLREF_FRICTION
ctrl = MujocoController(bam, act_names, model, data, vin_drop_gain=sag_gain, vin_min=VIN_MIN)
```

- Copied from microduck_rl's official CPU inference script (`scripts/infer_policy.py`): the XML's position actuators become **torque motors** whose torque BAM's `MujocoController` computes; joint damping and friction are zeroed (BAM writes them itself every step).
- `MujocoController.update()` is called once per physics step: read joint angles and velocities -> compute the torque from the target angle and battery voltage, write it to `data.ctrl` -> update this step's friction.

```python
o.timestep, o.integrator, o.cone, o.solver = 0.005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, ...
o.iterations, o.ls_iterations, o.tolerance, o.ls_tolerance, o.impratio = 10, 20, 1e-8, 0.01, 1.0
```

The same physics settings as mjlab's tracking task (`tracking_env_cfg.py` sets timestep, iterations and ls_iterations; the rest are the defaults of mjlab's `MujocoCfg`).

### The reference: our own FK

```python
self.ref = mujoco.MjData(model)  # forward kinematics of the reference
for f in range(n):
  self.ref.qpos[:3] = self.clip["root_pos_w"][f]
  ...
  mujoco.mj_kinematics(self.m, self.ref)
  for i, b in enumerate(BODIES):
    self.ref_pos[f, i] = self.ref.xpos[self.body[b]]
```

mjlab computes the reference body positions by FK (§15). On the CPU a **second `MjData`** (not simulated) gets the reference pose, and `mj_kinematics` gives the 9 parts' positions and orientations. A clip is computed once when loaded.

### Observation: 85 dimensions, matched term by term

```python
pos_b = qmat(rquat).T @ (apos - rpos)
ori_b = qmat(qmul(qconj(rquat), aquat))[:, :2].reshape(-1)
return np.concatenate([
  c["joint_pos"][f], c["joint_vel"][f], pos_b, ori_b,
  imu_lin_vel, imu_ang_vel,
  self.d.qpos[self.qadr] - DEFAULT_POSE, self.d.qvel[self.vadr], self.last_action,
])
```

- `pos_b`: the reference body's position relative to the duck's body, in **the duck's own frame** (multiplying by the transposed rotation matrix = rotating back).
- `ori_b`: the relative orientation's rotation matrix, first two columns only (6 numbers), flattened row by row, as mjlab's `matrix_from_quat(...)[..., :2].reshape(...)`.
- The order must be exactly the training order: `command`(28) -> `motion_anchor_pos_b`(3) -> `motion_anchor_ori_b`(6) -> IMU linear velocity(3) -> angular velocity(3) -> joint angles(14) -> joint velocities(14) -> last action(14).
- 📘 Quaternions are `(w, x, y, z)`, as in MuJoCo and mjlab. `qmul`, `qconj` are plain quaternion product and conjugate; `qmat` uses MuJoCo's `mju_quat2Mat` to get a rotation matrix.

### One step: delay + 4 physics steps + checks + next frame

```python
for _ in range(DECIMATION):
  self.targets.append(target)
  self.ctrl.q_target[:] = self.targets[max(0, len(self.targets) - 1 - self.lag)]
  self.ctrl.update()
  mujoco.mj_step(self.m, self.d)
fell, metrics = self.check()
self.frame += 1
self.update_relative()
```

- Command delay: every physics step stores the current target and uses the one from `lag` steps ago; while the history is too short, the oldest one. That is mjlab's `DelayBuffer` rule.
- Falls and errors are checked at the **current frame first**, **then** the frame advances and `body_pos_relative_w` is updated -> the same order as one mjlab step in §15.

### check: GPU states into the CPU code

```python
duck.set_state(*gpu_state(z, clip, k))
duck.frame = k
duck.last_action = act_gpu[k - 1] if k > 0 else np.zeros(14)
obs = duck.observation()
err = np.abs(obs[i:i + size] - obs_gpu[k, i:i + size]).max()
```

Logic: write the GPU-recorded state of step k into the CPU MuJoCo as it is, compute the observation with the CPU code, and compare it term by term with what mjlab gave the policy. **No physics involved yet**, so they should be identical; any difference means the observation code is wrong. The error metrics and ONNX vs PyTorch outputs are checked the same way.

PS: this step is what found a small bug in `evaluate.py`: the step-0 observation was computed in `reset()`, before the ducks were moved to frame 1. The fix is the `env.sim.forward()` lines in §10.

### run: closed loop on the CPU

```python
for k in range(steps):
  action = sess.run(None, {inp: duck.observation()[None]})[0][0]
  fell, met = duck.step(action)
  if fell:
    fell_at = k
    break
```

- Now the observation comes from the CPU's own simulation and the action from ONNX -> nothing in the loop touches the GPU.
- 📘 `x[None]` adds a leading dimension, `(85,)` -> `(1, 85)`, because the ONNX model takes a batch. `[0][0]`: first output, first item of the batch.
- Every clip from its first frame to its end, same rules as §10; at the end CPU and GPU (same conditions) are printed side by side.

---

## 15. mjlab internals: one `env.step` and MotionCommand

### The order of one `env.step(action)`

```
action -> target angle = standing pose + 1.0 × action
4 times (decimation, 5 ms each):
    BAM: torque from the (delayed) target angle, write friction -> MuJoCo does one physics step
episode counter +1
terminations (did it fall?)   <- at the current reference frame
reward
reset the ducks that fell
command update (MotionCommand): first the error metrics, then reference frame +1
observation                   <- at the new reference frame
```

This order decides "which frame the errors and the observation belong to", and sim2sim reproduces it exactly on the CPU (§14).

### MotionCommand: how the reference is fed to the policy

- In memory the 21 clips are joined end to end into one strip; `time_steps` holds which frame each duck is at, and every step does `time_steps += 1`.
- The positions of the reference's 9 body parts are not stored in the file; they are computed by **forward kinematics** (FK) from the reference body pose and joint angles.
- **`body_pos_relative_w`**: the reference "moved" onto where the duck is now: horizontal position and heading (yaw) follow the duck, height follows the reference. -> The body error (`error_body_pos`) measures "does the pose look the same", whatever the overall drift; the drift is the root error (`error_anchor_pos`).
- In the observation, `command` = this reference frame's 14 joint angles + 14 joint velocities; `motion_anchor_pos_b` / `ori_b` = where the reference body is and which way it faces **in the duck's own frame** -> the policy knows "where to go, how much to turn".
