"""Evaluate a trained PPO tracking policy clip by clip (docs/07).

On mjlab 1.6 with the ported BAM:
  - play-mode env: no pushes, no randomized start state, no observation noise;
    the startup domain randomization (foot friction, CoM, encoder bias, battery)
    is drawn once with a fixed seed, so every evaluated policy faces the same ducks;
  - every clip of the motion library, REPEATS ducks each, starting exactly at the
    clip's first frame and running to its last;
  - a duck that falls (the task's anchor_pos / anchor_ori terminations) stops
    counting: the clip counts as failed, its errors are averaged up to the fall.

    PYTHONPATH=src:third_party python scripts/evaluate.py RUN_DIR/model_29999.pt OUT.json
"""

from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import microduck_bench.tasks  # noqa: F401  (registers the task)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from microduck_bench.tasks import TASK

REPEATS = 4
SEED = 0
METRICS = ("error_body_pos", "error_joint_pos", "error_anchor_pos", "error_anchor_rot")
STATE = ("root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel")
MOTIONS = os.environ.get("MOTIONS", str(Path.home() / "projects/microduck_ws/data/motions/*.npz"))
WS = Path(os.environ.get("MICRODUCK_WS", Path.home() / "projects/microduck_ws"))


def shown_path(path: str) -> str:
  """The checkpoint path as written to results/*.json: relative to the workspace, so the
  committed results don't carry this machine's home folder (user name)."""
  p = Path(path).expanduser().resolve()
  return str(p.relative_to(WS.resolve())) if p.is_relative_to(WS.resolve()) else p.name


def make_env(task: str, n: int, device: str, tweak=None):
  cfg = load_env_cfg(task, play=True)
  if tweak is not None:  # robustness.py: change the env config (pushes, friction, ...)
    tweak(cfg)
  cfg.scene.num_envs = n
  cfg.seed = SEED
  files = sorted(glob.glob(os.path.expanduser(MOTIONS)))
  cfg.commands["motion"].motion_file = files
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  return RslRlVecEnvWrapper(env), [Path(f).stem for f in files]


def ppo_policy(wrapped, checkpoint: str, device: str):
  agent_cfg = load_rl_cfg(TASK)
  runner = load_runner_cls(TASK)(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)
  return lambda obs: policy(obs)


def evaluate(model: str, tweak=None, repeats: int = REPEATS, record: bool = False):
  """Run every clip `repeats` times; return (summary, per_clip[, trajectories]).

  record=True also returns, for the first duck of each clip, per step:
    - its root pose and joint angles after the step (the motion.npz layout, for
      render_motion.py);
    - for sim2sim.py: the full robot state (`state_*`, index 0 = before the first
      step, k+1 = after step k), the actor observation and action of step k, and
      the task's own metrics after step k (`metric_*`)."""
  device = "cuda" if torch.cuda.is_available() else "cpu"
  torch.manual_seed(SEED)
  n_clips = len(glob.glob(os.path.expanduser(MOTIONS)))
  n = n_clips * repeats
  wrapped, names = make_env(TASK, n, device, tweak)
  env = wrapped.unwrapped
  policy = ppo_policy(wrapped, model, device)

  cmd = env.command_manager.get_term("motion")
  ends = cmd.motion.motion_ends.cpu().numpy()
  starts = np.concatenate([[0], ends[:-1]])
  clip_of = torch.arange(n, device=device) % n_clips

  wrapped.reset()
  for c in range(n_clips):  # every duck to the first frame of its clip
    cmd.reset_to_frame(torch.nonzero(clip_of == c).flatten(), int(starts[c]))
  # reset_to_frame only writes the state: refresh what is derived from it, then compute
  # the first observation again (get_observations() would return the one cached by
  # reset(), from before the ducks were moved to their clips).
  env.sim.forward()
  cmd.update_relative_body_poses()
  obs = wrapped._to_tensordict(env.observation_manager.compute(update_history=True))

  robot = env.scene["robot"]
  traj: dict[str, list] = {k: [] for k in (
    "root_pos_w", "root_quat_w", "joint_pos", "obs", "action",
    *(f"state_{s}" for s in STATE), *(f"metric_{m}" for m in METRICS))}

  def record_state() -> None:  # envs 0..n_clips-1 are the first duck of each clip
    d = robot.data
    values = {"root_pos": d.root_link_pos_w - env.scene.env_origins, "root_quat": d.root_link_quat_w,
              "root_lin_vel": d.root_link_lin_vel_w, "root_ang_vel": d.root_link_ang_vel_w,
              "joint_pos": d.joint_pos, "joint_vel": d.joint_vel}
    for s in STATE:
      traj[f"state_{s}"].append(values[s][:n_clips].cpu().numpy())

  steps = int((ends - starts).min()) - 1
  active = torch.ones(n, dtype=torch.bool, device=device)
  fell_at = torch.full((n,), -1, dtype=torch.long, device=device)
  sums = {m: torch.zeros(n, device=device) for m in METRICS}
  counts = torch.zeros(n, device=device)
  if record:
    record_state()
  with torch.no_grad():
    for k in range(steps):
      action = policy(obs)
      if record:
        actor_obs = obs["actor"] if hasattr(obs, "keys") else obs
        traj["obs"].append(actor_obs[:n_clips].cpu().numpy())
        traj["action"].append(action[:n_clips].cpu().numpy())
      obs, _, _, _ = wrapped.step(action)
      fell = env.termination_manager.terminated & active
      fell_at[fell] = k
      active &= ~fell
      for m in METRICS:  # errors after this step, only for ducks still up
        sums[m] += torch.where(active, cmd.metrics[m], 0.0)
      counts += active.float()
      if record:
        traj["root_pos_w"].append((robot.data.root_link_pos_w[:n_clips] - env.scene.env_origins[:n_clips]).cpu().numpy())
        traj["root_quat_w"].append(robot.data.root_link_quat_w[:n_clips].cpu().numpy())
        traj["joint_pos"].append(robot.data.joint_pos[:n_clips].cpu().numpy())
        record_state()
        for m in METRICS:
          traj[f"metric_{m}"].append(cmd.metrics[m][:n_clips].cpu().numpy())

  mean = {m: (sums[m] / counts.clamp(min=1)).cpu().numpy() for m in METRICS}
  ok = (fell_at < 0).cpu().numpy()
  survived = np.where(ok, steps, fell_at.cpu().numpy()) / 50.0  # seconds
  clip_ids = clip_of.cpu().numpy()
  per_clip = []
  for c in range(n_clips):
    sel = clip_ids == c
    per_clip.append({
      "clip": names[c], "success": float(ok[sel].mean()), "survived_s": float(survived[sel].mean()),
      **{m: float(mean[m][sel].mean()) for m in METRICS},
    })
  summary = {
    "model": shown_path(model), "clips": n_clips, "repeats": repeats, "seconds": steps / 50.0,
    "success": float(ok.mean()), "survived_s": float(survived.mean()),
    **{m: float(mean[m].mean()) for m in METRICS},
  }
  env.close()
  if not record:
    return summary, per_clip
  trajs = {
    names[c]: {
      **{key: np.stack(values)[:, c] for key, values in traj.items()},
      "joint_names": np.array(robot.joint_names), "fps": np.array(50.0), "fell_at": int(fell_at[c]),
    }
    for c in range(n_clips)
  }
  return summary, per_clip, trajs


def main() -> None:
  model, out = sys.argv[1], Path(sys.argv[2])
  summary, per_clip = evaluate(model)
  out.write_text(json.dumps({"summary": summary, "per_clip": per_clip}, indent=2))
  print(f"{'clip':<24} {'success':>7} {'alive s':>7} {'body mm':>8} {'joint rad':>9} {'root m':>7}")
  for r in per_clip:
    print(f"{r['clip']:<24} {r['success']:>7.0%} {r['survived_s']:>7.1f} {r['error_body_pos'] * 1000:>8.1f} {r['error_joint_pos']:>9.3f} {r['error_anchor_pos']:>7.3f}")
  s = summary
  print(f"{'ALL':<24} {s['success']:>7.0%} {s['survived_s']:>7.1f} {s['error_body_pos'] * 1000:>8.1f} {s['error_joint_pos']:>9.3f} {s['error_anchor_pos']:>7.3f}")
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
