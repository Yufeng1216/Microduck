"""Record the motion library: run the PPO walking policy at fixed speed commands and save
every frame as motion.npz clips (the format mjlab's tracking task and SuperMimic read).

Runs in the microduck_rl environment (mjlab 1.3, original BAM), where the walking policy
was trained. Each command gets REPEATS ducks with different domain randomization
(friction, centre of mass, battery, ...); a clip whose duck falls is dropped.

    cd ~/projects/microduck_ws/microduck_rl
    uv run python /mnt/d/桌面/Microduck/scripts/record_motions.py CHECKPOINT OUT_DIR
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import mjlab.tasks  # noqa: F401  (registers mjlab's tasks)
import mjlab_microduck  # noqa: F401  (registers the Microduck tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-MicroDuck"
FPS = 50  # the policy runs at 50 Hz (0.02 s per env step)
SECONDS = 12  # each clip starts from standing, kick-starts for KICK_S, then holds its command
REPEATS = 2

# (name, forward m/s, sideways m/s, turn rad/s)
COMMANDS = [
  ("stand", 0.0, 0.0, 0.0),
  ("fwd_slow", 0.2, 0.0, 0.0),
  ("fwd", 0.4, 0.0, 0.0),
  ("back_slow", -0.2, 0.0, 0.0),
  ("back", -0.4, 0.0, 0.0),
  ("left", 0.0, 0.3, 0.0),
  ("right", 0.0, -0.3, 0.0),
  ("turn_left", 0.0, 0.0, 1.0),
  ("turn_right", 0.0, 0.0, -1.0),
  ("fwd_turn_left", 0.3, 0.0, 0.5),
  ("fwd_turn_right", 0.3, 0.0, -0.5),
]
# Training ranges of the walking task. From standing still, both the official policy and
# ours ignore small commands (they only start walking near the top of these ranges), but
# once walking they follow small ones too. So every clip starts with KICK_S seconds of the
# same direction scaled out to the range limit, then switches to its own command.
RANGES = (0.4, 0.3, 1.0)
KICK_S = 1.0
LEG_RANGE_MIN = 0.05  # rad; walking clips swing the legs 0.24-0.45 rad, standing ones < 0.03


def make_onnx_policy(path: Path, env: ManagerBasedRlEnv):
  """An exported policy (e.g. Pollen's alpha_walking.onnx): the observation normalizer
  is baked in. Checks that its metadata matches this env before using it."""
  import onnx
  import onnxruntime as ort

  meta = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
  terms = list(env.observation_manager.active_terms["actor"])
  expected = meta["observation_names"].split(",")
  robot = env.scene["robot"]
  assert terms == expected, f"observation order differs:\n env  {terms}\n onnx {expected}"
  assert list(robot.joint_names) == meta["joint_names"].split(","), "joint order differs"
  default = np.array([float(x) for x in meta["default_joint_pos"].split(",")])
  assert np.allclose(default, robot.data.default_joint_pos[0].cpu().numpy(), atol=1e-3), "default pose differs"
  print(f"[onnx] {path.name}: observation order, joint order and default pose match the env")

  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  name = session.get_inputs()[0].name
  batch = session.get_inputs()[0].shape[0]

  def policy(obs) -> torch.Tensor:
    x = obs["actor"].detach().cpu().numpy().astype(np.float32)
    if batch == 1:  # fixed batch of 1: one duck at a time
      out = np.concatenate([session.run(None, {name: x[i : i + 1]})[0] for i in range(len(x))])
    else:
      out = session.run(None, {name: x})[0]
    return torch.from_numpy(out).to(env.device)

  return policy


def main() -> None:
  checkpoint, out_dir = Path(sys.argv[1]), Path(sys.argv[2]).expanduser()
  out_dir.mkdir(parents=True, exist_ok=True)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  n = len(COMMANDS) * REPEATS

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = n
  # No pushes: a push would end up in the reference motion.
  cfg.events = {k: v for k, v in cfg.events.items() if "push" not in k}
  # Every clip starts at the origin, facing +x, standing still.
  if "reset_base" in cfg.events:
    cfg.events["reset_base"].params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.125, 0.125), "yaw": (0.0, 0.0)}
    cfg.events["reset_base"].params["velocity_range"] = {}
  cfg.episode_length_s = SECONDS + 5.0

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  agent_cfg = load_rl_cfg(TASK)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if checkpoint.suffix == ".onnx":
    policy = make_onnx_policy(checkpoint, env)
  else:
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapped, asdict(agent_cfg), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

  # Fixed commands: replace the commands' resampling so each duck keeps its own.
  target = torch.tensor([c[1:] for c in COMMANDS for _ in range(REPEATS)], dtype=torch.float32, device=device)
  ranges = torch.tensor(RANGES, device=device)
  peak = (target.abs() / ranges).amax(dim=1, keepdim=True)  # how close to the range limit
  kick = torch.where(peak > 0, target / peak.clamp(min=1e-6), target)  # same direction, at the limit
  fixed = kick.clone()  # the command the ducks hold right now
  twist = env.command_manager.get_term("twist")

  def set_twist(env_ids: torch.Tensor) -> None:
    twist.vel_command_b[env_ids] = fixed[env_ids]
    twist.vel_command_w[env_ids] = fixed[env_ids]
    for flag in ("is_heading_env", "is_world_env", "is_forward_env"):
      if hasattr(twist, flag):
        getattr(twist, flag)[env_ids] = False
    twist.is_standing_env[env_ids] = (fixed[env_ids] == 0).all(dim=1)

  resample_twist = set_twist

  twist._resample_command = resample_twist
  for name in ("head_pose", "body_pose"):  # neutral head and body
    term = env.command_manager.get_term(name)

    def resample_zero(env_ids: torch.Tensor, term=term) -> None:
      term._command[env_ids] = 0.0
      if hasattr(term, "_raw"):
        term._raw[env_ids] = 0.0

    term._resample_command = resample_zero

  wrapped.reset()
  obs = wrapped.get_observations()
  robot = env.scene["robot"]
  origins = env.scene.env_origins
  keys = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
  frames = {k: [] for k in keys}
  fell = torch.zeros(n, dtype=torch.bool, device=device)

  def snapshot() -> None:
    d = robot.data
    frames["root_pos_w"].append(d.root_link_pos_w - origins)
    frames["root_quat_w"].append(d.root_link_quat_w.clone())
    frames["root_lin_vel_w"].append(d.root_link_lin_vel_w.clone())
    frames["root_ang_vel_w"].append(d.root_link_ang_vel_w.clone())
    frames["joint_pos"].append(d.joint_pos.clone())
    frames["joint_vel"].append(d.joint_vel.clone())

  snapshot()
  with torch.inference_mode():
    for k in range(FPS * SECONDS - 1):
      if k == int(FPS * KICK_S):  # kick-start over: each duck switches to its own command
        fixed[:] = target
        set_twist(torch.arange(n, device=device))
      obs, _, dones, _ = wrapped.step(policy(obs))
      fell |= dones.bool()
      snapshot()

  data = {k: torch.stack(v, dim=1).cpu().numpy().astype(np.float32) for k, v in frames.items()}  # (n, T, ...)
  joint_names = np.array(robot.joint_names)
  print(f"{'clip':<22} {'cmd vx vy wz':<20} {'mean vx vy (m/s)':<18} {'mean wz':<8} {'height':<7} kept")
  kept = 0
  for i in range(n):
    name, vx, vy, wz = COMMANDS[i // REPEATS]
    clip = f"walk_{name}_{i % REPEATS}"
    # Mean velocity from 2 s on (after the kick-start and the switch), in the heading frame.
    sl = slice(2 * FPS, None)
    q = data["root_quat_w"][i, sl]
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    v = data["root_lin_vel_w"][i, sl]
    vxb = np.cos(yaw) * v[:, 0] + np.sin(yaw) * v[:, 1]
    vyb = -np.sin(yaw) * v[:, 0] + np.cos(yaw) * v[:, 1]
    wzm = data["root_ang_vel_w"][i, sl, 2].mean()
    h = data["root_pos_w"][i, sl, 2].mean()
    # A walking clip whose legs hardly move is a duck that ignored its command (it
    # happens for turning in place): it would only duplicate the standing clips.
    legs = [j for j, jn in enumerate(joint_names) if any(s in jn for s in ("hip", "knee", "ankle"))]
    leg_range = np.ptp(data["joint_pos"][i, sl][:, legs], axis=0).mean()
    walking = (vx, vy, wz) != (0.0, 0.0, 0.0)
    ok = not bool(fell[i]) and not (walking and leg_range < LEG_RANGE_MIN)
    why = "yes" if ok else ("NO (fell)" if fell[i] else f"NO (legs still: {leg_range:.3f} rad)")
    print(f"{clip:<22} {vx:+.2f} {vy:+.2f} {wz:+.2f}     {vxb.mean():+.3f} {vyb.mean():+.3f}     {wzm:+.3f}   {h:.3f}   {why}")
    if not ok:
      continue
    np.savez(out_dir / f"{clip}.npz", **{k: data[k][i] for k in keys}, joint_names=joint_names, fps=np.array(FPS, dtype=np.float32))
    kept += 1
  print(f"saved {kept}/{n} clips of {SECONDS} s to {out_dir}")
  env.close()


if __name__ == "__main__":
  main()
