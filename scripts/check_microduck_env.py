"""Build a Microduck tracking env on mjlab 1.6 and step it, without training.

Catches config mistakes in seconds instead of after a training run's start-up.
Holds the reference joint targets (zero actions with use_default_offset are the home
pose), so a correctly built robot should stay standing.

    PYTHONPATH=src:third_party python scripts/check_microduck_env.py TASK MOTION_FILE
"""

import sys

import torch

import microduck_bench.supermimic_task  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

task, motion_file = sys.argv[1], sys.argv[2]
play = len(sys.argv) > 3 and sys.argv[3] == "play"  # play: no start-state randomization, no pushes
cfg = load_env_cfg(task, play=play)
cfg.scene.num_envs = 8
cfg.commands["motion"].motion_file = motion_file
env = ManagerBasedRlEnv(cfg, device="cuda" if torch.cuda.is_available() else "cpu")
robot = env.scene["robot"]
print(f"joints {robot.num_joints}: {robot.joint_names}")
print(f"actions: {env.action_manager.total_action_dim}")
for name, dims in env.observation_manager.group_obs_dim.items():
  print(f"obs group {name}: {dims}")

obs, _ = env.reset()
z0 = robot.data.root_link_pos_w[:, 2].clone()
tm = env.termination_manager
counts = {name: 0 for name in tm.active_terms}
dones = 0
for _ in range(150):  # 3 s at 50 Hz
  obs, rew, term, trunc, extras = env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
  dones += int(term.sum())
  for name in counts:
    counts[name] += int(tm.get_term(name).sum())
z = robot.data.root_link_pos_w[:, 2]
print(f"root height start {z0.mean():.4f} m, after 3 s {z.mean():.4f} m (min {z.min():.4f})")
print(f"fall terminations in 3 s across {env.num_envs} envs: {dones}  by term: {counts}")
print(f"last reward mean {rew.mean():.3f}")
env.close()
