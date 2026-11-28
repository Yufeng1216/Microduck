"""Registers the Microduck tasks on mjlab 1.6.

- ``Mjlab-Tracking-Flat-Microduck``: the tracking task, trained with PPO (rsl_rl).
- ``SuperMimic-GenCoord-Microduck``: the same task with SuperMimic's observation
  groups, trained with SuperMimic.

The SuperMimic part repeats ``gencoord_env_cfg`` in supermimic/tasks/env_cfgs.py
(pinned commit in scripts/env.sh), which is hard-wired to G1, on the Microduck task.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.registry import list_tasks, register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  _sensor_actor_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)

from microduck_bench.tracking import (
  ROOT_BODY,
  microduck_tracking_env_cfg,
  microduck_tracking_ppo_runner_cfg,
)

PPO_TASK = "Mjlab-Tracking-Flat-Microduck"
SUPERMIMIC_TASK = "SuperMimic-GenCoord-Microduck"

# Events SuperMimic keeps (it drops pushes): the three its world model is told about,
# plus the one BAM needs to run at all.
_SUPERMIMIC_EVENTS = {"foot_friction", "base_com", "encoder_bias", "expand_bam_friction_fields"}


def supermimic_microduck_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = microduck_tracking_env_cfg(play=play)
  cfg.commands["motion"].anchor_body_name = ROOT_BODY  # SuperMimic anchors on the root body

  # Actor sees only what the real robot can sense; the goal is a separate group.
  cfg.observations["actor"] = _sensor_actor_group()
  # Full simulator state: what the world model learns to predict.
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["goal"] = _goal_obs_group()

  cfg.events = {k: v for k, v in cfg.events.items() if k in _SUPERMIMIC_EVENTS}
  cfg.rewards["joint_limit"].weight = -2.0  # SuperMimic's value (base task -10)
  cfg.terminations.pop("ee_body_pos", None)  # SuperMimic drops it too
  return cfg


if PPO_TASK not in list_tasks():
  register_mjlab_task(
    task_id=PPO_TASK,
    env_cfg=microduck_tracking_env_cfg(),
    play_env_cfg=microduck_tracking_env_cfg(play=True),
    rl_cfg=microduck_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
  )
if SUPERMIMIC_TASK not in list_tasks():
  register_mjlab_task(
    task_id=SUPERMIMIC_TASK,
    env_cfg=supermimic_microduck_env_cfg(),
    play_env_cfg=supermimic_microduck_env_cfg(play=True),
    rl_cfg=microduck_tracking_ppo_runner_cfg(),  # SuperMimic reuses the base task's rl cfg, as for G1
  )
