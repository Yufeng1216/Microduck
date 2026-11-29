"""Registers the Microduck tracking task on mjlab 1.6: ``Mjlab-Tracking-Flat-Microduck``.

Import this module before mjlab's train / play / evaluation code looks the task up.
"""

from __future__ import annotations

from mjlab.tasks.registry import list_tasks, register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from microduck_bench.tracking import (
  microduck_tracking_env_cfg,
  microduck_tracking_ppo_runner_cfg,
)

TASK = "Mjlab-Tracking-Flat-Microduck"

if TASK not in list_tasks():
  register_mjlab_task(
    task_id=TASK,
    env_cfg=microduck_tracking_env_cfg(),
    play_env_cfg=microduck_tracking_env_cfg(play=True),
    rl_cfg=microduck_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
  )
