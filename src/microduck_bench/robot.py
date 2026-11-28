"""Microduck robot for mjlab 1.6, with the BAM XL330 M6 actuator.

Mirrors ``MICRODUCK_WALK_ROBOT_CFG`` in microduck_rl
(``src/mjlab_microduck/robot/microduck_constants.py``, pinned commit in scripts/env.sh),
which is written for mjlab 1.3 and can't be imported here. The model files are read
straight from the microduck_rl checkout, so both methods simulate the same robot.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
from bam.mjlab import BamActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

_WS = Path(os.environ.get("MICRODUCK_WS", Path.home() / "projects" / "microduck_ws"))
MICRODUCK_WALK_XML = _WS / "microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml"

# The 14 actuated joints, in the order the model declares them.
JOINT_NAMES = (
  "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
  "neck_pitch", "head_pitch", "head_yaw", "head_roll",
  "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)


def get_walk_spec() -> mujoco.MjSpec:
  if not MICRODUCK_WALK_XML.exists():
    raise FileNotFoundError(f"{MICRODUCK_WALK_XML} not found: run scripts/setup.sh first")
  return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))


# Standing pose, copied from microduck_rl's HOME_FRAME (the STAND keyframe).
HOME_FRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.125),
  joint_pos={
    r".*hip_yaw.*": 0.0,
    r".*left_hip_roll.*": -0.0873,
    r".*right_hip_roll.*": 0.0873,
    r".*left_hip_pitch.*": -0.4579,
    r".*right_hip_pitch.*": 0.4579,
    r".*left_knee.*": -0.0049,
    r".*right_knee.*": 0.0049,
    r".*left_ankle.*": 0.4530,
    r".*right_ankle.*": -0.4530,
    r".*neck_pitch.*": 0.3491,
    r".*head_pitch.*": 0.3491,
    r".*head_yaw.*": 0.0,
    r".*head_roll.*": 0.0,
  },
  joint_vel={".*": 0.0},
)

# Same as microduck_rl: feet get full friction contacts, the rest condim 1.
# mjlab 1.6 has no defaults for contype/conaffinity; 1 and 1 were 1.3's defaults.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot_collision$": 1, ".*": 0},
  friction={r"^(left|right)_foot_collision$": (1.0,)},
)

# BAM XL330 M6, same settings as microduck_rl (kp_fw 200, battery 6.5-8.2 V with
# load-dependent sag, 3-6 physics-step command delay).
BAM_ACTUATOR = BamActuatorCfg(
  motor_name="xl330",
  model="m6",
  target_names_expr=(r"^(?!passive_).*",),
  kp_fw=200.0,
  vin_range=(6.5, 8.2),
  vin_drop_gain_range=(0.0, 0.2),
  vin_min=6.0,
  delay_min_lag=3,
  delay_max_lag=6,
)


def get_microduck_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_walk_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
      actuators=(BAM_ACTUATOR,),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
