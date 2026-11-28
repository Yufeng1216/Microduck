"""Microduck motion-tracking task for mjlab 1.6: the one task both methods train on.

Built like mjlab's ``Mjlab-Tracking-Flat-Unitree-G1`` (BeyondMimic re-implementation,
``mjlab/tasks/tracking/config/g1/env_cfgs.py``), with the robot swapped for Microduck.
PPO trains on this config directly (task ``Mjlab-Tracking-Flat-Microduck``); SuperMimic
reuses it and changes only the observation groups (see supermimic_task.py).

Microduck stands ~0.12 m tall against ~0.8 m for G1, so G1's length-based numbers are
scaled down. Each scaled number is commented with the G1 value it replaces.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from microduck_bench.robot import get_microduck_robot_cfg

ROOT_BODY = "trunk_base"

# Bodies whose pose/velocity the tracking rewards compare with the reference.
# G1 uses pelvis, hips, knees, ankles, torso, shoulders, elbows, wrists; the duck has
# no arms, so: trunk, hip-roll links, knees, ankles, neck and head.
TRACKED_BODIES = (
  "trunk_base",
  "hip_l", "leg", "ankle_left",
  "hip_l_2", "leg_2", "ankle_right",
  "neck",
  "jaw_soft",  # the head, after head_roll
)
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")

# Initial-state randomization around the reference frame (reference state init).
# Lengths x0.2 of G1's; angles unchanged.
POSE_RANGE = {
  "x": (-0.01, 0.01),  # G1 ±0.05 m
  "y": (-0.01, 0.01),  # G1 ±0.05 m
  "z": (-0.002, 0.002),  # G1 ±0.01 m
  "roll": (-0.1, 0.1),
  "pitch": (-0.1, 0.1),
  "yaw": (-0.2, 0.2),
}
# Linear speeds scale with sqrt(height) for similar motions (Froude scaling): ~x0.4.
VELOCITY_RANGE = {
  "x": (-0.2, 0.2),  # G1 ±0.5 m/s
  "y": (-0.2, 0.2),  # G1 ±0.5 m/s
  "z": (-0.08, 0.08),  # G1 ±0.2 m/s
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(env, env_ids) -> None:
  """No-op startup event. BAM writes a per-env friction budget into
  dof_frictionloss / dof_damping every step, so those fields must be expanded per
  world; mjlab expands exactly the fields events declare (same as microduck_rl)."""


def microduck_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_microduck_robot_cfg()}
  # G1 adds a self-collision contact sensor for a reward; SuperMimic drops that
  # reward, and microduck_rl's walking task weighs it lightly, so it is left out.
  cfg.rewards.pop("self_collisions", None)

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  # microduck_rl's value 1.0 (G1 uses a per-joint 0.25 * effort / stiffness). Given as a
  # per-joint dict because SuperMimic reads the scale as a tensor (a float crashes it).
  action.scale = {".*": 1.0}

  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.anchor_body_name = ROOT_BODY
  motion.body_names = TRACKED_BODIES
  motion.pose_range = dict(POSE_RANGE)
  motion.velocity_range = dict(VELOCITY_RANGE)

  # Reward kernels exp(-err^2 / std^2): position stds scaled with the body,
  # orientation and angular-velocity stds unchanged.
  cfg.rewards["motion_global_root_pos"].params["std"] = 0.05  # G1 0.3 m
  cfg.rewards["motion_body_pos"].params["std"] = 0.05  # G1 0.3 m
  cfg.rewards["motion_body_lin_vel"].params["std"] = 0.4  # G1 1.0 m/s

  # Domain randomization: the three events SuperMimic's world model is told about
  # (sim_context.py), with microduck_rl's ranges, plus BAM's own (battery voltage,
  # sag, command delay: inside the actuator).
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # G1 (0.3, 1.2)
  cfg.events["base_com"].params["asset_cfg"].body_names = (ROOT_BODY,)
  cfg.events["base_com"].params["ranges"] = {i: (-0.003, 0.003) for i in range(3)}  # G1 ±25-50 mm
  cfg.events["encoder_bias"].params["bias_range"] = (-0.015, 0.015)  # G1 ±0.01 rad
  cfg.events["push_robot"].params["velocity_range"] = dict(VELOCITY_RANGE)
  cfg.events["expand_bam_friction_fields"] = EventTermCfg(
    func=expand_bam_friction_fields, mode="startup"
  )

  # Falling: the root drops ~0.05 m below the reference (G1 0.25 m for a 0.8 m robot).
  cfg.terminations["anchor_pos"].params["threshold"] = 0.05
  cfg.terminations["ee_body_pos"].params["body_names"] = ("ankle_left", "ankle_right")
  cfg.terminations["ee_body_pos"].params["threshold"] = 0.05  # G1 0.25 m

  cfg.viewer.body_name = ROOT_BODY
  cfg.viewer.distance = 0.6  # G1 2.8 m

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.sampling_mode = "start"

  return cfg


def microduck_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same as mjlab's G1 tracking PPO config; 512-256-128 also matches microduck_rl."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="microduck_tracking",
    save_interval=500,
    num_steps_per_env=24,
    max_iterations=30_000,
  )
