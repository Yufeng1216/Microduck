"""A test motion for Microduck: stand in the home pose and nod the head slowly.

Only for checking that the tracking pipeline runs (smoke tests, memory tests); the
real motion library is recorded from a trained policy later. Writes the motion.npz
format mjlab's tracking task and SuperMimic read.

    python scripts/make_test_motion.py ~/projects/microduck_ws/data/microduck_stand_nod.npz
"""

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

WS = Path(os.environ.get("MICRODUCK_WS", Path.home() / "projects" / "microduck_ws"))
XML = WS / "microduck_rl/src/mjlab_microduck/robot/microduck/robot_walk.xml"
HOME = {  # microduck_rl HOME_FRAME
  "left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579,
  "left_knee": -0.0049, "left_ankle": 0.4530,
  "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
  "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579,
  "right_knee": 0.0049, "right_ankle": -0.4530,
}
FPS, SECONDS = 50, 10


def main() -> None:
  out = Path(sys.argv[1]).expanduser()
  model = mujoco.MjModel.from_xml_path(str(XML))
  data = mujoco.MjData(model)
  names = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
  assert set(names) == set(HOME), f"unexpected joints: {names}"

  # Standing height: put the root high, pose the legs, then lower until the lowest
  # foot-sole geom touches z=0.
  data.qpos[:3] = (0.0, 0.0, 0.3)
  data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  for n in names:
    data.qpos[model.jnt_qposadr[model.joint(n).id]] = HOME[n]
  mujoco.mj_forward(model, data)
  feet = [model.geom(g).id for g in ("left_foot_collision", "right_foot_collision")]
  # Lowest corner of each sole's bounding box (geom_aabb: local centre + half sizes,
  # defined for every geom type including meshes), in world coordinates.
  signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
  lows = []
  for g in feet:
    centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    local = centre + signs * half
    world = data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T
    lows.append(world[:, 2].min())
  lowest = min(lows)
  root_z = 0.3 - lowest
  print(f"standing root height: {root_z:.4f} m")

  t = np.arange(FPS * SECONDS) / FPS
  T = len(t)
  joint_pos = np.tile([HOME[n] for n in names], (T, 1))
  nod = 0.25 * np.sin(2 * np.pi * 0.25 * t)  # ±0.25 rad, 4 s period
  joint_pos[:, names.index("head_pitch")] += nod
  joint_vel = np.gradient(joint_pos, 1 / FPS, axis=0)
  zeros = np.zeros((T, 3), np.float32)
  np.savez(
    out,
    root_pos_w=np.tile([0.0, 0.0, root_z], (T, 1)).astype(np.float32),
    root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)).astype(np.float32),
    root_lin_vel_w=zeros,
    root_ang_vel_w=zeros,
    joint_pos=joint_pos.astype(np.float32),
    joint_vel=joint_vel.astype(np.float32),
    joint_names=np.array(names),
    fps=np.array(FPS, dtype=np.float32),
  )
  print(f"wrote {out}: {len(names)} joints, {T} frames ({SECONDS} s at {FPS} fps)")


if __name__ == "__main__":
  main()
