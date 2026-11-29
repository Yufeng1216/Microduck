"""Sim2sim, CPU side (docs/07 §5): run the exported ONNX policy in standard MuJoCo on
the CPU with the original BAM package, i.e. a different simulator build (MuJoCo 3.10
CPU instead of MuJoCo Warp 4.0 on the GPU) and the original BAM instead of our port.
Runs in the microduck_rl environment (mujoco, bam, onnxruntime).

Everything the training task does is rebuilt here by hand, mirroring mjlab 1.6:
  - robot: microduck_rl's scene_walk.xml; only the two soles collide (condim 3,
    priority 1, friction 1.0), every other robot geom has collisions off, as
    microduck_bench/robot.py's CollisionCfg does;
  - servos: position actuators -> torque motors driven by bam.mujoco.MujocoController,
    the way microduck_rl/scripts/infer_policy.py sets BAM up on the CPU;
  - physics: dt 5 ms, implicitfast, Newton, 10 iterations, 20 line-search
    iterations; policy at 50 Hz (4 physics steps per action);
  - command delay: each physics step uses the target from LAG physics steps ago
    (mjlab's DelayBuffer, clamped to the oldest target at the start);
  - observation (85-D): reference joint pos/vel, reference anchor position and
    orientation in the robot's anchor frame, IMU velocimeter and gyro, joint
    pos/vel relative to the standing pose, last action;
  - terminations, metrics and their timing: as mjlab's MotionCommand.

Two modes, both read the GPU recording of sim2sim_gpu.py:
    python scripts/sim2sim.py check POLICY.onnx GPU.npz
        rebuild every observation from the GPU-recorded states and compare it with
        the observation mjlab gave the policy; compare the ONNX output with the
        PyTorch action; recompute mjlab's metrics from the recorded states.
    python scripts/sim2sim.py run POLICY.onnx GPU.npz OUT.json
        closed loop on the CPU, every clip from its first frame, under the same
        nominal conditions; prints CPU vs GPU and writes OUT.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

WS = Path(os.environ.get("MICRODUCK_WS", Path.home() / "projects" / "microduck_ws"))
SCENE = WS / "microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml"
MOTIONS = WS / "data/motions"

JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
DEFAULT_POSE = np.array([0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0,
                         0.0, 0.0873, 0.4579, 0.0049, -0.4530])  # robot.py HOME_FRAME
ANCHOR = "trunk_base"
BODIES = ("trunk_base", "hip_l", "leg", "ankle_left", "hip_l_2", "leg_2", "ankle_right",
          "neck", "jaw_soft")  # tracking.py TRACKED_BODIES
FEET = ("ankle_left", "ankle_right")  # ee_body_pos termination bodies
FALL_Z, FALL_ORI = 0.05, 0.8  # tracking.py thresholds (anchor / ankle height, gravity tilt)
DECIMATION = 4
VIN_MIN = 6.0
STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)  # bam.mjlab stiff_frictionloss, as infer_policy.py
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)
OBS_TERMS = (("command", 28), ("anchor_pos", 3), ("anchor_ori", 6), ("lin_vel", 3),
             ("ang_vel", 3), ("joint_pos", 14), ("joint_vel", 14), ("actions", 14))


# ---- quaternions (w, x, y, z) ----------------------------------------------------------
def qmul(a, b):
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                   w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
  return np.array([q[0], -q[1], -q[2], -q[3]])


def qmat(q):
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
  return m.reshape(3, 3)


def qapply(q, v):
  return qmat(q) @ v


def yaw_quat(q):
  w, x, y, z = q
  yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def qangle(a, b):
  d = qmul(a, qconj(b))
  return 2 * math.atan2(np.linalg.norm(d[1:]), abs(d[0]))


# ---- model ------------------------------------------------------------------------------
def build(vin: float, sag_gain: float):
  from bam.model import load_model
  from bam.mujoco import MujocoController

  bam = load_model(motor_name="xl330", model="m6")
  bam.actuator.kp = 200.0
  bam.actuator.vin = vin
  bam.actuator.max_current = None
  force_limit = vin * bam.kt.value / bam.R.value

  spec = mujoco.MjSpec.from_file(str(SCENE))
  for geom in spec.geoms:
    if geom.name == "floor":
      continue
    if geom.name in ("left_foot_collision", "right_foot_collision"):
      geom.contype, geom.conaffinity, geom.condim, geom.priority = 1, 1, 3, 1
      friction = np.array(geom.friction, dtype=np.float64)
      friction[0] = 1.0
      geom.friction = friction
    else:
      geom.contype, geom.conaffinity = 0, 0
  joints = {j.name: j for j in spec.joints}
  act_names = []
  for act in spec.actuators:
    target = act.target
    joint = joints[target.name if hasattr(target, "name") else str(target)]
    act.set_to_motor()
    act.forcelimited = True
    act.forcerange = (-force_limit, force_limit)
    act.ctrllimited = False
    act.gear = [1.0, 0, 0, 0, 0, 0]
    act_names.append(act.name)
    joint.damping = np.zeros((3, 1))
    joint.frictionloss = 0.0
    joint.solref_friction = STIFF_SOLREF_FRICTION
    joint.solimp_friction = STIFF_SOLIMP_FRICTION
  model = spec.compile()
  o = model.opt
  o.timestep, o.integrator, o.cone, o.solver = 0.005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, \
    mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtSolver.mjSOL_NEWTON
  o.iterations, o.ls_iterations, o.tolerance, o.ls_tolerance, o.impratio = 10, 20, 1e-8, 0.01, 1.0
  data = mujoco.MjData(model)
  ctrl = MujocoController(bam, act_names, model, data, vin_drop_gain=sag_gain, vin_min=VIN_MIN)
  act_joints = [model.joint(model.actuator(a).trnid[0]).name for a in act_names]
  assert tuple(act_joints) == JOINTS, act_joints
  return model, data, ctrl


class Duck:
  """CPU MuJoCo duck + the bookkeeping of mjlab's MotionCommand for one clip."""

  def __init__(self, model, data, ctrl, lag: int):
    self.m, self.d, self.ctrl, self.lag = model, data, ctrl, lag
    self.ref = mujoco.MjData(model)  # forward kinematics of the reference
    self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in JOINTS])
    self.vadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in JOINTS])
    self.body = {b: model.body(b).id for b in BODIES}
    self.imu_lin = model.sensor("imu_lin_vel")
    self.imu_ang = model.sensor("imu_ang_vel")

  # -- reference --
  def load_clip(self, path: Path):
    self.clip = dict(np.load(path))
    assert tuple(str(j) for j in self.clip["joint_names"]) == JOINTS
    n = len(self.clip["joint_pos"])
    self.ref_pos = np.zeros((n, len(BODIES), 3))
    self.ref_quat = np.zeros((n, len(BODIES), 4))
    for f in range(n):
      self.ref.qpos[:3] = self.clip["root_pos_w"][f]
      self.ref.qpos[3:7] = self.clip["root_quat_w"][f]
      self.ref.qpos[self.qadr] = self.clip["joint_pos"][f]
      mujoco.mj_kinematics(self.m, self.ref)
      for i, b in enumerate(BODIES):
        self.ref_pos[f, i] = self.ref.xpos[self.body[b]]
        self.ref_quat[f, i] = self.ref.xquat[self.body[b]]

  # -- robot state --
  def set_state(self, root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel):
    d = self.d
    d.qpos[:3], d.qpos[3:7], d.qpos[self.qadr] = root_pos, root_quat, joint_pos
    d.qvel[:3] = root_lin_vel
    d.qvel[3:6] = qmat(root_quat).T @ root_ang_vel  # free joint: angular velocity in body frame
    d.qvel[self.vadr] = joint_vel
    mujoco.mj_forward(self.m, d)

  def reset(self, frame: int):
    mujoco.mj_resetData(self.m, self.d)
    c = self.clip
    self.set_state(c["root_pos_w"][frame], c["root_quat_w"][frame], c["root_lin_vel_w"][frame],
                   c["root_ang_vel_w"][frame], c["joint_pos"][frame], c["joint_vel"][frame])
    self.ctrl.reset(self.d.qpos)
    self.ctrl.last_ts = self.d.time
    self.targets: list[np.ndarray] = []
    self.last_action = np.zeros(14)
    self.frame = frame
    self.update_relative()

  def robot_anchor(self):
    i = self.body[ANCHOR]
    return self.d.xpos[i].copy(), self.d.xquat[i].copy()

  def ref_anchor(self, f):
    return self.ref_pos[f, 0], self.ref_quat[f, 0]

  def update_relative(self):
    """MotionCommand.update_relative_body_poses at the current frame."""
    rpos, rquat = self.robot_anchor()
    apos, aquat = self.ref_anchor(self.frame)
    delta = rpos.copy()
    delta[2] = apos[2]
    yaw = yaw_quat(qmul(rquat, qconj(aquat)))
    self.rel_pos = np.array([delta + qapply(yaw, p - apos) for p in self.ref_pos[self.frame]])

  # -- policy I/O --
  def observation(self):
    f, c = self.frame, self.clip
    rpos, rquat = self.robot_anchor()
    apos, aquat = self.ref_anchor(f)
    pos_b = qmat(rquat).T @ (apos - rpos)
    ori_b = qmat(qmul(qconj(rquat), aquat))[:, :2].reshape(-1)
    return np.concatenate([
      c["joint_pos"][f], c["joint_vel"][f], pos_b, ori_b,
      self.d.sensordata[self.imu_lin.adr[0]:self.imu_lin.adr[0] + 3],
      self.d.sensordata[self.imu_ang.adr[0]:self.imu_ang.adr[0] + 3],
      self.d.qpos[self.qadr] - DEFAULT_POSE, self.d.qvel[self.vadr], self.last_action,
    ]).astype(np.float32)

  def step(self, action):
    """One policy step: 4 physics steps with the delayed target, then terminations
    and metrics at the current reference frame, then advance the frame."""
    self.last_action = np.asarray(action, dtype=np.float64)
    target = DEFAULT_POSE + self.last_action
    for _ in range(DECIMATION):
      self.targets.append(target)
      self.ctrl.q_target[:] = self.targets[max(0, len(self.targets) - 1 - self.lag)]
      self.ctrl.update()
      mujoco.mj_step(self.m, self.d)
    fell, metrics = self.check()
    self.frame += 1
    self.update_relative()
    return fell, metrics

  def check(self):
    f = self.frame
    rpos, rquat = self.robot_anchor()
    apos, aquat = self.ref_anchor(f)
    up = np.array([0.0, 0.0, -1.0])  # gravity direction
    tilt = abs((qmat(aquat).T @ up)[2] - (qmat(rquat).T @ up)[2])
    feet = [BODIES.index(b) for b in FEET]
    robot_body = np.array([self.d.xpos[self.body[b]] for b in BODIES])
    fell = (abs(apos[2] - rpos[2]) > FALL_Z or tilt > FALL_ORI
            or np.any(np.abs(self.rel_pos[feet, 2] - robot_body[feet, 2]) > FALL_Z))
    metrics = {
      "error_body_pos": float(np.linalg.norm(self.rel_pos - robot_body, axis=1).mean()),
      "error_joint_pos": float(np.linalg.norm(self.clip["joint_pos"][f] - self.d.qpos[self.qadr])),
      "error_anchor_pos": float(np.linalg.norm(apos - rpos)),
      "error_anchor_rot": qangle(aquat, rquat),
    }
    return bool(fell), metrics


METRICS = ("error_body_pos", "error_joint_pos", "error_anchor_pos", "error_anchor_rot")


def load_gpu(path):
  z = np.load(path)
  clips = [str(c) for c in z["clips"]]
  return z, clips, json.loads(str(z["conditions"]))


def gpu_state(z, clip, i):
  return [z[f"{clip}/state_{s}"][i] for s in
          ("root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel")]


def check(onnx_path, gpu_path):
  z, clips, cond = load_gpu(gpu_path)
  model, data, ctrl = build(cond["vin"], cond["sag_gain"])
  duck = Duck(model, data, ctrl, cond["lag"])
  sess = ort.InferenceSession(str(onnx_path))
  inp = sess.get_inputs()[0].name
  obs_err = {name: 0.0 for name, _ in OBS_TERMS}
  first_err = {name: 0.0 for name, _ in OBS_TERMS}
  act_err = 0.0
  metric_rel = {m: 0.0 for m in METRICS}
  for clip in clips:
    duck.load_clip(MOTIONS / f"{clip}.npz")
    obs_gpu, act_gpu = z[f"{clip}/obs"], z[f"{clip}/action"]
    fell_at = int(z[f"{clip}/fell_at"])
    n = len(obs_gpu) if fell_at < 0 else fell_at + 1
    duck.reset(0)
    for k in range(n):
      # observation of step k: from the state before it (state index k), frame k
      duck.set_state(*gpu_state(z, clip, k))
      duck.frame = k
      duck.last_action = act_gpu[k - 1].astype(np.float64) if k > 0 else np.zeros(14)
      obs = duck.observation()
      i = 0
      for name, size in OBS_TERMS:
        err = float(np.abs(obs[i:i + size] - obs_gpu[k, i:i + size]).max())
        if k == 0:
          first_err[name] = max(first_err[name], err)
        else:
          obs_err[name] = max(obs_err[name], err)
        i += size
      act = sess.run(None, {inp: obs_gpu[k:k + 1]})[0][0]
      act_err = max(act_err, float(np.abs(act - act_gpu[k]).max()))
      # metrics of step k: state after it (index k+1), frame k, relative poses of frame k
      duck.set_state(*gpu_state(z, clip, k))
      duck.update_relative()
      duck.set_state(*gpu_state(z, clip, k + 1))
      _, met = duck.check()
      for m in METRICS:
        gpu = float(z[f"{clip}/metric_{m}"][k])
        metric_rel[m] = max(metric_rel[m], abs(met[m] - gpu))
  print("largest |CPU - GPU| per observation term (all clips):   step 0     steps 1+")
  for name, _ in OBS_TERMS:
    print(f"  {name:<11} {'':<38} {first_err[name]:.2e}   {obs_err[name]:.2e}")
  print(f"largest |ONNX - PyTorch| action: {act_err:.2e}")
  print("largest |CPU - GPU| per metric:")
  for m in METRICS:
    print(f"  {m:<17} {metric_rel[m]:.2e}")


def run(onnx_path, gpu_path, out):
  z, clips, cond = load_gpu(gpu_path)
  model, data, ctrl = build(cond["vin"], cond["sag_gain"])
  duck = Duck(model, data, ctrl, cond["lag"])
  sess = ort.InferenceSession(str(onnx_path))
  inp = sess.get_inputs()[0].name
  gpu_clip = {r["clip"]: r for r in json.loads(str(z["per_clip"]))}
  steps = len(z[f"{clips[0]}/action"])
  rows = []
  print(f"{'clip':<24} {'CPU ok':>6} {'alive s':>7} {'body mm':>8} {'GPU body mm':>11} {'joint rad':>9} {'root cm':>7}")
  for clip in clips:
    duck.load_clip(MOTIONS / f"{clip}.npz")
    duck.reset(0)
    sums = {m: 0.0 for m in METRICS}
    count, fell_at = 0, -1
    for k in range(steps):
      action = sess.run(None, {inp: duck.observation()[None]})[0][0]
      fell, met = duck.step(action)
      if fell:
        fell_at = k
        break
      for m in METRICS:
        sums[m] += met[m]
      count += 1
    row = {"clip": clip, "success": float(fell_at < 0),
           "survived_s": (steps if fell_at < 0 else fell_at) / 50.0,
           **{m: sums[m] / max(count, 1) for m in METRICS}}
    rows.append(row)
    g = gpu_clip[clip]
    print(f"{clip:<24} {'yes' if fell_at < 0 else 'FELL':>6} {row['survived_s']:>7.1f} "
          f"{row['error_body_pos'] * 1000:>8.1f} {g['error_body_pos'] * 1000:>11.1f} "
          f"{row['error_joint_pos']:>9.3f} {row['error_anchor_pos'] * 100:>7.1f}", flush=True)
  cpu = {"success": float(np.mean([r["success"] for r in rows])),
         "survived_s": float(np.mean([r["survived_s"] for r in rows])),
         **{m: float(np.mean([r[m] for r in rows])) for m in METRICS}}
  gpu = json.loads(str(z["summary"]))
  for name, s in (("GPU (mjlab, MuJoCo Warp)", gpu), ("CPU (MuJoCo, original BAM)", cpu)):
    print(f"{name:<28} success {s['success']:>5.0%}  body {s['error_body_pos'] * 1000:5.2f} mm  "
          f"joint {s['error_joint_pos']:.3f} rad  root {s['error_anchor_pos'] * 100:.2f} cm")
  Path(out).write_text(json.dumps({"conditions": cond, "gpu": {k: gpu[k] for k in cpu}, "cpu": cpu,
                                   "per_clip": rows}, indent=2))
  print(f"wrote {out}")


if __name__ == "__main__":
  mode = sys.argv[1]
  if mode == "check":
    check(sys.argv[2], sys.argv[3])
  elif mode == "run":
    run(sys.argv[2], sys.argv[3], sys.argv[4])
  else:
    raise SystemExit(__doc__)
