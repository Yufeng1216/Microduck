"""Render Microduck in MuJoCo, offscreen: a still frame (for the README cover) or a GIF
of a motion clip played back kinematically (the reference motions of docs/05).

    MUJOCO_GL=egl python scripts/render_motion.py still OUT.png [CLIP.npz FRAME]
    MUJOCO_GL=egl python scripts/render_motion.py gif   OUT.gif CLIP.npz [SECONDS]

Kinematic playback: each frame's root pose and joint angles are written into the model
and only forward kinematics is run, so the GIF shows exactly what the clip contains.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

WS = Path(os.environ.get("MICRODUCK_WS", Path.home() / "projects" / "microduck_ws"))
SCENE = WS / "microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml"


def load(clip: str | None):
  model = mujoco.MjModel.from_xml_path(str(SCENE))
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, 1600)
  model.vis.global_.offheight = max(model.vis.global_.offheight, 1600)
  data = mujoco.MjData(model)
  motion = dict(np.load(Path(clip).expanduser())) if clip else None
  return model, data, motion


def set_frame(model, data, motion, k: int) -> None:
  if motion is None:
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if key >= 0:
      mujoco.mj_resetDataKeyframe(model, data, key)
  else:
    data.qpos[:3] = motion["root_pos_w"][k]
    data.qpos[3:7] = motion["root_quat_w"][k]
    for j, name in enumerate(motion["joint_names"]):
      data.qpos[model.jnt_qposadr[model.joint(str(name)).id]] = motion["joint_pos"][k, j]
  mujoco.mj_forward(model, data)


def camera(model, data, azimuth: float, elevation: float, distance: float) -> mujoco.MjvCamera:
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  trunk = model.body("trunk_base").id
  cam.lookat[:] = data.xpos[trunk] + np.array([0.0, 0.0, -0.02])
  cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
  return cam


def main() -> None:
  mode, out = sys.argv[1], Path(sys.argv[2])
  if mode == "still":
    clip = sys.argv[3] if len(sys.argv) > 3 else None
    frame = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    model, data, motion = load(clip)
    set_frame(model, data, motion, frame)
    # Cut-out on a transparent background: hide the floor, then use the segmentation
    # render (which geom each pixel shows) as the alpha channel.
    floor = model.geom("floor").id
    model.geom_rgba[floor, 3] = 0.0
    cam = camera(model, data, azimuth=150, elevation=-8, distance=0.62)
    with mujoco.Renderer(model, 1400, 1400) as r:
      r.update_scene(data, cam)
      r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
      rgb = r.render()
      r.enable_segmentation_rendering()
      r.update_scene(data, cam)
      seg = r.render()[..., 0]
    alpha = ((seg >= 0) & (seg != floor)).astype(np.uint8) * 255
    Image.fromarray(np.dstack([rgb, alpha])).save(out)
    print(f"wrote {out}")
  elif mode == "gif":
    clip = sys.argv[3]
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
    model, data, motion = load(clip)
    fps = float(motion["fps"])
    start = int(1.0 * fps)  # skip the first second (standing, then the kick-start)
    frames = []
    step = 4  # 50 fps clip -> 12.5 fps GIF, played at real speed
    with mujoco.Renderer(model, 400, 300) as r:  # (height, width): portrait, the duck is tall
      for k in range(start, min(len(motion["joint_pos"]), start + int(seconds * fps)), step):
        set_frame(model, data, motion, k)
        cam = camera(model, data, azimuth=135, elevation=-12, distance=0.68)
        cam.lookat[2] = 0.11  # follow the trunk sideways, but frame the whole duck, feet to head
        r.update_scene(data, cam)
        # 96 colours, no dithering: the checker floor dithered is what makes GIFs huge
        frames.append(Image.fromarray(r.render()).quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 * step / fps), loop=0, optimize=True)
    print(f"wrote {out}: {len(frames)} frames")


if __name__ == "__main__":
  main()
