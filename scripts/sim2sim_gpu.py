"""Sim2sim, GPU side (docs/07 §5): the clip-by-clip evaluation of evaluate.py in
mjlab 1.6 (MuJoCo Warp, ported BAM), one duck per clip, under fixed nominal
conditions instead of randomized ones, recording everything sim2sim.py needs.

Nominal conditions (the middle of each training range, nothing random):
  battery 7.35 V, sag gain 0.1 V/Nm, command delay 4 physics steps (20 ms),
  foot friction 1.0, no encoder bias, no center-of-mass offset.

    PYTHONPATH=src:third_party:scripts python scripts/sim2sim_gpu.py CHECKPOINT OUT.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from evaluate import evaluate
from robustness import actuator, friction

VIN, SAG_GAIN, LAG, FOOT_FRICTION = 7.35, 0.1, 4, 1.0


def nominal(cfg) -> None:
  for event in ("encoder_bias", "base_com"):
    cfg.events.pop(event)
  friction(FOOT_FRICTION)(cfg)
  actuator(vin_range=(VIN, VIN), vin_drop_gain_range=(SAG_GAIN, SAG_GAIN),
           delay_min_lag=LAG, delay_max_lag=LAG)(cfg)


def main() -> None:
  model, out = sys.argv[1], Path(sys.argv[2])
  out.parent.mkdir(parents=True, exist_ok=True)
  summary, per_clip, trajs = evaluate(model, tweak=nominal, repeats=1, record=True)
  arrays = {f"{clip}/{key}": value for clip, t in trajs.items() for key, value in t.items()}
  conditions = {"vin": VIN, "sag_gain": SAG_GAIN, "lag": LAG, "foot_friction": FOOT_FRICTION}
  np.savez_compressed(out, clips=np.array(list(trajs)), conditions=json.dumps(conditions),
                      summary=json.dumps(summary), per_clip=json.dumps(per_clip), **arrays)
  print(f"GPU nominal: success {summary['success']:.0%}, body {summary['error_body_pos'] * 1000:.2f} mm, "
        f"joint {summary['error_joint_pos']:.4f} rad, root {summary['error_anchor_pos'] * 100:.2f} cm")
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
