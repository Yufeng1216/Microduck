"""Robustness check of the trained PPO policy (docs/07 §4): the clip-by-clip evaluation
of evaluate.py, repeated with one disturbance turned up at a time.

Each disturbance is one of the training-time randomizations, set to the edge of its
training range or past it:
  - pushes: the training pushes (a random base-velocity kick every 1-3 s) x1, x2, x3;
  - foot friction: fixed at the low / high end of training (0.7-1.3), and below it;
  - battery: fixed voltage at the low / high end of training (6.5-8.2 V), with the
    strongest training sag at the low end;
  - command delay: fixed at the longest training delay (6 physics steps) and longer.

    PYTHONPATH=src:third_party:scripts python scripts/robustness.py CHECKPOINT OUT.json
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

from mjlab.tasks.registry import load_env_cfg

from evaluate import evaluate, shown_path
from microduck_bench.tasks import TASK


def pushes(scale: float):
  def tweak(cfg):
    push = load_env_cfg(TASK, play=False).events["push_robot"]  # dropped in play mode
    push.params["velocity_range"] = {k: (lo * scale, hi * scale) for k, (lo, hi) in push.params["velocity_range"].items()}
    cfg.events["push_robot"] = push
  return tweak


def friction(mu: float):
  def tweak(cfg):
    cfg.events["foot_friction"].params["ranges"] = (mu, mu)
  return tweak


def actuator(**changes):
  def tweak(cfg):
    art = cfg.scene.entities["robot"].articulation
    acts = tuple(dataclasses.replace(a, **changes) for a in art.actuators)
    cfg.scene.entities["robot"].articulation = dataclasses.replace(art, actuators=acts)
  return tweak


CONDITIONS = (  # (group, label, tweak)
  ("baseline", "evaluation setting (docs/07)", None),
  ("pushes", "training pushes x1", pushes(1.0)),
  ("pushes", "training pushes x2", pushes(2.0)),
  ("pushes", "training pushes x3", pushes(3.0)),
  ("foot friction", "0.7 (training low end)", friction(0.7)),
  ("foot friction", "1.3 (training high end)", friction(1.3)),
  ("foot friction", "0.4 (below training)", friction(0.4)),
  ("battery", "6.5 V + max sag (training low end)", actuator(vin_range=(6.5, 6.5), vin_drop_gain_range=(0.2, 0.2))),
  ("battery", "8.2 V, no sag (training high end)", actuator(vin_range=(8.2, 8.2), vin_drop_gain_range=(0.0, 0.0))),
  ("command delay", "6 steps (training max)", actuator(delay_min_lag=6, delay_max_lag=6)),
  ("command delay", "9 steps", actuator(delay_min_lag=9, delay_max_lag=9)),
  ("command delay", "12 steps", actuator(delay_min_lag=12, delay_max_lag=12)),
)


def main() -> None:
  model, out = sys.argv[1], Path(sys.argv[2])
  rows = []
  for group, label, tweak in CONDITIONS:
    summary, _ = evaluate(model, tweak=tweak)
    rows.append({"group": group, "condition": label, **{k: summary[k] for k in (
      "success", "survived_s", "error_body_pos", "error_joint_pos", "error_anchor_pos")}})
    r = rows[-1]
    print(f">>> {group:<14} {label:<36} success {r['success']:>5.0%}  body {r['error_body_pos'] * 1000:5.1f} mm  "
          f"joint {r['error_joint_pos']:.3f} rad  root {r['error_anchor_pos'] * 100:.1f} cm", flush=True)
    out.write_text(json.dumps({"model": shown_path(model), "conditions": rows}, indent=2))  # after each, in case it stops
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
