"""Record the trained PPO policy tracking a few clips and save each run as a motion.npz
(root pose + joint angles per step), for render_motion.py to turn into GIFs (README).

    PYTHONPATH=src:third_party python scripts/render_policy.py CHECKPOINT OUT_DIR CLIP...

Same rules as the evaluation of docs/07 (play mode, seed 0, BAM servos), but one duck
per clip, so the ducks drawn at startup differ from the scored run's. The GIF shows the
simulated duck, not the reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from evaluate import evaluate


def main() -> None:
  model, out_dir, clips = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
  out_dir.mkdir(parents=True, exist_ok=True)
  summary, _, trajs = evaluate(model, repeats=1, record=True)
  print(f"success {summary['success']:.0%}, body error {summary['error_body_pos'] * 1000:.1f} mm")
  for clip in clips:
    t = trajs[clip]
    np.savez(out_dir / f"{clip}.npz", **t)
    print(f"wrote {out_dir / clip}.npz (fell at step {t['fell_at']})")


if __name__ == "__main__":
  main()
