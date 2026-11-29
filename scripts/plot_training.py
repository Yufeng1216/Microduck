"""Training curves of the PPO tracking run (docs/06), read from TensorBoard logs.

The 30k-iteration run was trained in three pieces (it stopped twice and was resumed
from the last checkpoint), so the three event files are stitched by iteration; where
pieces overlap, the later piece wins. Each piece's first logged iteration is dropped:
its tracking errors are bogus (~2 m; ~60 mm from the next iteration on).

    python scripts/plot_training.py RUNS_DIR OUT.png          # plot
    python scripts/plot_training.py RUNS_DIR --tags           # list logged tags
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PANELS = (  # (tag, title, scale, unit)
  ("Train/mean_reward", "Episode reward", 1.0, ""),
  ("Train/mean_episode_length", "Episode length", 1 / 50, "s"),
  ("Metrics/motion/error_body_pos", "Body position error", 1000.0, "mm"),
  ("Metrics/motion/error_joint_pos", "Joint angle error", 1.0, "rad"),
)


def load(runs: Path) -> dict[str, dict[int, float]]:
  data: dict[str, dict[int, float]] = {}
  for run in sorted(runs.glob("*_ppo_tracking")):  # names start with the date: oldest first
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    for tag in acc.Tags()["scalars"]:
      events = acc.Scalars(tag)[1:]  # each piece's first iteration logs a bogus value (~2 m error)
      data.setdefault(tag, {}).update({e.step: e.value for e in events})
  return data


def smooth(y: np.ndarray, n: int = 200) -> np.ndarray:
  k = np.ones(n) / n
  return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def main() -> None:
  runs = Path(sys.argv[1])
  data = load(runs)
  if sys.argv[2] == "--tags":
    for tag in sorted(data):
      print(tag, len(data[tag]))
    return
  fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.2))
  for ax, (tag, title, scale, unit) in zip(axes, PANELS):
    steps = np.array(sorted(data[tag]))
    y = np.array([data[tag][s] for s in steps]) * scale
    ax.plot(steps, y, color="#4a90d9", alpha=0.25, linewidth=0.6)
    ax.plot(steps, smooth(y), color="#1f5fa8", linewidth=1.6)
    ax.set_title(title + (f" ({unit})" if unit else ""), fontsize=11)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    print(f"{tag:<40} first {y[:100].mean():.4g}  last {y[-100:].mean():.4g}")
  fig.tight_layout()
  fig.savefig(sys.argv[2], dpi=130)
  print(f"wrote {sys.argv[2]}")


if __name__ == "__main__":
  main()
