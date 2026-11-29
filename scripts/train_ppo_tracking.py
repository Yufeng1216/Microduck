"""mjlab's train script, with the Microduck tasks registered first (PPO on mjlab 1.6).

Use through scripts/train_ppo_tracking.sh, which sets PYTHONPATH and the presets.
"""

import microduck_bench.tasks  # noqa: F401  (registers the task)
from mjlab.scripts.train import main

if __name__ == "__main__":
  main()
