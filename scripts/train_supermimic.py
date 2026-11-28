"""SuperMimic's train script, with the Microduck tasks registered first.

supermimic/scripts/train.py picks the task from mjlab's registry, so importing
microduck_bench.supermimic_task before it runs is all that is needed. Use through
scripts/train_supermimic.sh, which sets PYTHONPATH and the local settings.
"""

import microduck_bench.supermimic_task  # noqa: F401  (registers the tasks)
from supermimic.scripts.train import main

if __name__ == "__main__":
  main()
