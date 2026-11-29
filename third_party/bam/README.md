# BAM (Better Actuator Models), ported to mjlab 1.6

This folder is a copy of the simulation part of [Rhoban/bam](https://github.com/Rhoban/bam)
(Marc Duclusaud & Grégoire Passault, Apache-2.0, see [LICENSE](LICENSE)),
taken from branch `mjlab_frictionloss`, commit `62bd8ce12154340be97e06f7f41a0ca8f116d967`
(the version microduck_rl pins).

**Why it is here:** the published package requires Python < 3.13 and mjlab < 1.4, but the
tracking task runs on Python 3.13 and mjlab_research 1.6. So it can't be installed in that
environment; this copy is put on `PYTHONPATH` instead:

```bash
PYTHONPATH=/mnt/d/桌面/Microduck/third_party ~/projects/microduck_ws/mjlab_research/.venv/bin/python ...
```

**What was copied:** the model, actuator and testbench modules, the bundled `params/`,
and the `actuator.py` of each motor family. Hardware drivers and recording scripts
(dynamixel_sdk, zmq, …) were left out.

**What was changed** (each change is marked in the file header):

| File | Change |
|---|---|
| `mjlab.py` | `RecomputeLevel.set_const` → `mujoco_warp.SetConstGroup.ALL` (the enum is gone in mjlab 1.6) |
| `mjlab.py` | `BamActuator.compute()` returns early when `cmd.reset_env_ids` is set. mjlab 1.6 calls it right after a reset; without this, that call would overwrite the other environments' friction fields and voltage-drop state |
| `message.py` | `colorama` is optional (not installed in the mjlab_research env) |

**How it was checked** (`scripts/bam_port/`, run with `bash scripts/bam_port/run_check.sh`):

- 6 pendulum rollouts, XL330 M6, 4 s each, with the original BAM in mjlab 1.3 and this copy in 1.6.
  The worst position difference was 5.0e-5 rad (0.003°); torques differed by at most 6.5e-5 Nm,
  with torques up to the 0.64 Nm limit.
- `check_reset_path.py`: resetting one of 4 environments leaves the other 3 untouched.
