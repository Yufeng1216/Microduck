"""Roll out BAM (XL330, M6) on a batch of simulated pendulum logs and save the result.

Run it once in each environment, then compare the two files with compare.py:

    microduck_rl (mjlab 1.3, original BAM):  python rollout_pendulum.py out_13.npz
    mjlab_research (mjlab 1.6, ported BAM):  PYTHONPATH=third_party python rollout_pendulum.py out_16.npz

The logs are synthetic: the same goals, pendulums and firmware settings in both runs,
so any difference in the output comes from the port (or from MuJoCo Warp itself).
"""

import sys

import numpy as np

import bam
import mjlab
from bam.mjlab import Simulator

DT = 0.005  # s, one MuJoCo step
STEPS = 800  # 4 s


def make_logs() -> list[dict]:
    t = np.arange(STEPS) * DT
    cases = [
        # (mass kg, length m, firmware kp (XL330 default 400), vin V, goal(t), torque_enable(t))
        (0.20, 0.10, 400, 7.4, 1.0 * np.sin(2 * np.pi * 0.5 * t), np.ones(STEPS, bool)),
        (0.50, 0.15, 400, 7.4, 1.2 * np.sin(2 * np.pi * 1.0 * t), np.ones(STEPS, bool)),
        (1.00, 0.10, 800, 7.4, 0.8 * np.sin(2 * np.pi * 2.0 * t), np.ones(STEPS, bool)),
        (0.50, 0.10, 400, 6.5, np.where(t < 2.0, 1.5, -1.0), np.ones(STEPS, bool)),
        (0.50, 0.15, 200, 8.2, np.where((t // 0.5) % 2 == 0, 0.5, -0.5), np.ones(STEPS, bool)),
        # torque off after 2 s: the pendulum falls back through gearbox friction (backdrive)
        (0.50, 0.15, 400, 7.4, np.full(STEPS, 1.5), t < 2.0),
    ]
    logs = []
    for mass, length, kp, vin, goal, enable in cases:
        logs.append(
            {
                "dt": DT,
                "mass": mass,
                "arm_mass": 0.0,
                "length": length,
                "kp": kp,
                "vin": vin,
                "entries": [
                    {"goal_position": float(g), "torque_enable": bool(e), "position": 0.0, "speed": 0.0}
                    for g, e in zip(goal, enable)
                ],
            }
        )
    return logs


def main() -> None:
    out = sys.argv[1]
    print(f"bam from {bam.__file__}")
    print(f"mjlab from {mjlab.__file__}")
    sim = Simulator(motor_name="xl330", model="m6")
    pos, vel, ctrl = sim.rollout_logs(make_logs())
    np.savez(out, pos=np.array(pos), vel=np.array(vel), ctrl=np.array(ctrl))
    print(f"saved {out}: {np.array(pos).shape} (logs, steps)")


if __name__ == "__main__":
    main()
