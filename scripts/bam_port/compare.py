"""Compare two rollout_pendulum.py outputs: original BAM (mjlab 1.3) vs the port (1.6).

    python compare.py out_13.npz out_16.npz
"""

import sys

import numpy as np

a = np.load(sys.argv[1])
b = np.load(sys.argv[2])
units = {"pos": "rad", "vel": "rad/s", "ctrl": "Nm"}

print(f"{'log':>3} | {'pos range rad':>13} | {'max |dpos| rad':>14} | {'max |dvel| rad/s':>16} | {'max |dctrl| Nm':>14} | {'ctrl range Nm':>13}")
for i in range(a["pos"].shape[0]):
    d = {k: np.abs(a[k][i] - b[k][i]).max() for k in units}
    rng = np.abs(a["ctrl"][i]).max()
    span = a["pos"][i].max() - a["pos"][i].min()
    print(f"{i:>3} | {span:>13.3f} | {d['pos']:>14.2e} | {d['vel']:>16.2e} | {d['ctrl']:>14.2e} | {rng:>13.3f}")

worst = max(np.abs(a["pos"] - b["pos"]).max(), 0.0)
print(f"\nworst position difference: {worst:.2e} rad ({np.degrees(worst):.3f} deg)")
