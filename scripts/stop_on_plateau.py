"""Run a training command and stop it when a logged metric stops improving (docs/07).

SuperMimic's official config has no end point (it runs 1,000,000 sim steps, ~100 h on
an RTX 3070 Laptop), so the benchmark trains it until its tracking error plateaus:

  every CHECK_MIN minutes, average the metric over the last WINDOW_MIN minutes;
  stop if that average hasn't beaten the best one by IMPROVE (relative) for PATIENCE_H
  hours, but never before MIN_H hours, and always at MAX_H hours.

The command's output is passed through (and should already be tee'd to a log). It is
stopped with SIGINT, then SIGTERM; the checkpoint it saved last is the result.

    python3 scripts/stop_on_plateau.py --metric Metrics/motion/error_body_pos -- bash scripts/train_supermimic.sh ...
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--metric", default="Metrics/motion/error_body_pos", help="lower is better")
  ap.add_argument("--window-min", type=float, default=30.0)
  ap.add_argument("--check-min", type=float, default=10.0)
  ap.add_argument("--patience-h", type=float, default=2.0)
  ap.add_argument("--improve", type=float, default=0.02, help="relative improvement that counts")
  ap.add_argument("--min-h", type=float, default=3.0)
  ap.add_argument("--max-h", type=float, default=13.0)
  ap.add_argument("cmd", nargs=argparse.REMAINDER)
  a = ap.parse_args()
  cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
  pat = re.compile(re.escape(a.metric) + r":\s*([-+0-9.eE]+)")

  t0 = time.time()
  proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
  samples: list[tuple[float, float]] = []  # (seconds since start, value)
  best, best_t, last_check = float("inf"), 0.0, 0.0
  reason = None

  def say(msg: str) -> None:
    print(f"[plateau] {time.strftime('%H:%M:%S')} {msg}", flush=True)

  say(f"watching {a.metric}: window {a.window_min} min, patience {a.patience_h} h, min {a.min_h} h, max {a.max_h} h")
  assert proc.stdout is not None
  for line in proc.stdout:
    sys.stdout.write(line)
    now = time.time() - t0
    m = pat.search(line)
    if m:
      samples.append((now, float(m.group(1))))
    if now - last_check >= a.check_min * 60:
      last_check = now
      recent = [v for t, v in samples if t >= now - a.window_min * 60]
      if recent:
        avg = sum(recent) / len(recent)
        if avg < best * (1 - a.improve):
          best, best_t = avg, now
        say(f"{now / 3600:.2f} h: {a.metric} {avg:.4f} (last {a.window_min:.0f} min), best {best:.4f} at {best_t / 3600:.2f} h")
        if now >= a.min_h * 3600 and now - best_t >= a.patience_h * 3600:
          reason = f"no {a.improve:.0%} improvement for {a.patience_h} h"
      if now >= a.max_h * 3600:
        reason = f"reached the {a.max_h} h cap"
      if reason:
        break

  if reason and proc.poll() is None:
    say(f"stopping: {reason}")
    os.killpg(proc.pid, signal.SIGINT)
    try:
      proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
      os.killpg(proc.pid, signal.SIGTERM)
      proc.wait(timeout=60)
  rc = proc.wait()
  say(f"done after {(time.time() - t0) / 3600:.2f} h ({reason or 'command ended on its own'}), exit {rc}")
  return 0 if reason else rc


if __name__ == "__main__":
  sys.exit(main())
