"""Propose a calm cut point near the end of a 30 Hz G1 CSV, so a student doesn't have to pick one by
hand. Looks at the last ~35% of the clip (never the very last few frames, so add_ending.py has a real
velocity to match) and returns the frame with the lowest joint-speed magnitude.

Usage: python auto_cut.py in_30hz.csv   -> prints "t_cut=<seconds>" on stdout.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools"))
from motion_check import load_motion  # noqa: E402

fps, rp, rq, q = load_motion(sys.argv[1], 30)
vel = np.linalg.norm(np.diff(q, axis=0) * fps, axis=1)
n = len(vel)
lo = int(n * 0.65)
hi = max(lo + 1, n - 6)  # leave margin so add_ending.py has room for its velocity-matched blend
window = vel[lo:hi]
if len(window) == 0:
    k = max(0, n - 6)
else:
    k = lo + int(np.argmin(window))
print(f"t_cut={k / fps:.3f}")
