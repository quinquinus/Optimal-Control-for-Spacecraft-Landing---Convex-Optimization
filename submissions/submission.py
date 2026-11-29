"""Question 5 submission: wind-aware lossless-convexification guidance with SCP hazard avoidance.

Files to zip together: submission.py, q5_socp.py, q5_ctrl.py (they only import lander.params, lander.wind,
lander.geometry and lander.model from the `lander` package, which are complete on the server).
Build the zip with:  python submissions/make_zip.py   (writes q5_submission.zip at the repository root)
Local test:
    python -m lander.evaluate --policy submissions/submission.py --split train --n 20
    python -m lander.evaluate --policy submissions/submission.py --split public
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from q5_ctrl import Q5Controller  # noqa: E402


def make_policy(spec):
    return Q5Controller(spec)
