"""Shared pytest setup for the lightweight audit tests.

No dataset, training run, GPU, robomimic checkout, or network access is needed.
The C library tests are skipped automatically when ``checks/tedlib.so`` has not
been built (``make tedlib`` builds it).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("checks", "scripts"):
    path = str(ROOT / sub)
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


@pytest.fixture(scope="session")
def trajectory():
    """A small synthetic trajectory with a gripper closing and re-opening.

    The orientation rotates about x through 180 degrees, which is exactly the
    regime where the released rotvec TED implementation used to jump. Returns
    a dict so the same fixture can drive both the Python and C tests.
    """
    import numpy as np

    T = 80
    t = np.linspace(0, 1, T)
    pos = np.column_stack(
        [0.4 * np.sin(2 * np.pi * t), 0.1 * np.cos(2 * np.pi * t), 0.05 * t]
    )
    theta = np.linspace(np.deg2rad(150), np.deg2rad(210), T)
    quat = np.column_stack(
        [np.sin(theta / 2), np.zeros(T), np.zeros(T), np.cos(theta / 2)]
    )
    # Width = |q0 - q1|, so use opposite-signed joint positions. The gripper
    # is open by 0.08-0.12 and closed to 0.02 during frames 20:60, which gives
    # three contact segments under the midpoint rule.
    grip = np.column_stack([0.04 + 0.02 * t, -(0.04 + 0.02 * t)])
    grip[20:60] = [0.01, -0.01]
    return {"T": T, "pos": pos, "quat": quat, "grip": grip}
