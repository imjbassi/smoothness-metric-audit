"""Tests for the C library in ``checks/tedlib.c`` and the ``checks/lib.py`` ABI.

Skipped automatically if ``checks/tedlib.so`` has not been built. On Linux
(macOS/WSL) run ``make tedlib``; on Windows the Makefile is not available, so
compile ``checks/tedlib.c`` with a C compiler to a shared library of the same
name. CI builds it with ``make tedlib`` when a compiler is present.

The important cross-checks are:
  * C ``rinse`` (corrected orientation, exact DTW) agrees with the pure-Python
    ``scripts/metrics.ted`` implementation on the same synthetic trajectory;
  * the batch wrappers handle multiple rollouts, which only works if the
    ``int64_t`` offset ABI matches the ``np.int64`` arrays passed by lib.py.
"""

import ctypes
import types
from pathlib import Path

import numpy as np
import pytest

import metrics as M

SO_PATH = Path(__file__).resolve().parents[1] / "checks" / "tedlib.so"


@pytest.fixture(scope="module")
def lib():
    if not SO_PATH.exists():
        pytest.skip("checks/tedlib.so not built; run `make tedlib`")
    import lib as lib_module

    return lib_module


def _dataset(lib, trajectory):
    pos, grip = trajectory["pos"], trajectory["grip"]
    T = len(pos)
    off = np.array([0, T], dtype=np.int64)

    def sl(i):
        return slice(int(off[i]), int(off[i + 1]))

    D = types.SimpleNamespace(
        pos=pos,
        grip=grip,
        act=np.zeros((T, 7)),
        N=1,
        off=off,
        sl=sl,
    )
    D.segs, D.segoff = lib.segments_all(D)
    return D


def test_auroc_perfect_reversed_and_tied(lib):
    y = np.array([1, 1, 0, 0])
    s = np.array([0.1, 0.2, 0.3, 0.4])
    assert lib.auroc(y, s) == pytest.approx(1.0)
    assert lib.auroc(y, -s) == pytest.approx(0.0)
    assert lib.auroc(np.array([1, 0]), np.array([1.0, 1.0])) == pytest.approx(0.5)


def test_rotation_helpers(lib):
    q = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    mats = lib.matrix(q)
    np.testing.assert_allclose(
        mats @ np.transpose(mats, (0, 2, 1)), np.broadcast_to(np.eye(3), mats.shape), atol=1e-12
    )
    assert lib.geo(q[0], -q[0]) == pytest.approx(0.0, abs=1e-12)
    assert lib.geo(q[0], q[1]) == pytest.approx(np.pi / 2, abs=1e-12)


def test_segments_all_matches_python_contact_segments(lib, trajectory):
    D = _dataset(lib, trajectory)
    expected = M.contact_segments(trajectory["grip"])
    assert D.segs.tolist() == [list(pair) for pair in expected]


def test_c_rinse_matches_python_ted(lib, trajectory):
    """Cross-implementation check of the corrected orientation handling."""
    D = _dataset(lib, trajectory)
    c_score = lib.rinse(D, trajectory["quat"])
    py_score = M.ted(trajectory["pos"], trajectory["quat"], trajectory["grip"])
    assert c_score.shape == (1,)
    assert c_score[0] == pytest.approx(py_score, rel=1e-9, abs=1e-12)


def test_c_rinse_matches_python_ted_across_segments(lib):
    """A second, non-monotone trajectory with several gripper segments."""
    rng = np.random.default_rng(3)
    T = 60
    t = np.linspace(0, 1, T)
    pos = np.column_stack(
        [
            0.4 * np.sin(2 * np.pi * t) + 0.02 * rng.standard_normal(T),
            0.1 * np.cos(2 * np.pi * t) + 0.02 * rng.standard_normal(T),
            0.05 * t + 0.01 * rng.standard_normal(T),
        ]
    )
    ang = np.cumsum(rng.normal(0.12, 0.15, size=(T, 3)), axis=0)
    q = []
    for a in ang:
        n = np.linalg.norm(a)
        q.append(np.r_[np.sin(n / 2) * a / n, np.cos(n / 2)] if n > 1e-9 else [0, 0, 0, 1])
    quat = np.array(q)
    grip = np.column_stack([0.04 + 0.02 * t, -(0.04 + 0.02 * t)])
    grip[15:45] = [0.01, -0.01]
    off = np.array([0, T], dtype=np.int64)
    D = types.SimpleNamespace(
        pos=pos,
        grip=grip,
        act=np.zeros((T, 7)),
        N=1,
        off=off,
        sl=lambda i: slice(int(off[i]), int(off[i + 1])),
    )
    D.segs, D.segoff = lib.segments_all(D)
    assert len(D.segs) > 1
    assert lib.rinse(D, quat)[0] == pytest.approx(
        M.ted(pos, quat, grip), rel=1e-9, abs=1e-12
    )


def test_c_batch_wrappers_handle_multiple_rollouts(lib, trajectory):
    """Offsets are int64 and must survive a 64-bit -> C ABI round trip."""
    T = trajectory["T"]
    pos2 = trajectory["pos"] + np.array([0.05, -0.03, 0.01])
    pos = np.vstack([trajectory["pos"], pos2])
    q = np.vstack([trajectory["quat"], trajectory["quat"]])
    grip = np.vstack([trajectory["grip"], trajectory["grip"]])
    off = np.array([0, T, 2 * T], dtype=np.int64)
    D = types.SimpleNamespace(
        pos=pos,
        grip=grip,
        act=np.zeros((2 * T, 7)),
        N=2,
        off=off,
        sl=lambda i: slice(int(off[i]), int(off[i + 1])),
    )
    D.segs, D.segoff = lib.segments_all(D)
    # Three contact segments per rollout, stored consecutively: offsets 0, 3, 6.
    assert D.segoff.tolist() == [0, 3, 6]
    assert len(D.segs) == 6
    Z = np.ascontiguousarray(np.hstack([pos, q]), dtype=np.float64)
    batch = lib.ted_batch(D, Z)
    exact = lib.ted_exact(D, Z)
    assert batch.shape == (2,)
    assert np.all(np.isfinite(batch)) and np.all(batch > 0)
    np.testing.assert_allclose(batch, exact, rtol=1e-12, atol=1e-14)
    assert ctypes.sizeof(ctypes.c_long) in (4, 8)  # documentation only


def test_ted_exact_on_known_cost_matrix(lib):
    """Exact DTW on a diagonal cost matrix is the diagonal sum / path length."""
    n = 3
    cost = np.full((n, n), 9.0)
    cost[np.arange(n), np.arange(n)] = 1.0
    total = ctypes.c_double()
    steps = ctypes.c_int()
    value = lib._lib.ted_exact(cost, n, ctypes.byref(total), ctypes.byref(steps))
    assert value == pytest.approx(1.0)
    assert steps.value == n
