"""Unit tests for the metric implementations in ``scripts/metrics.py``.

These are pure NumPy/SciPy checks on synthetic trajectories; they do not need
any robomimic dataset. The regression tests target the December 2026
orientation correction: the corrected TED must be sign/rotation invariant and
must not jump when the rotation passes 180 degrees, unlike the old rotvec
version.
"""

import numpy as np
import pytest

import metrics as M


def _straight(T):
    t = np.linspace(0.0, 1.0, T)
    return np.column_stack([t, np.zeros(T), np.zeros(T)])


def test_path_length_and_norm():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    assert M.path_length(pos) == pytest.approx(3.0)
    assert M.path_length_norm(pos) == pytest.approx(1.5)


def test_mean_jerk_is_zero_for_constant_velocity():
    T = 30
    t = np.arange(T) * M.DT
    pos = np.column_stack([0.2 * t, -0.1 * t, 0.05 * t])
    assert M.mean_jerk(pos) == pytest.approx(0.0, abs=1e-9)


def test_mean_jerk_is_zero_for_very_short_trajectories():
    assert M.mean_jerk(np.zeros((3, 3))) == 0.0


def test_mean_jerk_increases_for_oscillating_trajectory():
    T = 40
    t = np.arange(T) * M.DT
    smooth = np.column_stack([0.2 * t, np.zeros(T), np.zeros(T)])
    jerky = np.column_stack([0.2 * t + 0.01 * np.sin(30 * t), np.zeros(T), np.zeros(T)])
    assert M.mean_jerk(jerky) > M.mean_jerk(smooth)


def test_sal_badness_grows_with_duration_at_fixed_speed():
    """SAL's raw spectral arc grows with the number of frames (the length
    confound the paper controls for); sal_norm removes the episode duration."""
    sal_11 = M.sal(_straight(11))
    sal_41 = M.sal(_straight(41))
    assert sal_41 > sal_11
    assert M.sal_norm(_straight(41)) < M.sal_norm(_straight(11))


def test_sal_is_invariant_to_rigid_rotation():
    pos = _straight(21) + np.array([0.1, -0.2, 0.3])
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert M.sal(pos @ rot.T) == pytest.approx(M.sal(pos))


def test_sal_norm_is_sal_per_timestep():
    pos = _straight(21)
    assert M.sal_norm(pos) == pytest.approx(M.sal(pos) / (len(pos) - 1))


def test_contact_segments_midpoint_rule():
    # width 0.08 open, 0.02 closed, 0.08 open; midpoint threshold is 0.05
    grip = np.array([[0.08, 0.0]] * 2 + [[0.02, 0.0]] * 2 + [[0.08, 0.0]] * 2)
    assert M.contact_segments(grip) == [(0, 2), (2, 4), (4, 6)]


def test_contact_segments_fixed_threshold():
    grip = np.array([[0.08, 0.0], [0.02, 0.0], [0.02, 0.0], [0.08, 0.0]])
    assert M.contact_segments(grip, thresh=0.05) == [(0, 1), (1, 3), (3, 4)]


def test_contact_segments_single_run_is_whole_trajectory():
    grip = np.full((8, 2), 0.03)
    assert M.contact_segments(grip) == [(0, 8)]


def test_bezier_envelope_reproduces_linear_data_when_all_points_are_control_points():
    # n = K0 = 10: the greedy refinement keeps every sample, so a straight line
    # must be reproduced exactly.
    pos = _straight(10)
    env = M.bezier_envelope(pos)
    assert env.shape == pos.shape
    np.testing.assert_allclose(env, pos, atol=1e-12)


def test_bezier_envelope_is_close_to_a_straight_line():
    pos = _straight(80)
    env = M.bezier_envelope(pos)
    assert env.shape == pos.shape
    np.testing.assert_allclose(env[:, 1:], 0.0, atol=1e-12)
    np.testing.assert_allclose(env[:, 0], pos[:, 0], atol=0.02)


def test_bezier_envelope_short_segment_is_copied():
    pos = _straight(3)
    env = M.bezier_envelope(pos)
    np.testing.assert_allclose(env, pos)


def test_ted_is_finite_and_positive(trajectory):
    pos, q, g = trajectory["pos"], trajectory["quat"], trajectory["grip"]
    value = M.ted(pos, q, g)
    assert np.isfinite(value) and value > 0


def test_ted_norm_is_ted_per_timestep(trajectory):
    pos, q, g = trajectory["pos"], trajectory["quat"], trajectory["grip"]
    assert M.ted_norm(pos, q, g) == pytest.approx(M.ted(pos, q, g) / (len(pos) - 1))


def test_ted_is_invariant_to_quaternion_sign(trajectory):
    """q and -q are the same rotation; the corrected score must not care."""
    pos, q, g = trajectory["pos"], trajectory["quat"], trajectory["grip"]
    qneg = q.copy()
    qneg[::2] *= -1.0
    assert M.ted(pos, q, g) == pytest.approx(M.ted(pos, qneg, g), rel=1e-12)


def test_ted_does_not_jump_when_rotation_crosses_pi(trajectory):
    """The regression behind the December 2026 correction: a smooth rotation
    through 180 degrees inflated the old rotvec-based score by treating the
    sign flip as motion. The corrected TED must be much smaller here."""
    pos, q, g = trajectory["pos"], trajectory["quat"], trajectory["grip"]
    corrected = M.ted(pos, q, g)
    old = M.ted_rotvec(pos, q, g)
    assert old > corrected
    assert corrected < 0.25 * old


def test_ted_old_rotvec_is_kept_for_reproduction(trajectory):
    pos, q, g = trajectory["pos"], trajectory["quat"], trajectory["grip"]
    assert np.isfinite(M.ted_rotvec(pos, q, g))


def test_ted_is_invariant_to_global_rotation_of_positions_and_orientation(trajectory):
    """Rotating the whole world (positions and quaternions) must not change
    the corrected score, because it only compares positions and relative
    rotations."""
    from scipy.spatial.transform import Rotation as R

    pos, q, g = trajectory["pos"], trajectory["quat"], trajectory["grip"]
    world = R.from_euler("xyz", [35.0, -20.0, 70.0], degrees=True)
    pos_rot = world.apply(pos)
    q_rot = (world * R.from_quat(q)).as_quat()
    assert M.ted(pos, q, g) == pytest.approx(M.ted(pos_rot, q_rot, g), rel=1e-9)


def test_all_metric_registry():
    assert set(M.ALL) == {
        "ted", "ted_norm", "sal", "sal_norm", "jerk", "path_len", "path_len_norm"
    }
