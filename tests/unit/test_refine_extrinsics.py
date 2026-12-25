"""Relative rotation correction from matched points."""

from __future__ import annotations

import cv2
import numpy as np

from stereodic.calibration.camera_model import project_stereo
from stereodic.calibration.refine import epipolar_distance, refine_rotation
from stereodic.core.types import StereoCalibration
from stereodic.synth.stereo import make_stereo_scene


def test_recovers_an_observable_rotation_and_leaves_the_rest():
    cal = make_stereo_scene().calibration()
    g = np.stack(np.meshgrid(np.linspace(-10, 10, 25), np.linspace(-8, 8, 25)), -1).reshape(-1, 2)
    X = np.column_stack([g, 250 + 0.4 * g[:, 0] + 0.2 * g[:, 1]])
    axis = np.cross(cal.t_RL, [0.0, 0.0, 1.0])
    axis /= np.linalg.norm(axis)
    true = np.array([0.01, 0.0, 0.02])
    true -= axis * (axis @ true)  # no vergence part: that one is not observable
    dR = cv2.Rodrigues(np.radians(true))[0]
    moved = StereoCalibration(left=cal.left, right=cal.right, R_RL=dR @ cal.R_RL, t_RL=dR @ cal.t_RL)
    a, b = project_stereo(moved, X)
    b = b + np.random.default_rng(0).normal(0, 0.02, b.shape)
    r = refine_rotation(cal, a, b)
    assert abs(r.mean_before_px) > 0.2
    assert abs(r.mean_after_px) < 0.005
    assert r.rms_after_px < 0.025
    np.testing.assert_allclose(r.rotation_deg, true, atol=3e-3)
    assert abs(axis @ r.rotation_deg) < 1e-12
    assert np.isclose(r.calibration.baseline_mm, cal.baseline_mm)
    assert np.abs(epipolar_distance(moved, *project_stereo(moved, X))).max() < 1e-6
