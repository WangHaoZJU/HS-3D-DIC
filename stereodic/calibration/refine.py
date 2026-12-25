"""Correct a small camera movement after the calibration, from matches on the specimen itself.

Matched points must satisfy the epipolar constraint; a constant violation means the cameras
moved relative to each other. Only the relative rotation is adjusted, the translation and all
intrinsics stay. A rotation in the plane of the two optical axes (vergence) hardly changes the
epipolar error but shifts the depth; matches on one flat specimen cannot determine it (it
would absorb small lens-model errors), so it is kept at zero and only the other two angles
are fitted. A real vergence change is therefore not corrected.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..core.types import StereoCalibration
from .camera_model import fundamental_matrix, pixel_to_normalized


def epipolar_distance(calib: StereoCalibration, xy_left: np.ndarray, xy_right: np.ndarray) -> np.ndarray:
    """Signed distance [px] of the right points from the epipolar lines of the left points."""
    h = []
    for cam, xy in ((calib.left, xy_left), (calib.right, xy_right)):
        u = pixel_to_normalized(cam, np.asarray(xy, dtype=np.float64)) @ cam.K[:2, :2].T + cam.K[:2, 2]
        h.append(np.column_stack([u, np.ones(len(u))]))
    line = h[0] @ fundamental_matrix(calib).T
    return (line * h[1]).sum(axis=1) / np.hypot(line[:, 0], line[:, 1])


@dataclass
class ExtrinsicRefinement:
    calibration: StereoCalibration
    rotation_deg: np.ndarray  # correction applied after R_RL, about the right camera axes
    mean_before_px: float
    mean_after_px: float
    rms_before_px: float
    rms_after_px: float


def refine_rotation(
    calib: StereoCalibration, xy_left: np.ndarray, xy_right: np.ndarray, noise_px: float = 0.05
) -> ExtrinsicRefinement:
    ok = np.isfinite(xy_left).all(axis=1) & np.isfinite(xy_right).all(axis=1)
    a, b = np.asarray(xy_left)[ok], np.asarray(xy_right)[ok]
    if len(a) < 50:
        raise ValueError(f"only {len(a)} matches, need >= 50")

    def turned(w_deg: np.ndarray) -> StereoCalibration:
        dR = cv2.Rodrigues(np.radians(np.asarray(w_deg, dtype=np.float64)))[0]
        # the right camera turns about its own centre: both R and t are rotated
        return StereoCalibration(left=calib.left, right=calib.right, R_RL=dR @ calib.R_RL, t_RL=dR @ calib.t_RL)

    vergence_axis = np.cross(calib.t_RL, [0.0, 0.0, 1.0])  # normal to baseline and right optical axis
    vergence_axis /= np.linalg.norm(vergence_axis)
    basis = np.linalg.svd(vergence_axis[None])[2][1:].T  # (3, 2), the two observable axes
    fit = least_squares(
        lambda u: epipolar_distance(turned(basis @ u), a, b) / noise_px, np.zeros(2), loss="soft_l1", x_scale=0.01
    )
    w = basis @ fit.x
    out = turned(w)
    e0, e1 = epipolar_distance(calib, a, b), epipolar_distance(out, a, b)
    rms = lambda e: float(np.sqrt(np.mean(e**2)))  # noqa: E731
    return ExtrinsicRefinement(out, w, float(e0.mean()), float(e1.mean()), rms(e0), rms(e1))
