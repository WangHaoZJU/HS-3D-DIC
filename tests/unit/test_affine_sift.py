"""Affine SIFT initialisation for views that differ strongly."""

from __future__ import annotations

import cv2
import numpy as np

from stereodic.dic.stereo_match import sift_matches


def test_affine_sift_matches_an_oblique_rotated_view():
    rng = np.random.default_rng(3)
    img = np.full((420, 420), 170.0, np.float32)
    for x, y in rng.uniform(0, 420, (3500, 2)):
        cv2.circle(img, (int(x), int(y)), 3, 30.0, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.uint8)
    a = np.radians(35)
    A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([1.0, 0.5])
    M = np.column_stack([A, np.array([230.0, 230.0]) - A @ np.array([210.0, 210.0])])
    view = cv2.warpAffine(img, M, (460, 460), flags=cv2.INTER_AREA, borderValue=120)

    def correct(m, tol=1.5):
        return int((np.linalg.norm(m.left @ M[:, :2].T + M[:, 2] - m.right, axis=1) < tol).sum()) if len(m.left) else 0

    plain, affine = (sift_matches(img, view, affine=k) for k in (False, True))
    assert correct(affine) > 300
    assert correct(affine) > 5 * correct(plain)
    assert correct(affine, 4.0) > 0.98 * len(affine.left)  # coarse positions, but no wrong speckles
