"""Checkerboard helpers: frame alignment, corner orientation, view selection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stereodic.calibration import checkerboard as cb


def _rotations(n, seed=0):
    rng = np.random.default_rng(seed)
    w = np.cumsum(cv2.GaussianBlur(rng.normal(size=(n, 3)), (1, 31), 5), axis=0) * 0.05
    return np.stack([cv2.Rodrigues(v)[0] for v in w])


@pytest.mark.parametrize("offset", [137, 0, -90])
def test_frame_offset_between_cameras(offset):
    R = _rotations(1600)
    cam = cv2.Rodrigues(np.array([0.1, 0.45, -0.2]))[0]
    lo_l, lo_r = max(0, -offset), max(0, offset)  # left starts `offset` frames earlier
    left, right = R[lo_l : lo_l + 1200].copy(), cam @ R[lo_r : lo_r + 1200]
    left[300:320] = np.nan  # frames without a detected board
    right = right @ cv2.Rodrigues(np.array([0, 0, np.pi / 2]))[0]  # other corner order
    assert cb.find_frame_offset(left, right)[0] == offset


@pytest.mark.parametrize("turn", range(4))
def test_orientation_from_damaged_square(turn):
    q, n = 40, 8
    img = np.full((13 * q, 13 * q), 200, np.uint8)
    for r in range(9):
        for c in range(9):
            if (r + c) % 2 == 0:
                img[(r + 2) * q : (r + 3) * q, (c + 2) * q : (c + 3) * q] = 30
    img[2 * q : 2 * q + 25, 11 * q - 25 : 11 * q] = 200  # chipped top-right square
    g = cb.object_points(n, q)[:, :2] + 3 * q - 0.5
    order = np.rot90(np.arange(64).reshape(8, 8), turn).ravel()
    turns, ratio = cb.damaged_square(img, g[order], n)
    np.testing.assert_allclose(cb.turn_corners(g[order], turns, n), g)
    assert ratio > 3
    assert cb.damaged_square(img[: 10 * q], g[order], n) == (0, 0.0)  # corner squares cut by the border
    found = cb.detect_corners(img, n)
    fixed = cb.refine_corners(img, cb.turn_corners(found, cb.damaged_square(img, found, n)[0], n))
    np.testing.assert_allclose(fixed, g, atol=0.05)


def test_select_views_skips_fast_frames():
    base = cb.object_points(8, 40)[:, :2] + 100
    t = np.r_[np.zeros(20), np.arange(20) * 9.0, np.full(20, 171.0)]
    c = base[None] + t[:, None, None]
    sel, rest = cb.select_views(c, c, 2, 1.0)
    assert not np.any((np.r_[sel, rest] >= 21) & (np.r_[sel, rest] <= 38))
    assert (sel < 20).sum() == 1


def test_common_turns_ignores_unclear_views_and_rejects_conflicts():
    assert cb.common_turns([1, 0, 1], [3.0, 0.0, 2.0]) == 1
    with pytest.raises(ValueError, match="changes"):
        cb.common_turns([1, 2], [3.0, 3.0])


def test_defective_corner_is_the_one_with_a_common_residual():
    rng = np.random.default_rng(1)
    ids = [np.arange(64)] * 30
    left, right = ([rng.normal(0, 0.1, (64, 2)) for _ in ids] for _ in range(2))
    for r in right:
        r[5, 1] -= 0.35
    assert cb.defective_corners(ids, left, right, 8, 0.15).tolist() == [5]
