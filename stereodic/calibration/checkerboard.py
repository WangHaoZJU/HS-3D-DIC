"""Plain checkerboard calibration from two freely moving, unaligned recordings.

A checkerboard has no markers, so three things ChArUco gives for free are solved here:

* corner order: `findChessboardCornersSB` fixes the handedness but not the 90-degree
  orientation. The orientation is taken from the one damaged/marked corner square, which
  has the largest gray-level spread of the four (see `damaged_square`);
* frame alignment: the rotation angle of the board between frames i and i+k does not depend
  on the camera, so it is the same signal in both recordings (see `find_frame_offset`);
* view selection: slow, well spread poses are picked from thousands of video frames.

Corner id = row * n + col, object points in mm with z = 0 on the board.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..core.types import StereoCalibration
from ..recon.triangulate import triangulate
from .detect import BoardDetection


def read_gray(path: str | Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    return img


def object_points(n: int, square_mm: float) -> np.ndarray:
    c, r = np.meshgrid(np.arange(n), np.arange(n))
    return np.c_[c.ravel() * square_mm, r.ravel() * square_mm, np.zeros(n * n)].astype(np.float64)


def detect_corners(image: np.ndarray, n: int) -> np.ndarray:
    """All n x n inner corners (n*n, 2), or NaN if the full board is not visible."""
    img = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    ok, c = cv2.findChessboardCornersSB(img, (n, n), cv2.CALIB_CB_NORMALIZE_IMAGE)
    return c.reshape(-1, 2).astype(np.float64) if ok else np.full((n * n, 2), np.nan)


def refine_corners(image: np.ndarray, corners: np.ndarray, window: int = 5) -> np.ndarray:
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    p = corners.astype(np.float32).reshape(-1, 1, 2).copy()
    return cv2.cornerSubPix(image.astype(np.float32), p, (window, window), (-1, -1), crit).reshape(-1, 2).astype(np.float64)


def damaged_square(image: np.ndarray, corners: np.ndarray, n: int) -> tuple[int, float]:
    """Which corner square is damaged: (turns, spread ratio).

    `turns` counts clockwise from the square next to corner (row 0, col n-1); pass it to
    `turn_corners`. The ratio compares the two largest gray-level spreads of the four squares
    (near 1: not identified); it is 0 if a corner square is cut by the image border.
    """
    grid = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2).astype(np.float32)
    H, _ = cv2.findHomography(grid, corners.astype(np.float32))
    u = np.linspace(-0.35, 0.35, 15)
    local = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    a, b = -0.5, n - 0.5
    limit = np.array(image.shape[::-1]) - 1
    spread = []
    for centre in ((b, a), (b, b), (a, b), (a, a)):  # top right, then clockwise
        p = cv2.perspectiveTransform((local + centre)[None].astype(np.float32), H)[0]
        if p.min() < 0 or np.any(p > limit):
            return 0, 0.0
        spread.append(cv2.remap(image, p[:, :1], p[:, 1:], cv2.INTER_LINEAR).astype(np.float64).std())
    s = np.sort(spread)
    return int(np.argmax(spread)), float(s[-1] / max(s[-2], 0.1))


def turn_corners(corners: np.ndarray, turns: int, n: int) -> np.ndarray:
    """Reorder corners so that the damaged square is next to corner (row 0, col n-1)."""
    return corners[np.rot90(np.arange(n * n).reshape(n, n), turns).ravel()]


def common_turns(turns: np.ndarray, ratios: np.ndarray, min_ratio: float = 1.5) -> int:
    """The corner order of one camera's recording; every view that shows it must agree.

    Views with a cut corner square cannot be checked this way and follow the others. A wrong
    order there cannot go unnoticed: it gives a stereo residual of many pixels.
    """
    seen = np.asarray(turns)[np.asarray(ratios) >= min_ratio]
    if not seen.size:
        raise ValueError("damaged corner square not identified in any view")
    if np.any(seen != seen[0]):
        raise ValueError(f"corner order changes within the recording (turns {np.bincount(seen, minlength=4).tolist()})")
    return int(seen[0])


# --------------------------------------------------------------------- alignment
def board_rotations(corners: np.ndarray, n: int, square_mm: float, image_size: tuple[int, int]) -> np.ndarray:
    """Board orientation per frame (F, 3, 3) from a rough single-camera calibration."""
    obj = object_points(n, square_mm).astype(np.float32)
    obj[:, :2] -= obj[:, :2].mean(axis=0)
    ok = np.nonzero(np.isfinite(corners[:, 0, 0]))[0]
    use = ok[np.linspace(0, len(ok) - 1, min(45, len(ok))).astype(int)]
    pts = [corners[i].astype(np.float32).reshape(-1, 1, 2) for i in use]
    _, K, D, _, _ = cv2.calibrateCamera([obj] * len(use), pts, image_size, None, None, flags=cv2.CALIB_FIX_K3)
    R = np.full((len(corners), 3, 3), np.nan)
    for i in ok:
        _, rvec, _ = cv2.solvePnP(obj, corners[i].astype(np.float32), K, D)
        R[i] = cv2.Rodrigues(rvec)[0]
    return R


def rotation_steps(R: np.ndarray, k: int) -> np.ndarray:
    """Rotation angle [deg] between frames i and i+k, modulo the 90-degree board symmetry."""
    M = np.einsum("nji,njk->nik", R[:-k], R[k:])
    traces = [np.einsum("nij,ij->n", M, cv2.Rodrigues(np.array([0.0, 0.0, q * np.pi / 2]))[0]) for q in range(4)]
    return np.degrees(np.arccos(np.clip((np.max(traces, axis=0) - 1) / 2, -1, 1)))


def find_frame_offset(R_left: np.ndarray, R_right: np.ndarray, k: int = 10, min_overlap: int = 500) -> tuple[int, np.ndarray]:
    """Offset d such that left frame j + d and right frame j are the same instant.

    Also returns a table (offset, RMS difference [deg], correlation) over all tested offsets.
    """
    a, b = rotation_steps(R_left, k), rotation_steps(R_right, k)
    table = []
    for d in range(-len(b) + 1, len(a)):
        lo, hi = max(0, -d), min(len(b), len(a) - d)
        if hi - lo < min_overlap:
            continue
        x, y = a[lo + d : hi + d], b[lo:hi]
        q = np.isfinite(x) & np.isfinite(y)
        if q.sum() < min_overlap // 2 or x[q].std() < 1e-3 or y[q].std() < 1e-3:
            continue
        table.append((d, np.sqrt(np.mean((x[q] - y[q]) ** 2)), np.corrcoef(x[q], y[q])[0, 1]))
    if not table:
        raise ValueError("recordings do not overlap enough to find the frame offset")
    table = np.asarray(table)
    return int(table[np.argmax(table[:, 2]), 0]), table  # correlation: robust to long static parts


# --------------------------------------------------------------------- selection
def _speed(c: np.ndarray) -> np.ndarray:
    """Largest corner speed per frame [px/frame] (central difference), inf where unknown."""
    s = np.full(len(c), np.inf)
    d = np.linalg.norm(c[2:] - c[:-2], axis=2).max(axis=1) / 2
    s[1:-1] = np.where(np.isfinite(d), d, np.inf)
    return s


def select_views(left: np.ndarray, right: np.ndarray, count: int, max_speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Slow frames seen by both cameras: (selected spread poses, all other slow frames)."""
    ok = np.isfinite(left[:, 0, 0]) & np.isfinite(right[:, 0, 0])
    cand = np.nonzero(ok & (np.maximum(_speed(left), _speed(right)) < max_speed))[0]
    if not len(cand):
        raise ValueError("no frame pair is slow enough")
    n = int(round(np.sqrt(left.shape[1])))
    outer = [0, n - 1, n * (n - 1), n * n - 1]
    feats = []
    for c in (left[cand], right[cand]):
        m = c.mean(axis=1)
        feats += [m, 2 * np.linalg.norm(c[:, outer] - m[:, None], axis=2)]  # position, size and tilt
    f = np.concatenate(feats, axis=1)
    picked, dist = [0], np.linalg.norm(f - f[0], axis=1)
    while len(picked) < min(count, len(cand)):  # farthest-point sampling
        picked.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(f - f[picked[-1]], axis=1))
    sel = np.sort(cand[picked])
    return sel, np.setdiff1d(cand, sel)


def to_detection(corners: np.ndarray, n: int, square_mm: float) -> BoardDetection:
    return BoardDetection(np.arange(n * n), corners, object_points(n, square_mm))


# -------------------------------------------------------------------- validation
def defective_corners(ids: list[np.ndarray], left: list[np.ndarray], right: list[np.ndarray], n: int, limit_px: float) -> np.ndarray:
    """Corners whose median residual over all views exceeds `limit_px` in either camera.

    Detection noise averages out over the views; what remains at a single corner is a
    printing defect or damage of the board.
    """
    bad = np.zeros(n * n, dtype=bool)
    all_ids = np.concatenate(ids)
    for res in (np.vstack(left), np.vstack(right)):
        for k in np.unique(all_ids):
            bad[k] |= np.linalg.norm(np.median(res[all_ids == k], axis=0)) > limit_px
    return np.nonzero(bad)[0]


@dataclass
class BoardCheck:
    """Triangulated boards that were not used for the calibration."""

    views: int
    pitch_rms_mm: float  # distance of neighbouring corners minus the square size
    scale_error_percent: float
    flatness_rms_mm: float
    epipolar_rms_px: float  # reprojection error of the triangulated corners


def check_boards(calib: StereoCalibration, left: np.ndarray, right: np.ndarray, n: int, square_mm: float) -> BoardCheck:
    pitch, flat, rep = [], [], []
    for a, b in zip(left, right):
        tri = triangulate(calib, a, b)
        X = tri.X
        G = X.reshape(n, n, 3)
        pitch.append(np.r_[np.linalg.norm(np.diff(G, axis=0), axis=2).ravel(), np.linalg.norm(np.diff(G, axis=1), axis=2).ravel()])
        flat.append(np.linalg.svd(X - X.mean(axis=0))[1][2] / n)
        rep.append(np.r_[np.linalg.norm(tri.residual_left, axis=1), np.linalg.norm(tri.residual_right, axis=1)])
    d = np.concatenate(pitch) - square_mm
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    return BoardCheck(len(left), rms(d), float(100 * d.mean() / square_mm), rms(flat), rms(rep))
