"""Gaussian smoothing before matching: sequence view, hashing and effect on the sub-pixel gain."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stereodic.core.config import DICConfig, InterpolationConfig, config_hash
from stereodic.core.types import ROI
from stereodic.dic.temporal import TemporalMatchOptions, TemporalTracker
from stereodic.io.sequence import SmoothedSequence, open_sequence


def test_smoothed_sequence_smooths_before_the_crop(tmp_path):
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (40, 50), dtype=np.uint8) for _ in range(3)]
    for k, f in enumerate(frames):
        cv2.imwrite(str(tmp_path / f"f{k}.png"), f)
    base = open_sequence(tmp_path, "*.png", frame_offset=1)
    seq = SmoothedSequence(base, 1.0)
    assert (len(seq), seq.frame_shape, seq.frame_name(0)) == (2, (40, 50), base.frame_name(0))
    full = cv2.GaussianBlur(frames[1].astype(np.float32), (0, 0), 1.0)
    np.testing.assert_array_equal(seq.read(0), full)
    np.testing.assert_array_equal(seq.read(0, ROI(5, 6, 20, 10)), full[6:16, 5:25])
    assert seq.read(0).dtype == seq.dtype
    with pytest.raises(ValueError):
        SmoothedSequence(base, 0.0)


def test_default_leaves_earlier_result_hashes_valid():
    old = InterpolationConfig().model_dump(mode="json")
    del old["prefilter_sigma_px"]
    assert config_hash(InterpolationConfig()) == config_hash(old)
    assert config_hash(InterpolationConfig(prefilter_sigma_px=1.0)) != config_hash(old)


def _speckle(shift: float) -> np.ndarray:
    """Sharp dots (radius ~1.5 px) averaged over square pixels, moved by `shift` px in x."""
    s, n = 10, 160
    rng = np.random.default_rng(3)
    img = np.full((n * s, n * s), 40, np.uint8)
    for x, y in rng.uniform(0, n * s, (2600, 2)):
        cv2.circle(img, (int(round(x + shift * s)), int(round(y))), 15, 200, -1)
    return np.rint(img.reshape(n, s, n, s).mean((1, 3)))


def test_smoothing_reduces_the_gain_error():
    g = np.arange(40, 121, 16, dtype=float)
    centers = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    options = TemporalMatchOptions.from_config(DICConfig())
    shifts = np.array([-0.2, -0.1, 0.1, 0.2])

    def gain(sigma: float) -> np.ndarray:
        def smooth(im):
            return cv2.GaussianBlur(im, (0, 0), sigma) if sigma else im

        tracker = TemporalTracker(smooth(_speckle(0.0)), centers, options, "numba")
        moved = np.array([(tracker.solve_frame(smooth(_speckle(d)), None).xy - centers)[:, 0] for d in shifts])
        return (shifts[:, None] * moved).sum(0) / (shifts**2).sum()

    # detail already aliased by the pixel sampling cannot be filtered out afterwards, so a
    # small error remains; the interpolation part goes
    raw, smoothed = gain(0.0), gain(1.0)
    assert abs(raw.mean() - 1) > 0.02
    assert abs(smoothed.mean() - 1) < 0.006
    assert smoothed.std() < 0.6 * raw.std()
