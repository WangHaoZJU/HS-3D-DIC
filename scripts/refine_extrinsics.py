"""Correct the calibration for a small camera movement, from speckle matches of an experiment.

    uv run python scripts/refine_extrinsics.py --config configs/experiments/<name>.yaml \
        --out data/calibration/<name>/calibration_refined.h5

Matches several frames spread over the record (camera sway averages out), fits the relative
rotation on half of them and reports the epipolar error on the other half. The input is the
`calibration_file` of the config, or --calibration.
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "6")

import numpy as np  # noqa: E402

from stereodic.calibration.refine import epipolar_distance, refine_rotation  # noqa: E402
from stereodic.calibration.report import load_calibration, save_calibration  # noqa: E402
from stereodic.core.config import load_experiment  # noqa: E402
from stereodic.core.types import ROI  # noqa: E402


def _match(job):
    from stereodic.dic.mesh import make_poi_grid
    from stereodic.dic.stereo_match import options_from_config, stereo_match
    from stereodic.pipeline import _poi_mask, open_cameras

    cfg, calib, frame, max_znssd = job
    seq_l, seq_r = open_cameras(cfg)
    left, right = seq_l.read(frame), seq_r.read(frame)
    mask = _poi_mask(cfg, left.shape)
    pois = make_poi_grid(left.shape, cfg.dic.poi.subset_size, cfg.dic.poi.step, roi=ROI.from_list(cfg.roi), mask=mask)
    origins = [np.asarray(c.sensor_origin, dtype=np.float64) for c in (cfg.cameras.left, cfg.cameras.right)]
    m = stereo_match(left, right, pois, calib, options_from_config(cfg.dic), "numba", mask, tuple(origins))
    ok = np.isfinite(m.xy_right).all(axis=1) & (m.result.znssd <= max_znssd)
    return pois.xy[ok] + origins[0], m.xy_right[ok] + origins[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--calibration", type=Path, help="input calibration (default: calibration_file of the config)")
    ap.add_argument("--frames", type=int, default=32, help="frames to match; every second one is only used for checking")
    ap.add_argument("--max-znssd", type=float, default=0.2, help="use well matched (sharp) points only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    cfg = load_experiment(args.config)
    source = args.calibration or cfg.data_path(cfg.calibration_file)
    if source.resolve() == args.out.resolve():
        ap.error("--out must not overwrite the input calibration")
    calib = load_calibration(source)
    stop = cfg.frames.stop
    if stop is None:
        ap.error("frames.stop must be set in the config")
    ids = np.unique(np.linspace(cfg.frames.start, stop - 1, args.frames).astype(int))
    with get_context("spawn").Pool(args.workers) as pool:
        pts = pool.map(_match, [(cfg, calib, int(i), args.max_znssd) for i in ids], chunksize=1)
    fit, check = pts[::2], pts[1::2]
    r = refine_rotation(calib, *(np.vstack([p[k] for p in fit]) for k in (0, 1)))

    def per_frame(c, frames):
        return [float(epipolar_distance(c, a, b).mean()) for a, b in frames]

    def rms(c, frames):
        e = np.concatenate([epipolar_distance(c, a, b) for a, b in frames])
        return float(np.sqrt(np.mean(e**2)))

    report = {
        "rotation_correction_deg": r.rotation_deg.tolist(),
        "source": str(source),
        "fit_frames": ids[::2].tolist(),
        "check_frames": ids[1::2].tolist(),
        "check_mean_before_px": float(np.mean(per_frame(calib, check))),
        "check_mean_after_px": float(np.mean(per_frame(r.calibration, check))),
        "check_rms_before_px": rms(calib, check),
        "check_rms_after_px": rms(r.calibration, check),
        "check_frame_mean_after_px": per_frame(r.calibration, check),
    }
    save_calibration(args.out, r.calibration, extra={"refinement": report})
    print(json.dumps({**report, "matches_per_frame": [len(p[0]) for p in pts], "written": str(args.out)}, indent=1))


if __name__ == "__main__":
    main()
