"""Stereo calibration from two recordings of a moving plain checkerboard.

    uv run python scripts/calibrate_checkerboard.py \
        --left  "<dir>/*.tif" --right "<dir>/*.bmp" \
        --squares 9 --square-mm 8 --out data/calibration/<name>/calibration.h5

The frame offset between the recordings is measured from the board motion (--offset overrides
it). Corner detection of all frames takes about 100 s on 32 cores and is cached next to --out.
Writes calibration.h5 / .json / .png in the format used by `calibration_file`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import asdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from stereodic.calibration import checkerboard as cb
from stereodic.calibration.calibrate import CalibrationOptions, calibrate_stereo
from stereodic.calibration.report import plot_residuals, save_calibration


def _detect(path: str, n: int) -> np.ndarray:
    return cb.detect_corners(cb.read_gray(path), n)


def _measure(job: tuple[str, np.ndarray], n: int, window: int) -> tuple[np.ndarray, int, float]:
    img = cb.read_gray(job[0])
    return cb.refine_corners(img, job[1], window), *cb.damaged_square(img, job[1], n)


def _ordered(measured: list, n: int, side: str) -> np.ndarray:
    pts, turns, ratios = (np.asarray(v) for v in zip(*measured))
    t = cb.common_turns(turns, ratios)
    print(f"{side}: corner order from the damaged square, {int((ratios >= 1.5).sum())}/{len(pts)} views show it, turns {t}")
    return np.asarray([cb.turn_corners(p, t, n) for p in pts])


def _detect_all(files: list[str], n: int, cache: Path, pool) -> np.ndarray:
    names = np.asarray([os.path.basename(f) for f in files])
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["names"], names) and z["corners"].shape[1] == n * n and str(z["folder"]) == os.path.dirname(files[0]):
                return z["corners"]
    corners = np.asarray(pool.map(partial(_detect, n=n), files, chunksize=16))
    np.savez_compressed(cache, corners=corners, names=names, folder=os.path.dirname(files[0]))
    return corners


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", required=True, help="glob of the left images")
    ap.add_argument("--right", required=True, help="glob of the right images")
    ap.add_argument("--squares", type=int, default=9, help="squares per side; inner corners = squares - 1")
    ap.add_argument("--square-mm", type=float, required=True,
                    help="side of one square; sets the scale of all results (see the label on the board or measure it)")
    ap.add_argument("--offset", type=int, default=None, help="left frame j + OFFSET pairs with right frame j (sorted order)")
    ap.add_argument("--views", type=int, default=120)
    ap.add_argument("--max-speed", type=float, default=1.0, help="largest corner speed of a usable view [px/frame]")
    ap.add_argument("--window", type=int, default=5, help="half size of the sub-pixel window [px]")
    ap.add_argument("--distortion", default="k1k2p1p2", choices=["k1k2p1p2", "k1k2p1p2k3", "rational"])
    ap.add_argument("--defect-px", type=float, default=0.15,
                    help="drop board corners whose median residual over all views is larger")
    ap.add_argument("--holdout", type=int, default=80, help="views kept out of the calibration to check it")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()

    n = args.squares - 1
    files = [sorted(glob.glob(p)) for p in (args.left, args.right)]
    for name, f in zip(("left", "right"), files):
        if not f:
            ap.error(f"no {name} images found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sizes = [cb.read_gray(f[0]).shape[::-1] for f in files]
    cv2.setNumThreads(1)  # parallel over images instead
    with Pool(args.workers) as pool:
        corners = [
            _detect_all(f, n, args.out.with_name(f"{args.out.stem}_corners_{side}.npz"), pool)
            for side, f in zip(("left", "right"), files)
        ]
        print("frames with a full board:", *(f"{np.isfinite(c[:, 0, 0]).sum()}/{len(c)}" for c in corners))

        rot = [cb.board_rotations(c, n, args.square_mm, s) for c, s in zip(corners, sizes)]
        found, table = cb.find_frame_offset(*rot)
        offset = found if args.offset is None else args.offset
        near = [r for r in table if abs(r[0] - offset) <= 1]
        print(f"measured offset {found}, used {offset}: {os.path.basename(files[0][max(offset, 0)])} <-> "
              f"{os.path.basename(files[1][max(-offset, 0)])}")
        for d, rms, corr in near:
            print(f"  offset {int(d)}: rotation difference {rms:.4f} deg, correlation {corr:.5f}")

        start = max(0, -offset)
        stop = min(len(files[1]), len(files[0]) - offset)
        jr = np.arange(start, stop)
        cl, cr = corners[0][jr + offset], corners[1][jr]
        sel, rest = cb.select_views(cl, cr, args.views, args.max_speed)
        rest = rest[np.unique(np.linspace(0, len(rest) - 1, min(args.holdout, len(rest))).astype(int))] if len(rest) else rest
        both = np.r_[sel, rest]
        measure = partial(_measure, n=n, window=args.window)
        ml = pool.map(measure, [(files[0][jr[i] + offset], cl[i]) for i in both])
        mr = pool.map(measure, [(files[1][jr[i]], cr[i]) for i in both])
    pl, pr = _ordered(ml, n, "left"), _ordered(mr, n, "right")
    k = len(sel)
    det = [[cb.to_detection(p, n, args.square_mm) for p in side[:k]] for side in (pl, pr)]
    opts = CalibrationOptions(distortion=args.distortion)
    result = calibrate_stereo(*det, *sizes, opts)
    bad = cb.defective_corners(result.pair_ids, result.residuals_left, result.residuals_right, n, args.defect_px)
    if len(bad) > n:
        raise SystemExit(f"{len(bad)} corners have a systematic residual: not a local board defect")
    if len(bad):
        print("defective board corners left out (row, col):", [(int(b) // n, int(b) % n) for b in bad])
        good = np.setdiff1d(np.arange(n * n), bad)
        det = [[d.subset(good) for d in side] for side in det]
        result = calibrate_stereo(*det, *sizes, opts)
    worst = max(result.view_rms_left.max(), result.view_rms_right.max())
    if worst > 1.0:
        raise SystemExit(f"a stereo pair has {worst:.1f} px RMS: wrong corner order or frame offset")
    check = asdict(cb.check_boards(result.calibration, pl[k:], pr[k:], n, args.square_mm)) if len(rest) else None
    save_calibration(args.out, result, extra={
        "views": [[os.path.basename(files[0][jr[i] + offset]), os.path.basename(files[1][jr[i]])] for i in sel],
        "board": {"type": "checkerboard", "squares": args.squares, "square_mm": args.square_mm},
        "sources": [args.left, args.right],
        "frame_offset": offset,
        "defective_corners": bad.tolist(),
        "options": {"distortion": args.distortion, "max_speed_px": args.max_speed, "window_px": args.window},
        "holdout": check,
    })
    plot_residuals(result, args.out.with_suffix(".png"))
    rep = result.report()
    keys = ("stereo_rms_px", "residual_left_rms_px", "residual_right_rms_px", "baseline_mm", "optical_axis_angle_deg", "n_corners")
    print(json.dumps({**{q: rep[q] for q in keys}, "pairs": len(result.pairs), "holdout": check, "written": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
