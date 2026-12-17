"""Split a multi-frame TIFF (high-speed camera export) into a folder of single-frame TIFFs.

The DIC scripts read a folder of single-frame images. Camera software often exports one
large multi-page TIFF instead; this writes each frame as its own uncompressed TIFF, keeping
the original bit depth, and reading one frame at a time so a multi-GB file fits in memory.

    uv run python scripts/split_tiff.py D:/rec/f1003_steady.tif
    uv run python scripts/split_tiff.py rec.tif --out f1003_steady --start 0 --stop 4000

Output: <out>/frame_000000.tif, frame_000001.tif, ... (default <out> = file name without
.tif, next to the input). Also prints the frame count, size, bit depth and how many pixels
of the first frame are saturated.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import tifffile


def frame_source(tf: tifffile.TiffFile):
    """Return (n_frames, read(i)) for either one page per frame or one N-D page/series."""
    pages = tf.pages
    if len(pages) > 1:
        first = pages[0]
        if len(first.shape) != 2:
            raise SystemExit(f"expected grayscale frames, page 0 has shape {first.shape}")
        return len(pages), lambda i: pages[i].asarray()
    series = tf.series[0]
    if len(series.shape) == 2:
        return 1, lambda i: series.asarray()
    if len(series.shape) != 3:
        raise SystemExit(f"unsupported TIFF layout: series shape {series.shape}")
    arr = series.asarray(out="memmap")  # one big page: map it instead of loading it
    return arr.shape[0], lambda i: np.asarray(arr[i])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="multi-frame .tif/.tiff file")
    ap.add_argument("--out", help="output folder (default: input name without extension)")
    ap.add_argument("--start", type=int, default=0, help="first frame to write")
    ap.add_argument("--stop", type=int, help="stop before this frame")
    ap.add_argument("--every", type=int, default=1, help="write every n-th frame")
    a = ap.parse_args()

    src = Path(a.src)
    if src.suffix.lower() not in (".tif", ".tiff"):
        raise SystemExit(f"{src.name}: not a TIFF. Export .cine recordings as TIFF from the camera software.")
    out = Path(a.out) if a.out else src.with_suffix("")
    if out.exists() and any(out.glob("*.tif")):
        raise SystemExit(f"{out} already has .tif files; pick another --out or empty it first")
    out.mkdir(parents=True, exist_ok=True)

    with tifffile.TiffFile(src) as tf:
        n, read = frame_source(tf)
        stop = n if a.stop is None else min(a.stop, n)
        idx = range(a.start, stop, a.every)
        first = read(idx[0])
        bits = tf.pages[0].bitspersample
        full = (1 << bits) - 1 if first.dtype.kind in "ui" else None  # 12-bit in uint16 saturates at 4095
        print(f"{src.name}: {n} frames, {first.shape[1]}x{first.shape[0]} px, {first.dtype} ({bits}-bit stored)")
        print(f"frame {idx[0]}: min {first.min()}, max {first.max()}, mean {first.mean():.1f}")
        if full is not None:
            sat = np.mean(first >= full) * 100
            print(f"saturated pixels (= {full}): {sat:.2f}%" + ("  <- reduce exposure or light" if sat > 0.1 else ""))

        t0 = time.time()
        width = max(6, len(str(n - 1)))
        for k, i in enumerate(idx):
            img = first if k == 0 else read(i)
            tifffile.imwrite(out / f"frame_{i:0{width}d}.tif", img, photometric="minisblack")
            if (k + 1) % 500 == 0 or k + 1 == len(idx):
                rate = (k + 1) / max(time.time() - t0, 1e-9)
                print(f"\r  {k + 1}/{len(idx)} frames ({rate:.0f}/s)", end="", file=sys.stderr)
        print(file=sys.stderr)
    print(f"wrote {len(idx)} frames to {out}")


if __name__ == "__main__":
    main()
