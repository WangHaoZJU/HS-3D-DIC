"""独立核对：不用 DIC，只用"行平均灰度曲线"的上下平移量求端面位移，和 DIC 结果对比。
用法（项目根目录）：.venv/bin/python <本文件> <原始图像文件夹>
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else None
X0, X1, Y0, Y1, PAD = 330, 1030, 255, 585, 60  # 端面列范围、第 0 帧的行范围、上下搜索余量


def profile(i: int) -> np.ndarray:
    return tifffile.imread(SRC / f"Img{i:06d}.tif")[Y0 - PAD : Y1 + PAD, X0:X1].mean(axis=1)


def shift(ref: np.ndarray, p: np.ndarray) -> float:
    n = ref.size - 2 * PAD
    r = ref[PAD : PAD + n]
    r = r - r.mean()
    w = np.lib.stride_tricks.sliding_window_view(p, n)
    w = w - w.mean(axis=1, keepdims=True)
    c = w @ r / (np.linalg.norm(w, axis=1) * np.linalg.norm(r))
    k = int(np.clip(np.argmax(c), 1, c.size - 2))
    return k - PAD + 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1])


if __name__ == "__main__":
    z = np.load(HERE / "processed/f1001_full.npz")
    n = len(z["t"])
    with Pool() as pool:
        prof = np.array(pool.map(profile, range(n), chunksize=100))
    s = np.array([shift(prof[0], p) for p in prof])
    dic = np.nanmean(z["v"], axis=1)
    d = s - dic
    np.savez_compressed(HERE / "processed/profile_check.npz", shift=s)
    print(f"frames {n}, difference profile - DIC: mean {d.mean():+.3f}, std {d.std():.3f}, max |d| {np.abs(d).max():.3f} px")
    t = z["t"][2500:]
    A = np.c_[np.ones(t.size), np.cos(2 * np.pi * 1001 * t), np.sin(2 * np.pi * 1001 * t)]
    for name, y in (("profile", s), ("DIC", dic)):
        c = np.linalg.lstsq(A, y[2500:], rcond=None)[0]
        print(f"  steady 1001 Hz amplitude, {name}: {np.hypot(c[1], c[2]):.3f} px")
