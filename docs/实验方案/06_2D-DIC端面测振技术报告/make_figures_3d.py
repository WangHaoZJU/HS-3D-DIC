"""双目 3D-DIC 部分的图、动画和引用数字（写入 processed/numbers_3d.json）。在项目根目录运行：
  P="docs/实验方案/06_2D-DIC端面测振技术报告/make_figures_3d.py"
  .venv/bin/python "$P" extract   # 由重建结果 h5 生成 processed/stereo_1002hz.npz（需要 results/ 和 data/）
  .venv/bin/python "$P" images    # 图 9，需要原始图像
  .venv/bin/python "$P" figs      # 其余的图和数字，只用 processed/ 里的数据
  .venv/bin/python "$P" anim      # stereo_vibration.gif
装置照片 fig8_stereo_setup.jpg 由实验人员提供的 PDF 转换得到。位移单位 µm，向上（朝向相机）为正。
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.path import Path as Poly
from scipy.interpolate import RBFInterpolator, RectBivariateSpline
from scipy.optimize import brentq, least_squares
from scipy.spatial import ConvexHull, Delaunay

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P_, F_ = H / "processed", H / "figures"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
RESULT = ROOT / "results/20261224_{}_8mm.h5"
CALIB = ROOT / "data/calibration/calib_20261224_8mm"
RAW = ROOT / "data/20261224-ex"
FS = 3999.86  # 左相机逐帧时间戳的平均帧率
F0, START, BINS = 1002.001, 6000, 48
W, L = 70.0, 100.0
K = "#000000"
BLUE, ORANGE, RED, GRID = "#2a78d6", "#eda100", "#e34948", "#e1e0d9"
CM = LinearSegmentedColormap.from_list("div", ["#174f9c", BLUE, "#a9cbee", "#f0efec", "#f3b9b8", RED, "#9c1f1e"])
FONTS = [f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "PingFang SC") if f in font_manager.get_font_names()]
plt.rcParams.update({
    "font.family": FONTS[:1], "font.weight": "bold", "axes.titleweight": "bold",
    "axes.labelweight": "bold", "text.color": K, "axes.labelcolor": K, "axes.edgecolor": K, "axes.unicode_minus": False,
    "font.size": 10, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
    "legend.frameon": False})


def save(fig, name):
    fig.savefig(F_ / name, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def line_amp(u, f, t):
    w = np.hanning(len(u))
    return 2 * (w * np.exp(-2j * np.pi * f * t)) @ (u - u.mean(0)) / w.sum()


def highpass(u, n=40):
    c = np.cumsum(np.pad(u, ((n // 2 + 1, n // 2), (0, 0)), "edge"), axis=0, dtype=float)
    return u - ((c[n:] - c[:-n]) / n)[: len(u)]


# ---------------------------------------------------------------- 提取
def extract():
    from scipy.signal import welch
    from stereodic.calibration.report import load_calibration
    from stereodic.recon.triangulate import triangulate

    cal = load_calibration(CALIB / "calibration_refined.h5")
    corner = triangulate(cal, np.array([(270, 511.4), (903, 384.6)]), np.array([(72, 570.4), (925, 714.0)])).X  # 前边缘两角
    with h5py.File(str(RESULT).format("1002hz_220mv")) as f:
        u = f["reconstruction/displacement_local"][:, :, 2] * 1e3
        raw = f["reconstruction/displacement_raw"][12000] * 1e3
        X, rep = f["reference/points_3d"][()], np.nanmedian(f["reconstruction/reprojection_error"][::10])
        pl, pr = f["reference/points_left_image"][()], f["reference/points_right_image"][()]
    ok = np.isfinite(u).all(0)
    u, X, raw, pl, pr = u[:, ok], X[ok], raw[ok], pl[ok], pr[ok]
    o = X.mean(0)
    n = np.linalg.svd(X - o, full_matrices=False)[2][2]
    n *= -np.sign(n @ o)
    u *= np.sign(np.sum((raw @ n) * u[12000]))
    ex = corner[1] - corner[0]
    ex -= n * (ex @ n)
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    ey *= np.sign(ey @ (o - corner[0]))
    q = np.c_[(X - corner[0]) @ ex, (X - corner[0]) @ ey]
    t = np.arange(len(u)) / FS
    v = highpass(u)
    z = line_amp(u[START:], F0, t[START:])
    p = int(abs(z).argmax())
    ph = np.angle(z[p])
    z = z * np.exp(-1j * ph)
    s = slice(START, len(u) - 40)
    phase = (F0 * t[s] + ph / 2 / np.pi) % 1
    b = np.round(phase * BINS).astype(int) % BINS
    with h5py.File(str(RESULT).format("static")) as f:
        us = f["reconstruction/displacement_local"][:, :, 2] * 1e3
    us = us[:, np.isfinite(us).all(0)]
    psd = lambda a: np.sqrt(welch(a, FS, nperseg=4000, axis=0)[1].mean(1) * 3)  # Hann 窗：峰高即振幅
    zs = line_amp(us, F0, np.arange(len(us)) / FS)
    half = [line_amp(u[a:c], F0, t[a:c]) for a, c in ((START, 13000), (13000, len(u)))]
    mac = abs(np.vdot(*half)) ** 2 / np.vdot(half[0], half[0]).real / np.vdot(half[1], half[1]).real
    seg = [float(np.sqrt((abs(line_amp(u[a:a + 2000], F0, t[a:a + 2000])) ** 2).mean())) for a in range(START, 19000, 2000)]
    np.savez_compressed(P_ / "stereo_1002hz.npz", q=q, pl=pl, pr=pr, z=z, p=p, cyc=np.stack([v[s][b == i].mean(0) for i in range(BINS)]).astype("f4"),
                        counts=np.bincount(b), phase=phase.astype("f4"), wave=v[s][:, p].astype("f4"), full=v[:, p].astype("f4"),
                        A=psd(u[START:]), As=psd(us), static_1002=np.sqrt((abs(zs) ** 2).mean()), static_p95=np.percentile(abs(zs), 95),
                        static_std=np.median(us.std(0)), static_hf=np.median(highpass(us, 8).std(0)), mac_half=mac, seg=seg, reproj=rep, n_frames=len(u))


# ---------------------------------------------------------------- 原始图像
def images():
    d = np.load(P_ / "stereo_1002hz.npz")
    rd = lambda f: cv2.imdecode(np.fromfile(f, np.uint8), 0)
    cl = sorted(glob.glob(glob.escape(str(RAW / "标定数据/v2512-lef/Test1")) + "/*/*.tif"))
    cr = sorted(glob.glob(str(RAW / "标定数据/sh8-右/Camera_1_C001H001S0001/*.bmp")))
    B = RAW / "振动1002hz-220mv/动态"
    vl = sorted(glob.glob(glob.escape(str(B / "v2512/Test1")) + "/*/*.tif"))[2]
    vr = sorted(glob.glob(str(B / "sh8/*/*.bmp")))[0]
    j = len(cr) // 2
    fig, ax = plt.subplots(2, 2, figsize=(7.6, 5.75), gridspec_kw={"hspace": 0.16, "wspace": 0.04, "height_ratios": [1, 1]})
    sets = ((cl[2071 + j], cr[j], "标定图像"), (vl, vr, "铝板参考图像"))
    for r, (a, b, name) in enumerate(sets):
        for c, (f, cam) in enumerate(((a, "左相机"), (b, "右相机"))):
            im = rd(f)
            x = ax[r, c]
            x.imshow(im, cmap="gray", vmax=np.percentile(im, 99.6))
            if r == 0:
                k = np.load(CALIB / f"calibration_corners_{'left' if c == 0 else 'right'}.npz")["corners"][2071 + j if c == 0 else j]
                x.plot(k[:, 0], k[:, 1], "+", color=RED, ms=6, mew=1.2)
            else:
                p = d["pl" if c == 0 else "pr"]
                x.plot(p[:, 0], p[:, 1], ".", color=ORANGE, ms=1.8)
            x.set(xlim=(0, 1280), ylim=(1024 if c else 800, 0))
            x.set_title(f"({'abcd'[2 * r + c]}) {cam}：{name}", loc="left")
            x.axis("off")
    save(fig, "fig9_stereo_images.jpg")


# ---------------------------------------------------------------- 画图工具
class Surface:
    """测区内的平滑插值；测区外不外推。"""

    def __init__(self, q, step=1.25):
        self.q = q
        h = q[ConvexHull(q).vertices]
        self.outline = np.r_[h, h[:1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.outline, axis=0), axis=1))]
        d = np.arange(0, s[-1], step)
        self.edge = np.c_[np.interp(d, s, self.outline[:, 0]), np.interp(d, s, self.outline[:, 1])]
        g = np.stack(np.meshgrid(*[np.arange(a, b, step) for a, b in zip(q.min(0), q.max(0))]), -1).reshape(-1, 2)
        self.xy = np.r_[self.edge, g[Poly(self.outline).contains_points(g)]]
        tri = Delaunay(self.xy).simplices
        a, b, c = (self.xy[tri[:, i]] for i in range(3))
        self.tri = tri[abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) > 2e-3]

    def __call__(self, v, at=None):
        return RBFInterpolator(self.q, v, neighbors=60, smoothing=2.0)(self.xy if at is None else at)


def draw(ax, xy, tri, val, m, node=True):
    c = ax.tripcolor(xy[:, 0], xy[:, 1], tri, val, cmap=CM, norm=Normalize(-m, m), shading="gouraud", rasterized=True)
    if node:
        ax.tricontour(xy[:, 0], xy[:, 1], tri, val, levels=[0], colors=K, linewidths=1.0)
    ax.plot([0, W, W, 0, 0], [0, 0, L, L, 0], color="#8a8a8a", lw=1)
    ax.set_aspect("equal")
    ax.set(xlim=(-2, W + 2), ylim=(-2, L + 2))
    return c


def theory():
    """自由矩形薄板第一阶对称弯曲模态，按短边中点归一化。x 沿长边，y 沿短边，原点在板中心。"""
    from plate_modes import solve_plate

    modes, _, (gx, gy), *_ = solve_plate(0.1, 0.07, 0.002, 68.9e9, 2700, 0.33)
    s = next(m for m in modes if m["cls"] == "SS")["shape"]
    return RectBivariateSpline(gx * 1e3, gy * 1e3, s / s[-1, len(gy) // 2])


# ---------------------------------------------------------------- 图和数字
def figs():
    d = np.load(P_ / "stereo_1002hz.npz")
    q, z, p, w = d["q"], d["z"], int(d["p"]), d["z"].real
    s, phi = Surface(q), theory()
    X, Y = q[:, 1] - L / 2, q[:, 0] - W / 2
    g = least_squares(lambda c: c[0] * phi.ev(X + c[1], Y + c[2]) - w, [25, 0, 0]).x
    fit = g[0] * phi.ev(X + g[1], Y + g[2])
    rms = lambda a: float(np.sqrt(np.mean(abs(a) ** 2)))
    N = {"points": len(q), "frames": int(d["n_frames"]), "amp_max_um": abs(z).max(), "amp_max_at_mm": q[p].tolist(), "amp_rms_um": rms(z),
         "region_mm": [q.min(0).tolist(), q.max(0).tolist()], "imag_real_energy": float((z.imag**2).sum() / (w**2).sum()),
         "mac_two_halves": float(d["mac_half"]), "amp_rms_per_half_second_um": d["seg"].tolist(), "reprojection_median_px": float(d["reproj"]),
         "static_1002_rms_um": float(d["static_1002"]), "static_1002_p95_um": float(d["static_p95"]), "static_std_um": float(d["static_std"]),
         "theory_mac": float((fit @ w) ** 2 / (fit @ fit) / (w @ w)), "theory_residual_um": rms(fit - w), "theory_short_edge_um": float(g[0]), "theory_shift_mm": g[1:].tolist()}
    nodes = {}
    for xw in (8, 35, 62):
        y = np.linspace(6, 84, 500)
        v = s(w, np.c_[np.full(500, xw), y])
        i = np.nonzero(np.diff(np.sign(v)))[0]
        nodes[xw] = {"measured": [float(y[k] - v[k] * (y[k + 1] - y[k]) / (v[k + 1] - v[k])) for k in i],
                     "theory": [L / 2 + c * brentq(lambda a: phi.ev(a, xw - W / 2), 15, 45) for c in (-1, 1)]}
    N["node_lines_mm"] = nodes
    N["centre_um"], N["left_edge_mid_um"], N["right_edge_mid_um"] = s(w, np.array([[35, 50], [7, 50], [62, 50.0]])).tolist()

    # 图 10：实测、理论、差值
    m = 35
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 3.95), gridspec_kw={"wspace": 0.12})
    c0 = draw(ax[0], s.xy, s.tri, s(w), m)
    gx, gy = np.meshgrid(np.linspace(0, W, 60), np.linspace(0, L, 85))
    full = np.c_[gx.ravel(), gy.ravel()]
    draw(ax[1], full, Delaunay(full).simplices, g[0] * phi.ev(full[:, 1] - L / 2, full[:, 0] - W / 2), m)
    ax[1].plot(s.outline[:, 0], s.outline[:, 1], "--", color=K, lw=0.9)
    c2 = draw(ax[2], s.xy, s.tri, s(w - fit), 1, node=False)
    for a, name in zip(ax, ("(a) 实测", "(b) 板理论", "(c) 实测减理论")):
        a.set_title(name, loc="left")
        a.set_xlabel("沿短边 (mm)")
    ax[0].set_ylabel("距前边缘 (mm)")
    for a in ax[1:]:
        a.set_yticklabels([])
    for c, a, lab in ((c0, list(ax[:2]), "法向位移 (µm)"), (c2, [ax[2]], "差值 (µm)")):
        b = fig.colorbar(c, ax=a, orientation="horizontal", pad=0.16, aspect=34 if len(a) == 2 else 16, shrink=0.85)
        b.set_label(lab)
        b.outline.set_visible(False)
    save(fig, "fig10_stereo_mode.png")

    # 图 11：频谱、起振
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.6), gridspec_kw={"hspace": 0.5})
    f = np.arange(len(d["A"]))
    ax[0].semilogy(f[1:], d["A"][1:], color=BLUE, lw=1, label="1002 Hz 激振（稳态）")
    ax[0].semilogy(f[1:], d["As"][1:], color=ORANGE, lw=1, label="静态")
    ax[0].annotate("1002 Hz", (1002, d["A"][1002]), xytext=(8, -6), textcoords="offset points")
    ax[0].set(xlim=(0, 2000), xlabel="频率 (Hz)", ylabel="全场均方根振幅 (µm)", title="(a) 法向位移频谱")
    ax[0].legend(loc="upper right")
    t = np.arange(len(d["full"])) / FS
    e = lambda y: 2 * abs(np.convolve(y * np.exp(-2j * np.pi * F0 * t[: len(y)]), np.ones(40) / 40, "same"))
    rows, model = [], None
    for a, b in ((4760, 8000), (4760, 12000), (4760, 16000), (5200, 12000), (5600, 12000)):
        tt, y = t[a:b] - t[a], d["full"][a:b].astype(float)

        def basis(c):
            h, cd, sd = np.exp(-c[1] * tt), np.cos(2 * np.pi * F0 * tt), np.sin(2 * np.pi * F0 * tt)
            return np.c_[cd, sd, tt * cd, tt * sd, h * np.cos(2 * np.pi * c[0] * tt), h * np.sin(2 * np.pi * c[0] * tt)]

        res = lambda c: y - basis(c) @ np.linalg.lstsq(basis(c), y, rcond=None)[0]
        r = min((least_squares(res, [f0, 3.5], x_scale=[0.1, 0.5]) for f0 in (996.8, 1007.2)), key=lambda r: r.cost)
        rows.append({"frames": [a, b], "fn_hz": r.x[0], "tau_s": 1 / r.x[1], "Q": np.pi * r.x[0] / r.x[1], "residual_um": float(r.fun.std())})
        if (a, b) == (4760, 12000):
            model = (t[a:b], y - r.fun)
    N["transient"] = rows
    env = e(d["full"])
    N["onset_s"], N["peak_um"], N["peak_at_s"] = float(t[np.argmax(env > 1.5)]), float(env.max()), float(t[env.argmax()])
    k = slice(40, -40)
    ax[1].plot(t[k][::40], env[k][::40], ".", color=ORANGE, ms=4, label="实测")
    mt, my = model
    ph = 2 * abs(np.convolve(my * np.exp(-2j * np.pi * F0 * mt), np.ones(40) / 40, "same"))
    ax[1].plot(mt[k], ph[k], color=BLUE, lw=1.4, label="过渡段模型拟合")
    ax[1].set(xlim=(0, 5), ylim=(0, None), xlabel="录像时间 (s)", ylabel="振幅 (µm)", title="(b) 振幅最大测点的 1002 Hz 振幅")
    ax[1].legend(loc="upper right")
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    save(fig, "fig11_stereo_spectrum.png")

    # 图 12：一个周期
    idx = [i * BINS // 8 for i in range(8)]
    name = ["0", "T/8", "T/4", "3T/8", "T/2", "5T/8", "3T/4", "7T/8"]
    V = s(d["cyc"][idx].T.astype(float))
    m = 25
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 5.3), gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    for j, a in enumerate(ax.flat):
        c = draw(a, s.xy, s.tri, V[:, j], m, node=j not in (2, 6))
        a.set_title(f"t = {name[j]}（{idx[j] / BINS * 1000 / F0:.2f} ms）", fontsize=8.5)
        a.axis("off")
    b = fig.colorbar(c, ax=list(ax.flat), shrink=0.7, aspect=28, pad=0.02)
    b.set_label("法向位移 (µm)，向上为正")
    b.outline.set_visible(False)
    save(fig, "fig12_stereo_cycle.png")

    # 图 13：波形和中线
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.3})
    T, k = 1000 / F0, np.random.default_rng(0).choice(len(d["phase"]), 2500, replace=False)
    x = np.linspace(0, 1, 200)
    ax[0].plot(d["phase"][k] * T, d["wave"][k], ".", ms=2, color=ORANGE, label="单帧实测")
    ax[0].plot(x * T, abs(z[p]) * np.cos(2 * np.pi * x), color=BLUE, lw=1.8, label="1002 Hz 正弦")
    ax[0].set(xlim=(0, T), ylim=(-32, 46), xlabel="时间 (ms)", ylabel="法向位移 (µm)")
    ax[0].set_title("(a) 振幅最大测点的一个周期", loc="left")
    ax[0].legend(loc="upper center", ncols=2, markerscale=4, fontsize=9, columnspacing=1, handlelength=1.4)
    y = np.linspace(q[:, 1].min(), 84, 200)
    ln = np.c_[np.full(200, W / 2), y]
    ln = ln[Poly(s.outline).contains_points(ln)]
    yy = np.linspace(0, L, 200)
    ax[1].plot(yy, g[0] * phi.ev(yy - L / 2, 0), "--", color=K, lw=1, label="板理论")
    ax[1].plot(ln[:, 1], s(w, ln), color=BLUE, lw=2.2, label="实测")
    ax[1].axhline(0, color="#8a8a8a", lw=0.7)
    ax[1].set(xlim=(0, L), xlabel="距前边缘 (mm)", ylabel="法向振幅 (µm)")
    ax[1].set_title("(b) 板中线的振型", loc="left")
    ax[1].legend(loc="upper center", fontsize=9)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    save(fig, "fig13_stereo_profile.png")
    (P_ / "numbers_3d.json").write_text(json.dumps(N, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(N, ensure_ascii=False, default=float))


def anim(gain=300.0):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from PIL import Image

    d = np.load(P_ / "stereo_1002hz.npz")
    s, m = Surface(d["q"], 1.0), 25
    V = s(d["cyc"].T.astype(float))
    z = V * gain * 1e-3
    light = np.array([-0.4, -0.5, 0.77])
    out = []
    fig = plt.figure(figsize=(7.6, 6.2), dpi=100, facecolor="white")
    for i in range(BINS):
        fig.clf()
        ax = fig.add_axes([-0.1, 0.05, 1.2, 0.95], projection="3d", computed_zorder=False)
        ax.set_proj_type("persp", focal_length=0.75)
        P = np.c_[s.xy, z[:, i]]
        t3 = P[s.tri]
        n = np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0])
        n *= np.sign(n[:, 2:])
        n = np.stack([np.bincount(s.tri.ravel(), np.repeat(n[:, a], 3), len(P)) for a in range(3)], 1)[s.tri].mean(1)
        shade = np.clip(0.42 + 0.6 * (n @ light) / np.linalg.norm(n, axis=1), 0.4, 1)[:, None]
        col = CM(Normalize(-m, m)(V[s.tri, i].mean(1)))
        col[:, :3] *= shade
        ax.add_collection3d(Line3DCollection([[(0, 0, 0), (W, 0, 0)], [(W, 0, 0), (W, L, 0)], [(W, L, 0), (0, L, 0)], [(0, L, 0), (0, 0, 0)]], colors="#8a8a8a", lw=1.2, ls="--", zorder=1))
        ax.add_collection3d(Poly3DCollection(t3, facecolors=col, edgecolors=col, linewidths=0.25, zorder=2))
        ax.set(xlim=(0, W), ylim=(0, L), zlim=(-m * gain * 1e-3, m * gain * 1e-3))
        ax.set_box_aspect((W, L, 2 * m * gain * 1e-3), zoom=1.24)
        ax.view_init(elev=44, azim=-90)
        ax.set_axis_off()
        fig.text(0.04, 0.93, f"1002 Hz 法向振动，t = {i / BINS * 1000 / F0:.2f} ms（位移放大 {gain:.0f} 倍）", fontsize=13)
        b = fig.colorbar(plt.cm.ScalarMappable(Normalize(-m, m), CM), cax=fig.add_axes([0.3, 0.088, 0.4, 0.02]), orientation="horizontal")
        b.set_label("法向位移 (µm)")
        b.outline.set_visible(False)
        fig.canvas.draw()
        out.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    pal = Image.fromarray(np.vstack(out[::8])).quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    im = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in out]
    im[0].save(H / "stereo_vibration.gif", save_all=True, append_images=im[1:], duration=50, loop=0)


if __name__ == "__main__":
    {"extract": extract, "images": images, "figs": figs, "anim": anim}[sys.argv[1]]()
