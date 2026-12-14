"""Workbench 仿真报告插图：从 Ansys 导出文件重新绘图。

输入（与本脚本同目录或 --data 指定）：
  freq_resp.txt   频率响应导出（GBK，列：频率、振幅 mm、相位 °、实部、虚部）
  uz_1039.stl     1039 Hz、扫掠相 90° 的定向变形（Z）导出的二进制 STL（变形已放大）
  plate_modes.py  项目的 Rayleigh–Ritz 板理论脚本（scripts/plate_modes.py）

输出：figures/*.pdf 以及 data/freq_response.csv、data/top_surface_w.csv
用法：python3 make_figures.py --data <输入目录> --out <报告目录>
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # 图中只用英文，TrueType 字体完整嵌入
})
C_FEM = "#1f5fa8"
C_THY = "#d1495b"
C_AUX = "#6b6b6b"

U_MAX, U_MIN = 0.0086495, -0.011722  # mm，Mechanical 报告中的全场最大/最小值
A, B, H = 100.0, 70.0, 2.0
PADS = [(sx * 30.0, sy * 32.0) for sx in (1, -1) for sy in (1, -1)]
F_MODES_FREE = [913.78, 1039.3, 2134.8, 2218.5, 2680.4, 3136.2]
F_MODES = [0.0, 0.0, 0.015441, 25.88, 26.922, 41.016, 914.24, 1039.2, 2133.1, 2218.5, 2679.4, 3134.9]


def read_frf(path):
    rows = []
    for line in path.read_bytes().decode("gbk").splitlines():
        try:
            rows.append([float(v) for v in line.split("\t")])
        except ValueError:
            pass
    return np.array(rows)


def read_top_surface(path):
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    rec = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    top = rec[rec["n"][:, 2] > 0.9]["v"].reshape(-1, 3).astype(float)
    bot = rec[rec["n"][:, 2] < -0.9]["v"].reshape(-1, 3).astype(float)
    top = np.unique(np.round(top, 4), axis=0)
    s_top = (top[:, 2].max() - H) / U_MAX
    s_bot = bot[:, 2].min() / U_MIN
    S = 0.5 * (s_top + s_bot)
    xd, yd, zd = top.T
    # 放大后的面内坐标含有 S·u_x。上表面 u_x ≈ −(h/2)·∂w/∂x，而 S·∂w/∂x = ∂zd/∂x，
    # 所以 x = xd + (h/2)·∂zd/∂x（y 同理）
    tri = mtri.Triangulation(xd, yd)
    tri.set_mask(mtri.TriAnalyzer(tri).get_flat_tri_mask(0.02))
    # 每个顶点取相邻三角形的面积加权平均梯度（线性单元），比三次插值在边界上稳定
    t = tri.triangles[~tri.mask]
    p = np.stack([xd[t], yd[t], zd[t]], axis=-1)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    nrm = np.cross(e1, e2)
    area = 0.5 * np.abs(nrm[:, 2])
    tgx, tgy = -nrm[:, 0] / nrm[:, 2], -nrm[:, 1] / nrm[:, 2]
    gx = np.zeros_like(xd); gy = np.zeros_like(xd); wsum = np.zeros_like(xd)
    for c in range(3):
        np.add.at(gx, t[:, c], tgx * area)
        np.add.at(gy, t[:, c], tgy * area)
        np.add.at(wsum, t[:, c], area)
    gx /= wsum; gy /= wsum
    x = xd + (H / 2) * gx
    y = yd + (H / 2) * gy
    w_um = (zd - H) / S * 1e3
    return x, y, w_um, S, (xd.min(), xd.max(), yd.min(), yd.max())


def theory(plate_modes):
    el, _, (gx, gy), _, _ = plate_modes.solve_plate(A / 1e3, B / 1e3, H / 1e3, 68.9e9, 2700, 0.33, order=14, n_grid=201)
    m = [m for m in el if m["cls"] == "SS"][0]
    return m["f"], gx * 1e3, gy * 1e3, m["shape"]


def zero_cross(x, u):
    out = []
    for i in range(len(x) - 1):
        if u[i] == 0 or u[i] * u[i + 1] < 0:
            out.append(x[i] - u[i] * (x[i + 1] - x[i]) / (u[i + 1] - u[i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    figs = args.out / "figures"
    dout = args.out / "data"
    figs.mkdir(parents=True, exist_ok=True)
    dout.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.data))
    import plate_modes  # noqa: E402

    # ---------- 板理论 ----------
    f_thy, tx, ty, shape = theory(plate_modes)
    jy0 = np.argmin(abs(ty))
    tnodes = []  # (y, x_node)
    for j in range(len(ty)):
        if ty[j] < -1e-9:
            continue
        z = [v for v in zero_cross(tx, shape[:, j]) if v > 0]
        if z:
            tnodes.append((ty[j], z[0]))
    tnodes = np.array(tnodes)
    ratio_thy = shape[np.argmin(abs(tx)), jy0] / shape[-1, jy0]
    print(f"theory f={f_thy:.1f} centre/end={ratio_thy:+.3f} node y0={np.interp(0, *tnodes.T):.2f}")

    # ---------- 图 1：模型示意 ----------
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.add_patch(Rectangle((-50, -35), 100, 70, fc="#eef2f7", ec="k", lw=1.0))
    ax.add_patch(Circle((0, 0), 31, fc="#f6d6a8", ec="#c77d1a", lw=1.0, alpha=0.9))
    for px, py in PADS:
        ax.add_patch(Rectangle((px - 2.5, py - 2.5), 5, 5, fc="#7fb77e", ec="#2f6b2e", lw=0.8))
    for sgn in (1, -1):
        yy = np.concatenate([-tnodes[::-1, 0], tnodes[:, 0]])
        xx = np.concatenate([tnodes[::-1, 1], tnodes[:, 1]]) * sgn
        ax.plot(xx, yy, "--", color=C_THY, lw=1.1)
    ax.annotate("excite_circle\nØ62 mm, 40 Pa", (0, 0), (0, -9), ha="center", va="center", fontsize=8.5)
    ax.annotate("Foam pads foam_pads\n5×5 mm, centred at (±30, ±32)", (30, 32), (52, 46), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="k", lw=0.6), ha="left")
    ax.annotate("Node lines of target mode\n(plate theory)", (27.7, 20), (54, 10), fontsize=8, color=C_THY,
                arrowprops=dict(arrowstyle="-", color=C_THY, lw=0.6), ha="left")
    ax.plot(0, 0, "k+", ms=6)
    ax.set_xlim(-55, 92)
    ax.set_ylim(-40, 52)
    ax.set_aspect("equal")
    ax.set_xticks([-50, -25, 0, 25, 50])
    ax.set_yticks([-35, 0, 35])
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Bottom face (z = 0): load and support regions, top view")
    fig.savefig(figs / "fig1_model.pdf")
    plt.close(fig)

    # ---------- 图 2：模态频率 ----------
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    k = np.arange(1, 13)
    fplot = np.array([max(v, 0.01) for v in F_MODES])
    col = [C_AUX] * 6 + [C_FEM] * 6
    ax.vlines(k, 0.01, fplot, color=col, lw=2.5)
    ax.scatter(k, fplot, c=col, s=14, zorder=3)
    for kk, ff in zip(k, F_MODES):
        lab = "0" if ff == 0 else f"{ff:.3f}" if ff < 1 else f"{ff:.3g}" if ff < 100 else f"{ff:.0f}"
        ax.text(kk, max(ff, 0.01) * 1.6, lab, ha="center", fontsize=7.5)
    ax.axhline(1039.2 / 10, color=C_THY, lw=0.8, ls=":")
    ax.text(0.6, 1039.2 / 10 * 1.25, "1/10 of target frequency (104 Hz)", color=C_THY, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 2e4)
    ax.set_xticks(k)
    ax.set_xlabel("Mode number")
    ax.set_ylabel("Frequency (Hz), log scale")
    ax.text(3.5, 3e3, "Rigid-body modes\n(plate moves on foam)", ha="center", color=C_AUX, fontsize=8)
    ax.text(9.5, 1.2e4, "Elastic modes (plate bends)", ha="center", color=C_FEM, fontsize=8)
    ax.set_title("First 12 modes on foam pads (modes 1-2 are 0 Hz, drawn at axis bottom)")
    fig.savefig(figs / "fig2_modes.pdf")
    plt.close(fig)

    # ---------- 图 3：频率响应 ----------
    d = read_frf(args.data / "freq_resp.txt")
    f, amp, ph = d[:, 0], d[:, 1] * 1e3, d[:, 2]
    np.savetxt(dout / "freq_response.csv", np.column_stack([f, d[:, 1:]]), delimiter=",", fmt="%.6g",
               header="freq_Hz,amp_mm,phase_deg,real_mm,imag_mm", comments="")
    i = amp.argmax()
    y0, y1, y2 = amp[i - 1:i + 2]
    df = f[1] - f[0]
    fpk = f[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * df
    hp = amp[i] / np.sqrt(2)
    f1 = zero_cross(f[:i + 1], amp[:i + 1] - hp)[0]
    f2 = zero_cross(f[i:], amp[i:] - hp)[0]
    f90 = zero_cross(f, ph - 90)[0]
    Q = f[i] / (f2 - f1)
    print(f"FRF peak {f[i]} ({fpk:.2f}) amp {amp[i]:.3f} um f1 {f1:.2f} f2 {f2:.2f} bw {f2 - f1:.2f} Q {Q:.1f} f90 {f90:.2f}")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.6, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    a1.plot(f, amp, color=C_FEM, lw=1.4)
    a1.axhline(hp, color=C_AUX, lw=0.7, ls="--")
    a1.vlines([f1, f2], 0, hp, color=C_AUX, lw=0.7, ls="--")
    a1.annotate("", (f2, hp * 0.55), (f1, hp * 0.55), arrowprops=dict(arrowstyle="<->", lw=0.8))
    a1.text((f1 + f2) / 2, hp * 0.58, f"Δf = {f2 - f1:.2f} Hz", ha="center", va="bottom", fontsize=8)
    a1.text(f2 + 1, hp + 0.15, "0.707 × peak (half-power level)", fontsize=7.5, color=C_AUX)
    a1.plot(f[i], amp[i], "o", color=C_THY, ms=4)
    a1.text(f[i] + 1.5, amp[i], f"peak {amp[i]:.2f} µm @ {f[i]:.1f} Hz", va="center", fontsize=8)
    a1.text(0.02, 0.92, rf"$Q = f_0/\Delta f$ = {Q:.1f}", transform=a1.transAxes, fontsize=9)
    a1.set_ylabel("End amplitude (µm)")
    a1.set_ylim(0, amp[i] * 1.12)
    a1.set_title("Z response of short edge x = 50 (edge average), 40 Pa, ζ = 0.005")
    a2.plot(f, ph, color=C_FEM, lw=1.4)
    a2.axhline(90, color=C_AUX, lw=0.7, ls="--")
    a2.axvline(f90, color=C_AUX, lw=0.7, ls="--")
    a2.text(f90 + 1, 120, f"phase = 90° @ {f90:.2f} Hz", fontsize=8)
    a2.set_ylabel("Phase (°)")
    a2.set_yticks([0, 45, 90, 135, 180])
    a2.set_ylim(0, 185)
    a2.set_xlabel("Frequency (Hz)")
    a2.set_xlim(1000, 1080)
    fig.align_ylabels()
    fig.savefig(figs / "fig3_frf.pdf")
    plt.close(fig)

    # ---------- 图 4：位移云图 ----------
    x, y, w, S, bbox_d = read_top_surface(args.data / "uz_1039.stl")
    print(f"STL scale S={S:.1f}; deformed bbox {bbox_d}; corrected bbox {x.min():.3f} {x.max():.3f} {y.min():.3f} {y.max():.3f}")
    np.savetxt(dout / "top_surface_w.csv", np.column_stack([x, y, w]), delimiter=",", fmt="%.4f",
               header="x_mm,y_mm,w_um  (top surface z=2, 1039 Hz, sweep phase 90 deg)", comments="")
    tri = mtri.Triangulation(x, y)
    tri.set_mask(mtri.TriAnalyzer(tri).get_flat_tri_mask(0.02))
    interp = mtri.LinearTriInterpolator(tri, w)

    def wat(px, py):
        return float(interp(px, py))

    pts = {
        "centre": (0, 0), "end_mid": (49.999, 0), "corner": (49.95, 34.95), "long_mid": (0, 34.999),
        "end_y20": (49.999, 20), "pad": (30, 32),
    }
    vals = {k_: wat(*v) for k_, v in pts.items()}
    vals["pad_all"] = [wat(px, py) for px, py in PADS]
    print("points", {k_: (np.round(v, 3) if not isinstance(v, list) else np.round(v, 3)) for k_, v in vals.items()})
    print(f"centre/end = {vals['centre'] / vals['end_mid']:+.3f}")

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    lim = 12
    cs = ax.tricontourf(tri, w, levels=np.linspace(-lim, lim, 25), cmap="RdBu_r")
    ax.tricontour(tri, w, levels=[0], colors="k", linewidths=1.2)
    ax.add_patch(Circle((0, 0), 31, fill=False, ec="#444", lw=0.8, ls="--"))
    for px, py in PADS:
        ax.add_patch(Rectangle((px - 2.5, py - 2.5), 5, 5, fill=False, ec="#00a000", lw=1.3))
    for name, (px, py), dx, dy in [("centre", (0, 0), 0, -5), ("end_mid", (50, 0), -10, 5),
                                   ("corner", (50, 35), -11, -5), ("long_mid", (0, 35), 0, -5)]:
        ax.plot(px, py, "k.", ms=4)
        ax.text(px + dx, py + dy, f"{vals[name]:+.1f}", ha="center", va="center", fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    cb = fig.colorbar(cs, ax=ax, shrink=0.85, ticks=np.arange(-12, 13, 4))
    cb.set_label("Z displacement w (µm)")
    ax.set_aspect("equal")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-35, 35)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Z displacement of speckle face (z = 2), 1039 Hz, sweep phase 90°\nblack line: w = 0 (node line), dashed circle: excitation,\ngreen squares: foam pads")
    fig.savefig(figs / "fig4_contour.pdf")
    plt.close(fig)

    # ---------- 图 5：剖面 ----------
    xs = np.linspace(-50, 50, 401)
    w_mid = np.array([wat(v, 0) for v in np.clip(xs, -49.999, 49.999)])
    ys = np.linspace(0, 35, 141)
    w_edge = np.array([wat(49.999, v) for v in np.clip(ys, 0, 34.999)])
    scale = vals["end_mid"] / shape[-1, jy0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a1.plot(xs, w_mid, color=C_FEM, lw=1.6, label="Workbench")
    a1.plot(tx, shape[:, jy0] * scale, "--", color=C_THY, lw=1.1, label="plate theory (scaled at end)")
    a1.axhline(0, color=C_AUX, lw=0.6)
    a1.set_xlabel("x (mm), along centre line y = 0")
    a1.set_ylabel("w (µm)")
    a1.set_title("(a) centre line")
    a1.legend(frameon=False, loc="lower center")
    a1.set_xlim(-50, 50)
    a2.plot(ys, w_edge, color=C_FEM, lw=1.6)
    a2.plot(ty[ty >= 0], shape[-1, ty >= 0] * scale, "--", color=C_THY, lw=1.1)
    a2.set_xlabel("y (mm), along short edge x = 50")
    a2.set_title("(b) short edge")
    a2.set_xlim(0, 35)
    fig.tight_layout()
    fig.savefig(figs / "fig5_profiles.pdf")
    plt.close(fig)

    # ---------- 图 6：节线位置 ----------
    yq = np.arange(0, 35.01, 1.0)
    fem_nodes = []
    for yy in yq:
        row = np.array([wat(v, min(yy, 34.999)) for v in np.linspace(0, 49.999, 2001)])
        z = zero_cross(np.linspace(0, 49.999, 2001), row)
        rowm = np.array([wat(-v, min(yy, 34.999)) for v in np.linspace(0, 49.999, 2001)])
        zm = zero_cross(np.linspace(0, 49.999, 2001), rowm)
        fem_nodes.append((yy, z[0] if z else np.nan, zm[0] if zm else np.nan))
    fem_nodes = np.array(fem_nodes)
    np.savetxt(dout / "node_line_fem.csv", fem_nodes, delimiter=",", fmt="%.3f",
               header="y_mm,x_node_pos_mm,abs_x_node_neg_mm", comments="")
    for yy in (0, 10, 20, 32, 35):
        r = fem_nodes[np.argmin(abs(fem_nodes[:, 0] - yy))]
        print(f"node y={yy}: FEM +{r[1]:.2f} / -{r[2]:.2f}; theory {np.interp(yy, *tnodes.T):.2f}")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(fem_nodes[::3, 1], fem_nodes[::3, 0], "o", color=C_FEM, ms=4, label="Workbench, x > 0 side")
    ax.plot(fem_nodes[1::3, 2], fem_nodes[1::3, 0], "s", mfc="none", color=C_FEM, ms=4, label="Workbench, x < 0 side (|x|)")
    ax.plot(tnodes[:, 1], tnodes[:, 0], "--", color=C_THY, lw=1.3, zorder=5, label="plate theory (Rayleigh-Ritz)")
    ax.add_patch(Rectangle((27.5, 29.5), 5, 5, fc="#7fb77e", ec="#2f6b2e", alpha=0.6, lw=0.8))
    ax.text(27.4, 30.3, "foam pad", ha="right", fontsize=8, color="#2f6b2e")
    ax.set_xlim(23, 34)
    ax.set_ylim(0, 36)
    ax.set_xlabel("Node line position |x| (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Node line of target mode: Workbench vs plate theory")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.savefig(figs / "fig6_nodes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
