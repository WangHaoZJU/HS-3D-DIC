"""重画报告全部图并计算报告引用的数字（写入 processed/numbers.json）。只用 processed/ 里的数据，单位都是像素。
运行：在项目根目录 .venv/bin/python "docs/实验方案/06_2D-DIC端面测振技术报告/make_figures.py"
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, Polygon, Rectangle
from PIL import Image
from scipy.optimize import least_squares

H = Path(__file__).resolve().parent
P_, F_ = H / "processed", H / "figures"
F_.mkdir(exist_ok=True)
FONT = next(p for a in ("Word", "PowerPoint", "Excel")
            for p in [Path(f"/Applications/Microsoft {a}.app/Contents/Resources/DFonts/msyhbd.ttc")] if p.exists())
font_manager.fontManager.addfont(str(FONT))
K = "#000000"
plt.rcParams.update({
    "font.family": "Microsoft YaHei", "font.weight": "bold", "axes.titleweight": "bold", "axes.labelweight": "bold",
    "figure.titleweight": "bold", "text.color": K, "axes.labelcolor": K, "axes.titlecolor": K, "xtick.color": K,
    "ytick.color": K, "axes.edgecolor": K, "axes.unicode_minus": False, "font.size": 10.5, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "legend.frameon": False})
BLUE, ORANGE, RED, GRID = "#2a78d6", "#eda100", "#e34948", "#e1e0d9"
CM = LinearSegmentedColormap.from_list("div", [BLUE, "#f0efec", RED])
DRIVE, S0 = 1001.0, 2500
N = {}


def save(fig, name):
    fig.savefig(F_ / f"{name}.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def lsq(x, y, f=DRIVE):
    A = np.c_[np.ones(x.size), np.cos(2 * np.pi * f * x), np.sin(2 * np.pi * f * x)]
    return np.linalg.lstsq(A, y, rcond=None)[0]


def spec(y, fs):
    y = y - y.mean()
    w = np.blackman(y.size)
    return np.fft.rfftfreq(y.size, 1 / fs), 2 * np.abs(np.fft.rfft(y * w)) / w.sum()


# ---------------------------------------------------------------- 数据
d, s, z = np.load(P_ / "f1001_full.npz"), np.load(P_ / "static.npz"), np.load(P_ / "dense_81.npz")
fs, t = float(d["fps"]), d["t"]
v = -d["v"]                                   # 向上为正
v = v - np.nanmedian(v, axis=0)
m = np.nanmean(v, axis=1)
ts, sv = s["t"], -s["v"] + np.mean(s["v"], axis=0)
sm = sv.mean(axis=1)
tt, mm = t[S0:], m[S0:]
x_sub = d["centers"][:, 0]

# 稳态：频率、振幅、相位
best = least_squares(lambda p: np.c_[np.ones(tt.size), np.cos(2*np.pi*p[0]*tt), np.sin(2*np.pi*p[0]*tt)] @ lsq(tt, mm, p[0]) - mm, [1001.0], x_scale=[.01])
N["steady_freq_hz"] = float(best.x[0])
c = lsq(tt, mm)
N["steady_amp_px"] = float(np.hypot(c[1], c[2]))
N["steady_resid_rms_px"] = float(np.std(mm - (c[0] + c[1]*np.cos(2*np.pi*DRIVE*tt) + c[2]*np.sin(2*np.pi*DRIVE*tt))))
sub = []
for i in range(v.shape[1]):
    g = np.isfinite(v[S0:, i])
    q = lsq(tt[g], v[S0:, i][g])
    sub.append((np.hypot(q[1], q[2]), np.degrees(np.arctan2(-q[2], q[1]))))
sub = np.array(sub)
N["subset_amp_px"] = sub[:, 0].tolist()
N["subset_phase_rel_deg"] = (sub[:, 1] - sub[:, 1].mean()).tolist()
N["valid_fraction_full"] = float(np.isfinite(v).mean())
N["invalid_per_subset"] = (~np.isfinite(v)).sum(0).tolist()
N["valid_fraction_static"] = float(np.isfinite(sv).mean())
# 静态
c = lsq(ts, sm)
N["static_std_px"], N["static_pp_px"] = float(sm.std()), float(np.ptp(sm))
N["static_frame_noise_px"] = float((np.diff(sv, axis=0).std(0) / 2**.5).mean())
N["static_amp_1001_px"] = float(np.hypot(c[1], c[2]))
# 谱线
f1, a1 = spec(mm, fs)
f2, a2 = spec(sm, fs)
pk = lambda f, a, lo, hi: (float(f[(f > lo) & (f < hi)][np.argmax(a[(f > lo) & (f < hi)])]), float(a[(f > lo) & (f < hi)].max()))
N["line_92"], N["line_1998"] = pk(f1, a1, 80, 110), pk(f1, a1, 1996, 2000)
# 分段振幅
blk = np.array([(t[k:k+200].mean(), np.hypot(*lsq(t[k:k+200], m[k:k+200])[1:])) for k in range(0, 8801, 200)])
N["block_peak"] = blk[np.argmax(blk[:, 1])].tolist()
st = blk[blk[:, 0] > S0 / fs]
N["block_steady_first_last"] = [float(st[0, 1]), float(st[-1, 1])]
# 过渡段拟合：激励频率的稳态项 + 固有频率的衰减项
def basis(p, x):
    fn, tau, fd = p
    e, a, b = np.exp(-x / tau), 2*np.pi*fd*x, 2*np.pi*fn*x
    return np.c_[np.ones_like(x), x, np.cos(a), np.sin(a), x*np.cos(a), x*np.sin(a), e*np.cos(b), e*np.sin(b)]
def tfit(i0, i1):
    x, y = t[i0:i1] - t[i0], m[i0:i1]
    r = lambda p: basis(p, x) @ np.linalg.lstsq(basis(p, x), y, rcond=None)[0] - y
    q = min((least_squares(r, [f, .15, DRIVE], x_scale=[1, .1, .1], bounds=([985, .02, 1000.5], [1015, 2, 1001.5])) for f in (996, 999, 1003, 1006)), key=lambda q: q.cost)
    return q.x, float(np.std(q.fun)), y + q.fun
fits = []
for a, b in ((0, 4000), (0, 8000), (300, 6000), (600, 6000), (1000, 6000)):
    p, r, _ = tfit(a, b)
    fits.append(dict(frames=[a, b], fn=float(p[0]), tau_s=float(p[1]), Q=float(np.pi*p[0]*p[1]), resid_px=r))
N["transient_fits"] = fits
N["motion_blur_px"] = 2*np.pi*DRIVE*N["steady_amp_px"]*60e-6
N["exposure_factor"] = float(np.sinc(DRIVE*60e-6))
pc = np.load(P_ / "profile_check.npz")["shift"]
dic = np.nanmean(d["v"], axis=1)
N["profile_minus_dic_std_px"] = float(np.std(pc - dic))
N["profile_amp_px"] = float(np.hypot(*lsq(tt, pc[S0:])[1:]))

# ---------------------------------------------------------------- 图 1 装置示意
fig, ax = plt.subplots(figsize=(9.6, 4.3))
box = lambda x, y, w, h, fc, **k: ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=K, lw=1.1, **k))
box(40, -3, 118, 8, "#d8d7d2"); box(40, 5, 6, 36, "#efeee9"); box(152, 5, 6, 36, "#efeee9")
box(40, 41, 24, 5, "#efeee9"); box(134, 41, 24, 5, "#efeee9")
ax.add_patch(Polygon([(72, 43), (126, 43), (114, 28), (84, 28)], fc="#cfe0f5", ec=K, lw=1.1)); box(90, 15, 18, 13, "#b9b8b2")
box(56, 46, 5, 5, "#f7d488"); box(137, 46, 5, 5, "#f7d488"); box(48, 51, 102, 3, "#a9c6ea")
box(150, 50.6, 1.6, 3.8, "#e34948")
box(178, 46, 40, 13, "#dddcd6"); box(218, 42, 26, 21, "#c3c2b7")
ax.annotate("", (153, 52.5), (178, 52.5), arrowprops=dict(arrowstyle="->", lw=1.3, ls="--"))
ax.add_patch(Polygon([(168, 77), (178, 83), (181, 77), (171, 71)], fc="#fff3cd", ec=K, lw=1.1)); ax.annotate("", (153, 56), (169, 73), arrowprops=dict(arrowstyle="->", lw=1.2, color=ORANGE))
ax.annotate("", (103, 64), (103, 55), arrowprops=dict(arrowstyle="<->", lw=1.6, color=RED)); ax.text(106, 59, "上下振动", va="center")
box(2, 20, 30, 10, "#ffffff"); box(2, 42, 30, 10, "#ffffff")
ax.text(17, 47, "信号发生器", ha="center", va="center", fontsize=9.5); ax.text(17, 25, "功放", ha="center", va="center")
ax.annotate("", (17, 30), (17, 42), arrowprops=dict(arrowstyle="->", lw=1.3)); ax.annotate("", (90, 21), (32, 25), arrowprops=dict(arrowstyle="->", lw=1.3))
for x, y, s_, h in ((56, 57.5, "铝板", "left"), (99, 34, "喇叭", "center"), (198, 52.5, "远心镜头", "center"), (231, 52.5, "高速相机", "center"), (184, 78, "LED 光源", "left"), (99, 1, "位移台（装在光学平台上）", "center"), (162, 34, "障板", "left")):
    ax.text(x, y, s_, ha=h, va="center", fontsize=9.5 if s_ == "高速相机" else 10.5)
ax.annotate("泡沫垫", (58.5, 48.5), (34, 60), ha="center", arrowprops=dict(arrowstyle="-", lw=.9)); ax.annotate("端面散斑纸", (151, 54.6), (140, 70), ha="center", arrowprops=dict(arrowstyle="-", lw=.9)); ax.plot([158, 161], [34, 34], c=K, lw=.9)
ax.set(xlim=(0, 246), ylim=(-4, 86), aspect="equal"); ax.axis("off"); save(fig, "fig1_setup")

# ---------------------------------------------------------------- 图像类
sub_px, step, P, U, pick, ref, amp = (z[k] for k in ("sub", "step", "P", "U", "pick", "ref", "amp"))
mid = float(np.nanmedian(z["mean"][:, 1])); up = -(U[..., 1] - mid)
EXT = dict(xlim=(265, 1095), ylim=(625, 215))
def base(ax, i):
    im = np.asarray(Image.open(P_ / f"frames/Img{i:06d}.png")).astype(float)
    ax.imshow(np.clip(im * 3.2, 0, 255), cmap="gray", vmin=0, vmax=255)
    ax.set(xticks=[], yticks=[], **EXT); [q.set_visible(False) for q in ax.spines.values()]
def cells(ax, k, val, norm, alpha):
    q = np.where(np.isfinite(U[k, :, 1]), val, np.nan).reshape(z["shape"]); dy = np.nanmedian(U[k, :, 1]); h = step / 2
    im = ax.imshow(np.ma.masked_invalid(q), cmap=CM, norm=norm, alpha=alpha, interpolation="nearest", zorder=2,
                   extent=(P[:, 0].min()-h, P[:, 0].max()+h, P[:, 1].max()+h+dy, P[:, 1].min()-h+dy))
    ax.set(**EXT); return im
fig, ax = plt.subplots(figsize=(8.6, 4.4)); base(ax, 0); S = int(d["subset"])
for k, (x, y) in enumerate(d["centers"]):
    ax.add_patch(Rectangle((x-S/2, y-S/2), S, S, fill=False, ec=ORANGE, lw=1.6)); ax.plot(x, y, "+", c=ORANGE, ms=9, mew=1.6)
    ax.text(x, y-S/2-8, str(k+1), color=ORANGE, ha="center", va="bottom", fontsize=11, bbox=dict(fc="black", ec="none", pad=1.3))
ax.plot([290, 390], [610, 610], c="w", lw=3); ax.text(340, 603, "100 px", c="w", ha="center", va="bottom"); save(fig, "fig2_subsets")

n = len(pick); norm = Normalize(-22, 22); fig, ax = plt.subplots(2, 2, figsize=(10.4, 5.9), layout="constrained")
for a, k, nm in zip(ax.flat, (n//2, 3*n//4, 0, n//4), ("最高点", "向下经过中间", "最低点", "向上经过中间")):
    base(a, int(pick[k])); im = cells(a, k, up[k], norm, .62); w = round(float(np.nanmedian(up[k])), 1); a.set_title(f"{nm}：{0.0 if w == 0 else w:+.1f} px（第 {pick[k]} 帧）", loc="left")
    a.axhline(574 + np.nanmean(d["v"][ref]) + mid, color="w", lw=.9, ls=(0, (6, 4)))
cb = fig.colorbar(im, ax=ax, shrink=.8, pad=.015); cb.set_label("上下位移 (px)，向上为正"); cb.outline.set_visible(False); cb.solids.set_alpha(1); save(fig, "fig6_maps")
N["dense_valid_by_phase"] = np.isfinite(U[..., 1]).mean(1).round(3).tolist(); N["dense_valid"] = float(np.isfinite(U[..., 1]).mean())
N["dense_amp_median"], N["dense_amp_5_95"] = float(np.nanmedian(amp)), np.nanpercentile(amp, [5, 95]).tolist(); N["dense_points"] = [int(np.isfinite(amp).sum()), len(amp)]
k = int(np.where(pick == ref)[0][0]); fig, a = plt.subplots(figsize=(8.8, 4.3), layout="constrained"); base(a, int(ref)); im = cells(a, k, amp - np.nanmedian(amp), Normalize(-.4, .4), .75)
cb = fig.colorbar(im, ax=a, shrink=.8, pad=.015); cb.set_label("振幅与中位数的差 (px)"); cb.outline.set_visible(False); cb.solids.set_alpha(1); save(fig, "fig7_ampdev")

# ---------------------------------------------------------------- 图 3 稳态波形
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
i = np.arange(4000, 4025); tf = np.linspace(t[i[0]], t[i[-1]], 1500); g = np.abs(t - t[i].mean()) < .025; q = lsq(t[g], m[g])
ax[0].plot((tf - tf[0])*1e3, q[0] + q[1]*np.cos(2*np.pi*DRIVE*tf) + q[2]*np.sin(2*np.pi*DRIVE*tf), c=BLUE, lw=1.6, label="1001 Hz 正弦拟合"); ax[0].plot((t[i]-t[i[0]])*1e3, m[i], "o", c=ORANGE, ms=5.5, label="DIC 测量点")
ax[0].legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.02), fontsize=9.5); ax[0].set(xlabel="时间 (ms)", ylabel="位移 (px)", ylim=(-27, 31), title="(a) 稳态的 6 个周期")
ph = np.mod(tt*DRIVE, 1); q = lsq(tt, mm); p0 = np.arctan2(-q[2], q[1])/(2*np.pi); ph = np.mod(ph + p0 + .5, 1) - .5
ax[1].plot(ph, mm - q[0], ".", c=ORANGE, ms=1.6, rasterized=True); xx = np.linspace(-.5, .5, 300); ax[1].plot(xx, N["steady_amp_px"]*np.cos(2*np.pi*xx), c=BLUE, lw=1.4); ax[1].set(xlabel="相位（周期）", ylabel="位移 (px)", title="(b) 稳态全部 6501 帧按相位叠在一起")
for a in ax: a.grid(color=GRID, lw=.6); a.set_axisbelow(True)
save(fig, "fig3_waveform")
# ---------------------------------------------------------------- 图 4 振幅过程
p, _, fitted = tfit(0, 8000); bf = np.array([(t[k:k+200].mean(), np.hypot(*lsq(t[k:k+200], fitted[k:k+200])[1:])) for k in range(0, 7801, 50)])
fig, a = plt.subplots(figsize=(8.6, 3.4), layout="constrained"); a.plot(bf[:, 0], bf[:, 1], c=BLUE, lw=1.8, label="过渡段模型拟合"); a.plot(blk[:, 0], blk[:, 1], "o", c=ORANGE, ms=5, label="实测（每点 50 ms）"); a.axvline(S0/fs, c=K, lw=1, ls="--"); a.text(S0/fs+.02, 26.3, "此后按稳态处理", va="center")
a.set(xlabel="录像时间 (s)", ylabel="1001 Hz 振幅 (px)", ylim=(18, 28), xlim=(0, 2.3)); a.grid(color=GRID, lw=.6); a.legend(loc="upper right"); save(fig, "fig4_envelope")
# ---------------------------------------------------------------- 图 5 频谱
fig, a = plt.subplots(figsize=(8.6, 3.6), layout="constrained"); a.semilogy(f1, a1, lw=.8, c=BLUE, label="1001 Hz 激振（稳态）"); a.semilogy(f2, a2, lw=.8, c=ORANGE, label="静态")
a.annotate(f"1001 Hz：{N['steady_amp_px']:.2f} px", (1001, 20), (1090, 12), va="center"); a.annotate("92 Hz", (N["line_92"][0], N["line_92"][1]), (130, .35), arrowprops=dict(arrowstyle="-", lw=.8)); a.annotate("1998 Hz", (1998, N["line_1998"][1]), (1800, .35), arrowprops=dict(arrowstyle="-", lw=.8))
a.set(xlabel="频率 (Hz)", ylabel="振幅 (px)", ylim=(1e-5, 60), xlim=(0, 2010)); a.set_yticks([1e-4, 1e-3, 1e-2, .1, 1, 10], ["0.0001", "0.001", "0.01", "0.1", "1", "10"]); a.minorticks_off(); a.grid(color=GRID, lw=.6); a.legend(loc="upper left", bbox_to_anchor=(.56, .84)); save(fig, "fig5_spectrum")
json.dump(N, open(P_ / "numbers.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(N, indent=0, ensure_ascii=False))
