"""障板尺寸图：从 baffle.step 切出轮廓，按 make_baffle.py 的参数标注尺寸。

先运行 make_baffle.py 生成 baffle.step，再在 FreeCAD 自带的 Python 里运行本脚本（仓库根目录下）：
    /Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd \
        -c "exec(open('hardware/baffle/draw_dimensions.py', encoding='utf-8').read())"

输出：hardware/baffle/baffle_dimensions.png、baffle_dimensions.pdf
"""

import os

import FreeCAD as App
import Part
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

HERE = "hardware/baffle"
# 只读取 make_baffle.py 的参数段，不重新建模
_src = open(os.path.join(HERE, "make_baffle.py"), encoding="utf-8").read()
P = {"os": os, "__file__": os.path.join(HERE, "make_baffle.py")}
exec(_src[_src.index("V = App.Vector"):_src.index("def rounded_box")], {"App": App, **P}, P)

BX, BY, T = P["BOARD_X"], P["BOARD_Y"], P["BOARD_T"]
H = T + P["LEG_H"]
LEG, RIM_W, RIM_H = P["LEG"], P["RIM_W"], P["RIM_H"]
PITCH, NX, NY = P["TABLE_PITCH"], P["MOUNT_NX"], P["MOUNT_NY"]
MX, MY = NX * PITCH / 2, NY * PITCH / 2
TAB_T, TAB_W, TAB_END = P["TAB_T"], P["TAB_W"], P["TAB_END"]
CB_D, CB_DEPTH, M6 = P["CB_D"], P["CB_DEPTH"], P["MOUNT_HOLE_D"]
GX, GY = P["PLATE_X"] / 2 + P["GROOVE_GAP"], P["PLATE_Y"] / 2 + P["GROOVE_GAP"]
LEG_X1 = BX / 2 - RIM_W            # 支脚外侧 x
LEG_X0 = LEG_X1 - LEG              # 支脚内侧 x
LEG_Y1 = BY / 2 - RIM_W
LEG_Y0 = LEG_Y1 - LEG              # 支脚靠中心一侧 y（延长板从这里开始）
FY = 2 * (MY + TAB_END)            # 含延长板的 y 向总长
TAB_X1 = max(MX + TAB_W / 2, LEG_X1)
FX = max(BX, 2 * TAB_X1)

shape = Part.read(os.path.join(HERE, "baffle.step"))
V = App.Vector


def cut(normal, d, keep):
    return [np.array([[p[i] for i in keep] for p in e.discretize(Deflection=0.03)])
            for w in shape.slice(V(*normal), d) for e in w.Edges]


S = {
    "top": cut((0, 0, 1), -0.2, (0, 1)),
    "tab": cut((0, 0, 1), -H + TAB_T / 2, (0, 1)),
    "secA": cut((0, 1, 0), 0.0, (0, 2)),
    "secAleg": cut((0, 1, 0), -(LEG_Y0 + LEG / 2), (0, 2)),
    "secB": cut((1, 0, 0), MX, (1, 2)),
    "secBleg": cut((1, 0, 0), (LEG_X0 + LEG_X1) / 2, (1, 2)),
}

plt.rcParams["font.sans-serif"] = ["PingFang SC", "PingFang HK", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
DC, FS = "#c0392b", 9


def draw(ax, key, **kw):
    kw.setdefault("color", "k")
    kw.setdefault("lw", 1.0)
    for a in S[key]:
        ax.plot(a[:, 0], a[:, 1], **kw)


def _arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<|-|>", color=DC, lw=0.7,
                                                    mutation_scale=8, shrinkA=0, shrinkB=0))


def hdim(ax, x1, x2, y, text, ext=None, below=False, tx=None):
    if ext is not None:
        for x in (x1, x2):
            ax.plot([x, x], [ext, y + np.sign(y - ext) * 2], color=DC, lw=0.4)
    _arrow(ax, (x1, y), (x2, y))
    ax.text((x1 + x2) / 2 if tx is None else tx, y + (-1.2 if below else 1.2), text, color=DC,
            ha="center", va="top" if below else "bottom", fontsize=FS)


def vdim(ax, y1, y2, x, text, ext=None, right=False, ty=None):
    if ext is not None:
        for y in (y1, y2):
            ax.plot([ext, x + np.sign(x - ext) * 2], [y, y], color=DC, lw=0.4)
    _arrow(ax, (x, y1), (x, y2))
    ax.text(x + (1.2 if right else -1.2), (y1 + y2) / 2 if ty is None else ty, text, color=DC,
            ha="left" if right else "right", va="center", fontsize=FS)


def note(ax, xy, xytext, text, ha="left"):
    ax.annotate(text, xy=xy, xytext=xytext, color=DC, fontsize=FS, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=DC, lw=0.5))


fig = plt.figure(figsize=(16.5, 11.7))
fig.text(0.03, 0.975, f"惠威 B3N 障板（3D 打印）尺寸图    单位 mm    外形 {FX:g} × {FY:g} × {H:g}（含延长板）"
         "    hardware/baffle/make_baffle.py", fontsize=13, va="top")

# ---------------- 俯视图 ----------------
ax = fig.add_axes([0.02, 0.33, 0.56, 0.60])
draw(ax, "tab", color="0.45", lw=0.8, ls="--")
draw(ax, "top", lw=1.1)
ax.add_patch(Circle((0, 0), P["SCREW_PCD"] / 2, fill=False, ls="-.", color="0.5", lw=0.6))
ax.plot([-FX / 2 - 15, FX / 2 + 15], [0, 0], color="0.6", lw=0.5, ls="-.")
ax.plot([0, 0], [-FY / 2 - 15, FY / 2 + 15], color="0.6", lw=0.5, ls="-.")
ax.set_title("俯视图（上表面；虚线 = 支脚与底部延长板）", fontsize=11, loc="left")
hdim(ax, -BX / 2, BX / 2, -FY / 2 - 14, f"{BX:g}", ext=-BY / 2, below=True)
vdim(ax, -FY / 2, FY / 2, -FX / 2 - 30, f"{FY:g}", ext=-TAB_X1)
vdim(ax, -BY / 2, BY / 2, -FX / 2 - 15, f"{BY:g}", ext=-BX / 2)
hdim(ax, -MX, MX, FY / 2 + 8, f"{2 * MX:g} = {NX}×{PITCH:g}（M6 孔距）", ext=MY)
vdim(ax, -MY, MY, FX / 2 + 14, f"{2 * MY:g} = {NY}×{PITCH:g}", ext=TAB_X1, right=True)
hdim(ax, -GX, GX, GY + 8, f"{2 * GX:g}（铝板定位框内尺寸）", ext=GY, tx=-28)
vdim(ax, -GY, GY, -GX - 8, f"{2 * GY:g}", ext=-GX, ty=18)
note(ax, (-P["HOLE_D"] / 2 * 0.71, -P["HOLE_D"] / 2 * 0.71), (-20, -GY - 13),
     f"Ø{P['HOLE_D']:g} 通孔（让开折环）", ha="right")
note(ax, (1.5, -P["SCREW_PCD"] / 2), (20, -GY - 13), f"4×Ø{P['SCREW_D']:g}（M3）\n均布于 Ø{P['SCREW_PCD']:g}")
px, py = P["PAD_XY"]
RX = FX / 2 + 26  # 右侧引线文字的 x 位置（在孔距尺寸线外侧）
note(ax, (px + 2, py), (RX, BY / 2 - 16),
     f"4×泡沫垫槽 {P['PAD_POCKET']:g}×{P['PAD_POCKET']:g} 深 {P['PAD_DEPTH']:g}\n中心 (±{px:g}, ±{py:g})")
note(ax, (GX + 0.4, -20), (RX, -BY / 2 + 14), f"定位刻线 宽 {P['GROOVE_W']:g} 深 {P['GROOVE_D']:g}")
note(ax, (GX + 21, 0), (RX, 16), "+x 方向箭头")
note(ax, (BX / 2 - 1.8, BY / 2 - 1.8), (RX, BY / 2 + 4), f"圆角 R{P['CORNER_R']:g}")
note(ax, (MX + CB_D / 2, -MY), (RX, -FY / 2 + 2), "4×M6 沉头孔（见剖面 B-B）")
ax.set_xlim(-FX / 2 - 48, FX / 2 + 80)
ax.set_ylim(-FY / 2 - 26, FY / 2 + 20)
ax.set_aspect("equal")
ax.axis("off")

# ---------------- 正视剖面 A-A ----------------
bx = fig.add_axes([0.02, 0.03, 0.56, 0.27])
draw(bx, "secAleg", color="0.45", lw=0.8, ls="--")
draw(bx, "secA", lw=1.1)
bx.set_title(f"正视剖面 A-A（y = 0；虚线 = y = −{LEG_Y0 + LEG / 2:g} 处的支脚和延长板）", fontsize=11, loc="left")
vdim(bx, -H, 0, -FX / 2 - 22, f"{H:g}", ext=-BX / 2)
vdim(bx, -H, -T, -FX / 2 - 10, f"{P['LEG_H']:g}", ext=-LEG_X1)
vdim(bx, -T, 0, BX / 2 + 8, f"{T:g}", ext=BX / 2, right=True)
vdim(bx, -T - RIM_H, 0, BX / 2 + 20, f"{T + RIM_H:g}", ext=BX / 2, right=True)
vdim(bx, -H, -H + TAB_T, TAB_X1 + 8, f"{TAB_T:g}", ext=TAB_X1, right=True)
hdim(bx, -P["HOLE_D"] / 2, P["HOLE_D"] / 2, 6, f"Ø{P['HOLE_D']:g}", ext=0)
hdim(bx, -P["SCREW_PCD"] / 2, P["SCREW_PCD"] / 2, 14, f"Ø{P['SCREW_PCD']:g}（M3 孔中心）", ext=0)
hdim(bx, LEG_X0, LEG_X1, -H - 8, f"{LEG:g}", ext=-H, below=True)
bx.text(-BX / 2 + 22, -H / 2, f"支脚 {LEG:g}×{LEG:g}，高 {P['LEG_H']:g}（板下）\n"
        f"板下周边加强筋 宽 {RIM_W:g}、高 {RIM_H:g}", fontsize=FS, color=DC)
bx.set_xlim(-FX / 2 - 48, FX / 2 + 80)
bx.set_ylim(-H - 18, 26)
bx.set_aspect("equal")
bx.axis("off")

# ---------------- 剖面 B-B（过 M6 孔） ----------------
cx = fig.add_axes([0.60, 0.38, 0.38, 0.52])
draw(cx, "secBleg", color="0.45", lw=0.8, ls="--")
draw(cx, "secB", lw=1.2)
cx.set_title(f"剖面 B-B（x = {MX:g}，过 M6 孔；虚线 = x = {(LEG_X0 + LEG_X1) / 2:g} 处的支脚）  放大",
             fontsize=11, loc="left")
yE = MY + TAB_END
hdim(cx, BY / 2, yE, 6, f"{yE - BY / 2:g}（伸出板外）", ext=0)
hdim(cx, MY, yE, -H - 8, f"{TAB_END:g}", ext=-H, below=True)
hdim(cx, LEG_Y0, yE, -H - 18, f"{yE - LEG_Y0:g}（延长板总长）", ext=-H, below=True)
hdim(cx, MY - CB_D / 2, MY + CB_D / 2, -H + TAB_T + 6, f"Ø{CB_D:g}", ext=-H + TAB_T)
note(cx, (MY - M6 / 2, -H + 2), (LEG_Y0 - 4, -H + 4), f"Ø{M6:g} 通孔", ha="right")
vdim(cx, -H + TAB_T - CB_DEPTH, -H + TAB_T, yE + 5, f"{CB_DEPTH:g}", ext=yE, right=True)
vdim(cx, -H, -H + TAB_T - CB_DEPTH, yE + 12, f"{TAB_T - CB_DEPTH:g}", ext=yE, right=True)
vdim(cx, -H, -H + TAB_T, yE + 20, f"{TAB_T:g}", ext=yE, right=True)
cx.text(LEG_Y0 + 2, -H / 2, "支脚", fontsize=FS + 1)
cx.set_xlim(LEG_Y0 - 22, yE + 34)
cx.set_ylim(-H - 26, 14)
cx.set_aspect("equal")
cx.axis("off")

# ---------------- 说明 ----------------
fig.text(0.61, 0.34, "\n".join([
    "说明",
    "1. 坐标原点在障板上表面中心；x 沿铝板长边，y 沿短边，z 向上。",
    f"2. 外形 {FX:g} × {FY:g} × {H:g}（含延长板）；障板本体 {BX:g} × {BY:g} × {T:g}。",
    "3. 喇叭从下方安装：M3 × 12 螺钉 + 螺母，4 孔落在 x、y 轴上。",
    f"4. 光学平台：4 × M6 × 12 内六角圆柱头螺钉，孔距 {2 * MX:g} × {2 * MY:g}"
    f"（{NX} × {PITCH:g}，{NY} × {PITCH:g}）。",
    "5. 铝板 100 × 70 × 2 放入定位框；泡沫垫放入定位槽。",
    f"6. 中心通孔 Ø{P['HOLE_D']:g} 需大于实测折环外径 ≥ 1 mm（参数 HOLE_D）。",
    "7. 打印：上表面朝下；延长板悬空，需从热床生成支撑。",
    "   PLA/PETG，4 圈外壁，40% gyroid。",
]), fontsize=10, va="top", linespacing=1.6)

fig.savefig(os.path.join(HERE, "baffle_dimensions.png"), dpi=130)
fig.savefig(os.path.join(HERE, "baffle_dimensions.pdf"))
print("saved dimension drawing")
