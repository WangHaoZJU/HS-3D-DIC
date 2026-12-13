"""惠威 B3N 障板（3D 打印版）参数化模型。

在 FreeCAD 自带的 Python 里运行（无界面）：
    /Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd \
        -c "exec(open('hardware/baffle/make_baffle.py', encoding='utf-8').read())"

输出（与本脚本同目录）：baffle.FCStd、baffle.step、baffle.stl（建模坐标），
baffle_print.stl（已翻转成打印方向：上表面朝下贴平台，切片软件里直接用）

坐标：板中心为原点，x 沿长边（铝板长边方向），y 沿短边，z 向上；
障板上表面 z = 0，喇叭从下方安装，铝板放在上表面的泡沫垫上。
详见 docs/实验方案/02_障板3D打印与安装.md。

打印：上表面朝下贴平台，支脚朝上；底部延长板悬空，需从热床生成支撑。
外形 160 × 170 × 70 mm（含延长板）。
"""

import os

import FreeCAD as App
import Mesh
import Part

V = App.Vector

# ---------------- 参数（mm）。喇叭到货后先实测，再按需修改 ----------------
BOARD_X, BOARD_Y = 160.0, 120.0  # 障板外形（v2：由 200×150 缩小，整体可放进 180×180 的打印平台）
BOARD_T = 5.0                    # 板厚（3D 打印取 5 mm，比 3 mm 刚）
CORNER_R = 6.0                   # 外形圆角

HOLE_D = 75.0        # 中心通孔。喇叭从下方装，孔要能让开折环：实测折环外径 + ≥1 mm
SCREW_PCD = 83.0     # 安装孔圆周直径（B3N 图纸 Ø83）
SCREW_D = 3.4        # M3 过孔（打印孔会略缩，取 3.4）
SCREW_ANGLES = (0, 90, 180, 270)  # 安装孔落在 x、y 轴上，避开泡沫垫

PAD_XY = (30.0, 32.0)  # 泡沫垫中心 (±x, ±y)，在目标模态节线附近
PAD_POCKET = 6.0       # 泡沫垫定位浅槽边长（泡沫约 5×5 mm）
PAD_DEPTH = 0.8

PLATE_X, PLATE_Y = 100.0, 70.0  # 铝板外形，用于刻定位线
GROOVE_W, GROOVE_D = 0.8, 0.4   # 定位刻线宽、深
GROOVE_GAP = 0.5                # 刻线离铝板边缘的间隙

RIM_W, RIM_H = 3.0, 10.0  # 板下方周边加强筋：宽、高
LEG = 14.0                # 四角支脚截面边长
LEG_H = 65.0              # 支脚高度（板下表面往下）；B3N 深约 53 mm，留约 12 mm 余量

# 光学平台固定：每条支脚底部向外伸出一块延长板（与支脚底面齐平），
# 板上开 M6 内六角圆柱头螺钉沉头孔，孔距为平台孔距的整数倍。
# 孔在障板短边（y 方向）外侧，正上方没有遮挡，可以直接从上方拧螺钉。
# 注意：倒置打印时延长板悬空，需要加支撑。
MOUNT = True
TABLE_PITCH = 25.0            # 光学平台螺纹孔间距
MOUNT_NX, MOUNT_NY = 5, 6     # 孔距 = 5×25 = 125 mm（x）、6×25 = 150 mm（y）
TAB_T = 10.0                  # 延长板厚度
TAB_W = 20.0                  # 延长板宽度（x 方向），以孔为中心
TAB_END = 10.0                # 孔中心到延长板外端的距离
CB_D, CB_DEPTH = 11.0, 6.5    # 沉头孔（M6 圆柱头 Ø10 × 6）：直径、深度
MOUNT_HOLE_D = 6.6            # M6 过孔

OUT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else "hardware/baffle"
# --------------------------------------------------------------------------


def rounded_box(x, y, z0, h, r):
    """中心在原点的圆角矩形柱体，z 从 z0 到 z0 + h。"""
    box = Part.makeBox(x, y, h, V(-x / 2, -y / 2, z0))
    if r <= 0:
        return box
    vertical = [e for e in box.Edges if abs(e.Vertexes[0].Point.z - e.Vertexes[1].Point.z) > 1e-6]
    return box.makeFillet(r, vertical)


def build():
    t = BOARD_T
    # 板体（z: -t … 0）
    body = rounded_box(BOARD_X, BOARD_Y, -t, t, CORNER_R)

    # 周边加强筋（板下方）
    rim_outer = rounded_box(BOARD_X, BOARD_Y, -t - RIM_H, RIM_H, CORNER_R)
    rim_inner = rounded_box(BOARD_X - 2 * RIM_W, BOARD_Y - 2 * RIM_W, -t - RIM_H - 1, RIM_H + 2,
                            max(CORNER_R - RIM_W, 0.5))
    body = body.fuse(rim_outer.cut(rim_inner))

    # 四角支脚
    for sx in (-1, 1):
        for sy in (-1, 1):
            x0 = sx * (BOARD_X / 2 - RIM_W) - (LEG if sx > 0 else 0)
            y0 = sy * (BOARD_Y / 2 - RIM_W) - (LEG if sy > 0 else 0)
            leg = Part.makeBox(LEG, LEG, LEG_H, V(x0, y0, -t - LEG_H))
            body = body.fuse(leg)
            if MOUNT:
                mx = sx * MOUNT_NX * TABLE_PITCH / 2
                my = sy * MOUNT_NY * TABLE_PITCH / 2
                z_bot = -t - LEG_H
                y_far = my + sy * TAB_END
                # x 方向：以孔为中心宽 TAB_W，并且盖满支脚底面
                tx0 = min(mx - TAB_W / 2, x0)
                tx1 = max(mx + TAB_W / 2, x0 + LEG)
                y_leg_in = y0 + (LEG if sy < 0 else 0)  # 支脚靠板中心一侧的边
                tab = Part.makeBox(tx1 - tx0, abs(y_far - y_leg_in), TAB_T,
                                   V(tx0, min(y_leg_in, y_far), z_bot))
                body = body.fuse(tab)
    body = body.removeSplitter()
    if MOUNT:
        z_bot = -t - LEG_H
        for sx in (-1, 1):
            for sy in (-1, 1):
                mx = sx * MOUNT_NX * TABLE_PITCH / 2
                my = sy * MOUNT_NY * TABLE_PITCH / 2
                body = body.cut(Part.makeCylinder(CB_D / 2, CB_DEPTH + 1, V(mx, my, z_bot + TAB_T - CB_DEPTH)))
                body = body.cut(Part.makeCylinder(MOUNT_HOLE_D / 2, TAB_T + 2, V(mx, my, z_bot - 1)))
        body = body.removeSplitter()

    cuts = []
    # 中心通孔
    cuts.append(Part.makeCylinder(HOLE_D / 2, t + 2, V(0, 0, -t - 1)))
    # 安装孔
    import math
    for a in SCREW_ANGLES:
        x = SCREW_PCD / 2 * math.cos(math.radians(a))
        y = SCREW_PCD / 2 * math.sin(math.radians(a))
        cuts.append(Part.makeCylinder(SCREW_D / 2, t + 2, V(x, y, -t - 1)))
    # 泡沫垫定位浅槽（上表面）
    px, py = PAD_XY
    s = PAD_POCKET
    for sx in (-1, 1):
        for sy in (-1, 1):
            cuts.append(Part.makeBox(s, s, PAD_DEPTH + 1, V(sx * px - s / 2, sy * py - s / 2, -PAD_DEPTH)))
    # 铝板外形定位刻线（上表面）
    gx = PLATE_X / 2 + GROOVE_GAP
    gy = PLATE_Y / 2 + GROOVE_GAP
    w = GROOVE_W
    z = -GROOVE_D
    hgt = GROOVE_D + 1
    cuts += [
        Part.makeBox(2 * gx + 2 * w, w, hgt, V(-gx - w, gy, z)),
        Part.makeBox(2 * gx + 2 * w, w, hgt, V(-gx - w, -gy - w, z)),
        Part.makeBox(w, 2 * gy, hgt, V(gx, -gy, z)),
        Part.makeBox(w, 2 * gy, hgt, V(-gx - w, -gy, z)),
    ]
    # x、y 轴向刻线（铝板外侧，用来对中和标记方向）
    for sx in (-1, 1):
        cuts.append(Part.makeBox(12, w, hgt, V(sx * (gx + 4) - (12 if sx < 0 else 0), -w / 2, z)))
    for sy in (-1, 1):  # y 向刻线从 M3 安装孔外侧开始，避免被螺丝头盖住
        cuts.append(Part.makeBox(w, 8, hgt, V(-w / 2, sy * (gy + 10) - (8 if sy < 0 else 0), z)))
    # x 正方向箭头标记：一个小三角刻槽
    tip = gx + 22
    tri = Part.makePolygon([V(tip, 0, z), V(tip - 5, 2.5, z), V(tip - 5, -2.5, z), V(tip, 0, z)])
    cuts.append(Part.Face(tri).extrude(V(0, 0, hgt)))

    for c in cuts:
        body = body.cut(c)
    return body.removeSplitter()


shape = build()
doc = App.newDocument("Baffle")
obj = doc.addObject("Part::Feature", "Baffle_B3N")
obj.Shape = shape
doc.recompute()

os.makedirs(OUT_DIR, exist_ok=True)
fcstd = os.path.join(OUT_DIR, "baffle.FCStd")
step = os.path.join(OUT_DIR, "baffle.step")
stl = os.path.join(OUT_DIR, "baffle.stl")
stl_print = os.path.join(OUT_DIR, "baffle_print.stl")
doc.saveAs(fcstd)
Part.export([obj], step)
mesh = Mesh.Mesh(shape.tessellate(0.05))
mesh.write(stl)
# 打印方向：绕 x 轴转 180°，上表面 (z = 0) 落到平台上，支脚朝上
flipped = shape.copy()
flipped.rotate(V(0, 0, 0), V(1, 0, 0), 180)
Mesh.Mesh(flipped.tessellate(0.05)).write(stl_print)

bb = shape.BoundBox
print(f"valid={shape.isValid()} solids={len(shape.Solids)}")
print(f"bbox x {bb.XMin:.1f}..{bb.XMax:.1f}  y {bb.YMin:.1f}..{bb.YMax:.1f}  z {bb.ZMin:.1f}..{bb.ZMax:.1f}")
if MOUNT:
    print(f"mount holes at x=+/-{MOUNT_NX * TABLE_PITCH / 2:g}, y=+/-{MOUNT_NY * TABLE_PITCH / 2:g}; "
          f"pitch {MOUNT_NX * TABLE_PITCH:g} x {MOUNT_NY * TABLE_PITCH:g} mm = {MOUNT_NX} x {MOUNT_NY} grid steps")
print(f"volume {shape.Volume / 1000:.1f} cm3  (PLA at 100% infill ~{shape.Volume / 1000 * 1.24:.0f} g)")
print(f"saved: {fcstd}\n       {step}\n       {stl}\n       {stl_print}")
