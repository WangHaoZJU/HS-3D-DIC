"""自由–自由矩形薄板的固有频率、振型与声激励响应估算。

方法：Kirchhoff 薄板 + Rayleigh–Ritz，基函数为 Legendre 多项式 P_m(ξ)·P_n(η)。
按 x、y 两个方向的奇偶性分成 4 个对称类（SS/SA/AS/AA）分别求解：
S = 关于该方向中线对称，A = 反对称。喇叭放在板中心时只能激起 SS 类。

声激励模型（量级估计）：喇叭在板下方近距离，压力 p 均匀作用在以 (x0, y0)
为中心、直径 d 的圆形区域内，其余区域为 0。共振时波腹振幅
    w_max = Q · ∫_disc p φ dA / (ω² ρh ∫ φ² dA)，φ 按 max|φ| = 1 归一化。
注意：自由板的弹性模态与刚体平动正交，∫φ dA = 0，所以**均匀压满整块板时
激不起任何弹性模态**，必须让压力集中在局部（小喇叭 / 导声管对准波腹）。

用法示例：
    uv run python scripts/plate_modes.py --a 350 --b 225 --h 2 --E 70 --rho 2794
    uv run python scripts/plate_modes.py --a 140 --b 100 --h 2 --plot plate.png \
        --speaker-d 30 --Q 100 --pressure 20
    uv run python scripts/plate_modes.py --design 1000 --aspect 1.4 --h 2
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from numpy.polynomial import legendre as L
from scipy.linalg import eigh

CLASSES = ("SS", "SA", "AS", "AA")  # 第 1 个字母：x 方向；第 2 个：y 方向


def _leg_1d(order: int, nq: int):
    """Legendre 基在 [-1,1] 上的 1D 积分矩阵（ξ 域）。"""
    xq, wq = L.leggauss(nq)
    P = np.zeros((order + 1, nq))
    P1 = np.zeros_like(P)
    P2 = np.zeros_like(P)
    for m in range(order + 1):
        c = np.zeros(m + 1)
        c[m] = 1.0
        P[m] = L.legval(xq, c)
        P1[m] = L.legval(xq, L.legder(c, 1))
        P2[m] = L.legval(xq, L.legder(c, 2))
    W = wq[None, :]
    return {
        "00": (P * W) @ P.T,
        "11": (P1 * W) @ P1.T,
        "22": (P2 * W) @ P2.T,
        "20": (P2 * W) @ P.T,
    }


def _basis_values(order: int, xi: np.ndarray) -> np.ndarray:
    V = np.zeros((order + 1, xi.size))
    for m in range(order + 1):
        c = np.zeros(m + 1)
        c[m] = 1.0
        V[m] = L.legval(xi, c)
    return V


def solve_plate(a, b, h, E, rho, nu, order=18, n_grid=121):
    """返回按频率排序的模态列表。长度单位 m，E 单位 Pa。"""
    D = E * h**3 / (12 * (1 - nu**2))
    rh = rho * h
    I = _leg_1d(order, order + 3)
    sx, sy = 2.0 / a, 2.0 / b
    jac = a * b / 4.0

    xi = np.linspace(-1, 1, n_grid)
    eta = np.linspace(-1, 1, int(round(n_grid * b / a)) | 1)
    Vx = _basis_values(order, xi)
    Vy = _basis_values(order, eta)

    modes = []
    idx = np.arange(order + 1)
    for cls in CLASSES:
        mx = idx[idx % 2 == (0 if cls[0] == "S" else 1)]
        my = idx[idx % 2 == (0 if cls[1] == "S" else 1)]
        sub = lambda key, m: I[key][np.ix_(m, m)]  # noqa: E731
        Ex00, Ex11, Ex22, Ex20 = (sub(k, mx) for k in ("00", "11", "22", "20"))
        Ey00, Ey11, Ey22, Ey20 = (sub(k, my) for k in ("00", "11", "22", "20"))
        K = (
            sx**4 * np.kron(Ex22, Ey00)
            + sy**4 * np.kron(Ex00, Ey22)
            + nu * sx**2 * sy**2 * (np.kron(Ex20, Ey20.T) + np.kron(Ex20.T, Ey20))
            + 2 * (1 - nu) * sx**2 * sy**2 * np.kron(Ex11, Ey11)
        ) * D * jac
        M = np.kron(Ex00, Ey00) * rh * jac
        lam, vec = eigh(K, M)
        for k in range(lam.size):
            if lam[k] < 0 or not np.isfinite(lam[k]):
                lam_k = 0.0
            else:
                lam_k = lam[k]
            f = math.sqrt(lam_k) / (2 * math.pi)
            c = vec[:, k].reshape(mx.size, my.size)
            shape = Vx[mx].T @ c @ Vy[my]  # (nx, ny)
            shape = shape / np.max(np.abs(shape))
            modes.append({"f": f, "cls": cls, "shape": shape})
    modes.sort(key=lambda m: m["f"])
    # 前 3 个是刚体模态（平动 + 两个转动），频率 ≈ 0
    rigid = [m for m in modes if m["f"] < 1.0]
    elastic = [m for m in modes if m["f"] >= 1.0]
    grid = (xi * a / 2, eta * b / 2)
    return elastic, rigid, grid, D, rh


def acoustic_response(mode, grid, rh, x0, y0, d, p, Q):
    """局部均匀压力 p（Pa，峰值）在圆盘内 → 共振时波腹振幅（m）。"""
    X, Y = np.meshgrid(grid[0], grid[1], indexing="ij")
    dA = (grid[0][1] - grid[0][0]) * (grid[1][1] - grid[1][0])
    phi = mode["shape"]
    disc = (X - x0) ** 2 + (Y - y0) ** 2 <= (d / 2) ** 2
    F = p * np.sum(phi[disc]) * dA
    Mr = rh * np.sum(phi**2) * dA
    w = 2 * math.pi * mode["f"]
    return Q * F / (Mr * w**2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=float, default=140.0, help="长边 mm")
    ap.add_argument("--b", type=float, default=100.0, help="短边 mm")
    ap.add_argument("--h", type=float, default=2.0, help="厚度 mm")
    ap.add_argument("--E", type=float, default=68.9, help="弹性模量 GPa（6061-T6 约 68.9）")
    ap.add_argument("--rho", type=float, default=2700.0, help="密度 kg/m³")
    ap.add_argument("--nu", type=float, default=0.33)
    ap.add_argument("--order", type=int, default=18, help="每个方向 Legendre 阶数")
    ap.add_argument("--fmax", type=float, default=3000.0, help="只列出低于此频率的模态")
    ap.add_argument("--speaker-x", type=float, default=0.0, help="喇叭中心 x（mm，板中心为 0）")
    ap.add_argument("--speaker-y", type=float, default=0.0, help="喇叭中心 y（mm）")
    ap.add_argument("--speaker-d", type=float, default=0.0, help="作用圆盘直径 mm；0 = 不估算振幅")
    ap.add_argument("--pressure", type=float, default=20.0, help="圆盘内压力峰值 Pa")
    ap.add_argument("--Q", type=float, default=100.0, help="品质因数（阻尼比 ζ = 1/2Q）")
    ap.add_argument("--plot", type=str, default="", help="输出振型图 PNG")
    ap.add_argument("--plot-n", type=int, default=12, help="图中画前几阶")
    ap.add_argument("--design", type=float, default=0.0, help="目标频率 Hz：按 --aspect 给出各阶落在目标频率时的板尺寸")
    ap.add_argument("--aspect", type=float, default=1.4, help="--design 时的长宽比 a/b")
    args = ap.parse_args()

    E = args.E * 1e9
    h = args.h * 1e-3

    if args.design > 0:
        # f ∝ h / a²（长宽比固定）：先按 a = 1 m 求解，再缩放
        a_ref = 1.0
        el, _, _, _, _ = solve_plate(a_ref, a_ref / args.aspect, h, E, args.rho, args.nu, args.order)
        print(f"目标 {args.design:.0f} Hz，h = {args.h} mm，a/b = {args.aspect}：")
        print(f"{'阶':>3} {'类':>3} {'a (mm)':>8} {'b (mm)':>8} {'质量 g':>7}  前一阶 / 后一阶（缩放后）")
        for i, m in enumerate(el[:10]):
            a = a_ref * math.sqrt(m["f"] / args.design)
            b = a / args.aspect
            mass = args.rho * a * b * h * 1e3
            prev = el[i - 1]["f"] / m["f"] * args.design if i > 0 else float("nan")
            nxt = el[i + 1]["f"] / m["f"] * args.design
            print(
                f"{i + 1:>3} {m['cls']:>3} {a * 1e3:8.1f} {b * 1e3:8.1f} "
                f"{mass:7.1f}  {prev:7.0f} / {nxt:7.0f} Hz"
            )
        return

    el, rigid, grid, D, rh = solve_plate(
        args.a * 1e-3, args.b * 1e-3, h, E, args.rho, args.nu, args.order
    )
    mass = args.rho * args.a * args.b * args.h * 1e-9
    print(
        f"板 {args.a:g} × {args.b:g} × {args.h:g} mm，E = {args.E:g} GPa，ρ = {args.rho:g}，ν = {args.nu:g}；"
        f"质量 {mass * 1e3:.1f} g；刚体模态 {len(rigid)} 个"
    )
    est = args.speaker_d > 0
    hdr = f"{'阶':>3} {'f (Hz)':>9} {'类':>3}"
    if est:
        hdr += f"  {'波腹振幅 (µm)':>12}"
        print(
            f"声激励：圆盘 Ø{args.speaker_d:g} mm @ ({args.speaker_x:g}, {args.speaker_y:g}) mm，"
            f"p = {args.pressure:g} Pa（峰值），Q = {args.Q:g}"
        )
    print(hdr)
    for i, m in enumerate(el):
        if m["f"] > args.fmax:
            break
        line = f"{i + 1:>3} {m['f']:9.1f} {m['cls']:>3}"
        if est:
            w = acoustic_response(
                m, grid, rh, args.speaker_x * 1e-3, args.speaker_y * 1e-3,
                args.speaker_d * 1e-3, args.pressure, args.Q,
            )
            line += f"  {abs(w) * 1e6:12.2f}"
        print(line)

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = min(args.plot_n, len(el))
        cols = 4
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows * args.b / args.a + 0.6 * rows))
        X, Y = np.meshgrid(grid[0] * 1e3, grid[1] * 1e3, indexing="ij")
        for k, ax in enumerate(np.atleast_1d(axes).ravel()):
            ax.set_axis_off()
            if k >= n:
                continue
            m = el[k]
            ax.pcolormesh(X, Y, m["shape"], cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
            ax.contour(X, Y, m["shape"], levels=[0], colors="k", linewidths=1.0)
            if est:
                ax.add_patch(
                    plt.Circle((args.speaker_x, args.speaker_y), args.speaker_d / 2, fill=False, ls="--", color="g")
                )
            ax.set_aspect("equal")
            ax.set_title(f"#{k + 1}  {m['f']:.0f} Hz  {m['cls']}", fontsize=10)
        fig.suptitle(f"{args.a:g}×{args.b:g}×{args.h:g} mm free–free plate (black = nodal lines)", fontsize=11)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print(f"振型图已保存：{args.plot}")


if __name__ == "__main__":
    main()
