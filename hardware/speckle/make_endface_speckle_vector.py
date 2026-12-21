"""Vector A4 speckle sheet with larger dots, for printers that blur the 1200 dpi raster sheet.

Every dot is a filled vector circle, so the printer renders it at its own native
resolution (no image resampling in the driver). Dot sizes 150-300 um suit a camera
at about 0.04-0.05 mm/px (105 mm macro at roughly 1:2), where the 2 mm end face
is 40-50 px tall. A line-pair target shows what the printer can resolve.
Usage: python3 make_endface_speckle_vector.py --out DIR [--seed N]
"""
import argparse
import os
import zlib

import numpy as np

PT = 72 / 25.4                      # points per mm
PAGE_W, PAGE_H = 210.0, 297.0
SIZES_UM = [150, 200, 250, 300]
PITCH_FACTOR = 1.30                 # ~43 % black before toner dot gain
K = 0.5523                          # Bezier circle constant


class Page:
    def __init__(self):
        self.ops = []

    def _p(self, x, y):             # mm from top-left -> pt from bottom-left
        return x * PT, (PAGE_H - y) * PT

    def text(self, x, y, s, size=8.0):
        X, Y = self._p(x, y)
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"BT /F1 {size:.1f} Tf {X:.2f} {Y - size * 0.8:.2f} Td ({s}) Tj ET")

    def line(self, x0, y0, x1, y1, w=0.12):
        X0, Y0 = self._p(x0, y0)
        X1, Y1 = self._p(x1, y1)
        self.ops.append(f"{w * PT:.3f} w {X0:.2f} {Y0:.2f} m {X1:.2f} {Y1:.2f} l S")

    def rect(self, x, y, w, h, fill=False, lw=0.12):
        X, Y = self._p(x, y + h)
        op = "f" if fill else "S"
        self.ops.append(f"{lw * PT:.3f} w {X:.3f} {Y:.3f} {w * PT:.3f} {h * PT:.3f} re {op}")

    def speckle(self, x0, y0, w, h, d_um, rng):
        """Jittered-grid dots inside a clipped rectangle; returns nominal black fraction."""
        d = d_um / 1000.0
        p = PITCH_FACTOR * d
        nx, ny = int(np.ceil(w / p)) + 2, int(np.ceil(h / p)) + 2
        cx = x0 + (np.arange(nx)[None, :] + rng.uniform(0, 1, (ny, nx))) * p - p
        cy = y0 + (np.arange(ny)[:, None] + rng.uniform(0, 1, (ny, nx))) * p - p
        r = 0.5 * d * np.clip(1 + 0.15 * rng.standard_normal((ny, nx)), 0.7, 1.3)
        X, Y = self._p(x0, y0 + h)
        out = [f"q {X:.3f} {Y:.3f} {w * PT:.3f} {h * PT:.3f} re W n"]
        for x, y, rr in zip(cx.ravel(), cy.ravel(), r.ravel()):
            if x + rr < x0 or x - rr > x0 + w or y + rr < y0 or y - rr > y0 + h:
                continue
            X, Y = self._p(x, y)
            R = rr * PT
            k = K * R
            out.append(
                f"{X + R:.2f} {Y:.2f} m "
                f"{X + R:.2f} {Y + k:.2f} {X + k:.2f} {Y + R:.2f} {X:.2f} {Y + R:.2f} c "
                f"{X - k:.2f} {Y + R:.2f} {X - R:.2f} {Y + k:.2f} {X - R:.2f} {Y:.2f} c "
                f"{X - R:.2f} {Y - k:.2f} {X - k:.2f} {Y - R:.2f} {X:.2f} {Y - R:.2f} c "
                f"{X + k:.2f} {Y - R:.2f} {X + R:.2f} {Y - k:.2f} {X + R:.2f} {Y:.2f} c f")
        out.append("Q")
        self.ops.append("\n".join(out))
        return np.pi * np.mean(r ** 2) / p ** 2


def write_pdf(path, content):
    data = zlib.compress(content.encode(), 9)
    pw, ph = PAGE_W * PT, PAGE_H * PT
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.4f} {ph:.4f}] "
        f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Length {len(data)} /Filter /FlateDecode >>\nstream\n".encode() + data + b"\nendstream",
    ]
    out, offs = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as f:
        f.write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pg = Page()

    pg.text(15, 12, "End-face speckle sheet (VECTOR, large dots)  -  Al plate 2 mm end face, 2D-DIC at ~0.04-0.05 mm/px", 11)
    pg.text(15, 19, "PRINT AT 100 % / ACTUAL SIZE (no 'fit to page'), best quality, toner saving OFF. Check: bar = 50.0 mm, square = 10.0 mm.", 8)

    # ruler and square
    y = 31
    pg.line(15, y, 65, y)
    for i in range(51):
        L = 3 if i % 10 == 0 else (2 if i % 5 == 0 else 1.2)
        pg.line(15 + i, y, 15 + i, y - L)
        if i % 10 == 0:
            pg.text(15 + i - 1, y + 1, str(i), 6)
    pg.rect(80, y - 8, 10, 10)
    pg.text(92, y - 4, "10 mm", 7)

    # line-pair resolution target: 5 black bars of width w, gap w
    pg.text(110, 22.5, "Printer resolution test (bar = gap width):", 7)
    x = 110
    for w_um in (50, 75, 100, 150, 200, 300):
        w = w_um / 1000.0
        for i in range(5):
            pg.rect(x + 2 * i * w, 25, w, 5, fill=True, lw=0)
        pg.text(x, 31.5, f"{w_um}", 6)
        x += 10 * w + 4.5
    pg.text(110, 35.5, "Use the smallest size whose bars stay clearly separated (check with a magnifier / phone macro).", 6)

    sw, sh = 75.0, 4.0
    cols = (22.0, 113.0)
    y = 44
    for k, d in enumerate(SIZES_UM):
        tag = "EFGH"[k]
        pg.text(15, y, f"{tag}:  dot {d} um nominal  =  {d / 40:.1f} px at 0.040 mm/px,  {d / 50:.1f} px at 0.050 mm/px"
                       f"   (strips 75 x 4 mm, trim to 2 mm after sticking)", 8)
        y += 7.5
        for row in range(2):
            for c, x0 in enumerate(cols):
                pg.speckle(x0, y, sw, sh, d, rng)
                for xx, sx in ((x0, -1), (x0 + sw, 1)):
                    for yy, sy in ((y, -1), (y + sh, 1)):
                        pg.line(xx + sx * 1.0, yy, xx + sx * 3.5, yy)
                        pg.line(xx, yy + sy * 1.0, xx, yy + sy * 3.5)
                pg.text(x0 - 8.5, y + 0.6, f"{tag}{row * 2 + c + 1}", 7)
            y += sh + 4.5
        y += 2.5

    pg.text(15, y + 1, "Camera test patches 40 x 30 mm (about the field of view at 0.035 mm/px). Pick the size whose dots are 3-5 px on camera.", 8)
    y += 7
    for k, d in enumerate(SIZES_UM):
        x0 = 15 + k * 46
        pg.speckle(x0, y, 40, 30, d, rng)
        pg.rect(x0, y, 40, 30)
        pg.text(x0, y + 31.5, f"{'EFGH'[k]}: {d} um", 7)
    y += 39

    for s in ["How to use:",
              "1. Set the camera to about 0.04-0.05 mm/px (105 mm macro near 1:2); the 2 mm end face is then 40-50 px tall.",
              "2. Photograph the test patches; choose the size whose dots are 3-5 px. Use subsets of about 21-25 px.",
              "3. Stick a strip with a thin glue stick or thin double-sided tape, press flat, trim flush to the 2 mm face with a sharp blade.",
              "If even these print blurred: use the spray / toner-powder method instead (see notes)."]:
        pg.text(15, y, s, 7)
        y += 4.0

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "endface_speckle_A4_vector_large.pdf")
    write_pdf(path, "0 g 0 G\n" + "\n".join(pg.ops))
    print("pdf bytes", os.path.getsize(path), "last y mm", round(y, 1))


if __name__ == "__main__":
    main()
