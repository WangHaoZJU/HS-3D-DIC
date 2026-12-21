"""A4 speckle sheet for the 2 mm end face of the 100x70x2 mm aluminium plate.

Target: single-camera 2D-DIC at about 0.02 mm/px (105 mm macro at 1:1), so dots
should be 3-5 px = 60-100 um after printing. Four nominal sizes are printed
because toner makes dots grow; pick the one that measures 3-5 px on camera.

Output is a lossless 1-bit, 1200 dpi PDF (written by hand: FlateDecode, no JPEG).
Usage: python3 make_endface_speckle.py --out DIR [--seed N]
"""
import argparse
import os
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 1200
PX_MM = DPI / 25.4
PAGE_W, PAGE_H = 210.0, 297.0
SIZES_UM = [60, 80, 100, 130]          # nominal dot diameters
PITCH_FACTOR = 1.22                    # grid pitch / dot diameter (~47 % black before toner dot gain)


def find_font():
    """DejaVu Sans via matplotlib if present, else a common system sans font."""
    try:
        from matplotlib import font_manager
        return font_manager.findfont("DejaVu Sans")
    except ImportError:
        pass
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(f):
            return f
    raise FileNotFoundError("no TrueType font found")


def mm(v):
    return int(round(v * PX_MM))


def speckle(w_px, h_px, d_px, rng):
    """Jittered-grid random dots; returns bool array (True = black)."""
    p = PITCH_FACTOR * d_px
    nx, ny = int(np.ceil(w_px / p)) + 2, int(np.ceil(h_px / p)) + 2
    cx = (np.arange(nx)[None, :] + rng.uniform(0, 1, (ny, nx))) * p - p
    cy = (np.arange(ny)[:, None] + rng.uniform(0, 1, (ny, nx))) * p - p
    r = 0.5 * d_px * np.clip(1 + 0.15 * rng.standard_normal((ny, nx)), 0.7, 1.3)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32) + 0.5
    ix = np.floor((xx + p) / p).astype(int)
    iy = np.floor((yy + p) / p).astype(int)
    black = np.zeros((h_px, w_px), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            jx = np.clip(ix + dx, 0, nx - 1)
            jy = np.clip(iy + dy, 0, ny - 1)
            black |= (xx - cx[jy, jx]) ** 2 + (yy - cy[jy, jx]) ** 2 < r[jy, jx] ** 2
    return black


def write_pdf_1bit(path, black):
    """Lossless 1-bit page: 1 = white, 0 = black (DeviceGray)."""
    h, w = black.shape
    data = zlib.compress(np.packbits(~black, axis=1).tobytes(), 9)
    pw, ph = PAGE_W / 25.4 * 72, PAGE_H / 25.4 * 72
    iw, ih = w / DPI * 72, h / DPI * 72
    content = f"q {iw:.4f} 0 0 {ih:.4f} 0 {ph - ih:.4f} cm /Im0 Do Q".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.4f} {ph:.4f}] "
        f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>".encode(),
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray "
        f"/BitsPerComponent 1 /Interpolate false /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode()
        + data + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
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
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    W, H = mm(PAGE_W), mm(PAGE_H)
    page = np.zeros((H, W), bool)
    img = Image.new("1", (W, H), 1)
    dr = ImageDraw.Draw(img)
    fpath = find_font()
    f_big, f_mid, f_small = (ImageFont.truetype(fpath, mm(s)) for s in (4.2, 2.8, 2.2))
    lw = max(1, mm(0.12))

    def text(x, y, s, f=f_mid):
        dr.text((mm(x), mm(y)), s, font=f, fill=0)

    def rect(x0, y0, x1, y1):
        dr.rectangle([mm(x0), mm(y0), mm(x1), mm(y1)], outline=0, width=lw)

    def line(x0, y0, x1, y1):
        dr.line([mm(x0), mm(y0), mm(x1), mm(y1)], fill=0, width=lw)

    def cut_marks(x0, y0, x1, y1, g=1.0, L=2.5):
        for x, sx in ((x0, -1), (x1, 1)):
            for y, sy in ((y0, -1), (y1, 1)):
                line(x + sx * g, y, x + sx * (g + L), y)
                line(x, y + sy * g, x, y + sy * (g + L))

    def put(x0, y0, w, h, d_um):
        blk = speckle(mm(w), mm(h), d_um / 1000 * PX_MM, rng)
        page[mm(y0):mm(y0) + blk.shape[0], mm(x0):mm(x0) + blk.shape[1]] |= blk
        return blk.mean()

    # header
    text(15, 12, "End-face speckle sheet  -  Al plate 100 x 70 x 2 mm, 2D-DIC at ~0.02 mm/px (1:1)", f_big)
    text(15, 19, "PRINT AT 100 % / ACTUAL SIZE (no 'fit to page'). Laser printer, 1200 dpi, toner saving OFF, matte paper.")
    text(15, 23.5, "Check with a ruler: bar below = 50.0 mm, square = 10.0 x 10.0 mm. Reprint if off by more than 1 %.")
    # ruler + square
    y = 39
    line(15, y, 65, y)
    for i in range(51):
        L = 3 if i % 10 == 0 else (2 if i % 5 == 0 else 1.2)
        line(15 + i, y, 15 + i, y - L)
        if i % 10 == 0:
            text(15 + i - 1, y + 0.8, str(i), f_small)
    text(68, y - 2.5, "mm", f_small)
    rect(80, y - 8, 90, y + 2)
    text(92, y - 4, "10 mm", f_small)

    # strips: 75 x 4 mm, stick on the end face and trim to 2 mm with a blade
    sw, sh = 75.0, 4.0
    cols = (22.0, 113.0)
    y = 46
    cover = {}
    for k, d in enumerate(SIZES_UM):
        tag = "ABCD"[k]
        text(15, y, f"{tag}:  dot {d} um nominal  =  {d / 20:.1f} px at 0.020 mm/px   "
                    f"(strips 75 x 4 mm, trim to 2 mm after sticking)")
        y += 8.0
        for row in range(3):
            for c, x0 in enumerate(cols):
                cover.setdefault(d, []).append(put(x0, y, sw, sh, d))
                cut_marks(x0, y, x0 + sw, y + sh)
                text(x0 - 8.5, y + 0.7, f"{tag}{row * 2 + c + 1}", f_small)
            y += sh + 4.0
        y += 2.0

    # camera test patches 25 x 20 mm (= field of view at 1:1)
    y += 2
    text(15, y, "Camera test patches, 25 x 20 mm (= field of view at 1:1). Pick the size whose dots are 3-5 px on camera.")
    y += 5.5
    for k, d in enumerate(SIZES_UM):
        x0 = 15 + k * 46
        cover[d].append(put(x0, y, 25, 20, d))
        rect(x0, y, x0 + 25, y + 20)
        text(x0, y + 21, f"{'ABCD'[k]}: {d} um", f_small)
    y += 28

    notes = [
        "How to use:",
        "1. Photograph the test patches at the real set-up; dots should be 3-5 px wide, black/white about half each.",
        "2. Cut a strip a little longer than 70 mm; stick with a thin glue stick or thin double-sided tape (no thick foam tape).",
        "3. Press flat, then trim the paper flush with the top and bottom edges of the 2 mm face using a sharp blade.",
        "4. Do not touch the printed side; keep it matte. Paper on the free end adds mass only (~mg), no bending strain there.",
        "Best result: laser water-slide decal paper (thinnest), or matte laser label paper.",
    ]
    for s in notes:
        text(15, y, s, f_small)
        y += 3.6

    # merge speckle into the vector-ish drawing and write outputs
    art = ~np.array(img, dtype=bool)
    full = page | art
    os.makedirs(a.out, exist_ok=True)
    pdf = os.path.join(a.out, "endface_speckle_A4.pdf")
    write_pdf_1bit(pdf, full)
    Image.fromarray(~full).convert("L").resize((W // 8, H // 8), Image.LANCZOS).save(
        os.path.join(a.out, "preview_page.png"))
    # 1200 dpi pixel = 21.2 um, i.e. almost exactly the camera pixel at 1:1 (20 um):
    crops = []
    for k, d in enumerate(SIZES_UM):
        x0, y0 = mm(15 + k * 46 + 5), mm(y - 28 - 3.6 * len(notes) + 5)
        crops.append(~full[y0:y0 + 120, x0:x0 + 120])
    strip = np.concatenate([np.pad(c, 6, constant_values=True) for c in crops], axis=1)
    Image.fromarray(strip).convert("L").resize((strip.shape[1] * 4, strip.shape[0] * 4), Image.NEAREST).save(
        os.path.join(a.out, "preview_camera_1to1.png"))
    for d in SIZES_UM:
        print(f"{d:4d} um: black fraction {np.mean(cover[d]):.3f}")
    print("page px", W, H, "pdf bytes", os.path.getsize(pdf), "last y mm", round(y, 1))


if __name__ == "__main__":
    main()
