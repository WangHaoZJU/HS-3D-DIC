"""Single-camera 2D-DIC of the plate end face: natural frequency, Q and amplitude.

Experiment plan: docs/实验方案/05_远心镜头端面测频实验.md. The end face (2 mm tall) is a
horizontal bright band in the image; the plate's bending motion is the vertical image
displacement of that band. One row of square subsets is tracked along the band.

    uv run python scripts/endface_vibration.py track DIR --fps 10000 --face 52 101 --out C1.npz
    uv run python scripts/endface_vibration.py analyze C1.npz --mm-per-px 0.04 [--drive 1036.5]
    uv run python scripts/endface_vibration.py ringdown C1.npz --mm-per-px 0.04 [--drive 1036.5]
    uv run python scripts/endface_vibration.py sweep E_f*.npz --mm-per-px 0.04

Every analysis writes <name>.<command>.png and <name>.<command>.json next to its input.
Displacement sign: positive = upward in the image.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import optimize, signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereodic.core.status import Status  # noqa: E402
from stereodic.core.types import ROI  # noqa: E402
from stereodic.dic.icgn import ICGNOptions  # noqa: E402
from stereodic.dic.interp import BORDER  # noqa: E402
from stereodic.dic.shape_functions import from_displacement  # noqa: E402
from stereodic.dic.temporal import TemporalMatchOptions, TemporalTracker  # noqa: E402
from stereodic.io.sequence import open_sequence  # noqa: E402
from stereodic.vibration.harmonic import fit_harmonic, refine_frequency  # noqa: E402

INTERP_ORDER = 5
MIN_VALID_FRACTION = 0.9  # subsets valid in fewer frames than this are dropped from analysis


# ----------------------------------------------------------------------------- track


def _row_centers(x0: int, x1: int, yc: int, half: int, step: int) -> np.ndarray:
    xs = np.arange(x0 + half, x1 - half + 1, step, dtype=np.float64)
    return np.column_stack([xs, np.full(xs.size, float(yc))])


def _coarse_shift(ref: np.ndarray, img: np.ndarray, max_disp: int) -> int:
    """Integer vertical shift of the face band, from ZNCC of the row-mean profiles.

    `ref` and `img` are the same crop, with `max_disp` spare rows above and below the band.
    """
    n = len(ref) - 2 * max_disp
    r = ref[max_disp : max_disp + n].mean(axis=1)
    win = np.lib.stride_tricks.sliding_window_view(img.mean(axis=1), n)
    win = win - win.mean(axis=1, keepdims=True)
    r = r - r.mean()
    score = win @ r / np.maximum(np.linalg.norm(win, axis=1) * np.linalg.norm(r), 1e-12)
    return int(np.argmax(score)) - max_disp


def cmd_track(a: argparse.Namespace) -> None:
    seq = open_sequence(a.src, a.pattern)
    n_total = len(seq)
    h_img, w_img = seq.frame_shape
    pad = BORDER[INTERP_ORDER] + 4

    y_top, y_bot = a.face
    if not 0 <= y_top < y_bot < h_img:
        raise SystemExit(f"--face {y_top} {y_bot} is outside the {w_img}x{h_img} image")
    yc = (y_top + y_bot) // 2
    half_max = min(yc - y_top, y_bot - yc) - 2  # keep 2 px off the face edges
    half = half_max if a.subset is None else a.subset // 2
    subset = 2 * half + 1
    if subset < 11:
        raise SystemExit(f"end face is only {y_bot - y_top + 1} px tall: too small for DIC (need >= 15 px)")
    if half > half_max:
        print(f"warning: subset {subset} px reaches outside the face band; static background will bias the result")
    if yc - half - pad < 0 or yc + half + pad >= h_img:
        raise SystemExit(f"need >= {pad} px of image above and below the subsets; record a taller ROI")
    room = min(yc - half - pad, h_img - 1 - (yc + half + pad))
    max_disp = min(a.max_disp, room)
    if max_disp < a.max_disp:
        print(f"note: only {room} px of image left above/below the subsets; --max-disp reduced to {max_disp}")

    x0, x1 = a.x if a.x else (0, w_img - 1)
    x0, x1 = max(x0, pad), min(x1, w_img - 1 - pad)
    step = a.step or subset
    face_xy = _row_centers(x0, x1, yc, half, step)
    if len(face_xy) == 0:
        raise SystemExit("no subset fits in the --x range")

    ref_xy = np.zeros((0, 2))
    if a.ref:
        rx, ry, rw, rh = a.ref
        rows = np.arange(ry + half, ry + rh - half, subset)
        ref_xy = np.vstack([_row_centers(rx, rx + rw - 1, int(r), half, step) for r in rows]) if rows.size else ref_xy
        if len(ref_xy) == 0:
            raise SystemExit(f"--ref region is smaller than one {subset} px subset")
    centers = np.vstack([face_xy, ref_xy])
    is_ref = np.r_[np.zeros(len(face_xy), bool), np.ones(len(ref_xy), bool)]

    bx0 = max(0, int(np.floor(centers[:, 0].min())) - half - pad)
    bx1 = min(w_img, int(np.ceil(centers[:, 0].max())) + half + pad + 1)
    by0 = max(0, int(np.floor(centers[:, 1].min())) - half - pad - max_disp)
    by1 = min(h_img, int(np.ceil(centers[:, 1].max())) + half + pad + max_disp + 1)
    roi = ROI(bx0, by0, bx1 - bx0, by1 - by0)
    local = centers - np.array([bx0, by0], dtype=np.float64)

    stop = n_total if a.stop is None else min(a.stop, n_total)
    frames = np.arange(a.start, stop, a.every)
    options = TemporalMatchOptions(
        icgn=ICGNOptions(subset_size=subset, shape_order=1),
        interp_order=INTERP_ORDER,
        max_znssd=a.max_znssd,
        retry_search_radius=8,
    )
    ref_img = seq.read(int(frames[0]), roi).astype(np.float64)
    tracker = TemporalTracker(ref_img, local, options, a.backend)
    # face rows (with max_disp spare rows each side) and columns inside the crop, for the coarse shift
    fy = slice(yc - half - pad - max_disp - by0, yc + half + pad + max_disp + 1 - by0)
    fx = slice(int(local[~is_ref, 0].min()) - half, int(local[~is_ref, 0].max()) + half + 1)
    ok_ref = tracker.refs.status == Status.OK
    print(
        f"{n_total} frames, using {frames.size}; subset {subset} px, {len(face_xy)} face + {len(ref_xy)} ref subsets "
        f"({int(ok_ref.sum())} usable); crop {roi.width}x{roi.height} at ({bx0},{by0})"
    )
    if not np.any(ok_ref[~is_ref]):
        raise SystemExit("no usable face subset (low texture?): check --face and the focus")

    n, m = frames.size, len(centers)
    u = np.full((n, m), np.nan)
    v = np.full((n, m), np.nan)
    zn = np.full((n, m), np.nan, dtype=np.float32)
    st = np.zeros((n, m), dtype=np.uint8)
    prev = np.zeros((m, tracker.n_params))
    t_start = time.time()
    for k, idx in enumerate(frames.tolist()):
        if k == 0:
            res = tracker.reference_result(idx)
        else:
            img = seq.read(idx, roi).astype(np.float64)
            if max_disp > 0:  # large motion: restart the face subsets from this frame's own coarse shift
                prev[~is_ref] = from_displacement(
                    np.tile([0.0, _coarse_shift(ref_img[fy, fx], img[fy, fx], max_disp)], (len(face_xy), 1)), 1
                )
            res = tracker.solve_frame(img, prev)
        good = res.status == Status.OK
        prev[good] = res.params[good]
        d = res.xy - local
        u[k], v[k], zn[k], st[k] = d[:, 0], d[:, 1], res.znssd, res.status
        if (k + 1) % 1000 == 0 or k + 1 == n:
            el = time.time() - t_start
            print(f"  {k + 1}/{n} frames, {el:.0f} s elapsed, ~{el / (k + 1) * (n - k - 1):.0f} s left", flush=True)

    ok = st == Status.OK
    print(f"valid: {ok[:, ~is_ref].mean() * 100:.1f}% of face subset-frames")
    oob = np.mean(st[:, ~is_ref] == Status.OUT_OF_BOUNDS) * 100
    if oob > 1:
        print(f"warning: {oob:.0f}% left the search area; raise --max-disp (now {max_disp} px)")
    if np.any(ok[:, ~is_ref]):
        vf = v[:, ~is_ref]
        print(f"vertical motion relative to the first frame: {np.nanmin(vf):.1f} .. {np.nanmax(vf):.1f} px")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=frames,
        t=(frames - frames[0]) / a.fps * 1.0,
        fps=float(a.fps) / a.every,
        u=u,
        v=v,
        znssd=zn,
        status=st,
        centers=centers,
        is_ref=is_ref,
        subset=subset,
        face=np.array([y_top, y_bot]),
        source=str(a.src),
    )
    print(f"wrote {out}")


# ----------------------------------------------------------------------------- shared analysis


def load_track(path: Path, mm_per_px: float | None) -> dict:
    d = dict(np.load(path, allow_pickle=False))
    ok = d["status"] == Status.OK
    v = np.where(ok, d["v"], np.nan)
    is_ref = d["is_ref"].astype(bool)
    face = ~is_ref
    w = -v[:, face]
    if np.any(is_ref):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmean(v[:, is_ref], axis=1)
        w = w + ref[:, None]  # w = -(v_face - v_ref)
    keep = np.mean(np.isfinite(w), axis=0) >= MIN_VALID_FRACTION
    if not np.any(keep):
        raise SystemExit(f"{path}: no face subset is valid in >= {MIN_VALID_FRACTION:.0%} of frames")
    scale, unit = (mm_per_px * 1000.0, "um") if mm_per_px else (1.0, "px")
    w = w[:, keep] * scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(w, axis=1)
    good = np.isfinite(mean)
    t = d["t"].astype(np.float64)
    if not np.all(good):
        mean = np.interp(t, t[good], mean[good])
    return {
        "t": t,
        "fs": float(d["fps"]),
        "w": w,
        "mean": mean - mean.mean(),
        "x": d["centers"][face][keep, 0],
        "unit": unit,
        "n_dropped": int((~keep).sum()),
        "valid_fraction": float(np.mean(np.isfinite(w))),
    }


def amplitude_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed, zero-padded spectrum scaled to sinusoid peak amplitude."""
    win = np.hanning(x.size)
    nfft = 1 << int(math.ceil(math.log2(8 * x.size)))
    spec = np.abs(np.fft.rfft((x - x.mean()) * win, nfft)) * 2.0 / win.sum()
    return np.fft.rfftfreq(nfft, 1.0 / fs), spec


def top_peaks(f: np.ndarray, s: np.ndarray, fmin: float, fmax: float, duration: float, n: int = 5) -> list[dict]:
    band = (f >= fmin) & (f <= fmax)
    idx_band = np.nonzero(band)[0]
    if idx_band.size < 3:
        return []
    df = f[1] - f[0]
    pk, _ = signal.find_peaks(s[band], distance=max(1, int(round(4.0 / duration / df))))
    pk = idx_band[pk]
    pk = pk[np.argsort(s[pk])[::-1]][:n]
    floor = float(np.median(s[band]))
    return [{"freq_hz": float(f[i]), "amplitude": float(s[i]), "snr": float(s[i] / floor)} for i in pk]


def edge_pattern(amp: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, str]:
    """Signed amplitude along the edge, projected on the dominant phase; and a verdict."""
    c = amp * np.exp(1j * phase)
    ok = np.isfinite(c)
    ref = np.sum(c[ok])
    if abs(ref) < 1e-12:
        k = int(np.nanargmax(amp))
        ref = c[k]
    signed = np.real(c * np.conj(ref) / abs(ref))
    peak = np.nanmax(np.abs(signed))
    if np.nanmin(signed) < -0.2 * peak and np.nanmax(signed) > 0.2 * peak:
        verdict = "phase flips along the edge (torsion-like mode)"
    else:
        verdict = "whole edge in phase (bending mode)"
    return signed, verdict


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _out(path: Path, cmd: str, suffix: str) -> Path:
    return path.with_name(f"{path.stem}.{cmd}{suffix}")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- analyze


def cmd_analyze(a: argparse.Namespace) -> None:
    path = Path(a.track)
    d = load_track(path, a.mm_per_px)
    t, fs, w, m, unit = d["t"], d["fs"], d["w"], d["mean"], d["unit"]
    duration = t[-1] - t[0] + 1.0 / fs
    fmax = a.fmax or 0.98 * fs / 2
    f, s = amplitude_spectrum(m, fs)
    peaks = top_peaks(f, s, a.fmin, fmax, duration)
    print(f"{path.name}: {t.size} frames, fs {fs:.1f} Hz, {duration:.3f} s, {w.shape[1]} subsets, unit {unit}")
    print(f"  per-frame RMS of edge-mean signal: {np.std(m):.4g} {unit}")
    for p in peaks:
        print(f"  spectrum peak {p['freq_hz']:9.2f} Hz  amplitude {p['amplitude']:.4g} {unit}  SNR {p['snr']:.0f}")

    result: dict = {
        "file": str(path),
        "fs_hz": fs,
        "duration_s": duration,
        "n_subsets": int(w.shape[1]),
        "n_subsets_dropped": d["n_dropped"],
        "valid_fraction": d["valid_fraction"],
        "unit": unit,
        "rms_mean_signal": float(np.std(m)),
        "peaks": peaks,
    }

    f0 = a.drive if a.drive else (peaks[0]["freq_hz"] if peaks else None)
    fit = None
    if f0:
        f_fit = refine_frequency(m[:, None], t, f0, halfwidth_hz=1.5 / duration)
        nh = 3 if 3 * f_fit < fs / 2 else 1
        fit = fit_harmonic(w, t, f_fit, n_harmonics=nh)
        fit_mean = fit_harmonic(m, t, f_fit, n_harmonics=nh)
        a1 = fit.amplitudes[0]
        signed, verdict = edge_pattern(a1, fit.phases[0])
        sigma = float(np.nanmedian(fit.residual_rms))
        n_used = float(np.nanmedian(fit.n_samples))
        result.update(
            {
                "fit_frequency_hz": f_fit,
                "drive_hz": a.drive,
                "camera_clock_ppm": (a.drive / f_fit - 1.0) * 1e6 if a.drive else None,
                "amplitude_edge_mean": float(fit_mean.amplitudes[0]),
                "amplitude_subset_max": float(np.nanmax(a1)),
                "amplitude_subset_min": float(np.nanmin(a1)),
                "harmonic_ratios": [float(fit_mean.amplitudes[h] / fit_mean.amplitudes[0]) for h in range(1, nh)],
                "residual_rms_per_subset": sigma,
                "amplitude_std_per_subset": sigma * math.sqrt(2.0 / n_used),
                "edge_pattern": verdict,
                "edge_x_px": d["x"].tolist(),
                "edge_signed_amplitude": signed.tolist(),
                "edge_phase_deg": np.degrees(fit.phases[0]).tolist(),
            }
        )
        print(f"  harmonic fit at {f_fit:.3f} Hz" + (f" (drive {a.drive} Hz, camera clock {result['camera_clock_ppm']:+.0f} ppm)" if a.drive else ""))
        print(f"  edge-mean amplitude {result['amplitude_edge_mean']:.4g} {unit}; subsets {np.nanmin(a1):.4g}..{np.nanmax(a1):.4g}")
        print(f"  per-subset noise {sigma:.3g} {unit}/frame -> amplitude std {result['amplitude_std_per_subset']:.2g} {unit}")
        if nh > 1:
            print("  harmonics/fundamental: " + ", ".join(f"{r * 100:.2f}%" for r in result["harmonic_ratios"]))
        print(f"  {verdict}")

    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(t, m, lw=0.4)
    ax[0, 0].set(xlabel="time (s)", ylabel=f"edge-mean displacement ({unit})", title=path.name)
    n_zoom = min(t.size, int(fs * (10.0 / f0 if f0 else 0.02)))
    ax[0, 1].plot(t[:n_zoom] * 1e3, m[:n_zoom], ".-", ms=3, lw=0.6)
    ax[0, 1].set(xlabel="time (ms)", ylabel=unit, title="first frames")
    sel = (f >= a.fmin) & (f <= fmax)
    ax[1, 0].semilogy(f[sel], s[sel] + 1e-12, lw=0.6)
    for p in peaks[:3]:
        ax[1, 0].annotate(f"{p['freq_hz']:.2f} Hz", (p["freq_hz"], p["amplitude"]), fontsize=8)
    ax[1, 0].set(xlabel="frequency (Hz)", ylabel=f"amplitude ({unit})", title="spectrum (Hann)")
    if fit is not None:
        ax[1, 1].plot(d["x"], result["edge_signed_amplitude"], "o-", ms=3)
        ax[1, 1].axhline(0, color="k", lw=0.5)
        ax[1, 1].set(xlabel="x along edge (px)", ylabel=f"signed amplitude ({unit})", title=result["edge_pattern"])
        ax2 = ax[1, 1].twinx()
        ax2.plot(d["x"], result["edge_phase_deg"], "x", color="tab:red", ms=4)
        ax2.set_ylabel("phase (deg)", color="tab:red")
    else:
        ax[1, 1].axis("off")
    fig.tight_layout()
    png = _out(path, "analyze", ".png")
    fig.savefig(png, dpi=110)
    print(f"wrote {png}")
    _write_json(_out(path, "analyze", ".json"), result)


# ----------------------------------------------------------------------------- ringdown


def _damped(p: np.ndarray, tau: np.ndarray) -> np.ndarray:
    a, b, f, sig, c = p
    ph = 2.0 * np.pi * f * tau
    return np.exp(-sig * tau) * (a * np.cos(ph) + b * np.sin(ph)) + c


def _damped_linear(y: np.ndarray, tau: np.ndarray, f: float, sig: float) -> np.ndarray:
    e = np.exp(-sig * tau)
    ph = 2.0 * np.pi * f * tau
    basis = np.column_stack([e * np.cos(ph), e * np.sin(ph), np.ones_like(tau)])
    return np.linalg.lstsq(basis, y, rcond=None)[0]


def cmd_ringdown(a: argparse.Namespace) -> None:
    path = Path(a.track)
    d = load_track(path, a.mm_per_px)
    t, fs, w, m, unit = d["t"], d["fs"], d["w"], d["mean"], d["unit"]
    duration = t[-1] - t[0] + 1.0 / fs
    f, s = amplitude_spectrum(m, fs)
    fmax = a.fmax or 0.98 * fs / 2
    if a.drive:
        f0 = a.drive
    else:
        peaks = top_peaks(f, s, a.fmin, fmax, duration, n=1)
        if not peaks:
            raise SystemExit("no spectral peak found")
        f0 = peaks[0]["freq_hz"]
    if f0 > 0.45 * fs:
        raise SystemExit(f"{f0:.1f} Hz is too close to Nyquist ({fs / 2:.0f} Hz): record at a higher frame rate")
    bw = max(0.1 * f0, 30.0)
    sos = signal.butter(4, [f0 - bw, min(f0 + bw, 0.48 * fs)], btype="band", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, m)
    cyc = max(1, int(round(fs / f0)))
    env = np.convolve(np.abs(signal.hilbert(bp)), np.ones(3 * cyc) / (3 * cyc), mode="same")
    edge = 5 * cyc  # filter and smoothing transients at both ends

    if a.t_off is not None:
        i_off = int(np.searchsorted(t, a.t_off))
        e0 = float(np.median(env[edge : max(edge + 1, i_off - 3 * cyc)]))
    else:
        e0 = float(np.median(env[edge : max(edge + 1, t.size // 10)]))
        high = np.nonzero(env[: t.size - edge] >= 0.85 * e0)[0]
        if high.size == 0:
            raise SystemExit("could not find the drive-off time; give --t-off")
        i_off = int(high[-1])
    after = np.nonzero(env[i_off:] <= a.start_frac * e0)[0]
    if after.size == 0:
        raise SystemExit("no decay found after the drive-off time; give --t-off or record longer")
    i0 = i_off + int(after[0])
    noise = float(np.median(env[-t.size // 10 :])) if t.size > 20 * cyc else 0.0
    if noise < 0.2 * e0:
        below = np.nonzero(env[i0:] <= max(4.0 * noise, 0.01 * e0))[0]
        i1 = i0 + int(below[0]) if below.size else t.size - edge
    else:
        i1 = t.size - edge
        print("warning: the vibration has not decayed to the noise floor by the end of the record")
    i1 = min(i1, t.size - edge)
    if i1 - i0 < 10 * cyc:
        raise SystemExit(f"decay window only {(i1 - i0) / cyc:.0f} cycles: record longer or lower --start-frac")

    tau = t[i0:i1] - t[i0]
    y = m[i0:i1]
    sig0 = -np.polyfit(tau, np.log(env[i0:i1]), 1)[0]
    sig0 = max(sig0, 1e-3)
    flat = y * np.exp(sig0 * tau)
    f_init = refine_frequency((flat - flat.mean())[:, None], t[i0:i1], f0, halfwidth_hz=max(1.5 / tau[-1], 0.02 * f0))
    a0, b0, c0 = _damped_linear(y, tau, f_init, sig0)
    p0 = np.array([a0, b0, f_init, sig0, c0])
    fit = optimize.least_squares(lambda p: _damped(p, tau) - y, p0, x_scale="jac", method="lm")
    p = fit.x
    dof = max(1, y.size - p.size)
    s2 = float(np.sum(fit.fun**2) / dof)
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * s2
        perr = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        perr = np.full(p.size, np.nan)
    fd, sig = float(p[2]), float(p[3])
    fn = math.sqrt(fd**2 + (sig / (2 * math.pi)) ** 2)
    q = math.pi * fn / sig
    q_err = q * math.hypot(perr[2] / fd, perr[3] / sig)
    q_env = math.pi * f_init / sig0
    # drive-off time from the fitted decay: where it extrapolates back to the steady amplitude
    t_off_fit = float(t[i0] - math.log(e0 / max(math.hypot(p[0], p[1]), 1e-30)) / sig)

    result = {
        "file": str(path),
        "unit": unit,
        "fs_hz": fs,
        "t_off_s": t_off_fit,
        "fit_window_s": [float(t[i0]), float(t[i1 - 1])],
        "fit_cycles": float((i1 - i0) / fs * fd),
        "steady_amplitude": e0,
        "f_damped_hz": fd,
        "f_damped_std_hz": float(perr[2]),
        "decay_rate_1_per_s": sig,
        "decay_rate_std": float(perr[3]),
        "f_natural_hz": fn,
        "Q": q,
        "Q_std": q_err,
        "Q_from_envelope_slope": q_env,
        "fit_residual_rms": math.sqrt(s2),
    }

    # camera clock check from the driven part before switch-off
    i_drive_end = int(np.searchsorted(t, t_off_fit)) - 5 * cyc
    if a.drive and i_drive_end - edge > 20 * cyc:
        seg = slice(edge, i_drive_end)
        f_meas = refine_frequency(m[seg][:, None], t[seg], a.drive)
        ratio = a.drive / f_meas
        result.update(
            {
                "drive_hz": a.drive,
                "drive_measured_hz": f_meas,
                "camera_clock_ppm": (ratio - 1.0) * 1e6,
                "f_natural_clock_corrected_hz": fn * ratio,
            }
        )

    # mode shape along the edge during the decay (fixed f, sigma; linear per subset)
    signed = np.full(w.shape[1], np.nan)
    amps = np.full(w.shape[1], np.nan)
    phs = np.full(w.shape[1], np.nan)
    for j in range(w.shape[1]):
        yj = w[i0:i1, j]
        okj = np.isfinite(yj)
        if okj.sum() < 10 * cyc:
            continue
        cj = _damped_linear(yj[okj] - np.nanmean(yj), tau[okj], fd, sig)
        amps[j] = math.hypot(cj[0], cj[1])
        phs[j] = math.atan2(-cj[1], cj[0])
    if np.any(np.isfinite(amps)):
        signed, verdict = edge_pattern(amps, phs)
        result["edge_pattern"] = verdict
        result["edge_x_px"] = d["x"].tolist()
        result["edge_signed_amplitude_at_window_start"] = signed.tolist()

    print(f"{path.name}: drive off at {t_off_fit:.4f} s; fit {result['fit_cycles']:.0f} cycles from {t[i0]:.4f} s")
    print(f"  f_d = {fd:.4f} +- {perr[2]:.4f} Hz, sigma = {sig:.3f} +- {perr[3]:.3f} 1/s")
    print(f"  f_n = {fn:.4f} Hz, Q = {q:.1f} +- {q_err:.1f} (envelope slope: {q_env:.1f})")
    if "camera_clock_ppm" in result:
        print(
            f"  drive {a.drive} Hz measured as {result['drive_measured_hz']:.4f} Hz "
            f"(clock {result['camera_clock_ppm']:+.0f} ppm) -> f_n corrected {result['f_natural_clock_corrected_hz']:.4f} Hz"
        )
    if "edge_pattern" in result:
        print(f"  {result['edge_pattern']}")

    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(t, m, lw=0.3, color="0.6")
    ax[0, 0].plot(t, env, color="tab:blue", lw=1)
    ax[0, 0].axvline(t_off_fit, color="tab:red", lw=0.8, label="drive off")
    ax[0, 0].axvspan(t[i0], t[i1 - 1], color="tab:green", alpha=0.15, label="fit window")
    ax[0, 0].set(xlabel="time (s)", ylabel=f"edge-mean displacement ({unit})", title=path.name)
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].semilogy(tau, env[i0:i1], lw=0.8, label="envelope")
    ax[0, 1].semilogy(tau, math.hypot(p[0], p[1]) * np.exp(-sig * tau), "--", label=f"fit: Q = {q:.0f}")
    ax[0, 1].set(xlabel="time from window start (s)", ylabel=unit, title=f"f_n = {fn:.3f} Hz")
    ax[0, 1].legend(fontsize=8)
    nz = min(y.size, int(10 * fs / fd))
    ax[1, 0].plot(tau[:nz] * 1e3, y[:nz], ".", ms=3, label="data")
    tt = np.linspace(0, tau[nz - 1], 20 * nz)
    ax[1, 0].plot(tt * 1e3, _damped(p, tt), lw=0.8, label="model")
    ax[1, 0].set(xlabel="time from window start (ms)", ylabel=unit, title="first 10 cycles of the fit")
    ax[1, 0].legend(fontsize=8)
    if np.any(np.isfinite(signed)):
        ax[1, 1].plot(d["x"], signed, "o-", ms=3)
        ax[1, 1].axhline(0, color="k", lw=0.5)
        ax[1, 1].set(xlabel="x along edge (px)", ylabel=f"signed amplitude ({unit})", title=result.get("edge_pattern", ""))
    else:
        ax[1, 1].axis("off")
    fig.tight_layout()
    png = _out(path, "ringdown", ".png")
    fig.savefig(png, dpi=110)
    print(f"wrote {png}")
    _write_json(_out(path, "ringdown", ".json"), result)


# ----------------------------------------------------------------------------- sweep


def _sdof(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    a0, fn, q = p
    r = f / fn
    return a0 / np.sqrt((1.0 - r**2) ** 2 + (r / q) ** 2)


def cmd_sweep(a: argparse.Namespace) -> None:
    paths = [Path(p) for p in a.tracks]
    if a.freqs:
        if len(a.freqs) != len(paths):
            raise SystemExit("--freqs needs one frequency per file")
        freqs = list(a.freqs)
    else:
        freqs = []
        for p in paths:
            mt = re.search(r"f(\d+(?:\.\d+)?)", p.stem)
            if not mt:
                raise SystemExit(f"{p.name}: no f<freq> in the name; give --freqs")
            freqs.append(float(mt.group(1)))
    rows = []
    unit = "px"
    for p, fd in sorted(zip(paths, freqs), key=lambda z: z[1]):
        d = load_track(p, a.mm_per_px)
        unit = d["unit"]
        fit = fit_harmonic(d["mean"], d["t"], fd, n_harmonics=1)
        n_used = int(fit.n_samples)
        amp_std = float(fit.residual_rms) * math.sqrt(2.0 / n_used)
        rows.append((fd, float(fit.amplitudes[0]), amp_std, p.name))
        print(f"  {fd:10.3f} Hz  amplitude {rows[-1][1]:.4g} +- {amp_std:.2g} {unit}  ({p.name})")
    fr = np.array([r[0] for r in rows])
    am = np.array([r[1] for r in rows])
    result: dict = {
        "unit": unit,
        "points": [{"freq_hz": r[0], "amplitude": r[1], "amplitude_std": r[2], "file": r[3]} for r in rows],
    }
    p = None
    if fr.size >= 4:
        k = int(np.argmax(am))
        half = fr[am >= am[k] / math.sqrt(2)]
        q0 = fr[k] / (half.max() - half.min()) if half.size >= 2 and half.max() > half.min() else 300.0
        p0 = np.array([am[k] / q0, fr[k], q0])
        fit = optimize.least_squares(
            lambda pp: _sdof(pp, fr) - am, p0, x_scale="jac", bounds=([0, fr.min() * 0.9, 1], [np.inf, fr.max() * 1.1, 1e6])
        )
        p = fit.x
        dof = max(1, fr.size - 3)
        try:
            perr = np.sqrt(np.diag(np.linalg.inv(fit.jac.T @ fit.jac) * np.sum(fit.fun**2) / dof))
        except np.linalg.LinAlgError:
            perr = np.full(3, np.nan)
        result.update(
            {
                "f_natural_hz": float(p[1]),
                "f_natural_std_hz": float(perr[1]),
                "Q": float(p[2]),
                "Q_std": float(perr[2]),
                "peak_amplitude": float(p[0] * p[2]),
            }
        )
        print(f"  SDOF fit: f_n = {p[1]:.4f} +- {perr[1]:.4f} Hz, Q = {p[2]:.0f} +- {perr[2]:.0f}, peak {p[0] * p[2]:.4g} {unit}")
    else:
        print("  need >= 4 frequencies for the resonance fit")

    base = paths[0].with_name("sweep")
    if a.out:
        base = Path(a.out)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(fr, am, yerr=[r[2] for r in rows], fmt="o", ms=4, label="measured")
    if p is not None:
        ff = np.linspace(fr.min(), fr.max(), 800)
        ax.plot(ff, _sdof(p, ff), label=f"SDOF fit: f_n = {p[1]:.3f} Hz, Q = {p[2]:.0f}")
    ax.set(xlabel="drive frequency (Hz)", ylabel=f"edge-mean amplitude ({unit})", title="stepped-sine resonance curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(base.with_suffix(".png"), dpi=110)
    print(f"wrote {base.with_suffix('.png')}")
    _write_json(base.with_suffix(".json"), result)


# ----------------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("track", help="track one row of subsets along the end face")
    tr.add_argument("src", help="folder of single-frame images (TIFF, PNG or BMP)")
    tr.add_argument("--fps", type=float, required=True, help="camera frame rate")
    tr.add_argument("--face", type=int, nargs=2, required=True, metavar=("Y_TOP", "Y_BOT"), help="face band rows (inclusive)")
    tr.add_argument("--x", type=int, nargs=2, metavar=("X0", "X1"), help="usable column range (default: whole row)")
    tr.add_argument("--subset", type=int, help="odd subset size (default: largest that fits in the face)")
    tr.add_argument("--step", type=int, help="subset spacing in px (default: subset size)")
    tr.add_argument("--ref", type=int, nargs=4, metavar=("X0", "Y0", "W", "H"), help="static reference region to subtract")
    tr.add_argument("--pattern", default="*.tif", help="file glob, e.g. '*.png'")
    tr.add_argument("--start", type=int, default=0, help="first frame (also the DIC reference)")
    tr.add_argument("--stop", type=int, help="stop before this frame")
    tr.add_argument("--every", type=int, default=1, help="use every n-th frame")
    tr.add_argument(
        "--max-disp", type=int, default=50, help="largest vertical motion from the first frame, px (default 50)"
    )
    tr.add_argument("--max-znssd", type=float, default=0.4)
    tr.add_argument("--backend", default="auto")
    tr.add_argument("--out", required=True, help="output .npz")
    tr.set_defaults(func=cmd_track)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mm-per-px", type=float, help="scale; results in um when given, else px")
        p.add_argument("--fmin", type=float, default=50.0, help="lower edge of the peak search (Hz)")
        p.add_argument("--fmax", type=float, help="upper edge of the peak search (Hz, default ~Nyquist)")

    an = sub.add_parser("analyze", help="spectrum, harmonic amplitude and edge phase")
    an.add_argument("track")
    an.add_argument("--drive", type=float, help="drive frequency (Hz); default: strongest peak")
    common(an)
    an.set_defaults(func=cmd_analyze)

    rd = sub.add_parser("ringdown", help="free-decay fit: natural frequency and Q")
    rd.add_argument("track")
    rd.add_argument("--drive", type=float, help="drive frequency before switch-off (clock check)")
    rd.add_argument("--t-off", type=float, help="drive-off time in s (default: automatic)")
    rd.add_argument("--start-frac", type=float, default=0.7, help="fit starts when the envelope falls below this fraction")
    common(rd)
    rd.set_defaults(func=cmd_ringdown)

    sw = sub.add_parser("sweep", help="stepped-sine resonance curve over several recordings")
    sw.add_argument("tracks", nargs="+")
    sw.add_argument("--freqs", type=float, nargs="+", help="drive frequencies (default: f<freq> in file names)")
    sw.add_argument("--mm-per-px", type=float)
    sw.add_argument("--out", help="output base name (default: sweep next to the first file)")
    sw.set_defaults(func=cmd_sweep)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
