"""Training-free rPPG methods: GREEN, CHROM, POS.

Every method takes ``rgb`` of shape ``(N, 3)`` sampled on a uniform grid at ``fs`` Hz and
returns a 1-D pulse signal of length N. Band-pass filtering for HR estimation happens later
in ``rppg.hr``; CHROM band-passes internally because its alpha-tuning requires it.

References
- GREEN: Verkruysse, Svaasand & Nelson, Opt. Express 16(26), 2008.
- CHROM: de Haan & Jeanne, IEEE TBME 60(10), 2013.
- POS:   Wang, den Brinker, Stuijk & de Haan, IEEE TBME 64(7), 2017.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

import config


def _check(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"rgb must be (N, 3), got {rgb.shape}")
    if not np.isfinite(rgb).all():
        raise ValueError("rgb contains NaN/inf; resample/interpolate first (rppg.hr)")
    return rgb


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Detrended, mean-normalised green channel."""
    g = _check(rgb)[:, 1]
    return detrend(g / g.mean() - 1.0)


def chrom(
    rgb: np.ndarray,
    fs: float,
    win_s: float = config.METHOD_WINDOW_S,
    band: tuple[float, float] = config.HR_BAND_HZ,
) -> np.ndarray:
    """CHROM with per-window normalisation and Hann overlap-add (50 % overlap)."""
    rgb = _check(rgb)
    n = len(rgb)
    wl = int(round(win_s * fs))
    wl += wl % 2  # even length -> exact 50 % hop
    if n < wl:
        raise ValueError(f"signal shorter than one CHROM window ({n} < {wl})")
    hop = wl // 2
    sos = butter(config.BANDPASS_ORDER, band, btype="bandpass", fs=fs, output="sos")
    win = np.hanning(wl)
    out = np.zeros(n)
    starts = list(range(0, n - wl + 1, hop))
    if starts[-1] != n - wl:
        starts.append(n - wl)
    for s in starts:
        c = rgb[s : s + wl]
        cn = c / c.mean(axis=0)
        x = 3 * cn[:, 0] - 2 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        xf = sosfiltfilt(sos, x, padlen=min(3 * 7, wl - 1))
        yf = sosfiltfilt(sos, y, padlen=min(3 * 7, wl - 1))
        alpha = xf.std() / (yf.std() + 1e-12)
        sig = xf - alpha * yf
        out[s : s + wl] += win * (sig - sig.mean())
    return out


def pos(rgb: np.ndarray, fs: float, win_s: float = config.METHOD_WINDOW_S) -> np.ndarray:
    """Plane-Orthogonal-to-Skin: sliding ``win_s`` window, overlap-add (Wang 2017, Alg. 1)."""
    rgb = _check(rgb)
    n, wl = len(rgb), int(round(win_s * fs))
    if n < wl:
        raise ValueError(f"signal shorter than one POS window ({n} < {wl})")
    p = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    h_out = np.zeros(n)
    for m in range(wl, n + 1):
        c = rgb[m - wl : m].T  # (3, wl)
        cn = c / c.mean(axis=1, keepdims=True)
        s = p @ cn
        h = s[0] + (s[0].std() / (s[1].std() + 1e-12)) * s[1]
        h_out[m - wl : m] += h - h.mean()
    return h_out


METHOD_FUNCS = {"GREEN": green, "CHROM": chrom, "POS": pos}


def apply_method(name: str, rgb: np.ndarray, fs: float) -> np.ndarray:
    try:
        return METHOD_FUNCS[name.upper()](rgb, fs)
    except KeyError as e:
        raise ValueError(f"unknown method {name!r}; choose from {list(METHOD_FUNCS)}") from e
