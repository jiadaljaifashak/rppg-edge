"""Head-motion handling: motion-reference regression and per-window motion flags.

Small head movements change how light falls on the skin and shift the ROI polygons over
slightly different pixels. The resulting colour changes are largely explained by the head
trajectory itself, so we regress them out:

* Motion references (from ``rgb_traces.npz["head"]``, saved by ``rppg.extract``): head centre
  x and y in units of face size (inter-ocular distance), log face size (distance to camera),
  and the first derivatives of all three.
* In overlapping 4 s windows (Hann overlap-add), the band-passed log-RGB of each channel is
  least-squares regressed on the band-passed references, and the fitted part is divided out
  of the RGB trace. Only motion-explained variance is removed; the DC level and the colour
  ratios that CHROM/POS rely on are kept.

Caveat: motion *at the heart-rate frequency* cannot be separated from the pulse within a
4 s window (the reference and its derivative span every phase of that frequency), so the
pulse is attenuated with it. That includes ballistocardiographic head bob (sub-pixel in
practice) and e.g. rhythmic nodding while talking at a matching rate.

Windows with large motion are not dropped silently: ``window_motion`` reports the 95th
percentile head speed per HR window, and evaluation flags windows above
``config.MOTION_MAX_SPEED``.
"""

from __future__ import annotations

import numpy as np

import config
from rppg.hr import bandpass, interp_nans


def motion_references(head: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N, 3) head [x, y, scale] px -> (N, 3) [x/s, y/s, log s] with NaNs interpolated."""
    h = interp_nans(head, t)
    s = np.median(h[:, 2])
    return np.column_stack([h[:, 0] / s, h[:, 1] / s, np.log(h[:, 2])])


def head_speed(head: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Per-frame head speed in face-sizes per second (translation + scale change)."""
    m = motion_references(head, t)
    dt = np.gradient(t)
    v = np.gradient(m, axis=0) / dt[:, None]
    return np.sqrt((v**2).sum(axis=1))


def regress_motion(
    x: np.ndarray,
    refs: np.ndarray,
    fs: float,
    win_s: float = config.MOTION_WIN_S,
    band: tuple[float, float] = config.HR_BAND_HZ,
) -> np.ndarray:
    """Remove motion-explained colour variation from uniformly sampled RGB ``x`` (N, 3).

    ``refs``: (N, 3) motion references on the same uniform grid (``motion_references``).
    Returns RGB (N, 3) with the fitted motion component divided out.
    """
    n = len(x)
    lx_bp = bandpass(np.log(x), fs, band)
    r_bp = bandpass(refs, fs, band)
    reg = np.column_stack([r_bp, np.gradient(r_bp, axis=0) / (1.0 / fs)])
    sd = reg.std(axis=0)
    keep = sd > 1e-9  # a reference that does not move carries no information
    if not keep.any():
        return x.copy()
    reg = reg[:, keep] / sd[keep]
    wl = int(round(win_s * fs))
    wl += wl % 2
    if n < wl:
        return x.copy()
    hop = wl // 2
    win = np.hanning(wl)
    fitted = np.zeros_like(lx_bp)
    norm = np.zeros(n)
    starts = list(range(0, n - wl + 1, hop))
    if starts[-1] != n - wl:
        starts.append(n - wl)
    for s in starts:
        sl = slice(s, s + wl)
        a = np.column_stack([reg[sl], np.ones(wl)])
        coef, *_ = np.linalg.lstsq(a, lx_bp[sl], rcond=None)
        fit = a[:, :-1] @ coef[:-1]
        fitted[sl] += win[:, None] * fit
        norm[sl] += win
    fitted /= np.maximum(norm, 1e-12)[:, None]
    return x * np.exp(-fitted)


def window_motion(
    t_frames: np.ndarray,
    speed: np.ndarray,
    starts: np.ndarray,
    win: float = config.WINDOW_S,
) -> np.ndarray:
    """95th-percentile head speed (face-sizes/s) inside each HR window."""
    out = np.full(len(starts), np.nan)
    for k, s in enumerate(starts):
        m = (t_frames >= s) & (t_frames < s + win)
        if m.any():
            out[k] = np.nanpercentile(speed[m], 95)
    return out
