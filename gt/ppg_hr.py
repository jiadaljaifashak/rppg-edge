"""Ground-truth HR from the aligned fingertip PPG (spec section 6.8).

    python -m gt.ppg_hr <session>      # data/derived/<id>/gt_ppg.npz -> gt_hr_windows.csv

The IR signal is resampled to a uniform 100 Hz grid, band-passed 0.5-5 Hz and inverted
(more blood under the finger absorbs more IR, so systole is a dip in the raw signal).
Beats are the peaks found by ``scipy.signal.find_peaks`` within each window (minimum
spacing 0.33 s, prominence relative to the window's signal range), refined to fractions of
a sample with a parabola through each peak. HR = 60 / median inter-beat interval, on the
same window grid as the rPPG estimates.

Quality: a window is rejected if it has fewer than 5 beats, an IBI coefficient of
variation above 0.25 (finger movement, poor contact), no finger on the sensor, or a gap
in the sensor stream. Rejected windows are kept in the output with ``valid = False`` and a
``reason``, and the count is reported: they are never dropped silently.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

import config

log = logging.getLogger(__name__)

MAX_INTERP_GAP_S = 0.5  # gaps up to this are bridged for filtering; windows with them fail
PROMINENCE_FRAC = 0.3  # beat prominence, as a fraction of the window's signal range


@dataclass
class UniformPPG:
    t: np.ndarray  # uniform grid, video seconds
    pulse: np.ndarray  # band-passed, inverted IR (systolic peaks are maxima)
    ir: np.ndarray  # raw IR interpolated onto the grid (for the finger check)
    gap: np.ndarray  # True where the sensor stream had a gap


def uniform_ppg(t: np.ndarray, ir: np.ndarray, fs: float = config.FS_PPG) -> UniformPPG:
    """Resample the aligned IR onto a uniform grid, filter it, and mark gaps."""
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    ir_u = np.interp(grid, t, ir)
    # mark grid points that fall inside a gap in the original samples
    gap = np.zeros(len(grid), dtype=bool)
    for k in np.flatnonzero(np.diff(t) > config.SENSOR_MAX_GAP_S):
        gap[(grid > t[k]) & (grid < t[k + 1])] = True
    sos = butter(config.BANDPASS_ORDER, list(config.PPG_BAND_HZ), btype="band", fs=fs, output="sos")
    pulse = -sosfiltfilt(sos, ir_u - ir_u.mean())
    return UniformPPG(grid, pulse, ir_u, gap)


def refine_peaks(x: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Peak positions in fractional samples, from a parabola through each peak and neighbours.

    Whole-sample peaks quantise the IBI to 10 ms at 100 Hz, which is a 2.4 bpm step at
    120 bpm; the median of a 10 s window then sticks to one step for many windows.
    """
    p = peaks.astype(np.float64)
    ok = (peaks > 0) & (peaks < len(x) - 1)
    k = peaks[ok]
    y0, y1, y2 = x[k - 1], x[k], x[k + 1]
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den < 0, 0.5 * (y0 - y2) / den, 0.0)
    p[ok] += np.clip(off, -0.5, 0.5)
    return p


@dataclass
class GTWindow:
    hr_bpm: float
    n_beats: int
    ibi_cv: float
    valid: bool
    reason: str


def window_hr(
    pulse: np.ndarray, ir: np.ndarray, gap: np.ndarray, fs: float = config.FS_PPG
) -> GTWindow:
    """HR and quality for one window of the uniform PPG."""
    if gap.any():
        return GTWindow(np.nan, 0, np.nan, False, "sensor gap")
    if np.median(ir) < config.FINGER_IR_MIN:
        return GTWindow(np.nan, 0, np.nan, False, "no finger")
    rng = float(pulse.max() - pulse.min())
    peaks, _ = find_peaks(
        pulse,
        distance=max(1, int(config.PPG_MIN_PEAK_DIST_S * fs)),
        prominence=PROMINENCE_FRAC * rng,
    )
    n = len(peaks)
    if n < 2:
        return GTWindow(np.nan, n, np.nan, False, f"too few beats ({n})")
    ibi = np.diff(refine_peaks(pulse, peaks)) / fs
    cv = float(ibi.std() / ibi.mean())
    hr = 60.0 / float(np.median(ibi))
    if n < config.PPG_MIN_BEATS:
        return GTWindow(hr, n, cv, False, f"too few beats ({n})")
    if cv > config.PPG_MAX_IBI_CV:
        return GTWindow(hr, n, cv, False, f"irregular beats (IBI CV {cv:.2f})")
    return GTWindow(hr, n, cv, True, "")


def windowed_gt_hr(
    up: UniformPPG,
    starts: np.ndarray,
    window_s: float = config.WINDOW_S,
    fs: float = config.FS_PPG,
) -> pd.DataFrame:
    """GT HR for each window [start, start + window_s) on the given grid."""
    rows = []
    for s in starts:
        sel = (up.t >= s) & (up.t < s + window_s)
        if sel.sum() < 0.9 * window_s * fs:
            w = GTWindow(np.nan, 0, np.nan, False, "outside sensor recording")
        else:
            w = window_hr(up.pulse[sel], up.ir[sel], up.gap[sel], fs)
        rows.append(
            {
                "t_start": s,
                "t_end": s + window_s,
                "hr_gt_bpm": w.hr_bpm,
                "n_beats": w.n_beats,
                "ibi_cv": w.ibi_cv,
                "valid": w.valid,
                "reason": w.reason,
            }
        )
    return pd.DataFrame(rows)


def load_uniform(session: str) -> UniformPPG:
    z = np.load(config.DATA_DERIVED / session / "gt_ppg.npz")
    return uniform_ppg(z["t"], z["ir"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    up = load_uniform(a.session)
    rppg_csv = config.DATA_DERIVED / a.session / "hr_windows_combined.csv"
    if rppg_csv.exists():  # same window grid as the rPPG estimates
        starts = np.unique(pd.read_csv(rppg_csv).t_start.to_numpy())
    else:
        starts = np.arange(np.ceil(up.t[0]), up.t[-1] - config.WINDOW_S, config.STEP_S)
    df = windowed_gt_hr(up, starts)
    df.insert(0, "session", a.session)
    out = config.DATA_DERIVED / a.session / "gt_hr_windows.csv"
    df.to_csv(out, index=False, float_format="%.3f")
    n_bad = int((~df.valid).sum())
    print(f"{a.session}: {len(df)} windows, {n_bad} rejected", end="")
    if n_bad:
        print(" -", df.loc[~df.valid, "reason"].value_counts().to_dict(), end="")
    v = df[df.valid]
    if len(v):
        print(f"; GT HR median {v.hr_gt_bpm.median():.1f} bpm "
              f"(range {v.hr_gt_bpm.min():.1f}-{v.hr_gt_bpm.max():.1f})")  # fmt: skip
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
