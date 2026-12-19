"""Heart-rate tracking across windows (Viterbi over the per-window spectra).

Picking the spectral peak of each 10 s window independently is fragile: when noise briefly
out-powers the pulse, the estimate jumps (e.g. 128 -> 93 -> 128 bpm in consecutive 1 s steps),
which a real heart cannot do. Tracking adds that prior:

* Hidden state: HR on a grid of ``TRACK_GRID_BPM`` steps inside the HR band.
* Emission score per window: log of the normalised spectral power at each grid HR.
* Transition score between consecutive windows (1 s apart): Gaussian in the HR change with
  standard deviation ``TRACK_SIGMA_BPM``. The default (4 bpm per second) is set a priori
  from physiology - HR rarely changes faster than ~2-3 bpm/s even in post-exercise recovery -
  and was *not* tuned on the evaluation data.

Two modes:
* ``causal=False`` (offline smoother): full Viterbi with backtracking - the globally most
  likely HR path. Uses future windows, so it is for offline evaluation only.
* ``causal=True`` (online filter): forward pass only; each window's estimate depends on the
  past only, as in the real-time demo.

Results are always reported alongside the untracked per-window peak so the effect of
tracking is visible.
"""

from __future__ import annotations

import numpy as np

import config
from rppg.hr import HRSeries, spectrum, window_grid
from rppg.quality import spectral_snr_db


def bpm_grid(band: tuple[float, float] = config.HR_BAND_HZ) -> np.ndarray:
    return np.arange(band[0] * 60, band[1] * 60 + 1e-9, config.TRACK_GRID_BPM)


def window_spectra(
    t: np.ndarray,
    pulse: np.ndarray,
    fs: float,
    starts: np.ndarray,
    grid: np.ndarray,
    win: float = config.WINDOW_S,
) -> tuple[np.ndarray, list]:
    """Per-window power on ``grid`` (n_win, n_grid), rows normalised to sum 1 (NaN if the
    window is incomplete), plus the raw full-resolution spectra for SNR computation."""
    n_win = int(round(win * fs))
    out = np.full((len(starts), len(grid)), np.nan)
    raw: list = [None] * len(starts)
    for k, s in enumerate(starts):
        i0 = int(np.searchsorted(t, s - 0.5 / fs))
        seg = pulse[i0 : i0 + n_win]
        if len(seg) < n_win:
            continue
        f, p = spectrum(seg, fs)
        raw[k] = (f, p)
        g = np.interp(grid / 60.0, f, p)
        out[k] = g / g.sum()
    return out, raw


def viterbi_track(
    power: np.ndarray,
    grid: np.ndarray,
    sigma_bpm: float = config.TRACK_SIGMA_BPM,
    step_s: float = config.STEP_S,
    causal: bool = False,
) -> np.ndarray:
    """Most likely HR sequence (bpm) given per-window normalised power (n_win, n_grid)."""
    n, m = power.shape
    floor = 1e-6 / m
    emis = np.where(np.isfinite(power), np.log(np.maximum(power, floor)), 0.0)
    s = sigma_bpm * step_s
    d = grid[:, None] - grid[None, :]
    trans = -0.5 * (d / s) ** 2  # trans[i, j]: from j to i
    score = emis[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    online = np.empty(n)
    online[0] = grid[np.argmax(score)]
    for k in range(1, n):
        cand = score[None, :] + trans  # (to i, from j)
        back[k] = np.argmax(cand, axis=1)
        score = cand[np.arange(m), back[k]] + emis[k]
        score -= score.max()  # keep numbers bounded
        online[k] = grid[np.argmax(score)]
    if causal:
        return online
    path = np.empty(n, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for k in range(n - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return grid[path]


def tracked_hr(
    t: np.ndarray,
    pulse: np.ndarray,
    fs: float,
    causal: bool = False,
    win: float = config.WINDOW_S,
    step: float = config.STEP_S,
    band: tuple[float, float] = config.HR_BAND_HZ,
    starts: np.ndarray | None = None,
) -> HRSeries:
    """Tracked HR on the same window grid as ``rppg.hr.windowed_hr`` (+ SNR at that HR)."""
    starts = window_grid(t[0], t[-1], win, step) if starts is None else np.asarray(starts)
    grid = bpm_grid(band)
    power, raw = window_spectra(t, pulse, fs, starts, grid, win)
    valid = np.isfinite(power).all(axis=1)
    hr = np.full(len(starts), np.nan)
    snr = np.full(len(starts), np.nan)
    if valid.any():
        hr[valid] = viterbi_track(power[valid], grid, causal=causal)
        for k in np.flatnonzero(valid):
            f, p = raw[k]
            snr[k] = spectral_snr_db(f, p, hr[k] / 60.0, band)
    return HRSeries(starts, starts + win / 2, hr, snr)
