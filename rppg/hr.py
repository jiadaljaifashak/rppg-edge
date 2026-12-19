"""Resampling, band-pass filtering and windowed spectral heart rate.

The window grid (``window_grid``) is defined in absolute video time and is shared with the
ground-truth pipeline (``gt/ppg_hr.py``) so rPPG and sensor windows line up one-to-one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

import config
from rppg.compression import remove_keyframe_artifact
from rppg.methods import apply_method
from rppg.quality import spectral_snr_db


# --------------------------------------------------------------------------- resampling
def interp_nans(x: np.ndarray, t: np.ndarray | None = None) -> np.ndarray:
    """Linearly interpolate NaN rows along axis 0 (edges are held constant)."""
    x = np.array(x, dtype=np.float64, copy=True)
    t = np.arange(len(x), dtype=np.float64) if t is None else np.asarray(t, dtype=np.float64)
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.all():
            continue
        if not ok.any():
            raise ValueError("column is entirely NaN; no face detected in any frame?")
        col[~ok] = np.interp(t[~ok], t[ok], col[ok])
    return flat.reshape(x.shape)


def resample_uniform(
    t: np.ndarray, x: np.ndarray, fs: float = config.FS_RPPG
) -> tuple[np.ndarray, np.ndarray]:
    """Resample irregularly timed samples (and NaN gaps) onto a uniform grid at ``fs``.

    Returns ``(t_uniform, x_uniform)``; ``x`` may have any trailing shape.
    """
    t = np.asarray(t, dtype=np.float64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    x = interp_nans(x, t)
    tu = np.arange(t[0], t[-1] + 1e-9, 1.0 / fs)
    flat = x.reshape(len(x), -1)
    xu = np.column_stack([np.interp(tu, t, flat[:, j]) for j in range(flat.shape[1])])
    return tu, xu.reshape((len(tu), *x.shape[1:]))


# --------------------------------------------------------------------------- filtering
def bandpass(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float] = config.HR_BAND_HZ,
    order: int = config.BANDPASS_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass along axis 0."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


# --------------------------------------------------------------------------- windows
def window_grid(
    t_start: float, t_end: float, win: float = config.WINDOW_S, step: float = config.STEP_S
) -> np.ndarray:
    """Window start times on an integer-second-aligned grid fully inside ``[t_start, t_end]``."""
    first = np.ceil(t_start / step) * step
    return np.arange(first, t_end - win + 1e-9, step)


def spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed, zero-padded power spectrum with <= HR_RESOLUTION_BPM bin spacing."""
    x = detrend(np.asarray(x, dtype=np.float64))
    nfft_min = int(np.ceil(fs * 60.0 / config.HR_RESOLUTION_BPM))
    nfft = 1 << int(np.ceil(np.log2(max(nfft_min, len(x)))))
    pw = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1.0 / fs), pw


def peak_hr_bpm(
    freqs: np.ndarray, power: np.ndarray, band: tuple[float, float] = config.HR_BAND_HZ
) -> float:
    m = (freqs >= band[0]) & (freqs <= band[1])
    return float(freqs[m][np.argmax(power[m])] * 60.0)


@dataclass
class HRSeries:
    t_start: np.ndarray  # window start (video s)
    t_center: np.ndarray
    hr_bpm: np.ndarray
    snr_db: np.ndarray


def windowed_hr(
    t: np.ndarray,
    pulse: np.ndarray,
    fs: float,
    win: float = config.WINDOW_S,
    step: float = config.STEP_S,
    band: tuple[float, float] = config.HR_BAND_HZ,
    starts: np.ndarray | None = None,
) -> HRSeries:
    """Spectral-peak HR + SNR for each window of a uniformly sampled pulse signal."""
    starts = window_grid(t[0], t[-1], win, step) if starts is None else np.asarray(starts)
    hr, snr = np.full(len(starts), np.nan), np.full(len(starts), np.nan)
    n_win = int(round(win * fs))
    for k, s in enumerate(starts):
        i0 = int(np.searchsorted(t, s - 0.5 / fs))
        seg = pulse[i0 : i0 + n_win]
        if len(seg) < n_win:
            continue
        f, p = spectrum(seg, fs)
        hr[k] = peak_hr_bpm(f, p, band)
        snr[k] = spectral_snr_db(f, p, hr[k] / 60.0, band)
    return HRSeries(starts, starts + win / 2, hr, snr)


# --------------------------------------------------------------------------- full pipeline
def preprocess(
    t: np.ndarray,
    rgb: np.ndarray,
    keyframe: np.ndarray | None = None,
    fs: float = config.FS_RPPG,
    kf_fix: bool = config.KF_FIX,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame RGB (N, 3) -> NaN-filled, keyframe-artefact-corrected, uniformly resampled."""
    x = interp_nans(rgb, t)
    if kf_fix and keyframe is not None:
        x = remove_keyframe_artifact(x, keyframe)
    return resample_uniform(t, x, fs)


def rppg_hr(
    t: np.ndarray,
    rgb: np.ndarray,
    method: str,
    fs: float = config.FS_RPPG,
    keyframe: np.ndarray | None = None,
    kf_fix: bool = config.KF_FIX,
    **kw,
) -> HRSeries:
    """Raw per-frame RGB means (N, 3) with true timestamps -> windowed HR for one method.

    Pass ``keyframe`` flags (from the traces file) to remove the encoder keyframe artefact.
    """
    tu, xu = preprocess(t, rgb, keyframe, fs, kf_fix)
    pulse = bandpass(apply_method(method, xu, fs), fs)
    return windowed_hr(tu, pulse, fs, **kw)
