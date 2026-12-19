"""Removal of video-compression artefacts that masquerade as a pulse.

Phone encoders (Samsung S24 FE: H.264, one keyframe every 30 frames = 1.000 s) re-encode
the whole picture at each keyframe. On the face this shows up as a small colour jump -
mostly in green, ~0.2 % of the mean, decaying over ~4 frames - which is as large as the
pulse itself. Because it repeats exactly once per second it produces spectral peaks at
exactly 60 and 120 bpm, and because it is not a pure intensity change CHROM/POS cannot
cancel it.

Fix: in the log domain, high-pass the trace, estimate the mean deviation for each "frames
since keyframe" phase over a sliding window of +-``half_window_gops`` GOPs, and subtract it.
The heartbeat is not phase-locked to the encoder, so it averages out of the template.

Trade-off: this behaves like a comb notch at 60, 120, 180 bpm with a half-width of roughly
``60 / (2 * half_window_gops + 1)`` bpm (about +-3 bpm for the default of 10): an HR that
sits within that band of exactly 60 or 120 bpm for the whole window is partly removed.
"""

from __future__ import annotations

import numpy as np

import config


def frames_since_keyframe(is_key: np.ndarray) -> np.ndarray:
    """Phase of each frame within its GOP (0 at a keyframe). Frames before the first
    keyframe count from the start of the video."""
    is_key = np.asarray(is_key, dtype=bool)
    idx = np.arange(len(is_key))
    last = np.maximum.accumulate(np.where(is_key, idx, 0))
    return idx - last


def _highpass_moving_average(x: np.ndarray, k: int) -> np.ndarray:
    ker = np.ones(k) / k
    pad = np.pad(x, ((k, k), (0, 0)), mode="edge")
    trend = np.column_stack([np.convolve(pad[:, j], ker, "same")[k:-k] for j in range(x.shape[1])])
    return x - trend


def remove_keyframe_artifact(
    rgb: np.ndarray,
    is_key: np.ndarray,
    half_window_gops: int = config.KF_FIX_HALF_GOPS,
) -> np.ndarray:
    """Subtract the locally averaged keyframe-locked template from per-frame RGB means.

    ``rgb``: (N, C) positive values on the *frame* grid (before resampling), no NaNs.
    ``is_key``: (N,) bool keyframe flags from ``rppg.video_io.frame_table``.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or len(rgb) != len(is_key):
        raise ValueError("rgb must be (N, C) with one keyframe flag per frame")
    if not np.isfinite(rgb).all() or (rgb <= 0).any():
        raise ValueError("rgb must be positive and finite; interpolate NaNs first")
    phase = frames_since_keyframe(is_key)
    gop_id = np.cumsum(np.asarray(is_key, dtype=int))
    key_idx = np.flatnonzero(is_key)
    if len(key_idx) < 3:
        return rgb.copy()
    gop_len = int(np.median(np.diff(key_idx)))
    lx = np.log(rgb)
    hp = _highpass_moving_average(lx, gop_len + 1)
    out = lx.copy()
    n_phase = phase.max() + 1
    for g in np.unique(gop_id):
        near = np.abs(gop_id - g) <= half_window_gops
        cur = gop_id == g
        template = np.zeros((n_phase, rgb.shape[1]))
        for p in np.unique(phase[cur]):
            sel = near & (phase == p)
            template[p] = hp[sel].mean(axis=0)
        out[cur] = lx[cur] - template[phase[cur]]
    return np.exp(out)
