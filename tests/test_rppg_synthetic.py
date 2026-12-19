"""rPPG pipeline on synthetic traces with a known heart rate (spec section 9)."""

from __future__ import annotations

import numpy as np
import pytest

import config
from rppg.hr import (
    bandpass,
    interp_nans,
    peak_hr_bpm,
    resample_uniform,
    rppg_hr,
    spectrum,
    window_grid,
    windowed_hr,
)
from rppg.methods import apply_method
from tests.synth import jittered_times, synth_rgb

DURATION = 60.0
FS = config.FS_RPPG


def _frac_within(hr: np.ndarray, truth: float, tol: float = 2.0) -> float:
    hr = hr[np.isfinite(hr)]
    return float(np.mean(np.abs(hr - truth) <= tol))


@pytest.mark.parametrize("method", config.METHODS)
@pytest.mark.parametrize("hr_true", [72.0, 120.0])
def test_methods_recover_hr(method: str, hr_true: float) -> None:
    t = np.arange(0, DURATION, 1 / FS)
    rgb = synth_rgb(t, hr_true, seed=int(hr_true))
    res = rppg_hr(t, rgb, method)
    assert len(res.hr_bpm) == len(window_grid(0, t[-1]))
    assert abs(np.nanmedian(res.hr_bpm) - hr_true) <= 2.0
    assert _frac_within(res.hr_bpm, hr_true) >= 0.95


@pytest.mark.parametrize("method", config.METHODS)
def test_variable_frame_rate(method: str) -> None:
    t = jittered_times(DURATION, jitter_s=0.005)
    rgb = synth_rgb(t, 84.0, seed=3)
    res = rppg_hr(t, rgb, method)
    assert _frac_within(res.hr_bpm, 84.0) >= 0.95


def test_vfr_with_dropped_frames_and_missing_faces() -> None:
    rng = np.random.default_rng(7)
    t = jittered_times(DURATION)
    keep = rng.random(len(t)) > 0.05  # 5 % dropped frames
    t = t[keep]
    rgb = synth_rgb(t, 96.0, seed=4)
    rgb[rng.random(len(t)) < 0.03] = np.nan  # 3 % frames with no face
    rgb[300:310] = np.nan  # a short burst of missing frames
    res = rppg_hr(t, rgb, "POS")
    assert _frac_within(res.hr_bpm, 96.0) >= 0.9


def test_chrom_pos_reject_illumination_but_green_does_not() -> None:
    """Strong in-band intensity flicker (1.0 Hz) should fool GREEN but not CHROM/POS."""
    t = np.arange(0, DURATION, 1 / FS)
    rgb = synth_rgb(t, 120.0, seed=5)
    rgb *= (1 + 0.01 * np.sin(2 * np.pi * 1.0 * t))[:, None]  # 60 bpm flicker, 2.5x pulse
    assert abs(np.nanmedian(rppg_hr(t, rgb, "POS").hr_bpm) - 120) <= 2
    assert abs(np.nanmedian(rppg_hr(t, rgb, "CHROM").hr_bpm) - 120) <= 2
    assert abs(np.nanmedian(rppg_hr(t, rgb, "GREEN").hr_bpm) - 60) <= 2


def test_snr_higher_for_clean_signal() -> None:
    t = np.arange(0, DURATION, 1 / FS)
    clean = rppg_hr(t, synth_rgb(t, 72.0, noise_std=0.05, seed=1), "POS")
    noisy = rppg_hr(t, synth_rgb(t, 72.0, noise_std=1.5, seed=1), "POS")
    assert np.nanmedian(clean.snr_db) > np.nanmedian(noisy.snr_db) + 3


def test_tracks_changing_hr() -> None:
    """HR ramping 110 -> 80 bpm (recovery after squats, condition C6)."""
    t = np.arange(0, 90, 1 / FS)
    hr_t = np.linspace(110, 80, len(t))
    res = rppg_hr(t, synth_rgb(t, hr_t, seed=9), "POS")
    truth = np.interp(res.t_center, t, hr_t)
    assert np.nanmean(np.abs(res.hr_bpm - truth)) <= 2.0


# --------------------------------------------------------------------------- unit pieces
def test_spectrum_resolution_and_peak() -> None:
    fs = 30.0
    t = np.arange(0, 10, 1 / fs)
    f, p = spectrum(np.sin(2 * np.pi * 1.234 * t), fs)
    assert f[1] - f[0] <= config.HR_RESOLUTION_BPM / 60.0
    assert abs(peak_hr_bpm(f, p) - 1.234 * 60) <= 0.5


def test_interp_nans() -> None:
    x = np.array([[0.0], [np.nan], [2.0], [np.nan]])
    np.testing.assert_allclose(interp_nans(x)[:, 0], [0, 1, 2, 2])


def test_resample_uniform_grid() -> None:
    t = np.array([0.0, 0.03, 0.07, 0.1])
    tu, xu = resample_uniform(t, 10 * t, fs=100.0)
    np.testing.assert_allclose(np.diff(tu), 0.01)
    np.testing.assert_allclose(xu, 10 * tu, atol=1e-9)


def test_window_grid_is_integer_aligned() -> None:
    g = window_grid(0.37, 30.2)
    assert g[0] == 1.0 and g[-1] == 20.0 and np.all(np.diff(g) == 1.0)


def test_windowed_hr_explicit_starts() -> None:
    fs = 30.0
    t = np.arange(0, 30, 1 / fs)
    x = bandpass(np.sin(2 * np.pi * 1.5 * t), fs)
    res = windowed_hr(t, x, fs, starts=np.array([0.0, 5.0, 25.0]))
    assert np.isnan(res.hr_bpm[2])  # window runs past the end
    np.testing.assert_allclose(res.hr_bpm[:2], 90.0, atol=0.5)


def test_methods_reject_nan_and_bad_shape() -> None:
    with pytest.raises(ValueError):
        apply_method("POS", np.full((100, 3), np.nan), 30.0)
    with pytest.raises(ValueError):
        apply_method("POS", np.ones((100, 4)), 30.0)
    with pytest.raises(ValueError):
        apply_method("FOO", np.ones((100, 3)), 30.0)
