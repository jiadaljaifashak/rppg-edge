"""HR tracking across windows, rppg/tracking.py."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.hr import bandpass, windowed_hr
from rppg.tracking import bpm_grid, tracked_hr, viterbi_track
from tests.synth import pulse_wave

FS = 30.0


def _pulse_with_bursts(hr_true, seed=0, duration=90.0):
    """Pulse + white noise + strong off-HR bursts (70 bpm tone) that fool single windows."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1 / FS)
    x = pulse_wave(t, hr_true) + 0.8 * rng.normal(size=len(t))
    for b0 in (15.0, 40.0, 65.0):
        m = (t >= b0) & (t < b0 + 4.0)
        x[m] += 4.0 * np.sin(2 * np.pi * (70 / 60) * t[m])
    return t, bandpass(x, FS)


def test_viterbi_prefers_continuous_path() -> None:
    grid = bpm_grid()
    p = np.full((5, len(grid)), 1e-3)
    i100, i60 = np.argmin(np.abs(grid - 100)), np.argmin(np.abs(grid - 60))
    p[:, i100] = 1.0
    p[2, i60] = 3.0  # one window where a distant peak is strongest
    p /= p.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(viterbi_track(p, grid), 100.0)


def test_tracking_removes_burst_outliers() -> None:
    t, x = _pulse_with_bursts(100.0)
    raw = windowed_hr(t, x, FS)
    trk = tracked_hr(t, x, FS)
    assert np.mean(np.abs(raw.hr_bpm - 100) > 5) > 0.1, "test premise: bursts fool raw peaks"
    assert np.mean(np.abs(trk.hr_bpm - 100) <= 2) >= 0.95


def test_causal_tracking_mostly_correct() -> None:
    t, x = _pulse_with_bursts(100.0, seed=1)
    trk = tracked_hr(t, x, FS, causal=True)
    assert np.mean(np.abs(trk.hr_bpm - 100) <= 2) >= 0.85


@pytest.mark.parametrize("causal", [False, True])
def test_tracking_follows_recovery_ramp(causal: bool) -> None:
    rng = np.random.default_rng(3)
    t = np.arange(0, 90, 1 / FS)
    hr_t = np.linspace(145, 110, len(t))  # post-exercise recovery, ~0.4 bpm/s
    x = bandpass(pulse_wave(t, hr_t) + 0.8 * rng.normal(size=len(t)), FS)
    trk = tracked_hr(t, x, FS, causal=causal)
    truth = np.interp(trk.t_center, t, hr_t)
    assert np.nanmean(np.abs(trk.hr_bpm - truth)) <= 2.5


def test_tracking_matches_raw_on_clean_signal() -> None:
    t = np.arange(0, 40, 1 / FS)
    x = bandpass(pulse_wave(t, 80.0), FS)
    np.testing.assert_allclose(tracked_hr(t, x, FS).hr_bpm, 80.0, atol=0.5)
