"""Ground-truth HR from the fingertip PPG: accuracy and quality flags on synthetic data."""

from __future__ import annotations

import numpy as np

import config
from gt.ppg_hr import uniform_ppg, windowed_gt_hr

FS = config.FS_PPG


def synth_ppg(hr_bpm, dur_s=60.0, dc=115_000.0, ac=300.0, noise=20.0, seed=0, t0=5.0):
    """Finger IR: DC level with a dip per beat (systole), a dicrotic bump and noise.

    ``hr_bpm`` may be a function of time to make the rate change.
    """
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(int(dur_s * FS)) / FS
    f = (hr_bpm(t) if callable(hr_bpm) else np.full_like(t, hr_bpm)) / 60.0
    phase = 2 * np.pi * np.cumsum(f) / FS
    wave = np.sin(phase) + 0.3 * np.sin(2 * phase + 0.8)  # skewed, with a secondary bump
    ir = dc - ac * wave + rng.normal(0, noise, t.size) + 200 * np.sin(2 * np.pi * 0.05 * t)
    return t, ir


def test_constant_hr_recovered():
    t, ir = synth_ppg(72.0)
    up = uniform_ppg(t, ir)
    df = windowed_gt_hr(up, np.arange(6.0, 50.0, 1.0))
    assert df.valid.all()
    assert np.abs(df.hr_gt_bpm - 72.0).max() < 1.5


def test_changing_hr_tracked_per_window():
    def hr(t):
        return 150.0 - 1.0 * (t - 5.0)  # recovery after exercise: 150 -> 90 bpm

    t, ir = synth_ppg(hr)
    up = uniform_ppg(t, ir)
    starts = np.arange(6.0, 50.0, 1.0)
    df = windowed_gt_hr(up, starts)
    expected = hr(starts + config.WINDOW_S / 2)
    assert df.valid.all()
    assert np.abs(df.hr_gt_bpm - expected).max() < 3.0


def test_no_finger_window_rejected_and_reported():
    t, ir = synth_ppg(80.0)
    ir[(t > 30) & (t < 45)] = 600 + np.random.default_rng(1).normal(
        0, 5, ((t > 30) & (t < 45)).sum()
    )
    up = uniform_ppg(t, ir)
    df = windowed_gt_hr(up, np.array([10.0, 32.0]))
    assert bool(df.valid.iloc[0]) and not bool(df.valid.iloc[1])
    assert df.reason.iloc[1] == "no finger"


def test_window_with_sensor_gap_rejected():
    t, ir = synth_ppg(80.0)
    keep = (t < 30) | (t > 30.4)  # 0.4 s of samples lost
    up = uniform_ppg(t[keep], ir[keep])
    df = windowed_gt_hr(up, np.array([10.0, 25.0]))
    assert bool(df.valid.iloc[0]) and not bool(df.valid.iloc[1])
    assert df.reason.iloc[1] == "sensor gap"


def test_window_outside_recording_rejected():
    t, ir = synth_ppg(80.0, dur_s=20.0)
    up = uniform_ppg(t, ir)
    df = windowed_gt_hr(up, np.array([100.0]))
    assert not bool(df.valid.iloc[0])


def test_hr_not_stuck_on_sample_steps():
    # 118.8 bpm lies between the whole-sample IBIs 0.50 s (120.0) and 0.51 s (117.6)
    t, ir = synth_ppg(118.8, noise=5.0)
    up = uniform_ppg(t, ir)
    df = windowed_gt_hr(up, np.arange(6.0, 50.0, 1.0))
    assert np.abs(df.hr_gt_bpm - 118.8).max() < 0.6
