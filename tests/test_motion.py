"""Motion-reference regression and motion flags, rppg/motion.py."""

from __future__ import annotations

import numpy as np

from rppg.hr import bandpass, resample_uniform, windowed_hr
from rppg.methods import apply_method
from rppg.motion import head_speed, motion_references, regress_motion, window_motion
from tests.synth import synth_rgb

FS = 30.0


def _hr(t, x, method="POS"):
    tu, xu = resample_uniform(t, x, FS)
    return windowed_hr(tu, bandpass(apply_method(method, xu, FS), FS), FS).hr_bpm


def _scenario(seed: int = 0):
    """Pulse at 100 bpm; head sways at 0.9 Hz (54 bpm) + 1.2 Hz jitter; the sway changes the
    skin colour (shading on a curved face is not a pure intensity change)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 60, 1 / FS)
    rgb = synth_rgb(t, 100.0, pulse_amp=0.002, seed=seed)
    sway = np.sin(2 * np.pi * 0.9 * t) + 0.6 * np.sin(2 * np.pi * 1.2 * t + 1.0)
    head = np.column_stack(
        [500 + 6 * sway, 700 + 2 * np.cos(2 * np.pi * 0.9 * t), 180 + 0.5 * rng.normal(size=len(t))]
    )
    shading = np.array([0.004, 0.009, 0.002])  # per-channel colour change per unit sway
    return t, rgb * (1 + np.outer(sway, shading)), head


def test_motion_regression_recovers_pulse() -> None:
    t, rgb, head = _scenario()
    raw = _hr(t, rgb)
    assert np.mean(np.abs(raw - 100) <= 3) < 0.5, "test premise: motion should dominate"
    refs = motion_references(head, t)
    clean = regress_motion(rgb, refs, FS)
    fixed = _hr(t, clean)
    assert np.mean(np.abs(fixed - 100) <= 3) >= 0.9


def test_motion_regression_is_noop_without_motion() -> None:
    t = np.arange(0, 40, 1 / FS)
    rgb = synth_rgb(t, 80.0, seed=1)
    head = np.tile([500.0, 700.0, 180.0], (len(t), 1))
    clean = regress_motion(rgb, motion_references(head, t), FS)
    np.testing.assert_allclose(clean, rgb, rtol=1e-6)


def test_head_speed_and_window_flags() -> None:
    t = np.arange(0, 30, 1 / FS)
    head = np.tile([500.0, 700.0, 100.0], (len(t), 1))
    head[t >= 20, 0] += 100.0 * (t[t >= 20] - 20)  # moves 1 face-size/s after 20 s
    sp = head_speed(head, t)
    assert np.median(sp[t < 19]) < 1e-6
    assert abs(np.median(sp[t > 21]) - 1.0) < 0.05
    m = window_motion(t, sp, np.array([0.0, 15.0]))
    assert m[0] < 1e-6 and m[1] > 0.9


def test_motion_references_handle_missing_frames() -> None:
    t = np.arange(0, 5, 1 / FS)
    head = np.tile([500.0, 700.0, 100.0], (len(t), 1))
    head[10:20] = np.nan
    assert np.isfinite(motion_references(head, t)).all()
