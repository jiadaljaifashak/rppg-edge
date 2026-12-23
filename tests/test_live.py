"""Live estimator: past frames only, same tracker as the offline code, right on a known pulse."""

from __future__ import annotations

import numpy as np
import pytest

from realtime.live import ForwardTracker, LiveEstimator
from rppg.tracking import viterbi_track

HEAD = np.array([500.0, 800.0, 150.0])


def stream(hr: float, seconds: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / 30) + rng.uniform(-0.004, 0.004, int(seconds * 30))
    p = 0.002 * np.sin(2 * np.pi * hr / 60 * t)
    rgb = np.array([170, 115, 100]) * (1 + p[:, None] * [0.4, 1.0, 0.7])
    return t - t[0], rgb + rng.normal(0, 0.03, rgb.shape)


def run(t, rgb):
    est = LiveEstimator()
    out = [est.add(a, b, HEAD) for a, b in zip(t, rgb, strict=True)]
    return [r for r in out if r is not None]


@pytest.mark.parametrize("hr", [72.0, 128.0])
def test_recovers_known_heart_rate(hr):
    r = run(*stream(hr, 25))
    assert [x.t for x in r[:3]] == [10, 11, 12]
    assert np.median([abs(x.hr_bpm - hr) for x in r]) < 2


def test_readings_do_not_depend_on_later_frames():
    t, rgb = stream(80, 25)
    changed = rgb.copy()
    changed[t > 15.05] *= 1.3
    a, b = run(t, rgb), run(t, changed)
    early = [(x.hr_bpm, y.hr_bpm) for x, y in zip(a, b, strict=True) if x.t <= 15]
    assert len(early) == 6 and all(x == y for x, y in early)


def test_no_reading_without_a_face_and_recovery_after_a_gap():
    t, rgb = stream(75, 45)
    lost = rgb.copy()
    lost[(t > 12) & (t < 24)] = np.nan
    r = {x.t: x.hr_bpm for x in run(t, lost)}
    assert np.isnan(r[22]) and abs(r[44] - 75) < 3


def test_forward_tracker_matches_offline_causal_tracker():
    tr = ForwardTracker()
    power = np.random.default_rng(1).random((12, len(tr.grid))) ** 6
    power /= power.sum(1, keepdims=True)
    assert np.allclose([tr.step(p) for p in power], viterbi_track(power, tr.grid, causal=True))
