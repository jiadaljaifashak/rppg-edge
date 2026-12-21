"""Sync tests: LED-edge alignment on simulated video, and the sensor-log helpers."""

from __future__ import annotations

import numpy as np
import pytest

import config
from capture.align import (
    SyncError,
    detect_rising_edges,
    detect_sync_edges,
    led_measure,
    match_and_fit,
    sample_times,
)
from capture.log_sensor import WRAP, MicrosUnwrapper, parse_line, sample_stats

ON_S = config.SYNC_ON_MS / 1e3
PERIOD_S = (config.SYNC_ON_MS + config.SYNC_OFF_MS) / 1e3
# If the LED switches on in the dead time between two exposures (1/30 s frame, 1/50 s
# shutter), no frame is partly lit and the edge is only known to +-(1/30 - 1/50)/2 = 6.7 ms.
# Flashes are exactly 15 frames apart, so all edges share that error: it shifts the offset b
# as a constant (harmless for 10 s HR windows) but leaves the residual small.
OFFSET_TOL_S = (1 / 30 - 1 / 50) / 2 + 0.002


def sync_events(start_s: float, duration_s: float) -> np.ndarray:
    """ESP times of the 6 LED switch-ons: a burst at start and one after the session."""
    burst = np.arange(config.SYNC_FLASHES) * PERIOD_S
    end = start_s + config.SYNC_FLASHES * PERIOD_S + duration_s
    return np.concatenate([start_s + burst, end + burst])


def simulate_led_video(
    s_esp: np.ndarray,
    a: float,
    b: float,
    *,
    fps: float = 30.0,
    exposure_s: float = 1 / 50,
    t_end: float = 80.0,
    jitter_s: float = 0.002,
    noise: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame LED-box brightness: each frame integrates light over [t, t + exposure]."""
    rng = np.random.default_rng(seed)
    n = int(t_end * fps)
    t = np.arange(n) / fps + rng.uniform(-jitter_s, jitter_s, n)
    t[0] = 0.0
    t = np.sort(t)
    on = np.stack([a * s_esp + b, a * (s_esp + ON_S) + b], axis=1)  # LED on in video time
    lit = np.zeros(n)
    for t0, t1 in on:
        lit += np.clip(np.minimum(t + exposure_s, t1) - np.maximum(t, t0), 0, None)
    v = 40.0 + 180.0 * lit / exposure_s + rng.normal(0, noise, n)
    return t, v


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_alignment_recovers_offset_and_drift(seed):
    a_true, b_true = 1 + 50e-6, 2.345  # 50 ppm drift, video starts 2.345 s before ESP t=0
    s = sync_events(start_s=1.0, duration_s=70.0)
    t, v = simulate_led_video(s, a_true, b_true, seed=seed)
    edges, _, _ = detect_rising_edges(t, v, exposure_s=1 / 50)
    assert len(edges) == 6
    fit = match_and_fit(edges, s)
    assert fit.n_matched == 6 and fit.drift_fitted
    assert fit.residual_rms_s < 0.005
    assert abs(fit.b - b_true) < OFFSET_TOL_S
    # +-30 ppm: six edges with ms-level timing over ~75 s cannot pin drift much tighter
    assert abs(fit.drift_ppm - 50.0) < 30.0
    # mapped sync events land on the true switch-on times to within a few ms
    assert np.max(np.abs(fit.a * s + fit.b - (a_true * s + b_true))) < OFFSET_TOL_S


def test_alignment_tolerates_spurious_flash_and_missed_flash():
    s = sync_events(start_s=1.0, duration_s=70.0)
    t, v = simulate_led_video(s, 1.0, 3.0, seed=3)
    v[(t > 30.0) & (t < 30.3)] = 220.0  # a hand or reflection crosses the LED box
    edges, _, _ = detect_rising_edges(t, v)
    edges = np.delete(edges, 4)  # and one real flash is missed
    fit = match_and_fit(edges, s)
    assert fit.n_matched == 5
    assert fit.residual_rms_s < 0.005
    assert abs(fit.b - 3.0) < OFFSET_TOL_S


def test_sync_pattern_found_despite_movement_bigger_than_the_led():
    # As in the first real recording: a weak LED (+20 grey levels) in a box where clothing
    # movement swings the brightness by +-60 at the start and end of the session.
    s = sync_events(start_s=1.0, duration_s=60.0)
    a_true, b_true = 1 - 85e-6, 35.0
    t, v = simulate_led_video(s, a_true, b_true, t_end=105.0, seed=4)
    v = 40 + (v - 40) * 20 / 180  # LED adds only ~20 levels
    rng = np.random.default_rng(5)
    for t0 in (3.0, 10.0, 25.0, 29.0, 103.0):  # movement blobs, larger than the flashes
        v += rng.choice([-60, 60]) * np.exp(-0.5 * ((t - t0) / 0.6) ** 2)
    with pytest.raises(SyncError):  # the global threshold is fooled by the movement
        match_and_fit(detect_rising_edges(t, v)[0], s)
    edges, _ = detect_sync_edges(t, v, s)
    fit = match_and_fit(edges, s)
    assert fit.n_matched == 6
    assert fit.residual_rms_s < 0.005
    assert abs(fit.b - b_true) < OFFSET_TOL_S


def test_red_measure_follows_a_moving_led_and_ignores_blue_cloth():
    rng = np.random.default_rng(0)
    vals = {}
    for lit in (False, True):
        out = []
        for k in range(20):
            patch = np.zeros((420, 400, 3), np.uint8)
            patch[...] = (120 + 40 * np.sin(k), 60, 40)  # BGR navy hoodie, brightness swinging
            patch[:, 200:230] = 235  # white drawstring
            patch += rng.integers(0, 8, patch.shape, dtype=np.uint8)
            x, y = 50 + 10 * k, 100 + 5 * k  # LED drifts across the box
            patch[y : y + 15, x : x + 25] = (40, 40, 230) if lit else (50, 50, 120)
            out.append(led_measure(patch, "red"))
        vals[lit] = np.array(out)
    assert vals[True].min() - vals[False].max() > 50  # lit vs unlit, wherever the LED is
    assert np.ptp(vals[False]) < 10  # cloth movement barely registers


def test_sync_pattern_absent_raises():
    s = sync_events(start_s=1.0, duration_s=60.0)
    t = np.arange(3000) / 30
    v = 60 + 10 * np.sin(t / 3) + np.random.default_rng(0).normal(0, 1, t.size)
    with pytest.raises(SyncError):
        detect_sync_edges(t, v, s)


def test_alignment_fails_loudly_without_enough_matches():
    s = sync_events(start_s=1.0, duration_s=70.0)
    with pytest.raises(SyncError):
        match_and_fit(np.array([5.0, 40.0]), s)


def test_led_not_visible_raises():
    t = np.arange(900) / 30
    v = 40 + np.random.default_rng(0).normal(0, 0.5, 900)
    with pytest.raises(SyncError):
        detect_rising_edges(t, v)


def test_sample_times_removes_fifo_read_jitter():
    rng = np.random.default_rng(0)
    true = 5.0 + np.arange(3000) / 100.0  # sensor clock
    # FIFO read in bursts: stamped 0-9 ms late
    micros = np.round((true + rng.uniform(0, 0.009, true.size)) * 1e6).astype(np.int64)
    t, keep = sample_times(micros)
    assert keep.all()
    err = t - true
    assert np.std(err) < 0.0005  # jitter gone; a constant read latency remains
    assert 0 <= np.mean(err) < 0.009


def test_sample_times_drops_stale_burst_and_fits_each_stretch():
    # As recorded: a few stale samples from minutes earlier, then a long gap, then a short
    # FIFO-overflow gap, then continuous data. The stale bit must be dropped and the two
    # real stretches each get clean times.
    stale = 10.0 + np.arange(12) / 100.0
    part1 = 100.0 + np.arange(300) / 100.0
    part2 = part1[-1] + 0.41 + np.arange(2000) / 100.0
    true = np.concatenate([stale, part1, part2])
    rng = np.random.default_rng(1)
    micros = np.round((true + rng.uniform(0, 0.008, true.size)) * 1e6).astype(np.int64)
    t, keep = sample_times(micros)
    assert not keep[:12].any() and keep[12:].all()
    err = (t - true)[keep]
    assert np.std(err) < 0.001


def test_parse_line():
    assert parse_line("D,123,4,5\r\n").ir == 4
    s = parse_line("S,999,2")
    assert (s.type, s.micros, s.index) == ("S", 999, 2)
    assert parse_line("I,ready rate=100").text == "ready rate=100"
    assert parse_line(",45,1\n") is None  # torn first line after opening the port
    assert parse_line("D,12a,4,5") is None


def test_micros_unwrap_and_small_reorder():
    u = MicrosUnwrapper()
    out = [u(x) for x in (WRAP - 2000, WRAP - 1000, WRAP - 1500, 500, 1500)]
    # small backwards step (S vs D interleave) is kept; the rollover adds 2**32
    assert out == [WRAP - 2000, WRAP - 1000, WRAP - 1500, WRAP + 500, WRAP + 1500]


def test_sample_stats_flags_problems():
    micros = (np.arange(1000) * 10_000).astype(np.int64)
    micros[500:] += 50_000  # one 60 ms gap
    st = sample_stats(micros, np.full(1000, 1000), n_sync=6)
    text = " ".join(st.warnings)
    assert "gaps" in text and "finger" in text
    good = sample_stats(np.arange(1000) * 10_000, np.full(1000, 100_000), n_sync=6)
    assert good.warnings == []
