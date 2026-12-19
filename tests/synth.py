"""Synthetic rPPG signal generator used by the tests (and handy for demos)."""

from __future__ import annotations

import numpy as np

# Mean skin colour (0-255 RGB) for brown skin, roughly Fitzpatrick IV-V under warm indoor light.
SKIN_DC = np.array([150.0, 100.0, 75.0])
# Relative pulsatile strength per channel (blood-volume-pulse signature, de Haan & van Leest 2014).
PBV = np.array([0.33, 0.77, 0.53])


def pulse_wave(t: np.ndarray, hr_bpm: float | np.ndarray) -> np.ndarray:
    """Zero-mean, unit-ish PPG-like waveform (fundamental + 2nd harmonic), HR may vary."""
    f = np.broadcast_to(np.asarray(hr_bpm, dtype=float) / 60.0, t.shape)
    phase = 2 * np.pi * np.concatenate([[0.0], np.cumsum(f[1:] * np.diff(t))])
    return np.sin(phase) + 0.35 * np.sin(2 * phase + 0.8)


def synth_rgb(
    t: np.ndarray,
    hr_bpm: float | np.ndarray,
    pulse_amp: float = 0.004,  # relative amplitude of the pulse in the G channel
    noise_std: float = 0.15,  # sensor/quantisation noise on the spatial mean (0-255 units)
    drift_amp: float = 0.03,  # slow illumination drift (relative)
    resp_amp: float = 0.006,  # respiration-induced intensity change at 0.25 Hz
    seed: int = 0,
) -> np.ndarray:
    """RGB spatial-mean trace (N, 3): illumination x skin colour x (1 + pulse) + noise.

    Illumination changes scale all channels together (the "intensity" direction that CHROM/POS
    suppress); the pulse follows the PBV signature.
    """
    rng = np.random.default_rng(seed)
    illum = (
        1.0
        + drift_amp * np.sin(2 * np.pi * 0.03 * t + 0.4)
        + 0.5 * drift_amp * np.sin(2 * np.pi * 0.11 * t)
        + resp_amp * np.sin(2 * np.pi * 0.25 * t)
    )
    pulse = pulse_wave(t, hr_bpm)
    rel = 1.0 + pulse_amp * pulse[:, None] * (PBV / PBV[1])[None, :]
    rgb = illum[:, None] * SKIN_DC[None, :] * rel
    return rgb + rng.normal(0.0, noise_std, rgb.shape)


def jittered_times(duration_s: float, fps: float = 30.0, jitter_s: float = 0.005, seed: int = 1):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, 1.0 / fps)
    t = t + rng.uniform(-jitter_s, jitter_s, len(t))
    t[0] = 0.0
    return np.sort(t)
