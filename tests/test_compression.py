"""Keyframe (GOP) artefact removal, rppg/compression.py."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.compression import frames_since_keyframe, remove_keyframe_artifact
from rppg.hr import rppg_hr
from tests.synth import synth_rgb

FS = 30.0
GOP = 30


def _with_gop_artifact(rgb: np.ndarray, depth_g: float = 0.003) -> tuple[np.ndarray, np.ndarray]:
    """Mimic the S24 FE encoder: a mostly-green dip at every keyframe, decaying over ~4 frames."""
    n = len(rgb)
    key = np.zeros(n, bool)
    key[::GOP] = True
    phase = frames_since_keyframe(key)
    dip = np.exp(-phase / 1.5)
    gain = 1 - np.outer(dip, [0.2 * depth_g, depth_g, 0.4 * depth_g])
    # slowly varying artefact strength, like real footage
    gain = 1 - (1 - gain) * (1 + 0.5 * np.sin(2 * np.pi * np.arange(n) / (n / 2)))[:, None]
    return rgb * gain, key


def _locked(hr: np.ndarray) -> float:
    return float(np.mean((np.abs(hr - 60) < 1) | (np.abs(hr - 120) < 1)))


def test_frames_since_keyframe() -> None:
    key = np.array([0, 0, 1, 0, 0, 1, 0], bool)
    np.testing.assert_array_equal(frames_since_keyframe(key), [0, 1, 0, 1, 2, 0, 1])


@pytest.mark.parametrize("method", ["CHROM", "POS"])
@pytest.mark.parametrize("hr_true", [84.0, 100.0])
def test_keyframe_artifact_is_removed(method: str, hr_true: float) -> None:
    t = np.arange(0, 90, 1 / FS)
    clean = synth_rgb(t, hr_true, pulse_amp=0.001, noise_std=0.1, seed=2)
    dirty, key = _with_gop_artifact(clean, depth_g=0.006)
    raw = rppg_hr(t, dirty, method)
    assert _locked(raw.hr_bpm) > 0.25, "test premise: artefact should dominate without the fix"
    fixed = rppg_hr(t, dirty, method, keyframe=key)
    assert _locked(fixed.hr_bpm) < 0.05
    assert abs(np.nanmedian(fixed.hr_bpm) - hr_true) <= 2.0


def test_fix_does_not_hurt_clean_signal() -> None:
    t = np.arange(0, 60, 1 / FS)
    rgb = synth_rgb(t, 75.0, seed=4)
    key = np.zeros(len(t), bool)
    key[::GOP] = True
    a = rppg_hr(t, rgb, "POS")
    b = rppg_hr(t, rgb, "POS", keyframe=key)
    np.testing.assert_allclose(b.hr_bpm, a.hr_bpm, atol=1.0)


def test_fix_validates_input() -> None:
    with pytest.raises(ValueError):
        remove_keyframe_artifact(np.full((10, 3), np.nan), np.zeros(10, bool))
    with pytest.raises(ValueError):
        remove_keyframe_artifact(np.ones((10, 3)), np.zeros(9, bool))
