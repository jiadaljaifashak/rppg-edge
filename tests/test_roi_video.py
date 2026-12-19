"""ROI pixel statistics and video timestamp reading (no face model needed)."""

from __future__ import annotations

import shutil
import subprocess

import cv2
import numpy as np
import pytest

from rppg.roi import polygon_sum, roi_polygons, skin_mask_ycrcb
from rppg.video_io import frame_timestamps, iter_frames, timing_report


def test_polygon_sum_exact_mean_inside_polygon() -> None:
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = (10, 20, 30)  # BGR background
    poly = np.array([[50, 40], [150, 40], [150, 120], [50, 120]], np.int32)
    img[40:121, 50:151] = (40, 80, 160)  # BGR inside (fillPoly includes the edges)
    s, n = polygon_sum(img, poly)
    assert n == 101 * 81
    np.testing.assert_allclose(s / n, [160, 80, 40])  # returned as RGB


def test_polygon_sum_clips_to_frame_and_handles_outside() -> None:
    img = np.full((100, 100, 3), 7, np.uint8)
    s, n = polygon_sum(img, np.array([[-20, -20], [30, -20], [30, 30], [-20, 30]], np.int32))
    assert n == 31 * 31 and np.allclose(s / n, 7)
    _, n = polygon_sum(img, np.array([[200, 200], [250, 200], [250, 250]], np.int32))
    assert n == 0


def test_roi_polygons_uses_landmark_indices() -> None:
    lm = np.column_stack([np.arange(478) * 1.0, np.arange(478) * 2.0])
    polys = roi_polygons(lm, {"a": [3, 5, 7]})
    np.testing.assert_array_equal(polys["a"], [[3, 6], [5, 10], [7, 14]])


def test_skin_mask_accepts_skin_rejects_blue() -> None:
    skin = np.full((4, 4, 3), (75, 100, 150), np.uint8)  # BGR brown skin
    blue = np.full((4, 4, 3), (200, 50, 20), np.uint8)
    assert skin_mask_ycrcb(skin).all()
    assert not skin_mask_ycrcb(blue).any()


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_vfr_timestamps_from_container(tmp_path) -> None:
    """Build a genuinely variable-frame-rate file and check we read its real timestamps."""
    src = tmp_path / "cfr.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(60):
        vw.write(np.full((48, 64, 3), i * 4, np.uint8))
    vw.release()
    # Re-time: frame i at t = i/30 + 0.01*sin(i)  -> VFR mp4 via setpts
    vfr = tmp_path / "vfr.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-vf", "settb=1/90000,setpts='(N/30+0.01*sin(N))/TB'", "-fps_mode", "passthrough",
         "-c:v", "libx264", "-bf", "2", "-video_track_timescale", "90000", str(vfr)],
        check=True,
    )  # fmt: skip
    t = frame_timestamps(vfr)
    n = np.arange(60)
    expect = n / 30 + 0.01 * np.sin(n)
    expect -= expect[0]
    assert len(t) == 60
    np.testing.assert_allclose(t, expect, atol=2e-4)
    frames = list(iter_frames(vfr))
    assert len(frames) == 60
    np.testing.assert_allclose([ti for _, ti in frames], t)
    rep = timing_report(t)
    assert 25 < rep["mean_fps"] < 35 and rep["dt_std_ms"] > 3
