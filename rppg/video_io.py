"""Video reading with true per-frame timestamps.

Phone video is frequently variable-frame-rate, so we never assume a constant 30 fps: the
presentation timestamps (PTS) are read from the container with ffprobe and paired with the
frames decoded by OpenCV.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    n_frames: int
    duration_s: float
    mean_fps: float
    codec: str
    rotation: int


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if exe is None:
        raise RuntimeError("ffprobe not found on PATH; install ffmpeg")
    return exe


def frame_timestamps(path: str | Path) -> np.ndarray:
    """Return the presentation time (s) of every video frame, sorted, starting at 0.

    Uses packet PTS (no decoding, fast). Packets come in decode order, so they are sorted to
    get presentation order. Timestamps are shifted so the first frame is at t = 0.
    """
    return frame_table(path)[0]


def frame_table(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t, is_keyframe)`` per frame in presentation order (t starts at 0).

    Keyframes matter for rPPG: phone encoders insert one every N frames (Samsung: every 30 =
    1 s), and each causes a small colour jump that looks like a 60 bpm pulse
    (see ``rppg.compression``).
    """
    cmd = [
        _ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(path),
    ]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or parts[0] in ("", "N/A"):
            continue
        rows.append((float(parts[0]), len(parts) > 1 and "K" in parts[1]))
    if not rows:
        raise RuntimeError(f"ffprobe returned no timestamps for {path}")
    rows.sort(key=lambda r: r[0])
    t = np.array([r[0] for r in rows], dtype=np.float64)
    key = np.array([r[1] for r in rows], dtype=bool)
    return t - t[0], key


def probe(path: str | Path) -> VideoInfo:
    """Basic stream info via ffprobe."""
    cmd = [
        _ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,nb_frames,duration:stream_side_data",
        "-of", "json", str(path),
    ]  # fmt: skip
    info = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    s = info["streams"][0]
    rotation = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    t = frame_timestamps(path)
    duration = float(t[-1]) if len(t) > 1 else 0.0
    return VideoInfo(
        path=Path(path),
        width=int(s["width"]),
        height=int(s["height"]),
        n_frames=len(t),
        duration_s=duration,
        mean_fps=(len(t) - 1) / duration if duration > 0 else float("nan"),
        codec=s.get("codec_name", "?"),
        rotation=rotation,
    )


def timing_report(t: np.ndarray) -> dict[str, float]:
    """Summary of frame-interval statistics, for logging VFR behaviour."""
    dt = np.diff(t)
    return {
        "n_frames": float(len(t)),
        "mean_fps": float(1.0 / dt.mean()) if len(dt) else float("nan"),
        "dt_median_ms": float(np.median(dt) * 1e3) if len(dt) else float("nan"),
        "dt_std_ms": float(dt.std() * 1e3) if len(dt) else float("nan"),
        "dt_max_ms": float(dt.max() * 1e3) if len(dt) else float("nan"),
        "n_gaps_gt_50ms": float((dt > 0.050).sum()),
    }


def iter_frames(
    path: str | Path, start_s: float = 0.0, end_s: float | None = None
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(frame_bgr, t_video_seconds)`` using the true container timestamps.

    OpenCV applies the phone's rotation metadata automatically, so frames come out upright.
    """
    t = frame_timestamps(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i >= len(t):
                log.warning("decoder produced more frames (%d+) than timestamps (%d)", i, len(t))
                break
            ti = float(t[i])
            i += 1
            if ti < start_s:
                continue
            if end_s is not None and ti > end_s:
                break
            yield frame, ti
    finally:
        cap.release()
    if i < len(t) and end_s is None:
        log.warning("decoded %d frames but container lists %d timestamps", i, len(t))


def read_frame_at(path: str | Path, t_s: float) -> np.ndarray:
    """Return the first frame with timestamp >= t_s (used for ROI selection)."""
    for frame, _ti in iter_frames(path, start_s=t_s):
        return frame
    raise ValueError(f"no frame at t >= {t_s} s in {path}")
