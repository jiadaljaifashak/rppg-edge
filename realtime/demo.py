"""Live heart rate from a face: replay a recording as if it were live, or use a camera.

    python -m realtime.demo P01_C2_s24fe           # replay in a window (q or Esc quits)
    python -m realtime.demo P01_C2_s24fe --save    # write the clip instead of showing it
    python -m realtime.demo P01_C2_s24fe --save --blur    # same, with the person unrecognisable
    python -m realtime.demo --source 0             # webcam 0, or a phone's stream URL

Only past frames are used (``realtime/live.py``). For an aligned session the fingertip sensor's
heart rate for the same 10 s is shown beside it; the sensor never influences the camera value.

Saved clips show the face, so they go to ``data/raw/_viz/``, which git ignores.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config
from realtime.live import LiveEstimator
from rppg.extract import head_pose
from rppg.pipeline import session_window
from rppg.render import BGR, SENSOR_BGR, _hr_graph, _load_gt, _strip, _text
from rppg.roi import ROI_COLOURS_BGR, FaceTracker, polygon_sum, roi_polygons
from rppg.video_io import frame_table, iter_frames

WIDTH = 720
DISPLAY_LAG_S = 1.0  # pulse curves are drawn this far behind, where the newest filter edge is over
BLUR_COLS = 10  # picture width left after blurring; a face is then about 5 dots wide
STAGES = ("landmarks", "colour", "heart rate")


@dataclass
class Analyser:
    """Frame -> landmarks -> mean skin colour -> heart rate, with the time each step takes."""

    faces: FaceTracker
    est: LiveEstimator = field(default_factory=LiveEstimator)
    times: dict[str, deque] = field(
        default_factory=lambda: {s: deque(maxlen=60) for s in STAGES}
    )
    polys: dict[str, np.ndarray] = field(default_factory=dict)

    def __call__(self, frame: np.ndarray, t: float, key: bool = False):
        t0 = time.perf_counter()
        lm = self.faces.detect(frame, t)
        t1 = time.perf_counter()
        rgb, self.polys = np.full(3, np.nan), {}
        if lm is not None:
            self.polys = roi_polygons(lm)
            parts = [polygon_sum(frame, p) for p in self.polys.values()]
            n = sum(p[1] for p in parts)
            if n:
                rgb = sum(p[0] for p in parts) / n
        t2 = time.perf_counter()
        reading = self.est.add(t, rgb, head_pose(lm), key)
        t3 = time.perf_counter()
        self.times["landmarks"].append(1e3 * (t1 - t0))
        self.times["colour"].append(1e3 * (t2 - t1))
        if reading is not None:  # once a second
            self.times["heart rate"].append(1e3 * (t3 - t2))
        return reading


def camera_frames(source: str) -> Iterator[tuple[np.ndarray, float, bool]]:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {source!r}")
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame, time.perf_counter() - t0, False
    finally:
        cap.release()


def file_frames(video: Path, start: float, end: float | None):
    t_all, key_all = frame_table(video)
    for frame, t in iter_frames(video, start, end):
        yield frame, t, bool(key_all[np.searchsorted(t_all, t - 1e-6)])


def _big(img, x, label, value, colour):
    _text(img, label, (x, 32), 0.7, colour, 2)
    if value is None or not np.isfinite(value):
        _text(img, "measuring..." if value is None else "no reading", (x, 95), 0.9,
              (220, 220, 220), 2)  # fmt: skip
        return
    s = f"{value:.0f}"
    _text(img, s, (x, 105), 2.4, (255, 255, 255), 5)
    _text(img, "bpm", (x + 48 * len(s) + 15, 105), 0.8, (230, 230, 230), 2)


def _shade(img, y0, y1):
    img[y0:y1] = (img[y0:y1] * 0.4).astype(np.uint8)


def anonymise(img: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """Blur everything except the measured skin patches.

    The whole picture is reduced to ``BLUR_COLS`` columns, not just the detected face, so a frame
    where face detection fails is blurred too. The detail is thrown away, not only hidden.
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (BLUR_COLS, max(1, round(BLUR_COLS * h / w))),
                       interpolation=cv2.INTER_AREA)  # fmt: skip
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if polys:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, polys, 1)
        out[mask > 0] = img[mask > 0]
    return out


def draw(frame, an: Analyser, t: float, span: tuple[float, float], history, sensor, caption: str,
         blur: bool = False):  # fmt: skip
    """``history``: (time, bpm) camera readings so far. ``sensor``: None or (ppg, {end: bpm})."""
    s = WIDTH / frame.shape[1]
    img = cv2.resize(frame, (WIDTH, 2 * round(frame.shape[0] * s / 2)))
    polys = {k: np.round(p * s).astype(np.int32) for k, p in an.polys.items()}
    if blur:
        img = anonymise(img, list(polys.values()))
    for name, poly in polys.items():
        cv2.polylines(img, [poly], True, ROI_COLOURS_BGR[name], 2,
                      cv2.LINE_AA)  # fmt: skip
    H, W = img.shape[:2]
    _shade(img, 0, 185)
    last = history[-1] if history else None
    _big(img, 20, "CAMERA", last[1] if last else None, (255, 190, 110))
    if sensor is not None:
        _big(img, W // 2 + 20, "FINGER SENSOR", sensor[1].get(last[0], np.nan) if last else None,
             SENSOR_BGR)  # fmt: skip
    cost = "   ".join(f"{k} {np.mean(v):.0f} ms" for k, v in an.times.items() if v)
    _text(img, cost, (20, 142), 0.5, (210, 210, 210), 1)
    _text(img, caption, (20, 170), 0.5, (210, 210, 210), 1)

    strips = 1 if sensor is None else 2
    top = H - 210 - 95 * strips
    _shade(img, top, H)
    _text(img, "heart rate over time", (20, top + 22), 0.5, (230, 230, 230), 1)
    curves = []
    for pairs, colour in ((sensor[1].items() if sensor else [], SENSOR_BGR), (history, BGR["POS"])):
        a = np.array([p for p in pairs if last and p[0] <= last[0]], float).reshape(-1, 2)
        curves.append((a[:, 0], a[:, 1], colour))
    _hr_graph(img, top + 35, top + 180, W, t, *span, curves)
    y = top + 190
    e, td = an.est, t - DISPLAY_LAG_S
    if len(e.pulse):
        _strip(img, y, y + 95, td, e.pulse_t, e.pulse, 3 * e.pulse.std() + 1e-12, BGR["POS"],
               "pulse from the face", W)  # fmt: skip
    if sensor is not None:
        ppg, _ = sensor
        near = (ppg.t > t - 10) & (ppg.t <= t)
        _strip(img, y + 95, y + 190, td, ppg.t, ppg.pulse, 3 * ppg.pulse[near].std() + 1e-12,
               SENSOR_BGR, "pulse from the finger", W)  # fmt: skip
    _text(img, "not a medical device", (W - 175, H - 8), 0.45, (180, 180, 180), 1)
    return img


def load_sensor_side(session: str, start: float, end: float):
    starts = np.arange(np.ceil(start), end - config.WINDOW_S + 1e-9, config.STEP_S)
    gt = _load_gt(session, starts)
    if gt is None:
        return None
    ppg, df = gt
    return ppg, dict(zip(df.t_end, df.hr_gt_bpm.where(df.valid), strict=True))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("session", nargs="?", help="recorded session to replay")
    ap.add_argument("--source", help="camera number or stream URL instead of a session")
    ap.add_argument("--save", action="store_true", help="write a clip, no window")
    ap.add_argument("--blur", action="store_true", help="blur all but the measured skin")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    a = ap.parse_args()
    if bool(a.session) == bool(a.source):
        ap.error("give either a session to replay or --source")
    if a.save and a.source:
        ap.error("--save is for replays")

    sensor = None
    if a.session:
        video = config.DATA_RAW / a.session / "video.mp4"
        start, end = session_window(a.session)
        end = end if end is not None else float(frame_table(video)[0][-1])
        if a.seconds:
            end = min(end, start + a.seconds)
        sensor = load_sensor_side(a.session, start, end)
        frames, span = file_frames(video, start, end), (start, end)
        caption = "REPLAY of a recording, using past frames only"
    else:
        frames, span, caption = camera_frames(a.source), (0.0, 60.0), "LIVE camera"

    writer, tmp = None, None
    if a.save:
        tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    history: list[tuple[float, float]] = []
    title = "rPPG-Edge (q to quit)"
    t0, wall0, late, n = None, 0.0, 0.0, 0
    with FaceTracker() as faces:
        an = Analyser(faces)
        for frame, t, key in frames:
            if t0 is None:  # skipping to the start of a recording doesn't count
                t0, wall0 = t, time.perf_counter()
            n += 1
            r = an(frame, t, key)
            if r is not None:
                history.append((r.t, r.hr_bpm))
            if a.source:
                if a.seconds and t > a.seconds:
                    break
                span = (max(0.0, t - 60), max(60.0, t))
                history = [h for h in history if h[0] >= span[0]]
            img = draw(frame, an, t, span, history, sensor, caption, a.blur)
            if a.save:
                if writer is None:
                    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                             (img.shape[1], img.shape[0]))  # fmt: skip
                writer.write(img)
                continue
            wait = 0.0
            if a.session:  # real speed: show each frame when it is due
                wait = (t - t0) - (time.perf_counter() - wall0)
                late = max(late, -wait)
            f = min(1.0, 900 / img.shape[0])
            cv2.imshow(title, cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
            # Windows rounds short waits up to about 16 ms, which would add up to a growing delay
            pressed = cv2.waitKey(int(1e3 * wait)) if wait > 0.016 else cv2.pollKey()
            if pressed & 0xFF in (ord("q"), 27):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    if writer is not None:
        writer.release()
        out = config.VIZ_DIR / f"{a.session}_live_demo{'_blurred' if a.blur else ''}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf",
                        "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                       check=True)  # fmt: skip
        shutil.rmtree(tmp.parent, ignore_errors=True)
        print("wrote", out)
    else:
        cv2.destroyAllWindows()
        if a.session:
            print(f"{n} frames; at most {1e3 * late:.0f} ms behind real time")
    if sensor is not None:
        e = [abs(h - sensor[1][t]) for t, h in history if t in sensor[1]]
        if np.isfinite(e).any():
            print(f"mean error against the sensor: {np.nanmean(e):.1f} bpm")


if __name__ == "__main__":
    main()
