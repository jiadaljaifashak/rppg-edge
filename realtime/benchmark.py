"""Time every step of the live pipeline on a recorded video.

    python -m realtime.benchmark P01_C2_s24fe [--seconds 30]

Runs the same code as ``realtime/demo.py`` at three picture sizes and writes
``results/latency.csv`` (milliseconds). Close other programs first. Decoding the phone's video and
shrinking it are timed separately, because a small camera stream would need neither.
The heart-rate step runs once a second, so it adds 1/30 of its time to an average frame.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import time
from importlib.metadata import version

import cv2
import numpy as np
import pandas as pd

import config
from realtime.demo import Analyser
from rppg.pipeline import session_window
from rppg.roi import FaceTracker
from rppg.video_io import frame_table

LONG_SIDES = (1920, 640, 320)  # 1080p as recorded, 480p, 240p
WARMUP_FRAMES = 30


def cpu_name() -> str:
    if platform.system() == "Windows":
        cmd = ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    if platform.system() == "Linux":
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def measure(session: str, long_side: int, seconds: float) -> tuple[str, dict[str, list[float]]]:
    video = config.DATA_RAW / session / "video.mp4"
    start = session_window(session)[0]
    t_all, key_all = frame_table(video)
    cap = cv2.VideoCapture(str(video))
    ms: dict[str, list[float]] = {"decode": [], "resize": []}
    with FaceTracker() as faces:
        an = Analyser(faces)
        an.times = {k: [] for k in an.times}  # keep everything, not just the last 60
        for t, key in zip(t_all, key_all, strict=True):
            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok or t > start + seconds:
                break
            if t < start:
                continue
            f = long_side / max(frame.shape[:2])
            if f < 1:
                frame = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            size = f"{frame.shape[1]}x{frame.shape[0]}"
            t2 = time.perf_counter()
            ms["decode"].append(1e3 * (t1 - t0))
            ms["resize"].append(1e3 * (t2 - t1))
            an(frame, float(t), bool(key))
    cap.release()
    ms |= an.times
    per_frame = [ms[k][WARMUP_FRAMES:] for k in ("decode", "resize", "landmarks", "colour")]
    ms = {k: v if k == "heart rate" else v[WARMUP_FRAMES:] for k, v in ms.items()}
    hr = np.median(ms["heart rate"]) / 30
    ms["average frame, camera input"] = list(np.sum(per_frame[2:], axis=0) + hr)
    ms["average frame, video file"] = list(np.sum(per_frame, axis=0) + hr)
    return size, ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session")
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    env = {
        "cpu": cpu_name(), "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(), "mediapipe": version("mediapipe"),
        "opencv": cv2.__version__,
    }  # fmt: skip
    rows = []
    for side in LONG_SIDES:
        size, ms = measure(a.session, side, a.seconds)
        for stage, v in ms.items():
            rows.append({"size": size, "stage": stage, "n": len(v),
                         "median_ms": np.median(v), "p95_ms": np.percentile(v, 95),
                         "mean_ms": np.mean(v), **env})  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / "latency.csv", index=False, float_format="%.2f",
              lineterminator="\n")  # fmt: skip
    print(env)
    print(df[["size", "stage", "n", "median_ms", "p95_ms", "mean_ms"]].round(1).to_string())


if __name__ == "__main__":
    main()
