"""Render an annotated copy of a session video: ROI outlines, HR readout, live pulse trace.

    python -m rppg.render test_jiad5 --video data/raw/test_jiad/video5.mp4 --start 6 --end 106

The HR shown at time t is the causally tracked estimate (``rppg.tracking``, forward filter)
for the 10 s window that *ends* at or before t, i.e. it only uses the past, like a live
monitor would (preprocessing is still done offline on the
whole recording). Output goes to ``data/raw/_viz/<session>_overlay.mp4`` - it shows the face,
so it lives under the gitignored raw-data folder and must never be committed.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

import config
from rppg.pipeline import prepare, run_method
from rppg.roi import ROI_COLOURS_BGR, FaceTracker, roi_polygons
from rppg.video_io import iter_frames

log = logging.getLogger(__name__)

BGR = {"GREEN": (115, 158, 0), "CHROM": (0, 159, 230), "POS": (178, 114, 0)}  # Okabe-Ito
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _latest(results, t: float):
    """Index of the latest window whose end <= t, or None."""
    ends = results.tracked_causal.t_start + config.WINDOW_S
    k = np.searchsorted(ends, t, side="right") - 1
    return int(k) if k >= 0 else None


def _text(img, s, org, scale, colour, thick=2):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def render(
    session: str, video: Path, start: float, end: float | None, out: Path, width: int = 720
) -> Path:
    p = prepare(session, "combined", start, end)
    res = {m: run_method(p, m) for m in config.METHODS}
    pos = res["POS"].pulse
    pos_scale = 3 * np.std(pos) + 1e-12

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    writer = None
    t_end = end if end is not None else np.inf
    with FaceTracker() as ft:
        for frame, t in iter_frames(video, start, t_end):
            h, w = frame.shape[:2]
            s = width / w
            img = cv2.resize(frame, (width, round(h * s)), interpolation=cv2.INTER_AREA)
            H, W = img.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            lm = ft.detect(frame, t)
            if lm is not None:
                for name, poly in roi_polygons(lm * s).items():
                    cv2.polylines(img, [poly], True, ROI_COLOURS_BGR[name], 2, cv2.LINE_AA)

            # --- top panel
            ov = img.copy()
            cv2.rectangle(ov, (0, 0), (W, 175), (0, 0, 0), -1)
            img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
            k = _latest(res["POS"], t)
            if k is None:
                _text(img, "measuring...", (20, 70), 1.6, (255, 255, 255), 3)
            else:
                hr = res["POS"].tracked_causal.hr_bpm[k]
                _text(img, f"{hr:5.0f} bpm", (20, 75), 2.2, (255, 255, 255), 4)
                _text(img, "POS", (W - 120, 70), 1.1, BGR["POS"], 2)
                x = 20
                for m in ("CHROM", "GREEN"):
                    hr_m = res[m].tracked_causal.hr_bpm[k]
                    _text(img, f"{m} {hr_m:.0f}", (x, 120), 0.8, BGR[m], 2)
                    x += 210
                snr = res["POS"].tracked_causal.snr_db[k]
                _text(img, f"SNR {snr:+.1f} dB", (x, 120), 0.8, (220, 220, 220), 2)
                if res["POS"].flagged[k]:
                    _text(img, "HIGH MOTION - unreliable", (20, 160), 0.8, (0, 80, 255), 2)
            _text(img, f"t = {t:5.1f} s   offline rPPG - not a medical device",
                  (20, H - 175), 0.55, (230, 230, 230), 1)  # fmt: skip

            # --- pulse strip (last 6 s of the POS pulse)
            y0, y1 = H - 160, H - 10
            ov = img.copy()
            cv2.rectangle(ov, (0, y0), (W, y1), (0, 0, 0), -1)
            img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
            sel = (p.t > t - 6) & (p.t <= t)
            if sel.sum() > 2:
                xs = (W - 20) - (t - p.t[sel]) / 6 * (W - 40)
                yc = (y0 + y1) / 2
                ys = yc - np.clip(pos[sel] / pos_scale, -1, 1) * (y1 - y0) / 2.2
                pts = np.column_stack([xs, ys]).astype(np.int32)
                cv2.polylines(img, [pts], False, BGR["POS"], 3, cv2.LINE_AA)
            _text(img, "pulse (POS)", (20, y0 + 25), 0.6, (230, 230, 230), 1)
            writer.write(img)
    if writer is None:
        raise RuntimeError("no frames rendered")
    writer.release()
    # re-encode to H.264 so it plays on phones / browsers
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf", "23",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        check=True,
    )  # fmt: skip
    shutil.rmtree(tmp.parent, ignore_errors=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("session")
    ap.add_argument("--video", type=Path, help="default: data/raw/<session>/video.mp4")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--width", type=int, default=720)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    video = a.video or config.DATA_RAW / a.session / "video.mp4"
    out = config.VIZ_DIR / f"{a.session}_overlay.mp4"
    print("wrote", render(a.session, video, a.start, a.end, out, a.width))


if __name__ == "__main__":
    main()
