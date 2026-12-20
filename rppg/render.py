"""Render an annotated copy of a session video: ROI outlines, HR readout, live pulse trace.

    python -m rppg.render test_jiad5 --video data/raw/test_jiad/video5.mp4 --start 6 --end 106

The HR shown at time t is the causally tracked estimate (``rppg.tracking``, forward filter)
for the 10 s window that *ends* at or before t, i.e. it only uses the past, like a live
monitor would (preprocessing is still done offline on the
whole recording). If the session has been aligned (``capture.align``), the fingertip
sensor's HR for the same window (``gt.ppg_hr``) and its pulse are shown alongside, with a
graph of both HR curves over time.

Output goes to ``data/raw/_viz/<session>_overlay.mp4`` - it shows the face, so it lives
under the gitignored raw-data folder and must never be committed.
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


SENSOR_BGR = (90, 90, 255)  # fingertip PPG: red-ish, distinct from the method colours
GRAPH_H, STRIP_H = 170, 105  # bottom panel: HR history graph + two pulse strips


def _load_gt(session: str, starts: np.ndarray):
    """Sensor HR on the camera's window grid, plus the sensor pulse; None if not aligned."""
    from gt.ppg_hr import load_uniform, windowed_gt_hr

    if not (config.DATA_DERIVED / session / "gt_ppg.npz").exists():
        return None
    up = load_uniform(session)
    return up, windowed_gt_hr(up, starts)


def _strip(img, y0, y1, t, ts, sig, scale, colour, label, W):
    """A 6 s scrolling trace of ``sig`` (sampled at ``ts``) ending at time ``t``."""
    sel = (ts > t - 6) & (ts <= t)
    if sel.sum() > 2:
        xs = (W - 20) - (t - ts[sel]) / 6 * (W - 40)
        yc = (y0 + y1) / 2
        ys = yc - np.clip(sig[sel] / scale, -1, 1) * (y1 - y0) / 2.4
        pts = np.column_stack([xs, ys]).astype(np.int32)
        cv2.polylines(img, [pts], False, colour, 3, cv2.LINE_AA)
    _text(img, label, (20, y0 + 22), 0.55, (230, 230, 230), 1)


def _hr_graph(img, y0, y1, W, t, t0, t1, series, lo=40.0, hi=180.0):
    """HR history up to time t. ``series`` = [(times, bpm, colour)], NaNs break the line."""
    x0, x1 = 60, W - 20
    vals = np.concatenate([s[1][np.isfinite(s[1])] for s in series] or [np.array([])])
    if len(vals):  # zoom to the data, at least a 30 bpm span
        lo, hi = np.floor(vals.min() / 10) * 10 - 5, np.ceil(vals.max() / 10) * 10 + 5
        if hi - lo < 30:
            mid = (hi + lo) / 2
            lo, hi = mid - 15, mid + 15
    for g in np.arange(np.ceil(lo / 10) * 10, hi, 10 if hi - lo <= 60 else 20):
        yg = int(y1 - (g - lo) / (hi - lo) * (y1 - y0))
        cv2.line(img, (x0, yg), (x1, yg), (90, 90, 90), 1)
        _text(img, f"{g:.0f}", (8, yg + 5), 0.45, (200, 200, 200), 1)
    for ts, bpm, colour in series:
        ok = (ts <= t) & np.isfinite(bpm)
        if ok.sum() < 1:
            continue
        xs = x0 + (ts[ok] - t0) / (t1 - t0) * (x1 - x0)
        ys = y1 - (np.clip(bpm[ok], lo, hi) - lo) / (hi - lo) * (y1 - y0)
        pts = np.column_stack([xs, ys]).astype(np.int32)
        cv2.polylines(img, [pts], False, colour, 3, cv2.LINE_AA)
    xn = int(x0 + (t - t0) / (t1 - t0) * (x1 - x0))
    cv2.line(img, (xn, y0), (xn, y1), (200, 200, 200), 1)


def render(
    session: str, video: Path, start: float, end: float | None, out: Path, width: int = 720
) -> Path:
    p = prepare(session, "combined", start, end)
    res = {m: run_method(p, m) for m in config.METHODS}
    pos = res["POS"].pulse
    pos_scale = 3 * np.std(pos) + 1e-12
    tc = res["POS"].tracked_causal
    win_end = tc.t_start + config.WINDOW_S
    gt = _load_gt(session, tc.t_start)
    if gt is not None:
        up, gt_df = gt
        gt_hr = gt_df.hr_gt_bpm.where(gt_df.valid).to_numpy()
        sel = (up.t >= p.t[0]) & (up.t <= p.t[-1])
        ppg_t, ppg = up.t[sel], up.pulse[sel]
        ppg_scale = 3 * np.std(ppg) + 1e-12
        log.info("sensor HR available for %d/%d windows", np.isfinite(gt_hr).sum(), len(gt_hr))
    t_first, t_last = p.t[0], p.t[-1]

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

            # --- top panel: camera vs sensor HR
            ov = img.copy()
            cv2.rectangle(ov, (0, 0), (W, 190), (0, 0, 0), -1)
            img = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
            k = _latest(res["POS"], t)
            half = W // 2
            _text(img, "CAMERA (POS)", (20, 32), 0.7, (255, 190, 110), 2)
            if gt is not None:
                _text(img, "SENSOR (finger)", (half + 20, 32), 0.7, SENSOR_BGR, 2)
            if k is None:
                _text(img, "measuring...", (20, 95), 1.2, (255, 255, 255), 3)
            else:
                hr = tc.hr_bpm[k]
                _text(img, f"{hr:.0f}", (20, 105), 2.4, (255, 255, 255), 5)
                _text(img, "bpm", (20 + 48 * len(f"{hr:.0f}") + 15, 105), 0.8, (230, 230, 230), 2)
                if gt is not None:
                    g = gt_hr[k]
                    if np.isfinite(g):
                        _text(img, f"{g:.0f}", (half + 20, 105), 2.4, (255, 255, 255), 5)
                        _text(img, "bpm", (half + 20 + 48 * len(f"{g:.0f}") + 15, 105), 0.8,
                              (230, 230, 230), 2)  # fmt: skip
                    else:
                        _text(img, "no reading", (half + 20, 95), 0.9, (200, 200, 200), 2)
                x = 20
                for m in ("CHROM", "GREEN"):
                    _text(img, f"{m} {res[m].tracked_causal.hr_bpm[k]:.0f}", (x, 145), 0.65,
                          BGR[m], 2)  # fmt: skip
                    x += 150
                if gt is not None and np.isfinite(gt_hr[k]):
                    d = hr - gt_hr[k]
                    col = (120, 220, 120) if abs(d) <= 5 else (0, 160, 255)
                    _text(img, f"diff {d:+.1f} bpm", (half + 20, 145), 0.65, col, 2)
                _text(img, f"SNR {tc.snr_db[k]:+.1f} dB", (20, 178), 0.55, (210, 210, 210), 1)
                if res["POS"].flagged[k]:
                    _text(img, "HIGH MOTION - unreliable", (half + 20, 178), 0.6, (0, 80, 255), 2)

            # --- bottom panel: HR history graph + camera and sensor pulse strips
            n_strips = 2 if gt is not None else 1
            y_top = H - GRAPH_H - n_strips * STRIP_H - 30
            ov = img.copy()
            cv2.rectangle(ov, (0, y_top), (W, H), (0, 0, 0), -1)
            img = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
            _text(img, f"t = {t:5.1f} s   heart rate over time (10 s windows)",
                  (20, y_top + 20), 0.5, (230, 230, 230), 1)  # fmt: skip
            series = [(win_end, tc.hr_bpm, BGR["POS"])]
            if gt is not None:
                series.insert(0, (win_end, gt_hr, SENSOR_BGR))
            _hr_graph(img, y_top + 30, y_top + 30 + GRAPH_H - 10, W, t, t_first, t_last, series)
            ys = y_top + 30 + GRAPH_H
            _strip(img, ys, ys + STRIP_H, t, p.t, pos, pos_scale, BGR["POS"],
                   "camera pulse (face, POS)", W)  # fmt: skip
            if gt is not None:
                _strip(img, ys + STRIP_H, ys + 2 * STRIP_H, t, ppg_t, ppg, ppg_scale,
                       SENSOR_BGR, "sensor pulse (fingertip PPG)", W)  # fmt: skip
            _text(img, "offline rPPG - not a medical device", (W - 330, H - 8), 0.45,
                  (180, 180, 180), 1)  # fmt: skip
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
