"""Face landmarks -> forehead / cheek polygon ROIs.

Uses the MediaPipe FaceLandmarker Tasks API (the legacy ``solutions.face_mesh`` API is no
longer shipped in mediapipe >= 1.0). Landmarks are detected on a downscaled copy of the frame;
ROI pixel statistics are taken at full resolution.

CLI (check the polygons visually before trusting them)::

    python -m rppg.roi data/raw/P01_C1_s24fe/video.mp4 --viz            # PNG snapshots
    python -m rppg.roi data/raw/P01_C1_s24fe/video.mp4 --viz --show     # live window

Snapshots go to ``data/raw/_viz/`` (gitignored, because they show faces).
"""

from __future__ import annotations

import argparse
import logging
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import config

log = logging.getLogger(__name__)

ROI_COLOURS_BGR = {  # Okabe-Ito
    "forehead": (0, 159, 230),
    "cheek_r": (178, 114, 0),
    "cheek_l": (115, 158, 0),
}


def ensure_model(path: Path = config.FACE_LANDMARKER_MODEL) -> Path:
    """Download the FaceLandmarker model (~3.6 MB, Google) on first use."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading FaceLandmarker model -> %s", path)
        urllib.request.urlretrieve(config.FACE_LANDMARKER_URL, path)
    return path


class FaceTracker:
    """Single-face landmark tracker over a video stream (VIDEO running mode)."""

    def __init__(self, max_side: int = config.LANDMARK_MAX_SIDE, model: Path | None = None):
        vision = mp.tasks.vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(ensure_model(model or config.FACE_LANDMARKER_MODEL))
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self.max_side = max_side
        self._last_ms = -1

    def close(self) -> None:
        self._lm.close()

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def detect(self, frame_bgr: np.ndarray, t_s: float) -> np.ndarray | None:
        """Return landmarks as ``(478, 2)`` float pixel coords of the full frame, or None."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = (
            frame_bgr
            if scale == 1.0
            else cv2.resize(
                frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
        )
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ts_ms = max(int(round(t_s * 1000)), self._last_ms + 1)  # must strictly increase
        self._last_ms = ts_ms
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        if not res.face_landmarks:
            return None
        pts = np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float64)
        pts[:, 0] *= w
        pts[:, 1] *= h
        return pts


def roi_polygons(
    landmarks: np.ndarray, polygons: dict[str, list[int]] | None = None
) -> dict[str, np.ndarray]:
    """Map landmark indices to integer pixel polygons, ``{name: (K, 2) int32}``."""
    polygons = polygons or config.ROI_POLYGONS
    return {name: np.round(landmarks[idx]).astype(np.int32) for name, idx in polygons.items()}


def skin_mask_ycrcb(patch_bgr: np.ndarray) -> np.ndarray:
    """Simple YCrCb skin threshold -> boolean mask."""
    ycc = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    lo_cr, hi_cr = config.SKIN_CR_RANGE
    lo_cb, hi_cb = config.SKIN_CB_RANGE
    return (cr >= lo_cr) & (cr <= hi_cr) & (cb >= lo_cb) & (cb <= hi_cb)


def polygon_sum(
    frame_bgr: np.ndarray, poly: np.ndarray, use_skin_mask: bool = False
) -> tuple[np.ndarray, int]:
    """Sum of R, G, B over pixels inside ``poly`` and the pixel count.

    Works on the polygon's bounding-box crop only, so it is cheap at 1080p. Returns
    ``(sum_rgb (3,), n_pixels)``; returning sums (not means) lets the caller build a
    pixel-weighted combined ROI exactly.
    """
    h, w = frame_bgr.shape[:2]
    x0, y0 = np.maximum(poly.min(axis=0), 0)
    x1, y1 = np.minimum(poly.max(axis=0) + 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return np.zeros(3), 0
    crop = frame_bgr[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly - [x0, y0]], 1)
    m = mask.astype(bool)
    if use_skin_mask:
        m &= skin_mask_ycrcb(crop)
    n = int(m.sum())
    if n == 0:
        return np.zeros(3), 0
    s_bgr = crop[m].sum(axis=0, dtype=np.float64)
    return s_bgr[::-1].copy(), n  # -> RGB


def draw_rois(
    frame_bgr: np.ndarray, polys: dict[str, np.ndarray], label: bool = True
) -> np.ndarray:
    out = frame_bgr.copy()
    thick = max(1, round(max(out.shape[:2]) / 500))
    for name, poly in polys.items():
        col = ROI_COLOURS_BGR.get(name, (255, 255, 255))
        cv2.polylines(out, [poly], True, col, thick, cv2.LINE_AA)
        if label:
            x, y = poly.min(axis=0)
            cv2.putText(
                out,
                name,
                (int(x), int(y) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * thick,
                col,
                thick,
                cv2.LINE_AA,
            )
    return out


def _viz(video: Path, every_s: float, show: bool, out_dir: Path, skin: bool) -> None:
    from rppg.video_io import iter_frames

    out_dir.mkdir(parents=True, exist_ok=True)
    next_t, n_miss, n = 0.0, 0, 0
    with FaceTracker() as ft:
        for frame, t in iter_frames(video):
            n += 1
            lm = ft.detect(frame, t)
            if lm is None:
                n_miss += 1
            if not show and t < next_t:
                continue
            img = frame.copy()
            if lm is not None:
                polys = roi_polygons(lm)
                img = draw_rois(img, polys)
                if skin:
                    for poly in polys.values():
                        x0, y0 = np.maximum(poly.min(axis=0), 0)
                        x1, y1 = poly.max(axis=0) + 1
                        crop = img[y0:y1, x0:x1]
                        crop[~skin_mask_ycrcb(frame[y0:y1, x0:x1])] //= 3
            else:
                cv2.putText(img, "NO FACE", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            if show:
                scale = 900 / max(img.shape[:2])
                cv2.imshow("rppg.roi --viz (q to quit)", cv2.resize(img, None, fx=scale, fy=scale))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                p = out_dir / f"{video.parent.name}_{t:06.1f}s.png"
                cv2.imwrite(str(p), img)
                log.info("wrote %s", p)
                next_t = t + every_s
    if show:
        cv2.destroyAllWindows()
    log.info("frames: %d, no face: %d (%.1f%%)", n, n_miss, 100 * n_miss / max(n, 1))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("video", type=Path)
    ap.add_argument("--viz", action="store_true", help="draw ROI polygons")
    ap.add_argument("--show", action="store_true", help="live window instead of PNG snapshots")
    ap.add_argument("--every", type=float, default=10.0, help="snapshot interval (s)")
    ap.add_argument("--skin-mask", action="store_true", help="darken non-skin pixels in ROIs")
    ap.add_argument("--out", type=Path, default=config.VIZ_DIR)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not a.viz:
        ap.error("only --viz mode is implemented; use rppg.extract for traces")
    _viz(a.video, a.every, a.show, a.out, a.skin_mask)


if __name__ == "__main__":
    main()
