"""Video -> per-ROI mean RGB traces (+ true timestamps) -> ``rgb_traces.npz``.

This is the privacy boundary of the project: the output contains only a few numbers per
frame (spatial colour means), never images, so it can be committed and shared.

    python -m rppg.extract P01_C1_s24fe   # data/raw/<id>/video.mp4 -> data/derived/<id>/
    python -m rppg.extract --video clip.mp4 --out traces.npz
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

import config
from rppg.roi import FaceTracker, polygon_sum, roi_polygons
from rppg.video_io import frame_table, iter_frames, timing_report

log = logging.getLogger(__name__)

# Rigid-ish landmarks: nose bridge, nose tip, outer eye corners.
_HEAD_IDX = [168, 6, 1, 33, 263]


def head_pose(lm: np.ndarray | None) -> np.ndarray:
    """Head centre (x, y) and scale (outer eye-corner distance), px; NaN if no face."""
    if lm is None:
        return np.full(3, np.nan)
    c = lm[_HEAD_IDX].mean(axis=0)
    return np.array([c[0], c[1], float(np.linalg.norm(lm[263] - lm[33]))])


def extract_traces(
    video: Path,
    use_skin_mask: bool = False,
    start_s: float = 0.0,
    end_s: float | None = None,
    progress_every: int = 300,
) -> dict[str, np.ndarray]:
    """Run landmarks + ROI means over a video.

    Returns a dict ready for ``np.savez``:
      ``t`` (N,), ``rgb`` (N, n_roi + 1, 3) with the pixel-weighted combined ROI last,
      ``n_pix`` (N, n_roi + 1), ``roi_names`` (n_roi + 1,), ``missing`` (N,) bool,
      ``keyframe`` (N,) bool (encoder keyframes, for ``rppg.compression``),
      ``head`` (N, 3): head centre x, y and inter-ocular distance in pixels (motion only;
      not enough to reconstruct a face).
    Frames without a face get NaN.
    """
    names = list(config.ROI_NAMES)
    n_roi = len(names)
    ts, rows, npix, missing, heads = [], [], [], [], []
    t0 = time.perf_counter()
    with FaceTracker() as ft:
        for i, (frame, t) in enumerate(iter_frames(video, start_s, end_s)):
            lm = ft.detect(frame, t)
            row = np.full((n_roi + 1, 3), np.nan)
            cnt = np.zeros(n_roi + 1, dtype=np.int64)
            heads.append(head_pose(lm))
            if lm is not None:
                polys = roi_polygons(lm)
                tot_s, tot_n = np.zeros(3), 0
                for k, name in enumerate(names):
                    s, n = polygon_sum(frame, polys[name], use_skin_mask)
                    if n > 0:
                        row[k] = s / n
                        cnt[k] = n
                        tot_s += s
                        tot_n += n
                if tot_n > 0:
                    row[n_roi] = tot_s / tot_n
                    cnt[n_roi] = tot_n
            ts.append(t)
            rows.append(row)
            npix.append(cnt)
            missing.append(lm is None)
            if progress_every and (i + 1) % progress_every == 0:
                el = time.perf_counter() - t0
                log.info("frame %d (t=%.1fs) %.1f fps", i + 1, t, (i + 1) / el)
    t_arr = np.asarray(ts)
    miss = np.asarray(missing)
    t_all, key_all = frame_table(video)
    keyframe = key_all[np.clip(np.searchsorted(t_all, t_arr - 1e-6), 0, len(t_all) - 1)]
    log.info(
        "%d frames, %d without face (%.1f%%), %.1fs elapsed",
        len(t_arr),
        miss.sum(),
        100 * miss.mean() if len(miss) else 0,
        time.perf_counter() - t0,
    )
    return {
        "t": t_arr,
        "rgb": np.asarray(rows),
        "n_pix": np.asarray(npix),
        "roi_names": np.asarray([*names, "combined"]),
        "missing": miss,
        "keyframe": keyframe,
        "head": np.asarray(heads),
        "skin_mask": np.asarray(use_skin_mask),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("session", nargs="?", help="session id, e.g. P01_C1_s24fe")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--skin-mask", action="store_true")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if a.session:
        video = a.video or config.DATA_RAW / a.session / "video.mp4"
        out = a.out or config.DATA_DERIVED / a.session / "rgb_traces.npz"
    elif a.video and a.out:
        video, out = a.video, a.out
    else:
        ap.error("give a session id, or both --video and --out")

    log.info("timing: %s", timing_report(frame_table(video)[0]))
    res = extract_traces(video, a.skin_mask, a.start, a.end)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
