"""Session-level rPPG pipeline on saved traces (no video needed).

traces.npz -> NaN fill -> keyframe-artefact removal -> trim -> uniform resample
           -> motion regression -> method -> band-pass -> windowed HR (+ SNR, motion flag)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config
from rppg.compression import remove_keyframe_artifact
from rppg.hr import HRSeries, bandpass, interp_nans, resample_uniform, windowed_hr
from rppg.methods import apply_method
from rppg.motion import head_speed, motion_references, regress_motion, window_motion
from rppg.tracking import tracked_hr


@dataclass
class Prepared:
    t: np.ndarray  # uniform grid (s)
    rgb: np.ndarray  # (M, 3) preprocessed RGB on the uniform grid
    fs: float
    t_frames: np.ndarray  # original frame times inside [start, end]
    speed: np.ndarray  # head speed per frame (face-sizes/s), NaN if unavailable
    n_missing: int


def traces_path(session: str) -> Path:
    return config.DATA_DERIVED / session / "rgb_traces.npz"


def session_window(session: str) -> tuple[float, float | None]:
    """The part between the sync flashes, as stored by ``capture.align``; else everything."""
    p = config.DATA_DERIVED / session / "meta.json"
    w = json.loads(p.read_text()).get("analysis_window") if p.exists() else None
    return (w[0], w[1]) if w else (0.0, None)


def prepare(
    session: str,
    roi: str = "combined",
    start: float = 0.0,
    end: float | None = None,
    kf_fix: bool = config.KF_FIX,
    motion_fix: bool = config.MOTION_FIX,
    fs: float = config.FS_RPPG,
) -> Prepared:
    d = np.load(traces_path(session))
    names = list(d["roi_names"])
    t = d["t"]
    rgb = interp_nans(d["rgb"][:, names.index(roi)], t)
    if kf_fix and "keyframe" in d:
        rgb = remove_keyframe_artifact(rgb, d["keyframe"])
    m = (t >= start) & (t <= (end if end is not None else np.inf))
    tu, xu = resample_uniform(t[m], rgb[m], fs)
    speed = np.full(m.sum(), np.nan)
    if "head" in d and np.isfinite(d["head"]).any():
        head = d["head"]
        speed = head_speed(head, t)[m]
        if motion_fix:
            refs = motion_references(head, t)
            _, ru = resample_uniform(t[m], refs[m], fs)
            xu = regress_motion(xu, ru, fs)
    return Prepared(tu, xu, fs, t[m], speed, int(d["missing"][m].sum()))


@dataclass
class MethodResult:
    pulse: np.ndarray
    hr: HRSeries  # independent per-window spectral peak
    tracked: HRSeries  # Viterbi-tracked, offline (uses future windows)
    tracked_causal: HRSeries  # Viterbi forward filter, past only (as in a live demo)
    motion: np.ndarray  # 95th pct head speed per window
    flagged: np.ndarray  # bool per window: motion above threshold


def run_method(p: Prepared, method: str) -> MethodResult:
    pulse = bandpass(apply_method(method, p.rgb, p.fs), p.fs)
    hr = windowed_hr(p.t, pulse, p.fs)
    trk = tracked_hr(p.t, pulse, p.fs, causal=False, starts=hr.t_start)
    trk_c = tracked_hr(p.t, pulse, p.fs, causal=True, starts=hr.t_start)
    mot = window_motion(p.t_frames, p.speed, hr.t_start)
    flagged = np.nan_to_num(mot, nan=0.0) > config.MOTION_MAX_SPEED
    return MethodResult(pulse, hr, trk, trk_c, mot, flagged)


def windows_table(p: Prepared, session: str, roi: str) -> pd.DataFrame:
    """Long-format per-window readings for every method (one row per window x method)."""
    rows = []
    for method in config.METHODS:
        r = run_method(p, method)
        rows.append(
            pd.DataFrame(
                {
                    "session": session,
                    "roi": roi,
                    "method": method,
                    "t_start": r.hr.t_start,
                    "t_end": r.hr.t_start + config.WINDOW_S,
                    "hr_bpm": np.round(r.hr.hr_bpm, 2),
                    "snr_db": np.round(r.hr.snr_db, 2),
                    "hr_tracked_bpm": np.round(r.tracked.hr_bpm, 2),
                    "hr_tracked_causal_bpm": np.round(r.tracked_causal.hr_bpm, 2),
                    "snr_tracked_db": np.round(r.tracked.snr_db, 2),
                    "head_speed_p95": np.round(r.motion, 4),
                    "high_motion": r.flagged,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)
