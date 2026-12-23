"""Evaluate every session: saved traces -> tables in ``results/`` (no video needed).

    python -m eval.run_eval

Reads ``data/derived/P*/`` only and recomputes everything from the RGB traces and the aligned
sensor signal. The early ``test_*`` recordings are left out: the pipeline was developed on them.

Outputs (heart rates and errors in bpm):
  windows.csv      one row per window x method x ROI, including rejected sensor windows
  sessions.csv     agreement per session and method (combined ROI)
  summary.csv      agreement per group (all, participant, condition, ...) and method
  estimators.csv   what tracking adds: offline (main) / causal (tracker sees the past
                   only) / live (every step sees the past only) / independent windows
  roi.csv          forehead and cheeks separately
  sync.csv         LED sync quality and rejected sensor windows per session

``hr_rppg`` is the offline tracked heart rate (``rppg/tracking.py``), the main result.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config
from capture.session_meta import parse_session_id
from eval.metrics import agreement, cluster_bootstrap_mae
from gt.ppg_hr import load_uniform, windowed_gt_hr
from realtime.live import run_on_traces
from rppg.hr import bandpass
from rppg.pipeline import prepare, session_window, windows_table

ROIS = ("combined", *config.ROI_NAMES)
ESTIMATORS = {
    "hr_rppg": "tracked_offline",
    "hr_causal": "tracked_causal",
    "hr_live": "live",
    "hr_window": "independent",
}
PULSE_TOL_HZ = 0.12  # search range around the sensor HR for the pulse strength


def sessions() -> list[str]:
    return sorted(p.parent.name for p in config.DATA_DERIVED.glob("P*/rgb_traces.npz"))


def pulse_strength(session: str, gt: pd.DataFrame) -> float:
    """Median amplitude of the green channel at the sensor's heart rate, in % of its mean.

    It uses the sensor, so it describes the recording; it is not available to a camera alone.
    Noise at the same frequency is included, so it is an upper bound for weak pulses.
    """
    p = prepare(session, "combined", *session_window(session))
    g = p.rgb[:, 1]
    x = bandpass(g / g.mean() - 1, p.fs)
    n = int(config.WINDOW_S * p.fs)
    win = np.hanning(n)
    out = []
    for s, hr in zip(gt.t_start, gt.hr_gt, strict=True):
        i = int(np.searchsorted(p.t, s - 0.5 / p.fs))
        seg = x[i : i + n]
        if len(seg) < n or not np.isfinite(hr):
            continue
        f = np.fft.rfftfreq(8 * n, 1 / p.fs)
        a = 2 * np.abs(np.fft.rfft(seg * win, 8 * n)) / win.sum()
        out.append(a[np.abs(f - hr / 60) <= PULSE_TOL_HZ].max())
    return float(100 * np.median(out))


def evaluate_session(session: str) -> tuple[pd.DataFrame, dict]:
    ids = parse_session_id(session)
    meta = json.loads((config.DATA_DERIVED / session / "meta.json").read_text())
    if not meta.get("analysis_window"):
        raise RuntimeError(f"{session}: no analysis_window in meta.json; run capture.align")
    start, end = session_window(session)
    est = pd.concat(
        [windows_table(prepare(session, roi, start, end), session, roi) for roi in ROIS]
    )
    est = est.rename(columns={"hr_tracked_bpm": "hr_rppg", "hr_tracked_causal_bpm": "hr_causal",
                              "hr_bpm": "hr_window", "snr_tracked_db": "snr"})  # fmt: skip
    readings = run_on_traces(session, start, end)
    live = pd.DataFrame(
        {"t_start": [r.t - config.WINDOW_S for r in readings],
         "hr_live": [r.hr_bpm for r in readings], "roi": "combined", "method": "POS"}
    )  # fmt: skip
    est = est.merge(live, on=["t_start", "roi", "method"], how="left", validate="1:1")
    gt = windowed_gt_hr(load_uniform(session), np.unique(est.t_start))
    gt = gt.rename(columns={"hr_gt_bpm": "hr_gt", "valid": "gt_valid", "reason": "gt_reason"})
    df = est.merge(gt[["t_start", "hr_gt", "gt_valid", "gt_reason"]], on="t_start", validate="m:1")
    time = ids["time_of_day"] or "day"
    df.insert(1, "participant", ids["participant"])
    df.insert(2, "condition", ids["condition"])
    df.insert(3, "time_of_day", time)
    df.insert(4, "device", ids["device"])
    ok = gt[gt.gt_valid]
    sync = meta["sync"]
    info = {
        "session": session,
        "flashes_matched": f"{sync['n_matched']}/{sync['n_sync']}",
        "sync_residual_ms": 1e3 * sync["residual_rms_s"],
        "drift_ppm": sync["drift_ppm"],
        "windows": len(gt),
        "windows_rejected": int((~gt.gt_valid).sum()),
        "hr_gt_min": ok.hr_gt.min(),
        "hr_gt_median": ok.hr_gt.median(),
        "hr_gt_max": ok.hr_gt.max(),
        "pulse_strength_pct": pulse_strength(session, ok),
    }
    return df[["session", "participant", "condition", "time_of_day", "device", "roi", "method",
               "t_start", "hr_gt", "gt_valid", "gt_reason", *ESTIMATORS, "snr",
               "head_speed_p95"]], info  # fmt: skip


def paired(df: pd.DataFrame, column: str = "hr_rppg") -> pd.DataFrame:
    """Windows with a trustworthy sensor HR, plus the error and a constant-guess reference.

    ``constant_error``: error of always answering the session's own median sensor HR. It knows
    the right level, which no camera does, so it shows how little a steady HR proves.
    """
    v = df[df.gt_valid].copy()
    v["abs_error"] = (v[column] - v.hr_gt).abs()
    v["constant_error"] = (v.hr_gt - v.groupby("session").hr_gt.transform("median")).abs()
    return v


def _row(g: pd.DataFrame, column: str = "hr_rppg") -> dict:
    m = agreement(g[column], g.hr_gt)
    lo, hi = cluster_bootstrap_mae(g)
    return {"n_sessions": g.session.nunique(), "n_windows": m.pop("n_windows"),
            "mae": m.pop("mae"), "mae_ci_low": lo, "mae_ci_high": hi, **m,
            "constant_guess_mae": g.constant_error.mean()}  # fmt: skip


def summarise(v: pd.DataFrame) -> pd.DataFrame:
    """``v``: paired windows of the combined ROI."""
    groupings: dict[str, list[str]] = {
        "all": [],
        "participant": ["participant"],
        "condition": ["condition"],
        "participant x time": ["participant", "time_of_day"],
        "participant x condition": ["participant", "condition"],
    }
    rows = []
    for name, keys in groupings.items():
        for method in config.METHODS:
            vm = v[v.method == method]
            groups = vm.groupby(keys) if keys else [((), vm)]
            for key, g in groups:
                rows.append({"grouping": name, "group": " ".join(key) or "all",
                             "method": method, **_row(g)})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    names = sessions()
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        results = list(ex.map(evaluate_session, names))
    windows = pd.concat([r[0] for r in results], ignore_index=True)
    v = paired(windows)
    comb = v[v.roi == "combined"]

    keys = ["session", "participant", "condition", "time_of_day", "device", "method"]
    per_session = pd.DataFrame(
        [dict(zip(keys, k, strict=True)) | _row(g) for k, g in comb.groupby(keys)]
    ).drop(columns=["n_sessions", "mae_ci_low", "mae_ci_high"])

    est_rows = []
    for col, label in ESTIMATORS.items():
        vc = paired(windows[windows.roi == "combined"], col)
        for (who, method), g in vc.groupby(["participant", "method"]):
            if col == "hr_live" and method != "POS":
                continue  # the live version runs POS only
            est_rows.append({"estimator": label, "participant": who, "method": method,
                             **_row(g, col)})  # fmt: skip
    roi_rows = [
        {"roi": roi, "participant": who, "method": method, **_row(g)}
        for (roi, who, method), g in v.groupby(["roi", "participant", "method"])
    ]
    tables = {
        "windows": windows,
        "sessions": per_session,
        "summary": summarise(comb),
        "estimators": pd.DataFrame(est_rows),
        "roi": pd.DataFrame(roi_rows),
        "sync": pd.DataFrame([r[1] for r in results]),
    }
    config.RESULTS.mkdir(exist_ok=True)
    for name, t in tables.items():
        t.to_csv(config.RESULTS / f"{name}.csv", index=False, float_format="%.3f",
                 lineterminator="\n")  # fmt: skip
    s = tables["summary"]
    print(f"{len(names)} sessions, {len(comb) // len(config.METHODS)} valid windows")
    print(s[s.grouping.isin(["all", "participant", "participant x time"])][
        ["group", "method", "n_sessions", "mae", "mae_ci_low", "mae_ci_high", "rmse",
         "within5_pct", "pearson_r", "constant_guess_mae"]
    ].round(2).to_string(index=False))  # fmt: skip


if __name__ == "__main__":
    main()
