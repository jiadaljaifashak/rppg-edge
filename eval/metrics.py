"""Agreement between camera and sensor heart rate (spec section 7.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def errors(est: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Signed error est - ref, using only pairs where both are finite."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    return est[ok] - ref[ok]


def bland_altman(est: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """Bias and 95 % limits of agreement: mean +- 1.96 SD of the differences."""
    e = errors(est, ref)
    if len(e) < 2:
        return float("nan"), float("nan"), float("nan")
    bias, sd = float(e.mean()), float(e.std(ddof=1))
    return bias, bias - 1.96 * sd, bias + 1.96 * sd


def pearson_r(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    if ok.sum() < 3 or est[ok].std() == 0 or ref[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(est[ok], ref[ok])[0, 1])


def agreement(est: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """All agreement metrics for paired windows."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    e = est[ok] - ref[ok]
    if len(e) == 0:
        raise ValueError("no paired windows")
    bias, lo, hi = bland_altman(est, ref)
    return {
        "n_windows": int(len(e)),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e**2).mean())),
        "mape": float(100 * np.mean(np.abs(e) / ref[ok])),
        "within5_pct": float(100 * np.mean(np.abs(e) <= 5)),
        "max_abs_error": float(np.abs(e).max()),
        "pearson_r": pearson_r(est, ref),
        "bias": bias,
        "loa_low": lo,
        "loa_high": hi,
    }


def cluster_bootstrap_mae(
    df: pd.DataFrame, cluster: str = "session", n: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95 % percentile interval of the pooled MAE, resampling whole clusters.

    Windows overlap by 9 s, so they must not be resampled one by one. NaN with fewer than
    3 clusters: an interval from one or two clusters would be meaningless.
    """
    g = df.abs_error.groupby(df[cluster]).agg(["sum", "count"])
    if len(g) < 3:
        return float("nan"), float("nan")
    pick = np.random.default_rng(seed).integers(0, len(g), size=(n, len(g)))
    mae = g["sum"].to_numpy()[pick].sum(1) / g["count"].to_numpy()[pick].sum(1)
    lo, hi = np.percentile(mae, [2.5, 97.5])
    return float(lo), float(hi)
