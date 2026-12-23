"""Agreement metrics on small arrays checked by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eval.metrics import agreement, bland_altman, cluster_bootstrap_mae
from eval.run_eval import paired


def test_agreement_by_hand():
    m = agreement(np.array([62, 68, 80, 96.0]), np.array([60, 70, 80, 90.0]))  # +2 -2 0 +6
    assert m["n_windows"] == 4
    assert m["mae"] == pytest.approx(2.5)
    assert m["rmse"] == pytest.approx(np.sqrt(11))
    assert m["mape"] == pytest.approx(100 * (2 / 60 + 2 / 70 + 6 / 90) / 4)
    assert m["within5_pct"] == 75 and m["max_abs_error"] == 6
    assert m["bias"] == pytest.approx(1.5)


def test_bland_altman_by_hand():
    bias, lo, hi = bland_altman(np.array([61, 63.0]), np.array([60, 60.0]))  # +1, +3: SD sqrt 2
    assert bias == pytest.approx(2)
    assert (lo, hi) == pytest.approx((2 - 1.96 * np.sqrt(2), 2 + 1.96 * np.sqrt(2)))


def test_nan_windows_are_ignored_and_constant_input_has_no_correlation():
    m = agreement(np.array([60, np.nan, 60]), np.array([61, 70, 59]))
    assert m["n_windows"] == 2 and np.isnan(m["pearson_r"])


def test_bootstrap_resamples_whole_sessions():
    df = pd.DataFrame({"session": np.repeat(["a", "b", "c", "d"], 50),
                       "abs_error": np.repeat([1.0, 1.0, 9.0, 9.0], 50)})  # fmt: skip
    lo, hi = cluster_bootstrap_mae(df)
    assert lo == pytest.approx(1) and hi == pytest.approx(9)  # by window it would be about 4.5-5.5
    assert np.isnan(cluster_bootstrap_mae(df[df.session.isin(["a", "c"])])).all()


def test_paired_drops_rejected_windows_and_adds_constant_guess():
    df = pd.DataFrame({"session": "s", "hr_gt": [70.0, 72, 74, 200],
                       "gt_valid": [True, True, True, False],
                       "hr_rppg": [71.0, 72, 70, 60]})  # fmt: skip
    v = paired(df)
    assert v.abs_error.tolist() == [1, 0, 4] and v.constant_error.tolist() == [2, 0, 2]
