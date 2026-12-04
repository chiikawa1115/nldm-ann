"""Tests for PLAN v4 near-zero-aware metrics (src/plan_v4_metrics.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from plan_v4_metrics import NEAR_ZERO_PS, micro_macro_metrics_v4, regression_metrics_v4


def test_known_hand_calculated_values() -> None:
    y_true = np.array([0.5, 2.0, 4.0])
    y_pred = np.array([1.5, 2.2, 3.0])
    m = regression_metrics_v4(y_true, y_pred)

    assert NEAR_ZERO_PS == 1.0
    assert "sMAPE_pct" not in m
    assert m["n"] == 3
    assert m["MAE"] == pytest.approx((1.0 + 0.2 + 1.0) / 3.0)
    assert m["RMSE"] == pytest.approx(math.sqrt((1.0 + 0.04 + 1.0) / 3.0))
    assert m["max_abs_error"] == pytest.approx(1.0)
    assert m["n_rel"] == 2
    assert m["n_near_zero"] == 1
    assert m["near_zero_fraction"] == pytest.approx(1.0 / 3.0)
    assert m["near_zero_MAE"] == pytest.approx(1.0)
    assert m["near_zero_max_abs_error"] == pytest.approx(1.0)

    expected_rel = np.array([0.2 / 2.0, 1.0 / 4.0])  # [0.1, 0.25]
    assert m["P50RE_pct"] == pytest.approx(100.0 * np.percentile(expected_rel, 50))
    assert m["P90RE_pct"] == pytest.approx(100.0 * np.percentile(expected_rel, 90))
    assert m["P99RE_pct"] == pytest.approx(100.0 * np.percentile(expected_rel, 99))
    assert m["MAPE_pct"] == pytest.approx(100.0 * expected_rel.mean())


def test_negative_y_true_near_zero_and_non_negative_re() -> None:
    y_true = np.array([-0.3, -2.0, 5.0])
    y_pred = np.array([0.2, -1.5, 5.5])
    m = regression_metrics_v4(y_true, y_pred)

    assert m["n_near_zero"] == 1
    assert m["near_zero_MAE"] == pytest.approx(0.5)
    assert m["n_rel"] == 2
    # Relative errors: |-1.5 - (-2.0)| / |-2.0| = 0.25, |5.5 - 5.0| / |5.0| = 0.10
    assert m["P50RE_pct"] >= 0.0
    assert m["P90RE_pct"] >= 0.0
    assert m["P99RE_pct"] >= 0.0
    assert m["MAPE_pct"] == pytest.approx(17.5)


def test_all_near_zero_returns_nan_relative_errors_without_crash() -> None:
    y_true = np.array([-0.5, 0.0, 0.99])
    y_pred = np.array([0.0, 0.1, 1.0])
    m = regression_metrics_v4(y_true, y_pred)

    assert m["n"] == 3
    assert m["n_rel"] == 0
    assert m["n_near_zero"] == 3
    assert m["near_zero_fraction"] == pytest.approx(1.0)
    assert math.isnan(m["P50RE_pct"])
    assert math.isnan(m["P90RE_pct"])
    assert math.isnan(m["P99RE_pct"])
    assert math.isnan(m["MAPE_pct"])
    assert math.isfinite(m["near_zero_MAE"])
    assert math.isfinite(m["near_zero_max_abs_error"])


def test_no_near_zero_returns_nan_near_zero_errors() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.2, 2.7])
    m = regression_metrics_v4(y_true, y_pred)

    assert m["n_near_zero"] == 0
    assert m["near_zero_fraction"] == 0.0
    assert math.isnan(m["near_zero_MAE"])
    assert math.isnan(m["near_zero_max_abs_error"])
    assert m["n_rel"] == 3


def test_macro_n_groups_without_rel_and_count_columns_excluded() -> None:
    frame = pd.DataFrame(
        {
            "cell_base": ["A", "A", "B", "B", "C", "C"],
            "y_true": [0.2, -0.4, 2.0, 4.0, 0.1, 0.5],
            "y_pred": [0.3, -0.2, 2.2, 3.6, 0.2, 0.6],
        }
    )
    micro, macro, per_group = micro_macro_metrics_v4(frame)

    assert micro["n"] == 6
    assert micro["n_rel"] == 2
    assert micro["n_near_zero"] == 4
    assert len(per_group) == 3
    assert macro["n_groups"] == 3
    assert macro["n_groups_without_rel"] == 2
    for count_col in ("n", "n_rel", "n_near_zero", "cell_base"):
        assert count_col not in macro
    # Group B has relative errors [0.1, 0.1] -> MAPE_pct = 10.0; groups A, C are NaN -> skipna mean = 10.0
    assert macro["MAPE_pct"] == pytest.approx(10.0)


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError):
        regression_metrics_v4(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        regression_metrics_v4(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        regression_metrics_v4(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        regression_metrics_v4(np.array([1.0, 2.0]), np.array([1.0, np.inf]))
    with pytest.raises(ValueError):
        micro_macro_metrics_v4(pd.DataFrame({"y_true": [1.0], "y_pred": [1.0]}))
