"""PLAN v4 metrics with explicit near-zero handling (|y_true| >= 1 ps floor for relative errors)."""

from __future__ import annotations

import numpy as np
import pandas as pd

NEAR_ZERO_PS = 1.0


def regression_metrics_v4(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    floor_ps: float = NEAR_ZERO_PS,
) -> dict[str, float | int]:
    """Compute regression metrics with relative errors restricted to |y_true| >= floor_ps."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must have the same non-empty shape")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("metrics require finite values")

    error = y_pred - y_true
    absolute = np.abs(error)
    ss_res = np.sum(error**2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)

    abs_true = np.abs(y_true)
    rel_mask = abs_true >= floor_ps
    nz_mask = ~rel_mask

    n_total = int(y_true.size)
    n_rel = int(rel_mask.sum())
    n_near_zero = int(nz_mask.sum())

    if n_rel > 0:
        relative = absolute[rel_mask] / abs_true[rel_mask]
        p50_re = float(100.0 * np.percentile(relative, 50))
        p90_re = float(100.0 * np.percentile(relative, 90))
        p99_re = float(100.0 * np.percentile(relative, 99))
        mape = float(100.0 * relative.mean())
    else:
        p50_re = float("nan")
        p90_re = float("nan")
        p99_re = float("nan")
        mape = float("nan")

    if n_near_zero > 0:
        nz_abs = absolute[nz_mask]
        nz_mae = float(nz_abs.mean())
        nz_max = float(nz_abs.max())
    else:
        nz_mae = float("nan")
        nz_max = float("nan")

    return {
        "n": n_total,
        "MAE": float(absolute.mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "max_abs_error": float(absolute.max()),
        "n_rel": n_rel,
        "P50RE_pct": p50_re,
        "P90RE_pct": p90_re,
        "P99RE_pct": p99_re,
        "MAPE_pct": mape,
        "n_near_zero": n_near_zero,
        "near_zero_fraction": float(n_near_zero / n_total),
        "near_zero_MAE": nz_mae,
        "near_zero_max_abs_error": nz_max,
    }


def micro_macro_metrics_v4(
    frame: pd.DataFrame,
    true_col: str = "y_true",
    pred_col: str = "y_pred",
    group_col: str = "cell_base",
    floor_ps: float = NEAR_ZERO_PS,
) -> tuple[dict[str, float | int], dict[str, float | int], pd.DataFrame]:
    """Return point-weighted micro, equal-group macro, and per-group v4 metrics."""
    required = {true_col, pred_col, group_col}
    if missing := required - set(frame.columns):
        raise ValueError(f"missing metric columns: {sorted(missing)}")

    micro = regression_metrics_v4(
        frame[true_col].to_numpy(),
        frame[pred_col].to_numpy(),
        floor_ps=floor_ps,
    )
    rows = []
    for group, values in frame.groupby(group_col, sort=True, dropna=False):
        row: dict[str, object] = {group_col: group}
        row.update(
            regression_metrics_v4(
                values[true_col].to_numpy(),
                values[pred_col].to_numpy(),
                floor_ps=floor_ps,
            )
        )
        rows.append(row)

    per_group = pd.DataFrame(rows)
    exclude = {group_col, "n", "n_rel", "n_near_zero"}
    metric_names = [name for name in per_group.columns if name not in exclude]
    macro: dict[str, float | int] = {
        "n_groups": int(len(per_group)),
        "n_groups_without_rel": int((per_group["n_rel"] == 0).sum()),
    }
    macro.update({name: float(per_group[name].mean(skipna=True)) for name in metric_names})
    return micro, macro, per_group
