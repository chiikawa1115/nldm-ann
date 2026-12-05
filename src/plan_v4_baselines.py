"""PLAN v4 M1 baselines: LUT, Ridge-log, LightGBM, VT ratio scaling, size scaling.

Every function works on the feature-cache index (one row per table point, columns
TABLE_KEY + slew, load, family, topology_type, size) plus the target vector, so M1
never loads the full parquet. Locked rules are in EXPERIMENT_PLAN.md (共用規範,
Block 1, Block 2) and in docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md section 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

from plan_v4_data import TABLE_KEY
from plan_v4_metrics import NEAR_ZERO_PS, micro_macro_metrics_v4
from plan_v4_splits import _mix64

VALIDATE_SALT = 0x5641_4C49_4441_5445  # "VALIDATE", same salt as validation_table_mask
MATCH_DECIMALS = 9
# Point key shared by E2 reference matching and k_vt (EXPERIMENT_PLAN Block 2); vt_class is
# the axis being matched across, so it is not part of the key.
POINT_KEY = ["cell_base", "corner", "output_pin", "related_pin", "timing_sense", "timing_type",
             "when", "table_type", "slew", "load"]
# E3 size scaling: the same grid position across sizes of one type (cell_base replaced by size;
# slew/load replaced by their index within the table, see size_scaling_predict).
SIZE_KEY = ["vt_class", "corner", "output_pin", "related_pin", "timing_sense", "timing_type",
            "when", "table_type", "slew_idx", "load_idx"]
LOG_CLIP = float(np.log1p(1e5))  # |prediction| <= 100 ns after inverse signed_log


# ----------------------------------------------------------------------------- helpers

def signed_log(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return np.sign(y) * np.log1p(np.abs(y))


def inverse_signed_log(u: np.ndarray) -> tuple[np.ndarray, int]:
    """Inverse of signed_log; |u| is clipped to LOG_CLIP so the result stays finite."""
    u = np.asarray(u, dtype=np.float64)
    clipped = int(np.sum(np.abs(u) > LOG_CLIP))
    u = np.clip(u, -LOG_CLIP, LOG_CLIP)
    return np.sign(u) * np.expm1(np.abs(u)), clipped


def key_hash(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """uint64 hash of key columns; floats rounded to MATCH_DECIMALS first."""
    part = frame[columns].copy()
    for col in ("slew", "load"):
        if col in part:
            part[col] = np.round(part[col].to_numpy(dtype=np.float64), MATCH_DECIMALS) + 0.0
    return pd.util.hash_pandas_object(part, index=False).to_numpy(dtype=np.uint64)


def macro_mae(cells: np.ndarray, abs_err: np.ndarray) -> float:
    """Mean over cell_base of per-cell MAE (the selection metric for every M1 method)."""
    codes, _ = pd.factorize(cells)
    sums = np.bincount(codes, weights=abs_err)
    counts = np.bincount(codes)
    return float(np.mean(sums / counts))


# ----------------------------------------------------------------------------- validation floor

def apply_type_validation_floor(index: pd.DataFrame, split: np.ndarray,
                                seed: int) -> tuple[np.ndarray, list[str]]:
    """EXPERIMENT_PLAN 共用規範「小 type 的 validation 保底」.

    A topology type without any validation row gets the training table with the smallest
    mix64(hash(TABLE_KEY) ^ seed ^ VALIDATE salt); that table's train rows become validation
    (its test rows stay test). Returns the new split and the list of floored types.
    """
    split = split.copy()
    types = index["topology_type"].to_numpy()
    has_val = pd.Series(split == "validation").groupby(types).any()
    missing = has_val.index[~has_val.to_numpy()].tolist()
    for topology in missing:
        rows = np.flatnonzero((types == topology) & (split == "train"))
        if rows.size == 0:
            raise ValueError(f"type {topology} has no training rows for the validation floor")
        identity = pd.util.hash_pandas_object(index.iloc[rows][TABLE_KEY], index=False)
        hashes = _mix64(identity.to_numpy(dtype=np.uint64) ^ np.uint64(seed)
                        ^ np.uint64(VALIDATE_SALT))
        split[rows[hashes == hashes.min()]] = "validation"
    return split, missing


# ----------------------------------------------------------------------------- M1-01 LUT

def lut_predict_table(slew: np.ndarray, load: np.ndarray, value: np.ndarray,
                      known: np.ndarray, log_axes: bool = False,
                      k_extrap: int = 4) -> tuple[np.ndarray, int]:
    """Predict the unknown points of one table from its known points.

    Piecewise-linear interpolation on the Delaunay triangulation of the known points (an
    E1 table keeps a scattered ~half of its 7x7 grid, so a full-grid bilinear lookup is
    not defined). Axes are min-max scaled over the whole table index (raw values, or log
    values when `log_axes`). Points outside the convex hull use a least-squares plane on
    the `k_extrap` nearest known points, widened until they are not collinear (linear
    extrapolation, as STA tools do).
    Returns (predictions for ~known, number of extrapolated points).
    """
    s = np.log(slew) if log_axes else np.asarray(slew, dtype=np.float64)
    c = np.log(load) if log_axes else np.asarray(load, dtype=np.float64)
    pts = np.column_stack([(s - s.min()) / max(np.ptp(s), 1e-300),
                           (c - c.min()) / max(np.ptp(c), 1e-300)])
    kp, kv, query = pts[known], np.asarray(value, dtype=np.float64)[known], pts[~known]
    if query.shape[0] == 0:
        return np.empty(0), 0
    tri = Delaunay(kp)
    simplex = tri.find_simplex(query)
    out = np.empty(query.shape[0])
    inside = simplex >= 0
    if inside.any():
        trans = tri.transform[simplex[inside]]
        bary2 = np.einsum("ijk,ik->ij", trans[:, :2, :], query[inside] - trans[:, 2, :])
        bary = np.column_stack([bary2, 1.0 - bary2.sum(axis=1)])
        out[inside] = np.sum(bary * kv[tri.simplices[simplex[inside]]], axis=1)
    if (~inside).any():
        _, order = cKDTree(kp).query(query[~inside], k=kp.shape[0])
        order = np.atleast_2d(order)
        for j, (q, ranked) in enumerate(zip(query[~inside], order)):
            # nearest k_extrap points, widened until they span a plane (not all collinear)
            for k in range(min(k_extrap, len(ranked)), len(ranked) + 1):
                d = kp[ranked[1:k]] - kp[ranked[0]]
                if np.abs(d[:, 0, None] * d[None, :, 1] - d[:, 1, None] * d[None, :, 0]).max() > 1e-9:
                    break
            design = np.column_stack([np.ones(k), kp[ranked[:k]]])
            coef, *_ = np.linalg.lstsq(design, kv[ranked[:k]], rcond=None)
            out[np.flatnonzero(~inside)[j]] = coef[0] + coef[1:] @ q
    return out, int((~inside).sum())


def lut_predict_all(index: pd.DataFrame, y: np.ndarray, test: np.ndarray,
                    log_axes: bool = False) -> tuple[np.ndarray, int]:
    """LUT predictions for every test row; known points = every non-test point of the table
    (train and validation alike: a LUT has nothing to tune)."""
    codes = pd.factorize(pd.MultiIndex.from_frame(index[TABLE_KEY]))[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    slew = index["slew"].to_numpy(dtype=np.float64)
    load = index["load"].to_numpy(dtype=np.float64)
    pred = np.full(len(index), np.nan)
    n_extrap = 0
    for rows in np.split(order, bounds):
        known = ~test[rows]
        if known.all():
            continue
        if known.sum() < 3:
            raise ValueError("LUT table with fewer than 3 known points")
        values, extrap = lut_predict_table(slew[rows], load[rows], y[rows], known, log_axes)
        pred[rows[~known]] = values
        n_extrap += extrap
    return pred, n_extrap


# ----------------------------------------------------------------------------- M1-02 Ridge-log

LOG_TERMS = ("log_slew", "log_load")
RIDGE_ALPHAS = tuple(10.0 ** np.arange(-8, 2))  # per-sample penalty on standardized columns


def ridge_design(x: np.ndarray, names: list[str], kind: str) -> tuple[np.ndarray, list[str]]:
    """'linear': the selected columns. 'quad': adds log_slew^2, log_load^2, log_slew*log_load
    and the product of every other column with each of those 5 log terms, so each arc /
    VT / corner condition gets its own quadratic surface in (log_slew, log_load)."""
    x = np.asarray(x, dtype=np.float64)
    if kind == "linear":
        return x, list(names)
    if kind != "quad":
        raise ValueError(kind)
    i_s, i_l = names.index(LOG_TERMS[0]), names.index(LOG_TERMS[1])
    ls, ll = x[:, i_s], x[:, i_l]
    logs = np.column_stack([ls, ll, ls * ls, ll * ll, ls * ll])
    log_names = ["log_slew", "log_load", "log_slew^2", "log_load^2", "log_slew*log_load"]
    other_idx = [i for i in range(len(names)) if i not in (i_s, i_l)]
    other = x[:, other_idx]
    inter = (other[:, :, None] * logs[:, None, :]).reshape(len(x), -1)
    inter_names = [f"{names[i]}*{t}" for i in other_idx for t in log_names]
    return (np.hstack([other, logs, inter]),
            [names[i] for i in other_idx] + log_names + inter_names)


class RidgeFit:
    """Ridge on standardized columns (fit rows only; zero-variance columns dropped), solved for
    every alpha at once. The spectrum comes from an SVD of the R factor of a chunked QR of Z
    (Z = QR, so singular values are those of Z, without squaring the condition number as an
    eigendecomposition of Z'Z would). Directions with singular value <= NULL_RTOL * s_max are
    the numerical null space (e.g. is_rise vs table_cell_rise/fall) and get zero weight."""

    NULL_RTOL = 1e-10
    CHUNK = 200_000

    def __init__(self, x: np.ndarray, u: np.ndarray):
        self.mean = x.mean(axis=0)
        std = x.std(axis=0)
        self.keep = std > 1e-12
        self.std = std[self.keep]
        self.u_mean = float(np.mean(u))
        n, p = len(u), int(self.keep.sum())
        r = np.zeros((0, p))
        ztu = np.zeros(p)
        for start in range(0, n, self.CHUNK):
            z = (x[start:start + self.CHUNK, self.keep] - self.mean[self.keep]) / self.std
            r = np.linalg.qr(np.vstack([r, z]), mode="r")
            ztu += z.T @ (u[start:start + self.CHUNK] - self.u_mean)
        _, s, vt = np.linalg.svd(r, full_matrices=False)
        live = s > self.NULL_RTOL * (s[0] if s.size else 0.0)
        self.null_dims = int((~live).sum())
        self.eigvec = vt[live].T
        self.eigval = s[live] ** 2 / n
        self.proj = self.eigvec.T @ (ztu / n)

    def coef(self, alpha: float) -> np.ndarray:
        return self.eigvec @ (self.proj / (self.eigval + alpha))

    def predict(self, x: np.ndarray, alpha: float) -> np.ndarray:
        z = (x[:, self.keep] - self.mean[self.keep]) / self.std
        return z @ self.coef(alpha) + self.u_mean


# ----------------------------------------------------------------------------- M1-03 LightGBM

LGBM_CONFIGS = (("raw", 63), ("raw", 255), ("signed_log", 63), ("signed_log", 255))
LGBM_BASE_PARAMS = {
    "objective": "regression", "learning_rate": 0.05, "min_data_in_leaf": 20,
    "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0, "max_bin": 255,
    "lambda_l2": 0.0, "deterministic": True, "force_row_wise": True, "verbose": -1,
    # Histogram bins from every row: the default samples 200,000 rows by seed, which would make
    # large types (AO333/OA333, up to ~740k rows) seed-dependent and break E2 split sharing.
    "bin_construct_sample_cnt": 2_000_000,
}
LGBM_MAX_ROUNDS = 5000
LGBM_EARLY_STOP = 100


def lgbm_target(y: np.ndarray, kind: str) -> np.ndarray:
    return np.asarray(y, dtype=np.float64) if kind == "raw" else signed_log(y)


def lgbm_inverse(p: np.ndarray, kind: str) -> tuple[np.ndarray, int]:
    if kind == "raw":
        return np.asarray(p, dtype=np.float64), 0
    return inverse_signed_log(p)


# ----------------------------------------------------------------------------- M1-04 ratio scaling

def kvt_table(index: pd.DataFrame, y: np.ndarray, heldout_vt: str, reference_vt: str,
              cells: list[str], groups: list[str], ref_floor: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """k_vt = median(delay_heldout / delay_ref) per group over the calibration cells' matched
    points with delay_ref >= ref_floor (no filter on delay_heldout)."""
    in_cells = index["cell_base"].isin(cells).to_numpy()
    held = np.flatnonzero(in_cells & (index["vt_class"] == heldout_vt).to_numpy())
    ref = np.flatnonzero(in_cells & (index["vt_class"] == reference_vt).to_numpy())
    ref_map = _unique_map(key_hash(index.iloc[ref], POINT_KEY), y[ref], "reference")
    y_ref = pd.Series(key_hash(index.iloc[held], POINT_KEY)).map(ref_map).to_numpy()
    matched = ~np.isnan(y_ref)
    info = {"calibration_rows": int(held.size), "matched_rows": int(matched.sum()),
            "match_rate": float(matched.mean()) if held.size else float("nan")}
    use = matched & (y_ref >= ref_floor)
    frame = index.iloc[held[use]][groups].copy()
    frame["ratio"] = y[held[use]] / y_ref[use]
    table = frame.groupby(groups, sort=True)["ratio"].agg(k_vt="median", n_points="size")
    return table.reset_index(), info


def reference_values(index: pd.DataFrame, y: np.ndarray, rows: np.ndarray,
                     reference_vt: str) -> np.ndarray:
    """delay of the same point (POINT_KEY) at reference_vt for each row in `rows`; NaN if absent."""
    ref = np.flatnonzero((index["vt_class"] == reference_vt).to_numpy())
    ref_map = _unique_map(key_hash(index.iloc[ref], POINT_KEY), y[ref], "reference")
    return pd.Series(key_hash(index.iloc[rows], POINT_KEY)).map(ref_map).to_numpy(dtype=np.float64)


def predict_vt_ratio(index: pd.DataFrame, rows: np.ndarray, y_ref: np.ndarray,
                     k_table: pd.DataFrame, groups: list[str]) -> np.ndarray:
    k = index.iloc[rows][groups].merge(k_table[groups + ["k_vt"]], on=groups, how="left")["k_vt"]
    k = k.to_numpy(dtype=np.float64)
    if np.isnan(k).any():
        raise ValueError("rows without a k_vt group")
    return k * y_ref


def size_scaling_predict(index: pd.DataFrame, y: np.ndarray, train_rows: np.ndarray,
                         test_rows: np.ndarray, heldout_size: float) -> np.ndarray:
    """E3: per grid position (SIZE_KEY: arc, VT, corner, slew index i, load index j), least-squares
    delay = a + b / size over the type's training sizes, evaluated at the held-out size. NaN where
    the position has < 2 distinct training sizes.

    Points are matched by grid index, not by value (locked 2026-12-05): ASAP7 scales the load
    axis with drive strength (INVx1 0.72-46 fF, INVx13 11.5-737 fF), so cell j of every size is
    the same relative load (load / drive) and no load extrapolation is needed."""
    both = np.concatenate([train_rows, test_rows])
    pos = grid_positions(index.iloc[both])
    keyed = pos.iloc[:len(train_rows)], pos.iloc[len(train_rows):]
    frame = pd.DataFrame({"key": key_hash(keyed[0], SIZE_KEY),
                          "x": 1.0 / index.iloc[train_rows]["size"].to_numpy(dtype=np.float64),
                          "y": y[train_rows]})
    frame["xx"], frame["xy"] = frame["x"] ** 2, frame["x"] * frame["y"]
    agg = frame.groupby("key").agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"),
                                   sxx=("xx", "sum"), sxy=("xy", "sum"))
    var = agg["sxx"] - agg["sx"] ** 2 / agg["n"]
    ok = var > 1e-12 * agg["sxx"]
    b = (agg["sxy"] - agg["sx"] * agg["sy"] / agg["n"]) / var
    a = (agg["sy"] - b * agg["sx"]) / agg["n"]
    pred = (a + b / heldout_size).where(ok)
    return pd.Series(key_hash(keyed[1], SIZE_KEY)).map(pred).to_numpy(dtype=np.float64)


def grid_positions(rows: pd.DataFrame) -> pd.DataFrame:
    """Key columns with slew/load replaced by their 0-based index within each table."""
    out = rows[[c for c in SIZE_KEY if c not in ("slew_idx", "load_idx")]].copy()
    tables = pd.factorize(pd.MultiIndex.from_frame(rows[TABLE_KEY]))[0]
    for col, name in (("slew", "slew_idx"), ("load", "load_idx")):
        values = np.round(rows[col].to_numpy(dtype=np.float64), MATCH_DECIMALS)
        out[name] = pd.Series(values).groupby(tables).rank(method="dense").to_numpy() - 1
    return out.reset_index(drop=True)


def _unique_map(keys: np.ndarray, values: np.ndarray, what: str) -> pd.Series:
    series = pd.Series(np.asarray(values, dtype=np.float64), index=keys)
    if series.index.has_duplicates:
        raise ValueError(f"{what} point keys are not unique")
    return series


# ----------------------------------------------------------------------------- evaluation

def scope_metrics(index: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """micro, macro (per cell_base), per-family micro/macro; plus per-cell table."""
    if not np.isfinite(y_pred).all():
        raise ValueError("non-finite predictions inside a scored scope")
    frame = pd.DataFrame({"cell_base": index["cell_base"].to_numpy(),
                          "family": index["family"].to_numpy(),
                          "topology_type": index["topology_type"].to_numpy(),
                          "y_true": y_true, "y_pred": y_pred})
    micro, macro, per_cell = micro_macro_metrics_v4(frame, floor_ps=NEAR_ZERO_PS)
    by_family = {}
    for family, part in frame.groupby("family", sort=True):
        f_micro, f_macro, _ = micro_macro_metrics_v4(part, floor_ps=NEAR_ZERO_PS)
        by_family[family] = {"micro": f_micro, "macro": f_macro}
    meta = frame.drop_duplicates("cell_base").set_index("cell_base")[["family", "topology_type"]]
    per_cell = per_cell.join(meta, on="cell_base")
    return {"micro": micro, "macro": macro, "by_family": by_family}, per_cell
