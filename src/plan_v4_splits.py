"""PLAN v4 W2: E1–E4 split manifests, L0 table sample, and label resolution.

A manifest is a small JSON contract; `resolve_labels` turns it into per-row
train/test labels on the mainline delay rows, and `resolve_split` additionally
carves a group-level validation partition out of train for a given seed. Every
split is defined on whole groups (table, VT, cell_base, corner) before expanding
to points (PLAN 5, 7.2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from plan_v4_data import CORNER_ORDER, TABLE_KEY, VT_ORDER

SEEDS = (11, 23, 37, 53, 71)
E1_RATIOS = (0.2, 0.5)
L0_TABLES_PER_TYPE = 4  # one per VT (2026-12-05 revision; replaces the 2,000-table sample)
L0_SEED = 20261205


def _mix64(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.uint64, copy=True)
    values ^= values >> np.uint64(30)
    values *= np.uint64(0xBF58476D1CE4E5B9)
    values ^= values >> np.uint64(27)
    values *= np.uint64(0x94D049BB133111EB)
    values ^= values >> np.uint64(31)
    return values


def table_codes(df: pd.DataFrame) -> np.ndarray:
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(df[TABLE_KEY]), sort=True)
    return codes


def random_point_test_mask(df: pd.DataFrame, seed: int, ratio: float) -> np.ndarray:
    """Exactly round(n*ratio) test points per table (clipped to [1, n-1]), chosen by hash."""
    identity = pd.util.hash_pandas_object(
        df[TABLE_KEY + ["slew", "load"]], index=False).to_numpy(dtype=np.uint64)
    hashes = _mix64(identity ^ np.uint64(seed))
    codes = table_codes(df)
    order = np.lexsort((hashes, codes))
    sizes = np.bincount(codes)
    counts = np.clip(np.rint(sizes * ratio).astype(int), 1, sizes - 1)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    rank = np.empty(len(df), dtype=np.int64)
    rank[order] = np.arange(len(df)) - np.repeat(starts, sizes)
    return rank < counts[codes]


def e1_manifests(dataset_sha: str) -> list[dict]:
    return [{
        "schema_version": 1, "experiment": "E1", "mode": "random_point",
        "dataset_sha256": dataset_sha, "split_seed": seed, "point_test_ratio": ratio,
        "group_key": TABLE_KEY,
        "assignment_rule": "per table, rank points by mix64(hash(table key, slew, load) ^ seed); "
                           "lowest round(n*ratio) clipped to [1, n-1] are test",
        "validation_rule": VALIDATION_RULE["E1"],
    } for ratio in E1_RATIOS for seed in SEEDS]


def e2_manifests(dataset_sha: str) -> list[dict]:
    return [{
        "schema_version": 1, "experiment": "E2", "mode": "leave_one_vt_out",
        "dataset_sha256": dataset_sha, "heldout_vt": vt, "fold": i,
        "reference_vt": "LVT" if vt == "RVT" else "RVT",
        "pin_cap_feature": "pin_cap_ref_vt_lvt" if vt == "RVT" else "pin_cap_ref_vt",
        "vt_encoding": "vt_ordinal (one-hot only as negative-control ablation)",
        "validation_rule": VALIDATION_RULE["E2"],
        "train_seeds": list(SEEDS),
    } for i, vt in enumerate(VT_ORDER)]


def e3_manifests(catalog: pd.DataFrame, dataset_sha: str) -> list[dict]:
    multi = catalog[catalog["in_mainline"] & (catalog["n_sizes_in_type"] > 1)]
    out = []
    for topology, group in multi.sort_values(["topology_type", "size"]).groupby("topology_type"):
        sizes = group["size"].tolist()
        for cell, size in zip(group["cell_base"], sizes):
            out.append({
                "schema_version": 1, "experiment": "E3", "mode": "leave_one_size_out",
                "dataset_sha256": dataset_sha, "topology_type": topology,
                "family": group["family"].iloc[0], "heldout_cell_base": cell,
                "heldout_size": size, "type_sizes": sizes,
                "regime": "extrapolation" if size in (min(sizes), max(sizes)) else "interpolation",
                "validation_rule": VALIDATION_RULE["E3"],
                "train_seeds": list(SEEDS),
            })
    return out


def e4_manifests(dataset_sha: str) -> list[dict]:
    return [{
        "schema_version": 1, "experiment": "E4", "mode": "leave_one_corner_out",
        "dataset_sha256": dataset_sha, "heldout_corner": corner, "fold": i,
        "exploratory": True, "primary_claim": corner == "TT",
        "validation_rule": VALIDATION_RULE["E4"],
        "pin_cap_feature": None if corner == "TT" else "pin_cap_ref_tt",
        "note": "P/V/T are collinear across the three corners; FF/SS held out is 2-point "
                "extrapolation (PLAN 5)",
        "train_seeds": list(SEEDS),
    } for i, corner in enumerate(CORNER_ORDER)]


def l0_table_sample(tables: pd.DataFrame, seed: int = L0_SEED) -> pd.DataFrame:
    """L0 subset (EXPERIMENT_PLAN Block 1, 2026-12-05): 4 tables per topology type, one per VT,
    with FF/TT/SS each at least once and two cell_rise + two cell_fall per type.

    `tables`: one row per delay table with TABLE_KEY + family + topology_type. Types are visited in
    a seed-shuffled order and the repeated (4th) corner cycles FF, TT, SS over that order, so the
    extra corner is split ~evenly across types. Within a type, the VT -> (corner, rise/fall)
    pairing is a seed-dependent permutation (no fixed VT/corner coupling such as SRAM-SS).
    Each slot takes one table uniformly at random among the type's tables with that
    (VT, corner, table_type). Raises if a type lacks any of the 24 combinations.
    """
    rng = np.random.default_rng(seed)
    tables = tables.sort_values(TABLE_KEY, kind="mergesort").reset_index(drop=True)
    types = sorted(tables[["family", "topology_type"]].drop_duplicates().itertuples(index=False,
                                                                                    name=None))
    order = [types[i] for i in rng.permutation(len(types))]
    combos = {(v, c, t) for v in VT_ORDER for c in CORNER_ORDER for t in ("cell_rise", "cell_fall")}
    picked = []
    for rank, (family, topology) in enumerate(order):
        group = tables[(tables["family"] == family) & (tables["topology_type"] == topology)]
        present = set(zip(group["vt_class"], group["corner"], group["table_type"]))
        if not combos <= present:
            raise ValueError(f"L0 sample: {topology} lacks {sorted(combos - present)}")
        corners = list(CORNER_ORDER) + [CORNER_ORDER[rank % len(CORNER_ORDER)]]
        corners = [corners[i] for i in rng.permutation(4)]
        kinds = [["cell_rise", "cell_rise", "cell_fall", "cell_fall"][i] for i in rng.permutation(4)]
        for vt, corner, kind in zip(VT_ORDER, corners, kinds):
            cand = group[(group["vt_class"] == vt) & (group["corner"] == corner)
                         & (group["table_type"] == kind)]
            picked.append(cand.index[int(rng.integers(len(cand)))])
    out = tables.loc[picked]
    assert len(out) == L0_TABLES_PER_TYPE * len(types) and not out.duplicated(TABLE_KEY).any()
    return out.sort_values(TABLE_KEY).reset_index(drop=True)


def resolve_labels(df: pd.DataFrame, manifest: dict) -> np.ndarray:
    """'train' / 'test' per row of the mainline delay frame."""
    mode = manifest["mode"]
    if mode == "random_point":
        test = random_point_test_mask(df, manifest["split_seed"], manifest["point_test_ratio"])
    elif mode == "leave_one_vt_out":
        test = (df["vt_class"] == manifest["heldout_vt"]).to_numpy()
    elif mode == "leave_one_size_out":
        if "topology_type" not in df:
            raise ValueError("E3 needs catalog column topology_type merged into rows")
        test = (df["cell_base"] == manifest["heldout_cell_base"]).to_numpy()
    elif mode == "leave_one_corner_out":
        test = (df["corner"] == manifest["heldout_corner"]).to_numpy()
    else:
        raise ValueError(f"unknown mode {mode}")
    return np.where(test, "test", "train")


VALIDATION_TABLE_FRACTION = 0.10
VALIDATION_RULE = {
    "E1": "10% of tables (hash of table key ^ seed); their train points become validation",
    "E2": "one training VT other than the reference VT (whose pin cap is the input feature) "
          "is validation, rotated by seed index",
    "E3": "10% of training tables (whole tables); leave-one-size-out validation would leave "
          "3-size types with a single training size",
    "E4": "10% of training tables (whole tables)",
}


def validation_vt(manifest: dict, seed: int) -> str:
    """E2: one training VT acts as the 'unseen VT' for early stopping / tuning.
    The reference VT is never picked: its rows' pin cap input equals their own pin cap,
    which would make validation easier than the held-out VT (agy review 2026-12-04)."""
    train_vts = [v for v in VT_ORDER if v not in (manifest["heldout_vt"], manifest["reference_vt"])]
    return train_vts[SEEDS.index(seed) % len(train_vts)]


def validation_table_mask(df: pd.DataFrame, seed: int,
                          fraction: float = VALIDATION_TABLE_FRACTION) -> np.ndarray:
    """Rows of a seed-dependent ~fraction of tables; whole tables, never single points."""
    identity = pd.util.hash_pandas_object(df[TABLE_KEY], index=False).to_numpy(dtype=np.uint64)
    hashes = _mix64(identity ^ np.uint64(seed) ^ np.uint64(0x5641_4C49_4441_5445))  # "VALIDATE"
    return (hashes % np.uint64(1_000_000)) < np.uint64(round(fraction * 1_000_000))


def resolve_split(df: pd.DataFrame, manifest: dict, seed: int,
                  fraction: float = VALIDATION_TABLE_FRACTION,
                  table_val_mask: np.ndarray | None = None) -> np.ndarray:
    """'train' / 'validation' / 'test' per row. Test is identical to `resolve_labels`;
    validation is carved from the training partition at group level (PLAN 7.2).
    `table_val_mask`: precomputed `validation_table_mask(df, seed, fraction)` (speed only)."""
    test = resolve_labels(df, manifest) == "test"
    if manifest["mode"] == "leave_one_vt_out":
        val = (df["vt_class"] == validation_vt(manifest, seed)).to_numpy()
    elif table_val_mask is not None:
        val = table_val_mask
    else:
        val = validation_table_mask(df, seed, fraction)
    return np.where(test, "test", np.where(val, "validation", "train"))


def _mixed_groups(codes: np.ndarray, member: np.ndarray, within: np.ndarray) -> bool:
    """True if some group has `member` rows and non-member rows among `within` rows."""
    n = np.bincount(codes, weights=within)
    m = np.bincount(codes, weights=member & within, minlength=len(n))
    return bool(((m > 0) & (m < n)).any())


def assert_validation_disjoint(df: pd.DataFrame, labels: np.ndarray, manifest: dict,
                               codes: np.ndarray | None = None) -> None:
    """Validation never touches test groups and is made of whole groups (VT or table).
    `codes`: precomputed `table_codes(df)` (speed only)."""
    is_val, is_test = labels == "validation", labels == "test"
    if not is_val.any():
        raise AssertionError("empty validation partition")
    if manifest["mode"] == "leave_one_vt_out":
        group = pd.factorize(df["vt_class"])[0]
        if np.intersect1d(group[is_val], group[is_test]).size:
            raise AssertionError("validation VT overlaps the held-out VT")
        if _mixed_groups(group, is_val, ~is_test):
            raise AssertionError("a training VT is split between train and validation")
        return
    codes = table_codes(df) if codes is None else codes
    if manifest["mode"] != "random_point" and np.intersect1d(codes[is_val], codes[is_test]).size:
        raise AssertionError("validation table overlaps a test table")
    # Within each table, the non-test points are all train or all validation.
    if _mixed_groups(codes, is_val, ~is_test):
        raise AssertionError("a table is split between train and validation")


def assert_group_disjoint(df: pd.DataFrame, labels: np.ndarray, manifest: dict) -> None:
    """Every split group must sit wholly in one partition; E1 instead checks per-table counts."""
    mode = manifest["mode"]
    group = {"leave_one_vt_out": ["vt_class"], "leave_one_size_out": ["cell_base"],
             "leave_one_corner_out": ["corner"]}.get(mode)
    is_test = labels == "test"
    if group is not None:
        mixed = pd.Series(is_test).groupby([df[c].to_numpy() for c in group]).nunique()
        if (mixed > 1).any():
            raise AssertionError(f"{mode}: groups split across partitions")
        return
    codes = table_codes(df)
    sizes = np.bincount(codes)
    tests = np.bincount(codes, weights=is_test).astype(int)
    expected = np.clip(np.rint(sizes * manifest["point_test_ratio"]).astype(int), 1, sizes - 1)
    if not np.array_equal(tests, expected):
        raise AssertionError("random_point: per-table test counts differ from rule")
