"""Precomputed float32 feature cache, CPU bottleneck profiler, and parity verifier."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from experiment import ARC_COLS
from features import (
    LOGIC_CLASSES,
    TABLE_TYPES,
    VT_CLASSES,
    boolean_function_features,
    build_feature_frame,
    feature_columns,
    process_code,
)
from generalization_split import PVT_COLS
from global_engine import (
    DATA_COLUMNS,
    NormalizationStats,
    _mix64,
    _same_key,
    file_sha256,
    iter_complete_table_batches,
    load_contract,
    partition_labels,
    validation_mask,
)

CACHE_SCHEMA_VERSION = 1
DEFAULT_PARQUET = Path("data/processed/asap7_nldm.parquet")
DEFAULT_MANIFEST = Path("experiments/asap7_generalization_v1/manifests/unseen_cell_seed23.json")
DEFAULT_CACHE_DIR = Path("data/cache/asap7_nldm_f32")
DEFAULT_OUT_DIR = Path("experiments/cache_benchmark_20261203")
DEFAULT_REF_METADATA = Path("experiments/global_ann_ridge_metadata/unseen_cell_seed23_modelseed23.json")
DEFAULT_RIDGE_CONFIG = Path("experiments/configs/global_ann_ridge_v1.json")

CACHE_ARRAY_FILES = (
    "features_f32.npy",
    "value_f32.npy",
    "value_f64.npy",
    "identity_hash_u64.npy",
    "cell_base_id_u16.npy",
    "pvt_id_u8.npy",
    "arc_id_i32.npy",
    "chunk_lengths_i64.npy",
)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, allow_nan=False)
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _save_npy_direct(tmp_path: Path, arr: np.ndarray) -> None:
    with tmp_path.open("wb") as stream:
        np.save(stream, arr, allow_pickle=False)


def _close_memmap(arr: np.ndarray | None) -> None:
    if arr is None:
        return
    if isinstance(arr, np.memmap):
        arr.flush()
        mmap_obj = getattr(arr, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()


def _canonical_pvt_tuple(raw_tuple: tuple[Any, ...]) -> tuple[Any, ...]:
    canonical: list[Any] = []
    for col, value in zip(PVT_COLS, raw_tuple):
        if pd.isna(value):
            raise ValueError(f"NaN is not permitted in PVT_COLS ({col})")
        if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
            fval = float(value)
            if math.isnan(fval) or math.isinf(fval):
                raise ValueError(f"non-finite numeric value in PVT_COLS ({col}): {value!r}")
            canonical.append(fval)
        else:
            canonical.append(str(value))
    return tuple(canonical)


def _check_order_matches_parquet(
    parquet: Path,
    batch_rows: int,
    identity_hash_u64: np.ndarray,
    value_f64: np.ndarray,
) -> bool:
    offset = 0
    cols = ARC_COLS + ["slew", "load", "value"]
    for record_batch in pq.ParquetFile(parquet).iter_batches(batch_size=batch_rows, columns=cols):
        raw_df = record_batch.to_pandas()
        n = len(raw_df)
        if offset + n > len(identity_hash_u64):
            return False
        raw_hashes = pd.util.hash_pandas_object(
            raw_df[ARC_COLS + ["slew", "load"]], index=False
        ).to_numpy(dtype=np.uint64)
        if not np.array_equal(raw_hashes, np.asarray(identity_hash_u64[offset : offset + n])):
            return False
        raw_vals = raw_df["value"].to_numpy(dtype=np.float64)
        if not np.array_equal(raw_vals, np.asarray(value_f64[offset : offset + n])):
            return False
        offset += n
    return offset == len(identity_hash_u64)


@dataclass
class FeatureCache:
    cache_dir: Path
    manifest: dict[str, Any]
    n_rows: int
    n_features: int
    feature_names: list[str]
    dataset_sha256: str
    batch_rows_built: int
    order_matches_parquet: bool
    cell_base_vocab: list[str]
    pvt_vocab: list[dict[str, Any]]
    features_f32: np.ndarray
    value_f32: np.ndarray
    value_f64: np.ndarray
    identity_hash_u64: np.ndarray
    cell_base_id_u16: np.ndarray
    pvt_id_u8: np.ndarray
    arc_id_i32: np.ndarray
    chunk_lengths_i64: np.ndarray

    def close(self) -> None:
        close_feature_cache(self)


def close_feature_cache(cache: FeatureCache) -> None:
    for attr in (
        "features_f32",
        "value_f32",
        "value_f64",
        "identity_hash_u64",
        "cell_base_id_u16",
        "pvt_id_u8",
        "arc_id_i32",
        "chunk_lengths_i64",
    ):
        _close_memmap(getattr(cache, attr, None))
    gc.collect()


def build_feature_cache(
    parquet: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_rows: int = 250_000,
) -> dict[str, Any]:
    """Build atomic float32 feature cache aligned to iter_complete_table_batches order."""
    t_start = time.perf_counter()
    parquet = Path(parquet)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(parquet)
    n_rows = int(pf.metadata.num_rows)
    expected_features = feature_columns()
    n_features = len(expected_features)
    dataset_sha256 = file_sha256(parquet)

    tmp_paths = {name: cache_dir / name.replace(".npy", ".tmp.npy") for name in CACHE_ARRAY_FILES}
    final_paths = {name: cache_dir / name for name in CACHE_ARRAY_FILES}
    for tmp_path in tmp_paths.values():
        if tmp_path.exists():
            tmp_path.unlink()

    memmaps: dict[str, np.ndarray] = {}
    try:
        if n_rows > 0:
            memmaps["features_f32.npy"] = np.lib.format.open_memmap(
                tmp_paths["features_f32.npy"], mode="w+", dtype=np.float32, shape=(n_rows, n_features)
            )
            memmaps["value_f32.npy"] = np.lib.format.open_memmap(
                tmp_paths["value_f32.npy"], mode="w+", dtype=np.float32, shape=(n_rows,)
            )
            memmaps["value_f64.npy"] = np.lib.format.open_memmap(
                tmp_paths["value_f64.npy"], mode="w+", dtype=np.float64, shape=(n_rows,)
            )
            memmaps["identity_hash_u64.npy"] = np.lib.format.open_memmap(
                tmp_paths["identity_hash_u64.npy"], mode="w+", dtype=np.uint64, shape=(n_rows,)
            )
            memmaps["cell_base_id_u16.npy"] = np.lib.format.open_memmap(
                tmp_paths["cell_base_id_u16.npy"], mode="w+", dtype=np.uint16, shape=(n_rows,)
            )
            memmaps["pvt_id_u8.npy"] = np.lib.format.open_memmap(
                tmp_paths["pvt_id_u8.npy"], mode="w+", dtype=np.uint8, shape=(n_rows,)
            )
            memmaps["arc_id_i32.npy"] = np.lib.format.open_memmap(
                tmp_paths["arc_id_i32.npy"], mode="w+", dtype=np.int32, shape=(n_rows,)
            )
        else:
            _save_npy_direct(tmp_paths["features_f32.npy"], np.empty((0, n_features), dtype=np.float32))
            _save_npy_direct(tmp_paths["value_f32.npy"], np.empty((0,), dtype=np.float32))
            _save_npy_direct(tmp_paths["value_f64.npy"], np.empty((0,), dtype=np.float64))
            _save_npy_direct(tmp_paths["identity_hash_u64.npy"], np.empty((0,), dtype=np.uint64))
            _save_npy_direct(tmp_paths["cell_base_id_u16.npy"], np.empty((0,), dtype=np.uint16))
            _save_npy_direct(tmp_paths["pvt_id_u8.npy"], np.empty((0,), dtype=np.uint8))
            _save_npy_direct(tmp_paths["arc_id_i32.npy"], np.empty((0,), dtype=np.int32))

        cell_base_vocab: list[str] = []
        cell_base_to_id: dict[str, int] = {}
        pvt_vocab: list[dict[str, Any]] = []
        pvt_to_id: dict[tuple[Any, ...], int] = {}
        closed_arc_keys: set[tuple[Any, ...]] = set()
        chunk_lengths: list[int] = []
        next_arc_id = 0
        offset = 0

        for frame in iter_complete_table_batches(parquet, batch_rows=batch_rows):
            m = len(frame)
            if m == 0:
                continue
            if offset + m > n_rows:
                raise RuntimeError(
                    f"iter_complete_table_batches yielded more rows than parquet metadata ({offset + m} > {n_rows})"
                )

            feat_arr = build_feature_frame(frame).to_numpy(dtype=np.float32)
            val_f64 = frame["value"].to_numpy(dtype=np.float64)
            val_f32 = frame["value"].to_numpy(dtype=np.float32)
            id_hash = pd.util.hash_pandas_object(
                frame[ARC_COLS + ["slew", "load"]], index=False
            ).to_numpy(dtype=np.uint64)

            if frame["cell_base"].isna().any():
                raise ValueError("NaN found in cell_base column")
            cb_codes, cb_uniques = pd.factorize(frame["cell_base"], sort=False)
            if (cb_codes < 0).any():
                raise ValueError("invalid cell_base factorization code")
            cb_lut = np.empty(len(cb_uniques), dtype=np.uint16)
            for idx, cb_val in enumerate(cb_uniques):
                cb_str = str(cb_val)
                cb_id = cell_base_to_id.get(cb_str)
                if cb_id is None:
                    cb_id = len(cell_base_vocab)
                    if cb_id >= 65536:
                        raise ValueError("cell_base_vocab exceeds uint16 capacity (65536)")
                    cell_base_to_id[cb_str] = cb_id
                    cell_base_vocab.append(cb_str)
                cb_lut[idx] = cb_id
            cb_ids = cb_lut[cb_codes]

            if frame[PVT_COLS].isna().any().any():
                raise ValueError("NaN found in PVT_COLS")
            pvt_codes, pvt_uniques = pd.factorize(pd.MultiIndex.from_frame(frame[PVT_COLS]), sort=False)
            if (pvt_codes < 0).any():
                raise ValueError("NaN or invalid key found in PVT_COLS")
            pvt_lut = np.empty(len(pvt_uniques), dtype=np.uint8)
            for idx, raw_tup in enumerate(pvt_uniques):
                canon_tup = _canonical_pvt_tuple(tuple(raw_tup))
                pvt_id = pvt_to_id.get(canon_tup)
                if pvt_id is None:
                    pvt_id = len(pvt_vocab)
                    if pvt_id >= 256:
                        raise ValueError("pvt_vocab exceeds uint8 capacity (256)")
                    pvt_to_id[canon_tup] = pvt_id
                    pvt_vocab.append({col: val for col, val in zip(PVT_COLS, canon_tup)})
                pvt_lut[idx] = pvt_id
            pvt_ids = pvt_lut[pvt_codes]

            arc_codes, arc_uniques = pd.factorize(pd.MultiIndex.from_frame(frame[ARC_COLS]), sort=False)
            unique_arc_keys = [tuple(k) for k in arc_uniques]
            for key in unique_arc_keys:
                if key in closed_arc_keys:
                    raise ValueError(f"non-contiguous ARC_COLS key across batch boundaries: {key!r}")
            closed_arc_keys.update(unique_arc_keys)
            arc_ids = np.where(arc_codes >= 0, arc_codes + next_arc_id, -1).astype(np.int32)
            next_arc_id += len(arc_uniques)

            sl = slice(offset, offset + m)
            memmaps["features_f32.npy"][sl] = feat_arr
            memmaps["value_f32.npy"][sl] = val_f32
            memmaps["value_f64.npy"][sl] = val_f64
            memmaps["identity_hash_u64.npy"][sl] = id_hash
            memmaps["cell_base_id_u16.npy"][sl] = cb_ids
            memmaps["pvt_id_u8.npy"][sl] = pvt_ids
            memmaps["arc_id_i32.npy"][sl] = arc_ids

            chunk_lengths.append(m)
            offset += m

        if offset != n_rows:
            raise RuntimeError(f"row count mismatch after streaming: expected {n_rows}, got {offset}")

        for mm in memmaps.values():
            mm.flush()

        order_matches_parquet = (
            _check_order_matches_parquet(
                parquet,
                batch_rows,
                memmaps["identity_hash_u64.npy"],
                memmaps["value_f64.npy"],
            )
            if n_rows > 0
            else True
        )

        for key in list(memmaps.keys()):
            _close_memmap(memmaps.pop(key))
        gc.collect()

        _save_npy_direct(
            tmp_paths["chunk_lengths_i64.npy"],
            np.asarray(chunk_lengths, dtype=np.int64),
        )

        files_meta: dict[str, dict[str, Any]] = {}
        for name in CACHE_ARRAY_FILES:
            tmp_path = tmp_paths[name]
            files_meta[name] = {
                "bytes": int(tmp_path.stat().st_size),
                "sha256": file_sha256(tmp_path),
            }

        for name in CACHE_ARRAY_FILES:
            os.replace(tmp_paths[name], final_paths[name])

        build_seconds = time.perf_counter() - t_start
        manifest = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "dataset_sha256": dataset_sha256,
            "source_parquet": str(parquet),
            "n_rows": n_rows,
            "n_features": n_features,
            "feature_names": expected_features,
            "batch_rows_built": int(batch_rows),
            "n_chunks": len(chunk_lengths),
            "n_arcs": int(next_arc_id),
            "order_matches_parquet": bool(order_matches_parquet),
            "cell_base_vocab": cell_base_vocab,
            "pvt_vocab": pvt_vocab,
            "build_seconds": float(build_seconds),
            "files": files_meta,
        }
        _write_json_atomic(cache_dir / "cache_manifest.json", manifest)
        return manifest
    except Exception:
        for key in list(memmaps.keys()):
            _close_memmap(memmaps.pop(key))
        gc.collect()
        for tmp_path in tmp_paths.values():
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        raise


def load_feature_cache(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    parquet: Path | None = None,
    verify_dataset_hash: bool = False,
    mmap_mode: str | None = "r",
) -> FeatureCache:
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "cache_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"cache manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError(f"unsupported cache schema_version: {manifest.get('schema_version')!r}")
    expected_features = feature_columns()
    if manifest.get("feature_names") != expected_features:
        raise ValueError("cached feature_names do not match features.feature_columns()")
    n_rows = int(manifest["n_rows"])
    n_features = int(manifest["n_features"])
    if n_features != len(expected_features):
        raise ValueError(f"cached n_features={n_features} does not match {len(expected_features)}")
    if verify_dataset_hash:
        if parquet is None:
            raise ValueError("parquet path is required when verify_dataset_hash=True")
        actual_sha = file_sha256(Path(parquet))
        if actual_sha != manifest["dataset_sha256"]:
            raise ValueError(
                f"dataset SHA-256 mismatch: parquet={actual_sha} cache={manifest['dataset_sha256']}"
            )

    arr_mmap = mmap_mode if n_rows > 0 else None
    loaded: dict[str, np.ndarray] = {}
    try:
        loaded["features_f32"] = np.load(cache_dir / "features_f32.npy", mmap_mode=arr_mmap, allow_pickle=False)
        loaded["value_f32"] = np.load(cache_dir / "value_f32.npy", mmap_mode=arr_mmap, allow_pickle=False)
        loaded["value_f64"] = np.load(cache_dir / "value_f64.npy", mmap_mode=arr_mmap, allow_pickle=False)
        loaded["identity_hash_u64"] = np.load(
            cache_dir / "identity_hash_u64.npy", mmap_mode=arr_mmap, allow_pickle=False
        )
        loaded["cell_base_id_u16"] = np.load(
            cache_dir / "cell_base_id_u16.npy", mmap_mode=arr_mmap, allow_pickle=False
        )
        loaded["pvt_id_u8"] = np.load(cache_dir / "pvt_id_u8.npy", mmap_mode=arr_mmap, allow_pickle=False)
        loaded["arc_id_i32"] = np.load(cache_dir / "arc_id_i32.npy", mmap_mode=arr_mmap, allow_pickle=False)
        loaded["chunk_lengths_i64"] = np.load(
            cache_dir / "chunk_lengths_i64.npy", mmap_mode=None, allow_pickle=False
        )

        expected_shapes_dtypes = {
            "features_f32": ((n_rows, n_features), np.float32),
            "value_f32": ((n_rows,), np.float32),
            "value_f64": ((n_rows,), np.float64),
            "identity_hash_u64": ((n_rows,), np.uint64),
            "cell_base_id_u16": ((n_rows,), np.uint16),
            "pvt_id_u8": ((n_rows,), np.uint8),
            "arc_id_i32": ((n_rows,), np.int32),
        }
        for key, (exp_shape, exp_dtype) in expected_shapes_dtypes.items():
            arr = loaded[key]
            if arr.shape != exp_shape or arr.dtype != exp_dtype:
                raise ValueError(
                    f"cache array {key} has shape={arr.shape}, dtype={arr.dtype}; expected {exp_shape}, {exp_dtype}"
                )
        chunks = loaded["chunk_lengths_i64"]
        if chunks.ndim != 1 or chunks.dtype != np.int64 or int(chunks.sum()) != n_rows:
            raise ValueError("chunk_lengths_i64 does not sum to n_rows")
    except Exception:
        for arr in loaded.values():
            _close_memmap(arr)
        raise

    return FeatureCache(
        cache_dir=cache_dir,
        manifest=manifest,
        n_rows=n_rows,
        n_features=n_features,
        feature_names=list(manifest["feature_names"]),
        dataset_sha256=str(manifest["dataset_sha256"]),
        batch_rows_built=int(manifest["batch_rows_built"]),
        order_matches_parquet=bool(manifest["order_matches_parquet"]),
        cell_base_vocab=list(manifest["cell_base_vocab"]),
        pvt_vocab=list(manifest["pvt_vocab"]),
        **loaded,
    )


def _random_point_test_mask_from_cache(cache: FeatureCache, seed: int, ratio: float) -> np.ndarray:
    if cache.n_rows == 0:
        return np.zeros(0, dtype=bool)
    arc_ids = np.asarray(cache.arc_id_i32, dtype=np.int32)
    valid_mask = arc_ids >= 0
    if not valid_mask.any():
        return np.zeros(cache.n_rows, dtype=bool)
    valid_pos = np.flatnonzero(valid_mask)
    v_arc = arc_ids[valid_pos]
    id_hash = np.asarray(cache.identity_hash_u64[valid_pos], dtype=np.uint64)
    v_hash = _mix64(id_hash ^ np.uint64(seed))

    order = np.lexsort((valid_pos, v_hash, v_arc))
    sorted_arc = v_arc[order]

    is_start = np.empty(len(sorted_arc), dtype=bool)
    is_start[0] = True
    is_start[1:] = sorted_arc[1:] != sorted_arc[:-1]
    starts = np.flatnonzero(is_start)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(sorted_arc)
    counts = ends - starts

    rounded = np.rint(counts.astype(np.float64) * float(ratio)).astype(np.int64)
    keep_counts = np.where(counts <= 1, 0, np.clip(rounded, 1, counts - 1))

    pos_in_group = np.arange(len(sorted_arc), dtype=np.int64) - np.repeat(starts, counts)
    selected_sorted = pos_in_group < np.repeat(keep_counts, counts)
    selected_rows = valid_pos[order[selected_sorted]]

    test = np.zeros(cache.n_rows, dtype=bool)
    test[selected_rows] = True
    return test


def _pvt_mask_from_cache(cache: FeatureCache, heldout: dict[str, Any]) -> np.ndarray:
    matched_ids: list[int] = []
    for idx, entry in enumerate(cache.pvt_vocab):
        match = True
        for col in PVT_COLS:
            v = heldout[col]
            ev = entry[col]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if not isinstance(ev, (int, float)) or isinstance(ev, bool):
                    match = False
                    break
                if not bool(np.isclose(float(ev), float(v), rtol=0, atol=1e-12)):
                    match = False
                    break
            else:
                if ev != v:
                    match = False
                    break
        if match:
            matched_ids.append(idx)
    if not matched_ids:
        return np.zeros(cache.n_rows, dtype=bool)
    return np.isin(np.asarray(cache.pvt_id_u8), np.asarray(matched_ids, dtype=np.uint8))


def compute_partition_labels(cache: FeatureCache, contract: dict[str, Any]) -> np.ndarray:
    mode = contract["mode"]
    if mode == "random_point":
        is_test = _random_point_test_mask_from_cache(
            cache, int(contract["split_seed"]), float(contract["point_test_ratio"])
        )
        return np.where(is_test, "test", "train")

    vocab_to_id = {name: idx for idx, name in enumerate(cache.cell_base_vocab)}
    held_ids = [vocab_to_id[c] for c in contract.get("heldout_cell_bases", []) if c in vocab_to_id]
    if held_ids:
        is_cell = np.isin(np.asarray(cache.cell_base_id_u16), np.asarray(held_ids, dtype=np.uint16))
    else:
        is_cell = np.zeros(cache.n_rows, dtype=bool)

    if mode == "unseen_cell":
        return np.where(is_cell, "test", "train")

    is_pvt = _pvt_mask_from_cache(cache, contract["heldout_pvt"])
    if mode == "unseen_corner":
        return np.where(is_pvt, "test", "train")

    if mode == "joint_unseen":
        labels = np.full(cache.n_rows, "excluded", dtype=object)
        labels[~is_cell & ~is_pvt] = "train"
        labels[is_cell & is_pvt] = "test"
        return labels

    raise ValueError(f"unknown contract mode: {mode}")


def compute_validation_mask(cache: FeatureCache, seed: int, ratio: float = 0.1) -> np.ndarray:
    id_hash = np.asarray(cache.identity_hash_u64, dtype=np.uint64)
    hashes = _mix64(id_hash ^ np.uint64(int(seed) + 0x9E3779B9))
    threshold = np.uint64(round(ratio * np.iinfo(np.uint64).max))
    return hashes <= threshold


def compute_partition_masks(
    cache: FeatureCache,
    contract: dict[str, Any],
    validation_ratio: float = 0.1,
) -> dict[str, np.ndarray]:
    labels = compute_partition_labels(cache, contract)
    seed = int(contract.get("_run_seed", contract.get("split_seed", contract.get("fold", 0))))
    val_mask = compute_validation_mask(cache, seed, validation_ratio)
    is_train = labels == "train"
    return {
        "fit": is_train & ~val_mask,
        "validation": is_train & val_mask,
        "test": labels == "test",
        "excluded": labels == "excluded",
    }


def fit_normalization_from_cache(
    cache: FeatureCache,
    contract: dict[str, Any],
    max_rows: int | None = None,
    validation_ratio: float = 0.1,
    use_value_f64: bool = True,
) -> NormalizationStats:
    masks = compute_partition_masks(cache, contract, validation_ratio=validation_ratio)
    fit_mask = masks["fit"]
    n = 0
    x_sum = np.zeros(cache.n_features, dtype=np.float64)
    x_sumsq = np.zeros_like(x_sum)
    y_sum = 0.0
    y_sumsq = 0.0
    y_src = cache.value_f64 if use_value_f64 else cache.value_f32

    start = 0
    for chunk_len in cache.chunk_lengths_i64.tolist():
        end = start + int(chunk_len)
        chunk_fit = fit_mask[start:end]
        if max_rows is not None:
            fit_indices = np.flatnonzero(chunk_fit)[: max(0, max_rows - n)]
            if len(fit_indices) > 0:
                x_chunk = np.asarray(cache.features_f32[start:end])[fit_indices].astype(np.float64)
                y_chunk = np.asarray(y_src[start:end])[fit_indices].astype(np.float64)
                n += len(y_chunk)
                x_sum += x_chunk.sum(axis=0)
                x_sumsq += np.square(x_chunk).sum(axis=0)
                y_sum += float(y_chunk.sum())
                y_sumsq += float(np.square(y_chunk).sum())
        else:
            if chunk_fit.any():
                x_chunk = np.asarray(cache.features_f32[start:end])[chunk_fit].astype(np.float64)
                y_chunk = np.asarray(y_src[start:end])[chunk_fit].astype(np.float64)
                n += len(y_chunk)
                x_sum += x_chunk.sum(axis=0)
                x_sumsq += np.square(x_chunk).sum(axis=0)
                y_sum += float(y_chunk.sum())
                y_sumsq += float(np.square(y_chunk).sum())
        start = end
        if max_rows is not None and n >= max_rows:
            break

    if n < 2:
        raise ValueError("normalization fit partition has fewer than two rows")
    x_mean = x_sum / n
    x_variance = np.maximum(x_sumsq / n - np.square(x_mean), 0.0)
    x_std = np.sqrt(x_variance)
    x_std[x_std < 1e-6] = 1.0
    y_mean = y_sum / n
    y_std = float(np.sqrt(max(y_sumsq / n - y_mean**2, 1e-12)))
    return NormalizationStats(list(cache.feature_names), x_mean, x_std, y_mean, y_std, n)


def _iter_profiled_batches(parquet: Path, batch_rows: int):
    carry: pd.DataFrame | None = None
    batch_iter = iter(pq.ParquetFile(parquet).iter_batches(batch_size=batch_rows, columns=DATA_COLUMNS))
    while True:
        t0 = time.perf_counter()
        try:
            record_batch = next(batch_iter)
        except StopIteration:
            break
        t1 = time.perf_counter()
        frame = record_batch.to_pandas()
        t2 = time.perf_counter()
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        last_key = tuple(frame.iloc[-1][ARC_COLS])
        last_mask = _same_key(frame, last_key)
        complete = frame.loc[~last_mask]
        carry = frame.loc[last_mask].copy()
        if not complete.empty:
            out = complete.reset_index(drop=True)
            t3 = time.perf_counter()
            yield out, (t1 - t0), (t2 - t1), (t3 - t2)
        else:
            t3 = time.perf_counter()
            yield None, (t1 - t0), (t2 - t1), (t3 - t2)
    if carry is not None and not carry.empty:
        t2 = time.perf_counter()
        out = carry.reset_index(drop=True)
        t3 = time.perf_counter()
        yield out, 0.0, 0.0, (t3 - t2)


def _measure_feature_subcomponents(df: pd.DataFrame) -> dict[str, float]:
    """Diagnostic sub-breakdown mirroring src/features.py:build_feature_frame."""
    t0 = time.perf_counter()
    out = pd.DataFrame(index=df.index)
    for name in [
        "log_slew",
        "log_load",
        "nom_voltage_v",
        "nom_temperature_c",
        "drive_strength",
        "related_pin_cap_ff",
        "n_input_pins",
        "n_output_pins",
    ]:
        out[name] = pd.to_numeric(df[name], errors="coerce")
    out["drive_strength_missing"] = out["drive_strength"].isna().astype(np.float32)
    out["related_pin_cap_missing"] = out["related_pin_cap_ff"].isna().astype(np.float32)
    out[["drive_strength", "related_pin_cap_ff"]] = out[
        ["drive_strength", "related_pin_cap_ff"]
    ].fillna(0.0)
    out["process_code"] = df["corner"].map(process_code)
    t1 = time.perf_counter()

    func_rows = [boolean_function_features(value) for value in df["logic_function"]]
    t2 = time.perf_counter()
    function_frame = pd.DataFrame(func_rows, index=df.index)
    for name in function_frame:
        out[name] = function_frame[name].astype(np.float32)
    t3 = time.perf_counter()

    for category in LOGIC_CLASSES:
        out[f"logic_{category}"] = (df["logic_class"] == category).astype(np.float32)
    for category in VT_CLASSES:
        out[f"vt_{category}"] = (df["vt_class"] == category).astype(np.float32)
    for category in TABLE_TYPES:
        out[f"table_{category}"] = (df["table_type"] == category).astype(np.float32)
    t4 = time.perf_counter()

    out = out[feature_columns()]
    _ = out.isna().any().any()
    _ = out.astype(np.float32)
    t5 = time.perf_counter()

    return {
        "numeric_and_process_code_seconds": t1 - t0,
        "boolean_function_regex_loop_seconds": t2 - t1,
        "boolean_function_df_assign_seconds": t3 - t2,
        "onehot_encoding_seconds": t4 - t3,
        "reorder_isna_cast_seconds": t5 - t4,
    }


def _parse_background_active(value: str) -> tuple[bool | None, str]:
    normalized = value.strip().lower()
    if normalized == "true":
        return True, "Provided explicitly via --background-active true (no process-probing shell calls)."
    if normalized == "false":
        return False, "Provided explicitly via --background-active false (no process-probing shell calls)."
    if normalized == "unknown":
        return None, "Not specified (--background-active unknown; no process-probing shell calls executed)."
    raise ValueError(f"invalid --background-active value: {value!r}")


def profile_cpu_pipeline(
    parquet: Path,
    manifest: Path,
    out_path: Path = DEFAULT_OUT_DIR / "cpu_bottleneck.json",
    batch_rows: int = 250_000,
    micro_batch: int = 8192,
    validation_ratio: float = 0.1,
    skip_dataset_hash: bool = False,
    background_active: str = "unknown",
    measure_feature_subbreakdown: bool = True,
) -> dict[str, Any]:
    """Measure CPU pipeline breakdown for fit_normalization + simulated 1-epoch CPU pass."""
    bg_flag, bg_note = _parse_background_active(background_active)

    t0 = time.perf_counter()
    manifest_contract = load_contract(manifest, parquet, verify_hash=not skip_dataset_hash)
    contract_and_hash_seconds = time.perf_counter() - t0
    seed = int(manifest_contract.get("split_seed", manifest_contract.get("fold", 0)))
    contract = {**manifest_contract, "_run_seed": seed}

    # Pass 1: fit_normalization breakdown
    n_fit = 0
    x_sum = np.zeros(len(feature_columns()), dtype=np.float64)
    x_sumsq = np.zeros_like(x_sum)
    y_sum = 0.0
    y_sumsq = 0.0

    fit_norm_timings = {
        "parquet_read_seconds": 0.0,
        "to_pandas_seconds": 0.0,
        "carry_concat_seconds": 0.0,
        "partition_labels_seconds": 0.0,
        "validation_mask_seconds": 0.0,
        "fit_slice_seconds": 0.0,
        "build_feature_frame_seconds": 0.0,
        "float64_accumulation_seconds": 0.0,
    }
    sub_timings = {
        "numeric_and_process_code_seconds": 0.0,
        "boolean_function_regex_loop_seconds": 0.0,
        "boolean_function_df_assign_seconds": 0.0,
        "onehot_encoding_seconds": 0.0,
        "reorder_isna_cast_seconds": 0.0,
    }
    n_batches = 0

    pass1_start = time.perf_counter()
    for frame, dt_pq, dt_pd, dt_carry in _iter_profiled_batches(parquet, batch_rows):
        fit_norm_timings["parquet_read_seconds"] += dt_pq
        fit_norm_timings["to_pandas_seconds"] += dt_pd
        fit_norm_timings["carry_concat_seconds"] += dt_carry
        if frame is None:
            continue
        n_batches += 1

        t_a = time.perf_counter()
        labels = partition_labels(frame, contract)
        t_b = time.perf_counter()
        val_mask = validation_mask(frame, seed, validation_ratio)
        t_c = time.perf_counter()
        fit_mask = (labels == "train") & ~val_mask
        fit_df = frame.loc[fit_mask]
        t_d = time.perf_counter()

        fit_norm_timings["partition_labels_seconds"] += t_b - t_a
        fit_norm_timings["validation_mask_seconds"] += t_c - t_b
        fit_norm_timings["fit_slice_seconds"] += t_d - t_c

        if not fit_df.empty:
            t_e = time.perf_counter()
            feat_df = build_feature_frame(fit_df)
            t_f = time.perf_counter()
            x = feat_df.to_numpy(dtype=np.float64)
            y = fit_df["value"].to_numpy(dtype=np.float64)
            n_fit += len(y)
            x_sum += x.sum(axis=0)
            x_sumsq += np.square(x).sum(axis=0)
            y_sum += float(y.sum())
            y_sumsq += float(np.square(y).sum())
            t_g = time.perf_counter()

            fit_norm_timings["build_feature_frame_seconds"] += t_f - t_e
            fit_norm_timings["float64_accumulation_seconds"] += t_g - t_f

            if measure_feature_subbreakdown:
                sub = _measure_feature_subcomponents(fit_df)
                for k, v in sub.items():
                    sub_timings[k] += v

    pass1_wall_seconds = time.perf_counter() - pass1_start
    pass1_net_seconds = sum(fit_norm_timings.values())

    if n_fit < 2:
        raise ValueError("normalization fit partition has fewer than two rows")
    x_mean = x_sum / n_fit
    x_std = np.sqrt(np.maximum(x_sumsq / n_fit - np.square(x_mean), 0.0))
    x_std[x_std < 1e-6] = 1.0
    y_mean = y_sum / n_fit
    y_std = float(np.sqrt(max(y_sumsq / n_fit - y_mean**2, 1e-12)))
    stats = NormalizationStats(feature_columns(), x_mean, x_std, y_mean, y_std, n_fit)

    # Pass 2: Simulated 1-epoch CPU data pass (1 fit pass + 1 validation pass, no CUDA)
    def _run_epoch_pass(target_partition: str) -> dict[str, Any]:
        timings = {
            "parquet_read_seconds": 0.0,
            "to_pandas_seconds": 0.0,
            "carry_concat_seconds": 0.0,
            "partition_labels_seconds": 0.0,
            "validation_mask_seconds": 0.0,
            "subset_slice_seconds": 0.0,
            "build_feature_frame_seconds": 0.0,
            "normalize_and_tensor_seconds": 0.0,
            "randperm_seconds": 0.0,
            "cpu_microbatch_gather_seconds": 0.0,
        }
        rows_seen = 0
        chunks_seen = 0
        t_pass_start = time.perf_counter()
        for frame, dt_pq, dt_pd, dt_carry in _iter_profiled_batches(parquet, batch_rows):
            timings["parquet_read_seconds"] += dt_pq
            timings["to_pandas_seconds"] += dt_pd
            timings["carry_concat_seconds"] += dt_carry
            if frame is None:
                continue
            chunks_seen += 1

            t_a = time.perf_counter()
            labels = partition_labels(frame, contract)
            t_b = time.perf_counter()
            val_mask = validation_mask(frame, seed, validation_ratio)
            t_c = time.perf_counter()
            if target_partition == "fit":
                mask = (labels == "train") & ~val_mask
            elif target_partition == "validation":
                mask = (labels == "train") & val_mask
            else:
                raise ValueError(f"unsupported partition: {target_partition}")
            selected = frame.loc[mask]
            t_d = time.perf_counter()

            timings["partition_labels_seconds"] += t_b - t_a
            timings["validation_mask_seconds"] += t_c - t_b
            timings["subset_slice_seconds"] += t_d - t_c

            if not selected.empty:
                t_e = time.perf_counter()
                x = build_feature_frame(selected).to_numpy(dtype=np.float32)
                t_f = time.perf_counter()
                x = ((x - stats.x_mean) / stats.x_std).astype(np.float32)
                y = (selected["value"].to_numpy(dtype=np.float32) - stats.y_mean) / stats.y_std
                x_tensor = torch.from_numpy(x)
                y_tensor = torch.from_numpy(y[:, None])
                t_g = time.perf_counter()

                timings["build_feature_frame_seconds"] += t_f - t_e
                timings["normalize_and_tensor_seconds"] += t_g - t_f
                rows_seen += len(y_tensor)

                if target_partition == "fit":
                    t_h = time.perf_counter()
                    order = torch.randperm(len(x_tensor))
                    t_i = time.perf_counter()
                    for start_idx in range(0, len(order), micro_batch):
                        idx = order[start_idx : start_idx + micro_batch]
                        _ = x_tensor[idx]
                        _ = y_tensor[idx]
                    t_j = time.perf_counter()
                    timings["randperm_seconds"] += t_i - t_h
                    timings["cpu_microbatch_gather_seconds"] += t_j - t_i

        wall = time.perf_counter() - t_pass_start
        return {
            "rows": rows_seen,
            "chunks": chunks_seen,
            "wall_seconds": wall,
            "components": timings,
        }

    fit_pass = _run_epoch_pass("fit")
    val_pass = _run_epoch_pass("validation")
    epoch_cpu_total = fit_pass["wall_seconds"] + val_pass["wall_seconds"]

    def _sum_comp(key: str) -> float:
        return float(fit_pass["components"][key] + val_pass["components"][key])

    agg_parquet_pandas = (
        _sum_comp("parquet_read_seconds")
        + _sum_comp("to_pandas_seconds")
        + _sum_comp("carry_concat_seconds")
    )
    agg_split_masks = (
        _sum_comp("partition_labels_seconds")
        + _sum_comp("validation_mask_seconds")
        + _sum_comp("subset_slice_seconds")
    )
    agg_features = _sum_comp("build_feature_frame_seconds")
    agg_normalize = _sum_comp("normalize_and_tensor_seconds")
    agg_shuffle_gather = _sum_comp("randperm_seconds") + _sum_comp("cpu_microbatch_gather_seconds")

    sub_total = sum(sub_timings.values())
    bool_total = (
        sub_timings["boolean_function_regex_loop_seconds"]
        + sub_timings["boolean_function_df_assign_seconds"]
    )
    numeric_onehot_total = (
        sub_timings["numeric_and_process_code_seconds"]
        + sub_timings["onehot_encoding_seconds"]
        + sub_timings["reorder_isna_cast_seconds"]
    )
    baseline_epoch_s = 2874.0 / 12.0

    report = {
        "schema_version": 1,
        "measured_or_extrapolated": "measured",
        "parquet": str(parquet),
        "manifest": str(manifest),
        "manifest_mode": manifest_contract["mode"],
        "seed": seed,
        "batch_rows": int(batch_rows),
        "micro_batch": int(micro_batch),
        "skip_dataset_hash": bool(skip_dataset_hash),
        "background_run_all_seed23_active": bg_flag,
        "background_detection_note": bg_note,
        "contract_and_hash_seconds": contract_and_hash_seconds,
        "fit_normalization_pass": {
            "n_fit": n_fit,
            "n_chunks": n_batches,
            "wall_seconds_excl_diag": pass1_net_seconds,
            "wall_seconds_incl_diag": pass1_wall_seconds,
            "components": fit_norm_timings,
            "iter_complete_table_batches_seconds": (
                fit_norm_timings["parquet_read_seconds"]
                + fit_norm_timings["to_pandas_seconds"]
                + fit_norm_timings["carry_concat_seconds"]
            ),
            "build_feature_frame_subbreakdown": {
                "measured": bool(measure_feature_subbreakdown),
                "total_diag_seconds": sub_total,
                "boolean_function_total_seconds": bool_total,
                "numeric_and_onehot_total_seconds": numeric_onehot_total,
                "components": sub_timings,
                "boolean_function_share_of_diag": bool_total / sub_total if sub_total > 0 else 0.0,
                "boolean_function_share_of_build_feature_frame": (
                    bool_total / fit_norm_timings["build_feature_frame_seconds"]
                    if fit_norm_timings["build_feature_frame_seconds"] > 0
                    else 0.0
                ),
            },
        },
        "simulated_epoch_cpu_data_pass": {
            "total_seconds": epoch_cpu_total,
            "fit_pass": fit_pass,
            "validation_pass": val_pass,
            "aggregated_components": {
                "parquet_read_to_pandas_carry_seconds": agg_parquet_pandas,
                "partition_labels_and_validation_mask_seconds": agg_split_masks,
                "build_feature_frame_seconds": agg_features,
                "normalize_and_tensor_seconds": agg_normalize,
                "randperm_and_cpu_gather_seconds": agg_shuffle_gather,
            },
            "component_shares": {
                "parquet_read_to_pandas_carry": agg_parquet_pandas / epoch_cpu_total if epoch_cpu_total > 0 else 0.0,
                "partition_labels_and_validation_mask": agg_split_masks / epoch_cpu_total if epoch_cpu_total > 0 else 0.0,
                "build_feature_frame": agg_features / epoch_cpu_total if epoch_cpu_total > 0 else 0.0,
                "normalize_and_tensor": agg_normalize / epoch_cpu_total if epoch_cpu_total > 0 else 0.0,
                "randperm_and_cpu_gather": agg_shuffle_gather / epoch_cpu_total if epoch_cpu_total > 0 else 0.0,
            },
        },
        "baseline_comparison": {
            "baseline_run_id": "unseen_cell_seed23_modelseed23",
            "baseline_total_seconds": 2874.0,
            "baseline_epochs": 12,
            "baseline_seconds_per_epoch": baseline_epoch_s,
            "cpu_data_fraction_of_baseline_epoch": epoch_cpu_total / baseline_epoch_s,
        },
    }
    _write_json_atomic(out_path, report)
    return report


def _rel_diff(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else abs(actual)
    return abs(actual - expected) / abs(expected)


def verify_cache_parity(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    parquet: Path | None = DEFAULT_PARQUET,
    manifest: Path = DEFAULT_MANIFEST,
    reference_metadata: Path | None = DEFAULT_REF_METADATA,
    ridge_config: Path | None = DEFAULT_RIDGE_CONFIG,
    out_path: Path = DEFAULT_OUT_DIR / "cache_parity.json",
    skip_dataset_hash: bool = False,
) -> dict[str, Any]:
    """Verify cache partition counts, NormalizationStats parity, and additional split row counts."""
    t_start = time.perf_counter()
    cache = load_feature_cache(
        cache_dir=cache_dir,
        parquet=parquet,
        verify_dataset_hash=not skip_dataset_hash,
        mmap_mode="r",
    )
    try:
        contract = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if contract.get("schema_version") != 1:
            raise ValueError("unsupported manifest schema_version")
        if contract.get("dataset_sha256") != cache.dataset_sha256:
            raise ValueError("manifest dataset_sha256 differs from cache")

        masks = compute_partition_masks(cache, contract, validation_ratio=0.1)
        counts = {
            "n_fit": int(masks["fit"].sum()),
            "n_val": int(masks["validation"].sum()),
            "n_test": int(masks["test"].sum()),
            "n_excluded": int(masks["excluded"].sum()),
        }
        if sum(counts.values()) != cache.n_rows:
            raise AssertionError(f"partition counts do not sum to n_rows ({counts} vs {cache.n_rows})")

        is_primary_unseen_cell_23 = (
            contract.get("mode") == "unseen_cell"
            and int(contract.get("split_seed", -1)) == 23
            and cache.n_rows == 12_073_208
        )
        if is_primary_unseen_cell_23:
            expected_counts = {
                "n_fit": 9_248_611,
                "n_val": 1_027_669,
                "n_test": 1_796_928,
                "n_excluded": 0,
            }
            if counts != expected_counts:
                raise AssertionError(f"unseen_cell_seed23 counts mismatch: {counts} != {expected_counts}")

        stats_f64 = fit_normalization_from_cache(cache, contract, use_value_f64=True)
        stats_f32 = fit_normalization_from_cache(cache, contract, use_value_f64=False)

        ref_comparison: dict[str, Any] = {"available": False}
        should_check_ref = reference_metadata is not None and Path(reference_metadata).exists() and (
            is_primary_unseen_cell_23 or Path(reference_metadata) != DEFAULT_REF_METADATA
        )
        if should_check_ref:
            ref_path = Path(reference_metadata)
            ref_payload = json.loads(ref_path.read_text(encoding="utf-8"))
            ref_norm = NormalizationStats.from_dict(ref_payload["normalization"])
            if stats_f64.feature_names != ref_norm.feature_names:
                raise AssertionError("feature_names mismatch vs reference metadata")
            if stats_f64.n_fit != ref_norm.n_fit:
                raise AssertionError(f"n_fit mismatch: {stats_f64.n_fit} != {ref_norm.n_fit}")

            x_mean_abs = np.abs(stats_f64.x_mean - ref_norm.x_mean)
            x_mean_rel = np.array([_rel_diff(a, b) for a, b in zip(stats_f64.x_mean, ref_norm.x_mean)])
            x_std_abs = np.abs(stats_f64.x_std - ref_norm.x_std)
            x_std_rel = np.array([_rel_diff(a, b) for a, b in zip(stats_f64.x_std, ref_norm.x_std)])

            y_mean_rel_f64 = _rel_diff(stats_f64.y_mean, ref_norm.y_mean)
            y_std_rel_f64 = _rel_diff(stats_f64.y_std, ref_norm.y_std)
            y_mean_rel_f32 = _rel_diff(stats_f32.y_mean, ref_norm.y_mean)
            y_std_rel_f32 = _rel_diff(stats_f32.y_std, ref_norm.y_std)

            if float(x_mean_rel.max()) >= 1e-9:
                raise AssertionError(f"x_mean max_rel_diff={float(x_mean_rel.max())} >= 1e-9")
            if float(x_std_rel.max()) >= 1e-9:
                raise AssertionError(f"x_std max_rel_diff={float(x_std_rel.max())} >= 1e-9")
            if y_mean_rel_f64 >= 1e-12 or y_std_rel_f64 >= 1e-12:
                raise AssertionError(
                    f"value_f64 normalization diff >= 1e-12: y_mean={y_mean_rel_f64}, y_std={y_std_rel_f64}"
                )
            if y_mean_rel_f32 >= 1e-6 or y_std_rel_f32 >= 1e-6:
                raise AssertionError(
                    f"value_f32 normalization diff >= 1e-6: y_mean={y_mean_rel_f32}, y_std={y_std_rel_f32}"
                )

            ref_comparison = {
                "available": True,
                "reference_path": str(ref_path),
                "n_fit_match": True,
                "x_mean_max_abs_diff": float(x_mean_abs.max()),
                "x_mean_max_rel_diff": float(x_mean_rel.max()),
                "x_std_max_abs_diff": float(x_std_abs.max()),
                "x_std_max_rel_diff": float(x_std_rel.max()),
                "y_mean_f64_abs_diff": float(abs(stats_f64.y_mean - ref_norm.y_mean)),
                "y_mean_f64_rel_diff": float(y_mean_rel_f64),
                "y_std_f64_abs_diff": float(abs(stats_f64.y_std - ref_norm.y_std)),
                "y_std_f64_rel_diff": float(y_std_rel_f64),
                "y_mean_f32_abs_diff": float(abs(stats_f32.y_mean - ref_norm.y_mean)),
                "y_mean_f32_rel_diff": float(y_mean_rel_f32),
                "y_std_f32_abs_diff": float(abs(stats_f32.y_std - ref_norm.y_std)),
                "y_std_f32_rel_diff": float(y_std_rel_f32),
            }

        additional_checks: dict[str, Any] = {}
        if cache.n_rows == 12_073_208:
            ridge_expected_test: dict[str, int] = {}
            if ridge_config is not None and Path(ridge_config).exists():
                rc = json.loads(Path(ridge_config).read_text(encoding="utf-8"))
                for pair in rc.get("pairs", []):
                    ridge_expected_test[pair["run_id"]] = int(pair["expected_test_rows"])

            candidate_splits = [
                (
                    "random_point_seed23",
                    Path("experiments/asap7_generalization_v1/manifests/random_point_seed23.json"),
                    Path("experiments/asap7_generalization_v1/runs/random_point_seed23_modelseed23/evaluation/metrics.json"),
                ),
                (
                    "unseen_corner_pvt0_FF",
                    Path("experiments/asap7_generalization_v1/manifests/unseen_corner_pvt0_FF.json"),
                    Path("experiments/asap7_generalization_v1/runs/unseen_corner_pvt0_FF_modelseed23/evaluation/metrics.json"),
                ),
                (
                    "joint_seed23_pvt0_FF",
                    Path("experiments/asap7_generalization_v1/manifests/joint_seed23_pvt0_FF.json"),
                    Path("experiments/asap7_generalization_v1/runs/joint_seed23_pvt0_FF_modelseed23/evaluation/metrics.json"),
                ),
            ]
            for name, m_path, metrics_path in candidate_splits:
                if not m_path.exists():
                    continue
                c_sub = json.loads(m_path.read_text(encoding="utf-8"))
                sub_masks = compute_partition_masks(cache, c_sub, validation_ratio=0.1)
                n_fit_sub = int(sub_masks["fit"].sum())
                n_val_sub = int(sub_masks["validation"].sum())
                n_test_sub = int(sub_masks["test"].sum())
                n_excl_sub = int(sub_masks["excluded"].sum())
                expected_n_test = None
                source_ref = None
                if metrics_path.exists():
                    m_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
                    expected_n_test = int(m_payload["micro"]["n"])
                    source_ref = str(metrics_path)
                elif f"{name}_modelseed23" in ridge_expected_test:
                    expected_n_test = ridge_expected_test[f"{name}_modelseed23"]
                    source_ref = str(ridge_config)
                if expected_n_test is not None and n_test_sub != expected_n_test:
                    raise AssertionError(
                        f"{name} n_test mismatch: cached={n_test_sub} expected={expected_n_test}"
                    )
                additional_checks[name] = {
                    "manifest": str(m_path),
                    "mode": c_sub["mode"],
                    "n_fit": n_fit_sub,
                    "n_val": n_val_sub,
                    "n_test": n_test_sub,
                    "n_excluded": n_excl_sub,
                    "expected_n_test": expected_n_test,
                    "expected_source": source_ref,
                    "n_test_match": (n_test_sub == expected_n_test) if expected_n_test is not None else None,
                }

        verify_seconds = time.perf_counter() - t_start
        report = {
            "schema_version": 1,
            "cache_dir": str(cache_dir),
            "manifest": str(manifest),
            "dataset_sha256": cache.dataset_sha256,
            "n_rows": cache.n_rows,
            "n_features": cache.n_features,
            "n_chunks": int(len(cache.chunk_lengths_i64)),
            "order_matches_parquet": cache.order_matches_parquet,
            "build_seconds": cache.manifest.get("build_seconds"),
            "verify_seconds": verify_seconds,
            "primary_partition_counts": counts,
            "normalization_f64": stats_f64.to_dict(),
            "normalization_f32": stats_f32.to_dict(),
            "reference_comparison": ref_comparison,
            "additional_split_checks": additional_checks,
            "files": cache.manifest.get("files", {}),
        }
        _write_json_atomic(out_path, report)
        return report
    finally:
        cache.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NLDM feature cache builder and CPU profiler")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_io(p: argparse.ArgumentParser) -> None:
        p.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
        p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
        p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
        p.add_argument("--batch-rows", type=int, default=250_000)
        p.add_argument("--skip-dataset-hash", action="store_true")

    p_prof = sub.add_parser("cpu-profile", help="Profile CPU pipeline bottlenecks without CUDA")
    _add_common_io(p_prof)
    p_prof.add_argument("--micro-batch", type=int, default=8192)
    p_prof.add_argument("--background-active", choices=("true", "false", "unknown"), default="unknown")
    p_prof.add_argument("--no-feature-subbreakdown", action="store_true")

    p_build = sub.add_parser("build-cache", help="Atomically build precomputed float32 feature cache")
    _add_common_io(p_build)

    p_ver = sub.add_parser("verify-cache", help="Verify cache partition counts and normalization parity")
    _add_common_io(p_ver)
    p_ver.add_argument("--reference-metadata", type=Path, default=DEFAULT_REF_METADATA)
    p_ver.add_argument("--ridge-config", type=Path, default=DEFAULT_RIDGE_CONFIG)

    p_all = sub.add_parser("all", help="Run cpu-profile, build-cache, and verify-cache sequentially")
    _add_common_io(p_all)
    p_all.add_argument("--micro-batch", type=int, default=8192)
    p_all.add_argument("--background-active", choices=("true", "false", "unknown"), default="unknown")
    p_all.add_argument("--no-feature-subbreakdown", action="store_true")
    p_all.add_argument("--reference-metadata", type=Path, default=DEFAULT_REF_METADATA)
    p_all.add_argument("--ridge-config", type=Path, default=DEFAULT_RIDGE_CONFIG)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "cpu-profile":
        res = profile_cpu_pipeline(
            parquet=args.parquet,
            manifest=args.manifest,
            out_path=args.out_dir / "cpu_bottleneck.json",
            batch_rows=args.batch_rows,
            micro_batch=args.micro_batch,
            skip_dataset_hash=args.skip_dataset_hash,
            background_active=args.background_active,
            measure_feature_subbreakdown=not args.no_feature_subbreakdown,
        )
        print(json.dumps({
            "command": "cpu-profile",
            "out": str(args.out_dir / "cpu_bottleneck.json"),
            "fit_norm_seconds": res["fit_normalization_pass"]["wall_seconds_excl_diag"],
            "simulated_epoch_cpu_seconds": res["simulated_epoch_cpu_data_pass"]["total_seconds"],
        }, indent=2))
    elif args.command == "build-cache":
        manifest = build_feature_cache(
            parquet=args.parquet,
            cache_dir=args.cache_dir,
            batch_rows=args.batch_rows,
        )
        print(json.dumps({
            "command": "build-cache",
            "cache_dir": str(args.cache_dir),
            "n_rows": manifest["n_rows"],
            "n_features": manifest["n_features"],
            "n_chunks": manifest["n_chunks"],
            "order_matches_parquet": manifest["order_matches_parquet"],
            "build_seconds": manifest["build_seconds"],
        }, indent=2))
    elif args.command == "verify-cache":
        res = verify_cache_parity(
            cache_dir=args.cache_dir,
            parquet=args.parquet,
            manifest=args.manifest,
            reference_metadata=args.reference_metadata,
            ridge_config=args.ridge_config,
            out_path=args.out_dir / "cache_parity.json",
            skip_dataset_hash=args.skip_dataset_hash,
        )
        print(json.dumps({
            "command": "verify-cache",
            "out": str(args.out_dir / "cache_parity.json"),
            "primary_partition_counts": res["primary_partition_counts"],
            "reference_comparison": res["reference_comparison"],
            "additional_split_checks": res["additional_split_checks"],
        }, indent=2))
    elif args.command == "all":
        prof_res = profile_cpu_pipeline(
            parquet=args.parquet,
            manifest=args.manifest,
            out_path=args.out_dir / "cpu_bottleneck.json",
            batch_rows=args.batch_rows,
            micro_batch=args.micro_batch,
            skip_dataset_hash=args.skip_dataset_hash,
            background_active=args.background_active,
            measure_feature_subbreakdown=not args.no_feature_subbreakdown,
        )
        build_res = build_feature_cache(
            parquet=args.parquet,
            cache_dir=args.cache_dir,
            batch_rows=args.batch_rows,
        )
        ver_res = verify_cache_parity(
            cache_dir=args.cache_dir,
            parquet=args.parquet,
            manifest=args.manifest,
            reference_metadata=args.reference_metadata,
            ridge_config=args.ridge_config,
            out_path=args.out_dir / "cache_parity.json",
            skip_dataset_hash=args.skip_dataset_hash,
        )
        print(json.dumps({
            "command": "all",
            "cpu_profile_out": str(args.out_dir / "cpu_bottleneck.json"),
            "cache_dir": str(args.cache_dir),
            "cache_parity_out": str(args.out_dir / "cache_parity.json"),
            "simulated_epoch_cpu_seconds": prof_res["simulated_epoch_cpu_data_pass"]["total_seconds"],
            "build_seconds": build_res["build_seconds"],
            "primary_partition_counts": ver_res["primary_partition_counts"],
            "reference_comparison": ver_res["reference_comparison"],
        }, indent=2))


if __name__ == "__main__":
    main()
