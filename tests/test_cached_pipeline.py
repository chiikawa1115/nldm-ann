"""Black-box acceptance and regression tests for cached NLDM training pipeline.

Never reads the production 12M-row Parquet; uses compact synthetic fixtures in tmp_path.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

import evaluate_global
from feature_cache import (
    CACHE_ARRAY_FILES,
    CACHE_SCHEMA_VERSION,
    build_feature_cache,
    compute_partition_labels,
    compute_partition_masks,
    compute_validation_mask,
    fit_normalization_from_cache,
    load_feature_cache,
)
from features import build_feature_frame, feature_columns
from global_engine import (
    file_sha256,
    fit_normalization,
    iter_complete_table_batches,
    partition_labels,
    validation_mask,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_frame(
    pvts: list[tuple[str, float, float, float]] | None = None,
    cells: list[dict[str, Any]] | None = None,
    table_types: tuple[str, ...] = ("cell_rise", "fall_transition"),
    slews: tuple[float, ...] = (1.0, 2.0, 4.0),
    loads: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    when_value: Any = "",
) -> pd.DataFrame:
    """Build a synthetic multi-cell, multi-PVT, multi-table dataset (12 rows/table by default)."""
    if pvts is None:
        pvts = [
            ("FF", 1.0, 0.77, 0.0),
            ("TT", 0.0, 0.70, 25.0),
            ("SS", -1.0, 0.63, 100.0),
        ]
    if cells is None:
        cells = [
            {
                "cell": "INVx1_ASAP7_75t_R",
                "cell_base": "INVx1_ASAP7_75t",
                "logic_class": "INV",
                "vt_class": "RVT",
                "drive_strength": 1.0,
                "related_pin_cap_ff": 0.5,
                "logic_function": "!A",
                "n_input_pins": 1,
                "n_output_pins": 1,
            },
            {
                "cell": "NAND2x2_ASAP7_75t_SL",
                "cell_base": "NAND2x2_ASAP7_75t",
                "logic_class": "NAND",
                "vt_class": "SLVT",
                "drive_strength": 2.0,
                "related_pin_cap_ff": 0.8,
                "logic_function": "!(A & B)",
                "n_input_pins": 2,
                "n_output_pins": 1,
            },
            {
                "cell": "OR2x2_ASAP7_75t_L",
                "cell_base": "OR2x2_ASAP7_75t",
                "logic_class": "OR",
                "vt_class": "LVT",
                "drive_strength": float("nan"),
                "related_pin_cap_ff": float("nan"),
                "logic_function": "(A | B)",
                "n_input_pins": 2,
                "n_output_pins": 1,
            },
            {
                "cell": "XOR2x1_ASAP7_75t_R",
                "cell_base": "XOR2x1_ASAP7_75t",
                "logic_class": "XOR",
                "vt_class": "RVT",
                "drive_strength": 1.0,
                "related_pin_cap_ff": 0.4,
                "logic_function": "(A ^ B)",
                "n_input_pins": 2,
                "n_output_pins": 1,
            },
        ]

    rows: list[dict[str, Any]] = []
    for pvt_idx, (corner, process, voltage, temp) in enumerate(pvts):
        for cell_idx, cell_spec in enumerate(cells):
            for tbl_idx, table_type in enumerate(table_types):
                for slew in slews:
                    for load in loads:
                        log_slew = float(np.log(slew))
                        log_load = float(np.log(load))
                        val = (
                            1.5
                            + 0.85 * log_slew
                            + 0.55 * log_load
                            + 0.25 * process
                            + 0.15 * cell_idx
                            + 0.10 * tbl_idx
                            + 0.05 * pvt_idx
                        )
                        rows.append(
                            {
                                "lib_file": f"demo_{cell_spec['vt_class']}_{corner}.lib",
                                "library_name": f"demo_{cell_spec['vt_class']}",
                                "corner": corner,
                                "nom_process": process,
                                "nom_voltage_v": voltage,
                                "nom_temperature_c": temp,
                                "cell": cell_spec["cell"],
                                "cell_base": cell_spec["cell_base"],
                                "output_pin": "Y",
                                "related_pin": "A",
                                "timing_sense": "positive_unate",
                                "timing_type": "combinational",
                                "when": when_value,
                                "table_type": table_type,
                                "template": f"delay_{len(slews)}x{len(loads)}",
                                "slew": float(slew),
                                "load": float(load),
                                "log_slew": log_slew,
                                "log_load": log_load,
                                "value": float(val),
                                "logic_function": cell_spec["logic_function"],
                                "logic_class": cell_spec["logic_class"],
                                "drive_strength": cell_spec["drive_strength"],
                                "vt_class": cell_spec["vt_class"],
                                "related_pin_cap_ff": cell_spec["related_pin_cap_ff"],
                                "n_input_pins": cell_spec["n_input_pins"],
                                "n_output_pins": cell_spec["n_output_pins"],
                            }
                        )
    return pd.DataFrame(rows)


def _write_synthetic_project(tmp_path: Path, batch_rows: int = 10) -> dict[str, Any]:
    df = _synthetic_frame()
    parquet_path = tmp_path / "synthetic_nldm.parquet"
    df.to_parquet(parquet_path, index=False)
    cache_dir = tmp_path / "cache"
    manifest = build_feature_cache(parquet_path, cache_dir=cache_dir, batch_rows=batch_rows)
    dataset_sha = file_sha256(parquet_path)
    return {
        "df": df,
        "parquet": parquet_path,
        "cache_dir": cache_dir,
        "cache_manifest": manifest,
        "dataset_sha256": dataset_sha,
        "batch_rows": batch_rows,
    }


def _run_train_cli(monkeypatch: pytest.MonkeyPatch, cli_args: list[str]) -> Any:
    import train_global_cached

    sig = inspect.signature(train_global_cached.main)
    if len(sig.parameters) >= 1:
        return train_global_cached.main(cli_args)
    monkeypatch.setattr(sys, "argv", ["train_global_cached.py", *cli_args])
    return train_global_cached.main()


def _run_evaluate_cli(monkeypatch: pytest.MonkeyPatch, cli_args: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate_global.py", *cli_args])
    evaluate_global.main()


def test_cache_build_and_row_parity(tmp_path: Path) -> None:
    proj = _write_synthetic_project(tmp_path, batch_rows=10)
    parquet_path = proj["parquet"]
    cache_dir = proj["cache_dir"]
    manifest = proj["cache_manifest"]

    # No leftover *.tmp.npy artifacts
    assert not list(cache_dir.glob("*.tmp.npy"))
    assert (cache_dir / "cache_manifest.json").is_file()

    # Validate manifest schema
    assert manifest["schema_version"] == CACHE_SCHEMA_VERSION
    assert manifest["dataset_sha256"] == proj["dataset_sha256"]
    assert manifest["n_rows"] == len(proj["df"]) == 288
    assert manifest["n_features"] == 42
    assert manifest["feature_names"] == feature_columns()
    assert manifest["batch_rows_built"] == 10
    assert manifest["order_matches_parquet"] is True
    assert manifest["n_arcs"] == 24
    assert len(manifest["cell_base_vocab"]) == 4
    assert len(manifest["pvt_vocab"]) == 3
    for name in CACHE_ARRAY_FILES:
        arr_path = cache_dir / name
        assert arr_path.is_file()
        assert manifest["files"][name]["bytes"] == arr_path.stat().st_size
        assert manifest["files"][name]["sha256"] == file_sha256(arr_path)

    # Stream directly with iter_complete_table_batches(batch_rows=10) where 12-row tables cross boundaries
    batches = list(iter_complete_table_batches(parquet_path, batch_rows=10))
    expected_chunks = [len(b) for b in batches]
    expected_df = pd.concat(batches, ignore_index=True)
    expected_x = build_feature_frame(expected_df).to_numpy(dtype=np.float32)

    cache = load_feature_cache(cache_dir, parquet=parquet_path, verify_dataset_hash=True, mmap_mode="r")
    try:
        assert np.array_equal(np.asarray(cache.features_f32), expected_x)
        assert np.array_equal(np.asarray(cache.value_f64), expected_df["value"].to_numpy(dtype=np.float64))
        assert np.array_equal(np.asarray(cache.value_f32), expected_df["value"].to_numpy(dtype=np.float32))
        assert np.array_equal(cache.chunk_lengths_i64, np.asarray(expected_chunks, dtype=np.int64))
        assert cache.chunk_lengths_i64.sum() == len(expected_df)
        assert len(expected_chunks) == manifest["n_chunks"]

        arc_ids = np.asarray(cache.arc_id_i32)
        assert arc_ids.dtype == np.int32
        assert np.array_equal(arc_ids, np.repeat(np.arange(24, dtype=np.int32), 12))
    finally:
        cache.close()

    # Verify dataset SHA-256 mismatch detection on load
    other_parquet = tmp_path / "other.parquet"
    proj["df"].iloc[:20].to_parquet(other_parquet, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        load_feature_cache(cache_dir, parquet=other_parquet, verify_dataset_hash=True, mmap_mode="r")

    # Verify arc_id matches global_engine's pd.factorize(MultiIndex) when an ARC_COLS column contains NaN/None
    nan_df = _synthetic_frame(
        pvts=[("FF", 1.0, 0.77, 0.0)],
        cells=[
            {
                "cell": "INVx1_ASAP7_75t_R",
                "cell_base": "INVx1_ASAP7_75t",
                "logic_class": "INV",
                "vt_class": "RVT",
                "drive_strength": 1.0,
                "related_pin_cap_ff": 0.5,
                "logic_function": "!A",
                "n_input_pins": 1,
                "n_output_pins": 1,
            }
        ],
        table_types=("cell_rise",),
        when_value=None,
    )
    nan_parquet = tmp_path / "nan_arc.parquet"
    nan_df.to_parquet(nan_parquet, index=False)
    nan_cache_dir = tmp_path / "nan_cache"
    build_feature_cache(nan_parquet, cache_dir=nan_cache_dir, batch_rows=5)
    nan_cache = load_feature_cache(nan_cache_dir, mmap_mode="r")
    try:
        from experiment import ARC_COLS
        expected_codes, _ = pd.factorize(pd.MultiIndex.from_frame(nan_df[ARC_COLS]), sort=False)
        assert np.array_equal(np.asarray(nan_cache.arc_id_i32), expected_codes.astype(np.int32))
    finally:
        nan_cache.close()

    # Verify non-contiguous ARC_COLS across batches raises ValueError
    full_df = _synthetic_frame(
        pvts=[("FF", 1.0, 0.77, 0.0)],
        table_types=("cell_rise",),
    )
    # Split table 0 (rows 0..11) across table 1 (rows 12..23): T0[:6], T1[:6], T0[6:]
    non_contig = pd.concat(
        [full_df.iloc[0:6], full_df.iloc[12:18], full_df.iloc[6:12]],
        ignore_index=True,
    )
    bad_parquet = tmp_path / "non_contig.parquet"
    non_contig.to_parquet(bad_parquet, index=False)
    with pytest.raises(ValueError, match="non-contiguous ARC_COLS"):
        build_feature_cache(bad_parquet, cache_dir=tmp_path / "bad_cache", batch_rows=5)


def test_partition_and_validation_masks_all_modes(tmp_path: Path) -> None:
    proj = _write_synthetic_project(tmp_path, batch_rows=10)
    parquet_path = proj["parquet"]
    ordered_df = pd.concat(list(iter_complete_table_batches(parquet_path, batch_rows=10)), ignore_index=True)
    sha = proj["dataset_sha256"]

    contracts = [
        {
            "schema_version": 1,
            "mode": "random_point",
            "split_seed": 23,
            "point_test_ratio": 0.2,
            "dataset_sha256": sha,
        },
        {
            "schema_version": 1,
            "mode": "unseen_cell",
            "split_seed": 23,
            "heldout_cell_bases": ["NAND2x2_ASAP7_75t"],
            "dataset_sha256": sha,
        },
        {
            "schema_version": 1,
            "mode": "unseen_corner",
            "fold": 0,
            "heldout_pvt": {
                "corner": "FF",
                "nom_process": 1.0,
                "nom_voltage_v": 0.77,
                "nom_temperature_c": 0.0,
            },
            "dataset_sha256": sha,
        },
        {
            "schema_version": 1,
            "mode": "joint_unseen",
            "split_seed": 23,
            "heldout_cell_bases": ["NAND2x2_ASAP7_75t"],
            "heldout_pvt": {
                "corner": "FF",
                "nom_process": 1.0,
                "nom_voltage_v": 0.77,
                "nom_temperature_c": 0.0,
            },
            "dataset_sha256": sha,
        },
    ]

    cache = load_feature_cache(proj["cache_dir"], mmap_mode="r")
    try:
        for contract in contracts:
            expected_labels = partition_labels(ordered_df, contract)
            actual_labels = compute_partition_labels(cache, contract)
            assert np.array_equal(actual_labels, expected_labels)

            seed = int(contract.get("split_seed", contract.get("fold", 0)))
            expected_val = validation_mask(ordered_df, seed, ratio=0.1)
            actual_val = compute_validation_mask(cache, seed, ratio=0.1)
            assert np.array_equal(actual_val, expected_val)

            masks = compute_partition_masks(cache, contract, validation_ratio=0.1)
            assert np.array_equal(masks["fit"], (expected_labels == "train") & ~expected_val)
            assert np.array_equal(masks["validation"], (expected_labels == "train") & expected_val)
            assert np.array_equal(masks["test"], expected_labels == "test")
            assert np.array_equal(masks["excluded"], expected_labels == "excluded")
            assert (
                int(masks["fit"].sum() + masks["validation"].sum() + masks["test"].sum() + masks["excluded"].sum())
                == cache.n_rows
            )

            # _run_seed overrides split_seed/fold for validation mask
            run_contract = {**contract, "_run_seed": 99}
            run_masks = compute_partition_masks(cache, run_contract, validation_ratio=0.1)
            expected_val_99 = validation_mask(ordered_df, 99, ratio=0.1)
            assert np.array_equal(run_masks["validation"], (expected_labels == "train") & expected_val_99)

        # _pvt_mask zero-match edge case
        zero_match_contract = {
            "schema_version": 1,
            "mode": "unseen_corner",
            "fold": 0,
            "heldout_pvt": {
                "corner": "FF",
                "nom_process": 1.0,
                "nom_voltage_v": 0.99,
                "nom_temperature_c": 0.0,
            },
            "dataset_sha256": sha,
        }
        assert np.array_equal(
            compute_partition_labels(cache, zero_match_contract),
            partition_labels(ordered_df, zero_match_contract),
        )
        assert np.all(compute_partition_labels(cache, zero_match_contract) == "train")
    finally:
        cache.close()

    # _pvt_mask multi-match edge case (two PVT entries within atol=1e-12)
    multi_df = _synthetic_frame(
        pvts=[
            ("FF", 1.0, 0.77, 0.0),
            ("FF", 1.0, 0.77 + 5e-13, 0.0),
            ("SS", -1.0, 0.63, 100.0),
        ],
        table_types=("cell_rise",),
    )
    multi_parquet = tmp_path / "multi_pvt.parquet"
    multi_df.to_parquet(multi_parquet, index=False)
    multi_cache_dir = tmp_path / "multi_cache"
    build_feature_cache(multi_parquet, cache_dir=multi_cache_dir, batch_rows=10)
    multi_ordered = pd.concat(list(iter_complete_table_batches(multi_parquet, batch_rows=10)), ignore_index=True)

    multi_cache = load_feature_cache(multi_cache_dir, mmap_mode="r")
    try:
        assert len(multi_cache.pvt_vocab) == 3
        for mode in ("unseen_corner", "joint_unseen"):
            c = {
                "schema_version": 1,
                "mode": mode,
                "split_seed": 23,
                "heldout_cell_bases": ["NAND2x2_ASAP7_75t"],
                "heldout_pvt": {
                    "corner": "FF",
                    "nom_process": 1.0,
                    "nom_voltage_v": 0.77,
                    "nom_temperature_c": 0.0,
                },
            }
            actual = compute_partition_labels(multi_cache, c)
            expected = partition_labels(multi_ordered, c)
            assert np.array_equal(actual, expected)
            # Both 0.77 and 0.77+5e-13 rows are matched as heldout PVT
            assert (actual == "test").sum() > 0
    finally:
        multi_cache.close()


def test_cached_normalization_matches_global_engine(tmp_path: Path) -> None:
    proj = _write_synthetic_project(tmp_path, batch_rows=10)
    parquet_path = proj["parquet"]
    sha = proj["dataset_sha256"]

    contracts = [
        {
            "schema_version": 1,
            "mode": "unseen_cell",
            "split_seed": 23,
            "heldout_cell_bases": ["NAND2x2_ASAP7_75t"],
            "dataset_sha256": sha,
        },
        {
            "schema_version": 1,
            "mode": "random_point",
            "split_seed": 23,
            "point_test_ratio": 0.2,
            "dataset_sha256": sha,
        },
    ]

    cache = load_feature_cache(proj["cache_dir"], mmap_mode="r")
    try:
        for contract in contracts:
            ref = fit_normalization(parquet_path, contract, batch_rows=10)
            stats_f64 = fit_normalization_from_cache(cache, contract, use_value_f64=True)
            stats_f32 = fit_normalization_from_cache(cache, contract, use_value_f64=False)

            assert stats_f64.feature_names == ref.feature_names
            assert stats_f64.n_fit == ref.n_fit
            np.testing.assert_allclose(stats_f64.x_mean, ref.x_mean, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(stats_f64.x_std, ref.x_std, rtol=1e-12, atol=1e-12)
            assert np.isclose(stats_f64.y_mean, ref.y_mean, rtol=1e-12, atol=1e-12)
            assert np.isclose(stats_f64.y_std, ref.y_std, rtol=1e-12, atol=1e-12)

            assert stats_f32.n_fit == ref.n_fit
            np.testing.assert_allclose(stats_f32.x_mean, ref.x_mean, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(stats_f32.x_std, ref.x_std, rtol=1e-12, atol=1e-12)
            assert np.isclose(stats_f32.y_mean, ref.y_mean, rtol=1e-5, atol=1e-6)
            assert np.isclose(stats_f32.y_std, ref.y_std, rtol=1e-5, atol=1e-6)

        # max_rows parity check
        ref_cap = fit_normalization(parquet_path, contracts[0], batch_rows=10, max_rows=45)
        cached_cap = fit_normalization_from_cache(cache, contracts[0], max_rows=45, use_value_f64=True)
        assert cached_cap.n_fit == ref_cap.n_fit == 45
        np.testing.assert_allclose(cached_cap.x_mean, ref_cap.x_mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cached_cap.x_std, ref_cap.x_std, rtol=1e-12, atol=1e-12)
        assert np.isclose(cached_cap.y_mean, ref_cap.y_mean, rtol=1e-12, atol=1e-12)
        assert np.isclose(cached_cap.y_std, ref_cap.y_std, rtol=1e-12, atol=1e-12)
    finally:
        cache.close()


def test_cached_training_modes_and_eval_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _write_synthetic_project(tmp_path, batch_rows=10)
    parquet_path = proj["parquet"]
    cache_dir = proj["cache_dir"]

    contract = {
        "schema_version": 1,
        "mode": "unseen_cell",
        "split_seed": 23,
        "heldout_cell_bases": ["NAND2x2_ASAP7_75t", "XOR2x1_ASAP7_75t"],
        "dataset_sha256": proj["dataset_sha256"],
    }
    manifest_path = tmp_path / "unseen_cell_seed23.json"
    manifest_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    manifest_sha = file_sha256(manifest_path)

    # 1. Invalid combination: mmap + global must raise ValueError
    with pytest.raises(ValueError):
        _run_train_cli(
            monkeypatch,
            [
                "--cache-dir", str(cache_dir),
                "--manifest", str(manifest_path),
                "--out", str(tmp_path / "invalid_mmap_global" / "model.pt"),
                "--cache-mode", "mmap",
                "--shuffle-mode", "global",
                "--epochs", "1",
                "--micro-batch", "16",
                "--device", "cpu",
                "--skip-dataset-hash",
            ],
        )

    # 2. Empty validation partition (best_state is None) must raise RuntimeError
    tiny_df = _synthetic_frame(
        pvts=[("FF", 1.0, 0.77, 0.0)],
        cells=[
            {
                "cell": "INVx1_ASAP7_75t_R",
                "cell_base": "INVx1_ASAP7_75t",
                "logic_class": "INV",
                "vt_class": "RVT",
                "drive_strength": 1.0,
                "related_pin_cap_ff": 0.5,
                "logic_function": "!A",
                "n_input_pins": 1,
                "n_output_pins": 1,
            },
            {
                "cell": "NAND2x2_ASAP7_75t_SL",
                "cell_base": "NAND2x2_ASAP7_75t",
                "logic_class": "NAND",
                "vt_class": "SLVT",
                "drive_strength": 2.0,
                "related_pin_cap_ff": 0.8,
                "logic_function": "!(A & B)",
                "n_input_pins": 2,
                "n_output_pins": 1,
            },
        ],
        table_types=("cell_rise",),
        slews=(1.0, 2.0),
        loads=(1.0, 2.0),  # 4 rows per table -> 4 train rows, 4 test rows
    )
    tiny_parquet = tmp_path / "tiny_empty_val.parquet"
    tiny_df.to_parquet(tiny_parquet, index=False)
    tiny_cache_dir = tmp_path / "tiny_cache"
    build_feature_cache(tiny_parquet, cache_dir=tiny_cache_dir, batch_rows=4)
    tiny_cache = load_feature_cache(tiny_cache_dir, mmap_mode="r")
    try:
        empty_val_seed = None
        for cand_seed in range(500):
            if not compute_validation_mask(tiny_cache, cand_seed, ratio=0.1).any():
                empty_val_seed = cand_seed
                break
        assert empty_val_seed is not None
    finally:
        tiny_cache.close()

    tiny_contract = {
        "schema_version": 1,
        "mode": "unseen_cell",
        "split_seed": int(empty_val_seed),
        "heldout_cell_bases": ["NAND2x2_ASAP7_75t"],
        "dataset_sha256": file_sha256(tiny_parquet),
    }
    tiny_manifest = tmp_path / "tiny_manifest.json"
    tiny_manifest.write_text(json.dumps(tiny_contract, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="no finite loss"):
        _run_train_cli(
            monkeypatch,
            [
                "--cache-dir", str(tiny_cache_dir),
                "--manifest", str(tiny_manifest),
                "--out", str(tmp_path / "empty_val_run" / "model.pt"),
                "--seed", str(empty_val_seed),
                "--cache-mode", "cpu_pinned",
                "--shuffle-mode", "chunked",
                "--epochs", "1",
                "--micro-batch", "4",
                "--hidden-dims", "8", "4",
                "--device", "cpu",
                "--skip-dataset-hash",
            ],
        )

    # 3. Smoke-train across all valid cache_mode/shuffle_mode pairs on CPU (and CUDA if available)
    modes = [
        ("mmap", "chunked"),
        ("cpu_pinned", "chunked"),
        ("cpu_pinned", "global"),
        ("gpu_resident", "chunked"),
        ("gpu_resident", "global"),
    ]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    for device in devices:
        for cache_mode, shuffle_mode in modes:
            run_dir = tmp_path / f"run_{device}_{cache_mode}_{shuffle_mode}"
            out_pt = run_dir / "model.pt"
            eval_out = run_dir / "cached_eval"
            _run_train_cli(
                monkeypatch,
                [
                    "--cache-dir", str(cache_dir),
                    "--manifest", str(manifest_path),
                    "--out", str(out_pt),
                    "--seed", "23",
                    "--epochs", "2",
                    "--patience", "8",
                    "--micro-batch", "16",
                    "--eval-batch-size", "7",
                    "--lr", "1e-3",
                    "--weight-decay", "1e-5",
                    "--hidden-dims", "16", "8",
                    "--device", device,
                    "--cache-mode", cache_mode,
                    "--shuffle-mode", shuffle_mode,
                    "--eval-out", str(eval_out),
                    "--skip-dataset-hash",
                ],
            )

            assert out_pt.is_file()
            history_path = out_pt.with_suffix(".history.json")
            assert history_path.is_file()

            ckpt = torch.load(out_pt, map_location="cpu", weights_only=False)
            assert ckpt["schema_version"] == 1
            assert ckpt["model_class"] == "FeatureConditionedNldm"
            assert list(ckpt["hidden_dims"]) == [16, 8]
            assert ckpt["contract"] == contract
            assert "_run_seed" not in ckpt["contract"]
            assert ckpt["manifest_sha256"] == manifest_sha
            assert int(ckpt["seed"]) == 23
            assert np.isfinite(ckpt["best_validation_mse_norm"])
            assert len(ckpt["history"]) == 2
            for row in ckpt["history"]:
                assert np.isfinite(row["fit_mse_norm"])
                assert np.isfinite(row["validation_mse_norm"])
            assert json.loads(history_path.read_text(encoding="utf-8")) == ckpt["history"]
            for key in (
                "model_state",
                "normalization",
                "manifest_path",
                "runtime_seconds",
                "device",
                "torch_version",
                "python_version",
                "package_versions",
                "training_config",
            ):
                assert key in ckpt

            cached_metrics_path = eval_out / "metrics.json" if eval_out.is_dir() else eval_out
            assert cached_metrics_path.is_file()

        # 4. Verify evaluate_global.py directly loads model.pt and matches cached --eval-out
        # Also verify eval_batch_size=7 vs eval_batch_size=10000 chunked eval parity
        small_eval_dir = tmp_path / f"run_{device}_gpu_resident_global" / "cached_eval"
        small_metrics_path = small_eval_dir / "metrics.json" if small_eval_dir.is_dir() else small_eval_dir
        cached_metrics = json.loads(small_metrics_path.read_text(encoding="utf-8"))

        large_eval_run = tmp_path / f"run_{device}_large_eval_batch"
        large_eval_out = large_eval_run / "cached_eval"
        _run_train_cli(
            monkeypatch,
            [
                "--cache-dir", str(cache_dir),
                "--manifest", str(manifest_path),
                "--out", str(large_eval_run / "model.pt"),
                "--seed", "23",
                "--epochs", "2",
                "--patience", "8",
                "--micro-batch", "16",
                "--eval-batch-size", "10000",
                "--lr", "1e-3",
                "--weight-decay", "1e-5",
                "--hidden-dims", "16", "8",
                "--device", device,
                "--cache-mode", "gpu_resident",
                "--shuffle-mode", "global",
                "--eval-out", str(large_eval_out),
                "--skip-dataset-hash",
            ],
        )
        large_metrics_path = large_eval_out / "metrics.json" if large_eval_out.is_dir() else large_eval_out
        large_metrics = json.loads(large_metrics_path.read_text(encoding="utf-8"))

        ref_eval_dir = tmp_path / f"ref_eval_{device}"
        _run_evaluate_cli(
            monkeypatch,
            [
                "--parquet", str(parquet_path),
                "--manifest", str(manifest_path),
                "--checkpoint", str(tmp_path / f"run_{device}_gpu_resident_global" / "model.pt"),
                "--out", str(ref_eval_dir),
                "--device", device,
                "--batch-rows", "10",
                "--skip-dataset-hash",
            ],
        )
        ref_metrics = json.loads((ref_eval_dir / "metrics.json").read_text(encoding="utf-8"))

        for compare_metrics in (large_metrics, ref_metrics):
            assert cached_metrics["mode"] == compare_metrics["mode"] == "unseen_cell"
            assert int(cached_metrics["seed"]) == int(compare_metrics["seed"]) == 23
            assert cached_metrics["micro"]["n"] == compare_metrics["micro"]["n"] == 144
            assert cached_metrics["macro"]["n_groups"] == compare_metrics["macro"]["n_groups"] == 2
            if "n_negative_targets" in cached_metrics:
                assert cached_metrics["n_negative_targets"] == compare_metrics["n_negative_targets"]
            for scope in ("micro", "macro"):
                for metric_name in ("MAE", "RMSE", "sMAPE_pct", "P50RE_pct", "P90RE_pct", "P99RE_pct", "R2"):
                    assert np.isclose(
                        cached_metrics[scope][metric_name],
                        compare_metrics[scope][metric_name],
                        rtol=1e-5,
                        atol=1e-6,
                    ), f"{device} {scope}.{metric_name}: {cached_metrics[scope][metric_name]} vs {compare_metrics[scope][metric_name]}"


def test_frozen_sources_and_baseline_untouched() -> None:
    config_path = CODE_ROOT / "experiments/configs/global_ann_ridge_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_hashes: dict[str, str] = config["reference_source_git_blob_sha256"]

    expected_files = {
        "src/features.py",
        "src/global_engine.py",
        "src/metrics.py",
        "src/train_global.py",
        "src/evaluate_global.py",
        "src/run_generalization.py",
    }
    assert set(expected_hashes.keys()) == expected_files

    for rel_path, expected_sha in expected_hashes.items():
        path = CODE_ROOT / rel_path
        assert path.is_file(), f"Missing frozen file: {rel_path}"
        actual_sha = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual_sha == expected_sha, f"Frozen source modified: {rel_path}"
