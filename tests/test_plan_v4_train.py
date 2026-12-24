"""CPU unit tests for PLAN v4 trainer (src/plan_v4_train.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import plan_v4_train as p4t
from plan_v4_train import (
    TargetTransform,
    fit_feature_normalization,
    run_training,
    select_columns,
)


def _sample_groups() -> dict[str, list[str]]:
    return {
        "base_other": ["log_slew", "log_load", "drive_strength"],
        "arc": ["pin_influence", "when_slot0", "sense_positive_unate"],
        "ordinal": ["vt_ordinal", "corner_ordinal", "is_rise"],
        "pin_cap": [
            "pin_cap_own",
            "pin_cap_ref_vt",
            "pin_cap_ref_vt_lvt",
            "pin_cap_ref_tt",
            "related_pin_cap_missing",
        ],
        "pvt": ["process_code", "nom_voltage_v", "nom_temperature_c"],
        "vt_onehot": ["vt_SLVT", "vt_LVT", "vt_RVT", "vt_SRAM", "vt_UNKNOWN"],
    }


def test_select_columns_e1() -> None:
    groups = _sample_groups()
    cols = select_columns(groups, {"experiment": "E1"})
    expected = (
        groups["base_other"]
        + groups["arc"]
        + groups["ordinal"]
        + ["pin_cap_own", "related_pin_cap_missing"]
    )
    assert cols == expected
    assert not (set(cols) & set(groups["pvt"]))
    assert not (set(cols) & set(groups["vt_onehot"]))


def test_select_columns_e3() -> None:
    groups = _sample_groups()
    cols = select_columns(groups, {"experiment": "E3"})
    assert "pin_cap_own" in cols
    assert "related_pin_cap_missing" in cols
    assert "vt_ordinal" in cols
    assert not (set(cols) & set(groups["pvt"]))


def test_select_columns_e2_with_ref_vt() -> None:
    groups = _sample_groups()
    cols = select_columns(groups, {"experiment": "E2", "pin_cap_feature": "pin_cap_ref_vt"})
    assert "pin_cap_ref_vt" in cols
    assert "pin_cap_own" not in cols
    assert "related_pin_cap_missing" not in cols
    assert not (set(cols) & set(groups["pvt"]))


def test_select_columns_e4_with_ref_tt_and_none() -> None:
    groups = _sample_groups()
    cols_ref = select_columns(groups, {"experiment": "E4", "pin_cap_feature": "pin_cap_ref_tt"})
    assert "pin_cap_ref_tt" in cols_ref
    assert "pin_cap_own" not in cols_ref
    assert "related_pin_cap_missing" not in cols_ref

    cols_none = select_columns(groups, {"experiment": "E4", "pin_cap_feature": None})
    assert not (set(cols_none) & set(groups["pin_cap"]))


def test_select_columns_vt_onehot_replaces_vt_ordinal() -> None:
    groups = _sample_groups()
    cols = select_columns(
        groups,
        {"experiment": "E2", "pin_cap_feature": "pin_cap_ref_vt"},
        vt_onehot=True,
    )
    assert "vt_ordinal" not in cols
    for c in groups["vt_onehot"]:
        assert c in cols
    assert "corner_ordinal" in cols
    assert "is_rise" in cols


@pytest.mark.parametrize("kind", ["zscore", "signed_log", "shifted_log"])
def test_target_transform_roundtrip(kind: str) -> None:
    y = np.array([-12.5, -0.3, 0.0, 0.8, 5.2, 120.75, 850.0], dtype=np.float64)
    tf = TargetTransform.fit(y, kind)
    z, n_clipped = tf.transform(y)
    assert n_clipped == 0
    y_rec = tf.inverse_transform(z)
    assert np.allclose(y_rec, y, atol=1e-4, rtol=1e-6)
    # Double-precision roundtrip without float32 quantization is < 1e-6
    z64 = z.astype(np.float64)
    assert np.max(np.abs(tf.inverse_transform(z64) - y)) < 1e-3
    # Verify exact float64 math roundtrip directly
    if kind == "zscore":
        z_exact = (y - tf.mean) / tf.std
    elif kind == "signed_log":
        z_exact = (np.sign(y) * np.log1p(np.abs(y)) - tf.mean) / tf.std
    else:
        z_exact = (np.log(y + tf.shift) - tf.mean) / tf.std
    assert np.max(np.abs(tf.inverse_transform(z_exact) - y)) < 1e-6


def test_shifted_log_clips_extreme_negative_val() -> None:
    y_train = np.array([2.0, 5.0, 10.0])
    tf = TargetTransform.fit(y_train, "shifted_log")
    assert tf.shift == 0.0
    z, n_clipped = tf.transform(np.array([-5.0, 0.0, 3.0]))
    assert n_clipped == 2
    assert np.isfinite(z).all()


def test_normalization_fit_on_train_only_and_constant_col() -> None:
    x_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=np.float32)
    mean, std = fit_feature_normalization(x_train)
    assert mean[0] == pytest.approx(3.0)
    assert mean[1] == pytest.approx(5.0)
    assert std[1] == pytest.approx(1.0)  # constant column guarded


def _build_synthetic_cache(tmp_path: Path) -> tuple[Path, str, Path]:
    groups = _sample_groups()
    all_cols = (
        groups["base_other"]
        + groups["arc"]
        + groups["ordinal"]
        + groups["pin_cap"]
        + groups["pvt"]
        + groups["vt_onehot"]
    )
    rng = np.random.default_rng(42)
    rows = []
    # Create 20 tables (enough so 10% validation tables is non-empty) x 6 points = 120 rows
    for t_idx in range(20):
        cell_base = f"INVx{1 + (t_idx % 3)}"
        vt = ["SLVT", "LVT", "RVT", "SRAM"][t_idx % 4]
        corner = ["FF", "TT", "SS"][t_idx % 3]
        for p_idx in range(6):
            rows.append(
                {
                    "cell_base": cell_base,
                    "vt_class": vt,
                    "corner": corner,
                    "output_pin": "Y",
                    "related_pin": "A",
                    "timing_sense": "negative_unate",
                    "timing_type": "combinational",
                    "when": "",
                    "table_type": "cell_rise" if t_idx % 2 == 0 else "cell_fall",
                    "slew": float(10 + 10 * p_idx),
                    "load": float(1 + p_idx),
                    "family": "INVBUF",
                    "topology_type": "INV",
                    "size": float(1 + (t_idx % 3)),
                }
            )
    index = pd.DataFrame(rows)
    n = len(index)
    X = rng.normal(size=(n, len(all_cols))).astype(np.float32)
    # Put an extreme outlier in validation rows later via checking normalization
    y = (2.0 * X[:, 0] - 0.5 * X[:, 1] + 10.0).astype(np.float32)
    y[0] = -2.5  # include a negative delay row

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stem = "features_synth_test"
    np.save(cache_dir / f"{stem}.npy", X)
    np.save(cache_dir / f"{stem}_target.npy", y)
    index.to_parquet(cache_dir / f"{stem}_index.parquet", index=False)
    meta = {"columns": all_cols, "groups": groups, "rows": n}
    (cache_dir / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "experiment": "E1",
        "mode": "random_point",
        "dataset_sha256": "synthetic",
        "split_seed": 11,
        "point_test_ratio": 0.5,
    }
    manifest_path = tmp_path / "E1_synth.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return cache_dir, stem, manifest_path


def test_val_outliers_do_not_affect_train_normalization_and_no_test_skips_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir, stem, manifest_path = _build_synthetic_cache(tmp_path)
    # Inject massive outlier into validation rows in the saved cache
    index = pd.read_parquet(cache_dir / f"{stem}_index.parquet")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = p4t.resolve_split(index, manifest, seed=11)
    val_mask = labels == "validation"
    assert val_mask.any()
    X = np.load(cache_dir / f"{stem}.npy")
    X[val_mask, 0] = 1e6
    np.save(cache_dir / f"{stem}.npy", X)

    predict_call_sizes: list[int] = []
    orig_predict = p4t.predict_tensor

    def spy_predict(model, x_tensor, batch_size):
        predict_call_sizes.append(int(x_tensor.shape[0]))
        return orig_predict(model, x_tensor, batch_size)

    monkeypatch.setattr(p4t, "predict_tensor", spy_predict)

    out_dir = tmp_path / "out"
    metrics, config = run_training(
        cache_dir=cache_dir,
        cache_stem=stem,
        manifest_path=manifest_path,
        seed=11,
        out_dir=out_dir,
        types=["INV"],
        target_transform="zscore",
        hidden_dims=[16, 16],
        lr=1e-2,
        weight_decay=0.0,
        micro_batch=32,
        epochs=5,
        patience=5,
        device_str="cpu",
        select_best="val",
        no_test=True,
    )

    # Check normalization mean was not polluted by 1e6 validation outliers
    ckpt = p4t.torch.load(out_dir / "model.pt", weights_only=False)
    assert abs(float(ckpt["x_mean"][0])) < 10.0

    # Check predict_tensor was called ONLY twice (train + val), never test
    assert len(predict_call_sizes) == 2
    assert predict_call_sizes == [metrics["n_train_rows"], metrics["n_val_rows"]]
    assert metrics["test"] is None
    assert metrics["n_test_rows"] == 0
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "config.json").exists()
    assert config["no_test"] is True


# ----------------------------------------------------------------------------- E2 refit / validation floor


def _write_cache(tmp_path: Path, rows: list[dict], manifest: dict) -> tuple[Path, str, Path]:
    groups = _sample_groups()
    all_cols = (
        groups["base_other"] + groups["arc"] + groups["ordinal"]
        + groups["pin_cap"] + groups["pvt"] + groups["vt_onehot"]
    )
    index = pd.DataFrame(rows)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(len(index), len(all_cols))).astype(np.float32)
    y = (2.0 * X[:, 0] - 0.5 * X[:, 1] + 10.0).astype(np.float32)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stem = "features_synth_refit"
    np.save(cache_dir / f"{stem}.npy", X)
    np.save(cache_dir / f"{stem}_target.npy", y)
    index.to_parquet(cache_dir / f"{stem}_index.parquet", index=False)
    meta = {"columns": all_cols, "groups": groups, "rows": len(index)}
    (cache_dir / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    manifest_path = tmp_path / f"{manifest['experiment']}_synth.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return cache_dir, stem, manifest_path


def _row(cell_base: str, vt: str, corner: str, table_type: str, p_idx: int, topology: str) -> dict:
    return {
        "cell_base": cell_base, "vt_class": vt, "corner": corner, "output_pin": "Y",
        "related_pin": "A", "timing_sense": "negative_unate", "timing_type": "combinational",
        "when": "", "table_type": table_type, "slew": float(10 + 10 * p_idx),
        "load": float(1 + p_idx), "family": "INVBUF", "topology_type": topology, "size": 1.0,
    }


def _e2_cache(tmp_path: Path) -> tuple[Path, str, Path]:
    rows = [
        _row(f"INVx{s}", vt, corner, tt, p, "INV")
        for s in (1, 2)
        for vt in ("SLVT", "LVT", "RVT", "SRAM")
        for corner in ("FF", "TT", "SS")
        for tt in ("cell_rise", "cell_fall")
        for p in range(4)
    ]
    manifest = {
        "schema_version": 1, "experiment": "E2", "mode": "leave_one_vt_out",
        "dataset_sha256": "synthetic", "heldout_vt": "LVT", "reference_vt": "RVT",
        "pin_cap_feature": "pin_cap_ref_vt",
    }
    return _write_cache(tmp_path, rows, manifest)


def _small_kwargs() -> dict:
    return dict(
        target_transform="zscore", hidden_dims=[8], lr=1e-2, weight_decay=0.0,
        micro_batch=16, epochs=6, patience=6, device_str="cpu", select_best="val",
    )


def _spy_train_epochs(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []
    orig = p4t._train_epochs

    def spy(model, optimizer, x_train_t, y_train_t, micro_batch, epochs, **kw):
        calls.append({"n_rows": int(x_train_t.shape[0]), "epochs": epochs,
                      "has_val": kw.get("x_val_t") is not None,
                      "y_mean": float(y_train_t.mean())})
        return orig(model, optimizer, x_train_t, y_train_t, micro_batch, epochs, **kw)

    monkeypatch.setattr(p4t, "_train_epochs", spy)
    return calls


def test_e2_refits_on_train_plus_validation_for_best_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    calls = _spy_train_epochs(monkeypatch)
    out_dir = tmp_path / "out"
    metrics, config = run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
        out_dir=out_dir, **_small_kwargs(),
    )
    # seed 11 -> validation VT SLVT (validation_vt rotates over {SLVT, SRAM})
    assert len(calls) == 2
    stage1, stage2 = calls
    assert stage1["has_val"] and not stage2["has_val"]
    assert stage1["n_rows"] == metrics["n_train_rows"]
    assert stage2["n_rows"] == metrics["n_train_rows"] + metrics["n_val_rows"]
    assert stage2["epochs"] == metrics["best_epoch"] >= 1
    # Target transform refit on 3 VTs: normalized targets have mean ~0 on the refit set
    assert abs(stage2["y_mean"]) < 1e-4

    refit = metrics["refit"]
    assert refit["enabled"] is True
    assert refit["epochs"] == metrics["best_epoch"]
    assert refit["n_rows"] == stage2["n_rows"]
    assert refit["vt_classes"] == ["RVT", "SLVT", "SRAM"]
    assert metrics["validation_floor_types"] == []
    assert metrics["test"] is not None and metrics["n_test_rows"] > 0
    assert config["refit_train_plus_validation"] is True

    # Saved feature normalization is the refit one (train + validation rows)
    index = pd.read_parquet(cache_dir / f"{stem}_index.parquet")
    X = np.load(cache_dir / f"{stem}.npy")
    meta = json.loads((cache_dir / f"{stem}.json").read_text(encoding="utf-8"))
    cols = [meta["columns"].index(c) for c in config["selected_columns"]]
    fit_rows = index["vt_class"].isin(["RVT", "SLVT", "SRAM"]).to_numpy()
    ckpt = p4t.torch.load(out_dir / "model.pt", weights_only=False)
    np.testing.assert_allclose(
        ckpt["x_mean"], X[fit_rows][:, cols].astype(np.float64).mean(axis=0), rtol=1e-6, atol=1e-6
    )
    assert ckpt["refit_train_plus_validation"] is True
    assert ckpt["epochs_trained"] == metrics["best_epoch"]


@pytest.mark.parametrize("flag", ["no_refit", "no_test"])
def test_e2_refit_skipped_by_no_refit_or_no_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    calls = _spy_train_epochs(monkeypatch)
    metrics, config = run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
        out_dir=tmp_path / "out", **{flag: True}, **_small_kwargs(),
    )
    assert len(calls) == 1
    assert metrics["refit"] == {"enabled": False}
    assert config["refit_train_plus_validation"] is False


def test_e1_never_refits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir, stem, manifest_path = _build_synthetic_cache(tmp_path)
    calls = _spy_train_epochs(monkeypatch)
    metrics, _ = run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
        out_dir=tmp_path / "out", types=["INV"], **_small_kwargs(),
    )
    assert len(calls) == 1
    assert metrics["refit"] == {"enabled": False}


@pytest.mark.parametrize("selected, rows, floor, expected", [
    (2, 11466, 500, 42),     # 12 updates per epoch
    (800, 11466, 500, 800),  # already above the floor
    (3, 882, 500, 500),      # one update per epoch
    (7, 11466, 0, 7),        # no floor
])
def test_refit_epoch_count(selected: int, rows: int, floor: int, expected: int) -> None:
    assert p4t.refit_epoch_count(selected, rows, 1024, floor) == expected


def test_refit_floor_lengthens_only_the_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    calls = _spy_train_epochs(monkeypatch)
    (base, base_cfg), (floored, floored_cfg) = (
        run_training(cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
                     out_dir=tmp_path / str(floor), min_refit_updates=floor, **_small_kwargs())
        for floor in (0, 90)  # 144 refit rows / batch 16 = 9 updates per epoch -> 10 epochs
    )
    assert base["best_epoch"] == floored["best_epoch"] <= 6
    # stage 1 is untouched (compared as text because empty near-zero metrics are NaN)
    assert json.dumps(base["validation"]) == json.dumps(floored["validation"])
    assert [c["epochs"] for c in calls] == [6, base["best_epoch"], 6, 10]
    assert floored["refit"]["epochs"] == 10
    assert (base["refit"]["floor_applied"], floored["refit"]["floor_applied"]) == (False, True)
    assert (base_cfg["min_refit_updates"], floored_cfg["min_refit_updates"]) == (0, 90)


def test_e1_small_type_gets_validation_floor(tmp_path: Path) -> None:
    from plan_v4_splits import SEEDS

    rows = [
        _row(f"INVx{s}", vt, corner, tt, p, "INV")
        for s in (1, 2, 3)
        for vt in ("SLVT", "LVT", "RVT", "SRAM")
        for corner in ("FF", "TT", "SS")
        for tt in ("cell_rise", "cell_fall")
        for p in range(6)
    ] + [_row("HB1x1", "RVT", "TT", tt, p, "HB") for tt in ("cell_rise", "cell_fall") for p in range(6)]
    manifest = {
        "schema_version": 1, "experiment": "E1", "mode": "random_point",
        "dataset_sha256": "synthetic", "split_seed": 11, "point_test_ratio": 0.5,
    }
    cache_dir, stem, manifest_path = _write_cache(tmp_path, rows, manifest)
    index = pd.read_parquet(cache_dir / f"{stem}_index.parquet")
    hb = (index["topology_type"] == "HB").to_numpy()
    seed = next(
        (s for s in SEEDS if not (p4t.resolve_split(index, manifest, s)[hb] == "validation").any()),
        None,
    )
    if seed is None:  # pragma: no cover
        pytest.skip("every seed already picks an HB validation table")

    metrics, _ = run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=seed,
        out_dir=tmp_path / "out", types=["HB"], **_small_kwargs(),
    )
    assert "HB" in metrics["validation_floor_types"]
    assert metrics["n_val_rows"] > 0
    # The floored table's test points stay test
    assert metrics["n_test_rows"] == int(
        (p4t.resolve_split(index, manifest, seed)[hb] == "test").sum()
    )


def _strip_timing(metrics: dict) -> dict:
    out = json.loads(json.dumps(metrics))
    for key in ("train_seconds", "sec_per_epoch", "total_seconds"):
        out.pop(key, None)
    if isinstance(out.get("refit"), dict):
        out["refit"].pop("train_seconds", None)
    return out


def test_load_cache_index_projects_minimal_columns_and_preserves_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plan_v4_data import TABLE_KEY

    # E2: only cell_base, vt_class, topology_type should be loaded
    e2_dir = tmp_path / "e2"
    e2_dir.mkdir()
    cache_dir, stem, manifest_path = _e2_cache(e2_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index_path = cache_dir / f"{stem}_index.parquet"

    projected_e2 = p4t._load_cache_index(index_path, manifest)
    assert list(projected_e2.columns) == ["cell_base", "vt_class", "topology_type"]

    # Non-E2 (E1): TABLE_KEY + slew + load + topology_type (excludes family, size)
    e1_manifest = {"experiment": "E1", "mode": "random_point"}
    projected_e1 = p4t._load_cache_index(index_path, e1_manifest)
    assert list(projected_e1.columns) == [*TABLE_KEY, "slew", "load", "topology_type"]
    assert "family" not in projected_e1.columns
    assert "size" not in projected_e1.columns

    # Training with projected index must be bit-identical to full-column index loading
    metrics_projected, _ = run_training(
        cache_dir=cache_dir,
        cache_stem=stem,
        manifest_path=manifest_path,
        seed=11,
        out_dir=e2_dir / "out_projected",
        **_small_kwargs(),
    )

    monkeypatch.setattr(p4t, "_load_cache_index", lambda path, _manifest: pd.read_parquet(path))
    metrics_full, _ = run_training(
        cache_dir=cache_dir,
        cache_stem=stem,
        manifest_path=manifest_path,
        seed=11,
        out_dir=e2_dir / "out_full",
        **_small_kwargs(),
    )

    assert _strip_timing(metrics_projected) == _strip_timing(metrics_full)


# ----------------------------------------------------------------------------- Fable review 2026-12-16


def _poison_test_targets(tmp_path: Path, build, seed: int) -> tuple[Path, str, Path]:
    """Same synthetic cache as `build(tmp_path)`, but every test-partition target is replaced by
    a huge value. Features, validation and train rows are untouched."""
    cache_dir, stem, manifest_path = build(tmp_path)
    index = pd.read_parquet(cache_dir / f"{stem}_index.parquet")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = p4t.resolve_split(index, manifest, seed)
    test_mask = labels == "test"
    assert test_mask.any()
    y = np.load(cache_dir / f"{stem}_target.npy")
    y[test_mask] = y[test_mask] + 1.0e4
    np.save(cache_dir / f"{stem}_target.npy", y)
    return cache_dir, stem, manifest_path


@pytest.mark.parametrize("build,seed", [(_e2_cache, 11), (_build_synthetic_cache, 11)])
def test_test_labels_never_reach_training(tmp_path: Path, build, seed: int) -> None:
    """Poisoning every test target must not change anything the model learns or selects:
    weights, feature normalization, target transform, best_epoch, train/validation metrics and
    the test *predictions* stay bit-identical; only the test score may change."""
    kwargs = _small_kwargs()
    kwargs["types"] = ["INV"]
    clean_dir = tmp_path / "clean"
    pois_dir = tmp_path / "poisoned"
    clean_dir.mkdir()
    pois_dir.mkdir()
    c_cache, c_stem, c_man = build(clean_dir)
    p_cache, p_stem, p_man = _poison_test_targets(pois_dir, build, seed)

    m_clean, _ = run_training(
        cache_dir=c_cache, cache_stem=c_stem, manifest_path=c_man, seed=seed,
        out_dir=clean_dir / "out", **kwargs,
    )
    m_pois, _ = run_training(
        cache_dir=p_cache, cache_stem=p_stem, manifest_path=p_man, seed=seed,
        out_dir=pois_dir / "out", **kwargs,
    )

    ck_c = p4t.torch.load(clean_dir / "out" / "model.pt", weights_only=False)
    ck_p = p4t.torch.load(pois_dir / "out" / "model.pt", weights_only=False)
    for k, v in ck_c["state_dict"].items():
        assert p4t.torch.equal(v, ck_p["state_dict"][k]), k
    np.testing.assert_array_equal(ck_c["x_mean"], ck_p["x_mean"])
    np.testing.assert_array_equal(ck_c["x_std"], ck_p["x_std"])
    assert ck_c["target_transform"] == ck_p["target_transform"]
    assert m_clean["best_epoch"] == m_pois["best_epoch"]
    # NaN-safe equality (small synthetic types can yield NaN R2; NaN != NaN in dict ==)
    assert json.dumps(m_clean["train"], sort_keys=True) == json.dumps(m_pois["train"], sort_keys=True)
    assert json.dumps(m_clean["validation"], sort_keys=True) == json.dumps(
        m_pois["validation"], sort_keys=True
    )

    z_c = np.load(clean_dir / "out" / p4t.TEST_PRED_FILE)
    z_p = np.load(pois_dir / "out" / p4t.TEST_PRED_FILE)
    np.testing.assert_array_equal(z_c["rows"], z_p["rows"])
    np.testing.assert_array_equal(z_c["pred_ps"], z_p["pred_ps"])
    assert not np.array_equal(z_c["y_true"], z_p["y_true"])  # the poison did reach the scorer
    assert m_pois["test"]["macro"]["MAE"] > 1000.0 > m_clean["test"]["macro"]["MAE"]


def test_saved_test_predictions_rescore_to_reported_metrics(tmp_path: Path) -> None:
    """`test_pred.npz` must be enough to reproduce the reported test macro/micro metrics from the
    feature cache alone, so per-type runs can be concatenated and scored with any scope."""
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    out_dir = tmp_path / "out"
    metrics, _ = run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
        out_dir=out_dir, **_small_kwargs(),
    )
    assert metrics["test"]["pred_file"] == p4t.TEST_PRED_FILE
    z = np.load(out_dir / p4t.TEST_PRED_FILE)
    assert len(z["rows"]) == metrics["n_test_rows"] > 0
    assert len(set(z["rows"].tolist())) == len(z["rows"])  # unique cache positions

    index = pd.read_parquet(cache_dir / f"{stem}_index.parquet")
    y_cache = np.load(cache_dir / f"{stem}_target.npy")
    np.testing.assert_array_equal(z["y_true"], y_cache[z["rows"]].astype(np.float64))
    assert set(index["vt_class"].iloc[z["rows"]]) == {"LVT"}  # only the held-out VT is scored

    frame = pd.DataFrame(
        {
            "cell_base": index["cell_base"].iloc[z["rows"]].to_numpy(),
            "y_true": z["y_true"],
            "y_pred": z["pred_ps"],
        }
    )
    micro, macro, _ = p4t.micro_macro_metrics_v4(frame, floor_ps=p4t.NEAR_ZERO_PS)
    assert macro["MAE"] == pytest.approx(metrics["test"]["macro"]["MAE"], rel=1e-12)
    assert macro["R2"] == pytest.approx(metrics["test"]["macro"]["R2"], rel=1e-9, abs=1e-12)
    assert micro["MAE"] == pytest.approx(metrics["test"]["micro"]["MAE"], rel=1e-12)


def test_no_test_writes_no_prediction_file(tmp_path: Path) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    out_dir = tmp_path / "out"
    kwargs = _small_kwargs()
    run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
        out_dir=out_dir, no_test=True, **kwargs,
    )
    assert not (out_dir / p4t.TEST_PRED_FILE).exists()


def test_seed_must_match_manifest_split_seed(tmp_path: Path) -> None:
    cache_dir, stem, manifest_path = _build_synthetic_cache(tmp_path)  # E1 manifest split_seed=11
    with pytest.raises(ValueError, match="split_seed"):
        run_training(
            cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=23,
            out_dir=tmp_path / "out", types=["INV"], **{k: v for k, v in _small_kwargs().items()},
        )


def test_epoch_cap_flag_and_reproducibility_fields(tmp_path: Path, capsys) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    kwargs = _small_kwargs()
    kwargs.update(epochs=2, patience=50)  # cannot early-stop within 2 epochs
    metrics, config = run_training(
        cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
        out_dir=tmp_path / "out", **kwargs,
    )
    assert metrics["stage1_hit_epoch_cap"] is True
    assert "[WARN]" in capsys.readouterr().err
    import hashlib

    assert config["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert config["torch_version"] == str(p4t.torch.__version__)
    assert config["cuda_device_name"] is None  # CPU run
