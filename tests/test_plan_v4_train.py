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
