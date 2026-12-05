"""PLAN v4 M1 baselines: unit tests plus an end-to-end run on a synthetic feature cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import plan_v4_baselines as bl  # noqa: E402
from plan_v4_data import TABLE_KEY, write_json  # noqa: E402
from plan_v4_splits import e1_manifests, e2_manifests, e3_manifests, resolve_split  # noqa: E402

SLEWS = np.array([5, 10, 20, 40, 80, 160, 320], dtype=float)
LOADS = np.array([0.72, 1.44, 2.88, 5.76, 11.52, 23.04, 46.08])
TYPES = {"INV": "INVBUF", "NAND2": "SIMPLE", "AOI21": "AO", "OAI21": "OA"}
VTS = ("SLVT", "LVT", "RVT", "SRAM")
CORNERS = ("FF", "TT", "SS")


def synthetic_index() -> tuple[pd.DataFrame, np.ndarray]:
    rows = []
    for t_i, (topology, family) in enumerate(TYPES.items()):
        for size in (1, 2, 3):
            for v_i, vt in enumerate(VTS):
                for c_i, corner in enumerate(CORNERS):
                    for kind in ("cell_rise", "cell_fall"):
                        for s in SLEWS:
                            for ld in LOADS:
                                delay = ((4 + t_i) + 2.0 * ld / size + 0.3 * s
                                         + (0.5 if kind == "cell_rise" else 0.0))
                                delay *= (1 + 0.15 * (3 - v_i)) * (0.8 + 0.2 * c_i)
                                rows.append({
                                    "cell_base": f"{topology}x{size}_ASAP7_75t", "vt_class": vt,
                                    "corner": corner, "output_pin": "Y", "related_pin": "A",
                                    "timing_sense": "negative_unate", "timing_type": "combinational",
                                    "when": "", "table_type": kind, "slew": s, "load": ld,
                                    "family": family, "topology_type": topology,
                                    "size": float(size), "value": delay})
    frame = pd.DataFrame(rows).sort_values(TABLE_KEY + ["slew", "load"]).reset_index(drop=True)
    return frame.drop(columns="value"), frame["value"].to_numpy()


# ----------------------------------------------------------------------------- unit tests

def test_signed_log_roundtrip_and_clip() -> None:
    y = np.array([-3.0, 0.0, 2.5, 1000.0])
    back, clipped = bl.inverse_signed_log(bl.signed_log(y))
    assert np.allclose(back, y) and clipped == 0
    _, clipped = bl.inverse_signed_log(np.array([100.0]))
    assert clipped == 1


def test_lut_exact_on_linear_surface_including_extrapolation() -> None:
    s, ld = np.meshgrid(SLEWS, LOADS, indexing="ij")
    s, ld = s.ravel(), ld.ravel()
    y = 3 + 2 * s + 0.5 * ld
    rng = np.random.default_rng(0)
    known = np.zeros(49, bool)
    known[rng.choice(49, 25, replace=False)] = True
    pred, n_extrap = bl.lut_predict_table(s, ld, y, known)
    assert np.allclose(pred, y[~known])
    known_inner = np.zeros((7, 7), bool)
    known_inner[1:6, 1:6] = True
    pred, n_extrap = bl.lut_predict_table(s, ld, y, known_inner.ravel())
    assert n_extrap == 24 and np.allclose(pred, y[~known_inner.ravel()])


def test_ridge_recovers_linear_model() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 3))
    x = np.column_stack([x, np.ones(500)])  # constant column is dropped
    u = 1.5 + x[:, :3] @ np.array([0.5, -2.0, 3.0])
    fit = bl.RidgeFit(x, u)
    assert fit.keep.tolist() == [True, True, True, False]
    assert np.allclose(fit.predict(x, 1e-10), u, atol=1e-8)


def test_ridge_quad_design_columns() -> None:
    x = np.array([[1.0, 2.0, 3.0]])
    design, names = bl.ridge_design(x, ["log_slew", "log_load", "vt_ordinal"], "quad")
    assert names[:6] == ["vt_ordinal", "log_slew", "log_load", "log_slew^2", "log_load^2",
                         "log_slew*log_load"]
    assert design.shape == (1, 11)
    assert design[0, names.index("vt_ordinal*log_slew*log_load")] == 3.0 * 1.0 * 2.0


def test_size_scaling_exact_for_inverse_size_law() -> None:
    index, _ = synthetic_index()
    sub = index[(index["topology_type"] == "INV")].reset_index(drop=True)
    y = 2.0 + 6.0 / sub["size"].to_numpy() + 0.01 * sub["slew"].to_numpy()
    train = np.flatnonzero(sub["size"] != 2.0)
    test = np.flatnonzero(sub["size"] == 2.0)
    pred = bl.size_scaling_predict(sub, y, train, test, 2.0)
    assert np.allclose(pred, y[test])


def test_kvt_and_ratio_prediction() -> None:
    index, y = synthetic_index()
    cells = ["INVx1_ASAP7_75t", "NAND2x1_ASAP7_75t", "AOI21x1_ASAP7_75t", "OAI21x1_ASAP7_75t"]
    groups = ["family", "table_type", "corner"]
    table, info = bl.kvt_table(index, y, "SLVT", "RVT", cells, groups)
    assert info["match_rate"] == 1.0 and len(table) == 24
    assert np.allclose(table["k_vt"], 1.45 / 1.15)  # synthetic VT factor ratio
    rows = np.flatnonzero((index["vt_class"] == "SLVT").to_numpy())
    y_ref = bl.reference_values(index, y, rows, "RVT")
    pred = bl.predict_vt_ratio(index, rows, y_ref, table, groups)
    assert np.allclose(pred, y[rows])


def test_validation_floor_adds_one_table_per_missing_type() -> None:
    index, _ = synthetic_index()
    manifest = e1_manifests("x")[5]  # seed 11, ratio 0.5
    split = resolve_split(index, manifest, 11)
    inv = (index["topology_type"] == "INV").to_numpy()
    split[inv & (split == "validation")] = "train"  # force INV to have no validation table
    new, floored = bl.apply_type_validation_floor(index, split, 11)
    assert "INV" in floored
    changed = np.flatnonzero(new != split)
    assert (split[changed] == "train").all() and (new[changed] == "validation").all()
    assert pd.MultiIndex.from_frame(index.iloc[changed][TABLE_KEY]).nunique() == 1
    assert (new[split == "test"] == "test").all()


# ----------------------------------------------------------------------------- end to end

@pytest.fixture()
def synthetic_env(tmp_path: Path, monkeypatch):
    import plan_v4_m1 as m1

    index, y = synthetic_index()
    sha = "f" * 64
    stem = "features_synthetic"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    feats = pd.DataFrame({
        "log_slew": np.log(index["slew"]), "log_load": np.log(index["load"]),
        "drive_strength": index["size"], "pin_influence": 1.0,
        "vt_ordinal": index["vt_class"].map({v: i for i, v in enumerate(VTS)}),
        "corner_ordinal": index["corner"].map({c: i for i, c in enumerate(CORNERS)}),
        "is_rise": (index["table_type"] == "cell_rise").astype(float),
        "pin_cap_own": 0.5 * index["size"], "pin_cap_ref_vt": 0.5 * index["size"],
        "pin_cap_ref_vt_lvt": 0.5 * index["size"], "pin_cap_ref_tt": 0.5 * index["size"],
        "related_pin_cap_missing": 0.0,
        "type_code": index["topology_type"].map({t: i for i, t in enumerate(TYPES)}),
    }).astype(np.float32)
    groups = {"base_other": ["log_slew", "log_load", "drive_strength", "type_code"],
              "arc": ["pin_influence"], "ordinal": ["vt_ordinal", "corner_ordinal", "is_rise"],
              "pin_cap": ["pin_cap_own", "pin_cap_ref_vt", "pin_cap_ref_vt_lvt", "pin_cap_ref_tt",
                          "related_pin_cap_missing"], "vt_onehot": [], "pvt": []}
    np.save(cache_dir / f"{stem}.npy", feats.to_numpy())
    np.save(cache_dir / f"{stem}_target.npy", y.astype(np.float32))
    index.to_parquet(cache_dir / f"{stem}_index.parquet", index=False)
    write_json(cache_dir / f"{stem}.json", {"provenance": {"dataset_sha256": sha},
                                            "columns": list(feats.columns), "groups": groups})

    mdir = tmp_path / "manifests"
    catalog = index.drop_duplicates("cell_base")[["cell_base", "family", "topology_type", "size"]]
    catalog = catalog.assign(in_mainline=True, n_sizes_in_type=3)
    for m in e1_manifests(sha) + e2_manifests(sha) + e3_manifests(catalog, sha):
        tag = {"E1": lambda m: f"seed{m['split_seed']}_r{int(m['point_test_ratio'] * 100)}",
               "E2": lambda m: m["heldout_vt"],
               "E3": lambda m: m["heldout_cell_base"].replace("_ASAP7_75t", "")}[m["experiment"]](m)
        write_json(mdir / f"{m['experiment']}_{tag}.json", m)
    write_json(mdir / "manifest_index.json", {"provenance": {"dataset_sha256": sha}})
    tables = index.drop_duplicates(TABLE_KEY)
    l0 = tables.groupby("topology_type").head(4)[TABLE_KEY + ["family", "topology_type"]]
    l0.to_csv(mdir / "L0_table_sample.csv", index=False, lineterminator="\n")
    x1 = {f: [f"{t}x1_ASAP7_75t"] for t, f in TYPES.items()}
    cal = {"primary": {"cells": {f: c[0] for f, c in x1.items()}},
           "sensitivity": {"two_per_family": {f: [f"{t}x1_ASAP7_75t", f"{t}x2_ASAP7_75t"]
                                              for t, f in TYPES.items()},
                           "x1_drive": x1, "single_inv_all_families": ["INVx1_ASAP7_75t"],
                           "single_inv_all_families_groups": ["table_type", "corner"]},
           "k_vt": {"groups": ["family", "table_type", "corner"], "ref_floor_ps": 1.0}}
    write_json(tmp_path / "cal.json", cal)
    monkeypatch.setattr(m1, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(m1, "CALIBRATION", tmp_path / "cal.json")
    monkeypatch.setattr(m1, "LGBM_MAX_ROUNDS", 40)  # speed only; logic is unchanged
    base = ["--cache-dir", str(cache_dir), "--cache-stem", stem,
            "--out-root", str(tmp_path / "m1"), "--pred-root", str(tmp_path / "preds")]

    def run(*argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["plan_v4_m1.py", *argv, *base])
        m1.main()

    return run, tmp_path / "m1", y


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_end_to_end_all_baselines(synthetic_env) -> None:
    run, out, y = synthetic_env
    run("lut")
    run("ratio")
    run("ridge")
    run("lgbm", "--threads", "1")

    lut = _records(out / "lut_linear" / "E1.jsonl")
    assert len(lut) == 5 and all(r["scopes"]["l0_tables"] for r in lut)
    # raw-axis LUT is exact on this surface (linear in slew and load within a table)
    assert max(r["scopes"]["all"]["micro"]["MAE"] for r in lut) < 1e-4  # float32 target

    vt = _records(out / "vt_ratio" / "E2.jsonl")
    assert len(vt) == 4
    for r in vt:  # VT factor is a constant ratio, so ratio scaling is exact
        assert r["scopes"]["primary"]["micro"]["MAE"] < 1e-4
        assert "all" not in r["scopes"]  # calibration cells are never scored
        assert r["scopes"]["primary"]["macro"]["n_groups"] == 8  # 12 cells - 4 calibration
    sens = _records(out / "vt_ratio_sens_two_per_family" / "E2.jsonl")
    assert all(r["scopes"]["common_ratio_sensitivity"]["macro"]["n_groups"] == 4 for r in sens)

    size = _records(out / "size_ratio" / "E3.jsonl")
    assert len(size) == 12 and all(r["info"]["size_match_rate"] == 1.0 for r in size)

    ridge = _records(out / "ridge_log_quad" / "E2.jsonl")
    assert len(ridge) == 20
    by_vt = {}
    for r in ridge:  # E2: seeds sharing a validation VT reuse one computation
        by_vt.setdefault((r["heldout_vt"], r["info"]["computed_seed"]), []).append(r["seed"])
        for d in r["info"]["per_type"].values():
            assert d["refit_train_plus_validation"] is True
    assert len(by_vt) == 8
    lgbm = _records(out / "lgbm" / "E3.jsonl")
    assert len(lgbm) == 60
    assert all(set(r["info"]["per_type"]) == {r["topology_type"]} for r in lgbm)

    run("summary")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["problems"] == [] and summary["runs_rechecked"] > 0
    assert (out / "summary.md").read_text(encoding="utf-8").rstrip().endswith("all PASS")


def test_summary_fails_on_missing_runs(synthetic_env) -> None:
    run, out, _ = synthetic_env
    run("lut", "--seeds", "11")
    with pytest.raises(SystemExit):
        run("summary")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert any("lut_linear E1: 1 of 5" in p for p in summary["problems"])
