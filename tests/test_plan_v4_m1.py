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


def test_size_scaling_matches_grid_index_when_load_axis_scales_with_size() -> None:
    """ASAP7 load axes grow with drive (INVx1 0.72-46 fF, INVx13 11.5-737 fF); positions are
    matched by grid index, so every point is predicted and the a + b/size law is exact."""
    index, _ = synthetic_index()
    sub = index[(index["topology_type"] == "INV")].reset_index(drop=True)
    j = np.searchsorted(LOADS, sub["load"].to_numpy())  # grid index before scaling
    sub["load"] = sub["load"] * sub["size"]  # load axis proportional to drive, as in ASAP7
    y = 2.0 + 6.0 / sub["size"].to_numpy() + 0.01 * sub["slew"].to_numpy() + 0.3 * j
    for held in (1.0, 2.0, 3.0):  # extrapolation, interpolation, extrapolation
        train = np.flatnonzero(sub["size"] != held)
        test = np.flatnonzero(sub["size"] == held)
        pred = bl.size_scaling_predict(sub, y, train, test, held)
        assert np.isfinite(pred).all() and np.allclose(pred, y[test])
    assert sub.groupby("size")["load"].max().nunique() == 3  # value matching would fail here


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

# Reference arc removed for the E2_RVT fold (reference VT = LVT): mimics the 1,372 rows of
# HAxp5/XOR2/XNOR2 that exist in RVT but have no LVT counterpart.
DROPPED_REFERENCE = {"cell_base": "NAND2x3_ASAP7_75t", "vt_class": "LVT", "corner": "TT",
                     "table_type": "cell_rise"}


def synthetic_data() -> tuple[pd.DataFrame, np.ndarray]:
    index, y = synthetic_index()
    drop = np.logical_and.reduce([(index[k] == v).to_numpy() for k, v in DROPPED_REFERENCE.items()])
    return index[~drop].reset_index(drop=True), y[~drop]


def write_cache(cache_dir: Path, index: pd.DataFrame, y: np.ndarray, sha: str, stem: str,
                feature_edit=None) -> None:
    cache_dir.mkdir(parents=True)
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
    if feature_edit is not None:
        feature_edit(index, feats)
    groups = {"base_other": ["log_slew", "log_load", "drive_strength", "type_code"],
              "arc": ["pin_influence"], "ordinal": ["vt_ordinal", "corner_ordinal", "is_rise"],
              "pin_cap": ["pin_cap_own", "pin_cap_ref_vt", "pin_cap_ref_vt_lvt", "pin_cap_ref_tt",
                          "related_pin_cap_missing"], "vt_onehot": [], "pvt": []}
    np.save(cache_dir / f"{stem}.npy", feats.to_numpy())
    np.save(cache_dir / f"{stem}_target.npy", y.astype(np.float32))
    index.to_parquet(cache_dir / f"{stem}_index.parquet", index=False)
    write_json(cache_dir / f"{stem}.json", {"provenance": {"dataset_sha256": sha},
                                            "columns": list(feats.columns), "groups": groups})


@pytest.fixture()
def m1_env(tmp_path: Path, monkeypatch):
    """Synthetic manifests + calibration file; returns make(name, y_edit, feature_edit) that
    writes a cache and returns run(*argv) and the paths of that variant."""
    import plan_v4_m1 as m1

    index, y = synthetic_data()
    sha = "f" * 64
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

    def make(name: str = "base", y_edit=None, feature_edit=None, keep=None):
        y_var = y.copy() if y_edit is None else y_edit(index, y.copy())
        stem = "features_synthetic"
        idx = index
        if keep is not None:  # drop rows (manifests are unchanged)
            idx, y_var = index[keep].reset_index(drop=True), y_var[keep]
        write_cache(tmp_path / name / "cache", idx, y_var, sha, stem, feature_edit)
        out, preds = tmp_path / name / "m1", tmp_path / name / "preds"
        base = ["--cache-dir", str(tmp_path / name / "cache"), "--cache-stem", stem,
                "--out-root", str(out), "--pred-root", str(preds)]

        def run(*argv: str) -> None:
            monkeypatch.setattr(sys, "argv", ["plan_v4_m1.py", *argv, *base])
            m1.main()

        return run, out, preds

    return make, index, y


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _pred(preds: Path, method: str, run_id: str) -> np.ndarray:
    return np.load(preds / method / f"{run_id}.npz")["pred"]


def test_end_to_end_all_baselines(m1_env) -> None:
    make, index, _ = m1_env
    run, out, preds = make()
    run("lut")
    run("ratio")
    run("ridge")
    run("lgbm", "--threads", "1")

    lut = _records(out / "lut_linear" / "E1.jsonl")
    assert len(lut) == 5 and all(r["scopes"]["l0_tables"] for r in lut)
    # raw-axis LUT is exact on this surface (linear in slew and load within a table)
    assert max(r["scopes"]["all"]["micro"]["MAE"] for r in lut) < 1e-4  # float32 target

    vt = {r["heldout_vt"]: r for r in _records(out / "vt_ratio" / "E2.jsonl")}
    assert len(vt) == 4
    for r in vt.values():  # VT factor is a constant ratio, so ratio scaling is exact
        assert r["scopes"]["primary"]["micro"]["MAE"] < 1e-4
        assert "all" not in r["scopes"]  # calibration cells are never scored
        assert r["scopes"]["primary"]["macro"]["n_groups"] == 8  # 12 cells - 4 calibration
        saved = np.load(preds / "vt_ratio" / f"{r['run_id']}.npz")
        cal_rows = np.isin(index["cell_base"].to_numpy()[saved["rows"]],
                           ["INVx1_ASAP7_75t", "NAND2x1_ASAP7_75t", "AOI21x1_ASAP7_75t",
                            "OAI21x1_ASAP7_75t"])
        assert np.isnan(saved["pred"][cal_rows]).all()  # not even kept in the .npz
    sens = _records(out / "vt_ratio_sens_two_per_family" / "E2.jsonl")
    assert all(r["scopes"]["common_ratio_sensitivity"]["macro"]["n_groups"] == 4 for r in sens)

    # E2_RVT: rows without an LVT reference are outside 'primary' but inside 'all'
    ridge_rvt = next(r for r in _records(out / "ridge_log_quad" / "E2.jsonl")
                     if r["heldout_vt"] == "RVT")
    n_all, n_primary = (ridge_rvt["scopes"][s]["micro"]["n"] for s in ("all", "primary"))
    assert vt["RVT"]["info"]["reference_match_rate"] < 1.0
    assert vt["RVT"]["scopes"]["primary"]["micro"]["n"] == n_primary
    assert n_all - n_primary == 49 + 4 * 3 * 2 * 49  # dropped table + 4 calibration cells

    size = _records(out / "size_ratio" / "E3.jsonl")
    assert len(size) == 12
    assert all(r["info"]["size_match_rate"] == 1.0 for r in size
               if not r["heldout_cell_base"].startswith("NAND2"))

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
    assert summary["problems"] == [] and summary["runs_rechecked"] == 5 * 2 + 16 + 12 + 3 * 85
    assert (out / "summary.md").read_text(encoding="utf-8").rstrip().endswith("all PASS")
    per_cell = pd.read_csv(out / "ridge_log_quad" / "E2_per_cell.csv")
    assert not per_cell.duplicated(["run_id", "scope", "cell_base"]).any()


def test_test_labels_never_reach_training(m1_env) -> None:
    """Poison every test label of one manifest per experiment: predictions must not move."""
    make, index, _ = m1_env
    poisons = {  # test rows of one manifest per experiment
        "E1": resolve_split(index, e1_manifests("f" * 64)[5], 11) == "test",  # E1_seed11_r50
        "E2": (index["vt_class"] == "SLVT").to_numpy(),
        "E3": (index["cell_base"] == "INVx2_ASAP7_75t").to_numpy(),
    }
    commands = {"E1": [("lut",), ("ridge", "--exp", "E1"), ("lgbm", "--exp", "E1")],
                "E2": [("ridge", "--exp", "E2"), ("lgbm", "--exp", "E2")],
                "E3": [("ridge", "--exp", "E3"), ("lgbm", "--exp", "E3"), ("ratio",)]}
    checks = {"E1": [("lut_linear", "E1_seed11_r50"), ("ridge_log_quad", "E1_seed11_r50_s11"),
                     ("lgbm", "E1_seed11_r50_s11")],
              "E2": [("ridge_log_quad", "E2_SLVT_s11"), ("lgbm", "E2_SLVT_s11")],
              "E3": [("ridge_log_quad", "E3_INVx2_s11"), ("lgbm", "E3_INVx2_s11"),
                     ("size_ratio", "E3_INVx2")]}
    for exp, poison in poisons.items():
        def y_edit(_, y, poison=poison):
            y[poison] += 1000.0
            return y

        variants = [make(f"{exp}_clean"), make(f"{exp}_poisoned", y_edit=y_edit)]
        for run, _, _ in variants:
            for argv in commands[exp]:
                run(*argv, "--seeds", "11", *(("--threads", "1") if argv[0] == "lgbm" else ()))
        for method, run_id in checks[exp]:
            assert np.array_equal(_pred(variants[0][2], method, run_id),
                                  _pred(variants[1][2], method, run_id),
                                  equal_nan=True), (method, run_id)


def test_e2_ignores_heldout_own_pin_cap(m1_env) -> None:
    make, _, _ = m1_env

    def feature_edit(index, feats):
        feats.loc[(index["vt_class"] == "SLVT").to_numpy(), "pin_cap_own"] = 999.0

    variants = [make("clean"), make("poisoned", feature_edit=feature_edit)]
    for run, _, _ in variants:
        run("ridge", "--exp", "E2", "--seeds", "11")
        run("lgbm", "--exp", "E2", "--seeds", "11", "--threads", "1")
    for method in ("ridge_log_quad", "ridge_log_linear", "lgbm"):
        assert np.array_equal(_pred(variants[0][2], method, "E2_SLVT_s11"),
                              _pred(variants[1][2], method, "E2_SLVT_s11"))


def test_ridge_collinear_columns_are_stable() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=500), rng.normal(size=500)
    x = np.column_stack([a, 1.0 - a, b, a + b])  # two exact linear dependencies
    u = 0.5 + 2.0 * a - 3.0 * b
    fit = bl.RidgeFit(x, u)
    assert fit.null_dims == 2
    coef = fit.coef(1e-8)
    assert np.isfinite(coef).all() and np.abs(coef).max() < 10
    assert np.allclose(fit.predict(x, 1e-8), u, atol=1e-6)


def test_recorder_repairs_torn_line_and_summary_flags_duplicates(m1_env) -> None:
    import plan_v4_m1 as m1

    make, _, _ = m1_env
    run, out, preds = make()
    run("lut")
    jsonl = out / "lut_linear" / "E1.jsonl"
    lines = jsonl.read_bytes().split(b"\n")
    jsonl.write_bytes(b"\n".join(lines[:4]) + b"\n" + lines[4][:50])  # torn 5th record
    rec = m1.Recorder(out, "lut_linear", "E1", preds)
    assert len(rec.done) == 4 and jsonl.read_bytes().endswith(b"\n")
    run("lut")  # re-runs only the torn run
    assert len(_records(jsonl)) == 5
    run("ratio")
    run("ridge")
    run("lgbm", "--threads", "1")
    run("summary")
    jsonl.write_bytes(jsonl.read_bytes() + jsonl.read_bytes().split(b"\n")[0] + b"\n")
    with pytest.raises(SystemExit):
        run("summary")
    problems = json.loads((out / "summary.json").read_text(encoding="utf-8"))["problems"]
    assert any("recorded 2 times" in p for p in problems)


def test_summary_rejects_missing_runs_and_type_subsets(m1_env) -> None:
    make, _, _ = m1_env
    run, out, _ = make()
    run("lut", "--seeds", "11")
    run("ridge", "--exp", "E1", "--seeds", "11", "--types", "INV")
    with pytest.raises(SystemExit):
        run("summary")
    problems = json.loads((out / "summary.json").read_text(encoding="utf-8"))["problems"]
    assert any("lut_linear E1: 1 of 5" in p for p in problems)
    assert any("not the manifest's full test rows" in p for p in problems)


def _e2_summary_rows(spec: list[tuple]) -> "pd.DataFrame":
    """spec: (fold, regime, seed, validation VT, macro MAE) -> frame shaped like _rows_for_summary."""
    import pandas as pd

    rows = []
    for fold, regime, seed, valvt, mae in spec:
        rows.append({"method": "mm", "experiment": "E2", "scope": "primary", "run_id": f"{fold}_{seed}",
                     "seed": seed, "regime": regime, "fold": fold, "valvt": valvt, "n": 100,
                     "n_cells": 163, "macro_MAE": mae, "micro_MAE": mae, "macro_RMSE": mae,
                     "micro_RMSE": mae, "macro_P90RE_pct": 1.0, "micro_P90RE_pct": 1.0,
                     "macro_P99RE_pct": 2.0, "micro_P99RE_pct": 2.0, "macro_R2": 0.9, "micro_R2": 0.9})
    return pd.DataFrame(rows)


def test_e2_summary_is_3_to_2_weighted_and_equal_weight_table_matches_hand_calc() -> None:
    import plan_v4_m1 as m1

    # Seeds 11/37/71 validate on SLVT, 23/53 on SRAM (validation_vt rotation), two folds.
    spec = []
    for seed, valvt in [(11, "SLVT"), (37, "SLVT"), (71, "SLVT"), (23, "SRAM"), (53, "SRAM")]:
        spec.append(("LVT", "interp", seed, valvt, 10.0 if valvt == "SLVT" else 20.0))
        spec.append(("RVT", "interp", seed, valvt, 2.0 if valvt == "SLVT" else 6.0))
    frame = _e2_summary_rows(spec)

    # Existing summary: per seed mean over folds (6, 6, 6, 13, 13), then mean over seeds.
    table = m1.summarize(frame)
    assert table["macro_MAE"].iloc[0] == pytest.approx((3 * 6.0 + 2 * 13.0) / 5)  # 8.8, i.e. 3:2
    assert table["macro_MAE_sd"].iloc[0] == pytest.approx(np.std([6, 6, 6, 13, 13], ddof=1))

    # Equal weight over validation VTs: LVT fold (10+20)/2=15, RVT fold (2+6)/2=4, regime 9.5.
    per_fold, per_regime = m1.summarize_e2_equal_valvt(frame)
    by_fold = dict(zip(per_fold["fold"], per_fold["macro_MAE_eq_valvt"]))
    assert by_fold == {"LVT": pytest.approx(15.0), "RVT": pytest.approx(4.0)}
    assert set(per_fold["valvt_count"]) == {2}
    assert per_regime["macro_MAE_eq_valvt"].iloc[0] == pytest.approx(9.5)
    assert per_regime["folds"].iloc[0] == 2


def test_e2_equal_weight_table_skips_seed_free_methods() -> None:
    import plan_v4_m1 as m1

    frame = _e2_summary_rows([("LVT", "interp", -1, None, 3.0)])
    per_fold, per_regime = m1.summarize_e2_equal_valvt(frame)
    assert per_fold.empty and per_regime.empty


def test_ref_copy_is_reference_vt_delay_and_ignores_heldout_labels(m1_env) -> None:
    """M1-06: prediction == same point's delay at the reference VT (checked with an independent
    pandas merge); poisoning the held-out VT's labels must not move it; no 'all' scope."""
    make, index, y = m1_env
    poison = (index["vt_class"] == "SLVT").to_numpy()

    def y_edit(_, yy):
        yy[poison] += 1000.0
        return yy

    clean, poisoned = make("rc_clean"), make("rc_poisoned", y_edit=y_edit)
    for run, out, preds in (clean, poisoned):
        run("refcopy")
    recs = {r["heldout_vt"]: r for r in _records(clean[1] / "ref_copy" / "E2.jsonl")}
    assert len(recs) == 4
    for r in recs.values():
        assert set(r["scopes"]) == {"primary", "common_ratio_sensitivity"}  # never 'all'
        assert r["info"]["tier"] == 2 and r["seed"] is None
    # same predictions whatever the held-out VT's labels are
    assert np.array_equal(_pred(clean[2], "ref_copy", "E2_SLVT"),
                          _pred(poisoned[2], "ref_copy", "E2_SLVT"), equal_nan=True)

    # independent recomputation: reference VT is RVT, or LVT when RVT is held out
    from plan_v4_baselines import POINT_KEY
    for vt, ref_vt in (("SLVT", "RVT"), ("LVT", "RVT"), ("SRAM", "RVT"), ("RVT", "LVT")):
        saved = np.load(clean[2] / "ref_copy" / f"{recs[vt]['run_id']}.npz")
        rows, pred = saved["rows"], saved["pred"]
        assert (index["vt_class"].to_numpy()[rows] == vt).all()
        ref = index[index["vt_class"] == ref_vt].assign(y_ref=y[(index["vt_class"] == ref_vt).to_numpy()])
        expected = (index.iloc[rows][POINT_KEY].merge(ref[POINT_KEY + ["y_ref"]], on=POINT_KEY,
                                                      how="left")["y_ref"].to_numpy())
        assert np.array_equal(np.isnan(pred), np.isnan(expected)), vt
        assert np.allclose(pred, expected, rtol=1e-6, equal_nan=True), vt  # cache is float32
    assert recs["RVT"]["info"]["reference_match_rate"] < 1.0
    assert recs["SLVT"]["info"]["reference_match_rate"] == 1.0


def test_summary_treats_ref_copy_as_optional_but_complete_when_present(m1_env) -> None:
    make, _, _ = m1_env
    run, out, _ = make("rc_summary")
    run("lut"); run("ratio"); run("ridge"); run("lgbm", "--threads", "1")
    run("summary")  # passes without M1-06
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["problems"] == []
    run("refcopy")
    run("summary")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["problems"] == []
    assert any(row["method"] == "ref_copy" for row in summary["table"])

    # M1-05 Ridge+: optional, complete once present, listed, never on 'all'
    run("ridgeplus", "--open-test", "--variant", "A", "B", "C")
    run("summary")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["problems"] == []
    rp_rows = [row for row in summary["table"] if row["method"].startswith("ridge_plus_")]
    assert {row["method"] for row in rp_rows} == {"ridge_plus_A", "ridge_plus_B", "ridge_plus_C"}
    assert {row["scope"] for row in rp_rows} == {"primary", "common_ratio_sensitivity",
                                                 "matched_all"}
    assert {row["experiment"] for row in rp_rows} == {"E2"}
    eq = summary["table_e2_equal_valvt"]
    assert any(row["method"] == "ridge_plus_C" and row["folds"] == 2 for row in eq)
    jsonl = out / "ridge_plus_C" / "E2.jsonl"
    original = jsonl.read_text(encoding="utf-8")
    lines = original.splitlines()
    rec = json.loads(lines[0])
    rec["scopes"]["all"] = rec["scopes"]["primary"]  # an 'all' scope must FAIL the audit
    jsonl.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run("summary")
    problems = json.loads((out / "summary.json").read_text(encoding="utf-8"))["problems"]
    assert any("must not report the 'all' scope" in p for p in problems)
    jsonl.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # one run missing
    with pytest.raises(SystemExit):
        run("summary")
    problems = json.loads((out / "summary.json").read_text(encoding="utf-8"))["problems"]
    assert any("ridge_plus_C E2: 19 of 20 runs" in p for p in problems)
    jsonl.write_text(original, encoding="utf-8")
    run("summary")

    (out / "ref_copy" / "E2.jsonl").write_text(
        "\n".join((out / "ref_copy" / "E2.jsonl").read_text(encoding="utf-8").splitlines()[:3]) + "\n",
        encoding="utf-8")  # one run missing -> must FAIL
    with pytest.raises(SystemExit):
        run("summary")


# ----------------------------------------------------------------------------- M1-05 Ridge+

RP_SCOPES = {"primary", "common_ratio_sensitivity", "matched_all"}
RP_METHODS = ("ridge_plus_A", "ridge_plus_B", "ridge_plus_C")
REF_OF = {"SLVT": "RVT", "LVT": "RVT", "SRAM": "RVT", "RVT": "LVT"}


def _merge_reference(index: pd.DataFrame, y: np.ndarray, rows: np.ndarray, ref_vt: str) -> np.ndarray:
    """Independent y_ref: pandas merge on POINT_KEY against the reference VT's rows."""
    from plan_v4_baselines import POINT_KEY
    is_ref = (index["vt_class"] == ref_vt).to_numpy()
    ref = index[is_ref][POINT_KEY].assign(y_ref=y[is_ref])
    return index.iloc[rows][POINT_KEY].merge(ref, on=POINT_KEY, how="left")["y_ref"].to_numpy()


def test_ridgeplus_restore_roundtrip_and_zero_residual() -> None:
    import plan_v4_m1 as m1

    y = np.array([-3.2, -1e-6, 0.0, 1e-9, 0.37, 5.0, 812.0, -0.02])
    y_ref = np.array([-2.0, 4.0, 1.0, 1e-6, 0.5, 6.0, 700.0, 0.03])
    s_ref = bl.signed_log(y_ref)
    r = m1.ridgeplus_target(y, s_ref, True)
    back, clipped = m1.ridgeplus_restore(r, s_ref, True)
    assert clipped == 0 and np.allclose(back, y, rtol=1e-12, atol=1e-12)
    back_b, _ = m1.ridgeplus_restore(m1.ridgeplus_target(y, s_ref, False), s_ref, False)
    assert np.allclose(back_b, y, rtol=1e-12, atol=1e-12)
    zero, _ = m1.ridgeplus_restore(np.zeros_like(y), s_ref, True)  # r_hat = 0 -> y_ref
    assert np.allclose(zero, y_ref, rtol=1e-12, atol=1e-12)
    same = m1.ridgeplus_target(y_ref, s_ref, True)  # reference VT's own rows: r == 0 exactly
    assert np.all(same == 0.0)


def test_ridgeplus_reference_hook_matches_independent_merge(m1_env, monkeypatch) -> None:
    import plan_v4_m1 as m1

    make, index, y = m1_env
    _, out, _ = make("rp_hook")
    cache = m1.Cache(out.parent / "cache", "features_synthetic")
    scopes = m1.Scopes(cache)
    rng = np.random.default_rng(5)
    for name, manifest in m1.load_manifests(["E2"]):
        kwargs, info = m1.ridgeplus_prepare(cache, scopes, name, manifest)
        y_ref, is_ref = kwargs["y_ref"], kwargs["is_ref"]
        ref_vt = REF_OF[manifest["heldout_vt"]]
        assert info["reference_vt"] == ref_vt and info["tier"] == 2
        assert np.array_equal(is_ref, (index["vt_class"] == ref_vt).to_numpy())
        # y_ref of every row, and of random test rows, vs an independent merge (cache is float32)
        expected = _merge_reference(index, y, np.arange(len(y)), ref_vt)
        assert np.array_equal(np.isnan(y_ref), np.isnan(expected)), name
        assert np.allclose(y_ref, expected, rtol=1e-6, equal_nan=True), name
        test = scopes.test_rows(name, manifest)
        pick = rng.choice(test, 100, replace=False)
        assert np.allclose(y_ref[pick], _merge_reference(index, y, pick, ref_vt), rtol=1e-6,
                           equal_nan=True)
        # reference VT's own rows: y_ref == y and r == 0 exactly; never test rows
        assert np.array_equal(y_ref[is_ref], cache.y[is_ref])
        r = m1.ridgeplus_target(cache.y[is_ref], bl.signed_log(y_ref[is_ref]), True)
        assert np.all(r == 0.0)
        assert not is_ref[test].any()
        # the reference VT can be neither the held-out nor a validation VT
        with pytest.raises(SystemExit):
            m1.ridgeplus_prepare(cache, scopes, name,
                                 {**manifest, "reference_vt": manifest["heldout_vt"]})
        with monkeypatch.context() as mp:  # validation_vt never picks it today; guard anyway
            mp.setattr(m1, "validation_vt", lambda m, s: m["reference_vt"])
            with pytest.raises(SystemExit):
                m1.ridgeplus_prepare(cache, scopes, name, manifest)


def test_ridgeplus_e2_runs_scopes_seeds_and_unmatched_rows(m1_env) -> None:
    make, index, y = m1_env
    run, out, preds = make("rp_e2")
    run("ratio")
    run("ridgeplus", "--open-test", "--variant", "A", "B", "C")
    vt_primary = {r["heldout_vt"]: r["scopes"]["primary"]["micro"]["n"]
                  for r in _records(out / "vt_ratio" / "E2.jsonl")}
    for method in RP_METHODS:
        recs = _records(out / method / "E2.jsonl")
        assert len(recs) == 20 and {r["experiment"] for r in recs} == {"E2"}
        for r in recs:
            assert set(r["scopes"]) == RP_SCOPES  # never 'all', in any fold
            assert all(r["scopes"][s] is not None for s in RP_SCOPES)
            assert r["scopes"]["primary"]["micro"]["n"] == vt_primary[r["heldout_vt"]]
            assert r["scopes"]["matched_all"]["macro"]["n_groups"] == 12  # all cells
            info = r["info"]
            assert info["tier"] == 2 and info["reference_vt"] == REF_OF[r["heldout_vt"]]
            assert info["validation_vt"] not in (r["heldout_vt"], info["reference_vt"])
            for d in info["per_type"].values():
                assert d["variant"] == method[-1]
                assert d["n_stage2"] == d["n_train"] + d["n_val"]
                assert 0 < d["n_ref_rows_train"] < d["n_train"]
        # seeds sharing a validation VT give identical predictions
        for vt in ("SLVT", "RVT"):
            p11, p37 = (_pred(preds, method, f"E2_{vt}_s{s}") for s in (11, 37))
            assert np.array_equal(p11, p37, equal_nan=True)
        # E2_RVT: reference is LVT; rows without an LVT counterpart are NaN, primary is finite
        r_rvt = next(r for r in recs if r["run_id"] == "E2_RVT_s11")
        saved = np.load(preds / method / "E2_RVT_s11.npz")
        expected = _merge_reference(index, y, saved["rows"], "LVT")
        assert np.array_equal(np.isnan(saved["pred"]), np.isnan(expected))
        assert np.isnan(saved["pred"]).sum() == 49
        assert r_rvt["info"]["reference_match_rate"] < 1.0
        # SLVT/SRAM rows without an LVT counterpart (one is train, one validation) are dropped
        assert r_rvt["info"]["per_type"]["NAND2"]["n_dropped_unmatched"] == {"train": 49,
                                                                              "validation": 49}
        r_slvt = next(r for r in recs if r["run_id"] == "E2_SLVT_s11")
        assert r_slvt["info"]["reference_match_rate"] == 1.0
        assert np.isfinite(_pred(preds, method, "E2_SLVT_s11")).all()

    # the three variants really differ (spec 3.2): flags, design width, predictions
    recs = {m: {r["run_id"]: r for r in _records(out / m / "E2.jsonl")} for m in RP_METHODS}
    flags = {"ridge_plus_A": (True, False), "ridge_plus_B": (False, True),
             "ridge_plus_C": (True, True)}
    for run_id in recs["ridge_plus_C"]:
        per = {m: recs[m][run_id]["info"]["per_type"] for m in RP_METHODS}
        for m in RP_METHODS:
            for d in per[m].values():
                assert (d["residual"], d["reference_input"]) == flags[m], (m, run_id)
        for topology, c in per["ridge_plus_C"].items():
            a, b = per["ridge_plus_A"][topology], per["ridge_plus_B"][topology]
            # slog_ref enters quad as an 'other' column: itself + its 5 products with the log terms
            assert b["n_columns"] == c["n_columns"] == a["n_columns"] + 6, (run_id, topology)
    for vt in ("SLVT", "LVT", "RVT", "SRAM"):
        a, b, c = (_pred(preds, m, f"E2_{vt}_s11") for m in RP_METHODS)
        assert not np.allclose(a, c, rtol=1e-6, equal_nan=True), vt
        assert not np.allclose(a, b, rtol=1e-6, equal_nan=True), vt

    # a second run from scratch is bitwise identical
    run2, _, preds2 = make("rp_e2_again")
    run2("ridgeplus", "--open-test", "--seeds", "11")
    for vt in ("SLVT", "LVT", "RVT", "SRAM"):
        assert np.array_equal(_pred(preds, "ridge_plus_C", f"E2_{vt}_s11"),
                              _pred(preds2, "ridge_plus_C", f"E2_{vt}_s11"), equal_nan=True)


def _scramble(vt: str, seed: int):
    """Replace the labels of one VT by noise (spec 5.2: random, not a shift): y * lognormal
    + offset, fresh per row."""
    def y_edit(index, yy):
        mask = (index["vt_class"] == vt).to_numpy()
        rng = np.random.default_rng(seed)
        yy[mask] = yy[mask] * rng.lognormal(0.0, 0.7, mask.sum()) + rng.normal(5.0, 3.0, mask.sum())
        return yy
    return y_edit


RP_LEAK_SEEDS = ("11", "23")  # the two validation VTs of every fold


def test_ridgeplus_heldout_labels_and_other_test_rows_do_not_matter(m1_env) -> None:
    """Every fold, both validation VTs: scrambling the held-out VT's labels leaves that fold's
    predictions bitwise unchanged; dropping half its test rows leaves the rest unchanged
    (E2_SLVT, and E2_RVT whose reference is LVT)."""
    make, index, _ = m1_env
    clean = make("rp_clean")
    runs = {"clean": clean}
    for i, vt in enumerate(VTS):
        runs[vt] = make(f"rp_scrambled_{vt}", y_edit=_scramble(vt, 100 + i))
    halves = {}
    for vt in ("SLVT", "RVT"):
        mask = (index["vt_class"] == vt).to_numpy()
        keep = ~(mask & (np.random.default_rng(9).random(len(index)) < 0.5))
        halves[vt] = (make(f"rp_half_{vt}", keep=keep), keep)
    for run, _, _ in [*runs.values(), *(h[0] for h in halves.values())]:
        run("ridgeplus", "--open-test", "--variant", "A", "B", "C", "--seeds", *RP_LEAK_SEEDS)
    for method in RP_METHODS:
        for vt in VTS:
            changed_elsewhere = False
            for s in RP_LEAK_SEEDS:
                run_id = f"E2_{vt}_s{s}"
                assert np.array_equal(_pred(clean[2], method, run_id),
                                      _pred(runs[vt][2], method, run_id), equal_nan=True), \
                    (method, run_id)
                for other in VTS:  # control: the scrambled VT trains / validates elsewhere
                    if other != vt and not np.array_equal(
                            _pred(clean[2], method, f"E2_{other}_s{s}"),
                            _pred(runs[vt][2], method, f"E2_{other}_s{s}"), equal_nan=True):
                        changed_elsewhere = True
            assert changed_elsewhere, (method, vt)
        for vt, ((_, _, half_preds), keep) in halves.items():
            origin = np.flatnonzero(keep)  # row of the reduced cache -> row of the full cache
            for s in RP_LEAK_SEEDS:
                run_id = f"E2_{vt}_s{s}"
                full = np.load(clean[2] / method / f"{run_id}.npz")
                reduced = np.load(half_preds / method / f"{run_id}.npz")
                by_row = dict(zip(full["rows"].tolist(), full["pred"].tolist()))
                before = np.array([by_row[i] for i in origin[reduced["rows"]]])
                assert reduced["rows"].size < 0.6 * full["rows"].size
                assert np.allclose(reduced["pred"], before, rtol=1e-12, atol=0.0,
                                   equal_nan=True), (method, run_id)


def test_ridgeplus_stage2_refits_on_train_plus_validation(m1_env) -> None:
    """Independent stage 2 (spec 3.5-2): RidgeFit on the train + validation rows with a reference,
    at the alpha recorded in info, reproduces the saved held-out predictions; a train-only fit
    does not (so a skipped refit is caught)."""
    import plan_v4_m1 as m1
    from plan_v4_train import select_columns

    make, index, _ = m1_env
    run, out, preds = make("rp_refit")
    run("ridgeplus", "--open-test", "--variant", "A", "B", "C", "--seeds", "11")
    cache = m1.Cache(out.parent / "cache", "features_synthetic")
    flags = {"ridge_plus_A": (True, False), "ridge_plus_B": (False, True),
             "ridge_plus_C": (True, True)}
    for name, manifest in m1.load_manifests(["E2"]):
        y_ref = _merge_reference(index, cache.y.astype(np.float64), np.arange(len(cache.y)),
                                 REF_OF[manifest["heldout_vt"]])
        split = resolve_split(cache.index, manifest, 11)
        names = select_columns(cache.meta["groups"], manifest)
        for method, (residual, with_input) in flags.items():
            rec = next(r for r in _records(out / method / "E2.jsonl") if r["run_id"] == f"{name}_s11")
            saved = np.load(preds / method / f"{name}_s11.npz")
            by_row = dict(zip(saved["rows"].tolist(), saved["pred"].tolist()))
            n_refit_differs = 0
            for topology, d in rec["info"]["per_type"].items():
                rows = cache.type_rows[topology]
                rows = rows[np.isfinite(y_ref[rows])]

                def design(r):
                    x, cols = cache.features(r, names), list(names)
                    if with_input:
                        x, cols = np.column_stack([x, bl.signed_log(y_ref[r])]), cols + ["slog_ref"]
                    return bl.ridge_design(x, cols, "quad")[0]

                def target(r):
                    u = bl.signed_log(cache.y[r].astype(np.float64))
                    return u - bl.signed_log(y_ref[r]) if residual else u

                train_rows = rows[split[rows] == "train"]
                fit_rows = np.concatenate([train_rows, rows[split[rows] == "validation"]])
                test_rows = rows[split[rows] == "test"]
                assert fit_rows.size == d["n_stage2"], (method, name, topology)
                shift = bl.signed_log(y_ref[test_rows]) if residual else 0.0
                preds_by = {}
                for label, r in (("refit", fit_rows), ("train_only", train_rows)):
                    fit = bl.RidgeFit(design(r), target(r))
                    preds_by[label] = bl.inverse_signed_log(
                        fit.predict(design(test_rows), d["alpha"]) + shift)[0]
                got = np.array([by_row[i] for i in test_rows])
                assert np.allclose(got, preds_by["refit"], rtol=1e-9, atol=1e-12), \
                    (method, name, topology)
                if not np.allclose(got, preds_by["train_only"], rtol=1e-6):
                    n_refit_differs += 1
            assert n_refit_differs > 0, (method, name)


def test_ridgeplus_recovers_log_linear_vt_law(m1_env) -> None:
    """signed_log(y) = signed_log(y_ref) + c * (vt_ordinal - ref_ordinal): every variant can
    represent it exactly, so the held-out VT error must be ~0 (float32 cache aside)."""
    make, index, _ = m1_env
    ordinal = index["vt_class"].map({v: i for i, v in enumerate(VTS)}).to_numpy()

    def law(idx, yy):
        y_rvt = _merge_reference(idx, yy, np.arange(len(yy)), "RVT")  # every point has RVT
        return bl.inverse_signed_log(bl.signed_log(y_rvt) + 0.1 * (ordinal - 2))[0]

    run, out, _ = make("rp_law", y_edit=law)
    run("ridgeplus", "--open-test", "--variant", "A", "B", "C", "--seeds", "11")
    for method in RP_METHODS:
        for r in _records(out / method / "E2.jsonl"):
            assert r["scopes"]["primary"]["macro"]["MAE"] < 1e-3, (method, r["run_id"])


def test_ridgeplus_b_equals_c_at_tiny_alpha(m1_env, monkeypatch) -> None:
    import plan_v4_m1 as m1

    make, _, _ = m1_env
    monkeypatch.setattr(m1, "RIDGE_ALPHAS", (1e-8,))
    run, _, preds = make("rp_bc")
    run("ridgeplus", "--open-test", "--variant", "B", "C", "--seeds", "11")
    for vt in ("SLVT", "LVT", "RVT", "SRAM"):
        b, c = (_pred(preds, m, f"E2_{vt}_s11") for m in ("ridge_plus_B", "ridge_plus_C"))
        assert np.array_equal(np.isnan(b), np.isnan(c))
        # observed max relative gap ~1.5e-6 (alpha = 1e-8 still shrinks the slog_ref coefficient
        # toward 0 in B and toward 1 in C; float32 features): equal up to numerics (spec 3.2)
        assert np.allclose(b, c, rtol=1e-5, atol=1e-6, equal_nan=True), vt


def test_ridgeplus_zero_residual_equals_ref_copy(m1_env, monkeypatch) -> None:
    import plan_v4_m1 as m1

    class ZeroFit(m1.RidgeFit):
        def predict(self, x, alpha):
            return np.zeros(len(x))

    make, _, _ = m1_env
    run, out, preds = make("rp_zero")
    run("refcopy")
    monkeypatch.setattr(m1, "RidgeFit", ZeroFit)
    run("ridgeplus", "--open-test", "--variant", "A", "--seeds", "11")
    ref = {r["heldout_vt"]: r for r in _records(out / "ref_copy" / "E2.jsonl")}
    for r in _records(out / "ridge_plus_A" / "E2.jsonl"):
        k1 = ref[r["heldout_vt"]]
        assert np.allclose(_pred(preds, "ridge_plus_A", r["run_id"]),
                           _pred(preds, "ref_copy", k1["run_id"]), rtol=1e-12, equal_nan=True)
        for s in ("primary", "common_ratio_sensitivity"):
            assert r["scopes"][s]["macro"]["MAE"] == pytest.approx(k1["scopes"][s]["macro"]["MAE"],
                                                                   rel=1e-9)


def test_ridgeplus_val_only_never_touches_test(m1_env) -> None:
    make, _, _ = m1_env
    envs = {"clean": make("rpv_clean")}
    for i, vt in enumerate(VTS):
        envs[vt] = make(f"rpv_scrambled_{vt}", y_edit=_scramble(vt, 200 + i))
    reports = {}
    for key, (run, out, preds) in envs.items():
        run("ridgeplus", "--val-only", "--variant", "A", "B", "C")
        assert sorted(p.name for p in out.iterdir()) == ["ridge_plus_val_only.json"]
        assert not preds.exists() or not any(preds.rglob("*"))
        reports[key] = json.loads((out / "ridge_plus_val_only.json").read_text(encoding="utf-8"))
    # every fold: the held-out VT's labels do not change that fold's report (never read), while
    # the folds where that VT trains / validates do change (control)
    for vt in VTS:
        assert reports["clean"]["folds"][f"E2_{vt}"] == reports[vt]["folds"][f"E2_{vt}"], vt
        assert any(reports["clean"]["folds"][f"E2_{o}"] != reports[vt]["folds"][f"E2_{o}"]
                   for o in VTS if o != vt), vt
    for name, fold in reports["clean"]["folds"].items():
        heldout = name.removeprefix("E2_")
        assert len(fold["validation"]) == 2  # the two validation VTs, no test
        assert heldout not in fold["validation"] and fold["reference_vt"] not in fold["validation"]
        for entry in fold["validation"].values():
            assert set(entry["val_macro_MAE"]) == {"ref_copy_k1", *RP_METHODS}
            assert all(np.isfinite(v) for v in entry["val_macro_MAE"].values())
            for d in entry["per_type"].values():
                assert "ref_copy_k1_val_macro_MAE" in d
                assert all("clipped" not in d[m] and "n_stage2" not in d[m] for m in RP_METHODS)
    assert set(reports["clean"]["folds"]["E2_SLVT"]["validation"]) == {"LVT", "SRAM"}
    text = json.dumps(reports["clean"])
    assert "test" not in text.replace("no test rows used, no test metric computed", "")


def test_ridgeplus_test_gate(m1_env) -> None:
    """No held-out-VT metric before the main version is locked (spec 5.1-1, 5.1-7): without
    --open-test ridgeplus stops before writing anything."""
    make, _, _ = m1_env
    run, out, preds = make("rp_gate")
    for argv in (("ridgeplus",), ("ridgeplus", "--variant", "A", "B", "C"),
                 ("ridgeplus", "--types", "INV", "--seeds", "11"),
                 ("ridgeplus", "--val-only", "--open-test"), ("ridge", "--open-test")):
        with pytest.raises(SystemExit):
            run(*argv)
    assert not out.exists() or not any(out.rglob("*"))
    assert not preds.exists() or not any(preds.rglob("*"))


def _legacy_per_type_runs(args, cache, scopes, methods, fit_type) -> None:
    """per_type_runs exactly as before the M1-05 extension (regression reference)."""
    import plan_v4_m1 as m1
    from plan_v4_train import select_columns
    for exp in args.exp:
        recorders = {m: m1.Recorder(args.out_root, m, exp, args.pred_root) for m in methods}
        for name, manifest in m1.load_manifests([exp]):
            memo: dict = {}
            if exp == "E3" and args.types and manifest["topology_type"] not in args.types:
                continue
            names = select_columns(cache.meta["groups"], manifest)
            for seed in m1.run_seeds(manifest, args.seeds):
                run_id = f"{name}_s{seed}"
                if all(run_id in recorders[m].done for m in methods):
                    continue
                share = (name, m1.validation_vt(manifest, seed)) if exp == "E2" else None
                if share in memo:
                    preds, info = memo[share]
                    info = {**info, "reused_from_seed": info["computed_seed"]}
                else:
                    split, floored = m1.type_split(cache, manifest, seed)
                    preds = {m: np.full(len(cache.y), np.nan) for m in methods}
                    per_type = {}
                    for topology in m1.train_types(manifest, cache, args.types):
                        rows = cache.type_rows[topology]
                        part = {k: rows[split[rows] == k] for k in ("train", "validation", "test")}
                        if part["test"].size == 0:
                            continue
                        out, detail = fit_type(cache, names, part, exp == "E2", seed, args)
                        for m in methods:
                            preds[m][part["test"]] = out[m]
                        per_type[topology] = detail
                    info = {"computed_seed": seed, "validation_floor_types": floored,
                            "per_type": per_type, "n_features": len(names), "seconds": 0.0}
                    if share is not None:
                        memo[share] = (preds, info)
                rows = scopes.test_rows(name, manifest)
                mask = scopes.masks(name, manifest)
                if args.types:
                    keep = np.isin(cache.types[rows], args.types)
                    rows, mask = rows[keep], {k: v[keep] for k, v in mask.items()}
                required = ("all",) + (("primary",) if exp == "E2" else ())
                for m in methods:
                    if run_id not in recorders[m].done:
                        recorders[m].record(run_id, name, manifest, seed, rows, preds[m][rows],
                                            mask, cache, m1.info_for(info, m), required=required)


def test_per_type_runs_extension_keeps_ridge_results(m1_env, monkeypatch) -> None:
    import plan_v4_m1 as m1

    make, _, _ = m1_env
    legacy, new = make("ptr_legacy"), make("ptr_new")
    argv = ("ridge", "--exp", "E1", "E2", "E3", "--seeds", "11", "23", "--types", "INV", "NAND2")
    with monkeypatch.context() as mp:
        mp.setattr(m1, "per_type_runs", _legacy_per_type_runs)
        legacy[0](*argv)
    new[0](*argv)
    for method in ("ridge_log_quad", "ridge_log_linear"):
        for exp in ("E1", "E2", "E3"):
            old_recs, new_recs = (_records(env[1] / method / f"{exp}.jsonl") for env in (legacy, new))
            assert len(old_recs) == len(new_recs) > 0
            for a, b in zip(old_recs, new_recs):
                a["info"].pop("seconds"), b["info"].pop("seconds")
                assert a == b, (method, a["run_id"])  # per_type alpha / val MAE / n_columns, scopes
                assert np.array_equal(_pred(legacy[2], method, a["run_id"]),
                                      _pred(new[2], method, b["run_id"]), equal_nan=True)


# ----------------------------------------------------------------------------- M2-00 aggregator

def _fake_mlp_runs(root: Path, m1, cache, name: str, seed: int, offset_of_cell,
                   drop_type: str | None = None, dup_type: str | None = None,
                   sha: str | None = None, y_shift: float = 0.0, refit: bool = True) -> None:
    """One per-type run folder per topology type, as src/plan_v4_train.py writes them."""
    import hashlib
    scopes = m1.Scopes(cache)
    path = m1.MANIFEST_DIR / f"{name}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows_all = scopes.test_rows(name, manifest)
    sha = sha or hashlib.sha256(path.read_bytes()).hexdigest()
    for topology in m1.train_types(manifest, cache, None):
        if topology == drop_type:
            continue
        rows = rows_all[cache.types[rows_all] == topology]
        pred = cache.y[rows] + np.array([offset_of_cell(c) for c in cache.cells[rows]])
        for tag in ([topology, topology + "_dup"] if topology == dup_type else [topology]):
            d = root / name / f"s{seed}" / tag
            d.mkdir(parents=True)
            np.savez_compressed(d / "test_pred.npz", rows=rows.astype(np.int64),
                                y_true=cache.y[rows] + y_shift, pred_ps=pred)
            (d / "config.json").write_text(json.dumps({
                "manifest": "C:/somewhere/" + f"{name}.json", "seed": seed, "types": [topology],
                "experiment": manifest["experiment"], "no_test": False, "manifest_sha256": sha,
                "refit_train_plus_validation": refit, "n_params": 123,
                "hidden_dims": [8]}), encoding="utf-8")
            (d / "metrics.json").write_text(json.dumps({
                "best_epoch": 40, "stage1_hit_epoch_cap": False, "train_seconds": 1.5}),
                encoding="utf-8")


def test_m2_aggregate_matches_hand_computed_macro_and_micro(m1_env, tmp_path, monkeypatch) -> None:
    import plan_v4_m2 as m2
    make, index, _ = m1_env
    run, out, preds = make("m2_ok")
    import plan_v4_m1 as m1
    cache = m1.Cache(tmp_path / "m2_ok" / "cache", "features_synthetic")
    offset = lambda c: 1.0 if c.startswith("INV") else 3.0  # noqa: E731
    runs = tmp_path / "mlp_runs"
    _fake_mlp_runs(runs, m1, cache, "E2_SLVT", 11, offset)
    m2.main(["aggregate", "--runs-root", str(runs), "--exp", "E2", "--method", "mlp_l1",
             "--cache-dir", str(tmp_path / "m2_ok" / "cache"), "--cache-stem", "features_synthetic",
             "--out-root", str(out), "--pred-root", str(preds)])
    rec = _records(out / "mlp_l1" / "E2.jsonl")
    assert len(rec) == 1 and rec[0]["run_id"] == "E2_SLVT_s11" and rec[0]["seed"] == 11
    assert rec[0]["regime"] == "extrapolation" and rec[0]["info"]["n_types"] == 4
    # independent hand calculation on the 'all' scope: cells weigh equally in the macro mean
    cells = sorted(set(index.loc[index["vt_class"] == "SLVT", "cell_base"]))
    per_cell = [offset(c) for c in cells]
    n_rows = {c: int(((index["vt_class"] == "SLVT") & (index["cell_base"] == c)).sum()) for c in cells}
    micro = sum(offset(c) * n_rows[c] for c in cells) / sum(n_rows.values())
    got = rec[0]["scopes"]["all"]
    assert got["macro"]["MAE"] == pytest.approx(sum(per_cell) / len(cells), rel=1e-9)
    assert got["micro"]["MAE"] == pytest.approx(micro, rel=1e-9)
    assert got["macro"]["n_groups"] == len(cells)
    # re-running is idempotent (the jsonl line is the commit point)
    m2.main(["aggregate", "--runs-root", str(runs), "--exp", "E2", "--cache-dir",
             str(tmp_path / "m2_ok" / "cache"), "--cache-stem", "features_synthetic",
             "--out-root", str(out), "--pred-root", str(preds)])
    assert len(_records(out / "mlp_l1" / "E2.jsonl")) == 1


@pytest.mark.parametrize("bad, message", [
    ({"drop_type": "AOI21"}, "missing types"),
    ({"dup_type": "AOI21"}, "found twice"),
    ({"sha": "0" * 64}, "manifest_sha256"),
    ({"y_shift": 5.0}, "differ from the cache"),
    ({"refit": False}, "not refit"),
])
def test_m2_aggregate_refuses_inconsistent_run_sets(m1_env, tmp_path, bad, message) -> None:
    import plan_v4_m2 as m2
    import plan_v4_m1 as m1
    make, index, _ = m1_env
    run, out, preds = make("m2_bad")
    cache = m1.Cache(tmp_path / "m2_bad" / "cache", "features_synthetic")
    types = sorted(cache.type_rows)
    if "drop_type" in bad or "dup_type" in bad:
        bad = {k: types[0] for k in bad}
    runs = tmp_path / "bad_runs"
    _fake_mlp_runs(runs, m1, cache, "E2_SLVT", 11, lambda c: 0.0, **bad)
    with pytest.raises(SystemExit, match=message):
        m2.main(["aggregate", "--runs-root", str(runs), "--exp", "E2", "--cache-dir",
                 str(tmp_path / "m2_bad" / "cache"), "--cache-stem", "features_synthetic",
                 "--out-root", str(out), "--pred-root", str(preds)])
    assert not (out / "mlp_l1" / "E2.jsonl").exists() or not (out / "mlp_l1" / "E2.jsonl").read_text()


def test_m2_aggregate_refuses_baseline_method_names(tmp_path) -> None:
    import plan_v4_m2 as m2
    with pytest.raises(SystemExit, match="baseline name"):
        m2.main(["aggregate", "--runs-root", str(tmp_path), "--method", "ridge_log_quad"])


def test_m2_aggregated_mlp_appears_in_m1_summary(m1_env, tmp_path) -> None:
    """The MLP rows must pass the same audit as the baselines and show up in the tables,
    including the equal-weight validation-VT table (MLP is seeded, like ridge)."""
    import plan_v4_m2 as m2
    import plan_v4_m1 as m1
    make, index, _ = m1_env
    run, out, preds = make("m2_sum")
    run("lut")
    run("ratio")
    run("ridge")
    run("lgbm", "--threads", "1")
    cache = m1.Cache(tmp_path / "m2_sum" / "cache", "features_synthetic")
    runs = tmp_path / "mlp_all"
    for name, _manifest in m1.load_manifests(["E2"]):
        for seed in (11, 23, 37, 53, 71):
            _fake_mlp_runs(runs, m1, cache, name, seed, lambda c: 2.0)
    m2.main(["aggregate", "--runs-root", str(runs), "--exp", "E2",
             "--cache-dir", str(tmp_path / "m2_sum" / "cache"), "--cache-stem", "features_synthetic",
             "--out-root", str(out), "--pred-root", str(preds), "--require-complete"])
    run("summary")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["problems"] == []
    rows = [r for r in summary["table"] if r["method"] == "mlp_l1"]
    assert {r["experiment"] for r in rows} == {"E2"} and rows
    assert all(abs(r["macro_MAE"] - 2.0) < 1e-6 for r in rows)  # constant +2 ps offset
    assert any(r["method"] == "mlp_l1" for r in summary["table_e2_equal_valvt"])
    assert (out / "mlp_l1" / "E2_per_cell.csv").exists()


def test_m2_manifest_name_handles_windows_and_posix_paths() -> None:
    import plan_v4_m2 as m2
    bs = chr(92)
    assert m2._manifest_name({"manifest": bs.join(["F:", "work", "E2_SLVT.json"])}) == "E2_SLVT"
    assert m2._manifest_name({"manifest": "/data/manifests/E2_SLVT.json"}) == "E2_SLVT"
