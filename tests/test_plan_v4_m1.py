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

    def make(name: str = "base", y_edit=None, feature_edit=None):
        y_var = y.copy() if y_edit is None else y_edit(index, y.copy())
        stem = "features_synthetic"
        write_cache(tmp_path / name / "cache", index, y_var, sha, stem, feature_edit)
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
    (out / "ref_copy" / "E2.jsonl").write_text(
        "\n".join((out / "ref_copy" / "E2.jsonl").read_text(encoding="utf-8").splitlines()[:3]) + "\n",
        encoding="utf-8")  # one run missing -> must FAIL
    with pytest.raises(SystemExit):
        run("summary")
